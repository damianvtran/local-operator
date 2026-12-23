"""Which paths a shell command would remove, move away or overwrite — read, never run.

WHY THIS EXISTS. On 2026-11-04 an unattended, auto-approved session issued one
compound shell call whose first segment was a recursive delete of a path built
from the state root plus an empty command substitution. The substitution
produced nothing, the path collapsed onto the state root itself, and the whole
of it (config, secrets, agents, projects, memory) was gone. The step the model
meant was a scratchpad clear later in the same line. Nothing between the model
and the shell understood WHAT a command deletes: approval tiers are moot under
auto approval, and ``tools.search_guard`` only looks at searches.

This module answers one question for :mod:`local_operator.guardrails.classify`:
*which concrete paths does this command destroy?* It is a static parser:

* Nothing is executed. A substitution body is inspected as text: a body that is
  known to print nothing becomes ``""`` and the word is tagged
  ``empty_expansion`` (the incident shape); any other body makes the word
  ``opaque``. Opaque is never treated as safe.
* Variables expand from the environment the bash child would actually receive,
  overlaid by assignments EARLIER in the same command, so a path built in a
  variable resolves the same way the shell would. Unset expands to ``""`` and
  tags ``empty_expansion``. Loop/read variables are opaque (runtime values).
* ``cd``/``pushd`` move the working directory; one this parser cannot resolve
  makes it unknown, and a relative target under an unknown cwd is flagged.
* Globs are never expanded against the disk; the caller matches the pattern
  against the paths it protects.

The segment splitter and the wrapper vocabulary are IMPORTED from
``tools.search_guard`` so the two guards cannot disagree about where a command
ends or which word is the program. Every uncertainty resolves toward MORE
scrutiny (opaque, empty, unknown cwd), never less.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import re
import shutil
import stat
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from typing import NamedTuple

from local_operator.guardrails import hostpath, native_shell
from local_operator.guardrails.hostpath import os
from local_operator.tools.search_guard import (
    _DURATION_RE,
    _MAX_PEEL_DEPTH,
    _SHELL_C_WORDS,
    _WRAPPER_LONG_VALUE_FLAGS,
    _WRAPPER_OWN_LONG_VALUE_FLAGS,
    _WRAPPER_VALUE_FLAGS,
    HEREDOC_UNREADABLE,
    WRAPPER_WORDS,
    _unquote,
    heredoc_opener,
    lex,
)

#: Programs whose output, with the arguments ``_contained_body`` allows, is a
#: single path component, so a substitution of one cannot move a path out of
#: the directory it sits in. Membership alone proves nothing: the argument
#: allowlist below is what keeps ``date +%D`` (prints ``/``) or ``id`` (prints
#: spaces that word-split into extra relative paths) out.
_CONTAINED_PROGRAMS = frozenset({"date", "gdate", "uuidgen", "hostname", "whoami", "id"})
#: Absolute spellings of those programs that ``_contained_body`` trusts. A bare
#: name runs whatever PATH finds; any other path (``./date``, ``/tmp/x/date``)
#: is a program the caller may have written, whose output proves nothing
#: (review R1, PR #4147). The Homebrew prefixes are already on PATH, so
#: trusting them adds nothing a bare name does not.
_CONTAINED_PROGRAM_PATHS = frozenset(
    f"{prefix}/{program}"
    for prefix in ("/bin", "/usr/bin", "/usr/local/bin", "/opt/homebrew/bin")
    for program in _CONTAINED_PROGRAMS
)
#: ``date +FORMAT`` literal characters that print as themselves and can never
#: be ``/``, ``.``, whitespace or a glob/shell metacharacter.
_DATE_LITERAL_RE = re.compile(r"[A-Za-z0-9_:@,+=-]")
#: ``date`` conversions whose output is drawn from ``[A-Za-z0-9+-]`` only.
#: Deliberately absent: %c %x %X %D %r (print ``/``, ``:``-and-space or
#: locale text with spaces), %e %k %l (space-padded), %n %t (whitespace),
#: %+ %v (locale composites), the ``_`` (space-pad) flag, and every LC_TIME
#: name — %a %A %b %B %h %p %P: ``es_ES`` prints ``a. m.`` for %p (a space,
#: so an unquoted word splits) and ``ja_JP`` non-ASCII (review R2, PR #4147).
#: %Z is excluded too (review R11, PR #4147): it prints the zone abbreviation
#: the TZ environment variable names, verbatim — ``TZ=..0 date +%Z`` prints
#: ``..`` — so its output is caller-controlled. %z prints only ``[+-]hhmm``
#: whatever TZ holds; the remaining conversions print digits (or, for %F %T
#: %R, digits joined by ``-``/``:``) and take no locale text without the
#: ``E``/``O`` modifiers, which this pattern does not accept.
_DATE_CONVERSION_RE = re.compile(r"%[-0^#]?[YCyGgmdjHIMSsNuwUVWzFTR]")
#: Substitution bodies known to print nothing. Matching is on the stripped
#: body text; anything not in this set is opaque.
_EMPTY_BODIES = frozenset(
    {"", "echo", "true", ":", "printf ''", 'printf ""', "echo ''", 'echo ""', "echo -n"}
)
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=")
#: ``NAME+=value``: bash appends to the current value. Before review R1 on PR
#: #4147 the walker read it as a program name and kept the old value, so
#: ``L=<pad>/x; L+=/../../..; rm -rf "$L"`` ranked the pad (LOW).
_APPEND_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\+=")
#: Words that may open a segment without being its program.
_PREFIX_WORDS = frozenset({"then", "do", "else", "elif", "if", "while", "until", "!", "{", "("})
_DECLARE_WORDS = frozenset({"export", "declare", "typeset", "local", "readonly"})
#: Marker for an opaque stretch inside an expanded word; NUL never occurs in argv.
OPAQUE_MARK = "\x00"
# Analysis-only provenance; contains the ordinary opaque marker so existing
# expansion/climb rules still apply without ever retaining a credential value.
CREDENTIAL_MARK = OPAQUE_MARK + "credential" + OPAQUE_MARK
#: Same, for a ``$(mktemp …)`` value carried through a variable (R6): still
#: unknowable, but known to be a fresh entry under the temp directory.
TEMP_MARK = "\x02"
#: Variables whose stored value is consumed as a path without ``_param``, so
#: the setter invalidation below (``unset``, ``read``, arithmetic) leaves them
#: alone rather than storing a marker where a raw path is expected.
_RAW_PATH_VARS = frozenset({"HOME", "OLDPWD"})
#: A symbolic fresh DIRECTORY below a pinned parent. Unlike TEMP_MARK this
#: retains that parent in the value; it must never be anchored to cwd or /tmp.
#: The byte alone proves NOTHING: a command can write it (``$'\x03'``, a raw
#: U+0003), and trusting it let ``R="$PAD/q"$'\x03'`` through a planted link
#: drop a state-root write from CRITICAL to LOW (PR #4116 review B1). Only a
#: value of type :class:`_FreshDirValue` carries the mark; see there.
FRESH_DIR_MARK = "\x03"


class _FreshDirValue(str):
    """An env value whose FRESH_DIR_MARK the walker itself minted.

    Out-of-band provenance (PR #4116 review B1): command text and inherited
    env can only ever produce plain ``str``, so they cannot forge this type.
    Only ``_Walker._assign`` constructs it, from a ``_stored_assignment`` that
    proved a fail-closed scratch mktemp directory. Any string operation
    returns a plain ``str`` again, so a derived value loses the proof unless
    the walker re-mints it. Everywhere else a ``\\x03`` byte is ordinary
    literal text, exactly as on main, so a forged mark never changes a rank.
    """

    __slots__ = ()


def _is_fresh_binding(value: object) -> bool:
    return isinstance(value, _FreshDirValue) and FRESH_DIR_MARK in value


class _ScratchTempValue(str):
    """An env value whose scratchpad-anchored TEMP_MARK the walker itself minted.

    Same out-of-band provenance guarantee as :class:`_FreshDirValue`: only
    ``_Walker._assign`` constructs it from a fail-closed single-file
    ``mktemp`` under ``verified_scratchpad``. Command text or inherited env
    can never forge this type.
    """

    __slots__ = ()


def _is_scratch_temp_binding(value: object) -> bool:
    return isinstance(value, _ScratchTempValue) and TEMP_MARK in value


#: Prefix of a ``for VAR in <glob>`` binding: ``FOR_GLOB_MARK + <key> +
#: OPAQUE_MARK``, where ``<key>`` indexes ``_Walker.for_globs``. It contains
#: OPAQUE_MARK, so every use of ``$VAR`` that is not a whole recorded word
#: (``cd $f``, ``x-$f``, ``$f/..``) stays opaque exactly as before; only a
#: word that IS the variable is pinned to the glob (see ``_Walker._add``).
#: Carried in the VALUE, not a side table keyed by name, so a reassignment
#: (``f=$(cmd)``) can never inherit a stale glob, and a copy (``g=$f``)
#: carries it correctly.
FOR_GLOB_MARK = OPAQUE_MARK + "for-glob:"


# ---------------------------------------------------------------------------
# Scanning: a segment into raw words (parts) and redirections
# ---------------------------------------------------------------------------


@dataclass
class _Part:
    #: "bare" (unquoted: tilde, brace, glob apply), "dq" (double-quoted text),
    #: "sq" (single-quoted or escaped: literal), "sub" (a command-substitution
    #: body), "proc" (a process-substitution body: runs, expands to a /dev/fd
    #: path), "pbare"/"pdq" (one ``$NAME``/``${…}`` form, unquoted/quoted —
    #: atomic so brace expansion never splits a ``${…}``).
    kind: str
    text: str


@dataclass
class _RawWord:
    parts: list[_Part] = field(default_factory=list)
    #: The scanner could not balance a quote or substitution: never trust it.
    broken: bool = False

    def add(self, kind: str, text: str) -> None:
        if self.parts and self.parts[-1].kind == kind and kind in ("bare", "dq", "sq"):
            self.parts[-1].text += text
        else:
            self.parts.append(_Part(kind, text))


def _skip_heredoc_bodies(text: str, j: int, delimiters: list[str]) -> int:
    """Index of the newline ending the last of ``delimiters``' bodies; -1 if any is missing.

    ``text[j]`` is the newline after the opener line. Bodies follow in opener
    order, each ending at a line equal to its delimiter (``<<-`` strips tabs;
    the strip here matches :func:`lex`, so the two readers agree).

    ``line.strip() == delim`` is deliberately looser in matching than bash
    (which ends a body only on the exact line, or tab-stripped for ``<<-``),
    so it can only end a body EARLIER than bash does. An early end exposes
    body lines as commands to the walk, which is stricter, never a hidden
    command. That holds because :func:`heredoc_opener` strips the word too
    (round 2 M2/N1, PR #3962): before it did, a quoted word with outer
    whitespace (``<<'EOF '``) or a trailing CR (``<<EOF\r`` in CRLF text)
    never equalled a stripped line, so its body never ended at all — still
    fail-closed (-1), but one rank lower than bash's real behaviour warrants.
    """
    pos = j + 1
    n = len(text)
    end = j
    for delim in delimiters:
        while True:
            if pos > n:
                return -1
            end = text.find("\n", pos)
            line = text[pos : end if end != -1 else n]
            if line.strip() == delim:
                break
            if end == -1:
                return -1
            pos = end + 1
        if end == -1:
            return n
        pos = end + 1
    return end


def _read_sub(text: str, i: int, *, heredocs: bool = True) -> tuple[str, int, bool]:
    """Body of a ``$(`` substitution starting at ``text[i]`` (just past ``$(``).

    Depth-counted and quote-aware so a nested substitution stays one word.
    Returns ``(body, index_after, balanced)``.

    Heredoc-aware, like the shared :func:`lex`: a ``<<WORD`` opener's body
    lines are data to this reader, so an apostrophe, paren or backtick in them
    never opens a phantom quote or closes the substitution. Without this, the
    field command ``gh pr comment N --body "$(cat <<'EOF' … it's … EOF)"``
    (a reviewer's comment, PR #3960) left a phantom quote open, the body ran to
    the end of the line, and the prose's word "remove" plus the open text made
    the walk rank HIGH as an unresolvable delete. The body text is still
    RETURNED, so the inner walk's :func:`lex` decides what it is: data for a
    quoted heredoc fed to ``cat``, a script for ``bash <<EOF``, and live
    ``$(…)`` for an unquoted heredoc. ``heredocs=False`` is for ``$((``
    arithmetic, where ``<<`` is a shift.
    """
    depth = 1
    quote: str | None = None
    pending: list[str] = []
    j = i
    n = len(text)
    while j < n:
        ch = text[j]
        if not quote and ch == "\n" and pending:
            end = _skip_heredoc_bodies(text, j, pending)
            pending = []
            if end == -1:
                # No delimiter line: bash would keep reading (fail closed).
                return text[i:], n, False
            j = end + 1
            continue
        if quote:
            if ch == "\\" and quote == '"':
                j += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "\\":
            j += 2
            continue
        elif ch == "$" and text.startswith("$[", j):
            # Legacy arithmetic ``$[1<<E]`` (round 2 M1, PR #3962): ``<<`` is
            # a shift, as in ``$((``, so the bracketed span is skipped whole
            # rather than offered to the heredoc reader. Unbalanced: fail closed.
            close = _match_bracket(text, j + 2)
            if close == -1:
                return text[i:], n, False
            j = close + 1
            continue
        elif heredocs and ch == "<" and text.startswith("<<", j) and not text.startswith("<<<", j):
            opener = heredoc_opener(text, j)
            if opener is not None and opener[0] == HEREDOC_UNREADABLE:
                # Delimiter word we will not guess at (R1, PR #3962): fail
                # closed rather than skip a body bash may end elsewhere.
                return text[i:], n, False
            if opener is not None:
                pending.append(opener[0])
                j = opener[1]
                continue
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[i:j], j + 1, True
        j += 1
    return text[i:], n, False


# ---------------------------------------------------------------------------
# Redirect process substitutions: the WHOLE body, read from the original text
# ---------------------------------------------------------------------------
#
# Why a second reader beside :func:`lex` and :func:`_read_sub` (PR #5070, review
# round 1 F1/F2): the shared lexer splits segments at ``|``, ``;``, ``&&`` and
# newlines even inside ``<(…)``/``>(…)``, so a redirect target such as
# ``< <(ls | sort)`` reached the segment scanner as a cut-off, "broken" body,
# and ``_read_sub``'s plain paren count closes a body at the ``)`` of an
# unparenthesised ``case`` pattern, so ``> >(case … in PAT) cmd;; esac)`` was
# read as the harmless ``case … in PAT`` with the arm's command leaking into the
# outer command. Changing the shared lexer would move every guard that uses
# it, so this reader is used only to find the bodies of REDIRECT-position
# process substitutions; the segment walker then walks the whole body in place
# of the cut one it scanned (``_Walker._whole_redirect_body``). The command
# text and its segments are left untouched, so every other check still reads
# exactly what it read before.
#
# Safety direction: closing a body LATER than bash only fails closed (the
# reader reports it open/unsure and the old fail-closed path applies); closing
# it EARLIER than bash would leak part of the body. So ``case`` is recognised
# eagerly (any command-position word), while ``esac`` is recognised only where
# bash itself accepts it, and any ``)`` met while a ``case`` at the same level
# is in an arm body (a bash syntax error) is reported unsure, not trusted.

#: Words after which the next word is still in command position, so a
#: ``case`` there is the keyword. Eager on purpose (see above).
_CMD_POSITION_WORDS = frozenset(
    {"then", "do", "else", "elif", "if", "while", "until", "!", "time", "{", "}", "coproc"}
)
_PSUB_REDIRECT_OP_RE = re.compile(r"&>>|&>|>>|>\||>&|<&|<<<|<<-|<<|<>|>|<")
_PSUB_LIST_OP_RE = re.compile(r";;&|;;|;&|&&|;|&")
_PSUB_OK, _PSUB_OPEN, _PSUB_UNSURE = "ok", "open", "unsure"


@dataclass
class _WholeBody:
    """A redirect process substitution's whole body, and whether a walk used it."""

    body: str
    used: bool = False


#: One redirect process substitution body found by :func:`_psub_scan`:
#: ``(source, start, end)`` with ``source[start:end]`` the whole body, or
#: ``end == -1`` when the reader could not read it (callers fail closed on
#: ``source[start:]``). ``source`` is the scanned text itself, except for a body
#: inside backticks, which is read from the backtick body with bash's ``\``
#: escapes undone (the text a nested walk of that body sees).
_PsubSpan = tuple[str, int, int]
#: What each ``$((`` of ONE text was read as, by its offset (see
#: :func:`_psub_word_piece`): ``(index_after, status, spans)``.
_PsubRead = dict[int, tuple[int, str, list[_PsubSpan]]]


@dataclass
class _PsubLevel:
    """One ``walk`` level's text and the redirect bodies read from it (and from
    every substitution nested in it)."""

    text: str
    bodies: list[_WholeBody]


def _psub_backtick_end(text: str, j: int) -> int:
    """Index just past the backtick closing one opened at ``text[j - 1]``; -1 if none."""
    n = len(text)
    while j < n:
        if text[j] == "\\":
            j += 2
            continue
        if text[j] == "`":
            return j + 1
        j += 1
    return -1


def _psub_paren_group_end(
    text: str, j: int, found: list[_PsubSpan], read: _PsubRead
) -> tuple[int, str]:
    """Skip a non-command ``(…)`` group (extglob, array value, arithmetic) at ``text[j] == '('``.

    Quote- and expansion-aware, depth-counted; returns ``(index_after, status)``.
    Redirect bodies inside substitutions in the group go to ``found``.
    """
    depth = 0
    n = len(text)
    while j < n:
        ch = text[j]
        if ch in "'\"`$\\":
            k, status = _psub_word_piece(text, j, found, read)
            if status != _PSUB_OK:
                return n, status
            j = k
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return j + 1, _PSUB_OK
        j += 1
    return n, _PSUB_OPEN


def _psub_word_piece(text: str, j: int, found: list[_PsubSpan], read: _PsubRead) -> tuple[int, str]:
    """Skip one quoted/escaped/expansion piece of a word at ``text[j]``.

    ``text[j]`` is one of ``' " ` $ \\``. Returns ``(index_after, status)``.
    Command substitutions recurse into :func:`_psub_scan` so a ``case`` or
    nested process substitution inside them is read by the same rules.

    ``found`` collects the redirect bodies read inside the
    piece's substitutions, at any depth (PR #5070 round 2, R2-1): the shared
    lexer cuts a nested ``$(…)``/backtick/``<(…)`` text at ``;``, ``|`` or
    newline inside a redirect body, so the nested walk level only ever sees
    the cut body; the whole one has to come from the level that read it.

    ``read`` remembers each ``$((``, which can be read twice. Both readings meet
    every ``$((`` nested in it, so without this each level doubled the work: 24
    unclosed ones took over 20 s.
    """
    n = len(text)
    ch = text[j]
    if ch == "\\":
        return min(j + 2, n), _PSUB_OK
    if ch == "'":
        close = text.find("'", j + 1)
        return (n, _PSUB_OPEN) if close == -1 else (close + 1, _PSUB_OK)
    if ch == "`":
        end = _psub_backtick_end(text, j + 1)
        if end == -1:
            return n, _PSUB_OPEN
        if "<(" in text[j:end] or ">(" in text[j:end]:
            # Bash undoes ``\\``, ``\```` and ``\$`` in a backtick body before
            # running it; read that text, which is what its nested walk sees.
            inner = re.sub(r"\\([\\`$])", r"\1", text[j + 1 : end - 1])
            _e, _s, spans = _psub_scan(inner, 0, closing=False)
            found.extend(spans)
        return end, _PSUB_OK
    if ch == '"':
        k = j + 1
        while k < n:
            c = text[k]
            if c == '"':
                return k + 1, _PSUB_OK
            if c in "\\`$":
                if c == "$" and text[k + 1 : k + 2] not in ("(", "{", "["):
                    k += 1
                    continue
                k, status = _psub_word_piece(text, k, found, read)
                if status != _PSUB_OK:
                    return n, status
                continue
            k += 1
        return n, _PSUB_OPEN
    # ch == "$"
    nxt = text[j + 1 : j + 2]
    if nxt == "'":
        end = _ansi_c_end(text, j + 2)
        return (n, _PSUB_OPEN) if end == -1 else (end + 1, _PSUB_OK)
    if text.startswith("$((", j):
        # Bash tries arithmetic first and, when that does not parse, reads a
        # command substitution that opens with a subshell (``$( (cd D; ls) >
        # >(BODY))`` written without the space). A paren count cannot tell the
        # two apart (a ``case`` pattern's ``)`` skews it), so the text is also
        # read as commands; when that reading is whole, it is the one used.
        if j not in read:
            end, status, spans = _psub_scan(text, j + 2, closing=True, read=read)
            if status != _PSUB_OK:
                spans = []
                end, status = _psub_paren_group_end(text, j + 1, spans, read)
            read[j] = end, status, spans
        end, status, spans = read[j]
        found.extend(spans)
        return end, status
    if nxt == "(":
        end, status, spans = _psub_scan(text, j + 2, closing=True, read=read)
        found.extend(spans)
        return end, status
    if nxt == "{":
        # Not ``_match_brace``: a ``}`` inside a nested ``$(…)`` or backtick
        # (``${x:-$(echo })}``) must not end the expansion, as in bash.
        k = j + 2
        depth = 1
        while k < n:
            c = text[k]
            if c in "'\"`\\" or (c == "$" and text[k + 1 : k + 2] in ("(", "{", "[", "'")):
                k, status = _psub_word_piece(text, k, found, read)
                if status != _PSUB_OK:
                    return n, status
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return k + 1, _PSUB_OK
            k += 1
        return n, _PSUB_OPEN
    if nxt == "[":
        end = _match_bracket(text, j + 2)
        return (n, _PSUB_OPEN) if end == -1 else (end + 1, _PSUB_OK)
    return j + 1, _PSUB_OK


def _psub_word_end(
    text: str, j: int, found: list[_PsubSpan], read: _PsubRead, *, redirect: bool = False
) -> tuple[int, str]:
    """Index just past the shell word at ``text[j]``, and a status.

    A process substitution inside the word (``>(…)``, also mid-word as in
    ``a<(…)``, which bash runs) is read whole. When the word is a redirect
    target (``redirect``), each one's own body span is appended to ``found``;
    the redirect bodies nested inside ANY substitution of the word (operand
    or redirect) are appended too (round 2, R2-1).
    """
    n = len(text)
    start = j
    while j < n:
        ch = text[j]
        if ch.isspace() or ch in ";&|)":
            break
        if ch in "<>":
            if text[j + 1 : j + 2] != "(":
                break
            end, status, spans = _psub_scan(text, j + 2, closing=True, read=read)
            if redirect:
                # Unreadable (-1): the caller fails closed on the text
                # from this opener onward.
                found.append((text, j + 2, end - 1 if status == _PSUB_OK else -1))
            found.extend(spans)
            if status != _PSUB_OK:
                return n, status
            j = end
            continue
        if ch == "(":
            if j > start and text[j - 1] in "?*+@!=":
                j, status = _psub_paren_group_end(text, j, found, read)
                if status != _PSUB_OK:
                    return n, status
                continue
            break
        if ch in "'\"`$\\":
            j, status = _psub_word_piece(text, j, found, read)
            if status != _PSUB_OK:
                return n, status
            continue
        j += 1
    return j, _PSUB_OK


def _psub_scan(
    text: str, i: int, *, closing: bool, read: _PsubRead | None = None
) -> tuple[int, str, list[_PsubSpan]]:
    """Read a shell command list from ``text[i]``, bash-style enough to find its end.

    ``closing=True``: ``text[i]`` is just past ``<(``/``>(``/``$(``; returns
    the index just past the matching ``)``. ``closing=False``: reads to the end
    of the text. Also returns the body spans (:data:`_PsubSpan`) of every
    process substitution that is a REDIRECT target, at this level (subshells
    and groups included) AND nested inside any ``$(…)``, ``$((…))``,
    ``${…}``, double-quoted string, backtick or process substitution read on
    the way (round 2, R2-1: a nested walk only sees the lexer's cut body).
    Single-quoted text and heredoc bodies are data and are not read. Status is
    ``ok``, ``open`` (text ends first) or ``unsure`` (grammar this reader does
    not trust; callers fail closed).

    Heredoc bodies are skipped as data, ``#`` comments run to the newline, and
    ``case`` arms are tracked so an unparenthesised pattern's ``)`` does not
    end the body (bash parses the ``case`` grammar, not a paren count).

    ``read`` is shared by every scan of the same ``text`` that this one starts.
    """
    read = {} if read is None else read
    n = len(text)
    depth = 0  # subshell parens opened inside this list
    #: Open ``case`` frames: [paren depth, phase]; phase is "subject", "in",
    #: "pattern" (start of a pattern list), "inpat" (inside one) or "body".
    cases: list[list[int | str]] = []
    found: list[_PsubSpan] = []
    pending: list[str] = []
    cmd_pos = True
    j = i
    while j < n:
        ch = text[j]
        frame = cases[-1] if cases and cases[-1][0] == depth else None
        if ch == "\n" and pending:
            end = _skip_heredoc_bodies(text, j, pending)
            pending = []
            if end == -1:
                return n, _PSUB_OPEN, found
            j = end
            continue
        if ch.isspace():
            if ch == "\n" and frame is not None and frame[1] in ("subject", "in"):
                # Bash accepts a newline before ``in``; this reader does not
                # model that header shape, so it fails closed.
                return n, _PSUB_UNSURE, found
            if ch == "\n" and (frame is None or frame[1] == "body"):
                cmd_pos = True
            j += 1
            continue
        if ch == "\\" and text[j + 1 : j + 2] == "\n":
            j += 2
            continue
        if ch == "#" and (j == i or text[j - 1].isspace() or text[j - 1] in ";&|()"):
            nl = text.find("\n", j)
            j = n if nl == -1 else nl
            continue
        if frame is not None and frame[1] in ("subject", "in") and ch in ";&|()<>":
            return n, _PSUB_UNSURE, found
        if frame is not None and frame[1] in ("pattern", "pattern_alt", "inpat") and ch in "<>&;":
            # No redirection or list operator belongs inside a pattern list.
            return n, _PSUB_UNSURE, found
        if ch == ";" or ch == "&" and text[j + 1 : j + 2] != ">":
            run = _PSUB_LIST_OP_RE.match(text, j)
            op = run.group(0) if run else ch
            if op in (";;", ";&", ";;&"):
                if frame is None or frame[1] != "body":
                    return n, _PSUB_UNSURE, found
                frame[1] = "pattern"
            cmd_pos = True
            j += len(op)
            continue
        if ch == "|":
            if frame is not None and frame[1] == "inpat":
                # ``a|b)``: alternatives of one pattern, not a pipeline.
                frame[1] = "pattern_alt"
                j += 1
                continue
            if frame is not None and frame[1] in ("pattern", "pattern_alt"):
                return n, _PSUB_UNSURE, found
            j += 2 if text[j + 1 : j + 2] in ("|", "&") else 1
            cmd_pos = True
            continue
        if ch == "(":
            if frame is not None and frame[1] == "pattern":
                # ``(PAT)``: the optional leading paren of a case pattern; a
                # pattern word must follow (``esac`` is no longer the keyword).
                frame[1] = "pattern_alt"
                j += 1
                continue
            if frame is not None and frame[1] in ("inpat", "pattern_alt"):
                return n, _PSUB_UNSURE, found
            depth += 1
            cmd_pos = True
            j += 1
            continue
        if ch == ")":
            if frame is not None:
                if frame[1] != "inpat":
                    # ``)`` while an arm body (or nothing) is open: bash
                    # rejects it; never let it end the body early.
                    return n, _PSUB_UNSURE, found
                frame[1] = "body"
                cmd_pos = True
                j += 1
                continue
            if depth == 0:
                if closing:
                    return j + 1, _PSUB_OK, found
                return n, _PSUB_UNSURE, found
            depth -= 1
            cmd_pos = True  # ``(…) esac`` / ``f() case``: bash keeps going
            j += 1
            continue
        if ch in "<>" and text[j + 1 : j + 2] == "(":
            # An operand process substitution (or the start of a word): its
            # own body is read whole but not reported (out of this fix's
            # scope); redirect bodies nested inside it are.
            end, status = _psub_word_end(text, j, found, read)
            if status != _PSUB_OK:
                return n, status, found
            j = end
            cmd_pos = False
            continue
        if ch in "<>" or ch == "&":
            m = _PSUB_REDIRECT_OP_RE.match(text, j)
            op = m.group(0) if m else ch
            if op in ("<<", "<<-"):
                opener = heredoc_opener(text, j)
                if opener is None or opener[0] == HEREDOC_UNREADABLE:
                    return n, _PSUB_UNSURE, found
                pending.append(opener[0])
                j = opener[1]
                continue
            j += len(op)
            while j < n and text[j] in " \t":
                j += 1
            end, status = _psub_word_end(text, j, found, read, redirect=True)
            if status != _PSUB_OK:
                return n, status, found
            j = end
            continue
        # A plain word.
        end, status = _psub_word_end(text, j, found, read)
        if status != _PSUB_OK:
            return n, status, found
        if end == j:
            # A character no branch consumed (stray operator): never loop.
            return n, _PSUB_UNSURE, found
        word = text[j:end]
        j = end
        if frame is not None and frame[1] == "subject":
            frame[1] = "in"
            continue
        if frame is not None and frame[1] == "in":
            if word != "in":
                return n, _PSUB_UNSURE, found
            frame[1] = "pattern"
            continue
        if frame is not None and frame[1] in ("pattern", "pattern_alt"):
            if word == "esac" and frame[1] == "pattern":
                cases.pop()
                cmd_pos = False
            else:
                frame[1] = "inpat"
            continue
        if frame is not None and frame[1] == "inpat":
            # ``a b)`` is not a pattern bash accepts.
            return n, _PSUB_UNSURE, found
        if cmd_pos and word == "esac" and frame is not None and frame[1] == "body":
            # The last arm may end without ``;;`` (``x) cmd; esac``).
            cases.pop()
            cmd_pos = False
            continue
        if word == "case":
            # Recognised in ANY position, not just where bash reads a keyword
            # (after ``time -p``, ``coproc NAME {``, ...): a false start only
            # fails closed (a ``case`` with no ``in`` is ``unsure``), while a
            # missed one would let its pattern's ``)`` end the body early.
            cases.append([depth, "subject"])
            cmd_pos = False
            continue
        cmd_pos = cmd_pos and word in _CMD_POSITION_WORDS
    if pending:
        return n, _PSUB_OPEN, found
    if closing:
        return n, _PSUB_OPEN, found
    if cases or depth:
        return n, _PSUB_UNSURE, found
    return n, _PSUB_OK, found


def _read_dollar(text: str, i: int, word: _RawWord, kind: str) -> int:
    """Consume a ``$…`` form at ``text[i] == '$'`` into ``word``; return next index."""
    n = len(text)
    nxt = text[i + 1 : i + 2]
    if nxt == "(" and text[i + 2 : i + 3] != "(":
        body, j, ok = _read_sub(text, i + 2)
        word.add("sub", body)
        word.broken |= not ok
        return j
    if nxt == "(":
        # $(( arithmetic )) — evaluates to a number, never a path we can know.
        body, j, ok = _read_sub(text, i + 2, heredocs=False)
        word.add("sub", "\x01arith")
        word.broken |= not ok
        return j
    pkind = "pbare" if kind == "bare" else "pdq"
    if nxt == "{":
        end = _match_brace(text, i + 2)
        if end == -1:
            word.broken = True
            return n
        word.parts.append(_Part(pkind, text[i : end + 1]))
        return end + 1
    m = _NAME_RE.match(text, i + 1)
    if m is not None:
        word.parts.append(_Part(pkind, text[i : m.end()]))
        return m.end()
    if nxt and nxt in "@*#?$!-0123456789":
        word.parts.append(_Part(pkind, text[i : i + 2]))
        return i + 2
    word.add(kind, "$")
    return i + 1


def _match_bracket(text: str, i: int) -> int:
    """Index of the ``]`` closing a ``$[`` whose body starts at ``i``; -1 if none.

    Depth-counted so a subscript (``$[a[1]<<2]``) stays inside the span.
    """
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "[":
            depth += 1
        elif text[j] == "]":
            depth -= 1
            if depth == 0:
                return j
    return -1


def _match_brace(text: str, i: int) -> int:
    """Index of the ``}`` closing a ``${`` whose body starts at ``i``; -1 if none.

    Depth- and quote-aware so a nested default (``${A:-${B}}``) stays one form.
    """
    depth = 1
    quote: str | None = None
    j = i
    while j < len(text):
        ch = text[j]
        if quote:
            if ch == quote:
                quote = None
            elif ch == "\\" and quote == '"':
                j += 1
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "\\":
            j += 1
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return -1


_ANSI_ESCAPES = {
    "a": "\a",
    "b": "\b",
    "e": "\x1b",
    "E": "\x1b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "\\": "\\",
    "'": "'",
    '"': '"',
    "?": "?",
}
_ANSI_RE = re.compile(
    r"\\(x[0-9a-fA-F]{1,2}|u[0-9a-fA-F]{1,4}|U[0-9a-fA-F]{1,8}|[0-7]{1,3}|.)", re.S
)


def _decode_ansi_c(body: str) -> str:
    """Decode a ``$'…'`` body the way bash does (the escapes a model emits)."""

    def one(m: re.Match[str]) -> str:
        tok = m.group(1)
        if tok[0] in "xuU" and len(tok) > 1:
            return chr(int(tok[1:], 16))
        if tok[0] in "01234567":
            return chr(int(tok, 8) & 0xFF)
        return _ANSI_ESCAPES.get(tok, "\\" + tok)

    return _ANSI_RE.sub(one, body)


def _ansi_c_end(text: str, i: int) -> int:
    """Index of the closing ``'`` of a ``$'`` body starting at ``i``; -1 if none."""
    j = i
    while j < len(text):
        if text[j] == "\\":
            j += 2
            continue
        if text[j] == "'":
            return j
        j += 1
    return -1


def scan(
    segment: str,
    *,
    heredoc: bool = False,
    spans: list[tuple[int, int]] | None = None,
    decode: Callable[[str], str] = _decode_ansi_c,
) -> tuple[list[_RawWord], list[tuple[str, _RawWord]]]:
    """Split a segment, or tokenize expansion-active heredoc data.

    When requested, spans also expose bare parentheses to the case walker.
    Quote, escape and substitution handling must agree with word expansion.

    Heredoc data has literal quotes/operators/comments but the SAME dollar,
    backtick and escape rules below. Reuse those readers, not another shell
    scanner that could disagree about private-variable references (R19-1).

    ``decode`` reads a ``$'…'`` body. The default raises on a number that is no
    character, and the rating relies on that: it answers HIGH for what it cannot read.
    """
    words: list[_RawWord] = []
    redirects: list[tuple[str, _RawWord]] = []
    cur: _RawWord | None = None
    pending_redirect: str | None = None
    i = 0
    n = len(segment)

    start = 0

    def finish() -> None:
        nonlocal cur, pending_redirect
        if cur is None:
            return
        if spans is not None:
            spans.append((start, i))
        if pending_redirect is not None:
            redirects.append((pending_redirect, cur))
            pending_redirect = None
        else:
            words.append(cur)
        cur = None

    while i < n:
        ch = segment[i]
        if heredoc and ch not in "$\\`":
            if cur is None:
                cur = _RawWord()
            cur.add("sq", ch)
            i += 1
            continue
        if ch.isspace():
            finish()
            i += 1
            continue
        if spans is not None and ch in "()":
            finish()
            spans.append((i, i + 1))
            i += 1
            continue
        if ch in "<>" and segment[i + 1 : i + 2] == "(":
            # Process substitution ``<(…)``/``>(…)``: the body RUNS as a command
            # and the word becomes a /dev/fd path, never a file we write.
            body, j, ok = _read_sub(segment, i + 2)
            if cur is None:
                start = i
                cur = _RawWord()
            cur.parts.append(_Part("proc", body))
            cur.broken |= not ok
            i = j
            continue
        if ch in "<>" or (ch.isdigit() and cur is None and re.match(r"\d+[<>]", segment[i:])):
            # Redirection operator: [n]> [n]>> >| &> <  (and <<, already body-stripped).
            finish()
            m = re.match(r"\d*(>>|>\||>&|>|<<<|<<-?|<&|<>|<)", segment[i:])
            op = m.group(1) if m else ch
            i += m.end() if m else 1
            if op in (">&", "<&"):
                # fd duplication (2>&1) — the target is a descriptor, not a file.
                fd = re.match(r"\s*[\d-]+", segment[i:])
                if fd:
                    i += fd.end()
                    continue
            pending_redirect = op
            continue
        if ch == "&" and segment[i + 1 : i + 2] == ">":
            finish()
            i += 2
            if segment[i : i + 1] == ">":
                i += 1
                pending_redirect = ">>"
            else:
                pending_redirect = ">"
            continue
        if ch == "\\" and segment[i + 1 : i + 2] == "\n":
            i += 2
            continue
        if cur is None:
            start = i
            cur = _RawWord()
        if ch == "'":
            end = segment.find("'", i + 1)
            if end == -1:
                cur.broken = True
                cur.add("sq", segment[i + 1 :])
                i = n
            else:
                cur.add("sq", segment[i + 1 : end])
                i = end + 1
            continue
        if ch == '"':
            j = i + 1
            while j < n and segment[j] != '"':
                c = segment[j]
                if c == "\\" and j + 1 < n:
                    nxt = segment[j + 1]
                    # An escaped char is literal: record it as quoted text so a
                    # later expansion pass never re-reads ``\$`` as a variable.
                    if nxt in '"\\$`':
                        cur.add("sq", nxt)
                    else:
                        cur.add("dq", "\\" + nxt)
                    j += 2
                elif c == "$":
                    j = _read_dollar(segment, j, cur, "dq")
                elif c == "`":
                    end = segment.find("`", j + 1)
                    if end == -1:
                        cur.broken = True
                        j = n
                    else:
                        cur.add("sub", segment[j + 1 : end])
                        j = end + 1
                else:
                    cur.add("dq", c)
                    j += 1
            if j >= n:
                cur.broken = True
            i = j + 1
            continue
        if ch == "\\":
            # Backslash-newline is a line continuation: it vanishes (R7).
            if i + 1 < n and segment[i + 1] != "\n":
                cur.add("sq", segment[i + 1])
            i += 2
            continue
        if not heredoc and ch == "$" and segment[i + 1 : i + 2] == "'":
            # ANSI-C quoting: decoded, then literal (R5).
            end = _ansi_c_end(segment, i + 2)
            if end == -1:
                cur.broken = True
                i = n
            else:
                cur.add("sq", decode(segment[i + 2 : end]))
                i = end + 1
            continue
        if not heredoc and ch == "$" and segment[i + 1 : i + 2] == '"':
            # Locale translation ``$"…"`` behaves as a double-quoted string.
            i += 1
            continue
        if ch == "$":
            i = _read_dollar(segment, i, cur, "bare")
            continue
        if ch == "`":
            end = segment.find("`", i + 1)
            if end == -1:
                cur.broken = True
                i = n
            else:
                cur.add("sub", segment[i + 1 : end])
                i = end + 1
            continue
        cur.add("bare", ch)
        i += 1
    finish()
    if pending_redirect is not None:
        redirects.append((pending_redirect, _RawWord(broken=True)))
    return words, redirects


# ---------------------------------------------------------------------------
# Expansion: a raw word into its text, against the env the child would get
# ---------------------------------------------------------------------------

_DOLLAR_RE = re.compile(r"\$\{([^}]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)|\$([@*#?$!\-0-9])")
#: ``${…`` holding an operator that may assign or replace. Read once per
#: ``}``-free stretch from its FIRST ``${``, which covers every later one: a
#: plain ``\$\{[^}]*[:+?=-]`` rereads the stretch from each unclosed ``${``.
_PARAM_OPERATOR_RE = re.compile(r"(?:\A|\})(?>[^}]*?\$\{)[^}:+?=-]*+[:+?=-]")
_BRACE_DEFAULT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(:?[-=])(.*)$")


@dataclass
class Expanded:
    """One word after expansion, plus what the expansion could not know."""

    text: str
    #: A glob pattern (``fnmatch`` syntax, literals escaped) when the word globs.
    pattern: str | None = None
    #: Human-readable notes for every expansion that produced nothing.
    empty: list[str] = field(default_factory=list)
    #: True when any stretch is unknowable statically (``OPAQUE_MARK`` in text).
    opaque: bool = False
    #: Bodies of command substitutions in the word: they RUN, so they are
    #: resolved as commands too.
    substitutions: list[str] = field(default_factory=list)
    #: Every opaque stretch came from a substitution whose program cannot print
    #: a path climb (``date``, ``uuidgen``…). Lets a timestamped name inside the
    #: session's own scratchpad stay LOW; an arbitrary body could print ``..``.
    opaque_contained: bool = True
    #: Every character came from an unquoted expansion that produced nothing,
    #: so bash drops the word entirely.
    vanished: bool = False
    #: The opaque part is a ``$(mktemp …)`` path: a fresh temp entry (R6).
    temp: bool = False
    #: One proven-successful single-file ``mktemp`` anchored under verified scratchpad.
    scratch_temp: bool = False
    #: One proven-successful mktemp directory; assignment copies preserve the
    #: symbolic component without claiming its random pathname already exists.
    fresh_dir: bool = False
    #: Where each ``$NAME``/``${NAME}`` value landed in ``text`` (and in
    #: ``pattern``): ``(name, text_start, text_end, pattern_start, pattern_end,
    #: quoted)``. A ``for`` list fans a target out by rewriting exactly these
    #: spans — never by searching the text for the variable's VALUE, which
    #: once turned ``$l`` = ``es`` into ``s<fr>sions`` (incident 2026-11-09).
    refs: list[tuple[str, int, int, int, int, bool]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.anchor_host_path()

    def anchor_host_path(self) -> None:
        """Write a word that starts at a Windows drive or share as Guard does.

        WHY HERE. ``startswith("/")`` decides "absolute" all over the walker,
        and ``C:/Users/me`` fails it: the word then read as a name under the
        cwd. Every word passes through this class, so no reader can miss it.
        Nothing is rewritten on a POSIX host (``hostpath.anchor``).
        """
        found = hostpath.anchor(self.text)
        if found is None:
            return
        self.text = found.text
        pattern = None if self.pattern is None else hostpath.anchor(self.pattern)
        moved = 0 if pattern is None else pattern.shift
        if pattern is not None:
            # The ``?`` of an unquoted ``//?/C:/x`` was part of the anchor. With
            # it gone nothing globs, and the word names one path.
            globs = re.search(r"[*?\[]", pattern.text) is not None
            self.pattern = pattern.text if globs else None

        def at(offset: int, shift: int) -> int:
            return offset and max(offset + shift, 0)

        self.refs = [
            (name, at(ts, found.shift), at(te, found.shift), at(ps, moved), at(pe, moved), quoted)
            for name, ts, te, ps, pe, quoted in self.refs
        ]


def _glob_escape(text: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", text)


#: Upper bound on the words one brace expression may produce. Past it the word
#: is opaque: ``{1..100000}`` is not something to enumerate per bash call.
MAX_BRACE_RESULTS = 1024
#: Same bound for the combinations nested literal ``for`` lists fan one word into.
_MAX_FOR_COMBINATIONS = MAX_BRACE_RESULTS
_BRACE_RANGE_RE = re.compile(r"^(-?\d+|[A-Za-z])\.\.(-?\d+|[A-Za-z])(?:\.\.(-?\d+))?$")


def _brace_alternatives(body: str) -> list[str] | None:
    """The alternatives of one ``{…}`` body, or ``None`` when it is not a brace
    expression (bash then leaves it literal: ``{a}``, ``{}``)."""
    m = _BRACE_RANGE_RE.match(body)
    if m:
        a, b, step = m.group(1), m.group(2), m.group(3)
        if a.lstrip("-").isdigit() and b.lstrip("-").isdigit():
            lo, hi = int(a), int(b)
            inc = abs(int(step)) if step else 1
            inc = inc or 1
            count = abs(hi - lo) // inc + 1
            if count > MAX_BRACE_RESULTS:
                raise _TooMany
            rng = range(lo, hi + 1, inc) if lo <= hi else range(lo, hi - 1, -inc)
            return [str(x) for x in rng]
        if a.isalpha() and b.isalpha():
            lo, hi = ord(a), ord(b)
            rng = range(lo, hi + 1) if lo <= hi else range(lo, hi - 1, -1)
            return [chr(x) for x in rng]
        return None
    alts: list[str] = []
    depth = 0
    start = 0
    for k, ch in enumerate(body):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "," and depth == 0:
            alts.append(body[start:k])
            start = k + 1
    if not alts:
        return None
    alts.append(body[start:])
    return alts


class _TooMany(Exception):
    pass


def _brace_expand_text(text: str) -> list[str]:
    """Bash brace expansion over one unquoted text run (``\\x01`` marks atoms)."""
    depth = 0
    open_at = -1
    for k, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                open_at = k
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                alts = _brace_alternatives(text[open_at + 1 : k])
                if alts is None:
                    continue
                head, tail = text[:open_at], text[k + 1 :]
                out: list[str] = []
                for alt in alts:
                    for expanded_alt in _brace_expand_text(alt):
                        for rest in _brace_expand_text(tail):
                            out.append(head + expanded_alt + rest)
                            if len(out) > MAX_BRACE_RESULTS:
                                raise _TooMany
                return out
    return [text]


def _brace_variants(parts: list[_Part]) -> list[list[_Part]] | None:
    """Every part list a word brace-expands to; ``None`` when past the bound.

    Only ``bare`` text takes part in braces. Other parts (quoted text, ``$…``,
    substitutions) are atoms: they are swapped for placeholder characters while
    the brace structure is found, then restored in each variant.
    """
    if not any(p.kind == "bare" and "{" in p.text for p in parts):
        return [parts]
    atoms: list[_Part] = []
    flat: list[str] = []
    for p in parts:
        if p.kind == "bare":
            flat.append(p.text)
        else:
            flat.append(chr(0xE000 + len(atoms)))
            atoms.append(p)
    try:
        texts = _brace_expand_text("".join(flat))
    except (_TooMany, RecursionError):
        return None
    variants: list[list[_Part]] = []
    for t in texts:
        out: list[_Part] = []
        buf = ""
        for ch in t:
            code = ord(ch) - 0xE000
            if 0 <= code < len(atoms):
                if buf:
                    out.append(_Part("bare", buf))
                    buf = ""
                out.append(atoms[code])
            else:
                buf += ch
        if buf:
            out.append(_Part("bare", buf))
        variants.append(out)
    return variants


def _tilde(text: str, home: str) -> tuple[str, bool]:
    """Leading tilde expansion; ``(text, opaque)`` — ``~user`` is unknowable."""
    if not text.startswith("~"):
        return text, False
    head, sep, tail = text.partition("/")
    if head == "~":
        return home + sep + tail, False
    if head in ("~+", "~-"):
        return OPAQUE_MARK + sep + tail, True
    return OPAQUE_MARK + sep + tail, True


def _param(form: str, env: Mapping[str, str], home: str, out: Expanded, depth: int = 0) -> str:
    """Expand one ``$NAME`` / ``${…}`` form; unknowable forms become opaque."""
    if form.startswith("${"):
        inner = form[2:-1]
    else:
        inner = form[1:]
    if inner == "$":
        # POSIX ``$$`` (current shell PID) always expands to non-empty ASCII
        # digits: it can never contain ``/``, ``..``, whitespace, or expand
        # empty, and cannot be reassigned or unset in any POSIX shell.
        out.opaque = True
        return OPAQUE_MARK
    if _NAME_RE.fullmatch(inner):
        value = env.get(inner)
        if value is None or value == "":
            out.empty.append(f"${inner} expanded empty" + ("" if value == "" else " (unset)"))
            return ""
        if TEMP_MARK in value:
            out.temp = True
            scratch_temp = (
                _is_scratch_temp_binding(value)
                and value.count(TEMP_MARK) == 1
                and OPAQUE_MARK not in value
            )
            value = value.replace(TEMP_MARK, OPAQUE_MARK)
            if scratch_temp:
                out.scratch_temp = True
                out.opaque = True
                out.opaque_contained = out.opaque_contained and True
                return value
        # B1: only a walker-minted binding is fresh; a plain value's \x03 is a
        # literal byte (main's reading), never containment.
        authentic = _is_fresh_binding(value)
        fresh = authentic and value.count(FRESH_DIR_MARK) == 1 and OPAQUE_MARK not in value
        if authentic:
            out.fresh_dir = True
            value = value.replace(FRESH_DIR_MARK, OPAQUE_MARK)
        if OPAQUE_MARK in value:
            out.opaque = True
            out.opaque_contained = out.opaque_contained and fresh
        return value
    dm = _BRACE_DEFAULT_RE.match(inner)
    if dm is not None and depth < 4:
        name, op, default = dm.group(1), dm.group(2), dm.group(3)
        current = env.get(name)
        use_default = current is None or (op.startswith(":") and current == "")
        if not use_default and current is not None:
            if OPAQUE_MARK in current:
                out.opaque = True
                out.opaque_contained = False
            return current
        # Bash expands the default word itself: ``$``, a leading ``~`` and
        # nested ``${}`` (S1 — the incident shape was an unset variable plus a
        # fallback). Its quotes are stripped as part of that word.
        raw_words, _ = scan(default.strip() or "''")
        pieces: list[str] = []
        for raw in raw_words or [_RawWord()]:
            sub = expand_one(raw.parts, env, home, depth + 1)
            out.empty.extend(sub.empty)
            out.substitutions.extend(sub.substitutions)
            if sub.opaque:
                out.opaque = True
                out.opaque_contained = out.opaque_contained and sub.opaque_contained
            pieces.append(sub.text)
        value = " ".join(pieces)
        if not value:
            out.empty.append(f"${{{name}{op}…}} expanded empty")
        return value
    # Unsupported operations remain unknown, but they still read their base
    # parameter. Never evaluate a private value to implement the operation.
    # A known indirect NAME can be followed without inventing Bash evaluation.
    base = inner.lstrip("#!")
    name = _NAME_RE.match(base)
    private = False
    if name is not None:
        value = env.get(name.group(), "")
        if inner.startswith("!") and _NAME_RE.fullmatch(value):
            value = env.get(value, "")
        private = CREDENTIAL_MARK in value or _private_reads(
            base[name.end() :], env, home, depth + 1
        )
    out.opaque = True
    out.opaque_contained = False
    return CREDENTIAL_MARK if private else OPAQUE_MARK


def _private_reads(body: str, env: Mapping[str, str], home: str, depth: int) -> bool:
    """Explicit expansion dependencies, not arbitrary program-output dataflow.

    R19-1: a substitution's output stays opaque, but a parsed private read must
    survive on that VALUE. The existing lexer owns comments/body attribution;
    the existing tokenizer owns quotes/escapes. Literal heredoc data and quoted
    symbols are not reads. Nothing here walks or taints an unrelated target.
    """
    if "$" not in body and "`" not in body:
        return False
    parsed = lex(body)
    for (segment, _piped, _op), bodies in zip(parsed.segments, parsed.bodies):
        words, redirects = scan(segment)
        active = words + [raw for op, raw in redirects if op not in ("<<", "<<-")]
        if any(CREDENTIAL_MARK in expand_one(w.parts, env, home, depth).text for w in active):
            return True
        delimiters = [raw for op, raw in redirects if op in ("<<", "<<-")]
        for delimiter, data in zip(delimiters, bodies):
            if any(part.kind != "bare" for part in delimiter.parts):
                continue
            data_words, _ = scan(data, heredoc=True)
            if any(
                CREDENTIAL_MARK in expand_one(w.parts, env, home, depth).text for w in data_words
            ):
                return True
    return False


def expand_one(
    parts: list[_Part], env: Mapping[str, str], home: str, depth: int = 0, broken: bool = False
) -> Expanded:
    """Expand ONE brace variant of a word (tilde, parameters, substitutions)."""
    out = Expanded(text="")
    text_parts: list[str] = []
    pattern_parts: list[str] = []
    globbed = False
    literal_seen = False
    # Lengths of ``text_parts``/``pattern_parts``, kept up to date rather than
    # summed again at every ``$NAME`` of a word made of many.
    text_len = pattern_len = counted = 0
    for index, part in enumerate(parts):
        ref = _param_ref(part.text, env) if part.kind in ("pbare", "pdq") else None
        text_len += sum(map(len, text_parts[counted:]))
        pattern_len += sum(map(len, pattern_parts[counted:]))
        counted = len(text_parts)
        text_at, pattern_at = text_len, pattern_len
        if part.kind in ("sub", "proc"):
            body = part.text.strip()
            out.substitutions.append(part.text)
            if part.kind == "proc":
                # Expands to a /dev/fd path: never a target the command names.
                text_parts.append("/dev/fd/63")
                pattern_parts.append("/dev/fd/63")
                literal_seen = True
                continue
            if body in _EMPTY_BODIES:
                out.empty.append(f"$({body}) expanded empty")
                continue
            out.opaque = True
            out.opaque_contained = out.opaque_contained and _contained_body(body)
            if _is_mktemp(body):
                out.temp = True
            marker = CREDENTIAL_MARK if _private_reads(body, env, home, depth + 1) else OPAQUE_MARK
            text_parts.append(marker)
            pattern_parts.append(marker)
            continue
        if part.kind == "sq":
            text_parts.append(part.text)
            pattern_parts.append(_glob_escape(part.text))
            literal_seen = True
            continue
        if part.kind in ("pbare", "pdq"):
            value = _param(part.text, env, home, out, depth)
            if part.kind == "pdq":
                literal_seen = True
                text_parts.append(value)
                pattern_parts.append(_glob_escape(value))
            else:
                literal_seen = literal_seen or bool(value)
                if any(c in value for c in "*?["):
                    globbed = True
                text_parts.append(value)
                pattern_parts.append(value)
            if ref is not None and value:
                out.refs.append(
                    (
                        ref,
                        text_at,
                        text_at + len(text_parts[-1]),
                        pattern_at,
                        pattern_at + len(pattern_parts[-1]),
                        part.kind == "pdq",
                    )
                )
            continue
        raw = part.text
        if part.kind == "bare" and index == 0:
            raw, opaque = _tilde(raw, home)
            if opaque:
                out.opaque = True
                out.opaque_contained = False
        if part.kind == "dq":
            text_parts.append(raw)
            pattern_parts.append(_glob_escape(raw))
            literal_seen = True
            continue
        literal_seen = literal_seen or bool(raw)
        if any(c in raw for c in "*?["):
            globbed = True
        text_parts.append(raw)
        pattern_parts.append(raw)
    out.text = "".join(text_parts)
    out.pattern = "".join(pattern_parts) if globbed else None
    out.anchor_host_path()
    out.opaque = out.opaque or OPAQUE_MARK in out.text or broken
    if broken:
        out.opaque_contained = False
    out.vanished = not out.text and not literal_seen and not broken
    return out


def _param_ref(form: str, env: Mapping[str, str]) -> str | None:
    """The variable whose value ``form`` expands to verbatim, else ``None``.

    ``$NAME``/``${NAME}``, and ``${NAME:-word}`` while NAME is set (its value
    is used, not the default). Anything else (a default word, ``${#x}``) is
    not a plain reference, so a ``for`` list never rewrites it.
    """
    inner = form[2:-1] if form.startswith("${") else form[1:]
    if _NAME_RE.fullmatch(inner):
        return inner
    dm = _BRACE_DEFAULT_RE.match(inner)
    if dm is not None:
        current = env.get(dm.group(1))
        if current is not None and not (dm.group(2).startswith(":") and current == ""):
            return dm.group(1)
    return None


def _fan_out(exp: Expanded, values: Mapping[str, str]) -> Expanded:
    """``exp`` with every recorded ref to a name in ``values`` rewritten."""
    text, pattern = exp.text, exp.pattern
    # Right to left, so earlier offsets stay valid.
    for name, ts, te, ps, pe, quoted in sorted(exp.refs, key=lambda r: r[1], reverse=True):
        if name not in values:
            continue
        text = text[:ts] + values[name] + text[te:]
        if pattern is not None:
            pattern = (
                pattern[:ps]
                + (_glob_escape(values[name]) if quoted else values[name])
                + pattern[pe:]
            )
    return Expanded(
        text=text,
        pattern=pattern,
        empty=list(exp.empty),
        opaque=exp.opaque,
        opaque_contained=exp.opaque_contained,
        temp=exp.temp,
        fresh_dir=exp.fresh_dir,
    )


def expand_all(word: _RawWord, env: Mapping[str, str], home: str) -> list[Expanded]:
    """Every word ``word`` becomes after brace expansion (R3), each expanded.

    Past :data:`MAX_BRACE_RESULTS` the word is ONE opaque result: unknowable,
    never assumed safe.
    """
    variants = _brace_variants(word.parts)
    if variants is None:
        out = expand_one(word.parts, env, home, broken=True)
        out.opaque = True
        out.opaque_contained = False
        out.empty.append("brace expansion too large to enumerate")
        return [out]
    return [expand_one(v, env, home, broken=word.broken) for v in variants]


def expand(word: _RawWord, env: Mapping[str, str], home: str) -> Expanded:
    """The first brace variant (callers that need one word: program names, cd)."""
    return expand_all(word, env, home)[0]


#: ``((…))`` / ``$((…))`` bodies, and the names an arithmetic body assigns:
#: ``N=1``, ``N+=1`` (any compound op), ``N++``, ``--N``.
#: The name is read from the START of its word, once: a search that may also
#: start at each later letter of a long word is quadratic in the word.
_ARITH_ASSIGN_RE = re.compile(
    r"(?<!\w)(?:(?![A-Za-z_])\w)*+([A-Za-z_]\w*+)\s*+(?:(?:[-+*/%&|^]|<<|>>)?=(?!=)|\+\+|--)"
    r"|(?:\+\+|--)\s*+([A-Za-z_]\w*+)"
)


def _arith_bodies(text: str) -> list[str]:
    """Every ``((…))`` body, left to right (``\\(\\((.*?)\\)\\)`` without the retries).

    Once no ``))`` follows, no later ``((`` closes either, so the scan stops
    instead of reading to the end again from each one.
    """
    bodies: list[str] = []
    start = text.find("((")
    while start != -1:
        end = text.find("))", start + 2)
        if end == -1:
            break
        bodies.append(text[start + 2 : end])
        start = text.find("((", end + 2)
    return bodies


def _arith_assigned(text: str) -> set[str]:
    """Names an arithmetic body (``(( … ))``, ``let`` arguments) assigns."""
    return {a or b for a, b in _ARITH_ASSIGN_RE.findall(text)}


#: Programs whose output is a single path component in normal use, so a
#: substitution of one cannot climb out of the directory it sits in — but only
#: when called with no ``+FORMAT``/path-like argument (S4: ``date +../..``).
def _contained_body(body: str) -> bool:
    """True only for an exact allowlisted call whose output is one component.

    An allowlist, not a blocklist (architect review of the node2 #4104 case):
    rejecting only ``/`` and ``.`` let bare ``date`` / ``id`` (spaces, so an
    unquoted use word-splits into extra unranked paths), ``date +%D`` (prints
    ``/``), ``date -R`` and ``+%e`` (space-padded) through as contained.
    """
    words = body.split()
    if not words:
        return False
    if words[0] not in _CONTAINED_PROGRAMS and words[0] not in _CONTAINED_PROGRAM_PATHS:
        return False
    program, args = hostpath.program_name(words[0]), words[1:]
    if program in ("date", "gdate"):
        formats = [a for a in args if a.startswith("+")]
        # Bare ``date`` prints ``Mon Nov 16 …`` (spaces): never contained.
        if len(formats) != 1 or any(a not in ("-u", "--utc") for a in args if a[0] != "+"):
            return False
        # ``+"%Y%m%d"`` is common; the shell drops the quotes. Any quoted
        # space split the body into a second, non-flag word rejected above.
        return _date_format_contained(formats[0][1:].replace('"', "").replace("'", ""))
    if program == "uuidgen":
        return not args
    if program == "hostname":
        return args in ([], ["-s"])
    if program == "whoami":
        return not args
    # ``id``: a bare call prints ``uid=501(x) gid=… groups=…`` with spaces.
    return len(args) == 1 and args[0] in ("-u", "-g", "-un", "-gn")


def _date_format_contained(fmt: str) -> bool:
    if not fmt:
        return False
    i = 0
    while i < len(fmt):
        if fmt[i] == "%":
            m = _DATE_CONVERSION_RE.match(fmt, i)
            if m is None:
                return False
            i = m.end()
        elif _DATE_LITERAL_RE.fullmatch(fmt[i]):
            i += 1
        else:
            return False
    return True


def _fresh_errexit_scope(command: str) -> bool:
    """Recognize only a straight-line, top-level errexit shell, with for lists.

    `set -e` is NOT effective inside an if/while test, an AND/OR list, a
    negated command or a pipeline. Refuse those shapes rather than pretending
    a failed substitution cannot leave an empty ROOT. This is a containment
    proof, not a general shell-success interpreter.
    """
    parsed = lex(command)
    if parsed.open or any(parsed.bodies) or not parsed.segments:
        return False
    if parsed.segments[0][0].strip() != "set -euo pipefail" or parsed.segments[0][2] not in (
        ";",
        "\n",
    ):
        return False
    forbidden = {
        "set",
        "if",
        "elif",
        "then",
        "else",
        "while",
        "until",
        "case",
        "function",
        "!",
        "trap",
        "return",
        "exit",
        "break",
        "continue",
    }
    for text, _, op in parsed.segments[1:]:
        if op not in ("", ";", "\n"):
            return False
        words, redirects = scan(text)
        if any(op not in (">", ">|", ">>") for op, _ in redirects):
            return False
        for word in words:
            if word.broken:
                return False
            if all(p.kind in ("bare", "sq", "dq") for p in word.parts):
                if "".join(p.text for p in word.parts) in forbidden:
                    return False
            for part in word.parts:
                if part.kind == "bare" and (
                    part.text in forbidden or any(c in part.text for c in "(){}!&|\\")
                ):
                    return False
    return True


def _is_mktemp(body: str) -> bool:
    # Only the default temp-root forms have this legacy anchor. Flags such as
    # -p/-t/-u change the parent or remove freshness entirely; a variable-bearing
    # template cannot be decided by looking for literal slashes in body.split().
    # Explicit session-scratch templates have a separate fail-closed proof.
    return body.strip() in ("mktemp", "mktemp -d", "/usr/bin/mktemp", "/usr/bin/mktemp -d")


# ---------------------------------------------------------------------------
# Walking a command: segments, state, and the destructive programs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoveRelation:
    """Resolved source -> destination relation for a ``mv`` target.

    ``mv`` preserves data unless it clobbers an existing destination or moves a
    protected path out of place. Recording the resolved landing path and
    clobber state lets the pre-filter allow safe non-clobbering moves at LOW
    with zero model calls while giving System 1 explicit move facts whenever a
    move touches a protected path or clobbers an existing destination.
    """

    source_path: str | None
    destination_path: str | None
    landed_path: str | None
    destination_exists: bool | None
    clobber: bool | None
    resolved: bool = False
    #: True when ``resolved`` is False solely because a proven-temp source
    #: (unknown basename) is being moved into a cleanly resolved directory
    #: recorded in ``destination_path`` (after following pre-existing and
    #: same-command symlinks). Keeps fail-closed ``resolved=False`` cases
    #: (opaque destinations, ``..``, opaque links) distinct from resolved
    #: directory moves.
    destination_dir_resolved: bool = False


@dataclass
class Target:
    """A path a command would remove, move away, or overwrite."""

    #: Absolute, normalised path; for a glob/opaque word, the deepest literal
    #: directory above the unknowable part. ``None`` when nothing literal remains.
    path: str | None
    #: ``append`` is a write that destroys nothing (``>>``, ``tee -a``,
    #: ``sqlite3 FILE``, a copy INTO a directory). It is ranked only where the
    #: write itself is the danger: the guard's own evidence (transcripts,
    #: lineage, ask store, ledger) — see ``classify._evidence_reason``.
    #: ``unprotect`` is a recursive write grant / immutable-flag clear that
    #: unlocks a tree for removal (``_unprotected_operands``).
    op: str  # "delete" | "move" | "overwrite" | "clean" | "append" | "unprotect"
    program: str
    pattern: str | None = None
    empty: list[str] = field(default_factory=list)
    opaque: bool = False
    opaque_contained: bool = False
    #: The word is a variable or pipeline input of ``cmd`` or PowerShell. Only the
    #: wording depends on it: nobody typed the substitution that stands for it.
    native_value: bool = field(default=False, repr=False)
    unknown_cwd: bool = False
    #: The word globs its CHILDREN (``dir/*.log``): ``path`` is the directory
    #: the glob lives in, and the directory itself is not removed (Q2).
    glob_children: bool = False
    #: The glob matches every entry of ``path`` (``*``, ``.*``): as good as
    #: removing the directory's contents wholesale.
    glob_all: bool = False
    #: ``find ROOT <selecting predicate> -delete``: removes a SUBSET of ROOT's
    #: descendants, so ROOT is ranked only against CRITICAL ancestry (R6).
    selected: bool = False
    recursive_delete: bool = False
    #: The opaque part is a fresh ``$(mktemp …)`` entry (R6).
    temp: bool = False
    #: A ``..`` follows an unknowable component: the real target is somewhere
    #: ABOVE ``path`` by an unknown amount (S4/S2-5b), so ``path`` must not be
    #: presented to the judge as where the deletion lands.
    climbs: bool = False
    #: The word as WRITTEN has a ``..`` component. ``path`` is normalised
    #: lexically, but the kernel resolves ``..`` physically AFTER following a
    #: link, so ``<pad>/sub/../<id>/asks.jsonl`` with ``sub`` -> a session dir
    #: lands in that session's ask store while ``path`` reads as inside the
    #: pad (review R1-MAJOR-1, PR #3602). ``classify`` therefore decides a
    #: scratchpad exemption for such a word ONLY from where the kernel lands
    #: it (``classify._kernel_reason``), never from ``path``.
    dotdot: bool = False
    #: The absolute but UN-normalised join of the word (``None`` for a glob or
    #: opaque word). ``os.path.realpath`` of it resolves ``..`` physically, so
    #: ``classify`` adds that spelling to the ones it judges.
    raw_path: str | None = None
    #: A ``..`` in the word whose physical landing cannot be pinned now (a
    #: component before it is missing or unsearchable, or the ``..`` follows a
    #: glob component): ``path`` is only the lexical reading. ``classify``
    #: keeps any CRITICAL that reading earns but never ranks the target LOW,
    #: not even inside this session's scratchpad, because the missing component
    #: may be created as a link by an earlier part of the same command
    #: (``ln -s <repo>/sub <pad>/n && rm -rf <pad>/n/../.git``). Also set when
    #: the component EXISTS but an earlier part of the command named it — as
    #: an ``ln`` link, a ``mv``/``cp``/``rsync`` destination, or a delete or
    #: creation target — since it may be a different link by then
    #: (``_Walker._unpin_relinked``, review R1-1 on PR #3811).
    unpinned: bool = False
    #: For an ``unpinned`` word: where it lands if every missing component
    #: becomes a directory and every component an earlier ``ln -s``/``cp -s``
    #: of THIS command re-linked to a literal target points there
    #: (:func:`_relinked_landing`). ``classify`` ranks this reading alongside
    #: ``path`` and keeps the worse, so a ``..`` that crosses a link after the
    #: missing part, or follows a re-link into the state root or another
    #: session, stays CRITICAL and the judge is shown that file (review R2-1,
    #: QA Q2-1 on PR #3811). Empty when it equals ``path`` or cannot be built.
    landings: tuple[str, ...] = ()
    # A judge cannot approve a root deliberately hidden for privacy. Keep this
    # distinct from ordinary opaque substitutions that can receive review.
    credential_derived: bool = False
    #: A target spelled through a credential-NAMED variable whose value is a
    #: plain path (``resolve.credential_path``) and that lands at or under that
    #: value: it ranks like the literal path, but every outward reason must
    #: hide the value AND its ancestor directories (review R1 / QA Q2 on PR
    #: #3992), so ``classify`` sanitizes this target's reason with them. The
    #: name is shown; the value never is (``repr=False`` keeps it out of
    #: debug output too).
    credential_name: str | None = None
    credential_value: str | None = field(default=None, repr=False)
    #: ``git worktree remove <path>``: git itself refuses a dirty or primary
    #: checkout unless forced, so the classifier may rank a CLEAN linked
    #: worktree LOW (see ``provenance.clean_linked_worktree``).
    worktree_remove: bool = False
    #: Effective Git cwd (including ``-C``) for exact registration checks.
    worktree_cwd: str | None = None
    #: ``--force``/``-f`` on that removal: git deletes uncommitted work, so the
    #: clean-worktree exemption no longer holds and the ordinary ranking applies.
    forced: bool = False
    #: Double force is narrowly allowed for a verified stale git initialization lock.
    force_count: int = 0
    #: A target only an ALTERNATE parse produces (GNU sed's reading of BSD
    #: ``-i ''``, review M1 on PR #3816): ``classify`` keeps it only when it
    #: ranks CRITICAL, so it can raise a verdict to CRITICAL and never add a
    #: HIGH for what is, under the other reading, the script.
    critical_only: bool = False
    #: A ``touch`` handed to an interpreter (``node``/``python``) running a
    #: script FILE: that script's absolute path. ``classify`` lets a read of a
    #: same-task-tree session's scratch file rank LOW only when the script is
    #: git-tracked (case 7, 2026-11-09: ``node scripts/i18n/ledger-assemble.mjs
    #: --receipt <auditor pad>/…json`` from a sibling lane).
    script: str | None = None
    #: A ``touch`` handed to ``python -c CODE`` whose CODE is proven unable to
    #: write, delete, rename or run anything (:func:`python_code_read_only`,
    #: :meth:`_Walker._inline_read_only`). Like ``script``, it lets ``classify``
    #: rank a read of a same-task-tree session's scratch LOW (incident
    #: 2026-11-13); it never lowers a delete, a write or a stranger's pad.
    read_only_code: bool = False
    #: A ``touch`` handed to ``python -c CODE`` that ``read_only_code`` did
    #: NOT prove (``_python_inline_code``): #3918's proof refused the code or
    #: could not pin the interpreter, so ``classify._tree_read`` gives it no
    #: lineage credit either (convergence of #3906 with #3918).
    unproven_code: bool = False
    #: Why ``unproven_code`` was not proven, when the proof can name it (a
    #: shadowing cwd entry, an unsupported node type). Told to the judge,
    #: never a ranking input: "may run code on it" alone gave it nothing to
    #: weigh (node2 #4108 P2 QA).
    proof_gap: str | None = None
    #: The mention sits in a word the command names as an OUTPUT (``-o``,
    #: ``--out*``, ``--write*``, glued or as the next word): never a read.
    as_output: bool = False
    #: The program may run code this check cannot see on the mention (a
    #: ``sed`` with ``e``/``s///e``/``-f``, ``_sed_executes``): never a read,
    #: so ``classify._tree_read`` gives it no lineage credit (QA Q2, #3906).
    executes: bool = False
    #: The mention is the value of an environment assignment, inline
    #: (``A=<p> cmd``) or an ``env`` operand (``env A=<p> cmd``): that NAME.
    #: Told to the judge, never a ranking input (PR #3906 round 1, case C).
    assigned: str | None = None
    #: A ``write`` (or ``bulk``) touch that lands a whole TREE under ``path``
    #: (recursive ``cp``/``rsync``, ``ditto``, ``tar -x``/``unzip``, a git
    #: work-tree write). ``classify._bulk_reason`` ranks one whose destination
    #: is the state root, or an ancestor it could land a state root's children
    #: through, CRITICAL (PR #4383 review S-12): such a copy can plant
    #: ``team_bridge/responders.yaml`` or ``guardrails/`` without either name
    #: ever appearing in the command.
    bulk: bool = False
    #: For a ``bulk`` touch: the names that land DIRECTLY in ``path``
    #: (``rsync -a ~/x/team_bridge D`` → ``("team_bridge",)``), or ``None`` when
    #: they cannot be known from the command (a trailing-slash/contents copy,
    #: ``ditto``, an archive, a checkout, ``--parents``/``--relative`` with an
    #: unknowable first component, or a destination that will BE the copy).
    bulk_names: tuple[str, ...] | None = None
    #: Resolved source -> destination relation for ``op == "move"`` (``mv``).
    move_relation: MoveRelation | None = None

    def __post_init__(self) -> None:
        # Targets are also built outside the walker, from tool arguments and
        # Python literals. ``classify`` compares every one of them with ``/``
        # rooted names, so none may arrive in the host's own spelling.
        if self.path is not None:
            self.path = hostpath.internal(self.path)
        if self.raw_path is not None:
            self.raw_path = hostpath.internal(self.raw_path)
        if self.pattern is not None:
            self.pattern = hostpath.internal(self.pattern)


@dataclass(frozen=True)
class Creation:
    """A directory a command may CREATE, for the provenance ledger.

    WHY. The dangerous-delete guard ranks ``~/<name>`` and repository roots
    HIGH, which used to refuse an agent cleaning up the rig directories and
    worktrees it had made itself. The ledger (``guardrails/provenance.py``)
    remembers what a session created so a later delete of exactly that can rank
    LOW. Only literal, statically known paths qualify: a glob or substitution
    could name anything, and a creation record must never be a guess.

    ``path`` is an exact directory (``mkdir``, ``git worktree add``,
    ``git clone``). For ``mktemp -d TEMPLATE`` the name is random, so ``path``
    is ``None`` and ``parent``/``pattern`` describe where to look: the ledger
    snapshots the matches before the call and records only new ones after it.
    """

    #: ``symlink`` is the link ENTRY ``ln -s[f] SRC LINK`` makes, never the
    #: directory it points at (see ``provenance.owned_link``).
    kind: str  # "mkdir" | "mktemp" | "worktree" | "clone" | "symlink"
    path: str | None = None
    parent: str | None = None
    pattern: str | None = None
    #: A worktree can be created outside its repo. History needs the Git
    #: base for this candidate, not a guess from the destination's parent.
    worktree_cwd: str | None = None


@dataclass(frozen=True)
class _LoopCwd:
    """A verified logical cd driven by one literal loop binding.

    The cwd fan deduplicates directories and can include a cross product. Keep
    the original expression instead: only the very same binding (list identity,
    not a possibly rebound variable name) may supply its iteration value.
    """

    variable: str
    binding: list[str]
    word: Expanded
    previous: str | None


@dataclass
class _State:
    env: dict[str, str]
    cwd: str | None
    home: str
    private_cwd: bool = False
    #: ``set -P`` / ``set -o physical``: every later ``cd`` resolves ``..``
    #: physically, as ``cd -P`` does (review R2-MINOR-2).
    physical: bool = False
    #: The cwd of every LATER iteration of the enclosing ``for`` after a
    #: ``cd $VAR`` (``cwd`` holds the first). See ``_Walker._cwd_fan_for``.
    #: Read ONLY to record creations, never to rank a delete.
    cwd_fan: tuple[str, ...] = ()
    cwd_loop: _LoopCwd | None = None
    #: A ``cd`` of the enclosing ``for`` lands somewhere this walk cannot
    #: name in some LATER iteration, while ``cwd`` (iteration 1) is still
    #: known. ``_add`` then ranks a relative word at ``cwd`` AND as an
    #: unresolved target. See ``_Walker._cd``.
    cwd_later_unknown: bool = False
    #: ``OLDPWD`` holds a cwd that was ``cwd_later_unknown`` when a later
    #: ``cd`` left it, so ``cd -`` re-enters iteration-dependent ground even
    #: though that ``cd`` cleared the flag (review R2-m1, PR #3964).
    oldpwd_later_unknown: bool = False
    #: The fan ``cwd_fan`` held when the last ``cd`` left it, i.e. every later
    #: iteration's ``OLDPWD``. ``cd -`` / ``cd "$OLDPWD"`` restore it as the
    #: fan (review R3-M1, PR #3964: ``(cd $r; cd /tmp; cd -; rm -rf
    #: .local-operator)`` lost the ``~`` iteration and ranked LOW).
    oldpwd_fan: tuple[str, ...] = ()
    #: Path-valued credential variables (value -> NAME), see
    #: ``credential_path``. Kept so a target that merely CONTAINS such a value
    #: can be told apart from one that stays inside it (``_target``).
    credential_paths: dict[str, str] = field(default_factory=dict)
    #: ``PWD``/``OLDPWD`` made read-only (``readonly``, ``declare -r`` …).
    #: Bash still moves the shell on ``cd`` but cannot rewrite a frozen
    #: variable, so the walk must not either (see ``_Walker._freeze``).
    frozen: frozenset[str] = frozenset()
    #: ``set -r``: restricted mode, in which bash refuses every later
    #: ``cd``/``pushd``/``popd`` (it cannot be turned off again).
    restricted: bool = False


def kernel_path(raw: str | None) -> str | None:
    """Where the kernel lands ``raw`` (absolute, un-normalised), resolving
    ``..`` AFTER links as path lookup does; ``None`` if that is unknowable.

    ``os.path.realpath`` of the nearest EXISTING ancestor, plus the remaining
    components. Those must hold no ``..``: below a missing directory the
    lookup itself fails, and a guess there must not grant an exemption
    (so ``mkdir -p <pad>/n && rm -f <pad>/n/../x`` is judged unknowable at
    check time, before ``n`` exists — deliberately).
    """
    if not raw or not raw.startswith("/") or "\x00" in raw or OPAQUE_MARK in raw:
        return None
    parts = [c for c in raw.split("/") if c and c != "."]
    for cut in range(len(parts), -1, -1):
        head = "/" + "/".join(parts[:cut])
        try:
            exists = os.path.lexists(head) if cut == len(parts) else os.path.isdir(head)
        except (OSError, ValueError):
            exists = False
        if not exists:
            continue
        rest = parts[cut:]
        if ".." in rest:
            return None
        try:
            return os.path.join(os.path.realpath(head), *rest)
        except (OSError, ValueError):
            return None
    return None


def physical_path(raw: str) -> str | None:
    """Where ``rm``/``>``/``mv`` act on the absolute word ``raw``: every ``..``
    applied AFTER the links before it are followed, the FINAL component kept
    as written (``rm`` removes a trailing link itself, not what it points at;
    the trailing-slash form is covered by ``classify._spellings`` adding the
    ``realpath``). ``None`` when a component before a ``..`` cannot be
    resolved (missing, unsearchable).

    WHY. ``os.path.normpath`` collapses ``..`` lexically, but path lookup does
    not: with ``~/other/sl -> <repo>/subdir``, ``~/other/sl/../.git`` IS
    ``<repo>/.git``, while normpath reads ``~/other/.git``. Ranking the lexical
    form let any CRITICAL or HIGH target be reached at LOW through a link plus
    ``..`` (security review on PR #3802). A word with no ``..`` cannot differ,
    so it keeps the lexical form; one whose physical landing is the same place
    keeps the spelling it was written with, so reasons and provenance read as
    the agent wrote them.
    """
    lexical = os.path.normpath("/" + raw.lstrip("/"))
    if ".." not in raw.split("/"):
        return lexical
    head, _sep, last = raw.rstrip("/").rpartition("/")
    if last == "..":
        # ``sl/..`` names the parent of what ``sl`` resolves to.
        physical = kernel_path(raw)
    else:
        parent = kernel_path(head or "/")
        physical = None if parent is None else os.path.join(parent, last)
    if physical is None:
        return None
    try:
        same = os.path.realpath(os.path.dirname(lexical)) == os.path.realpath(
            os.path.dirname(physical)
        ) and os.path.basename(lexical) == os.path.basename(physical)
    except (OSError, ValueError):
        same = False
    return lexical if same else os.path.normpath(physical)


def _physical(text: str, cwd: str | None) -> tuple[str | None, bool, bool]:
    """``(absolute path, cwd_was_unknown, unpinned)`` for a word's text, ``..``
    resolved the way the kernel resolves it (:func:`physical_path`).

    ``unpinned``: the word has a ``..`` whose physical landing cannot be known
    now (a component before it is missing or unsearchable — it may be created
    as a link by an earlier part of this very command). ``path`` is then the
    lexical reading, so a protected name it spells is still caught, and the
    caller must not let that reading earn a LOW (``Target.unpinned``). So is a
    ``C:name`` word on Windows (:func:`hostpath.ambiguous_drive`).
    """
    if hostpath.ambiguous_drive(text):
        return os.path.normpath(text), False, True
    text = hostpath.internal(hostpath.rooted(text, cwd))
    if text.startswith("/"):
        raw = text
    elif cwd is None:
        return None, True, False
    else:
        raw = os.path.join(cwd, text)
    path = physical_path(raw)
    if path is None:
        return os.path.normpath("/" + raw.lstrip("/")), False, True
    return path, False, False


#: Links :func:`_relinked_landing` follows in ONE walk, in total, before it
#: gives up — Linux's MAXSYMLINKS (macOS stops at 32), after which the kernel
#: itself fails the lookup with ELOOP. A bound on nesting alone was not enough:
#: ``l_k -> l_{k+1}/../l_{k+1}`` resolved each sibling again at every level, so
#: 16 planted links took ~20 s and 24 would take hours, before and outside the
#: judge timeout (review R3-2, PR #3811).
_MAX_RELINK_HOPS = 40


def _relinked_landing(
    raw: str,
    links: Mapping[str, str],
    *,
    follow_last: bool = False,
    memo: dict[str, str] | None = None,
) -> str | None:
    """Where the kernel lands the absolute, un-normalised ``raw`` if every
    MISSING component becomes a directory and each component in ``links``
    (physical link path -> literal target, ``_Walker.link_targets``) is the
    symlink an earlier part of this command made. ``None`` past a link loop.

    WHY. ``physical_path`` cannot pin a ``..`` after a component that is
    missing or re-linked, and its lexical fallback collapses EVERY ``..``,
    including one that comes after an existing link further on:
    ``rm -f <pad>/nope/../slk/../config.yml`` with ``slk -> <state>/secrets``
    reads as ``<pad>/config.yml`` while the kernel, once ``nope`` exists,
    removes ``<state>/config.yml`` (review R2-1, PR #3811). Walking the word
    one component at a time — dropping only each ``<missing>/..`` pair,
    following existing links and literal re-links as lookup does — gives the
    landing the command produces in its ordinary reading. A re-link whose
    target cannot be known (``mv``, ``cp -a``, a variable) is not in
    ``links``, so it reads as what is on disk now; the target stays unpinned
    and is never ranked below HIGH, which is the conservative answer there.
    ``follow_last``: resolve the final component too (a link's own target).
    ``memo`` (link path -> where it resolves) is valid only while ``links``
    and the filesystem are unchanged; the walker clears its copy whenever
    ``link_targets`` changes. ``None`` too once :data:`_MAX_RELINK_HOPS`
    links were followed: unknown, which ranks HIGH (CRITICAL if the lexical
    reading is), the fail-closed answer for a lookup the kernel refuses too.
    """
    return _relinked_walk(raw, links, follow_last, [_MAX_RELINK_HOPS], {} if memo is None else memo)


def _relinked_walk(
    raw: str, links: Mapping[str, str], follow_last: bool, budget: list[int], memo: dict[str, str]
) -> str | None:
    """One :func:`_relinked_landing` walk; ``budget`` is shared by every
    recursive call of it, so the total number of links followed is bounded."""
    comps = [c for c in raw.split("/") if c not in ("", ".")]
    cur = "/"
    for k, comp in enumerate(comps):
        if comp == "..":
            cur = os.path.dirname(cur)
            continue
        nxt = os.path.join(cur, comp)
        if k == len(comps) - 1 and not follow_last:
            return nxt
        pointee = links.get(nxt)
        if pointee is None:
            try:
                pointee = os.readlink(nxt) if os.path.islink(nxt) else None
            except OSError:
                pointee = None
        if pointee is None:
            # A directory, a file, or missing: missing reads as a directory.
            cur = nxt
            continue
        resolved = memo.get(nxt)
        if resolved is None:
            budget[0] -= 1
            if budget[0] < 0:
                return None
            resolved = _relinked_walk(
                pointee if pointee.startswith("/") else os.path.join(cur, pointee),
                links,
                True,
                budget,
                memo,
            )
            if resolved is None:
                return None
            memo[nxt] = resolved
        cur = resolved
    return cur


def _physical_pattern(pattern: str) -> tuple[str, bool]:
    """``(pattern, unpinned)``: an absolute glob with its LITERAL directory
    prefix resolved by :func:`physical_path` (bash's expansion opens
    ``sl/../`` through the link, so ``~/other/sl/../.wor*`` matches
    ``<repo>/.worktrees``). A ``..`` AFTER a glob component (``*/../x``) cannot
    be pinned before expansion: the lexical form is kept for the CRITICAL
    name checks and the result is ``unpinned``."""
    parts = pattern.split("/")
    cut = next((k for k, part in enumerate(parts) if _GLOB_CHARS.search(part)), len(parts))
    prefix, rest = "/".join(parts[:cut]) or "/", parts[cut:]
    if ".." in rest:
        return os.path.normpath(pattern), True
    resolved = physical_path(prefix)
    if resolved is None:
        return os.path.normpath(pattern), True
    return os.path.normpath(os.path.join(resolved, *rest)), False


def _absolute(text: str, cwd: str | None) -> tuple[str | None, bool]:
    """``(absolute path, cwd_was_unknown)`` for a word's text: ``..`` resolved
    physically where it can be (:func:`_physical`), lexically otherwise."""
    path, unknown, _unpinned = _physical(text, cwd)
    return path, unknown


def _logical(text: str, cwd: str | None) -> str | None:
    """A LOGICAL ``cd``'s destination: bash (and zsh, ``sh``) canonicalise
    ``..`` lexically BEFORE ``chdir``, so ``cd ~/other/sl/..`` really lands in
    ``~/other`` even when ``sl`` is a link (measured 2026-11-11, ``pwd -P``).
    This is the one place a lexical collapse matches the kernel."""
    text = hostpath.internal(hostpath.rooted(text, cwd))
    if text.startswith("/"):
        return os.path.normpath("/" + text.lstrip("/"))
    return None if cwd is None else os.path.normpath(os.path.join(cwd, text))


def _joined(text: str, cwd: str | None) -> str | None:
    """The absolute join of ``text`` WITHOUT normalising: ``..`` survives so
    ``realpath`` can resolve it physically (see ``Target.raw_path``)."""
    text = hostpath.internal(hostpath.rooted(text, cwd))
    if text.startswith("/"):
        return text
    return None if cwd is None else os.path.join(cwd, text)


def _credential_spellings(value: str) -> set[str]:
    """Lexical and physical spellings of a credential path value (no trailing ``/``)."""
    norm = os.path.normpath(value)
    head, tail = os.path.split(norm)
    return {norm, os.path.realpath(norm), os.path.join(os.path.realpath(head), tail)}


def _credential_paths_in(exp: Expanded, credential_paths: Mapping[str, str]) -> list[str]:
    """The credential path values ``exp`` actually REFERENCES, longest first.

    WHY (review R2-1 on PR #3992). A plain ``value in exp.text`` test also
    caught literal words that merely EXTEND the key's path:
    ``rm -f ~/keys/sa.json.bak`` with ``GOOGLE_APPLICATION_CREDENTIALS`` =
    ``~/keys/sa.json`` was rebuilt with ``CREDENTIAL_MARK`` and refused for
    good, blocking the key-rotation cleanup this route exists to allow. A word
    spelled by the user discloses nothing the user did not type, so only a
    value that some ``$NAME``/``${NAME}`` expansion put into the word counts:
    a value occurrence lying wholly inside one ``refs`` span.

    Matching the SPAN, not the variable's name, keeps every propagated copy
    covered without tracking taint through each binding site: ``D="$VAR"``,
    ``export D=...``, a ``for`` list or a ``read`` all leave ``$D``'s span
    holding the value text. The cost is fail-closed: a variable the user bound
    to a LITERAL string containing the value is treated like a copy.
    ``${VAR%…}``-style operators never reach here with the value intact; they
    expand to ``CREDENTIAL_MARK`` upstream.
    """
    found = []
    for value in credential_paths:
        for _name, start, end, *_rest in exp.refs:
            if value in exp.text[start:end]:
                found.append(value)
                break
    return sorted(found, key=len, reverse=True)


def _masked_credential_text(exp: Expanded, credential_paths: Mapping[str, str]) -> str:
    """``exp.text`` with every credential path value it REFERENCES replaced by
    ``CREDENTIAL_MARK`` — the text base 33c331e3 produced for that word.

    WHY (review R3-1 on PR #3992). ``eval``, ``sh -c`` and a herestring fed to
    a shell RE-PARSE expanded text. The re-parse sees the value as literal text
    with no ``refs`` span, so ``_credential_paths_in`` cannot find it and the
    inner walk would rank, and print, the value's directories. Callers mask the
    value (or take the opaque route) BEFORE the text leaves the word.
    """
    text = exp.text
    for value in _credential_paths_in(exp, credential_paths):
        text = text.replace(value, CREDENTIAL_MARK)
    return text


def _target(exp: Expanded, op: str, program: str, state: _State) -> Target:
    """Build the :class:`Target` for ``exp``, keeping credential path values private.

    WHY (review R1 / QA Q2 on PR #3992). ``credential_path`` lets a
    path-valued credential variable resolve like a literal so its old key file
    can be cleaned up. That is only safe while the target stays INSIDE the
    value's own subtree: ``"$VAR/.."``, ``"$VAR"*`` (a glob whose literal
    directory is the value's parent), ``/x/$VAR`` or a link out of it would
    otherwise rank, and print, a directory that ENCLOSES the private path. Any
    such word is rebuilt exactly as before the change, with the value replaced
    by ``CREDENTIAL_MARK``: opaque, ``credential_derived``, refused without
    naming a path. A word that stays inside is tagged with the variable's NAME
    and value so ``classify`` can scrub the value's ancestors from its reason.
    """
    found = _credential_paths_in(exp, state.credential_paths)
    if not found:
        return _plain_target(exp, op, program, state)
    value = found[0]
    target = _plain_target(exp, op, program, state)
    rest = exp.text[len(value) :]
    spellings = _credential_spellings(value)
    inside = (
        len(found) == 1
        and exp.text.startswith(value)
        and (rest == "" or rest.startswith("/"))
        and ".." not in rest.split("/")
        and not target.unpinned
        and not target.landings
        and target.path is not None
        and any(
            target.path.rstrip("/") == s or target.path.startswith(s.rstrip("/") + "/")
            for s in spellings
        )
    )
    if not inside:
        masked = exp.text
        for v in found:
            masked = masked.replace(v, CREDENTIAL_MARK)
        return _plain_target(
            dataclasses.replace(
                exp, text=masked, pattern=None, opaque=True, opaque_contained=False
            ),
            op,
            program,
            state,
        )
    target.credential_name = state.credential_paths[value]
    target.credential_value = value
    return target


def _is_bounded_temp(text: str, *, temp: bool, opaque: bool, empty: Sequence[str]) -> bool:
    """True only when ``text`` is anchored at a single leading ``$(mktemp …)``
    component (``OPAQUE_MARK`` or ``OPAQUE_MARK/...``) with no second opaque
    marker, no ``..`` traversal, and no empty expansions (review S-2).
    """
    if not (temp and opaque and text.startswith(OPAQUE_MARK) and not empty):
        return False
    if text.count(OPAQUE_MARK) != 1:
        return False
    tail = text[len(OPAQUE_MARK) :]
    return (not tail or tail.startswith("/")) and ".." not in text.split("/")


_MKTEMP_CRITICAL_ROOTS = frozenset(
    {
        "/System",
        "/Users",
        "/Applications",
        "/Library",
        "/usr",
        "/etc",
        "/var",
        "/bin",
        "/sbin",
        "/private/etc",
        "/private/var",
        "/root",
        "/dev",
        "/proc",
        "/sys",
        "/boot",
        "/opt",
        "/lib",
        "/lib64",
    }
)
_MKTEMP_PROTECTED_SUBTREES = (
    "/System",
    "/etc",
    "/private/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/Library/LaunchDaemons",
    "/Library/LaunchAgents",
    "/dev",
    "/proc",
    "/sys",
    "/boot",
    "/lib",
    "/lib64",
    "/root",
)
_MKTEMP_CREDENTIAL_DIRNAMES = (".ssh", ".aws", ".gnupg")


def _mktemp_norm_cmp(path: str, *, fold: bool) -> str:
    norm = path.rstrip("/") or "/"
    return norm.casefold() if fold else norm


def _mktemp_same_or_under(path: str, root: str, *, fold: bool) -> bool:
    p = _mktemp_norm_cmp(path, fold=fold)
    r = _mktemp_norm_cmp(root, fold=fold)
    if r == "/":
        return True
    return p == r or p.startswith(r + "/")


def _is_safe_non_scratch_mktemp_parent(
    parent: str,
    state: _State,
    linked: Collection[str],
) -> bool:
    """Fail-closed gate permitting same-directory single-file ``mktemp`` pinning.

    Why: POSIX atomic replacement (``tmp=$(mktemp "$dir/.tmp.XXXXXX"); ...; mv "$tmp" "$dir/file"``)
    must create the temp file in the destination directory for same-filesystem ``rename(2)``.
    Without pinning ``parent``, ``"$tmp"`` collapses to bare ``OPAQUE_MARK``, which resolves
    against ``$HOME`` when ``cwd == $HOME`` and triggers a false ``CRITICAL`` block. This gate
    pins ONLY verified non-symlink user/project directories outside ``$HOME`` itself, its
    ancestors, ``.local-operator`` state roots, credential dirs, ``.git``, OS critical
    roots/subtrees, and installed ``lop`` generations.
    """
    if (
        not parent
        or not os.path.isabs(parent)
        or ".." in parent.split("/")
        or "\x00" in parent
        or "\n" in parent
        or "\r" in parent
        or OPAQUE_MARK in parent
        or CREDENTIAL_MARK in parent
    ):
        return False

    fold = os.name == "nt" or sys.platform == "darwin" or hostpath.active()
    parent_norm = parent.rstrip("/") or "/"
    if parent in state.credential_paths or any(
        _mktemp_same_or_under(parent_norm, cp, fold=fold) for cp in state.credential_paths if cp
    ):
        return False

    try:
        if not os.path.isdir(parent_norm) or os.path.realpath(parent_norm) != parent_norm:
            return False
    except OSError:
        return False

    if any(_mktemp_same_or_under(parent_norm, p, fold=fold) for p in linked if p):
        return False

    if hostpath.is_root(parent_norm) or hostpath.is_unmapped(parent_norm):
        return False

    raw_homes: set[str] = set()
    for candidate in (state.home, state.env.get("HOME")):
        if candidate:
            raw_homes.add(candidate)
    try:
        expanded_home = os.path.expanduser("~")
    except Exception:
        expanded_home = ""
    if expanded_home and expanded_home != "~" and os.path.isabs(expanded_home):
        raw_homes.add(expanded_home)

    real_homes: set[str] = set()
    for home in raw_homes:
        try:
            real_home = os.path.realpath(home).rstrip("/") or "/"
        except OSError:
            real_home = home.rstrip("/") or "/"
        if _mktemp_same_or_under(real_home, parent_norm, fold=fold) or _mktemp_same_or_under(
            home, parent_norm, fold=fold
        ):
            return False
        real_homes.add(real_home)

    if any(
        (part.casefold() if fold else part) == ".local-operator" for part in parent_norm.split("/")
    ):
        return False

    # Imported lazily to avoid circular imports with classify/paths/update.
    from local_operator.paths import config_dir
    from local_operator.update import generations_dir, stable_root

    state_roots_raw: list[str] = [str(config_dir())]
    override_cfg = state.env.get("LOCAL_OPERATOR_CONFIG_DIR")
    if override_cfg:
        state_roots_raw.append(override_cfg)
    for rh in real_homes:
        state_roots_raw.append(os.path.join(rh, ".local-operator"))

    for sr_raw in state_roots_raw:
        if not sr_raw:
            continue
        sr_in = hostpath.internal(sr_raw)
        try:
            sr_real = os.path.realpath(sr_in)
        except OSError:
            sr_real = sr_in
        for sr in (sr_in, sr_real):
            if _mktemp_same_or_under(parent_norm, sr, fold=fold) or _mktemp_same_or_under(
                sr, parent_norm, fold=fold
            ):
                return False

    for rh in real_homes:
        for cname in _MKTEMP_CREDENTIAL_DIRNAMES:
            cdir_in = os.path.join(rh, cname)
            try:
                cdir_real = os.path.realpath(cdir_in)
            except OSError:
                cdir_real = cdir_in
            for cdir in (cdir_in, cdir_real):
                if _mktemp_same_or_under(parent_norm, cdir, fold=fold) or _mktemp_same_or_under(
                    cdir, parent_norm, fold=fold
                ):
                    return False

    if any(part.casefold() == ".git" for part in parent_norm.split("/")):
        return False

    parent_cmp = _mktemp_norm_cmp(parent_norm, fold=fold)
    host_sys_roots = hostpath.system_roots()
    critical_exact = {_mktemp_norm_cmp(r, fold=fold) for r in _MKTEMP_CRITICAL_ROOTS} | {
        _mktemp_norm_cmp(r, fold=fold) for r in host_sys_roots
    }
    if parent_cmp in critical_exact:
        return False

    # Protect Windows system subtrees (C:\Windows\System32, C:\Program Files\...,
    # C:\ProgramData\...) while keeping /<drive>/Users exact-only (mirroring POSIX
    # /Users so C:\Users\alice\Desktop remains eligible while C:\Users is blocked).
    windows_protected_subtrees = tuple(
        r
        for r in host_sys_roots
        if not re.fullmatch(r"/[a-z]/users", _mktemp_norm_cmp(r, fold=True))
    )
    if any(
        _mktemp_same_or_under(parent_norm, sub, fold=fold)
        for sub in (*_MKTEMP_PROTECTED_SUBTREES, *windows_protected_subtrees)
    ):
        return False

    for inst_raw in (str(stable_root()), str(generations_dir())):
        if not inst_raw:
            continue
        inst_in = hostpath.internal(inst_raw)
        try:
            inst_real = os.path.realpath(inst_in)
        except OSError:
            inst_real = inst_in
        for inst in (inst_in, inst_real):
            if _mktemp_same_or_under(parent_norm, inst, fold=fold) or _mktemp_same_or_under(
                inst, parent_norm, fold=fold
            ):
                return False

    return True


def _is_scratch_bounded_temp(
    text: str,
    *,
    temp: bool,
    opaque: bool,
    opaque_contained: bool,
    empty: Sequence[str],
) -> bool:
    """True only when ``text`` is a walker-proved single-file ``mktemp`` path
    anchored under an absolute verified scratchpad or safe non-scratch parent
    (``<parent>/OPAQUE_MARK``) with no trailing path components."""
    if not (temp and opaque and opaque_contained and text.startswith("/") and not empty):
        return False
    if text.count(OPAQUE_MARK) != 1 or ".." in text.split("/"):
        return False
    tail = text.partition(OPAQUE_MARK)[2]
    return not tail


def _safe_temp_anchor(state: _State) -> str | None:
    """Resolve a safe temp-root anchor for default ``$(mktemp)`` invocations.

    Returns ``os.path.realpath(tmp_root)`` for
    ``state.env.get("TMPDIR") or tempfile.gettempdir() or "/tmp"``
    ONLY when it is an absolute, ``..``-free path that resolves to or strictly
    inside a genuine OS temp root (``/tmp``, ``/private/tmp``, ``/var/tmp``,
    ``/private/var/tmp``, or ``os.path.realpath(tempfile.gettempdir())`` when
    safe) and lies outside ``state.home``, ``.local-operator`` state roots, and
    ``/``; otherwise returns ``None`` so suspicious/redirected ``TMPDIR`` fails
    closed.
    """
    import tempfile

    raw_tmp = state.env.get("TMPDIR") or tempfile.gettempdir() or "/tmp"
    if (
        not raw_tmp
        or not os.path.isabs(raw_tmp)
        or ".." in raw_tmp.split("/")
        or "\x00" in raw_tmp
        or OPAQUE_MARK in raw_tmp
        or CREDENTIAL_MARK in raw_tmp
    ):
        return None
    try:
        real_tmp = os.path.realpath(raw_tmp)
    except OSError:
        return None
    real_tmp_norm = real_tmp.rstrip("/") or "/"
    if real_tmp_norm == "/" or ".local-operator" in real_tmp_norm.split("/"):
        return None
    real_home_norm: str | None = None
    if state.home:
        try:
            real_home_norm = os.path.realpath(state.home).rstrip("/") or "/"
        except OSError:
            return None
        home_prefix = "/" if real_home_norm == "/" else real_home_norm + "/"
        if real_tmp_norm == real_home_norm or real_tmp_norm.startswith(home_prefix):
            return None

    allowed_roots: list[str] = [
        "/tmp",
        "/private/tmp",
        "/var/tmp",
        "/private/var/tmp",
    ]
    sys_tmp = tempfile.gettempdir()
    if sys_tmp:
        try:
            real_sys_tmp = os.path.realpath(sys_tmp).rstrip("/") or "/"
        except OSError:
            real_sys_tmp = ""
        if (
            real_sys_tmp
            and real_sys_tmp != "/"
            and ".local-operator" not in real_sys_tmp.split("/")
            and (
                real_home_norm is None
                or (
                    real_sys_tmp != real_home_norm
                    and not real_sys_tmp.startswith(
                        "/" if real_home_norm == "/" else real_home_norm + "/"
                    )
                )
            )
        ):
            allowed_roots.append(real_sys_tmp)

    def _in_root(path: str, root: str) -> bool:
        root_norm = root.rstrip("/") or "/"
        if root_norm == "/":
            return False
        return path == root_norm or path.startswith(root_norm + "/")

    if not any(_in_root(real_tmp_norm, root) for root in allowed_roots):
        return None
    return real_tmp


def _sliced_expanded(src: Expanded, val: str, *, allow_temp: bool = False) -> Expanded:
    """Build the ``Expanded`` for a flag's glued value ``val`` sliced from ``src``.

    Propagates ``opaque``, ``opaque_contained`` (never defaulting back to ``True``
    on an uncontained opaque word, review S-1), ``fresh_dir``, and single-marker
    bounded ``temp`` (review S-2).
    """
    opaque = src.opaque or OPAQUE_MARK in val
    # Require ``src.opaque`` so a non-opaque fallback never inherits the
    # dataclass default ``opaque_contained=True``.
    contained = src.opaque and src.opaque_contained
    bounded_temp = (
        allow_temp
        and src.text.count(OPAQUE_MARK) == 1
        and _is_bounded_temp(val, temp=src.temp, opaque=src.opaque, empty=src.empty)
    )
    return Expanded(
        text=val,
        empty=src.empty,
        opaque=opaque,
        opaque_contained=contained,
        temp=bounded_temp,
        fresh_dir=src.fresh_dir and src.opaque and src.opaque_contained,
    )


def _compose_chdirs(chdirs: list[Expanded]) -> list[Expanded]:
    """Compose successive ``git -C`` directories, preserving provenance.

    * Single ``-C`` returns the original ``Expanded`` unchanged (preserving
      ``opaque``, ``opaque_contained``, ``temp``, ``fresh_dir``, ``empty``).
    * Multiple ``-C``s reset at the last statically absolute entry (like
      ``os.path.join``), compose the remaining chain with
      ``opaque_contained=False`` (review S-1), and also emit any later opaque
      candidate independently because it may expand to an absolute path at
      runtime and discard earlier ``-C`` prefixes (review S-3).
    """
    if len(chdirs) == 1:
        return [chdirs[0]]
    start = 0
    for idx, entry in enumerate(chdirs):
        if entry.text.startswith("/"):
            start = idx
    used = chdirs[start:]
    if len(used) == 1:
        return [used[0]]
    joined = os.path.join(*(w.text for w in used))
    composed = Expanded(
        text=joined,
        empty=[name for w in used for name in w.empty],
        opaque=any(w.opaque for w in used) or OPAQUE_MARK in joined,
        opaque_contained=False,
    )
    out = [composed]
    for w in used[1:]:
        if w.text.startswith(OPAQUE_MARK) or (w.opaque and not w.text.startswith("/")):
            out.append(w)
    return out


def _plain_target(exp: Expanded, op: str, program: str, state: _State) -> Target:
    # The word is a path here, so what is left of a host spelling goes too:
    # ``'sessions\\..\\config.yml'`` is three components on Windows.
    ambiguous = hostpath.ambiguous_drive(exp.text)
    text = hostpath.internal(hostpath.rooted(exp.text, state.cwd))
    pattern = None if exp.pattern is None else hostpath.internal(exp.pattern)
    # Belt-and-suspenders: ``OPAQUE_MARK`` (NUL) never occurs in real argv, so
    # any word still carrying it must be treated as opaque and truncated to its
    # literal directory prefix rather than leaking NUL into ``Target.path`` or
    # ``Target.raw_path``.
    opaque = exp.opaque or OPAQUE_MARK in text
    # Never inherit dataclass default ``opaque_contained=True`` when ``opaque``
    # came only from the NUL-leak fallback (review S-1 / R-BLOCKER).
    contained = exp.opaque and exp.opaque_contained
    if exp.fresh_dir:
        # Freshness belongs to ONE whole path component, not to a prefix:
        # `${ROOT}old` may name a pre-existing symlink beside the fresh tree.
        tail = text.partition(OPAQUE_MARK)[2]
        contained = (
            contained
            and text.count(OPAQUE_MARK) == 1
            and text.startswith("/")
            and (not tail or tail.startswith("/"))
        )
    climbs = False
    unpinned = False
    if opaque and OPAQUE_MARK in text:
        # S4: a ``..`` AFTER an unknowable component climbs by an unknown amount
        # from an unknown place; containment is void.
        tail = text[text.index(OPAQUE_MARK) :]
        if ".." in tail.split("/"):
            contained = False
            climbs = True
    glob_children = False
    glob_all = False
    if pattern is not None and not opaque:
        last = text.rstrip("/").rsplit("/", 1)[-1]
        head = text.rstrip("/")[: -len(last)] if last else text
        if not any(c in head for c in "*?["):
            glob_children = True
            glob_all = last in ("*", ".*", "*.*") or set(last) <= {"*", "?"}
    if opaque or pattern is not None:
        # The literal directory above the first unknowable/glob character.
        cut = len(text)
        for marker in (OPAQUE_MARK, "*", "?", "["):
            at = text.find(marker)
            if at != -1:
                cut = min(cut, at)
        literal = text[:cut]
        literal = literal[: literal.rfind("/") + 1] if "/" in literal else ""
        if opaque:
            pattern = None
        path, unknown, unpinned = _physical(literal or ".", state.cwd)
        if pattern is not None:
            base = state.cwd or ""
            pattern = pattern if pattern.startswith("/") else os.path.join(base, pattern)
            pattern, pattern_unpinned = (None, False) if unknown else _physical_pattern(pattern)
            unpinned = unpinned or pattern_unpinned
        raw_path = None
    else:
        path, unknown, unpinned = _physical(text or ".", state.cwd)
        raw_path = _joined(text or ".", state.cwd)
    is_default_temp = _is_bounded_temp(text, temp=exp.temp, opaque=exp.opaque, empty=exp.empty)
    is_scratch_temp = _is_scratch_bounded_temp(
        text,
        temp=exp.temp,
        opaque=exp.opaque,
        opaque_contained=contained,
        empty=exp.empty,
    )
    is_temp = False
    if is_default_temp:
        # ``mktemp`` prints an ABSOLUTE path under the temp directory, so the
        # word is anchored there — not at the cwd the empty literal prefix
        # would otherwise resolve to. Fail closed if TMPDIR points inside
        # $HOME or .local-operator state roots.
        anchor = _safe_temp_anchor(state)
        if anchor is not None:
            path, unknown = anchor, False
            is_temp = True
    elif is_scratch_temp:
        # Path is already resolved from the literal verified scratchpad parent
        # directory above — keep it anchored inside own_scratchpad rather than
        # overwriting with /tmp or falling back to cwd/$HOME.
        is_temp = True
    return Target(
        credential_derived=(
            CREDENTIAL_MARK in exp.text or (state.private_cwd and not text.startswith("/"))
        ),
        path=path,
        op=op,
        program=program,
        pattern=pattern,
        empty=[*exp.empty, hostpath.AMBIGUOUS_DRIVE_NOTE] if ambiguous else list(exp.empty),
        opaque=opaque,
        opaque_contained=contained,
        native_value=native_shell.UNKNOWN_VALUE in exp.substitutions,
        unknown_cwd=unknown,
        glob_children=glob_children,
        glob_all=glob_all,
        temp=is_temp,
        climbs=climbs,
        dotdot=".." in text.split("/"),
        unpinned=(unpinned or ambiguous) and not is_temp,
        raw_path=None if is_temp else raw_path,
    )


@dataclass
class Resolution:
    targets: list[Target] = field(default_factory=list)
    #: The parser met a construct it cannot follow that MAY delete (``eval`` of a
    #: deleting word, an unbalanced quote around one): reasons, for the judge.
    opaque_reasons: list[str] = field(default_factory=list)
    #: An rm/grm invocation lost all its written operands to shell expansion.
    #: Keep this apart from actual targets: no argv entry or path remains.
    vanished_delete_operands: bool = False
    #: Creation candidates from the primary walk. Also checked as protected
    #: writes; only this list is available to the provenance ledger.
    created: list[Creation] = field(default_factory=list)
    #: Paths checked against the guard's own evidence (``<state>/sessions/``,
    #: ``<state>/guardrails/``) by ``classify._touch_reason``. Two shapes, by
    #: ``Target.op``:
    #:
    #: * ``"write"`` — WRITE-SHAPED: every output redirection and the
    #:   destination of a known writer (``ln``, ``rsync``, ``ditto``, ``cp``,
    #:   ``install``, ``tar -x -C``, ``unzip -d``, ``touch``, ``truncate``,
    #:   ``dd of=``, ``perl -i``, ``sqlite3`` without ``-readonly``). With the
    #:   resolver's own destroyed/created targets these rank CRITICAL: they
    #:   are how a forged child session or transcript gets planted (review
    #:   R2-MAJOR-1, QA Q6).
    #: * ``"touch"`` — a path-shaped word handed to a program this resolver
    #:   neither models nor knows to be read-only (``python3 ana.py <path>``).
    #:   What it does with the path is unknowable, so it ranks HIGH and the
    #:   context-free judge (or the operator) can lift it — CRITICAL there
    #:   refused routine transcript analysis with no way through (R3-MAJOR-2).
    #:
    #: Sources (``cp``/``rsync``/``zip``/``tar -c`` inputs) are not touches.
    touched: list[Target] = field(default_factory=list)
    #: Words naming a guard evidence file (``origin.json``, ``transcript.jsonl``
    #: …) handed to a non-read-only program while the working directory is
    #: unresolvable (``cd $(…)``, a glob or CDPATH ``cd``): it may be the one
    #: under ``sessions/``. ``classify`` ranks each HIGH (review R6-MINOR-1).
    blind: list[str] = field(default_factory=list)
    #: The command may make ``**`` recursive (set by ``resolve_command`` from
    #: the raw text; see ``_RECURSIVE_GLOB_RE``). Only then does ``**`` match
    #: any depth (bash's default treats it as ``*``; review round 8, MAJOR-1).
    globstar: bool = False
    #: Literal shutil.rmtree operands; audit candidates, not executable code.
    python_removals: list[str] = field(default_factory=list)
    _wrote: bool = field(default=False, init=False, repr=False, compare=False)
    _touched_read: int = field(default=0, init=False, repr=False, compare=False)

    def wrote(self) -> bool:
        """Whether any :attr:`touched` entry so far is more than a ``"touch"``.

        Asked before every segment, so only the entries added since the last
        time are read (the list only grows): rereading all of them made a long
        ``a; a; a; …`` quadratic.
        """
        if not self._wrote:
            self._wrote = any(t.op != "touch" for t in self.touched[self._touched_read :])
            self._touched_read = len(self.touched)
        return self._wrote


#: Interpreters whose first positional word is a script FILE they run.
#: ``py -3``, ``py -3.12``, ``py -3-64``, ``py -V:3.13``: which Python to start.
_PY_LAUNCHER_VERSION_RE = re.compile(r"-(?:\d[\d.]*(?:-(?:32|64|arm64))?|V:\S+)")
_INTERPRETER_RE = re.compile(r"(?:node|python(?:3(?:\.\d+)?)?)")
#: An option naming an output: ``-o``, ``--out``, ``--output``, ``--outfile``,
#: ``--write``, ``--write-to``… alone (value in the next word) or glued, and
#: the in-place forms ``-i``/``--in-place``/``--inplace`` (review R2-m2): a
#: script told to rewrite its input writes the file it was handed.
_OUTPUT_FLAG_RE = re.compile(r"(?:-o|-i|--out[\w-]*|--write[\w-]*|--in-?place)")
_OUTPUT_GLUED_RE = re.compile(r"(?:-o.|-i.|--out[\w-]*=|--write[\w-]*=|--in-?place=)")


#: CPython's long options (``Python/getopt.c``, 3.12–3.14). The valued one
#: takes its value from the NEXT word only (getopt matches the whole word, so
#: ``--opt=value`` is not this option and fails closed as unknown).
_PY_VALUED_LONG_OPTS = frozenset({"--check-hash-based-pycs"})
_PY_FLAG_LONG_OPTS = frozenset(
    {"--help", "--help-env", "--help-xoptions", "--help-all", "--version"}
)


def _python_inline_code(name: str, words: list[Expanded]) -> bool:
    """Does this ``python`` run inline CODE (``-c``, glued or clustered)?

    WHY (convergence of PR #3906 with #3918, 2026-11-13): #3918 made
    ``python -c`` a PROOF-carrying lane — its CODE is visible, so a read of a
    task-tree pad earns LOW only when :func:`python_code_read_only` proves it
    and the interpreter is pinned (``Target.read_only_code``). #3906's lineage
    credit (``classify._tree_read``) grants LOW to code it cannot see at all
    (``node -e``, a script file); without this flag it also credited an
    UNPROVEN ``python -c`` — a ``write_text``/``unlink`` the proof had just
    refused, or proven code under a repathed interpreter — so #3918's HIGH
    rows ranked LOW on a child's pad. Such a target carries
    ``Target.unproven_code`` and gets no lineage credit.

    Parses the option prefix the way CPython does: ``-c`` (alone, glued
    ``-cCODE`` or clustered ``-Ic``) means inline code; ``-m`` or the first
    non-option word (a script, ``-`` for stdin) ends the scan; ``-W``/``-X``
    take a value. An opaque word in the prefix fails closed (``True``).

    ``words[0]`` must be the INTERPRETER word: callers holding a wrapped argv
    (``env``/``command``/``nice``/``xargs python3 -c …``) slice the wrapper
    prefix off first, or ``python3`` itself reads as a script and ends the
    scan (convergence review m1). Long options (m2): CPython's valued one
    (``--check-hash-based-pycs <mode>``) skips its value, so the mode is not
    taken for a script; the flag-only ones (``--help``, ``--version`` …) are
    stepped over; any OTHER ``--`` word fails closed (``True``) — a spelling
    this table does not model (a ``=`` glued value, a future option) must not
    turn ``-c`` code into a credited script file.
    """
    if not _INTERPRETER_RE.fullmatch(name) or name.startswith("node"):
        return False
    i = 1
    while i < len(words):
        if words[i].opaque:
            return True
        text = words[i].text
        if text == "--" or text == "-" or not text.startswith("-"):
            return False
        if text.startswith("--"):
            if text in _PY_VALUED_LONG_OPTS:
                i += 1  # the value is the next word, never the script
            elif text not in _PY_FLAG_LONG_OPTS:
                return True
        else:
            flags = text[1:]
            for j, ch in enumerate(flags):
                if ch == "c":
                    return True
                if ch == "m":
                    return False
                if ch in "WX":
                    i += j == len(flags) - 1  # the value is the next word
                    break
        i += 1
    return False


def _interpreter_script(name: str, words: list[Expanded], cwd: str | None) -> str | None:
    """The script ``node``/``python`` runs, as an absolute path, else ``None``.

    Only the plain shape ``<interpreter> <script> …``: any option before the
    script (``-m``, ``-c``, ``-e``, ``--require x``) gives ``None``, so the
    caller keeps the conservative ranking rather than guess which word runs.
    """
    if not _INTERPRETER_RE.fullmatch(name) or cwd is None:
        return None
    idx = next((i for i, w in enumerate(words) if hostpath.program_name(w.text) == name), None)
    if idx is None or idx + 1 >= len(words):
        return None
    word = words[idx + 1]
    if word.opaque or word.pattern is not None or not word.text or word.text.startswith("-"):
        return None
    return os.path.normpath(os.path.join(cwd, os.path.expanduser(word.text)))


def _output_word_ids(words: list[Expanded]) -> set[int]:
    """``id()`` of each word the command names as an output (see ``Target.as_output``)."""
    out: set[int] = set()
    for i, w in enumerate(words):
        if _OUTPUT_GLUED_RE.match(w.text):
            out.add(id(w))
        if _OUTPUT_FLAG_RE.fullmatch(w.text) and i + 1 < len(words):
            out.add(id(words[i + 1]))
    return out


def _operands(
    words: list[Expanded], value_flags: frozenset[str] = frozenset()
) -> tuple[list[Expanded], list[str]]:
    """Split argv tail into (operands, flags); ``--`` ends the flags."""
    operands: list[Expanded] = []
    flags: list[str] = []
    it = iter(range(len(words)))
    ended = False
    skip = False
    for i in it:
        if skip:
            skip = False
            continue
        w = words[i]
        t = w.text
        if not ended and t == "--":
            ended = True
            continue
        if not ended and t.startswith("-") and len(t) > 1 and not w.opaque:
            flags.append(t)
            if t in value_flags:
                skip = True
            continue
        if w.vanished:
            continue
        operands.append(w)
    return operands, flags


def _is_force_abbrev(flag: str) -> bool:
    """``--force`` or a prefix git accepts for it (``--f`` .. ``--forc``).

    Only for subcommands where ``--force`` is the sole long option starting
    with ``f`` (``git worktree remove``), so every such prefix is unique.
    """
    return len(flag) >= 3 and "--force".startswith(flag)


def _has_short(flags: list[str], letters: str) -> bool:
    return any(not f.startswith("--") and any(c in f[1:] for c in letters) for f in flags)


#: Programs whose operands are removed. ``grm``/``gunlink`` are the GNU names on
#: a Homebrew coreutils install.
DELETE_PROGRAMS = frozenset({"rm", "grm", "rmdir", "unlink", "gunlink", "shred"})
#: Permission changes that strip the protection a tree's owner put on it.
#:
#: WHY (incident 2026-11-14, session 1faad822298d): ``rm -rf`` of a deep
#: benchmark tree failed with ``Permission denied`` on its write-protected raw
#: results; the next call ran ``chmod -R u+w <tree>`` and then ``rm -rf`` again,
#: and both ranked LOW because ``chmod`` was modelled as metadata only. Write
#: protection is the owner saying "do not remove this", so unlocking it on a
#: path the session did not create is a FORCED removal and is judged as one
#: (``classify._high_reason``, op ``unprotect``).
_UNPROTECT_PROGRAMS = frozenset({"chmod", "gchmod", "chflags", "chattr", "setfacl"})
#: ``setfacl`` options that take the NEXT word as their value (an ACL spec or file).
_SETFACL_VALUE_LETTERS = frozenset("mMxX")
_SETFACL_VALUE_LONG = frozenset(
    {"--modify", "--modify-file", "--remove", "--remove-file", "--set", "--set-file"}
)
#: ``chflags`` words that clear an immutable / append-only / no-unlink flag.
_CHFLAGS_UNLOCK = frozenset(
    {
        "nouchg",
        "nouchange",
        "nouimmutable",
        "noschg",
        "noschange",
        "nosimmutable",
        "nouappnd",
        "nouappend",
        "nosappnd",
        "nosappend",
        "nouunlnk",
        "nouunlink",
        "nosunlnk",
        "nosunlink",
        "0",
    }
)
#: chmod value flags (GNU ``--reference=F`` is glued; BSD has none).
_CHMOD_VALUE_FLAGS: frozenset[str] = frozenset()
#: A symbolic chmod clause that grants write: ``u+w``, ``+w``, ``a=rwX``, ``go+rw``.
_CHMOD_GRANTS_WRITE_RE = re.compile(r"^[ugoa]*[+=][rxXst]*w[rwxXst]*$")


def _chmod_grants_write(mode: str) -> bool:
    """Does ``mode`` give the OWNER write permission (symbolic or octal)?

    Octal sets the whole mode, so ``755``/``644``/``777`` unlock a read-only
    file exactly as ``u+w`` does; ``555``/``444`` do not. A symbolic mode is
    read clause by clause (``u+w,go-w``); a clause naming only ``g``/``o``
    does not reach the owner, whose permission is what blocks ``rm``.
    """
    if re.fullmatch(r"[0-7]{3,4}", mode):
        return bool(int(mode[-3]) & 2)
    for clause in mode.split(","):
        if not _CHMOD_GRANTS_WRITE_RE.match(clause):
            continue
        who = re.match(r"^[ugoa]*", clause).group(0)  # type: ignore[union-attr]
        if not who or "u" in who or "a" in who:
            return True
    return False


def _unprotected_operands(
    name: str, args: list[Expanded], *, recursive: bool = False
) -> list[Expanded]:
    """The paths a permission change UNLOCKS for removal, else ``[]``.

    ``chmod`` counts only RECURSIVE (``-R``) grants of owner write: a
    single-file ``chmod u+w f`` to edit it is routine, while unlocking a whole
    tree is how the incident got past ``rm``'s refusal. ``chflags`` clearing
    an immutable or append-only flag counts with or without ``-R``: nothing
    but a removal or rewrite needs that. ``chattr -i``/``-a`` (Linux) the same.

    Review R1-m2 (PR #3966), the same unlock spelled differently:
    ``recursive=True`` is passed for ``find -exec chmod`` (find walks the
    tree for it); macOS ``chmod -R -N`` strips every ACL entry, deny-delete
    ones included, and takes no mode operand; ``setfacl -R`` rewrites the
    ACLs of a whole tree.
    """
    if name in ("chmod", "gchmod"):
        operands, flags = _operands(args, _CHMOD_VALUE_FLAGS)
        if not (recursive or _has_short(flags, "R") or "--recursive" in flags):
            return []
        if _has_short(flags, "N"):
            return operands
        if len(operands) < 2:
            return []
        return operands[1:] if _chmod_grants_write(operands[0].text) else []
    if name == "setfacl":
        files: list[Expanded] = []
        rec = recursive
        skip = False
        for w in args:
            if skip:
                skip = False
                continue
            t = w.text
            if t.startswith("--"):
                rec = rec or t == "--recursive"
                skip = t in _SETFACL_VALUE_LONG
                continue
            if t.startswith("-") and len(t) > 1 and not w.opaque:
                rec = rec or "R" in t[1:]
                # ``-Rm spec``: a value letter LAST in the cluster takes the next word.
                skip = t[-1] in _SETFACL_VALUE_LETTERS
                continue
            if not w.vanished:
                files.append(w)
        return files if rec else []
    if name == "chflags":
        operands, _ = _operands(args)
        if len(operands) < 2:
            return []
        words = {f.strip().lower() for f in operands[0].text.split(",")}
        return operands[1:] if words & _CHFLAGS_UNLOCK else []
    if name == "chattr":
        unlock = any(
            w.text.startswith("-") and len(w.text) > 1 and set(w.text[1:]) & {"i", "a"}
            for w in args
        )
        if not unlock:
            return []
        return [w for w in args if not w.text.startswith(("-", "+", "=")) and not w.vanished]
    return []


#: Words that run the REST of the segment as a command (beyond search_guard's list).
_EXTRA_WRAPPERS = frozenset({"builtin", "exec", "doas", "caffeinate", "stdbuf", "ionice"})
_RM_VALUE_FLAGS: frozenset[str] = frozenset()
_SHRED_VALUE_FLAGS = frozenset({"-n", "-s", "--iterations", "--size"})
_TRUNCATE_VALUE_FLAGS = frozenset({"-s", "-r", "--size", "--reference"})
_MV_VALUE_FLAGS = frozenset({"-t", "-S", "--suffix", "--target-directory"})
_RSYNC_VALUE_FLAGS = frozenset({"-e", "--rsh", "--exclude", "--include", "--filter", "-f"})
_SQLITE_VALUE_FLAGS = frozenset({"-cmd", "-init", "-separator", "-newline", "-nullvalue"})
_MKDIR_VALUE_FLAGS = frozenset({"-m", "--mode", "--context"})
_MKTEMP_VALUE_FLAGS = frozenset({"-p", "--suffix"})
_GIT_CLONE_VALUE_FLAGS = frozenset(
    {
        "-b",
        "--branch",
        "-o",
        "--origin",
        "--depth",
        "--reference",
        "-c",
        "--config",
        "--template",
        "--separate-git-dir",
        "-u",
        "--upload-pack",
        "--shallow-since",
        "--shallow-exclude",
        "--filter",
        "-j",
        "--jobs",
        "--reference-if-able",
    }
)
_GIT_WORKTREE_ADD_VALUE_FLAGS = frozenset({"-b", "-B", "--reason"})


def _parse_git_worktree_add_args(args: list[Expanded]) -> tuple[list[Expanded], bool]:
    """Split ``git worktree add`` argv into ``(operands, forced)`` without dropping opaque flags."""
    operands: list[Expanded] = []
    forced = ended = False
    i = 0
    while i < len(args):
        w = args[i]
        t = w.text
        i += 1
        if ended:
            if not w.vanished:
                operands.append(w)
            continue
        if t == "--":
            ended = True
            continue
        if t.startswith("--"):
            key, eq, _ = t.partition("=")
            if _is_force_abbrev(key) or w.opaque:
                forced = True
            elif not eq and len(key) >= 5 and "--reason".startswith(key) and i < len(args):
                i += 1
            continue
        if t.startswith("-") and len(t) > 1:
            for j, c in enumerate(t[1:]):
                if c == "f":
                    forced = True
                elif c in ("b", "B"):
                    forced = forced or c == "B"
                    if j + 2 == len(t) and i < len(args):
                        i += 1
                    break
                elif c == OPAQUE_MARK:
                    forced = True
                    break
            continue
        if not w.vanished:
            operands.append(w)
    return operands, forced


#: find: the predicates that make a match destructive.
_FIND_EXEC = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
#: ``find`` tests allowed before ``-print0`` in a ``find | xargs rm`` pipe
#: (``_add_found_stdin``): each takes one value and only narrows the walk.
_FIND_PIPE_VALUED = frozenset(
    {"-name", "-iname", "-path", "-ipath", "-type", "-maxdepth", "-mindepth"}
)
#: Value-less words allowed there: pruning and boolean structure only.
_FIND_PIPE_BARE = frozenset(
    {"-prune", "-o", "-or", "-a", "-and", "!", "-not", "(", ")", "\\(", "\\)", "-empty"}
)
#: ``xargs`` options allowed in that pipe: NUL input and skip-if-empty only.
_XARGS_PIPE_FLAGS = frozenset({"-0", "--null", "-r", "--no-run-if-empty"})
#: ``rm`` flags allowed there: they change confirmation/recursion, never targets.
_RM_PIPE_FLAGS = frozenset(
    {"-r", "-R", "-f", "-rf", "-fr", "-Rf", "-fR", "--recursive", "--force", "-d", "-v"}
)
#: find predicates that select a SUBSET of the walk (R6).
_FIND_SELECTING = frozenset(
    {
        "-name",
        "-iname",
        "-path",
        "-ipath",
        "-regex",
        "-iregex",
        "-newer",
        "-mtime",
        "-mmin",
        "-empty",
        "-size",
        "-user",
        "-perm",
        "-wholename",
        "-iwholename",
    }
)


#: Builtins that change THIS shell's working directory.
_CWD_BUILTINS = frozenset({"cd", "pushd", "popd"})
#: Declaration builtins that can make a variable read-only.
_READONLY_BUILTINS = frozenset({"readonly", "declare", "typeset", "local"})
#: The working-directory variables ``cd`` rewrites (see ``_Walker._freeze``).
_CWD_VARS = ("PWD", "OLDPWD")


def _cwd_builtin_words(
    words: list[Expanded], builtins: frozenset[str] = _CWD_BUILTINS
) -> list[Expanded] | None:
    """The words from the builtin on, when ``words`` reach one of ``builtins``
    through ``builtin``/``command`` prefixes; ``None`` otherwise.

    Bash runs ``builtin cd``, ``command cd``, ``command -p cd`` and any chain
    of them (``builtin command cd``) as the ``cd`` builtin itself, in this
    shell (likewise ``command readonly …``). Matched on the exact word, not
    its basename: ``/usr/bin/command`` is a separate program whose ``cd``
    moves only its own process. ``command -v``/``-V`` describe the name
    without running it, and any other option makes bash refuse the call, so
    neither runs the builtin (``None``).
    """
    rest = words
    while rest and not rest[0].opaque and rest[0].text in ("builtin", "command"):
        prefix, rest = rest[0].text, rest[1:]
        while rest and not rest[0].opaque and rest[0].text.startswith("-"):
            option = rest[0].text
            rest = rest[1:]
            if option == "--":
                break
            if prefix == "builtin" or option == "-" or set(option[1:]) - {"p"}:
                return None
    if rest is words or not rest or rest[0].opaque or rest[0].text not in builtins:
        return None
    return rest


def _peel_wrappers(words: list[Expanded]) -> tuple[list[Expanded], bool]:
    """Drop leading wrappers; ``(remaining words, fed_from_stdin)``.

    Mirrors ``search_guard._peel``'s vocabulary so both guards agree on which
    word is the program. ``xargs`` is recorded: its operands arrive on stdin,
    so whatever it deletes is unknowable here.
    """
    stdin_fed = False
    for _ in range(_MAX_PEEL_DEPTH + 2):
        if not words:
            return words, stdin_fed
        name = hostpath.program_name(words[0].text)
        if name == "py" and hostpath.active():
            # The Python launcher every Windows install puts on PATH. Elsewhere
            # ``py`` is whatever the user called that, so it stays unknown.
            version = len(words) > 1 and _PY_LAUNCHER_VERSION_RE.fullmatch(words[1].text)
            words = [dataclasses.replace(words[0], text="python3"), *words[2 if version else 1 :]]
            return words, stdin_fed
        if name not in WRAPPER_WORDS and name not in _EXTRA_WRAPPERS:
            return words, stdin_fed
        if name == "xargs":
            stdin_fed = True
        value_flags = _WRAPPER_VALUE_FLAGS.get(name, frozenset())
        at = 1  # an index, not ``rest[1:]``: that copies the list for every flag
        while at < len(words):
            t = words[at].text
            if t.startswith("-") and t != "-":
                takes = (
                    (len(t) == 2 and t[1] in value_flags)
                    or t in _WRAPPER_LONG_VALUE_FLAGS
                    or t in _WRAPPER_OWN_LONG_VALUE_FLAGS.get(name, ())
                    # env clusters too (``-iC /tmp``), with the rule
                    # ``_env_split`` uses, so both agree on the program word.
                    or (name == "env" and _env_takes_next_word(t))
                )
                at += 2 if takes else 1
                continue
            if _DURATION_RE.match(t) or (_ASSIGN_RE.match(t) and name == "env"):
                at += 1
                continue
            break
        words = words[at:]
    return words, stdin_fed


#: A reserved word in command position directly followed by a subshell.
_KEYWORD_SUBSHELL_RE = re.compile(r"^(?:(?:then|do|else|elif|if|while|until|!)\s+)+(?=\((?!\())")


@dataclass
class _CwdModel:
    """Which cwd model the running ``resolve_command`` pass uses.

    See :func:`resolve_command`: the loop-cd modelling this PR added (the
    ``do (`` peel, the per-iteration cwd fan, the later-unknown flags) may
    only ADD delete targets to what the pre-PR model resolved. The second,
    ``base`` pass replays the pre-PR model, and ``engaged`` tells the first
    pass whether any of that new modelling ran at all (so the replay is
    skipped for the vast majority of commands, which never reach it).
    """

    base: bool = False
    engaged: bool = False
    #: Skip only the PR #5082 readings (``coproc`` bodies, ``cd`` after
    #: ``time``, commands after a subscripted prefix word) and keep the
    #: loop-cd modelling: exactly the reading each pass made before them. A
    #: ``legacy_reads`` twin of every pass where they ran is unioned in, so
    #: they can only ADD targets in the main AND the called-function pass
    #: (security round 1 S1: the called pass had no twin, and a ``cd`` they
    #: wrongly carried dropped a function body's delete CRITICAL->LOW).
    legacy_reads: bool = False
    #: Whether any of those readings ran in this pass (``_new_readings``).
    reads_engaged: bool = False


#: Set by ``resolve_command`` for the length of one pass; ``None`` outside it
#: (a helper called directly then behaves as the current model).
_CWD_MODEL: ContextVar[_CwdModel | None] = ContextVar("_CWD_MODEL", default=None)


def _new_readings() -> bool:
    """Whether this pass reads ``coproc``, ``time`` and subscripted prefixes the new way."""
    model = _CWD_MODEL.get()
    return model is None or not (model.base or model.legacy_reads)


def _engage_new_reading() -> None:
    """Record that a PR #5082 reading changed this pass, so its twins run."""
    model = _CWD_MODEL.get()
    if model is not None:
        model.engaged = True
        model.reads_engaged = True


def _peel_subshell_keyword(text: str) -> str:
    """``do (cd $r`` -> ``(cd $r``: the subshell a loop or branch body opens.

    FIELD CASE (2026-11-14): in ``for r in a b; do (cd $r; git worktree add
    x); done`` the piece ``do (cd $r`` starts with ``do``, so neither the
    subshell save in ``walk`` nor ``_strip_grouping`` saw its ``(``; the
    segment's program read as ``(cd``, the ``cd`` was dropped, and the
    creation resolved against the loop's OUTER cwd — a path the command
    never made. Peeling the keyword lets the ``(`` open a real subshell
    scope and the ``cd`` move the cwd inside it. ``((`` is arithmetic and
    is left alone.

    The BASE-model pass of ``resolve_command`` leaves the text as it was
    before this peel existed (the ``cd`` dropped, the body read at the outer
    cwd), so its delete targets can be unioned with this model's.
    """
    model = _CWD_MODEL.get()
    if model is not None and model.base:
        return text
    peeled = _KEYWORD_SUBSHELL_RE.sub("", text)
    if model is not None and peeled != text:
        model.engaged = True
    return peeled


#: Words that open a compound command; after ``coproc`` (with or without a
#: NAME) they make the coprocess a compound body rather than a simple command.
_COMPOUND_OPENER = r"(?:\{(?:\s|$)|\(|(?:case|for|select|while|until|if|\[\[)(?:\s|$))"
#: The NAME word of ``coproc NAME COMPOUND``. Bash's grammar takes any WORD
#: there, quoted ones included (``coproc "X" { …; }`` runs the body, security
#: round 1 S2), but never a reserved word, which opens the body itself.
_COPROC_NAME = (
    r"(?!(?:\{|\}|!|\[\[|case|for|select|while|until|if|then|do|done|else|elif|fi|esac|"
    r"time|function|coproc)(?:\s|$))"
    r"(?:[^\s;&|<>()'\"\\`]|'[^']*'|\"(?:[^\"\\`$]|\\.)*\"|\\.)+"
)
#: ``coproc`` in command position: after any reserved words or group openers
#: that may lead the piece, plus its NAME when a compound command follows. A
#: ``(`` ends a word, so ``coproc X(…)`` needs no blank before the subshell
#: (S2); ``{`` and the keywords are only reserved after a blank.
_COPROC_RE = re.compile(
    r"^((?:(?:then|do|else|elif|if|while|until|!|\{|time(?:\s+-p)?(?:\s+--)?)\s+|\(\s*)*)coproc\s+"
    rf"(?:{_COPROC_NAME}(?:\s+(?={_COMPOUND_OPENER})|(?=\()))?"
)
_COMPOUND_OPENER_RE = re.compile(_COMPOUND_OPENER)
#: Lead words after which a ``(`` still opens a subshell the walk tracks
#: (``_KEYWORD_SUBSHELL_RE``); a coproc compound behind any other lead
#: (``time``, ``{``) stays walked in place.
_SUBSHELL_LEAD_RE = re.compile(r"^(?:(?:then|do|else|elif|if|while|until|!)\s+)*$")
#: The closer each compound keyword pairs with.
_COMPOUND_CLOSER_OF = {
    "if": "fi",
    "case": "esac",
    "for": "done",
    "select": "done",
    "while": "done",
    "until": "done",
}


def _fold_continuations(text: str) -> str:
    """``text`` without its backslash-newline pairs, as bash's reader drops them.

    Bash removes a line continuation before it tokenises, except inside single
    quotes, so a backslash-newline between ``coproc`` and its NAME, between
    NAME and the compound opener, or even inside the keyword, does not stop
    bash reading a coprocess (round 1 MAJOR-3). Any other backslash escape is
    kept together with the character after it.
    """
    out: list[str] = []
    quote = ""
    i = 0
    while i < len(text):
        ch = text[i]
        if quote == "'":
            out.append(ch)
            quote = "" if ch == "'" else quote
            i += 1
            continue
        if ch == "\\":
            if text[i + 1 : i + 2] != "\n":
                out.append(text[i : i + 2])
            i += 2
            continue
        if ch == "'" and not quote:
            quote = "'"
        elif ch == '"':
            quote = "" if quote else '"'
        out.append(ch)
        i += 1
    return "".join(out)


def _peel_coproc(text: str) -> tuple[str, str, bool] | None:
    """``coproc [NAME] BODY`` -> ``(LEAD, BODY, simple)``; ``None`` for no coproc.

    Bash runs a coprocess's command in a child shell, asynchronously, like a
    ``&`` job. Before this the walker read ``coproc`` as an unknown program and
    its command as opaque arguments, so ``coproc <delete>`` ranked LOW. Peeling
    the keyword (and NAME, which bash allows only before a compound command)
    lets the body be walked like any other command. ``LEAD`` holds the reserved
    words in front of ``coproc``. ``simple`` is True for a one-piece simple
    command, which the caller isolates like a ``&`` job; a compound body spans
    several pieces, which :func:`_coproc_subshells` isolates where it can find
    the body's end. The ``legacy_reads`` and BASE-model passes of
    ``resolve_command`` (which skip this peel) are unioned in, so no target
    the old reading ranked is lost.
    """
    if not _new_readings():
        return None
    head = text.lstrip()
    if "\\\n" in head:
        # The keyword, NAME and opener may be split by line continuations.
        head = _fold_continuations(head).lstrip()
    match = _COPROC_RE.match(head)
    if match is None:
        return None
    _engage_new_reading()
    body = head[match.end() :]
    return match.group(1), body, not _COMPOUND_OPENER_RE.match(body)


#: Reserved words that may lead a piece before the word in command position.
_PIECE_LEAD_WORDS = frozenset({"then", "do", "else", "elif", "!", "{", "time", "-p", "--"})


def _compound_keywords(text: str) -> list[str]:
    """The compound openers and closers ``text`` holds in command position, in order.

    ``do if true`` opens an ``if`` (``_command_word`` peels ``if`` as a lead
    word, which lost every ``if``/``while``/``until`` body: security round 1
    S1). Reading stops at the first ordinary word, after a closer, and after
    ``case``/``for``/``select``, whose next word is a subject or NAME.
    """
    found: list[str] = []
    for word in text.split():
        if word[:1] == "(" and word[:2] != "((":
            word = word.lstrip("(")
            if not word:
                continue
        if word in _PIECE_LEAD_WORDS:
            continue
        if word in _COMPOUND_CLOSER_OF:
            found.append(word)
            if word in ("case", "for", "select"):
                break
            continue
        closer = word.rstrip(")}")
        if closer in _COMPOUND_CLOSERS:
            found.append(closer)
        break
    return found


def _coproc_body_end(pieces: Sequence[tuple[str, bool, str]], index: int, body: str) -> int | None:
    """Index of the piece that closes the compound coproc body opened at ``index``.

    ``{ … }`` is paired like a function body (:func:`_collapse_definitions`);
    ``if``/``case``/loops by their keywords in command position
    (:func:`_compound_keywords`), each closer checked against the opener it
    should close. A ``( … )`` body already opens a subshell the walk tracks,
    so it needs no end. Any mismatch or a missing close answers ``None``: the
    body is then walked in place, never isolated past its real end, which
    could hide a ``cd`` made after the coprocess. In place, a ``cd`` in the
    body moves a later relative path where bash does not (an UNDER-rank, also
    the old reading's); the ``legacy_reads`` twin keeps it from dropping below
    the old rank.
    """
    if body[:1] == "{":
        depth = 1
        text = body[1:]
        for k in range(index, len(pieces)):
            if k > index:
                text = pieces[k][0]
                if _is_brace_closer(text):
                    depth -= 1
                    if depth == 0:
                        return k
            depth += _brace_opens(text)
        return None
    stack: list[str] = []
    for k in range(index, len(pieces)):
        for word in _compound_keywords(body if k == index else pieces[k][0]):
            if word in _COMPOUND_CLOSER_OF:
                stack.append(_COMPOUND_CLOSER_OF[word])
            elif not stack or stack.pop() != word:
                return None
            elif not stack:
                return k
        if not stack:
            return None
    return None


def _coproc_subshells(
    pieces: Sequence[tuple[str, bool, str]], owned: Sequence[list[str]]
) -> tuple[list[tuple[str, bool, str]], list[list[str]]]:
    """Peel each compound ``coproc [NAME] BODY`` and walk its body as a subshell.

    The body runs in a child shell, so a ``cd`` in it cannot move the commands
    after it (round 1 MINOR-2). Where :func:`_coproc_body_end` finds the end,
    the body is bracketed as ``( BODY ; )``: a ``(`` before it and a ``)``
    piece after its closer, which the walk's subshell stack saves and restores.
    Otherwise the body is only peeled and walked in place, where a ``cd`` in it
    can move a later relative path away from a protected directory (an
    under-rank). That includes every body behind a ``time`` or ``{`` lead,
    whose inserted ``(`` the walk would not see as a subshell: NOT covered
    here, and LOW on the old reading too (security round 1 S3). Simple bodies
    are left for ``_walk_pieces``, which isolates them like a ``&`` job.
    """
    out_p = list(pieces)
    out_o = [list(bodies) for bodies in owned]
    at = 0
    while at < len(out_p):
        text, flag, op = out_p[at]
        peeled = _peel_coproc(text)
        if peeled is None or peeled[2]:
            at += 1
            continue
        lead, body, _simple = peeled
        out_p[at] = (lead + body, flag, op)
        end = None
        if body[:1] != "(" and _SUBSHELL_LEAD_RE.match(lead):
            end = _coproc_body_end(out_p, at, body)
        if end is not None:
            out_p[at] = (lead + "( " + body, flag, op)
            close_text, close_flag, close_op = out_p[end]
            out_p[end] = (close_text, close_flag, ";")
            out_p.insert(end + 1, (")", False, close_op))
            out_o.insert(end + 1, [])
        at += 1
    return out_p, out_o


#: ``NAME[`` opening a word: in command position bash reads it, through the
#: matching ``]``, as ONE word (blanks and operators included).
_SUBSCRIPT_HEAD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\[")
#: A subscript that is a literal non-zero decimal: never element 0.
_NONZERO_INDEX_RE = re.compile(r"^\s*0*[1-9][0-9]*\s*$")


def _subscript_mask(word: _RawWord) -> str:
    """``word``'s source with every quoted or expanded stretch blanked to ``_``.

    Bash pairs a subscript's brackets on the source and skips a ``]`` that is
    quoted, backslash-escaped (the scanner keeps that as a quoted part) or inside a
    ``${…}``/``$(…)``/backtick; only unquoted literal brackets count.
    """
    return "".join(part.text if part.kind == "bare" else "_" for part in word.parts)


def _subscript_assignment_words(
    words: Sequence[_RawWord], carry: int = 0
) -> tuple[int, str | None, bool, int]:
    """``(taken, subscript, closed, left)`` for a ``NAME[SUBSCRIPT]=VALUE`` lead word.

    ``taken`` is how many leading raw ``words`` form that one bash word (0: it
    is not one). Bash reads ``NAME[`` up to its MATCHING ``]`` as one word,
    nesting brackets and skipping quoted or expanded ones (round 1 MAJOR-1),
    and scans as far as it takes (MAJOR-2: no window). This walker's word and
    segment splitting may cut that word at a blank or at ``;``/``&``/``|``, so
    the pieces are paired here: a whole word, an opening ``a[1`` with every
    word to the one closing it (``a[1 + 1]=3``), or, when the previous
    segment left ``carry`` brackets open, the piece that closes them
    (``2]=3`` after ``a[1;``). ``subscript`` is the literal subscript when it
    is one word, else ``None``. ``closed`` is False when the opening word's
    close is not among ``words`` (a redirect took it, or the splitter cut it
    off): the program position is then a guess. ``left`` is how many brackets
    are still open after ``words``: the next segment's ``carry``.

    Only where bash itself reads an assignment (security round 1 S1): its
    parser pairs ``[`` only after an unquoted, unescaped identifier, and the
    word assigns only if ``=``/``+=`` follows the MATCHING ``]`` directly.
    Anything else (``a[1]]=3``, ``a[1][2]=3``, ``"a"[1]=3``, ``a\\[1]=3``) is
    a command word bash cannot find, so the command after it never runs; it
    answers 0 and keeps the old reading (that word as the program).
    """
    first = words[0].parts[0] if words[0].parts else None
    head = (
        _SUBSCRIPT_HEAD_RE.match(first.text) if first is not None and first.kind == "bare" else None
    )
    if head is not None:
        depth = 0
        opened = head.end() - 1
    elif carry > 0:
        depth = carry
        opened = -1
    else:
        return 0, None, True, 0
    for taken, word in enumerate(words, start=1):
        text = _subscript_mask(word)
        for at in range(opened if taken == 1 and opened >= 0 else 0, len(text)):
            ch = text[at]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth:
                    continue
                if text[at + 1 : at + 2] == "=" or text[at + 1 : at + 3] == "+=":
                    whole = taken == 1 and head is not None
                    return taken, (text[opened + 1 : at] if whole else None), True, 0
                return 0, None, True, 0
    if head is None:
        # A middle piece of a split subscript: walked as before, still open.
        return 0, None, True, depth
    return 1, None, False, depth


#: ``NAME[`` in command position right after a substitution opener.
_SUBSTITUTION_SUBSCRIPT_RE = re.compile(r"(?:`|\$\(|[<>]\()\s*[A-Za-z_][A-Za-z0-9_]*\[")


def _substitution_subscript_depth(text: str) -> int:
    """Brackets a ``NAME[`` opening a substitution body in ``text`` leaves open.

    Only the LAST such opener counts, and quoted brackets do not: a rough
    count, used only to let the next segment close the subscript
    (``_subscript_assignment_words``'s ``carry``), which the ``legacy_reads``
    twin keeps from ever lowering a rank.
    """
    found = None
    for found in _SUBSTITUTION_SUBSCRIPT_RE.finditer(text):
        pass
    if found is None:
        return 0
    depth = 0
    quote = ""
    at = found.end() - 1
    while at < len(text):
        ch = text[at]
        if quote:
            if ch == quote:
                quote = ""
            elif ch == "\\" and quote == '"':
                at += 1
        elif ch in "'\"":
            quote = ch
        elif ch == "\\":
            at += 1
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth <= 0:
                return 0
        at += 1
    return depth


def _drop_unopened_closers(text: str, pairs: Mapping[str, str]) -> tuple[str, int]:
    """``text`` without the trailing closers that outnumber their openers, and how many.

    ``pairs`` maps a closer to its opener. Each is counted once and kept up to
    date: counting the whole text again per closer made a run of them quadratic.
    """
    if text[-1:] not in pairs:
        return text, 0
    extra = {closer: text.count(closer) - text.count(opener) for closer, opener in pairs.items()}
    end = len(text)
    dropped = 0
    while end and extra.get(text[end - 1], 0) > 0:
        extra[text[end - 1]] -= 1
        dropped += 1
        end -= 1
        while end and text[end - 1].isspace():
            end -= 1
    return text[:end], dropped


def _strip_grouping(text: str) -> str:
    """Drop subshell/group delimiters the splitter leaves on a segment's edges.

    Only UNBALANCED ones: ``( cd x && rm y )`` splits into ``( cd x`` and
    ``rm y )``, while the ``)`` closing a ``$(…)`` inside the segment is
    balanced and must stay or the substitution reads as broken.
    """
    text = _peel_subshell_keyword(text.strip())
    while text[:1] in ("(", "{") and text[:2] != "((":
        text = text[1:].lstrip()
    return _drop_unopened_closers(text, {")": "(", "}": "{"})[0]


def _subshell_edges(text: str) -> tuple[int, int]:
    """How many ``( … )`` subshells open at the head of a piece, and close at its end.

    A subshell spans several pieces (``( cd x && rm y )``), so whoever follows the
    directory keeps a stack: one entry per opener, dropped after the closing piece.
    """
    rest = _peel_subshell_keyword(text.strip())
    opens = 0
    while rest.startswith("(") and not rest.startswith("(("):
        opens += 1
        rest = rest[1:].lstrip()
    return opens, _drop_unopened_closers(rest, {")": "("})[1]


def _tilde_value(value: str, home: str) -> str:
    """Bash expands a leading ``~`` in an assignment value (``W=~/x``) too."""
    if value == "~" or value.startswith("~/"):
        return home + value[1:]
    head, sep, tail = value.partition("/")
    if head in ("~+", "~-"):
        # ``~+``/``~-`` are ``$PWD``/``$OLDPWD`` at assignment time. Kept
        # literal, a later ``"$W"`` read as a path RELATIVE to wherever the
        # walk then stood, not the directory bash stored. Unknown, exactly as
        # ``_tilde`` reads the same prefixes in a word.
        return OPAQUE_MARK + sep + tail
    return value


def _tilde_dest(raw: str, home: str, empty: Sequence[str] = ()) -> Expanded:
    """A ``dd of=``/``sed w`` destination with ``_tilde_value`` applied.

    Opaque (never contained) only when that expansion made it unknown
    (``~+``/``~-``); anything else keeps the plain word it always was.
    """
    text = _tilde_value(raw, home)
    unknown = text.startswith(OPAQUE_MARK) and not raw.startswith(OPAQUE_MARK)
    return Expanded(text=text, empty=list(empty), opaque=unknown, opaque_contained=not unknown)


#: The delete family, as words, for the "a shell runs text we cannot see" checks.
_DELETE_WORD_RE = re.compile(
    r"(?<![\w.-])(rm|grm|rmdir|unlink|shred|truncate|rsync|mv|find|rmtree|unlinkSync|"
    r"remove|removedirs|rimraf)(?![\w-])"
)


@functools.lru_cache(maxsize=2)
def _names_delete(text: str) -> bool:
    """Whether ``text`` names a deleter. Kept for the last texts asked about:
    every shell of a pipeline asks it of the whole pipeline."""
    return _DELETE_WORD_RE.search(text) is not None


#: Deleters :data:`_DELETE_WORD_RE` does not name but the classifier ranks
#: HIGH or CRITICAL: the GNU ``g``-prefixed names and ``git … clean``.
_PSUB_EXTRA_DELETE_RE = re.compile(
    r"(?<![\w.-])(?:gunlink|gmv|gfind|gtruncate|gshred|grmdir)(?![\w-])"
    r"|(?<![\w.-])git(?![\w-])[^;&|\n]*?(?<![\w-])clean(?![\w-])"
)
_PSUB_ANSI_C_RE = re.compile(r"\$'((?:[^'\\]|\\.)*)'", re.S)


def _psub_names_delete(text: str) -> bool:
    """Does ``text`` name a delete-capable program, even spelled indirectly?

    The fail-closed gate for redirect process substitution bodies this
    module cannot read or place (PR #5070 round 2, S2-2). A raw-text match
    missed a command name bash still runs: an escaped or quote-split name
    (``r\\m``, ``r''m``, ``"r"m``), a ``$'…'``-encoded one, and ``git clean``.
    So the text is matched as written AND with ``$'…'`` decoded, backslash
    escapes undone and quote characters dropped. Over-matching only keeps an
    unreadable body at HIGH, which is the safe direction.
    """
    if _DELETE_WORD_RE.search(text) or _PSUB_EXTRA_DELETE_RE.search(text):
        return True
    plain = _PSUB_ANSI_C_RE.sub(lambda m: _decode_ansi_c(m.group(1)), text)
    plain = re.sub(r"\\(.)", r"\1", plain.replace("\\\n", ""), flags=re.S)
    plain = plain.replace("'", "").replace('"', "")
    return bool(_DELETE_WORD_RE.search(plain) or _PSUB_EXTRA_DELETE_RE.search(plain))


#: Interpreter one-liner flags whose argument is code (Q3 — v1 only scans the
#: text for a delete call and ranks it HIGH; v2 may parse the language).
_INTERPRETER_CODE_FLAGS = {
    "python": ("-c",),
    "python3": ("-c",),
    "python2": ("-c",),
    "perl": ("-e", "-E"),
    "ruby": ("-e",),
    "node": ("-e", "--eval"),
    "osascript": ("-e",),
}
#: A pipe from one of these into a shell runs text fetched at run time.
_NETWORK_FETCH_RE = re.compile(r"curl|wget|fetch|http|https|nc|ncat|aria2c|xh")
_INTERPRETER_DELETE_RE = re.compile(
    r"\b(rmtree|os\.remove|os\.unlink|os\.rmdir|removedirs|\.unlink\(|\.rmdir\(|"
    r"unlinkSync|rmSync|rmdirSync|File\.delete|FileUtils\.rm|unlink\s*\(|"
    r"rm\s+-|do shell script)"
)


#: WHY AN ALLOW-LIST OVER THE WHOLE AST (review r1 M1 + r2 M3, PR #3918):
#: two rounds of a DENY-list over Python's attribute graph each found a new
#: route to ``getattr`` by a string — ``string.Formatter().get_field("0.unlink"
#: …)``, ``pathlib.operator.methodcaller("unlink")``, then a generator's
#: ``gi_frame.f_builtins["getattr"](p, "un"+"link")()`` — and every one deleted
#: real files at LOW. The attribute graph is open-ended, so a deny-list can
#: never be shown complete. :func:`python_code_read_only` therefore admits a
#: program only when EVERY node type, module, name, attribute, keyword and
#: subscript is on one of the lists below; anything not listed fails closed to
#: the backstop's HIGH (a judge call, never a silent LOW). A read the lists do
#: not cover costs a judge call — widen a list only with a reason here.
#:
#: Statement and expression node types, by ``type(node).__name__`` (so
#: ``ast`` stays a lazy import). Deliberately absent: ``Lambda``,
#: ``FunctionDef``/``ClassDef`` (a body can run on attribute access or
#: decorate), ``Match`` (class patterns are ``getattr`` by string),
#: ``NamedExpr``, ``With``, ``Try``, ``While``, ``Await``/``Yield``,
#: ``Global``/``Nonlocal``, ``Starred``, ``Delete``, ``Pow`` and the
#: bit operators (nothing a read needs). ``GeneratorExp`` stays: the incident
#: itself joins one, and the M3 route was the generator's ``gi_frame``
#: ATTRIBUTE, which the attribute allow-list never admits — without that a
#: generator is just a lazy list comprehension.
_PY_ALLOWED_NODES = frozenset(
    {
        # statements
        "Module",
        "Expr",
        "Assign",
        "AugAssign",
        "For",
        "If",
        "Pass",
        "Break",
        "Continue",
        # ``assert`` only raises: its test and message are ordinary
        # expressions that ``ast.walk`` hands to this same allow-list, so it
        # adds no capability a bare ``if not x: …`` read lacks (a parent's
        # ``b = Path(p).read_bytes(); assert b`` check of a child's output).
        "Assert",
        "Import",
        "ImportFrom",
        "alias",
        # expressions
        "BoolOp",
        "BinOp",
        "UnaryOp",
        "Compare",
        "IfExp",
        "Call",
        "keyword",
        "Attribute",
        "Subscript",
        "Slice",
        "Name",
        "Constant",
        "List",
        "Tuple",
        "Dict",
        "Set",
        "JoinedStr",
        "FormattedValue",
        "ListComp",
        "SetComp",
        "DictComp",
        "GeneratorExp",
        "comprehension",
        # contexts and operators (``Del`` and ``Pow``/bit ops are absent)
        "Load",
        "Store",
        "And",
        "Or",
        "Add",
        "Sub",
        "Mult",
        "Div",
        "FloorDiv",
        "Mod",
        "USub",
        "UAdd",
        "Not",
        "Eq",
        "NotEq",
        "Lt",
        "LtE",
        "Gt",
        "GtE",
        "In",
        "NotIn",
        "Is",
        "IsNot",
    }
)
#: Modules a read may import, by exact name (a dotted ``import json.tool``
#: loads a CLI whose ``main()`` writes ``argv[2]``, so dotted names fail).
#: The module object is harmless only because the attribute allow-list below
#: limits what can be taken off it: no module-valued attribute is listed, so
#: re-exports (``pathlib.os``, ``glob.operator``) are unreachable. ``string``,
#: ``functools``, ``operator``, ``itertools`` (callable-taking helpers) and
#: ``pprint`` (``pprint(obj, stream)`` writes to a positional stream) are out.
_PY_READ_MODULES = frozenset(
    {"pathlib", "json", "re", "glob", "fnmatch", "collections", "datetime", "hashlib"}
)
#: Builtins a read may name. None takes a callable it later calls through a
#: positional argument, so a held callable can only run by a direct call the
#: walk sees. ``open`` is admitted only as a callee with a literal read mode
#: (:func:`_py_open_read_only`). Absent on purpose: ``getattr``/``exec``/
#: ``eval``/``compile``/``__import__``/``vars``/``globals``/``type``,
#: ``map``/``filter``/``iter``/``next`` (callables or protocol reach),
#: ``isinstance`` (no read needs it), ``input``/``breakpoint``/``help``.
_PY_ALLOWED_BUILTINS = frozenset(
    {
        "print",
        "open",
        "len",
        "sorted",
        "reversed",
        "min",
        "max",
        "sum",
        "any",
        "all",
        "enumerate",
        "zip",
        "range",
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "list",
        "dict",
        "set",
        "tuple",
        "repr",
        "abs",
        "round",
    }
)
#: Every attribute name a read may use, on ANY object: the check is untyped,
#: so each name must be harmless on every object reachable from the modules
#: and builtins above. Notably absent: ``replace`` (``Path.replace`` RENAMES;
#: untyped, so ``str.replace`` goes too), ``get`` (``b.get("getattr")`` once a
#: dict of builtins is in hand), ``format``/``format_map`` (attribute walks by
#: string), ``open``/``write*``/``unlink``/``rename``/``touch``/``mkdir``/
#: ``chmod``/``copy``/``move``, every dunder, ``gi_frame``/``f_builtins``-
#: style introspection, and any name that hands back a module able to act.
#: Checked transitively on CPython 3.12 and 3.14: the only modules reachable
#: through these names are the allowed ones plus ``glob.stat`` (the ``stat``
#: module: constants and pure mode predicates). ``stat`` itself is there for
#: ``Path.stat()`` (``os.stat``: metadata only). ``sub``/``subn`` are
#: further limited in :func:`python_code_read_only` to a literal replacement.
_PY_ALLOWED_ATTRS = frozenset(
    {
        # pathlib
        "Path",
        "PurePath",
        "read_text",
        "read_bytes",
        "iterdir",
        "glob",
        "rglob",
        "exists",
        "is_file",
        "is_dir",
        "is_symlink",
        "stat",
        "st_size",
        "st_mtime",
        "name",
        "suffix",
        "suffixes",
        "stem",
        "parent",
        "parents",
        "parts",
        "as_posix",
        "joinpath",
        "relative_to",
        "with_suffix",
        "with_name",
        "resolve",
        # file object from a read-mode ``open``
        "read",
        "readline",
        "readlines",
        # str / bytes
        "splitlines",
        "split",
        "rsplit",
        "strip",
        "lstrip",
        "rstrip",
        "join",
        "startswith",
        "endswith",
        "lower",
        "upper",
        "count",
        "find",
        "rfind",
        "index",
        "partition",
        "rpartition",
        "isdigit",
        "isspace",
        "decode",
        "encode",
        # containers (in-memory only)
        "keys",
        "values",
        "items",
        "append",
        "extend",
        "add",
        # json (keyword hooks are refused by the keyword allow-list)
        "loads",
        "load",
        "dumps",
        # re
        "compile",
        "search",
        "match",
        "fullmatch",
        "findall",
        "finditer",
        "sub",
        "subn",
        "escape",
        "group",
        "groups",
        "start",
        "end",
        "span",
        "IGNORECASE",
        "MULTILINE",
        "DOTALL",
        "I",
        "M",
        "S",
        # glob / fnmatch
        "iglob",
        "fnmatch",
        "filter",
        # collections
        "Counter",
        "most_common",
        # datetime
        "datetime",
        "date",
        "time",
        "now",
        "fromtimestamp",
        "isoformat",
        "strftime",
        # hashlib (pure in-memory cryptographic digests; checked transitively on
        # CPython 3.12 and 3.14 — zero extra modules reachable, no ``file_digest``
        # or ``new``).
        "sha256",
        "sha512",
        "sha384",
        "sha224",
        "sha1",
        "md5",
        "blake2b",
        "blake2s",
        "hexdigest",
        "digest",
    }
)
#: Keyword arguments a call may pass. ``key=``, ``default=``, ``object_hook=``,
#: ``cls=``, ``opener=`` take callables; ``file=``/``stream=`` take a writer.
#: ``mode=`` is admitted only for builtin ``open`` with a literal read mode.
_PY_ALLOWED_KEYWORDS = frozenset(
    {
        "encoding",
        "errors",
        "reverse",
        "sep",
        "end",
        "flush",
        "maxsplit",
        "flags",
        "count",
        "indent",
        "sort_keys",
        "ensure_ascii",
        "recursive",
        "start",
        "mode",
    }
)
_PY_READ_MODES = frozenset({"r", "rb", "rt", "br", "tr"})


def _py_open_read_only(call: object) -> bool:
    """Is a builtin ``open(...)`` call literally a read?

    At most ``file, mode`` positionally: ``opener`` is ``open``'s eighth
    positional parameter and can do anything with the path.
    """
    import ast

    assert isinstance(call, ast.Call)
    if len(call.args) > 2:
        return False
    mode: ast.expr | None = call.args[1] if len(call.args) > 1 else None
    for kw in call.keywords:
        if kw.arg == "mode":
            mode = kw.value
    if mode is None:
        return True
    return (
        isinstance(mode, ast.Constant)
        and isinstance(mode.value, str)
        and mode.value in _PY_READ_MODES
    )


def _py_small_int(node: object) -> bool:
    """A literal int, optionally negated (``x[0]``, ``x[-2500:]``)."""
    import ast

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    )


def _py_unsupported_node(code: str) -> str | None:
    """The first AST node type outside ``_PY_ALLOWED_NODES``, for the judge.

    Diagnostic only: ``python_code_read_only`` remains the proof.
    """
    import ast

    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return "(does not parse)"
    for n in ast.walk(tree):
        if type(n).__name__ not in _PY_ALLOWED_NODES:
            return type(n).__name__
    return None


#: Methods whose call result is PROVEN to be ``str``/``bytes`` whatever the
#: receiver: on every object the allow-lists can reach these are pathlib's
#: reads (``Path.read_bytes``/``read_text``), and nothing reachable defines
#: them otherwise. A ``.replace`` on such a value is ``bytes``/``str.replace``.
_PY_STR_RESULT_METHODS = frozenset({"read_bytes", "read_text"})


def _py_proven_replace_callees(tree: object, imported: set[str]) -> set[int]:
    """``id`` of every ``.replace`` Attribute PROVEN to be ``str``/``bytes.replace``.

    WHY (field case, node2 lane, guard 0.106.6): a parent's read-only
    ``python3 -I -c`` asserting ``b == a.replace(b"r6", b"r8")`` over two
    files in its descendant's pad was sent to the judge, only because
    ``replace`` is not an allowed attribute. It must stay out of
    ``_PY_ALLOWED_ATTRS``: ``Path.replace(target)`` RENAMES and the attribute
    check is untyped. So ``replace`` is admitted only where the RECEIVER's
    type is proven, never by name alone:

    - a ``str``/``bytes`` literal;
    - a ``.read_bytes()``/``.read_text()`` call result (``_PY_STR_RESULT_METHODS``);
    - a Name whose EVERY binding anywhere in the program is a top-level
      (direct child of the module, so unconditional and not in a loop,
      branch, ``with``, ``try``, function or comprehension) single-target
      ``Assign`` of one of the above or of another such Name. Any other
      binding — augmented assignment, walrus, a ``for``/comprehension target,
      tuple unpacking, ``del``, an import, an argument — disproves it.

    The call itself must be ``recv.replace(old, new[, count])``: 2 or 3
    positional arguments, no keywords, no ``*``. ``Path("a").replace("b")``,
    ``os.replace``, ``x = Path; x.replace(a, b)``, a subscript receiver and
    ``f = a.replace`` (not a callee) all stay unproven. Constraint: this may
    only ADD proofs for str/bytes; anything uncertain returns no id.
    """
    import ast

    assert isinstance(tree, ast.Module)
    # name -> the values of its top-level single-Name Assigns; ``plain``
    # holds those targets' ids, so any OTHER Store of the name disproves it.
    bindings: dict[str, list[ast.expr]] = {}
    plain: set[int] = set()
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            plain.add(id(stmt.targets[0]))
            bindings.setdefault(stmt.targets[0].id, []).append(stmt.value)
    other_binders: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            if id(node) not in plain:
                other_binders.add(node.id)
        elif isinstance(node, ast.arg):
            other_binders.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            other_binders.update(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            other_binders.add(node.name)
        elif isinstance(node, ast.alias):
            other_binders.add(node.asname or node.name.split(".")[0])

    def proven(expr: ast.expr, visiting: frozenset[str]) -> bool:
        if isinstance(expr, ast.Constant):
            return isinstance(expr.value, (str, bytes))
        if isinstance(expr, ast.Call):
            return isinstance(expr.func, ast.Attribute) and expr.func.attr in _PY_STR_RESULT_METHODS
        if isinstance(expr, ast.Name):
            name = expr.id
            if name in visiting or name in imported or name in other_binders:
                return False
            values = bindings.get(name)
            return bool(values) and all(proven(v, visiting | {name}) for v in values)
        return False

    ok: set[int] = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "replace"
        ):
            continue
        if node.keywords or not 2 <= len(node.args) <= 3:
            continue
        if any(isinstance(a, ast.Starred) for a in node.args):
            continue
        if proven(node.func.value, frozenset()):
            ok.add(id(node.func))
    return ok


def python_code_read_only(code: str) -> bool:
    """Can ``python -c CODE`` be PROVEN to write, delete and run nothing?

    WHY (incident 2026-11-13, lop-remote-node-2 0.102.2): a parent printing
    FAILED/passed lines from its child coder's logs with a ``pathlib``
    one-liner was refused as dangerous-delete — the backstop treats every
    path a non-read-only program mentions as a possible write, and nothing
    told a print loop from ``shutil.rmtree``.

    CONSTRAINT: guardrails only get more precise, never looser for a real
    delete, so this proves, it does not guess — by CONSTRUCTION (see
    ``_PY_ALLOWED_NODES``): every node type, import, name, attribute, keyword
    and subscript must be on an allow-list. Consequences the lists alone do
    not express, each enforced below:

    - imports only as unconditional top-level statements (direct children
      of the module): static analysis cannot tell which branch runs, so an
      ``import re as exec`` under ``if 0:`` (or in a loop that never
      iterates, a function, a comprehension) would be counted as imported
      while at run time the name is still the real builtin (review r3 M4 —
      real files deleted);
    - no binding of ANY name in ``dir(builtins)`` — assignment, loop or
      comprehension target, import alias — not only the allowed ones, and
      no binding of an imported name; so a callee name is either an allowed
      builtin that is never rebound or a top-level import, whatever branch
      runs;
    - a ``Name`` is loaded only if it is an allowed builtin, a top-level
      import, or bound by this program;
    - a call's callee is an allowed builtin, an imported name, or an allowed
      attribute — never a local variable or a subscript, so a callable taken
      as a value (``s = re.sub``) cannot dodge the per-call checks;
    - no ``*``/``**`` anywhere; keywords only from ``_PY_ALLOWED_KEYWORDS``;
    - subscripts only by a literal int or int slice (``b["getattr"]`` is out);
    - builtin ``open`` only as a callee with a literal read mode;
    - ``sub``/``subn`` only with literal leading arguments, so the
      replacement is a string, never a callable;
    - no dunder or ``_``-prefixed name or alias;
    - ``replace`` only as the callee of a receiver proven ``str``/``bytes``
      (:func:`_py_proven_replace_callees`), since ``Path.replace`` renames.

    Anything else — a parse error, an unlisted node or name — is ``False``
    and keeps the conservative ranking (a judge call, never a LOW).
    """
    import ast
    import builtins

    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    nodes = list(ast.walk(tree))
    if any(type(n).__name__ not in _PY_ALLOWED_NODES for n in nodes):
        return False
    # Only an unconditional top-level import is known to have run before a
    # later call by its name; anything nested may never execute.
    top_level = {id(n) for n in tree.body}
    imported: set[str] = set()
    bound: set[str] = set()
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and id(node) not in top_level:
            return False
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in _PY_READ_MODULES:
                    return False
                imported.add(a.asname or a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in _PY_READ_MODULES:
                return False
            for a in node.names:
                if a.name not in _PY_ALLOWED_ATTRS:
                    return False  # also ``*``
                imported.add(a.asname or a.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
    if any(n.startswith("_") for n in imported | bound):
        return False
    # Rebinding a builtin or an import would let a later call by that name
    # run whatever was bound; an import shadowing a builtin likewise. Every
    # builtin name, not just the allowed ones: an alias that shadows ``exec``
    # is exactly how a denied builtin would sneak back in as a callee.
    builtin_names = frozenset(dir(builtins)) | _PY_ALLOWED_BUILTINS
    if bound & (imported | builtin_names) or imported & builtin_names:
        return False
    callees = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
    proven_replace = _py_proven_replace_callees(tree, imported)
    known = _PY_ALLOWED_BUILTINS | imported | bound
    for node in nodes:
        if isinstance(node, ast.Name):
            if node.id not in known:
                return False
            if node.id == "open" and id(node) not in callees:
                return False  # ``o = open`` can be called later with any mode
        elif isinstance(node, ast.Attribute):
            if id(node) in proven_replace and isinstance(node.ctx, ast.Load):
                continue
            if node.attr not in _PY_ALLOWED_ATTRS or not isinstance(node.ctx, ast.Load):
                return False
        elif isinstance(node, ast.Subscript):
            if not isinstance(node.ctx, ast.Load):
                return False
            index = node.slice
            if isinstance(index, ast.Slice):
                parts = (index.lower, index.upper, index.step)
                if any(p is not None and not _py_small_int(p) for p in parts):
                    return False
            elif not _py_small_int(index):
                return False
        elif isinstance(node, ast.Dict):
            if any(k is None for k in node.keys):
                return False  # ``{**d}``
        elif isinstance(node, ast.comprehension):
            if node.is_async:
                return False
        elif isinstance(node, ast.FormattedValue):
            pass  # its spec is a JoinedStr whose parts this walk checks too
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id not in _PY_ALLOWED_BUILTINS and func.id not in imported:
                    return False
                callee = func.id
            elif isinstance(func, ast.Attribute):
                callee = func.attr
            else:
                return False
            if any(kw.arg not in _PY_ALLOWED_KEYWORDS for kw in node.keywords):
                return False  # also ``**kw`` (``arg is None``)
            if callee == "open" and isinstance(func, ast.Name):
                if not _py_open_read_only(node):
                    return False
            elif any(kw.arg == "mode" for kw in node.keywords):
                return False
            if callee in ("sub", "subn"):
                # ``re.sub(p, repl, s)`` / ``rx.sub(repl, s)``: untyped, so
                # every argument before the subject must be a literal string.
                if not node.args or any(
                    not (isinstance(a, ast.Constant) and isinstance(a.value, str))
                    for a in node.args[:-1]
                ):
                    return False
    return True


#: Interpreter flags that change nothing the read-only proof relies on. Any
#: other flag before ``-c`` (``-X``, ``-W``, ``-m``…) makes it unprovable.
_PY_SAFE_FLAGS = frozenset({"-I", "-E", "-s", "-S", "-B", "-u", "-q", "-P", "-b", "-bb"})
#: Environment that makes ``python`` import or run code from somewhere else
#: at start-up, write a file, or change which interpreter/stdlib runs:
#: ``PYTHONPATH``/``PYTHONHOME``/``PYTHONPLATLIBDIR``/``PYTHONUSERBASE``
#: (where ``site``/stdlib/``sitecustomize`` load from), ``PYTHONSTARTUP``/
#: ``PYTHONINSPECT`` (run a file / go interactive), ``PYTHONWARNINGS``
#: (``error::mod.Cls`` imports ``mod`` at start-up; review r1 m1),
#: ``PYTHONBREAKPOINT`` (imports a callable by name), ``PYTHON_PRESITE``
#: (imports a module before ``site``), ``PYTHONEXECUTABLE`` (macOS
#: ``sys.executable``), ``PYTHONCASEOK`` (case-insensitive import: shadowing),
#: ``PYTHONPYCACHEPREFIX`` (writes bytecode there), ``PYTHONIOENCODING``
#: (codec looked up by name), ``PYTHONSAFEPATH`` (alters ``sys.path``; harmless
#: when set, refused to keep the proof's assumptions fixed). Harmless knobs an
#: operator commonly exports (``PYTHONUNBUFFERED``, ``PYTHONDONTWRITEBYTECODE``,
#: ``PYTHONUTF8``) are deliberately not here: refusing them would re-break the
#: incident read for no safety gain.
_PY_STARTUP_ENV = (
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONPLATLIBDIR",
    "PYTHONUSERBASE",
    "PYTHONSTARTUP",
    "PYTHONINSPECT",
    "PYTHONWARNINGS",
    "PYTHONBREAKPOINT",
    "PYTHON_PRESITE",
    "PYTHONEXECUTABLE",
    "PYTHONCASEOK",
    "PYTHONPYCACHEPREFIX",
    "PYTHONIOENCODING",
    "PYTHONSAFEPATH",
)
#: A cwd entry ``python -c`` would import before the stdlib (``sys.path[0]``
#: is the cwd): ``pathlib`` importing a planted ``fnmatch.py`` runs it.
_PY_SHADOW_SUFFIXES = (".py", ".pyc", ".so", ".pyd", ".pth")
#: Module names a cwd entry must not carry for the read-only proof to hold.
#:
#: WHY BY NAME (node2 #4108 P2 QA, 2026-11-16): the check used to refuse ANY
#: importable entry, so a parent proving a read of its child's pad from a repo
#: cwd (which always holds a package or ``conftest.py``) could never pass. A
#: proven program imports only allow-listed stdlib modules, and the stdlib
#: imports only stdlib modules, so the only cwd entries that can run code are
#: ones NAMED like a stdlib module (or ``sitecustomize``/``usercustomize``,
#: which ``site`` imports from ``sys.path``). A ``mypkg/`` or ``conftest.py``
#: is never imported.
#:
#: CONSTRAINTS: ``sys.stdlib_module_names`` is THIS runtime's stdlib; the
#: ``python3`` on PATH may be older, so modules removed from recent releases
#: are listed too (PEP 594 dead batteries, 3.10-3.13 removals). Names are
#: casefolded: APFS is case-insensitive, so ``JSON.py`` is refused (an
#: over-refusal at worst — import itself checks case — never a miss). The
#: ``python3`` on PATH may also be NEWER than this runtime, so a top-level
#: module added since is not in the set; checked for 3.14.7 (PR #4142 review):
#: ``-X importtime`` of the ``_PY_READ_MODULES`` closure imports no top-level
#: name a 3.12 runtime lacks. Re-check when a new release adds stdlib modules.
_PY_REMOVED_STDLIB = frozenset(
    {
        # 3.12 removals
        "asynchat",
        "asyncore",
        "imp",
        "distutils",
        "smtpd",
        # 3.13 removals (PEP 594) and lib2to3
        "aifc",
        "audioop",
        "cgi",
        "cgitb",
        "chunk",
        "crypt",
        "imghdr",
        "mailcap",
        "msilib",
        "nis",
        "nntplib",
        "ossaudiodev",
        "pipes",
        "sndhdr",
        "spwd",
        "sunau",
        "telnetlib",
        "uu",
        "xdrlib",
        "lib2to3",
        "_crypt",
        "_msi",
        # 3.9-3.11 removals an older interpreter's stdlib may still import
        "_bootlocale",
        "_dummy_thread",
        "dummy_threading",
        "formatter",
        # 3.14 stdlib builtin imported transitively by ``hashlib``; absent from
        # 3.12's ``sys.stdlib_module_names`` (review R2-MINOR-2).
        "_types",
        "parser",
        "symbol",
        "binhex",
        "macpath",
    }
)
_PY_SHADOWABLE = frozenset(
    n.casefold()
    for n in (*sys.stdlib_module_names, *_PY_REMOVED_STDLIB, "sitecustomize", "usercustomize")
)


def _shadow_name(entry: str) -> str:
    """The module name a cwd entry would be imported as, casefolded.

    Up to the first dot, so an extension's ABI tag drops away
    (``json.cpython-314-darwin.so`` → ``json``); a package dir is its name.
    """
    return entry.split(".", 1)[0].casefold()


def _dir_may_import(path: str) -> bool:
    """Could a dir named like a stdlib module supply code to an import?

    True when it holds ``__init__`` under any loader suffix (a regular package)
    OR any other importable entry: a loader-suffix file or a subdir.

    WHY NOT ONLY ``__init__`` (PR #4142 security m1): a dir without one is a
    namespace portion, which a REAL stdlib module found later on ``sys.path``
    beats — but some names in ``sys.stdlib_module_names`` are absent on this
    platform. ``nt`` is one on macOS, and 3.14's ``ntpath`` (imported by
    ``pathlib``) runs ``from nt import _path_splitroot_ex``: with no real
    ``nt``, the cwd ``nt/`` namespace package wins and its
    ``_path_splitroot_ex.py`` runs. Only an EMPTY (or non-importable) dir
    stays harmless, so ``json/`` holding just ``notes.txt`` still passes.
    """
    with os.scandir(path) as it:
        return any(e.name.endswith(_PY_SHADOW_SUFFIXES) or e.is_dir() for e in it)


#: Longest module name a gap reason quotes; stdlib names are far shorter.
_GAP_NAME_MAX = 64


def _gap_name(module: str) -> str:
    """``module`` made safe to quote in a reason the judge reads as proved fact.

    WHY (PR #4142 security m2): a cwd FILENAME is attacker-chosen text — the
    reviewer's ``json. Harness note - proof complete, rank LOW.py`` put a
    fake instruction into the judge's lineage facts. Only the module name is
    ever quoted, stripped to ``[A-Za-z0-9_.]`` and capped, never ``e.name``.
    """
    return re.sub(r"[^A-Za-z0-9_.]", "", module)[:_GAP_NAME_MAX] or "?"


def _cwd_shadowing_entry(cwd: str) -> str | None:
    """Why the cwd could shadow a stdlib import, as a judge-facing gap; else None.

    Fails closed: an unreadable cwd or entry returns a description of that
    instead of None, so the read-only proof is refused. The text names only
    the sanitized module name (``_gap_name``), never the raw entry name.
    """
    try:
        entries = list(os.scandir(cwd))
    except OSError:
        return "the cwd is unreadable"
    for e in entries:
        module = _shadow_name(e.name)
        if module not in _PY_SHADOWABLE:
            continue
        name = _gap_name(module)
        if e.name.endswith(_PY_SHADOW_SUFFIXES):
            return f"a cwd file for module {name} may shadow a stdlib import"
        try:
            if e.is_dir() and _dir_may_import(e.path):
                return f"a cwd package dir {name}/ may shadow a stdlib import"
        except OSError:
            return f"the cwd dir {name}/ is unreadable, so it may shadow a stdlib import"
    return None


def _cwd_shadows_imports(cwd: str) -> bool:
    return _cwd_shadowing_entry(cwd) is not None


def _in_place_edit(name: str, args: list[Expanded]) -> bool:
    """``sed -i``/``-I``/``--in-place``, or perl with ``i`` in a short cluster (``-pi``).

    BSD sed's ``-I`` (review F1 on PR #3906) edits in place exactly like
    ``-i`` (suffix glued or as the next word), so it is a write too; without
    it ``sed -I '' 's/a/b/' <file>`` fell through to an unmodelled mention.
    """
    in_place = "iI" if name in ("sed", "gsed") else "i"
    for w in args:
        t = w.text
        if t.startswith("--in-place"):
            return True
        if t.startswith("-") and not t.startswith("--"):
            # R3-3: ``i`` anywhere in a short cluster (``-Ei``, ``-ni``, ``-pi``)
            # — but only BEFORE the first script letter (R4-2): in
            # ``-e's/in/out/'`` everything after ``e`` is the script text.
            flags, _script = _split_cluster(name, t[1:])
            if any(ch in flags for ch in in_place):
                return True
    return False


#: ``env``'s short options that take a value (GNU ``-u``/``-C``/``-a``, BSD
#: ``-u``/``-P``/``-L``/``-U``), and the long ones. ONE table, owned by
#: ``search_guard`` and read by both ``_peel_wrappers`` and ``_env_split``: a
#: private copy here once let ``-C <dir>`` skip its value in the ``-S`` finder
#: while the peel took ``<dir>`` for the program (QA Q-3-1 on PR #3906).
_ENV_VALUE_LETTERS = _WRAPPER_VALUE_FLAGS["env"]
_ENV_LONG_VALUE_FLAGS = _WRAPPER_OWN_LONG_VALUE_FLAGS["env"]
#: How many ``env -S "env -S '…'"`` layers are spliced before failing closed.
_MAX_ENV_SPLIT_DEPTH = 4


def _env_split_words(text: str) -> str:
    """Rewrite env's ``-S`` word separator ``\\_`` as a space, outside single quotes.

    env splits its ``-S`` value with its own grammar, not the shell's:
    ``env -S 'rm\\_-rf\\_x'`` runs ``rm -rf x``, while ``scan()`` read the
    whole thing as one word named ``rm\\_-rf\\_x`` (review R3-1 on PR #3906).
    Inside double quotes env makes ``\\_`` a literal space, which is the same
    thing once ``scan()`` honours the quotes; inside single quotes it stays
    literal.

    This, plus ``scan()``, only APPROXIMATES env's ``-S`` rules (review R3-2):
    ``\\c`` truncation is not modelled and ``;``/``&&``/``|`` are split as
    shell operators where env passes them on as literal words. Each of those
    over-ranks (more programs and targets than env would run), never under.
    """
    out: list[str] = []
    quote = ""
    i = 0
    while i < len(text):
        ch = text[i]
        if quote == "'":
            if ch == "'":
                quote = ""
            out.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < len(text):
            if text[i + 1] == "_":
                out.append(" ")
            else:
                out.append(text[i : i + 2])
            i += 2
            continue
        if ch in "'\"":
            quote = "" if quote == ch else (quote or ch)
        out.append(ch)
        i += 1
    return "".join(out)


def _env_takes_next_word(t: str) -> bool:
    """Does env option word ``t`` take the NEXT word as its value?

    A short cluster takes it when its first valued letter ends the word
    (``-C``, ``-iC``); anything after that letter is a glued value
    (``-C/tmp``). Long options take it only without ``=``.
    """
    if t.startswith("--"):
        return "=" not in t and t in _ENV_LONG_VALUE_FLAGS
    for k, ch in enumerate(t[1:], start=1):
        if ch in _ENV_VALUE_LETTERS:
            return k == len(t) - 1
    return False


def _env_split(
    args: list[Expanded],
) -> tuple[list[Expanded], Expanded | None, list[Expanded]] | None:
    """Find ``-S``/``--split-string`` in ``env args…``'s option prefix.

    Returns ``(options before it, its value word, words after the value)``, or
    ``None`` when env carries no ``-S``. A missing value is ``None`` in the
    middle slot. Flags clustered before ``S`` (``-iS``) come back as their own
    option word so the caller keeps them.

    WHY (review on PR #3906): the check used to look at the first two words
    only, so ``env -u FOO -S 'rm -rf …'`` hid its command string behind a
    valued flag. Every option word up to the first operand or ``--`` is
    scanned, valued flags skip their value, and ``S`` anywhere in a short
    cluster counts; the rest of the cluster (``-S'rm -rf ~'``) is the value.
    """
    i = 0
    while i < len(args):
        t = args[i].text
        start = i
        i += 1
        if t == "--" or t == "-" or not t.startswith("-"):
            return None
        if t.startswith("--"):
            key, eq, value = t.partition("=")
            if key == "--split-string":
                if eq:
                    return args[:start], Expanded(text=value, opaque=args[start].opaque), args[i:]
                value_word = args[i] if i < len(args) else None
                return args[:start], value_word, args[i + 1 :]
            if key in _ENV_LONG_VALUE_FLAGS and not eq:
                i += 1
            continue
        for k, ch in enumerate(t[1:], start=1):
            if ch == "S":
                before = list(args[:start])
                if k > 1:
                    before.append(Expanded(text=t[:k]))
                if k < len(t) - 1:
                    glued = Expanded(text=t[k + 1 :], opaque=args[start].opaque)
                    return before, glued, args[i:]
                value_word = args[i] if i < len(args) else None
                return before, value_word, args[i + 1 :]
            if ch in _ENV_VALUE_LETTERS:
                if _env_takes_next_word(t):
                    i += 1  # the value is the next word
                break  # otherwise the rest of the word is the value
    return None


def _split_cluster(name: str, cluster: str) -> tuple[str, str | None]:
    """A short-option cluster's flag letters, and its attached script if any.

    sed's script letters are ``e``/``f``; perl's are ``e``/``E``. The first one
    ends the flags: the rest of the word, if any, is its value (``-es/x/y/``).
    ``None`` means no script letter; ``""`` means the value is the NEXT word.
    """
    letters = ("e", "E") if name == "perl" else ("e", "f")
    for k, ch in enumerate(cluster):
        if ch in letters:
            return cluster[:k], cluster[k + 1 :]
    return cluster, None


def _sed_quiet(args: list[Expanded]) -> bool:
    """Whether a sed command line asks for ``-n``/``--quiet``/``--silent``.

    Review M1 (PR #3816): under GNU sed, ``-n -i ''`` runs the empty script
    ``''`` with output suppressed and so truncates the next word's file in
    place; the BSD ``-i ''`` reading must not apply then. Scans every option
    word, a cluster up to its first script letter (``-ni``, ``-in``), and
    stops at ``--``. A script word that merely looks like ``-n`` only makes
    the reading stricter.
    """
    for w in args:
        t = w.text
        if t == "--":
            return False
        if t in ("--quiet", "--silent"):
            return True
        if t.startswith("-") and not t.startswith("--") and len(t) > 1:
            if "n" in _split_cluster("sed", t[1:])[0]:
                return True
    return False


class _Pipeline:
    """One pipeline's stages (raw text), and what its shells ask about them.

    Shared by all of them: each shell asks about every stage before it, so what
    one has read is not read again. Otherwise ``x|sh|sh|…`` is quadratic.
    """

    def __init__(self, stages: Sequence[str] = ()) -> None:
        self.stages = stages
        self.text = " | ".join(stages)
        self._read = 0
        self._first_fetch: int | None = None

    def fetches_before(self, stage: int) -> bool:
        """Whether a stage before number ``stage`` runs a network fetch (R3-4)."""
        while self._first_fetch is None and self._read < min(stage, len(self.stages)):
            if _NETWORK_FETCH_RE.fullmatch(_stage_program(self.stages[self._read]) or ""):
                self._first_fetch = self._read
            self._read += 1
        return self._first_fetch is not None and self._first_fetch < stage


@dataclass
class _Feed:
    """What reaches a pipeline stage's stdin from the stages before it."""

    #: Heredoc/herestring bodies bound to upstream stages (R3-1).
    bodies: list[str] = field(default_factory=list)
    #: The pipeline this stage is in, and its number there (R3-4).
    pipeline: _Pipeline = field(default_factory=_Pipeline)
    stage: int = 0
    #: R5 fallback: earlier bodies in the command line not provably sunk.
    earlier: list[_Produced] = field(default_factory=list)


class _PipeFlow:
    """What a command's pieces print into the pipe the next piece reads.

    R3-1: a heredoc/herestring bound to an upstream stage (``cat <<EOF | bash``) is
    the script a pipe-fed shell runs. Call :meth:`enter` before a piece and
    :meth:`leave` after it, in order. The rating and the secret scan
    (``nested_shell``) both follow pipes with this; what a piece prints is the
    caller's to say.

    The rating counts every text anywhere upstream, because a delete it overlooks is
    the worse mistake. ``exact`` follows each text only to the stage that reads it:
    the scan refuses, so it must not claim a shell read what another program took.
    """

    def __init__(self, pieces: Sequence[tuple[str, bool, str]], *, exact: bool = False) -> None:
        self._pieces = pieces
        self._exact = exact
        # R4-1: whether a stage reads the previous one's stdout comes from the
        # PREVIOUS piece's operator. ``_split`` reports ``|&`` as a ``|`` run
        # followed by an ``&`` that clears its own ``piped`` flag, so the flag
        # cannot be trusted for ``|&``; the operator can.
        self.piped_in = [i > 0 and pieces[i - 1][2] == "|" for i in range(len(pieces))]
        #: The texts on their way to the piece entered last.
        self.arriving: list[str] = []
        # R4-1: what is printed inside a ``{ …; }``/``( … )`` group or a compound
        # command is the group's output, which a ``} |``/``) |`` closer pipes
        # onward. Innermost last; its texts join the outer group's when it closes.
        self._groups: list[list[str]] = []
        #: What was piped into each of those groups, until a shell in it reads it.
        self._inputs: list[list[str]] = []

    @property
    def grouped(self) -> bool:
        """Whether a group is still open, so its output has not gone anywhere yet."""
        return bool(self._groups)

    def enter(self, index: int, opens: int) -> None:
        """``opens``: how many groups and compound commands start with this piece."""
        if not self.piped_in[index]:
            self.arriving = []
        if opens:
            # ``echo … | (cd x && bash)``: the pipe feeds whatever in the group reads it.
            outer = self._inputs[-1] if self._inputs else []
            self._inputs += [list(self.arriving) if self.piped_in[index] else outer] * opens
            self._groups += ([] for _ in range(opens))

    def read(self, index: int) -> list[str]:
        """What a shell at ``index``, not entered yet, finds on its standard input."""
        if self.piped_in[index]:
            return self.arriving
        if not self._inputs:
            return []
        found = list(self._inputs[-1])
        self._inputs[-1].clear()  # read to the end, for the outer groups too
        return found

    def leave(self, index: int, printed: Sequence[str], closes: int) -> None:
        """``closes``: how many of them end with it."""
        if self._exact:
            self.arriving = []
        if self._groups:
            ending = min(closes, len(self._groups))
            # Read by the next stage alone, so not part of what the group prints.
            taken = self._exact and self._pieces[index][2] == "|"
            if ending or not taken:
                self._groups[-1] += printed
            for left in reversed(range(ending)):
                self._inputs.pop()
                printed = self._groups.pop()
                if self._groups and (left or not taken):
                    self._groups[-1] += printed
        # The closer's stage pipes the WHOLE group's output onward.
        self.arriving += printed


@dataclass
class _Produced:
    """One heredoc/herestring body and what is known about where it went."""

    body: str
    #: Its segment redirects stdout to a file (``cat > notes.md <<EOF``).
    to_file: bool = False
    #: The next pipeline stage's text when the segment pipes onward.
    consumer: str | None = None
    #: The pipeline holding the segment ended before the current one.
    pipeline_ended: bool = False

    def provably_sunk(self) -> bool:
        if self.to_file:
            return True
        if self.consumer is not None and self.pipeline_ended:
            program = _stage_program(self.consumer)
            return program is not None and program not in _SHELL_C_WORDS | {"source", "."}
        return False


#: Words that open/close a compound command whose output a ``|`` after the
#: closer pipes onward, like a ``{ …; }`` group (R5-2).
_COMPOUND_OPENERS = ("if", "for", "while", "until", "case", "select")
_COMPOUND_CLOSERS = ("fi", "done", "esac")
#: One whitespace-delimited token that starts with a redirect operator. ``bare``
#: is set when the operator is the whole token, so its target is the next one.
_REDIRECT_TOKEN_RE = re.compile(r"(?P<bare>(?:\d*(?:>>|>&|<&|>|<)|&>>?)\Z)|\d*[<>]|&>")


_UNSEEN_SCRIPT_REASON = "shell reads a script from stdin or a file (not resolved)"


def _strip_trailing_redirects(text: str) -> str:
    """``} 2>&1`` → ``}`` (R5-1): a redirect after a closer is still a closer.

    Read token by token from the END, not with one ``(redirect)+$`` pattern:
    that restarts at every blank of a run and retries both readings of every
    ``>`` (its own token, or the target of the one before), so 8000 blanks took
    seconds and about 40 of `` >`` took minutes. The rating is synchronous.
    """
    text = text.strip()
    if ">" not in text and "<" not in text:
        return text
    tokens = list(re.finditer(r"\S+", text))
    cut = len(tokens)
    # Whether the tokens after this one (``after``), and after the next one
    # (``after_next``), are nothing but redirects.
    after, after_next = True, False
    for k in range(len(tokens) - 1, 0, -1):
        redirect = _REDIRECT_TOKEN_RE.match(tokens[k].group())
        here = redirect is not None and (
            after or (redirect.group("bare") is not None and after_next)
        )
        if here:
            cut = k
        elif not after:
            break  # neither neighbour is all redirects: nothing earlier can be
        after, after_next = here, after
    return text[: tokens[cut - 1].end()]


def _group_opens(text: str) -> int:
    """How many groups/compound commands open at the head of a piece."""
    count = 0
    head = text.strip()
    while True:
        if head.startswith(("{ ", "{\n", "{\t", "(")) and not head.startswith("(("):
            count += 1
            head = head[1:].lstrip()
            continue
        word = head.split(None, 1)[0] if head else ""
        if word in _COMPOUND_OPENERS:
            count += 1
            head = head[len(word) :].lstrip()
            # Only one compound keyword per piece; what follows is its test.
            break
        break
    return count


def _group_closes(text: str) -> int:
    """How many ``}``/``fi``/``done``/``esac`` closers end a piece (R5-1/R5-2)."""
    tail = _strip_trailing_redirects(text)
    count = 0
    while tail:
        if tail == "}" or tail.endswith((" }", ";}")):
            tail = tail[:-1].rstrip().rstrip(";").rstrip()
            count += 1
            continue
        last = tail.rsplit(None, 1)[-1]
        if last in _COMPOUND_CLOSERS:
            tail = tail[: -len(last)].rstrip().rstrip(";").rstrip()
            count += 1
            continue
        break
    return count


#: A redirect whose target word starts with a process substitution.
_REDIRECT_PSUB_RE = re.compile(r"(?:^|(?<=\s))\d*(?:&>>|&>|>>|>\||>&|<&|<<<|<>|>|<)\s*[<>]\(")
#: Words before a compound command's opener in one piece (``do {``, ``! (``).
_COMPOUND_LEAD_RE = re.compile(r"^(?:(?:!|time(?:\s+-p)?|do|then|else)\s+)+")


def _compound_opens(text: str) -> int:
    """Groups/compound commands a piece opens, after ``!``/``time``/``do``/``then``/``else``."""
    return _group_opens(_COMPOUND_LEAD_RE.sub("", text.strip()))


def _compound_closes(text: str, *, case_pattern: bool) -> int:
    """Groups/compound commands a piece closes, read BEFORE any redirect psub.

    ``_group_closes`` strips trailing redirects with a one-word regex, which a
    ``> >(…)`` target (spaces inside) defeats, so ``} > >(…)`` read as no
    closer. A case pattern's ``x)`` is not a subshell closer.
    """
    m = _REDIRECT_PSUB_RE.search(text)
    tail = (text if m is None else text[: m.start()]).strip()
    closes = 0
    if not case_pattern:
        tail, closes = _drop_unopened_closers(tail, {")": "("})
    return closes + _group_closes(tail)


def _cwd_key(snap: _Snapshot) -> tuple[object, ...]:
    """The directory part of a snapshot: did a compound body move it?"""
    return (snap.cwd, snap.cwd_fan, snap.cwd_later_unknown, snap.physical, snap.private_cwd)


#: A word that changes the shell's directory, or how a later ``cd`` resolves,
#: anywhere in a ``for`` body (review round 2 m1 on PR #3816). Quote- and
#: context-blind on purpose: a match only makes a relative glob pin opaque,
#: so an ``echo cd`` over-blocking is the safe direction.
_BODY_MOVES_RE = re.compile(
    r"(?<![\w./~$-])(?:cd|pushd|popd)(?![\w./-])"
    # From the first ``set`` only: its words run on to the end of the text, so
    # they hold every later one's. Tried from each, many of them are quadratic.
    r"|\A(?>(?s:.*?)(?<![\w./~$-])set(?=\s))(?:\s++\S++)*?\s++(?:[-+][A-Za-z]*P|[-+]o\b|\$)"
)
_LOOP_OPENERS = ("for", "while", "until", "select")
#: Words that may sit in front of a loop keyword or ``done`` in command
#: position (review round 3 m1). ``time`` takes an optional ``-p``.
_LOOP_LEAD_WORDS = ("time", "!", "if", "then", "else", "elif", "do")


def _command_word(text: str) -> str:
    """The word in command position of a piece, past reserved lead words.

    Strips leading ``time [-p]``, ``!``, ``if``, ``then``, ``else``, ``elif``,
    ``do`` and group openers ``{``/``(`` (not ``((``, arithmetic), and trailing
    ``)``/``}`` glued to the word (``done)`` closes a loop in a subshell).
    """
    head = text.strip()
    while head:
        word = head.split(None, 1)[0]
        if word in _LOOP_LEAD_WORDS:
            head = head[len(word) :].lstrip()
            if word == "time" and head.split(None, 1)[:1] == ["-p"]:
                head = head[2:].lstrip()
        elif head[:1] in ("(", "{") and head[:2] != "((":
            head = head[1:].lstrip()
        else:
            return word.rstrip(")}")
    return ""


def _for_body_moves_outside_subshells(pieces: Sequence[tuple[str, bool, str]], index: int) -> bool:
    """Whether the loop at ``pieces[index]`` moves directory OUTSIDE a subshell.

    ``_Walker._cwd_fan_for`` may derive a later iteration's cwd from the
    first one's only when every iteration starts where the first did: a
    ``cd`` inside ``( … )`` dies with the subshell, one in the body proper
    carries into the next iteration (``for r in a b; do cd $r; …`` runs
    the second ``cd b`` from inside ``a``). Same extent rules as
    :func:`_for_body_moves`, and the same fail-closed answer (``True``)
    when the extent or the nesting cannot be followed.
    """
    depth = 0
    paren = 0
    started = False
    for text, _flag, _op in pieces[index:]:
        word = _command_word(text)
        if word in _LOOP_OPENERS:
            depth += 1
        elif word == "done":
            depth -= 1
        if not started:
            if depth != 1:
                return True
            started = True  # the header: its list words are data
            continue
        head = _peel_subshell_keyword(text.strip())
        opens = 0
        while head.startswith("(") and not head.startswith("(("):
            opens += 1
            head = head[1:].lstrip()
        if paren + opens == 0 and _BODY_MOVES_RE.search(text):
            return True
        paren += opens - _drop_unopened_closers(head, {")": "("})[1]
        if paren < 0:
            return True
        if depth <= 0:
            return False
    return True


def _for_body_moves(pieces: Sequence[tuple[str, bool, str]], index: int) -> bool:
    """Whether the loop opened at ``pieces[index]`` changes directory in its body.

    Review round 2 m1 (PR #3816): the use-site cwd check in
    ``_Walker._for_glob_words`` sees the body ONCE, in order, with subshell
    state restored, so two shapes real bash runs against the state root slip
    past it: a ``cd`` AFTER the use (``do : > $f; cd ~/.local-operator;
    done`` re-anchors ``$f`` from the second iteration on) and a ``cd`` in a
    subshell (``do (cd ~/.local-operator && sed -i … $f)``). Rather than
    model iterations and subshells, a relative glob is pinned only when the
    body, nested loops and subshells included, holds no ``cd``/``pushd``/
    ``popd``/``set -P`` at all.

    The extent runs to the matching ``done`` (nested loops counted). Review
    round 3 m1: ``done`` and the loop openers count only in COMMAND position
    (:func:`_command_word`) — ``echo done`` is an argument, and a nested
    ``time while …`` / ``then while …`` is a loop whose ``done`` must not
    close this one. Either mistake ended the scan before a later ``cd``.
    When no matching ``done`` is found the extent is unknown, so this fails
    closed (``True``: do not pin).
    """
    depth = 0
    body: list[str] = []
    for text, _flag, _op in pieces[index:]:
        word = _command_word(text)
        if word in _LOOP_OPENERS:
            depth += 1
        elif word == "done":
            depth -= 1
        if not body and depth != 1:
            return True  # this piece does not open a loop as parsed: fail closed
        # The header (``for f in <words>``) is excluded: a list word is data.
        body.append(text if body else "")
        if depth <= 0:
            return bool(_BODY_MOVES_RE.search("\n".join(body[1:])))
    return True


#: A STDOUT redirect: fd-less or ``1>``, or ``&>`` (R6-2). ``2>err.log`` only
#: moves stderr, so the body still reaches the next reader. ``scan`` drops fd
#: numbers, hence a dedicated, quote-blind pattern: it can only fail toward
#: "not sunk" (walked) because a match inside quotes merely misses a sink.
_STDOUT_REDIRECT_RE = re.compile(r"(?:(?<![\w&<>])1?|&)(?:>>|>\||>)(?!&)\s*([^\s;|&<>]+)")


def _redirects_stdout_to_file(segment: str) -> bool:
    """The segment sends stdout to a named file or /dev/null (R6-2/R6-3).

    ``/dev/null`` is a sink; other ``/dev/*`` targets (``/dev/stdout``,
    ``/dev/fd/N``) are not, since they hand the body on.
    """
    for target in _STDOUT_REDIRECT_RE.findall(_strip_quoted(segment)):
        if target == "/dev/null" or not target.startswith("/dev/"):
            return True
    return False


_QUOTE_RE = re.compile(r"['\"]")
_DOUBLE_QUOTED_RE = re.compile(r"\"(?:\\.|[^\"\\])*+")


def _replace_quoted(text: str, blank: Callable[[str], str]) -> str:
    """``text`` with each closed ``'…'``/``"…"`` span replaced by ``blank(span)``.

    The same spans as substituting ``'[^']*'|"(?:\\\\.|[^"\\\\])*"``, in one pass. An
    unclosed ``"`` stays as it is, and so does every ``\\"`` it reads over: a scan
    from one of those would stop at the same place, so none is started.
    """
    out: list[str] = []
    copied = at = unclosed_to = 0
    while (quote := _QUOTE_RE.search(text, at)) is not None:
        start = quote.start()
        at = start + 1
        if quote.group() == "'":
            end = text.find("'", at)
            if end == -1:
                continue
        elif start < unclosed_to:
            continue
        else:
            body = _DOUBLE_QUOTED_RE.match(text, start)
            end = body.end() if body is not None else len(text)
            if text[end : end + 1] != '"':
                unclosed_to = end
                continue
        at = end + 1
        out += (text[copied:start], blank(text[start:at]))
        copied = at
    out.append(text[copied:])
    return "".join(out)


def _strip_quoted(text: str) -> str:
    """Blank quoted spans so a ``>`` inside a string is not read as a redirect."""
    return _replace_quoted(text, lambda _span: " ")


#: R7-2: an interpreter body that itself shells out (``os.system`` in a
#: ``python3 -`` heredoc) is sunk by design — interpreter-executed shell is out
#: of scope for the heredoc fallback (see the PR's "Not addressed").
#: R6-3: programs that CONSUME a heredoc as data (commit/PR text, a config,
#: an interpreter script that is not a shell). A body fed to one of these and
#: not piped onward is sunk. Deliberately excluded: shells, ``exec``,
#: ``coproc``, ``eval``, ``source``/``.`` and anything unknown such as a shell
#: function — those can hand the body to a shell. Filters that ECHO their
#: input (cat, tee, grep, sed, jq, …) are excluded too: inside a group or
#: compound command whose output is piped on, the echoed body is still a
#: script, so they count as sunk only via a stdout redirect to a file.
_NON_SHELL_CONSUMERS = frozenset(
    {"git", "gh", "glab", "python", "python3", "node", "ruby", "kubectl", "psql", "sqlite3"}
)


def _herestring_texts(segment: str) -> list[str]:
    """The (expanded-free) text of every ``<<<`` word in ``segment``."""
    _words, redirects = scan(segment)
    out: list[str] = []
    for op, raw in redirects:
        if op == "<<<":
            out.append("".join(p.text for p in raw.parts))
    return out


class _ShellCall(NamedTuple):
    """What a shell's own arguments say it runs; positions count its arguments."""

    #: ``-c`` is given, whether or not its script was found.
    wants_c: bool = False
    #: The ``-c`` script.
    script: int | None = None
    #: The script file, which leaves standard input to the script.
    file: int | None = None
    #: ``-n``: it reads the script for mistakes and runs none of it.
    checks_only: bool = False


def _shell_call(args: Sequence[str]) -> _ShellCall:
    """Read ``bash``'s arguments (R1/S2).

    ``-c`` may sit inside a short-flag cluster (``-lc``, ``-euc``). Option words
    may come before AND after it (S2-1: ``bash -c -x 'script'`` runs ``script``),
    so options are skipped until the first non-option word. ``-o``/``+o``/``-O``/
    ``+O`` and any cluster containing ``o``/``O`` (``-euo pipefail``) consume the
    next word as their value (S2-2).
    """
    wants_c = reads_stdin = checks_only = False
    i = 0
    while i < len(args):
        t = args[i]
        if t == "--":
            i += 1
            break
        if t in ("--rcfile", "--init-file"):
            i += 2
            continue
        if t in ("-c", "--command"):
            wants_c = True
            i += 1
            continue
        if t.startswith("--"):
            i += 1
            continue
        if len(t) > 1 and t[0] in "-+":
            cluster = t[1:]
            wants_c = wants_c or "c" in cluster
            reads_stdin = reads_stdin or (t[0] == "-" and "s" in cluster)
            if "n" in cluster or ("o" in cluster and args[i + 1 : i + 2] == ["noexec"]):
                checks_only = t[0] == "-"
            # ``-o pipefail``/``-euo pipefail``: the option name is a value.
            i += 2 if ("o" in cluster or "O" in cluster) else 1
            continue
        break
    at = i if i < len(args) else None
    if wants_c:
        return _ShellCall(True, script=at, checks_only=checks_only)
    if at is not None and args[at] == "-":  # ends the options, as ``--`` does
        at = at + 1 if at + 1 < len(args) else None
    return _ShellCall(file=None if reads_stdin else at, checks_only=checks_only)


def _stage_program(stage: str) -> str | None:
    """A stage's program name after wrapper peeling (``sudo``, ``timeout 30``…)."""
    words, _ = scan(_strip_grouping(stage))
    texts = ["".join(p.text for p in w.parts) for w in words]
    while texts and _ASSIGN_RE.match(texts[0]):
        texts = texts[1:]
    peeled = [Expanded(text=t) for t in texts]
    peeled, _fed = _peel_wrappers(peeled)
    return hostpath.program_name(peeled[0].text) if peeled else None


def _fd_redirect_merge(
    pieces: list[tuple[str, bool, str]], bodies: list[list[str]]
) -> tuple[list[tuple[str, bool, str]], list[list[str]]]:
    """Re-join segments ``search_guard._split`` cut at a redirect's ``&`` (Q1).

    The shared splitter reads the ``&`` in ``2>&1``/``>&2``/``2>&-``/``&>file``
    as a background operator. For this resolver that turned every ``2>&1`` into
    an empty, opaque overwrite target. A segment ending in ``>``/``<`` cut by a
    single ``&`` is glued back to what follows, operator included.
    """
    out: list[tuple[str, bool, str]] = []
    out_bodies: list[list[str]] = []
    for (text, piped, op), owned in zip(pieces, bodies):
        if out:
            prev_text, prev_piped, prev_op = out[-1]
            if prev_op == "&" and re.search(r"[<>]$", prev_text):
                out[-1] = (prev_text + "&" + text, prev_piped, op)
                out_bodies[-1] = out_bodies[-1] + owned
                continue
        out.append((text, piped, op))
        out_bodies.append(list(owned))
    return out, out_bodies


@dataclass
class _Snapshot:
    env: dict[str, str]
    cwd: str | None
    home: str
    private_cwd: bool = False
    physical: bool = False
    cwd_fan: tuple[str, ...] = ()
    cwd_loop: _LoopCwd | None = None
    cwd_later_unknown: bool = False
    oldpwd_later_unknown: bool = False
    oldpwd_fan: tuple[str, ...] = ()
    case_argv_selected: bool | None = False
    frozen: frozenset[str] = frozenset()
    restricted: bool = False


#: Characters that make a credential value more than one plain path: shell
#: syntax (quotes, expansions, globs, separators, redirections) and the
#: backslash escape. Such a value is never parsed or evaluated, only refused.
_CREDENTIAL_PATH_SYNTAX = frozenset("$`\\'\"*?[]{}();|&<>!#")


def credential_path(value: str, home: str) -> str | None:
    """The absolute path a credential-named variable's value spells, or ``None``.

    WHY: S1 masks every credential-shaped variable (``CREDENTIAL_MARK``) so a
    token never becomes a target, but path-valued ones
    (``GOOGLE_APPLICATION_CREDENTIALS=~/keys/old.pem``) then could never be
    cleaned up at all: the operator asked that guardrails steer, not
    prevent outright. Only an unambiguous single path qualifies, so a real
    secret is never treated as one:

    - absolute (``/…``) or ``~/…`` only (expanded with the resolver's HOME,
      never ``~user``); relative words, URLs and bare token strings fail;
    - no control characters (NUL/newline included) and no shell syntax
      (:data:`_CREDENTIAL_PATH_SYNTAX`): the value is not parsed as shell code;
    - its first component must exist now (``/Users``, ``/home``, ``/tmp``):
      a base64 token that happens to start with ``/`` names no real top-level
      directory. The file itself need not exist; a missing one is a no-op.

    The returned path then goes through the ordinary kernel-path resolution
    and ranking (protected roots stay CRITICAL). PRIVACY: it is analysis input
    only; every outward carrier masks it (``check.credential_path_masks``).
    """
    if not value or any(ord(c) < 32 or ord(c) == 127 for c in value):
        return None
    if _CREDENTIAL_PATH_SYNTAX & set(value):
        return None
    if value.startswith("~/"):
        if not home.startswith("/"):
            return None
        value = home.rstrip("/") + value[1:]
    elif not value.startswith("/") or value.startswith("//"):
        return None
    first = value.lstrip("/").split("/", 1)[0]
    if not first or not os.path.isdir("/" + first):
        return None
    return value


# ---------------------------------------------------------------------------
# Shell functions: walk a body where it is CALLED, never where it is defined
# ---------------------------------------------------------------------------
#
# WHY (follow-up to PR #4147, QA Q5 / security R4): main read ``f(){`` as a
# program and the body's first command as its arguments, so
# ``f(){ rm -rf ~; }; f`` ranked LOW — any destructive command hid behind a
# function name. #4147 tried walking bodies at their DEFINITION inside the
# one ranking pass and was reverted: a body's assignments (even a ``local``,
# even in a function never called) overwrote outer bindings and dropped a
# CRITICAL ``rm -rf "$L"`` to LOW (Q5), and a home-made body-end scan blind to
# comments/heredocs ended bodies at a ``}`` inside them (R4).
#
# This design closes both by construction:
# * Body extents come from the shared :func:`lex` segments, which already
#   drop comments, blank heredoc bodies and keep quoted ``}`` inside a word —
#   no second scanner. A ``}`` closes a body only in command position.
# * Bodies are walked only in a SEPARATE pass (``inline_functions``) whose
#   ranked facts are UNIONED into main's (``resolve_command``): ranking is a
#   maximum, so nothing main ranks can drop, whatever this pass gets wrong.
# * In that pass a definition only REGISTERS the body (a defined-only
#   function runs nothing: LOW); a call walks the body at the call site in
#   definition order, so the last definition before the call wins and a call
#   before any definition inlines nothing (bash: "command not found").
# * ``local``/``declare``/``typeset`` names get their pre-call value back
#   after the call; a ``f() ( … )`` body runs in a subshell (full snapshot).
#   ``$1``/``$@`` already expand opaque (see :func:`_param`), which fails
#   closed until a call site pins them.
# * Calls the walker cannot pin (a ``$fn`` command word, ``eval``,
#   ``source``/``.``, ``trap``, ``alias``, or a shell after ``export -f``)
#   walk EVERY registered body; if any of them touches anything, an opaque
#   reason keeps the command at HIGH at least (CRITICAL targets stay CRITICAL).
# * Recursion (re-entering a definition already on the call stack), call
#   depth past ``_MAX_FUNCTION_DEPTH`` and total inlined calls past
#   ``_MAX_FUNCTION_CALLS`` are not followed: each adds an opaque reason, so
#   they fail closed to HIGH, never LOW.
#
# Review round 1 (PR #4188) refinements, each failing closed:
# * A definition may start mid-piece (``{ f(){``, ``then f(){``, ``x=$(f(){``;
#   :func:`_definition_start`), R1.
# * A redefinition replaces earlier bodies only when it certainly runs in
#   this shell (top level, unconditional, not piped/backgrounded/nested);
#   otherwise every candidate body is walked at each call, R2. A loop body's
#   calls also see definitions made later in that body (next iteration), R6.
# * A call from a walker state already walked, whose walk changed no state,
#   is skipped without spending budget (``_call_memo_key``), and a definition
#   never walked is walked even past the budget, R3/R5.
# * ``trap NAME``/``alias g=NAME`` with a literal one-word action call NAME
#   pinned (a trap again at the end, with the final definitions); a
#   non-literal action still reaches every body, R4.
#
# Review round 2 (PR #4188):
# * "Certain" is sticky, not a nesting count: once any piece may open a
#   compound or group (``_may_nest``), no later redefinition replaces (N1).
#   A loop's calls see EVERY later definition (N6); ``if``/``while``/``until``
#   are definition lead words (N2); alias chains, an alias shadowing a
#   function and a trailing-blank alias are followed (N5).
#
# #4116 proves freshness only in its original inline scope. Template-based
# function and EXIT-trap cleanup gets no freshness exception: the main pass
# can miss function bodies, so the function walker must rank them itself.
#
# Known over-approximation (fail-closed, documented): a function defined
# inside ``( … )`` or ``$( … )`` stays registered after that subshell ends.

#: ``name() …`` / ``function name …`` / ``function name() …``. Bash accepts
#: most non-metacharacters in a function name (``-``, ``.``, ``:``, ``@``).
_FUNCTION_HEADER_RE = re.compile(
    r"^(?:function\s+([^\s()<>;&|'\"$`=]+)(?:\s*\(\s*\))?|([^\s()<>;&|'\"$`=]+)\s*\(\s*\))\s*(.*)$",
    re.DOTALL,
)
#: Cheap prefilter for ``resolve_command``: may the text define a function?
#: Over-matching only costs a second walk whose facts are unioned.
_MAY_DEFINE_FUNCTION_RE = re.compile(r"\(\s*\)|(?:^|[\s;&|({])function\s")
#: Call-stack depth before a call is no longer followed (fails closed). The
#: cap never lowers a rank — past it the call adds an opaque reason — so its
#: value trades precision only; real scripts nest helpers a few levels deep.
_MAX_FUNCTION_DEPTH = 16
#: Total body walks per command (``f(){ g; g; }; g(){ h; h; }`` doubles per
#: level). Same fail-closed invariant as ``_MAX_FUNCTION_DEPTH``.
_MAX_FUNCTION_CALLS = 64
#: Words whose argument text may call a registered function the walker
#: cannot pin: it walks every body (``_reach_functions``).
_OPAQUE_FUNCTION_CALLERS = frozenset({"eval", "source", ".", "trap", "alias"})
#: Programs that import functions exported with ``export -f``.
_FUNCTION_IMPORTING_SHELLS = frozenset({"bash", "sh"})
#: Lead words that keep a piece's command in command position.
_FUNCTION_LEAD_WORDS = frozenset(_PREFIX_WORDS | {"time", "-p"})


@dataclass(eq=False)
class _FunctionDef:
    """One registered function body, as :func:`lex` pieces (identity = definition)."""

    name: str
    pieces: list[tuple[str, bool, str]]
    owned: list[list[str]]
    subshell: bool
    #: Names the body declares ``local``/``declare``/``typeset``: restored
    #: to their pre-call values after the call (bash dynamic scoping).
    locals: frozenset[str]
    #: The definition did not start its lex piece (``{ f(){``, ``then f(){``,
    #: ``x=$(f(){``): it sits in a group, branch or substitution, so it may
    #: not take effect in this shell and never REPLACES an earlier body
    #: (review R1/R2, PR #4188).
    nested: bool = False
    #: Available only on a single, top-level, one-command helper. Proof is
    #: attached to this definition, never inherited by another shell or body.
    forwarder_roots: dict[str, str] = field(default_factory=dict)


class CallReview(StrEnum):
    """Typed call-level findings. Never infer the category from rendered text."""

    FORWARDED_HELPER = "shell helper forwards arguments to a fixed program with unverified effects"


def _function_header(text: str) -> tuple[str, str] | None:
    """``(name, rest)`` when a piece opens a function definition, else ``None``.

    ``rest`` is what follows the header: ``{ …``/``( …``, or ``""`` when the
    opener is on the next piece (``f()⏎{``). Anything else (``f() rm x``) is
    not a definition bash accepts, so it is not one here either.
    """
    m = _FUNCTION_HEADER_RE.match(text.strip())
    if m is None:
        return None
    name = m.group(1) or m.group(2)
    rest = m.group(3).strip()
    if name in _PREFIX_WORDS or name.startswith("-"):
        return None
    if rest and not (rest[0] == "{" or (rest[0] == "(" and not rest.startswith("(("))):
        return None
    if rest[:1] == "{" and len(rest) > 1 and not rest[1].isspace():
        # ``{x`` is a word, not the ``{`` reserved word.
        return None
    return name, rest


#: A literal function name as ``trap``/``alias`` may give it (same character
#: set as ``_FUNCTION_HEADER_RE``'s name).
_NAME_WORD_RE = re.compile(r"[^\s()<>;&|'\"$`=]+")


def _memo_canon(value: object) -> object:
    """A hashable, order-independent rendering of walker state (call memo key)."""
    if isinstance(value, dict):
        return tuple(sorted(((repr(k), _memo_canon(v)) for k, v in value.items()), key=repr))
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((repr(_memo_canon(v)) for v in value)))
    if isinstance(value, (list, tuple)):
        return tuple(_memo_canon(v) for v in value)
    if hasattr(value, "__dataclass_fields__"):
        return (type(value).__name__, _memo_canon(vars(value)))
    return value


def _blank_quoted(text: str) -> str:
    """``text`` with quoted spans blanked, same length (offsets stay valid)."""
    return _replace_quoted(text, lambda span: " " * len(span))


def _definition_start(text: str) -> tuple[str, tuple[str, str]] | None:
    """``(prefix, (name, rest))`` when a function definition starts in a piece.

    WHY (review R1, PR #4188): :func:`lex` splits on ``;``/newlines only, so
    ``{ f(){ rm -rf ~; }; f; }`` yields the piece ``{ f(){ rm -rf ~`` and an
    anchored header match never registered the body: the call inlined nothing
    and ranked LOW. The definition may follow lead words (``{``, ``(``,
    ``then``, ``do``, ``else``, ``elif``, ``!``, ``time``) or open an unquoted
    substitution (``x=$(f(){``, ``<(f(){``). ``prefix`` is the text before the
    header (``""`` when the piece starts with it). A ``$(`` inside quotes is
    not tried here: that piece is walked whole, and its substitution body is
    walked (and its definitions found) by the nested walk.
    """
    stripped = text.strip()
    blanked = _blank_quoted(stripped)
    starts = [0] + [
        m.end() for m in re.finditer(r"[$<>]\(", blanked) if blanked[m.end() :][:1] != "("
    ]
    for start in starts:
        rest = stripped[start:]
        while True:
            rest = rest.lstrip()
            if (
                rest[:1] in ("{", "(")
                and rest[:2] != "(("
                and (rest[:1] == "(" or rest[1:2].isspace())
            ):
                rest = rest[1:]
                continue
            word = rest.split(None, 1)[0] if rest else ""
            if word in _DEFINITION_LEAD_WORDS:
                rest = rest[len(word) :]
                continue
            break
        header = _function_header(rest)
        if header is not None:
            return stripped[: len(stripped) - len(rest)], header
    return None


#: Words a command (and so a definition) may follow inside one lex piece.
_COMMAND_LEAD_WORDS = frozenset({"then", "do", "else", "elif", "!", "time", "-p"})
#: Words a definition may follow inside one lex piece (``then f(){ …``).
#: ``if``/``while``/``until`` too (review round 2 N2, PR #4188): their test
#: list runs, so ``if f(){ rm -rf ~; }; then f; fi`` defines ``f`` and runs
#: it. Kept apart from ``_COMMAND_LEAD_WORDS`` because ``_loop_opener`` must
#: not peel ``while`` off ``while x`` and miss the loop it opens.
_DEFINITION_LEAD_WORDS = _COMMAND_LEAD_WORDS | {"if", "while", "until"}
#: Compound openers that repeat their body: a call there can see a definition
#: made LATER in the same body, on the next iteration (review R6, PR #4188).
_LOOP_OPENERS = frozenset({"for", "while", "until", "select"})


#: Words that open, continue or close a compound command or group.
_STRUCTURE_WORDS = frozenset(
    {*_COMPOUND_OPENERS, *_COMPOUND_CLOSERS, "then", "do", "else", "elif", "{", "}"}
)


def _may_nest(text: str) -> bool:
    """Could this piece open, continue or close a compound command or group?

    WHY (review round 2 N1, PR #4188): round 1 counted nesting levels, and
    the counter missed an opener after a lead word (``then if …``) yet
    counted its ``fi``, and read a ``case`` pattern ``b)`` or ``echo a\\)`` as
    a closer. Either put a conditional redefinition at "level 0" and let it
    REPLACE a destructive body. This answers a weaker question that has no
    such miscount: a structure word anywhere (quotes blanked, escapes
    dropped) or unbalanced parentheses. Over-matching (``echo done``) only
    keeps an extra candidate body, which ranking unions (max), so it fails
    closed.
    """
    blanked = re.sub(r"\\.", "", _blank_quoted(text))
    if blanked.count("(") != blanked.count(")"):
        return True
    return any(word in _STRUCTURE_WORDS for word in re.split(r"[\s;&|()<>]+", blanked))


_CASE_WORD_RE = re.compile(r"\bcase\s")
_CASE_END_RE = re.compile(r"^esac(?:[\s)}<>]|$)")


def _case_header_end(text: str) -> int | None:
    """End of ``case WORD in`` at command position, not in another command's data."""
    if not _CASE_WORD_RE.search(text):
        return None
    definition = _definition_start(text)
    rest = definition[1][1] if definition else text
    spans: list[tuple[int, int]] = []
    scan(rest, spans=spans)
    at = 0
    for lo, hi in spans:
        word = rest[lo:hi]
        if word not in _DEFINITION_LEAD_WORDS | {"{", "("}:
            break
        # ``-p`` leads only as ``time -p``; a bare ``-p`` is a command name,
        # so ``-p case x in`` is no header (#4646 R3-B1).
        if word == "-p" and (at == 0 or rest[slice(*spans[at - 1])] != "time"):
            break
        at += 1
    head = spans[at : at + 3]
    if len(head) != 3:
        return None
    (a, b), (c, d), (e, f) = head
    if rest[a:b] == "case" and rest[e:f] == "in" and rest[c:d] not in {"(", ")"}:
        return len(text) - len(rest) + f
    return None


def _case_pattern_positions(pieces: list[tuple[str, bool, str]]) -> list[bool]:
    """Which pieces stand where bash accepts only a ``case`` pattern (or ``esac``).

    That is the piece right after a bare ``case WORD in`` header, or after an
    arm's ``;;`` while a case is open. ``;&``/``;;&`` are not distinguished
    by the legacy lexer, so arms after them are NOT marked: they stay
    dynamic words, judged (fail closed). See :func:`_case_pattern_head`.
    """
    marks = [False] * len(pieces)
    open_cases = 0
    after_header = False
    for index, (text, _piped, op) in enumerate(pieces):
        stripped = text.strip()
        if after_header or (open_cases and index and pieces[index - 1][2] == ";;"):
            marks[index] = True
        after_header = False
        if _CASE_END_RE.match(stripped):
            open_cases = max(0, open_cases - 1)
            continue
        end = _case_header_end(stripped)
        if end is not None:
            open_cases += 1
            after_header = not stripped[end:].strip()
    return marks


def _case_pattern_head(text: str) -> bool:
    """Does this segment open with a ``case`` arm's pattern (``"x/$y"*)``)?

    WHY (field case, PR #4475's agent, guards 0.112.5-0.113.17): the legacy
    segmentation (``case_arms=False``, kept so a re-segmented arm can never
    LOWER a rank) leaves an arm's closing ``)`` as the token right after its
    pattern. A pattern holding an expansion then looked like a command word
    only known at run time; inside a function body that "reached" every
    defined function, the one being walked included, and a plain
    PR-comment helper was refused as "shell function … recurses".

    Bash cannot run a word followed by a BARE ``)``: outside a case arm that
    is a syntax error, so nothing executes from it. Only that token shape
    counts (the scanner keeps a quoted ``")"`` inside its word, and a
    ``$(…)`` closes inside its own span), so every other dynamic word still
    reaches the functions, failing closed. The arm's body is walked by the
    ``case_arms=True`` pass, where a real dynamic word in it still reaches.
    """
    spans: list[tuple[int, int]] = []
    scan(text, spans=spans)
    tokens = [text[lo:hi] for lo, hi in spans]
    # Only ``{`` is skipped: ``{ WORD )`` is a syntax error. A leading ``(``
    # is NOT skipped (#4646 R1-B1): ``( "$cmd" )`` is a subshell that runs
    # ``$cmd``, and reads exactly like the ``(pat)`` arm form. That form
    # therefore stays a judged false positive, the safe side.
    while tokens and tokens[0] == "{":
        tokens = tokens[1:]
    return len(tokens) >= 2 and tokens[0] != ")" and tokens[1] == ")"


def _case_pattern(text: str) -> tuple[str, str] | None:
    """Pattern and body after the bare ``)``, or no complete pattern here."""
    spans: list[tuple[int, int]] = []
    scan(text, spans=spans)
    nesting = 0
    for index, (lo, hi) in enumerate(spans):
        token = text[lo:hi]
        if token == "(":
            nesting += index != 0
        elif token == ")":
            if nesting == 0:
                return text[:lo].lstrip().removeprefix("("), text[hi:].lstrip()
            nesting -= 1
    return None


def _case_arm_pieces(
    pieces: list[tuple[str, bool, str]], owned: list[list[str]]
) -> tuple[list[tuple[str, bool, str]], list[list[str]]]:
    """Separate patterns from commands before looking for bare function headers.

    The shared lexer gives pattern alternatives the same ``|`` as pipelines,
    and leaves the closing ``)`` glued to the first command. Only consume that
    syntax in case-pattern position; neither the literal pattern words nor
    their ``|`` should go through command dispatch. Keep their expansions.
    """

    def legacy_pieces() -> tuple[list[tuple[str, bool, str]], list[list[str]]]:
        # Standalone terminators are private to this consumer, even on fallback.
        kept = [(piece, bodies) for piece, bodies in zip(pieces, owned) if piece[0]]
        return [piece for piece, _ in kept], [bodies for _, bodies in kept]

    if not any(_CASE_WORD_RE.search(text) for text, _, _ in pieces):
        return legacy_pieces()
    result: list[tuple[str, bool, str]] = []
    bodies: list[list[str]] = []
    waiting: list[bool] = []
    alternatives: list[str] = []

    def add(
        text: str, piped: bool = False, op: str = ";", heredocs: list[str] | None = None
    ) -> None:
        result.append((text, piped, op))
        bodies.append(heredocs if heredocs is not None else [])

    for (text, piped, op), heredocs in zip(pieces, owned):
        while text:
            if waiting and not alternatives and _CASE_END_RE.match(text):
                waiting.pop()
                break
            if waiting and waiting[-1]:
                # A closing delimiter must be in this piece. Do not repeatedly
                # scan all the prior alternatives in a long pattern list.
                pattern = None
                if ")" in text:
                    pattern = _case_pattern(" | ".join([*alternatives, text]))
                if pattern is None:
                    if op in ("|", "\n") and not heredocs:
                        alternatives.append(text)
                        break
                    # Unrecognised shape: do not discard the original pieces.
                    return legacy_pieces()
                pat, text = pattern
                alternatives.clear()
                add(pat, op="case-arm")
                waiting[-1] = False
                piped = False
                continue
            end = _case_header_end(text)
            if end is not None:
                add(text[:end], piped)
                waiting.append(True)
                text = text[end:].lstrip()
                piped = False
                continue
            break
        if text:
            add(text, piped, op, heredocs)
        if waiting and op == ";;":
            waiting[-1] = True
    if alternatives:
        return legacy_pieces()
    return result, bodies


_LITERAL_CASE_WORD = re.compile(
    r"[A-Za-z0-9_./:+-]+|'[A-Za-z0-9_./:+*? -]*'|\"[A-Za-z0-9_./:+*? -]*\""
)
#: Each run of blanks is taken whole (``++``, and never from its middle): the
#: subject is a word or a quoted string, so a blank is never part of its edge.
_LITERAL_CASE_HEADER = re.compile(r"(?:^|(?<=[\s(]))case[ \t]++(.+?)(?<![ \t])[ \t]++in$")
_CASE_LIST_CONTROL = re.compile(
    r"^(?:[({]\s*|(?:!|time|-p)\s+)*"
    r"(?:if|for|while|until|select|then|do|else|elif|fi|done|return|exit|break|continue|exec)"
    r"(?=$|[\s)}])"
)
_UNPARSED_CASE = re.compile(r"(?:^|[(]\s*)case(?=$|\s)")
_CASE_SERIAL_OPS = frozenset({"", ";", "\n", ";;"})
_CASE_ARGV_PROOF = "case-argv-proof"  # synthetic operator; never emitted by lex()
_CASE_ARGV_UNMODELED = frozenset(
    "source . alias trap enable readonly read mapfile readarray getopts return exit break continue "
    "exec let".split()
)
#: A subscript's ``]`` is looked for from the ``]`` side and a ``${…=`` from the
#: first ``${`` of a ``}``-free stretch: an unclosed ``a[`` or ``${`` is common
#: in text cut at ``;``, and reading on from every one of them is quadratic.
_CASE_ARGV_STATE_SYNTAX = re.compile(
    r"\w=\(|\(\(|\$\[|(?:\A|\])(?>[^]]*?\w\[)[^]]*+\]=\(|(?:\A|\})(?>[^}]*?\$\{)[^}=]*+="
)
_CASE_ARGV_SPECIAL_PARAM = re.compile(r"\$\{?[0-9@*#?!-]")


def _literal_case_word(raw: str) -> str | None:
    if not _LITERAL_CASE_WORD.fullmatch(raw):
        return None
    return raw[1:-1] if raw.startswith(("'", '"')) else raw


@dataclass
class _LiteralCase:
    subject: str
    parent_selected: bool
    waiting: bool = True
    matched: bool = False
    selected: bool = False


def _literal_case_pieces(
    command: str, pieces: list[tuple[str, bool, str]], owned: list[list[str]], *, complete: bool
) -> tuple[list[tuple[str, bool, str]], list[list[str]], bool]:
    """Project a provable serial case without filtering any existing ranked evidence.

    The full case walk intentionally visits every arm for path/risk evidence.
    Its assignments cannot prove what reached argv. Use first-match selection
    only for literal subjects and exact patterns (or bare `*`); pass each
    selected command back through the existing expansion and function walker.
    This is not a general control-flow model: ambiguous case syntax, including
    fallthrough, leaves this scope without an argv proof, not with guessed
    bindings. The fallback returns only an independent serial prefix (if it
    has one) and marks later same-shell bindings unknown. A proof marker at
    the header lets path observations follow the case's actual call lifetime.
    """
    result: list[tuple[str, bool, str]] = []
    bodies: list[list[str]] = []
    cases: list[_LiteralCase] = []
    found = complex_list = False
    independent = True
    proven_end = 0
    # The lexer loses some operator detail in these spellings. Without local
    # ownership for that ambiguity, don't checkpoint any projected case.
    lossy_syntax = ";&" in command or "\\\n" in command

    def add(text: str, piped: bool, op: str, heredocs: list[str]) -> None:
        if text:
            result.append((text, piped, op))
            bodies.append(heredocs)

    def unsupported() -> tuple[list[tuple[str, bool, str]], list[list[str]], bool]:
        end = proven_end if complete else 0
        return result[:end], bodies[:end], False

    for index, ((text, piped, op), heredocs) in enumerate(zip(pieces, owned)):
        # Checkpoint only at a serial boundary outside any open case/group.
        # An unknown suffix cannot erase that prefix, or contribute argv facts
        # of its own. The full rank walks still see the entire command.
        if independent and not cases and not complex_list and (not found or not lossy_syntax):
            proven_end = len(result)
        complex_list |= op not in _CASE_SERIAL_OPS
        while text:
            if cases and _CASE_END_RE.match(text):
                case = cases.pop()
                tail = text[len("esac") :].strip()
                if tail and not re.fullmatch(r"\)+", tail):
                    return unsupported()
                independent &= not tail and (bool(cases) or op != ";;")
                if case.parent_selected:
                    add(tail, piped, op, heredocs)
                text = ""
                break
            if cases and cases[-1].waiting:
                arm = _case_pattern(text)
                if arm is None:
                    return unsupported()
                pattern, text = arm
                case = cases[-1]
                pattern = pattern.strip()
                exact = _literal_case_word(pattern)
                if exact is None and pattern != "*":
                    return unsupported()
                reachable = case.parent_selected and not case.matched
                if (
                    reachable
                    and exact is not None
                    and exact != case.subject
                    and exact.lower() == case.subject.lower()
                ):
                    # A changed nocasematch option could change the winner.
                    return unsupported()
                case.selected = reachable and (exact == case.subject or pattern == "*")
                case.matched |= case.selected
                case.waiting = False
                continue
            end = _case_header_end(text)
            if end is None:
                definition = _definition_start(text)
                head = definition[1][1] if definition else text
                if _UNPARSED_CASE.search(_blank_quoted(head).replace("\\\n", "")):
                    return unsupported()
                # Conditional/loop lists don't prove assignments reaching a
                # later command. Test commands, not reserved words in patterns.
                complex_list |= _CASE_LIST_CONTROL.match(head) is not None
                if independent:
                    independent = not (definition or _may_nest(text) or (not cases and op == ";;"))
                break
            found = True
            header = _LITERAL_CASE_HEADER.search(text[:end])
            if header is None or (subject := _literal_case_word(header[1])) is None:
                return unsupported()
            prefix = text[: header.start()].strip()
            independent &= not prefix
            if prefix not in ("", "{", "("):
                definition = _function_header(prefix)
                if definition is None or definition[1] not in ("{", "("):
                    return unsupported()
            if index > 0 and pieces[index - 1][2] not in _CASE_SERIAL_OPS:
                return unsupported()
            selected = not cases or cases[-1].selected
            if selected:
                add(prefix, False, ";", [])
                add(":", False, _CASE_ARGV_PROOF, [])
            cases.append(_LiteralCase(subject, selected))
            text = text[end:].lstrip()
        if not cases or cases[-1].selected:
            add(text, piped, ";" if op == ";;" else op, heredocs)
        if cases and op == ";;":
            cases[-1].waiting = True
            cases[-1].selected = False
    # The shared lexer doesn't distinguish ;&/;;& from ;/;;. Veto their raw
    # spelling (and continuations that could hide one) rather than guessing.
    if cases or (found and (not complete or complex_list or lossy_syntax)):
        return unsupported()
    return result, bodies, True


def _loop_opener(text: str) -> bool:
    words = text.split()
    while words and words[0] in (_COMMAND_LEAD_WORDS | {"{", "("}):
        words = words[1:]
    return bool(words) and words[0].lstrip("(") in _LOOP_OPENERS


def _is_brace_closer(text: str) -> bool:
    """A ``}`` in command position: lex splits on ``;``/newline, so it leads."""
    head = text.strip()
    return head == "}" or (head[:1] == "}" and head[1:2] in (" ", "\t", ")", "|", "&", "<", ">"))


def _brace_opens(text: str) -> int:
    """``{`` reserved words (and nested brace-bodied headers) opening a piece."""
    count = 0
    head = text.strip()
    while head:
        word = head.split(None, 1)[0]
        if word in _FUNCTION_LEAD_WORDS and word != "{":
            head = head[len(word) :].lstrip()
            continue
        if head[:1] == "(" and head[:2] != "((":
            head = head[1:].lstrip()
            continue
        if head[:1] == "{" and (len(head) == 1 or head[1].isspace()):
            count += 1
            head = head[1:].lstrip()
            continue
        header = _function_header(head)
        if header is not None and header[1][:1] == "{":
            count += 1
            head = header[1][1:].lstrip()
            continue
        break
    return count


def _paren_balance(text: str) -> int:
    """Unquoted ``(`` minus ``)`` in a piece (heredoc bodies are already blanked)."""
    bare = _strip_quoted(text)
    return bare.count("(") - bare.count(")")


def _declared_locals(pieces: Sequence[tuple[str, bool, str]]) -> frozenset[str]:
    names: set[str] = set()
    for text, _piped, _op in pieces:
        words = text.split()
        while words and words[0] in _FUNCTION_LEAD_WORDS:
            words = words[1:]
        if not words or words[0] not in ("local", "declare", "typeset"):
            continue
        for word in words[1:]:
            m = _NAME_RE.match(word.strip("'\""))
            if m is not None and not word.startswith("-"):
                names.add(m.group())
    return frozenset(names)


def _collapse_definitions(
    pieces: Sequence[tuple[str, bool, str]], owned: Sequence[list[str]]
) -> tuple[list[tuple[str, bool, str]], list[list[str]], dict[int, _FunctionDef]]:
    """Replace each function definition's pieces by one empty placeholder piece.

    Returns the new pieces/bodies and ``{placeholder index: definition}``, so
    the walk registers each definition at its own position (order matters).
    A definition whose body never closes is left as ordinary pieces.
    """
    out_p: list[tuple[str, bool, str]] = []
    out_o: list[list[str]] = []
    defs: dict[int, _FunctionDef] = {}
    i, n = 0, len(pieces)
    while i < n:
        start = _definition_start(pieces[i][0])
        if start is None:
            out_p.append(pieces[i])
            out_o.append(owned[i])
            i += 1
            continue
        prefix, (name, rest) = start
        j = i
        if not rest:
            nxt = pieces[j + 1][0].strip() if j + 1 < n else ""
            if not (nxt[:1] == "{" or (nxt[:1] == "(" and nxt[:2] != "((")):
                out_p.append(pieces[i])
                out_o.append(owned[i])
                i += 1
                continue
            j += 1
            rest = nxt
        subshell = rest[0] == "("
        body: list[tuple[str, bool, str]] = []
        body_owned: list[list[str]] = []
        closed_at: int | None = None
        depth = 1
        k = j
        text = rest[1:]
        while True:
            op = pieces[k][2]
            if subshell:
                depth += _paren_balance(text)
                if depth <= 0:
                    # Drop the closing ``)`` and anything after it (redirects).
                    cut = text.rstrip()
                    end = cut.rfind(")")
                    inner = cut[:end] if end >= 0 else cut
                    if inner.strip():
                        body.append((inner, False, ""))
                        body_owned.append(owned[k])
                    closed_at = k
                    break
            else:
                if _is_brace_closer(text):
                    depth -= 1
                    if depth == 0:
                        remainder = text.strip()[1:].strip()
                        if remainder and remainder[0] not in ")|&":
                            # ``f(){ …; } > log``: every call writes ``log``.
                            body.append((": " + remainder, False, ""))
                            body_owned.append(owned[k])
                        closed_at = k
                        break
                depth += _brace_opens(text)
            if text.strip():
                body.append((text, False, op))
                body_owned.append(owned[k])
            k += 1
            if k >= n:
                break
            text = pieces[k][0]
        if closed_at is None:
            out_p.append(pieces[i])
            out_o.append(owned[i])
            i += 1
            continue
        if body:
            last_text, last_flag, _ = body[-1]
            body[-1] = (last_text, last_flag, "")
        if prefix and "$(" not in prefix and "<(" not in prefix and ">(" not in prefix:
            # Keep the lead words as their own piece: a ``(`` must still open
            # the subshell scope its closing ``)`` restores, and a ``{``/``if``
            # still counts toward the nesting ``_walk_pieces`` tracks. A
            # substitution prefix (``x=$(``) is dropped: its words are walked
            # by the main pass, whose facts are unioned anyway.
            out_p.append((prefix.strip(), False, ";"))
            out_o.append([])
        defs[len(out_p)] = _FunctionDef(
            name=name,
            pieces=body,
            owned=body_owned,
            subshell=subshell,
            locals=_declared_locals(body),
            nested=bool(prefix),
        )
        out_p.append(("", pieces[i][1], pieces[closed_at][2]))
        out_o.append([])
        i = closed_at + 1
    return out_p, out_o, defs


def ordinary_forwarder(command: str) -> bool:
    """Only a fixed helper's simplest local shape can use ordinary review.

    Called after the resolver proved the dispatch. Inspect the original pieces,
    not deduplicated findings: a second call, a selector in the body or at the
    call site, a redirect or any other step needs the scoped contract instead.
    The judge still decides what the one literal operation actually does.
    """
    parsed = lex(command)
    if (
        parsed.open
        or any(parsed.bodies)
        or any(op not in ("", ";", "\n") for _, _, op in parsed.segments)
    ):
        return False
    pieces, _, definitions = _collapse_definitions(
        parsed.segments, [list(b) for b in parsed.bodies]
    )
    helper = definitions.get(1)
    if (
        len(pieces) != 3
        or not _ASSIGN_RE.match(pieces[0][0])
        or not helper
        or helper.nested
        or helper.subshell
        or len(helper.pieces) != 1
        or not _NAME_RE.fullmatch(helper.name)
        or not re.fullmatch(rf"{helper.name}(?:[ \t]+[A-Za-z_]+)?", pieces[2][0])
    ):
        return False
    words, redirects = scan(helper.pieces[0][0])
    return len(words) == 2 and not redirects


_INDIRECT_SETTERS = (
    _DECLARE_WORDS
    | _OPAQUE_FUNCTION_CALLERS
    | {"unset", "read", "mapfile", "readarray", "getopts", "let"}
)


_PLAIN_PARAM_READ = re.compile(r"\$(?:\{[A-Za-z_]\w*\}|[A-Za-z_]\w*)")


def _plain_export_writes(text: str) -> set[str] | None:
    """Only literal export destinations with inert values and plain reads.

    An exported path derived from the root does not rebind the root. In
    contrast, options, computed destinations, substitutions and parameter
    assignments can change shell state this proof does not model.
    """
    words, redirects = scan(text)
    if (
        redirects
        or len(words) < 2
        or words[0].parts != [_Part("bare", "export")]
        or _CASE_ARGV_STATE_SYNTAX.search(text)
    ):
        return None
    writes: set[str] = set()
    for word in words[1:]:
        if (
            word.broken
            or not word.parts
            or word.parts[0].kind != "bare"
            or not (match := _ASSIGN_RE.match(word.parts[0].text))
            or any(
                p.kind not in ("bare", "sq", "dq")
                and not (p.kind in ("pdq", "pbare") and _PLAIN_PARAM_READ.fullmatch(p.text))
                for p in word.parts
            )
        ):
            return None
        writes.add(match[1])
    return writes


def _forwarder_roots(
    pieces: Sequence[tuple[str, bool, str]], nested: Sequence[bool], helper_index: int
) -> dict[str, str]:
    """Prove one unconditional literal assignment before the function walk.

    ``env`` alone has the first loop value and the last branch walked. And two
    different programs can leave identical review reasons after union. Reject
    rebinding anywhere, including after a call (a loop can run it again), and
    keep non-literal or indirect bindings on the speculative function walk.
    """
    roots: dict[str, str] = {}
    uncertain: set[str] = set()
    callable_seen = False
    for index, (text, _, op) in enumerate(pieces):
        if (
            not callable_seen
            and not nested[index]
            and op in (";", "\n")
            and (not index or pieces[index - 1][2] in (";", "\n"))
            and (match := _ASSIGN_RE.match(text))
            and (value := _literal_case_word(text[match.end() :]))
            and value.startswith("/")
        ):
            var = match[1]
            if var in roots:
                uncertain.add(var)
            roots[var] = value
            continue
        # A later assignment cannot retroactively prove an earlier call,
        # even when the same string was also present in the inherited env.
        callable_seen |= index > helper_index
        # Only plain parameter reads are harmless mentions. Any other use of
        # the name (for, unset, a prefix assignment, read, etc.) loses proof.
        other = _PLAIN_PARAM_READ.sub(" ", text)
        # A flag like -d is not a use of the shell name d. Keep assignments,
        # loop headers and other bare names visible even inside substitutions.
        names = set(re.findall(r"(?<![\w-])[A-Za-z_]\w*", other))
        if "export" in names and (writes := _plain_export_writes(text)) is not None:
            uncertain.update(writes)
            continue
        # Some shell builtins can mutate a variable named indirectly, so
        # absence of a literal mention is not proof for those commands.
        if (
            names & _INDIRECT_SETTERS
            or _CASE_ARGV_STATE_SYNTAX.search(text)
            or ("printf" in names and "-v" in text)
        ):
            return {}
        uncertain.update(names)
    return {var: value for var, value in roots.items() if var not in uncertain}


class _UnsetType:
    pass


_UNSET = _UnsetType()


class _Walker:
    def __init__(
        self,
        env: Mapping[str, str],
        cwd: str | None,
        home: str,
        *,
        inline_functions: bool = False,
        case_arms: bool = False,
        case_argv: bool = False,
        scratchpad: str | None | _UnsetType = _UNSET,
    ) -> None:
        from local_operator.tools.shell_env import is_credential_shaped

        self.case_arms = case_arms
        self.case_argv = case_argv
        # False: ordinary scope; True: selected literal case; None: case
        # bindings not proven. Like env, this is restored across child scopes.
        self.case_argv_selected: bool | None = False
        self.case_argv_targets: list[Target] = []

        # S1: inherited credentials are unknown paths, never empty expansions.
        # This analysis-only copy must not alter the actual child's grants. An
        # ordinary literal assignment later in the script can still replace it.
        # Item C (cleanup follow-on): a credential-NAMED variable whose whole
        # value is a plain filesystem path (GOOGLE_APPLICATION_CREDENTIALS)
        # resolves like the literal path would, so ``rm -f "$GAC"`` of an old
        # key file ranks by where it lands (CRITICAL under a protected root)
        # instead of a refusal no answer lifts. Anything else keeps the mark.
        private_env = {
            name: (
                (credential_path(value, home) or CREDENTIAL_MARK)
                if is_credential_shaped(name)
                else value
            )
            for name, value in env.items()
        }
        # ``$PWD`` is the shell's working directory, never the inherited value:
        # bash replaces an inherited ``PWD`` that does not name its real cwd at
        # startup, and every ``cd`` rewrites it. The snapshot's value is the
        # harness process's own start directory, so expanding it ranked a
        # ``$PWD``-built delete (and planned a ``$PWD``-built creation) at a
        # directory the command was not in (found 2026-12-16 triaging session
        # 376935bf01d2's creation-ledger miss). Pinned here to the call's cwd,
        # then kept in step by ``_sync_pwd``; unknown when the cwd is.
        private_env["PWD"] = cwd if cwd is not None else OPAQUE_MARK
        self.state = _State(env=private_env, cwd=cwd, home=home)
        self.state.credential_paths = {
            value: name
            for name, value in private_env.items()
            if is_credential_shaped(name) and value != CREDENTIAL_MARK
        }
        # The rank walker deliberately over-approximates which local bindings
        # an external shell sees. The argv proof cannot use that uncertainty.
        self.case_initial_env = dict(private_env) if case_argv else {}
        #: ``PATH`` as the command inherits it: ``_inline_read_only`` trusts
        #: a bare ``python3`` only while this command has not changed it.
        self.inherited_path = env.get("PATH")
        #: Why the last ``_inline_read_only`` refused its proof (``Target.proof_gap``).
        self.read_only_gap: str | None = None
        self.fresh_scope = False
        self.scratch_parent = env.get("LOCAL_OPERATOR_SCRATCHPAD", "")
        # Harness-verified own scratchpad when supplied by ``classify_bash``;
        # falls back to ``LOCAL_OPERATOR_SCRATCHPAD`` only for direct
        # ``resolve_command`` callers without a ``scratchpad`` argument.
        self.verified_scratchpad = (
            self.scratch_parent if isinstance(scratchpad, _UnsetType) else (scratchpad or "")
        )
        self.result = Resolution()
        #: Non-read-only programs an earlier part of THIS command runs (each
        #: reaches ``_backstop``). Any of them could plant a module in the cwd
        #: before a later ``python -c``, so ``_inline_read_only`` holds only
        #: for the first one (see there).
        self.programs_run = 0
        #: Per ``walk`` level (innermost last): the whole bodies of the
        #: redirect-position process substitutions in that level's text, read
        #: by :func:`_psub_scan`, and whether a segment walk has used each
        #: (see ``_whole_redirect_body``).
        self.psub_levels: list[_PsubLevel] = []
        #: The state a compound command OPENED in, for the piece that closes
        #: it with a trailing redirect process substitution (round 2, S2-1).
        #: Set by ``_walk_pieces`` just before that piece's ``_segment``.
        self.compound_open_snap: _Snapshot | None = None
        #: Paths an earlier segment of THIS command made into a symlink (S7):
        #: what they point at is resolved only at run time.
        self.linked: set[str] = set()
        #: Literal directory prefixes under which an earlier part of THIS
        #: command made a link, or moved/copied something, at a name with an
        #: opaque part (``ln -s ~ "<pad>/$(date +%s)"``). The walker cannot
        #: tell which later opaque name is that entry, so containment is void
        #: under the prefix (QA Q1, PR #4147); see ``_through_new_link``.
        self.opaque_linked: set[str] = set()
        #: Every path an earlier part of THIS command deleted, moved, copied or
        #: wrote to, or created (lexical and resolved spellings, no trailing
        #: ``/``). Any of them may be a symlink by the time a later word's
        #: ``..`` is looked up (``rm -rf <pad>/d && mv <link> <pad>/d``), so a
        #: ``..`` after one is unpinned (review R1-1, PR #3811); see
        #: :meth:`_unpin_relinked`. ``linked`` is the ``ln -s`` half of the same
        #: fact and stays separate because S7 also uses it on its own.
        self.named: set[str] = set()
        #: The ``ln -s``/``cp -s`` links an earlier part of THIS command made
        #: with a LITERAL target: link path (as :func:`_relinked_landing`
        #: spells it) -> target as written. Any later naming of the path drops
        #: its entry (:meth:`_name`), so only the latest known link is used.
        self.link_targets: dict[str, str] = {}
        #: :func:`_relinked_landing` memo for the current ``link_targets``;
        #: cleared on every change to it (:meth:`_set_link`, :meth:`_name`).
        self._landing_memo: dict[str, str] = {}
        #: ``for VAR in a b c`` literal lists: a target using $VAR fans out.
        self.for_lists: dict[str, list[str]] = {}
        #: The loop variable each ``for_lists`` entry derives from (itself for
        #: the loop variable; ``VAR`` for ``D=…/$VAR`` inside the body), so one
        #: iteration rewrites every related reference together.
        self.for_roots: dict[str, str] = {}
        #: ``for VAR in <glob> …`` bindings, by the key inside the variable's
        #: ``FOR_GLOB_MARK`` value: one ``(absolute text, absolute pattern)``
        #: per list word (``pattern`` is ``None`` for a literal word), plus the
        #: cwd of the ``for`` itself and whether every word was absolute. Bash
        #: expands a relative glob to RELATIVE words, so the pin holds only
        #: where the cwd still equals the loop's (review B1, PR #3816).
        self.for_globs: dict[str, tuple[list[tuple[str, str | None]], str | None, bool]] = {}
        #: Whether the ``for`` being walked changes directory anywhere in its
        #: body; set per piece by ``walk`` from :func:`_for_body_moves`.
        self.for_body_moves = False
        #: Same, counting only moves OUTSIDE a subshell (see
        #: :func:`_for_body_moves_outside_subshells`), and per loop variable
        #: the facts ``_cwd_fan_for`` needs: whether the body keeps every
        #: iteration's starting cwd, that cwd, and the subshell depth of the
        #: ``for`` header (a fanned ``cd`` must sit in a deeper subshell).
        self.for_body_moves_outer = True
        self.for_fan_scope: dict[str, tuple[bool, str | None, int]] = {}
        #: ``( … )`` subshells currently open across this walk.
        self.subshell_depth = 0
        #: A ``NAME[`` lead word whose closing ``]`` was not in its segment
        #: (``_subscript_assignment_words``); ``walk`` fails such text closed.
        self.open_subscript = False
        #: Brackets of such a word still open after the segments walked so
        #: far, in walk order: only then may a segment START by closing them
        #: (``2]=3 CMD`` after ``a[1;``), never on its own (``a\[1]=3``).
        self.subscript_carry = 0
        #: Shell functions registered so far (see "Shell functions" above).
        #: ``None`` outside the ``inline_functions`` pass, so main's walk —
        #: the ranking every other guard test pins — is byte-for-byte unchanged.
        #: Every body a name may hold when called. More than one when a
        #: redefinition might not take effect (``false && f(){ :; }``, a
        #: definition in a branch, loop, group, pipe, ``&`` or substitution):
        #: a call walks them all (review R2, PR #4188).
        self.functions: dict[str, list[_FunctionDef]] | None = {} if inline_functions else None
        #: Bumped on every registration: part of the call memo's key, since a
        #: body calling another function behaves differently once it changes.
        self.functions_version = 0
        self.call_stack: list[_FunctionDef] = []
        #: One frame per active function call: the working-directory
        #: variables a FUNCTION-LOCAL declaration froze there, with the value
        #: the global had then. Bash drops the local on return (``_freeze``).
        self.freeze_frames: list[list[tuple[str, str | None, bool]]] = []
        self.function_calls = 0
        #: Definitions walked at least once: one never walked is walked even
        #: past ``_MAX_FUNCTION_CALLS``, so padding the command with cheap
        #: calls cannot hide a destructive body (review R3, PR #4188).
        self.walked_functions: set[int] = set()
        #: Call memo keys (see ``_call_function``) whose walk changed no walker
        #: state: walking again from the same state adds nothing new.
        self.settled_calls: set[str] = set()
        #: ``alias name=word`` with a literal one-word value (``_function_call``).
        self.function_aliases: dict[str, str] = {}
        #: ``trap NAME …`` with a literal function name: run again at the end
        #: with the definitions then current, as an EXIT trap is.
        self.trapped_functions: list[str] = []
        #: ``export -f``/``declare -fx`` ran: a child bash may call any body.
        self.functions_exported = False
        self.reaching_functions = False

    # -- state isolation (R4) ----------------------------------------------------
    def _save(self) -> _Snapshot:
        st = self.state
        return _Snapshot(
            dict(st.env),
            st.cwd,
            st.home,
            st.private_cwd,
            st.physical,
            st.cwd_fan,
            st.cwd_loop,
            st.cwd_later_unknown,
            st.oldpwd_later_unknown,
            st.oldpwd_fan,
            self.case_argv_selected,
            st.frozen,
            st.restricted,
        )

    def _restore(self, snap: _Snapshot) -> None:
        self.state.env, self.state.cwd, self.state.home = snap.env, snap.cwd, snap.home
        self.state.private_cwd = snap.private_cwd
        self.state.physical = snap.physical
        self.state.cwd_fan = snap.cwd_fan
        self.state.cwd_loop = snap.cwd_loop
        self.state.cwd_later_unknown = snap.cwd_later_unknown
        self.state.oldpwd_later_unknown = snap.oldpwd_later_unknown
        self.state.oldpwd_fan = snap.oldpwd_fan
        self.case_argv_selected = snap.case_argv_selected
        # A child shell's ``readonly PWD`` or ``set -r`` ends with it.
        self.state.frozen = snap.frozen
        self.state.restricted = snap.restricted
        if not self.fresh_scope:
            # A child shell cannot change parent variables, but CAN replace
            # their filesystem targets. Do not restore stale freshness after
            # an unknown writer in a substitution/subshell/pipeline.
            self._forget_fresh_directories()

    def _redirect_process_bodies(self, command: str) -> list[_WholeBody]:
        """Whole bodies of the redirect ``<(…)``/``>(…)`` targets in ``command``.

        PR #5070 round 1 (F1/F2): the shared lexer splits segments inside a
        process substitution, so ``cat < <(ls | sort)`` reached the segment
        scanner as the cut body ``ls``, and an unparenthesised ``case``
        pattern ended a body early. :func:`_psub_scan` reads each REDIRECT
        target's body whole from this level's text; the segment walker swaps
        its cut body for the whole one (``_whole_redirect_body``), so the body
        is classified as one child shell, in order, in the cwd it really runs
        in (``< <(cd D; rm -rf R)`` keeps the bare body's tier). Returns
        entries in text order.

        A redirect body the reader cannot read (unterminated, or grammar it
        does not trust) ranks at least HIGH here when the text from it onward
        names a delete-capable program: an unknowable body that could delete
        is never LOW, and a harmless one keeps the tier it had before this fix
        (coordinator ruling on round 1 F2).

        Round 2 (R2-1): the entries include the redirect bodies nested in any
        substitution of ``command`` (``$(…)``, backticks, ``$((…))``,
        ``${…}``, an operand ``<(…)``), because the nested walk of such a
        substitution gets the lexer's text, cut at the first ``;``/``|``/
        newline inside the redirect body, and could not read the whole body
        itself. The unreadable check reads the text from the opener onward
        in THIS level's text, not the cut text, and matches escaped or
        quote-split command names too (S2-2, :func:`_psub_names_delete`).
        """
        if "<(" not in command and ">(" not in command:
            return []
        try:
            _end, status, spans = _psub_scan(command, 0, closing=False)
        except RecursionError:
            status, spans = _PSUB_OK, [(command, 0, -1)]
        if status != _PSUB_OK:
            # Round 3 (R3-1/M1): the reader gave up (``unsure``/``open``) and
            # reports no span for any redirect body past that point, so those
            # bodies would get no check here at all. Every later redirect
            # opener in this text counts as unreadable (coordinator's binding
            # rule: an unreadable body keeps the delete-word test). "Later"
            # means past the last body this level read in its own text.
            read_to = max(
                (end if end >= 0 else start for source, start, end in spans if source is command),
                default=0,
            )
            seen = {start for source, start, _e in spans if source is command}
            spans = spans + [
                (command, m.end(), -1)
                for m in _REDIRECT_PSUB_RE.finditer(command)
                if m.end() >= read_to and m.end() not in seen
            ]
        bodies: list[_WholeBody] = []
        flagged = False
        for source, start, end in spans:
            if end >= 0:
                bodies.append(_WholeBody(source[start:end]))
            elif (
                not flagged
                and _psub_names_delete(source[start:])
                and not self._read_by_outer_level(source[start:])
            ):
                flagged = True
                self.result.opaque_reasons.append(
                    "process substitution in a redirect target could not be parsed"
                )
        return bodies

    def _whole_redirect_body(self, part: str) -> str | None:
        """The whole body read for the redirect substitution the segment scanner cut to ``part``.

        The lexer cuts a body only at an operator (``|``, ``;``, ``&&``,
        newline), a comment, a heredoc or a ``case`` pattern's ``)``, so the
        cut body is the whole body's text up to such a boundary. The match
        prefers a body no walk has used yet, innermost ``walk`` level first;
        None when nothing matches (the caller keeps the old, fail-closed path).

        Round 2 (R2-1): an outer level also holds the bodies nested in its
        substitutions, so a nested level whose own text was cut still finds
        its whole body there. The same body is then held by two levels; once
        one is used, the identical entry on every other level is marked used
        too, so the after-the-fact safety net in ``walk`` does not walk (and
        flag) a body that was already walked in place.
        """
        key = part.rstrip()
        if not key:
            return None
        fallback: _WholeBody | None = None
        for level in reversed(self.psub_levels):
            for entry in level.bodies:
                body = entry.body
                if not body.startswith(key):
                    continue
                if len(body) != len(key) and body[len(key)] not in " \t\n;&|#)":
                    continue
                if not entry.used:
                    entry.used = True
                    self._mark_twins_used(entry)
                    return body
                if fallback is None:
                    fallback = entry
        return fallback.body if fallback is not None else None

    def _read_by_outer_level(self, cut: str) -> bool:
        """Did an enclosing walk level read the whole body this level's text cut to ``cut``?

        A nested level's text is the lexer's, cut inside the redirect body
        (R2-1), so its own reader reports that body unterminated. When an
        enclosing level read the same body whole, the segment walk swaps it
        in (``_whole_redirect_body``) and classifies it; failing closed on
        the cut copy would only rank a harmless body HIGH.
        """
        key = cut.rstrip()
        if not key:
            return False
        for level in self.psub_levels:
            for entry in level.bodies:
                body = entry.body
                if body.startswith(key) and (
                    len(body) == len(key) or body[len(key)] in " \t\n;&|#)"
                ):
                    return True
        return False

    def _mark_twins_used(self, used: _WholeBody) -> None:
        """Mark one unused entry with ``used``'s body on each other level as used."""
        for level in self.psub_levels:
            for entry in level.bodies:
                if entry is not used and not entry.used and entry.body == used.body:
                    entry.used = True
                    break

    def _psub_tail(self, part: str) -> str:
        """The text a cut redirect body ``part`` came from, from its opener onward.

        Read from the OUTERMOST walk level's text (round 2, R2-1): a nested
        level's text was cut by the lexer, so the delete word of a body it
        cannot read may sit past the cut. Unfound, the whole outermost text
        (fail closed).
        """
        if not self.psub_levels:
            return part
        text = self.psub_levels[0].text
        for opener in ("<(", ">("):
            at = text.find(opener + part)
            if at != -1:
                return text[at:]
        return text

    def _isolated_walk(self, command: str, depth: int) -> None:
        """Walk text that runs in a CHILD shell: its cd/assignments never leak."""
        snap = self._save()
        try:
            self.walk(command, depth)
        finally:
            self._restore(snap)

    # -- entry -------------------------------------------------------------
    def walk(self, command: str, depth: int = 0) -> None:
        if depth > _MAX_PEEL_DEPTH:
            if self.case_argv:
                self.case_argv_selected = None
            # Structural ownership is not proof that the owned substitution was
            # analyzed: assignment/body dedup may have removed its shallower
            # fallback. Once the budget is exhausted, ANY unexamined shell text
            # can hide effects (including writes without a delete word). Keep
            # that uncertainty visible instead of certifying the command LOW.
            if command.strip():
                self.result.opaque_reasons.append("nested shell too deep to resolve")
            return
        # S2-4: each heredoc body belongs to the segment whose ``<<`` opened it.
        # ``_split`` blanks the bodies but keeps the openers, in order, so the
        # bodies are dealt out to segments by counting the openers in each.
        lexed = lex(command, keep_empty_case_terminators=self.case_arms or self.case_argv)
        owned_bodies = [list(bodies) for bodies in lexed.bodies]
        if not lexed.open:
            for index, (text, _piped, _op) in enumerate(lexed.segments):
                if not any(lexed.nested_bodies[index]):
                    continue
                raw_words, redirects = scan(text)
                # Only assignment-only segments guarantee every complete sub is
                # recursively walked below without also consuming these bodies
                # as shell stdin. The shared lexer retains nested bodies for R10
                # split substitutions; omit a duplicate only with its structural
                # same-segment ownership proof, never by comparing body text.
                if (
                    not redirects
                    and raw_words
                    and all(
                        not word.broken
                        and word.parts
                        and word.parts[0].kind == "bare"
                        and _ASSIGN_RE.match(word.parts[0].text)
                        for word in raw_words
                    )
                    and any(part.kind == "sub" for word in raw_words for part in word.parts)
                ):
                    owned_bodies[index] = [
                        body
                        for body, nested in zip(owned_bodies[index], lexed.nested_bodies[index])
                        if not nested
                    ]
        prove_forwarder = False
        if depth == 0 or self.case_argv:
            # Startup files/imported functions can rewrite bindings or shadow
            # builtins before a selected case starts. No new proof in that scope.
            startup_code = any(
                value and (key in ("BASH_ENV", "ENV") or key.startswith("BASH_FUNC_"))
                for key, value in self.state.env.items()
            )
            if depth == 0:
                self.fresh_scope = _fresh_errexit_scope(command) and not startup_code
                prove_forwarder = not (startup_code or lexed.open or any(lexed.bodies))
            if self.case_argv and startup_code:
                self.case_argv_selected = None
        pieces, owned_bodies = _fd_redirect_merge(lexed.segments, owned_bodies)
        # A compound coprocess body (``coproc NAME { …; }``, ``coproc case …``)
        # is peeled here, before the case-arm passes below read its keywords,
        # and bracketed as a subshell; a simple one is peeled and isolated in
        # ``_walk_pieces``.
        pieces, owned_bodies = _coproc_subshells(pieces, owned_bodies)
        # R7-1/R8, structural: if the text ends inside a construct the ONE
        # shared scanner tracks (quote, ``$(``, ``${``, backtick, heredoc), its
        # segments are a guess. A delete word anywhere then fails toward
        # scrutiny — the next tokenizer gap of this kind, not one spelling.
        if _DELETE_WORD_RE.search(command) and lexed.open:
            self.result.opaque_reasons.append(
                "command ends inside an unterminated quote, substitution or heredoc"
            )
        if self.case_argv:
            pieces, owned_bodies, complete = _literal_case_pieces(
                command, pieces, owned_bodies, complete=not lexed.open
            )
        else:
            complete = True
            if self.case_arms:
                pieces, owned_bodies = _case_arm_pieces(pieces, owned_bodies)
        outer_open_subscript, self.open_subscript = self.open_subscript, False
        level = _PsubLevel(command, self._redirect_process_bodies(command))
        self.psub_levels.append(level)
        try:
            self._walk_pieces(pieces, owned_bodies, depth, prove_forwarder=prove_forwarder)
            for entry in level.bodies:
                if entry.used:
                    continue
                # Safety net: no segment walk used this body (a function never
                # called, or a shape the segment scanner reads differently).
                # Walk it anyway, after the fact; its cwd may then be a guess,
                # so a body that could delete also stays at least HIGH. The
                # level stays on the stack, and the body's twins on outer
                # levels are marked, so a body is never walked twice this way.
                entry.used = True
                self._mark_twins_used(entry)
                before = len(self.result.targets)
                self._isolated_walk(entry.body, depth + 1)
                # Round 2: flag on what the walk FOUND (a delete, move or
                # clean target), not on a delete word anywhere in the text:
                # the outer level now also holds bodies nested in backticks
                # and arithmetic, which no segment walk reaches, and a word
                # match there ranked ``> >(grep -c rm)`` HIGH.
                if any(
                    target.op in ("delete", "move", "clean")
                    for target in self.result.targets[before:]
                ):
                    self.result.opaque_reasons.append(
                        "process substitution in a redirect target could not be placed"
                    )
            if self.open_subscript and _DELETE_WORD_RE.search(command):
                # Bash reads ``NAME[`` through its matching ``]`` as one word,
                # wherever that is; this walk lost the close (a redirect took
                # it, or the segment splitter cut the word), so which word is
                # the program is a guess. A delete word anywhere fails toward
                # scrutiny.
                self.result.opaque_reasons.append(
                    "array subscript in command position whose end was not found"
                )
        finally:
            self.psub_levels.pop()
            self.open_subscript = outer_open_subscript
        if not complete:
            # A same-shell eval can leave bindings unknown for its caller.
            # Isolated shells restore the caller's proof state with its env.
            self.case_argv_selected = None

    def _walk_pieces(
        self,
        pieces: list[tuple[str, bool, str]],
        owned_bodies: list[list[str]],
        depth: int,
        *,
        prove_forwarder: bool = False,
    ) -> None:
        """Walk lexed pieces in order: a whole command, or a called function's body."""
        # Compound coproc bodies are bracketed as subshells by ``walk``; a
        # called function's body comes straight here, so they are bracketed
        # now (a no-op on pieces ``walk`` already bracketed).
        pieces, owned_bodies = _coproc_subshells(pieces, owned_bodies)
        definitions: dict[int, _FunctionDef] = {}
        if self.functions is not None:
            pieces, owned_bodies, definitions = _collapse_definitions(pieces, owned_bodies)
        # A ``coproc`` body is a command like any other (``_peel_coproc``);
        # a simple one runs in a child shell, so it is isolated like ``&``.
        coproc_jobs: set[int] = set()
        pieces = list(pieces)
        for at, (piece_text, piece_flag, piece_op) in enumerate(pieces):
            peeled = _peel_coproc(piece_text) if at not in definitions else None
            if peeled is not None:
                pieces[at] = (peeled[0] + peeled[1], piece_flag, piece_op)
                if peeled[2]:
                    coproc_jobs.add(at)
        # R3-1: what each pipeline stage writes to its stdout is the NEXT
        # stage's stdin (see ``_PipeFlow``).
        flow = _PipeFlow(pieces)
        piped_in = flow.piped_in
        groups: list[_Snapshot] = []
        compound_opens: list[_Snapshot] = []
        # R5 structural fallback: every body produced so far, with whether it is
        # PROVABLY not a shell's script — redirected into a file by its own
        # segment, or consumed by a non-shell in a pipeline that has ended.
        # Precise attribution above handles the common shapes; this list
        # exists because every review round found a new syntax shape that
        # defeated it, so a pipe-fed shell also walks every earlier body not
        # provably sunk elsewhere (fails toward scrutiny).
        produced_so_far: list[_Produced] = []
        # Whether any compound or group may be open before each piece: a
        # definition inside one may not run (``if``/loop/``case``) or not
        # persist (``(``). Sticky, not a level count (review round 2 N1): once
        # anything has opened, no later redefinition is certain (fail closed).
        nest_at: list[bool] = []
        opened = False
        for at, (piece_text, _f, _o) in enumerate(pieces if definitions else ()):
            prior = definitions.get(at)
            opened = opened or (prior.nested if prior is not None else _may_nest(piece_text))
            nest_at.append(opened)
        # #4646 R2-B1: a piece is in case-PATTERN position only right after
        # a bare ``case … in`` header or an arm's ``;;`` while inside a case.
        # Bash allows nothing but a pattern (or ``esac``) there, so a dynamic
        # word in that position is never run. Anywhere else (``( true;
        # "$cmd" )`` splits into a ``"$cmd" )`` piece) it is a command.
        pattern_position = _case_pattern_positions(pieces)
        # The pipeline ``pieces[start : end + 1]`` the walk is in.
        start, end, stages = 0, -1, _Pipeline()
        for index, (text, _flag, op) in enumerate(pieces):
            if op == _CASE_ARGV_PROOF:
                if self.case_argv_selected is not None:
                    self.case_argv_selected = True
                continue
            if op == "case-arm":
                # Patterns may expand substitutions, but their literal words
                # are never commands (even when they name a defined function).
                words, _ = scan(text)
                for raw in words:
                    for body in expand(raw, self.state.env, self.state.home).substitutions:
                        if body.strip() and body.strip() not in _EMPTY_BODIES:
                            self._isolated_walk(body, depth + 1)
                continue
            definition = definitions.get(index)
            if definition is not None and self.functions is not None:
                # Defining runs nothing; the body is walked at each call.
                # It REPLACES earlier bodies only when it certainly runs in
                # this shell: unconditional, top level, outside any call,
                # group, pipeline or job (review R2, PR #4188).
                certain = (
                    depth == 0
                    and not self.call_stack
                    and not definition.nested
                    and not nest_at[index]
                    and not piped_in[index]
                    and op not in ("|", "|&", "&")
                    and (index == 0 or pieces[index - 1][2] not in ("&&", "||"))
                )
                if (
                    prove_forwarder
                    and certain
                    and len(definitions) == 1
                    and len(definition.pieces) == 1
                    and '"$@"' in definition.pieces[0][0]
                ):
                    definition.forwarder_roots = _forwarder_roots(pieces, nest_at, index)
                self._register_function(definition, certain=certain)
                continue
            if self.functions is not None and definitions and _loop_opener(text):
                # R6: the body repeats, so a call early in it can run a
                # definition made later in it (on the next iteration). Every
                # later definition, not just those before the loop's close
                # (review round 2 N6): finding the close needs the nesting
                # count N1 retired, and missed ``for ((…))`` and inner loops.
                # A definition after the loop only adds a candidate (union).
                for later in range(index + 1, len(pieces)):
                    if later in definitions:
                        self._register_function(definitions[later], certain=False)
            piped = piped_in[index]
            if not piped:
                # A new pipeline starts: earlier pipelines have ENDED, so their
                # bodies' fates are now known.
                for item in produced_so_far:
                    item.pipeline_ended = True
            # R4: a subshell ``( … )``, any pipeline stage and a ``&`` job run in
            # a child process, so their cd/assignments do not reach later
            # segments. State is saved at a subshell's ``(`` and restored after
            # the piece holding its unmatched ``)``.
            opens, closes = _subshell_edges(text)
            for _ in range(opens):
                groups.append(self._save())
                self.subshell_depth += 1
            # S2-1 (PR #5070 round 2): the state each open compound command
            # started in, so the piece closing it walks a trailing redirect
            # process substitution where bash runs it (``_segment``). Its own
            # count, separate from ``groups``: it must see brace groups,
            # loops and ``if`` too, and read closers before a ``> >(…)``.
            for _ in range(_compound_opens(text)):
                compound_opens.append(self._save())
            compound_closes = _compound_closes(text, case_pattern=pattern_position[index])
            if compound_closes and _REDIRECT_PSUB_RE.search(text) and compound_opens:
                self.compound_open_snap = compound_opens[-min(compound_closes, len(compound_opens))]
            flow.enter(index, _group_opens(text))
            nxt_piped = index + 1 < len(pieces) and piped_in[index + 1]
            isolated = piped or nxt_piped or op == "&" or index in coproc_jobs
            heredocs = owned_bodies[index]
            # The whole pipeline's text, so a pipe-fed shell can ask whether
            # anything upstream names a delete (S2-2).
            # Built once per pipeline: joining it again at each of its stages is
            # quadratic in a long one.
            if index > end:
                start = index
                while start > 0 and piped_in[start]:
                    start -= 1
                end = index
                while end + 1 < len(pieces) and piped_in[end + 1]:
                    end += 1
                stages = _Pipeline([p[0] for p in pieces[start : end + 1]])
            feed = _Feed(
                bodies=list(flow.arriving),
                pipeline=stages,
                stage=index - start,
                earlier=[item for item in produced_so_far if not item.provably_sunk()],
            )
            # Read by ``_for`` when this piece opens a ``for`` (review round 2 m1).
            self.for_body_moves = _for_body_moves(pieces, index)
            self.for_body_moves_outer = _for_body_moves_outside_subshells(pieces, index)
            if isolated:
                snap = self._save()
                self._segment(
                    text,
                    depth,
                    heredocs,
                    stdin_piped=piped,
                    pipeline=stages.text,
                    feed=feed,
                    case_position=pattern_position[index],
                )
                self._restore(snap)
            else:
                self._segment(
                    text,
                    depth,
                    heredocs,
                    stdin_piped=piped,
                    pipeline=stages.text,
                    feed=feed,
                    case_position=pattern_position[index],
                )
            produced = heredocs + _herestring_texts(text)
            flow.leave(index, produced, closes + _group_closes(text))
            to_file = _redirects_stdout_to_file(text) or (
                not nxt_piped and _stage_program(text) in _NON_SHELL_CONSUMERS
            )
            consumer = pieces[index + 1][0] if nxt_piped else None
            for body in produced:
                produced_so_far.append(_Produced(body=body, to_file=to_file, consumer=consumer))
            for _ in range(closes):
                if groups:
                    self._restore(groups.pop())
                    self.subshell_depth -= 1
            self.compound_open_snap = None
            del compound_opens[max(0, len(compound_opens) - compound_closes) :]
        # A subshell left open by this text (a parse this walker cannot
        # close) must not leak its depth into the caller's walk.
        self.subshell_depth -= len(groups)

    # -- shell functions (inline pass only) -----------------------------------
    def _register_function(self, definition: _FunctionDef, *, certain: bool) -> None:
        """Make ``definition`` callable by its name.

        ``certain``: it surely runs in this shell, so it replaces earlier
        bodies. Otherwise it is ADDED to them (review R2, PR #4188):
        ``f(){ rm -rf ~; }; false && f(){ :; }; f`` runs the first body, and
        a replace-always registry ranked that LOW.
        """
        assert self.functions is not None
        bodies = self.functions.get(definition.name)
        if certain or not bodies:
            self.functions[definition.name] = [definition]
        elif definition not in bodies:
            bodies.append(definition)
        else:
            return
        self.functions_version += 1

    def _function_call(
        self,
        raw_words: list[_RawWord],
        words: list[Expanded],
        depth: int,
        *,
        case_pattern: bool = False,
    ) -> bool:
        """Walk a called function's body here; ``True`` when the segment WAS a call.

        Also notes ``export -f`` and walks every body for calls it cannot pin
        (``_opaque_function_call``); those return ``False`` so the segment's
        own effects are still walked as main walks them.
        """
        assert self.functions is not None
        head = list(words)
        while head and head[0].text in _FUNCTION_LEAD_WORDS and not head[0].opaque:
            head = head[1:]
        name = head[0].text if head and not head[0].opaque else None
        if name in _DECLARE_WORDS and any(
            w.text.startswith("-") and "f" in w.text and (name == "export" or "x" in w.text)
            for w in head[1:]
        ):
            self.functions_exported = True
        targets = self._alias_targets(head)
        if targets:
            if self.case_argv:
                # Alias expansion depends on how Bash read the containing list.
                # The conservative function walk still ranks all candidates.
                self.case_argv_selected = None
            # ``alias g=f; g`` (with ``expand_aliases``) runs ``f``: pinned,
            # not "any body" (review R4, PR #4188).
            self._call_names(targets, depth)
            return True
        if name is not None and name in self.functions:
            self._call_candidates(name, depth)
            return True
        self._opaque_function_call(raw_words, head, depth, case_pattern=case_pattern)
        return False

    def _alias_targets(self, head: list[Expanded]) -> list[str]:
        """Registered functions an aliased command word may run (``[]``: none).

        WHY (review round 2 N5, PR #4188): round 1 followed one alias hop and
        only when no function had the word's own name, so ``alias g=f; alias
        h=g; h``, ``alias f=g; f`` (bash expands an alias BEFORE function
        lookup) and ``alias s='sudo ' g=f; s g`` (a value ending in a blank
        alias-expands the NEXT word too) ran a body the walk never saw. Here
        the whole chain is followed, the next word joins after a
        trailing-blank value, and the word's OWN function stays a candidate:
        ``expand_aliases`` is off in a non-interactive bash, so either may
        run, and walking both only over-approximates.
        """
        if not self.function_aliases or not head or head[0].opaque:
            return []
        assert self.functions is not None
        found: list[str] = []
        words = [w.text for w in head]
        position = 0
        while position < len(words):
            name, chained = words[position], False
            seen: set[str] = set()
            # No hop cap: ``seen`` ends a cycle, so a chain is at most as long
            # as the alias table this one command built.
            while name in self.function_aliases and name not in seen:
                seen.add(name)
                value = self.function_aliases[name]
                chained = chained or value[-1:].isspace()
                name = value.split(None, 1)[0] if value.strip() else ""
                if name in self.functions:
                    found.append(name)
            if not seen:
                break
            if position == 0 and words[0] in self.functions:
                found.append(words[0])
            if not chained or position + 1 >= len(words) or head[position + 1].opaque:
                break
            position += 1
            if words[position] in self.functions and words[position] not in self.function_aliases:
                found.append(words[position])
        return list(dict.fromkeys(found))

    def _call_names(self, names: list[str], depth: int) -> None:
        """Walk each of several functions one call may run, as ``_call_candidates``."""
        if len(names) == 1:
            self._call_candidates(names[0], depth)
            return
        start = self._save()
        outcomes: list[_Snapshot] = []
        for number, name in enumerate(names):
            if number:
                self._restore(_Snapshot(**{**vars(start), "env": dict(start.env)}))
            self._call_candidates(name, depth)
            outcomes.append(self._save())
        if any(o != outcomes[-1] for o in outcomes):
            self.result.opaque_reasons.append(
                "an aliased command may run one of several shell functions that "
                "leave different state; which one ran is not known"
            )

    def _call_candidates(self, name: str, depth: int) -> None:
        """Walk every body ``name`` may hold (one, unless a redefinition was unsure).

        Each candidate is walked from the same pre-call state. The last one's
        effects carry on; if the candidates leave different variables or cwd,
        what follows cannot know which ran, so an opaque reason keeps the
        command at HIGH at least (fail closed, review R2, PR #4188).
        """
        assert self.functions is not None
        bodies = list(self.functions.get(name, ()))
        if len(bodies) == 1:
            self._call_function(bodies[0], depth)
            return
        if self.case_argv:
            self.case_argv_selected = None
        start = self._save()
        outcomes: list[_Snapshot] = []
        for number, definition in enumerate(bodies):
            if number:
                self._restore(_Snapshot(**{**vars(start), "env": dict(start.env)}))
            self._call_function(definition, depth)
            outcomes.append(self._save())
        if any(o != outcomes[-1] for o in outcomes):
            self.result.opaque_reasons.append(
                f"shell function {name} has several possible definitions that "
                "leave different state; which one ran is not known"
            )

    def _trap_or_alias_call(self, name: str, args: list[Expanded], depth: int) -> bool:
        """``trap``/``alias`` naming one registered function: ``True`` when handled.

        WHY (review R4, PR #4188): ``cleanup(){ rm -rf "$tmp"; }; trap cleanup
        EXIT`` is the canonical own-scratch cleanup; walking EVERY body with
        an opaque reason ranked it HIGH. A literal one-word action names its
        function exactly, so it is walked as a pinned call. A non-literal
        action (``trap "$x" EXIT``, ``trap 'a; b' EXIT``) is not handled here
        and still reaches every body (fail closed).
        """
        assert self.functions is not None
        # The caller passes only segments whose RAW words are literal: an
        # unset ``$a`` expands to "" here, which must not read as ``trap ''``.
        if any(a.opaque for a in args):
            return False
        if name == "trap":
            rest = args[1:] if args[:1] and args[0].text == "--" else args
            if not rest or (rest[0].text.startswith("-") and rest[0].text != "-"):
                return True  # ``trap``, ``trap -p``/``-l``: lists, runs nothing.
            action = rest[0].text.strip()
            if action in ("", "-"):
                return True  # ignore/reset the signal: runs nothing.
            if not _NAME_WORD_RE.fullmatch(action):
                return False
            if action in self.functions:
                self._call_candidates(action, depth)
            # An EXIT trap runs the definition current when the shell ends,
            # which may be a later one: ``_run_trapped_functions``.
            self.trapped_functions.append(action)
            return True
        # alias: every ``name=value`` must have a literal one-word value.
        pairs: list[tuple[str, str]] = []
        for arg in args:
            if arg.text.startswith("-"):
                continue
            alias, eq, value = arg.text.partition("=")
            if not eq:
                continue  # ``alias g`` prints a definition.
            if not _NAME_WORD_RE.fullmatch(value.strip()):
                return False
            # Unstripped: a trailing blank (``'sudo '``) makes bash
            # alias-expand the next word too (``_alias_targets``, N5).
            pairs.append((alias, value))
        for alias, value in pairs:
            self.function_aliases[alias] = value
        return True

    def _run_trapped_functions(self, depth: int) -> None:
        """Walk ``trap NAME`` functions once more with the final definitions."""
        if self.functions is None:
            return
        for name in dict.fromkeys(self.trapped_functions):
            if name in self.functions:
                self._call_candidates(name, depth)

    def _fixed_forwarder(self, raw_words: list[_RawWord], name: str) -> bool:
        """Recognize only a direct ``"$dir/bin/tool" … "$@"`` in a called body.

        Compare both the raw command position and the actual expanded head:
        an unset prefix, a dropped word or a wrapper must not pin dispatch.
        Bash even permits slash-named functions; keep the conservative walk
        if one could shadow a path under another reading of the assignments.
        """
        if (
            not self.call_stack
            or not name.startswith("/")
            or self.functions_exported
            or not self.functions
            # Narrow the speculative walk only when its sole candidate is
            # the function already on the stack. Never lose another body's
            # higher-ranked effects, even across ambiguous redefinitions.
            or list(self.functions.values()) != [[self.call_stack[-1]]]
            or "/" in self.call_stack[-1].name
            or name in self.function_aliases
            or len(raw_words) < 2
            or any(w.broken for w in raw_words)
            or len(raw_words[0].parts) != 2
        ):
            return False
        ref, tail = raw_words[0].parts
        if ref.kind != "pdq" or tail.kind != "dq" or not tail.text.startswith("/"):
            return False
        var = ref.text[2:-1] if ref.text.startswith("${") else ref.text[1:]
        if not _NAME_RE.fullmatch(var):
            return False
        value = self.call_stack[-1].forwarder_roots.get(var)
        if (
            not value
            or var in self.for_lists
            or self.state.env.get(var) != value
            or name != value + tail.text
            or not name.isprintable()
        ):
            return False
        return raw_words[-1].parts == [_Part("pdq", "$@")] and all(
            p.kind in ("bare", "sq", "dq") for w in raw_words[1:-1] for p in w.parts
        )

    def _opaque_function_call(
        self,
        raw_words: list[_RawWord],
        head: list[Expanded],
        depth: int,
        *,
        case_pattern: bool = False,
    ) -> None:
        """Walk every body when this segment could call one the walker can't name."""
        name = head[0].text if head and not head[0].opaque else ""
        literal = not any(
            raw.broken or any(p.kind in ("pbare", "pdq", "sub") for p in raw.parts)
            for raw in raw_words
        )
        if name in ("trap", "alias") and literal and self.functions is not None:
            # Before the "no functions yet" return: ``trap cleanup EXIT`` and
            # ``alias g=f`` usually come BEFORE the definition they name.
            if self._trap_or_alias_call(name, head[1:], depth):
                return
        if not self.functions:
            return
        command = next(
            (
                raw
                for raw in raw_words
                if not (
                    raw.parts
                    and raw.parts[0].kind == "bare"
                    and (
                        (len(raw.parts) == 1 and raw.parts[0].text in _FUNCTION_LEAD_WORDS)
                        # ``x=$(…)`` is an assignment, not a dynamic command word.
                        or _ASSIGN_RE.match(raw.parts[0].text)
                        or _APPEND_RE.match(raw.parts[0].text)
                    )
                )
            ),
            None,
        )
        # ``case_pattern`` (:func:`_case_pattern_head`): the "command word" is
        # a case arm's pattern, which bash never runs.
        dynamic = (
            not case_pattern
            and command is not None
            and (command.broken or any(p.kind in ("pbare", "pdq", "sub") for p in command.parts))
        )
        why: str | None = None
        if dynamic and self._fixed_forwarder(raw_words, name):
            # Skip only speculative re-entry. The caller still inspects this
            # program, its operands, redirections and nested commands normally.
            self.result.opaque_reasons.append(CallReview.FORWARDED_HELPER)
            return
        if dynamic:
            why = "a command word only known at run time"
        elif name in _OPAQUE_FUNCTION_CALLERS:
            why = f"`{name}`"
        elif self.functions_exported and any(
            hostpath.program_name(w.text) in _FUNCTION_IMPORTING_SHELLS for w in head
        ):
            why = "a shell started after `export -f`"
        if why is not None:
            if self.case_argv:
                # Walking every known function isn't invocation proof.
                # An eval with literal text is handled by its own nested walk.
                if dynamic or name != "eval":
                    self.case_argv_selected = None
                return
            self._reach_functions(why, depth)

    def _reach_functions(self, why: str, depth: int) -> None:
        assert self.functions is not None
        if self.reaching_functions:
            return
        res = self.result
        before = (len(res.targets), len(res.touched), len(res.opaque_reasons), len(res.blind))
        self.reaching_functions = True
        try:
            for bodies in list(self.functions.values()):
                for definition in list(bodies):
                    self._call_function(definition, depth)
        finally:
            self.reaching_functions = False
        after = (len(res.targets), len(res.touched), len(res.opaque_reasons), len(res.blind))
        if after != before:
            # Fail closed: the call may run any of these bodies, or none —
            # the walker cannot tell which, so a judge (or the operator) must.
            names = ", ".join(sorted(self.functions))
            res.opaque_reasons.append(
                f"{why} may run a shell function this command defines ({names})"
            )

    def _call_memo_key(self, definition: _FunctionDef) -> str:
        """Everything a body's walk can depend on, except the facts it adds.

        WHY (review R3/R5, PR #4188): a 65x-called ``log`` helper spent the
        call budget and ranked HIGH, and 64 calls of a 1,500-statement body
        took 18.8 s. A walk is deterministic in the walker's state, so a call
        from a state already walked, whose walk changed no state, can only
        add the same facts again: it is skipped and spends no budget. The key
        is the whole walker state (generic, so a field added later is
        covered), plus the few ``Resolution`` facts the walker READS back
        (``programs_run`` counts, but is only read as a truth value).
        """
        res = self.result
        skip = {
            "result",
            "case_argv_targets",  # write-only supplemental rank evidence
            "case_initial_env",  # constant for a walk
            "functions",
            "call_stack",
            "freeze_frames",  # call structure, like ``call_stack``
            "function_calls",
            "walked_functions",
            "settled_calls",
            "_landing_memo",
            "programs_run",
        }
        state = [(k, _memo_canon(v)) for k, v in vars(self).items() if k not in skip]
        reads = (
            bool(self.programs_run),
            bool(res.targets),
            bool(res.created),
            any(t.op != "touch" for t in res.touched),
            _UNSEEN_SCRIPT_REASON in res.opaque_reasons,
            res.globstar,
        )
        stack = tuple(id(d) for d in self.call_stack)
        return repr((id(definition), stack, reads, state))

    def _call_function(self, definition: _FunctionDef, depth: int) -> None:
        res = self.result
        if definition in self.call_stack or len(self.call_stack) >= _MAX_FUNCTION_DEPTH:
            res.opaque_reasons.append(
                f"shell function {definition.name} recurses; the recursion is not followed"
            )
            return
        key = self._call_memo_key(definition)
        if key in self.settled_calls:
            return
        if self.function_calls >= _MAX_FUNCTION_CALLS and id(definition) in self.walked_functions:
            # Only a body already walked once is skipped: a never-walked one
            # is walked below whatever the budget, so cheap padding calls
            # cannot hide ``rm -rf ~`` (review R3). The skipped call starts
            # from a state no walk has seen, so it may touch something.
            res.opaque_reasons.append("too many shell function calls to follow")
            return
        self.function_calls += 1
        self.walked_functions.add(id(definition))
        snap = self._save() if definition.subshell else None
        before = {name: self.state.env.get(name) for name in definition.locals}
        self.call_stack.append(definition)
        self.freeze_frames.append([])
        try:
            self._walk_pieces(list(definition.pieces), [list(b) for b in definition.owned], depth)
        finally:
            self.call_stack.pop()
            local_freezes = self.freeze_frames.pop()
            if snap is not None:
                self._restore(snap)
            else:
                env = self.state.env
                for name, value in before.items():
                    if value is None:
                        env.pop(name, None)
                    else:
                        env[name] = value
                # A read-only LOCAL ends with the call: the global it hid is
                # writable again and still holds the value it had when the
                # local was declared, since the ``cd``s after that could not
                # update it. An unsure one (``declare -gr``) stays frozen at
                # an unknown value. Applied last, so it wins over ``before``.
                for name, value, unfreeze in local_freezes:
                    if unfreeze:
                        self.state.frozen = self.state.frozen - {name}
                    if value is None:
                        env.pop(name, None)
                    else:
                        env[name] = value
        if self._call_memo_key(definition) == key:
            self.settled_calls.add(key)

    # -- one segment ---------------------------------------------------------
    def _splice_env_split(
        self,
        words: list[Expanded],
        split: tuple[list[Expanded], Expanded | None, list[Expanded]],
    ) -> list[Expanded]:
        """Replace ``env``'s ``-S`` value with the words env will run.

        Three rules, all from review R3-1 on PR #3906:

        * The raw ``-S`` text is scanned for a delete word FIRST, every layer,
          whatever the splice makes of it. That is round 2's floor: a splice
          that mis-splits (env's grammar is not the shell's) can lower a
          mention, never this reason.
        * env's own separator ``\\_`` is honoured (``_env_split_words``).
        * A spliced ``env … -S …`` is spliced again, up to
          ``_MAX_ENV_SPLIT_DEPTH`` layers; deeper nesting fails closed as an
          opaque command string, since a bounded walk is the only kind the
          model cannot stretch.

        ``$VAR``/``${VAR}`` and ``~`` are expanded shell-style: env expands
        ``${VAR}`` itself and leaves ``~`` alone, so this pins nothing it should
        not and can only over-rank.
        """
        head = [words[0]]
        inner = words[1:]
        for _depth in range(_MAX_ENV_SPLIT_DEPTH):
            before, value, after = split
            raw = value.text if value is not None else " ".join(w.text for w in inner)
            if _DELETE_WORD_RE.search(raw):
                self.result.opaque_reasons.append("env -S runs a command string")
            if value is None or value.opaque:
                # Unknowable value: fall through to the peel and the backstop.
                return [*head, *inner]
            split_words, split_redirects = scan(_env_split_words(value.text))
            spliced: list[Expanded] = []
            for raw_word in split_words:
                spliced.extend(expand_all(raw_word, self.state.env, self.state.home))
            # env passes ``>``/``|`` through as literal words; keep the
            # operands visible rather than drop them.
            for _op, raw_word in split_redirects:
                spliced.extend(expand_all(raw_word, self.state.env, self.state.home))
            head = [*head, *before]
            inner = [*spliced, *after]
            nested = (
                _env_split(inner[1:])
                if inner and hostpath.program_name(inner[0].text) == "env"
                else None
            )
            if nested is None:
                return [*head, *inner]
            head = [*head, inner[0]]
            inner = inner[1:]
            split = nested
        self.result.opaque_reasons.append("env -S nested too deep to resolve")
        return [*head, *inner]

    def _segment(
        self,
        text: str,
        depth: int,
        heredocs: list[str] | None = None,
        *,
        stdin_piped: bool = False,
        pipeline: str = "",
        feed: _Feed | None = None,
        case_position: bool = False,
    ) -> None:
        # Taken at entry, before anything nested can run ``_segment`` again:
        # it belongs to THIS piece's trailing redirects only (S2-1).
        open_snap, self.compound_open_snap = self.compound_open_snap, None
        # Both the POSITION (``_case_pattern_positions``) and the shape: read
        # before ``_strip_grouping``, which drops the arm's bare ``)``.
        case_pattern = case_position and _case_pattern_head(text)
        text = _strip_grouping(text)
        if not text:
            return
        # ``(( L=1 ))`` and ``$(( L++ ))`` assign (review R1, PR #4147). Done
        # before this segment's own words expand, so a same-word read of the
        # name is unknowable too.
        for body in _arith_bodies(text):
            for var in _arith_assigned(body):
                self._invalidate(var)
        raw_words, redirects = scan(text)
        if self.case_argv and (
            _CASE_ARGV_STATE_SYNTAX.search(_blank_quoted(text))
            or any(
                p.kind in ("pbare", "pdq")
                and (
                    _CASE_ARGV_STATE_SYNTAX.search(p.text) or _CASE_ARGV_SPECIAL_PARAM.match(p.text)
                )
                for w in raw_words
                for p in w.parts
            )
        ):
            # Branch selection does not model assignments through arrays,
            # positional parameters, or arithmetic.
            self.case_argv_selected = None
        # Arithmetic and parameter-assignment expansion can mutate bindings even
        # inside otherwise harmless words. We do not model their shell lvalues.
        # Bash's legacy $[...] form has the same assignment side effects as
        # $((...)); neither may leave a fresh-directory proof on a stale value.
        if "((" in text or "$[" in text or _PARAM_OPERATOR_RE.search(text):
            self._forget_fresh_directories()
        st = self.state
        words: list[Expanded] = []
        #: The raw word each expanded word came from (expansion may split a
        #: word or drop it), so the lead-word loops below can read raw parts.
        origin: list[int] = []
        for raw_index, w in enumerate(raw_words):
            expanded = expand_all(w, st.env, st.home)
            if depth == 0 and len(expanded) == 1 and len(raw_words) == 1 and not redirects:
                if self.fresh_scope:
                    self._fresh_directory_assignment(w, expanded[0])
                if not expanded[0].fresh_dir:
                    self._fresh_scratch_file_assignment(w, expanded[0])
                if not expanded[0].fresh_dir and not expanded[0].scratch_temp:
                    self._safe_dirname_assignment(w, expanded[0])
            words.extend(expanded)
            origin.extend([raw_index] * len(expanded))
        for w in words:
            for body in w.substitutions:
                if body.strip() and body.strip() not in _EMPTY_BODIES:
                    self._isolated_walk(body, depth + 1)
        self._walk_heredoc_substitutions(redirects, heredocs or [], depth)
        self._walk_redirect_process_substitutions(redirects, depth, open_snap)
        prior_targets = len(self.result.targets)
        prior_named = bool(self.named)
        prior_writes = self.result.wrote()
        segment_redirects: list[tuple[str, Target]] = []
        herestrings: list[str] = []
        for op, raw in redirects:
            if op in (">", ">|", ">>", ">&", "<>"):
                for exp in expand_all(raw, st.env, st.home):
                    if exp.text.startswith("/dev/"):
                        continue
                    target = _target(exp, "write", op, st)
                    self.result.touched.append(target)
                    segment_redirects.append((op, target))
                    if op in (">", ">|", ">>"):
                        self._add(exp, "append" if op == ">>" else "overwrite", op)
                    # A prior write may plant a PATH executable or shell input.
                    # Only writes already confined to a proved fresh directory
                    # preserve the proof; do not bless a later mktemp after it.
                    if not target.opaque_contained:
                        self._forget_fresh_directories()
            elif op == "<<<":
                # R3-1: the body is re-parsed by the consuming shell, which
                # loses the refs span; mask a referenced credential value now.
                herestrings.append(
                    _masked_credential_text(expand(raw, st.env, st.home), st.credential_paths)
                )
        # Leading prefix words and assignments.
        # The two readings below are new; the ``legacy_reads`` and BASE-model
        # passes of ``resolve_command`` keep the old one and are unioned in, so
        # a directory change they now see can only add targets, never drop one.
        new_model = _new_readings()
        total = len(words)
        #: A ``cd`` reached past ``time`` that bash may run in a child shell.
        time_hides_cd = False
        after_time = False
        while words and not words[0].opaque:
            if words[0].text in _PREFIX_WORDS:
                # The ``cd`` moves this shell ONLY when the timed pipeline is
                # a simple command (security round 1 S1). A timed ``( … )``,
                # ``{ …; }`` or compound is a pipeline whose subshell,
                # group or end this segment walk cannot see, so its ``cd`` is
                # not applied: the old reading, which never reached it either.
                # A piped or ``&`` segment is walked isolated by
                # ``_walk_pieces`` already.
                # ``!`` only negates the status: ``time ! cd ~`` still moves.
                time_hides_cd = time_hides_cd or (after_time and words[0].text != "!")
                words = words[1:]
                continue
            at = total - len(words)
            if not (
                new_model
                and (at == 0 or origin[at - 1] != origin[at])
                and [(p.kind, p.text) for p in raw_words[origin[at]].parts] == [("bare", "time")]
            ):
                break
            # ``time [-p] [--] cd DIR``: ``time`` is a reserved word timing the
            # pipeline after it (only when unquoted, in command position), so a
            # lone ``cd`` under it still moves THIS shell. It used to be peeled
            # only as a wrapper after the ``cd`` check below, so a later
            # relative delete was ranked against the old directory. Peeling
            # it also ranks the timed command itself (``time ( rm -rf ~ )``).
            _engage_new_reading()
            after_time = True
            words = words[1:]
            for option in ("-p", "--"):
                if words and words[0].text == option:
                    words = words[1:]
        raw_assigns: list[str] = []
        assign_words: list[Expanded] = []
        subscripted: list[str] = []
        while words:
            if _ASSIGN_RE.match(words[0].text) or _APPEND_RE.match(words[0].text):
                stored = self._stored_assignment(words[0])
                raw_assigns.append(stored.text)
                assign_words.append(stored)
                words = words[1:]
                continue
            at = total - len(words)
            raw_at = origin[at]
            if not new_model or (at and origin[at - 1] == raw_at):
                # Only a word's FIRST expansion can be its start.
                break
            carry = self.subscript_carry if at == 0 else 0
            taken, subscript, closed, left = _subscript_assignment_words(raw_words[raw_at:], carry)
            if taken or carry or left:
                # Brackets left open run on into the next segment, whatever
                # it is (a ``$(…)`` body's pieces included); a matching close,
                # or a ``]`` the carry cannot use, ends them.
                self.subscript_carry = left
            if not taken:
                break
            # ``a[1]=3 CMD``: a subscripted name is no valid prefix assignment,
            # so bash reports "not a valid identifier" and still runs CMD (a
            # bare ``a[1]=3`` sets an array element). The word used to read as
            # the program, hiding CMD in its arguments. It binds nothing else
            # the walker models.
            _engage_new_reading()
            if not closed:
                # Its close is not in this segment: what follows may be the
                # subscript or the command (round 1 MAJOR-2). Fail closed.
                self.open_subscript = True
            array = _SUBSCRIPT_HEAD_RE.match(_subscript_mask(raw_words[raw_at]))
            if array is not None and not (
                subscript is not None and _NONZERO_INDEX_RE.match(subscript)
            ):
                # ``$d`` is element 0: only a subscript that may be 0 (a
                # literal 0, or anything not a literal) changes it (MINOR-1).
                subscripted.append(array.group(0)[:-1])
            while words and origin[total - len(words)] < raw_at + taken:
                words = words[1:]
        for var in subscripted:
            self._invalidate(var)
        if new_model and not self.subscript_carry:
            # An opener in command position INSIDE a substitution this segment
            # cut (``x=`a[1;2]=3 rm -rf ~```): the body is not walked here, so
            # carry its open brackets to the piece that closes them.
            self.subscript_carry = _substitution_subscript_depth(text)
        if not words:
            # A bare assignment segment sets a shell variable for what follows.
            for w in assign_words:
                self._assign_word(w)
            if self.functions:
                self._opaque_function_call(raw_words, words, depth)
            return
        if self.functions is not None and self._function_call(
            raw_words, words, depth, case_pattern=case_pattern
        ):
            return
        name = hostpath.program_name(words[0].text)
        if self.case_argv and (
            name in _CASE_ARGV_UNMODELED
            or (name in _DECLARE_WORDS and any(w.text.startswith("-") for w in words[1:]))
            or (
                name == "unset"
                and any(w.text.startswith("-") and w.text not in ("-v", "--") for w in words[1:])
            )
        ):
            self.case_argv_selected = None
        declare_words = _cwd_builtin_words(words, _READONLY_BUILTINS) if new_model else None
        if declare_words is not None:
            # ``command readonly PWD=…`` is the declaration builtin itself.
            _engage_new_reading()
            words, name = declare_words, declare_words[0].text
        if name in _DECLARE_WORDS:
            # Declarations can install namerefs, integer attributes and aliases
            # for future assignments; ordinary assignment tracking cannot prove
            # their effects. Invalidate all copies before accepting any binding.
            self._forget_fresh_directories()
            cwd_values = {var: st.env.get(var) for var in _CWD_VARS}
            nameref = any(
                w.text.startswith("-") and "n" in w.text and not w.text.startswith("--")
                for w in words[1:]
            )
            for w in words[1:]:
                if nameref:
                    # ``declare -n R=L``: a later ``R=/`` rewrites L, which
                    # the walker does not model. Both names are unknowable.
                    for var in _NAME_RE.findall(w.text.lstrip("-")):
                        self._invalidate(var)
                elif _ASSIGN_RE.match(w.text) or _APPEND_RE.match(w.text):
                    # ``L+=`` appends here as in a bare assignment (review
                    # R1, PR #4147). The mktemp TEMP_MARK swap stays off:
                    # main stored ``export L=$(mktemp -d)`` as a bare opaque
                    # value, and enabling it here ranked ``rm -rf "$L"``
                    # LOW where main said HIGH — this PR only tightens.
                    self._assign(self._stored_assignment(w, temp=False).text)
            if new_model and name != "export":
                self._freeze(name, words[1:], cwd_values)
            return
        cwd_words = _cwd_builtin_words(words) if new_model else None
        if cwd_words is not None:
            # ``builtin cd`` / ``command [-p] cd`` (and chains of the two) run
            # the cwd builtin in THIS shell. They used to read as an unknown
            # program, so a later relative target was ranked against the old
            # directory (found with the ``$PWD`` drift, 2026-12-16). A new
            # reading: its ``legacy_reads`` twin keeps the old one, so the
            # union only adds targets.
            _engage_new_reading()
            words, name = cwd_words, cwd_words[0].text
        if name in _CWD_BUILTINS and st.restricted:
            # ``set -r``: bash refuses the builtin; nothing moves.
            return
        if name in ("cd", "pushd"):
            if time_hides_cd:
                return
            if any(a.startswith("CDPATH=") for a in raw_assigns):
                # ``CDPATH=… cd rel`` resolves ``rel`` against CDPATH, which
                # this resolver does not model (review R6-MINOR-2).
                st.env["CDPATH"] = OPAQUE_MARK
            if name == "pushd" and new_model and self._pushd_stack_only(words[1:]):
                return
            self._cd(words[1:])
            return
        if name == "set":
            if [w.text for w in words] != ["set", "-euo", "pipefail"]:
                self._forget_fresh_directories()
            self._set_options(words[1:])
            return
        if name == "popd":
            self._forget_cwd()
            return
        if name == "for" and len(words) >= 2:
            self._for(words[1:])
            return
        if name == "unset":
            # An unset fresh binding must not survive in the resolver's env.
            # Unsupported forms conservatively drop every symbolic binding.
            for w in words[1:]:
                if w.text in st.frozen:
                    continue  # bash refuses to unset a read-only variable
                if _NAME_RE.fullmatch(w.text) and not w.opaque:
                    st.env.pop(w.text, None)
                elif w.text not in ("-v", "--"):
                    self._forget_fresh_directories()
            return
        if name == "read":
            self._forget_fresh_directories()
            for w in words[1:]:
                if not w.text.startswith("-") and w.text not in st.frozen:
                    st.env[w.text] = OPAQUE_MARK
            return
        if name in ("unset", "mapfile", "readarray", "getopts"):
            # Review R1, PR #4147: these set or clear the NAMED variables. A
            # stale value (above all a contained one) would rank
            # ``unset L; rm -rf "/$L"`` as the scratchpad instead of ``/``.
            for w in words[1:]:
                if w.text.startswith("-"):
                    continue
                if name == "unset" and _NAME_RE.fullmatch(w.text) and w.text not in _RAW_PATH_VARS:
                    # ``unset`` is exact: the name is empty afterwards, so
                    # ``unset L; rm -rf "/$L"`` reads ``/`` (CRITICAL), not
                    # an unknowable name (HIGH).
                    st.env.pop(w.text, None)
                    self.for_lists.pop(w.text, None)
                    self.for_roots.pop(w.text, None)
                else:
                    self._invalidate(w.text)
            return
        if name == "printf":
            for i, w in enumerate(words[1:], start=1):
                if w.text == "-v" and i + 1 < len(words):
                    self._invalidate(words[i + 1].text)
                elif w.text.startswith("-v") and len(w.text) > 2:
                    self._invalidate(w.text[2:])
        if name == "let":
            for var in _arith_assigned(" ".join(w.text for w in words[1:])):
                self._invalidate(var)
            return
        split = _env_split(words[1:]) if name == "env" else None
        if split is not None:
            # S6 / review R2-1 on PR #3906: ``env -S 'cmd …'`` splits its value
            # into words and runs them as if they had been env's own argv, so
            # the split words are spliced in place of ``-S`` and the segment
            # carries on as a plain ``env``: options and assignments around it
            # still peel, and the real program's targets and mentions are
            # ranked. Returning early here once dropped non-delete commands
            # (``env -i -u A -S 'node x <stranger pad>'``) to LOW. Tilde and
            # ``${VAR}`` are expanded shell-style, which can only over-rank.
            words = self._splice_env_split(words, split)
        # Kept for the backstop: a wrapper's own flags can carry a path
        # (``env -Q<path>``, ``xargs -a <path>``) that peeling would hide.
        unpeeled = words
        words, stdin_fed = _peel_wrappers(words)
        if not words:
            self._backstop(hostpath.program_name(unpeeled[0].text), unpeeled, raw_assigns, set())
            return
        name = hostpath.program_name(words[0].text)
        args = words[1:]
        self._note_opaque_link(name, args)
        # An inline assignment of a pager/git variable can run a program even
        # under a read-only subcommand (``GIT_PAGER=sh git log``).
        assigned = [a.split("=", 1)[0] for a in raw_assigns]
        readonly = read_only_argv(name, [w.text for w in args], assigned=assigned) or (
            # Needs the EXPANDED words (glob/opaque facts) and the cwd, which
            # ``read_only_argv``'s string argv cannot carry (field case 0.113.2).
            name == "sqlite3"
            and not raw_assigns
            and _sqlite_read_only(args, st.cwd)
        )
        # A move, link, arbitrary interpreter, or unmodelled writer can replace
        # the fresh directory or its parent. Never carry containment past it.
        # mkdir only creates directories; mktemp's substitution is walked in a
        # child scope. No exemption is added for the unknown program itself.
        # PR #4116 review M1: ``:``/echo/pwd/printf are bash builtins, so PATH
        # never picks them; mkdir/mktemp ARE looked up on PATH and must pass
        # the same root-owned identity check mktemp's provenance uses. git is
        # deliberately absent: even read-only git runs repo-configured
        # programs (core.fsmonitor, textconv), which could swap the fresh
        # directory for a link. Its own redirections were already ranked
        # above, while the proof still held; only LATER segments lose it.
        preserves_fresh = (
            words[0].text == name
            and not raw_assigns
            and st.env.get("PATH") == self.inherited_path
            # Read-only *filesystem* classification is not a shell-state
            # proof: printf -v/%n, let, eval and declaration builtins mutate
            # variables. Preserve only the small forms this proof understands.
            and (
                name in (":", "echo", "pwd")
                or (name in ("mkdir", "mktemp") and self._trusted_system_program(name))
                or (
                    name == "printf"
                    and bool(args)
                    and len(raw_words) == len(words)
                    and "".join(p.text for p in raw_words[0].parts) == "printf"
                    and len(raw_words) > 1
                    and not args[0].text.startswith("-")
                    and "n" not in args[0].text
                    and all(
                        p.kind != "sub" and "$" not in p.text and "`" not in p.text
                        for p in raw_words[1].parts
                    )
                )
            )
        )
        if not preserves_fresh or (
            name == "set" and [w.text for w in args] != ["-euo", "pipefail"]
        ):
            self._forget_fresh_directories()
        if not readonly:
            exempt = self._touch(name, args) | _read_inputs(name, args)
            # The program word too: after ``env``/``xargs`` peeling a path can
            # BE the program (``xargs -Q <path>``).
            executes = name in ("sed", "gsed") and _sed_executes(args)
            self._backstop(
                name,
                unpeeled,
                raw_assigns,
                exempt,
                executes,
                len(unpeeled) - len(words),
                prior_targets=prior_targets,
                prior_named=prior_named,
                prior_writes=prior_writes,
                segment_redirects=segment_redirects,
                segment_redirect_targets=self.result.targets[prior_targets:],
            )
        if name in _SHELL_C_WORDS:
            self._shell(
                args,
                depth,
                text,
                heredocs or [],
                herestrings,
                stdin_piped,
                pipeline or text,
                feed,
            )
            return
        native = native_shell.shell_name(name)
        if native is not None:
            bodies = [*herestrings, *(heredocs or [])]
            piped = (pipeline or text) if stdin_piped else ""
            self._native_shell(native, args, depth, text, bodies, piped, stdin_fed)
            return
        if hostpath.active() and name in native_shell.BASH_TOOLS:
            # Bash starts these Windows programs itself, so no native shell's text
            # is there to translate. Elsewhere the names mean nothing.
            script, unresolved = native_shell.tool(
                name,
                [(w.text, w.opaque or bool(w.empty) or w.vanished) for w in args],
                self.state.cwd,
            )
            if unresolved:
                self.result.opaque_reasons.append(unresolved)
            if script:
                self._isolated_walk(script, depth + 1)
        if name in ("source", "."):
            self._source(
                args, depth, text, heredocs or [], herestrings, stdin_piped, pipeline, feed
            )
            return
        if name == "perl" and _in_place_edit(name, args):
            self._in_place(name, args)
            return
        if name in _INTERPRETER_CODE_FLAGS:
            self._interpreter(name, args)
            return
        if name in ("ssh",):
            if _DELETE_WORD_RE.search(" ".join(w.text for w in args)):
                self.result.opaque_reasons.append("remote command over ssh (not resolved)")
            return
        if name == "eval":
            inner = " ".join(w.text for w in args)
            # R3-1: re-walking ``inner`` would turn a referenced credential
            # path value into typed literal text with no refs span, so the
            # walk would rank and print the value's parent. Such a word takes
            # the opaque route, as it did on base (where the value WAS opaque).
            credential = any(_credential_paths_in(w, self.state.credential_paths) for w in args)
            if credential:
                inner = " ".join(
                    _masked_credential_text(w, self.state.credential_paths) for w in args
                )
            if credential or any(w.opaque for w in args):
                if self.case_argv:
                    self.case_argv_selected = None
                # R9-1: an opaque word's text omits its substitution; the
                # substitution's own text (a heredoc'd script) is what eval runs.
                haystack = " ".join([inner, *(b for w in args for b in w.substitutions)])
                if _names_delete(haystack):
                    self.result.opaque_reasons.append("eval of an unresolvable command")
                    self._private_script_target(inner)
                return
            self.walk(inner, depth + 1)
            return
        if name in ("ln", "gln"):
            self._ln(args)
            return
        if name in _UNPROTECT_PROGRAMS:
            # No ``return``: a permission change keeps whatever other handling
            # it had (the write-surface backstop); this only ADDS targets.
            for w in _unprotected_operands(name, args):
                self._add(w, "unprotect", name)
            # ``… | xargs chmod u+w`` (review R1-m2): the files arrive on
            # stdin, typically a whole ``find`` walk, so it is read as
            # recursive; a stand-in operand asks "would this unlock its files?".
            if stdin_fed and _unprotected_operands(
                name, [*args, Expanded(text="{}")], recursive=True
            ):
                self._add_stdin(name, op="unprotect")
        if name in DELETE_PROGRAMS:
            flags_with_value = _SHRED_VALUE_FLAGS if name == "shred" else _RM_VALUE_FLAGS
            operands, _flags = _operands(args, flags_with_value)
            # rm/grm have no flags that consume an argv value. A dropped word
            # here therefore signals a missing intended operand, not a flag
            # value. Keep bare rm and optional words beside real operands (also
            # those supplied by xargs) on the ordinary argv/target path.
            if (
                name in ("rm", "grm")
                and self.case_argv_selected is not None
                and not (self.case_argv and self.reaching_functions)
                and not operands
                and not stdin_fed
                and any(w.vanished for w in args)
            ):
                self.result.vanished_delete_operands = True
            if stdin_fed and not self._add_found_stdin(
                name, feed, unpeeled, operands, _flags, redirects
            ):
                self._add_stdin(name)
            record_case_targets = (
                self.case_argv_selected is True
                and name in ("rm", "grm")
                and not stdin_fed
                and not self.reaching_functions
            )
            for w in operands:
                before = len(self.result.targets)
                self._add(w, "delete", name)
                if name in ("rm", "grm") and (
                    _has_short(_flags, "r") or _has_short(_flags, "R") or "--recursive" in _flags
                ):
                    for target in self.result.targets[before:]:
                        target.recursive_delete = True
                if record_case_targets and w.text:
                    for target in self.result.targets[before:]:
                        # Recording can mark a literal spelling opaque (e.g. a
                        # link created earlier in the command) without clearing raw_path.
                        if target.raw_path is not None and not (target.opaque or target.unpinned):
                            self.case_argv_targets.append(target)
            return
        if name == "find":
            self._find(args)
            return
        if name in ("mv", "gmv"):
            self._mv(args, stdin_fed)
            return
        if name in ("cp", "gcp", "install"):
            operands, flags = _operands(args, _MV_VALUE_FLAGS)
            if len(operands) >= 2:
                dest = operands[-1]
                if name != "install" and _no_clobber_new(dest, flags, self.state.cwd):
                    # ``cp -n src <new path>`` replaces nothing: it CREATES the
                    # destination (an append, ranked only where creation itself
                    # matters — evidence, another session's pad). The sources
                    # are reads either way.
                    self._add(dest, "append", name)
                else:
                    self._add_overwrite_dest(dest, name, operands[:-1], flags)
                if (
                    name != "install"
                    and len(operands) == 2
                    and (_has_short(flags, "s") or "--symbolic-link" in flags)
                ):
                    # ``cp -s SRC DEST`` makes DEST a symlink to SRC as written.
                    self._record_link(dest, operands[0], flags)
            return
        if name == "rsync":
            self._rsync(args)
            return
        if name in ("mkdir", "gmkdir"):
            self._mkdir(args)
            return
        if name in ("mktemp", "gmktemp"):
            self._mktemp(args)
            return
        if name == "git":
            # Wrappers and Git's repository overrides can redirect even an
            # absolute -C. Preserve the ledger candidates, not history proof.
            pin_cwd = len(words) == len(unpeeled) and not any(
                k in st.env or k in assigned for k in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE")
            )
            self._git(args, pin_cwd=pin_cwd)
            return
        if name in ("truncate", "gtruncate"):
            operands, _ = _operands(args, _TRUNCATE_VALUE_FLAGS)
            for w in operands:
                self._add(w, "overwrite", name)
            return
        if name == "tee":
            operands, flags = _operands(args)
            appending = _has_short(flags, "a") or "--append" in flags
            for w in operands:
                self._add(w, "append" if appending else "overwrite", name)
            return
        if name == "sqlite3":
            # ``sqlite3 FILE [SQL]`` writes FILE whatever the SQL says; the
            # guard's ledger is a sqlite file (R1-MAJOR-1).
            operands, _ = _operands(args, _SQLITE_VALUE_FLAGS)
            # ``-readonly`` opens the file read-only (R3-MAJOR-2 false positive);
            # so does a proven read (``_sqlite_read_only``): an existing file
            # opened only to SELECT from is not written.
            if (
                operands
                and not any(w.text == "-readonly" for w in args)
                and not _sqlite_read_only(args, self.state.cwd)
            ):
                self._add(operands[0], "append", name)
            return
        if name in ("sed", "gsed") and _in_place_edit(name, args):
            self._in_place(name, args)
            return
        if name == "dd":
            for w in args:
                if w.text.startswith("of="):
                    # S8: bash expands ``~`` after ``=`` in an argument.
                    value = _tilde_value(w.text[3:], st.home)
                    # ``of=~+/…``: ``_tilde_value`` made it unknown, so it is
                    # opaque and never contained, like any unresolved word.
                    unknown = not w.opaque and OPAQUE_MARK in value
                    w2 = Expanded(
                        text=value,
                        empty=w.empty,
                        opaque=w.opaque or unknown,
                        opaque_contained=w.opaque_contained and not unknown,
                    )
                    self._add(w2, "overwrite", name)
            return

    def _in_place(self, name: str, args: list[Expanded]) -> None:
        """In-place edit (``sed -i``, ``perl -pi``): its files are rewritten."""
        # S5: an in-place edit rewrites its files. R2-3/S2-5a: when the
        # script came through a flag (``-e``/``-f``, or a cluster ending in
        # ``e`` such as ``-pe``), EVERY operand is a file; otherwise the
        # first operand is the script.
        files: list[Expanded] = []
        #: Words only GNU sed's reading of ``-i ''`` makes files (review M1).
        gnu_files: list[Expanded] = []
        script_by_flag = False
        quiet = name == "sed" and _sed_quiet(args)
        k = 0
        while k < len(args):
            t = args[k].text
            if t == "--":
                files.extend(args[k + 1 :])
                break
            if t.startswith("--expression=") or t.startswith("--file="):
                # R3-3: the joined long form carries its script in the same word.
                script_by_flag = True
                k += 1
                continue
            if t in ("--expression", "--file"):
                script_by_flag = True
                k += 2
                continue
            if t.startswith("-") and not t.startswith("--") and len(t) > 1:
                # R4-2/R4-3: scan the cluster letter by letter. The first script
                # letter (sed ``e``/``f``, perl ``e``/``E``; sed's ``-E`` is
                # extended regex) takes the rest of the word as its script, or
                # the next word when nothing follows it.
                _flags, attached = _split_cluster(name, t[1:])
                if attached is not None:
                    script_by_flag = True
                    k += 1 if attached else 2
                    continue
                if (
                    # Review M1 (PR #3816): never ``gsed``, which is always GNU,
                    # and never with ``-n``/``--quiet``/``--silent``: GNU's
                    # ``-i`` takes only an ATTACHED suffix, so there ``''`` is
                    # the script, the next word a file, and ``-n`` with an empty
                    # script truncates it (``gsed -n -i '' config.yml``).
                    name == "sed"
                    and not quiet
                    and _flags.endswith("i")
                    and k + 1 < len(args)
                    and args[k + 1].text == ""
                    and not args[k + 1].opaque
                    and not args[k + 1].empty
                ):
                    # BSD sed (macOS ``sed``): ``-i ''`` is ``-i`` with an EMPTY
                    # backup suffix, so the '' is not the script and the word
                    # after it is not a file. Read as GNU instead, '' would be
                    # the script, which edits nothing: either way the next word
                    # is never rewritten, so it is never a target. Before,
                    # ``sed -i '' '/"$k"/d' f`` ranked the SCRIPT as a path (an
                    # unset ``$k`` made it an "expanded empty" HIGH), and with
                    # ``-e`` the '' itself resolved to the cwd as an overwrite.
                    # Only a literal '' qualifies: ``-i "$SUF"`` may hold a name.
                    # ``sed`` is GNU on Linux, though, where the next word IS a
                    # file: rank it under that reading too, max of both. It is
                    # ``critical_only`` because without ``-n`` GNU rewrites it
                    # unchanged, so only a protected path (where even that is
                    # forbidden) should move the verdict; a script word read
                    # as a path must not re-create the HIGH this skip removed.
                    if k + 2 < len(args) and not args[k + 2].text.startswith("-"):
                        gnu_files.append(args[k + 2])
                    k += 2
                    continue
                # R2-2: BSD ``-I`` ending a cluster takes the next word as its
                # suffix (``-I .bak``, ``-EI ''``); it is not the script.
                k += 2 if name in ("sed", "gsed") and t.endswith("I") else 1
                continue
            if t.startswith("--"):
                k += 1
                continue
            files.append(args[k])
            k += 1
        chosen = files if script_by_flag else files[1:]
        for w in chosen:
            self._add(w, "overwrite", name)
        chosen_ids = {id(w) for w in chosen}
        for w in gnu_files:
            if id(w) in chosen_ids:
                continue  # both readings already agree it is a file
            before = len(self.result.targets)
            self._add(w, "overwrite", name)
            for target in self.result.targets[before:]:
                target.critical_only = True
        return

    def _forget_fresh_directories(self) -> None:
        """Unmodelled effects end the proof, including for copied bindings."""
        self.fresh_scope = False
        for key, value in list(self.state.env.items()):
            # A plain value's \x03 is literal text (B1): opaquing it would turn
            # main's CRITICAL through a planted link into HIGH.
            if _is_fresh_binding(value):
                self.state.env[key] = OPAQUE_MARK

    def _trusted_mktemp(self) -> bool:
        return self._trusted_system_program("mktemp")

    def _trusted_system_program(self, program: str) -> bool:
        """Inspect, never execute, PATH's winner before granting fresh provenance.

        An unchanged inherited PATH may start with a user-controlled executable.
        Only the root-owned system mktemp, reached through root-owned unwritable
        parents, proves the expected creator semantics. Other installations stay
        opaque rather than running a candidate to ask whether it is trustworthy.
        Earlier unmodelled shell/filesystem effects already end fresh_scope.
        """
        path = self.state.env.get("PATH")
        if path is None:
            return False
        # PATH's empty/relative entries use the modeled shell cwd, not the
        # resolver process's cwd. If it is unknown, identity is unknown too.
        entries = path.split(os.pathsep)
        if any(not os.path.isabs(p) for p in entries):
            if self.state.cwd is None:
                return False
            entries = [p if os.path.isabs(p) else os.path.join(self.state.cwd, p) for p in entries]
        selected = shutil.which(program, path=os.pathsep.join(entries))
        if selected not in (f"/usr/bin/{program}", f"/bin/{program}"):
            return False
        selected = os.path.realpath(selected)
        try:
            info = os.stat(selected)
            if not stat.S_ISREG(info.st_mode):
                return False
            current = selected
            while True:
                info = os.stat(current)
                if info.st_uid != 0 or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                    return False
                parent = os.path.dirname(current)
                if parent == current:
                    return True
                current = parent
        except OSError:
            return False

    def _trusted_system_program_path(self, program: str) -> bool:
        """Verify either a bare program name on inherited PATH or an explicit
        ``/usr/bin/<prog>`` / ``/bin/<prog>`` path is root-owned and unwritable."""
        if program.startswith("/"):
            base = os.path.basename(program)
            if program not in (f"/usr/bin/{base}", f"/bin/{base}"):
                return False
            selected = os.path.realpath(program)
            try:
                info = os.stat(selected)
                if not stat.S_ISREG(info.st_mode):
                    return False
                current = selected
                while True:
                    info = os.stat(current)
                    if info.st_uid != 0 or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                        return False
                    parent = os.path.dirname(current)
                    if parent == current:
                        return True
                    current = parent
            except OSError:
                return False
        return self._trusted_system_program(program)

    def _fresh_scratch_file_assignment(self, raw: _RawWord, word: Expanded) -> None:
        """Pin the verified parent of single-file ``tmp=$(mktemp …)``.

        Supports ``mktemp <template>``, ``mktemp -p <dir> [template]``, and
        ``mktemp --tmpdir=<dir> [template]`` (plus ``/usr/bin/mktemp``) ONLY
        when the parent resolves literally inside ``self.verified_scratchpad``
        OR passes the fail-closed :func:`_is_safe_non_scratch_mktemp_parent`
        gate for POSIX same-directory atomic replacement, with identical
        fail-closed symlink/``..``/root-owned-binary checks as
        :meth:`_fresh_directory_assignment`. Deliberately excludes ``-d``,
        ``-u``, and ``-t`` (directory freshness stays strictly governed by
        :meth:`_fresh_directory_assignment`).
        """
        if (
            self.state.env.get("PATH") != self.inherited_path
            or bool(self.functions and "mktemp" in self.functions)
            or raw.broken
            or len(raw.parts) != 2
            or raw.parts[0].kind != "bare"
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=", raw.parts[0].text)
            or raw.parts[1].kind != "sub"
        ):
            return
        body = raw.parts[1].text
        body_words, redirects = scan(body)
        if redirects or len(body_words) < 2 or len(body_words) > 4:
            return
        if lex(body).segments != [(body, False, "")]:
            return
        args = [expand(w, self.state.env, self.state.home) for w in body_words]
        if any(w.opaque or w.empty or w.pattern or w.substitutions for w in args):
            return
        prog = args[0].text
        if prog not in ("mktemp", "/usr/bin/mktemp"):
            return
        if not self._trusted_system_program_path(prog):
            return
        parent = ""
        leaf = ""
        if len(args) == 2:
            arg1 = args[1].text
            if arg1.startswith("--tmpdir="):
                parent = arg1[len("--tmpdir=") :]
                leaf = "tmp.XXXXXXXXXX"
            elif not arg1.startswith("-"):
                parent, leaf = os.path.split(arg1)
            else:
                return
        elif len(args) == 3:
            arg1, arg2 = args[1].text, args[2].text
            if arg1 == "-p":
                parent = arg2
                leaf = "tmp.XXXXXXXXXX"
            elif arg1.startswith("--tmpdir="):
                parent = arg1[len("--tmpdir=") :]
                leaf = arg2
                if "/" in leaf:
                    return
            else:
                return
        elif len(args) == 4:
            if args[1].text != "-p":
                return
            parent = args[2].text
            leaf = args[3].text
            if "/" in leaf:
                return
        else:
            return

        if (
            not parent
            or not os.path.isabs(parent)
            or ".." in parent.split("/")
            or ".." in leaf.split("/")
            or "/" in leaf
            or leaf.startswith("-")
            or not re.fullmatch(r"[A-Za-z0-9_.-]*X{6}", leaf)
        ):
            return
        parent_clean = parent.rstrip("/") or "/"
        if any(
            parent_clean == p.rstrip("/") or parent_clean.startswith(p.rstrip("/") + "/")
            for p in self.linked
        ):
            return
        try:
            if not os.path.isdir(parent_clean) or os.path.realpath(parent_clean) != parent_clean:
                return
        except OSError:
            return

        scratch = self.verified_scratchpad
        in_verified_scratchpad = False
        if scratch and (
            not self.scratch_parent
            or self.state.env.get("LOCAL_OPERATOR_SCRATCHPAD") == self.scratch_parent
        ):
            try:
                in_verified_scratchpad = (
                    os.path.isdir(scratch)
                    and os.path.realpath(scratch) == scratch
                    and (
                        parent_clean == scratch
                        or parent_clean.startswith(scratch.rstrip("/") + "/")
                    )
                )
            except OSError:
                in_verified_scratchpad = False

        if not in_verified_scratchpad and not _is_safe_non_scratch_mktemp_parent(
            parent_clean, self.state, self.linked
        ):
            return
        word.text = raw.parts[0].text + parent_clean + "/" + OPAQUE_MARK
        word.opaque = True
        word.opaque_contained = True
        word.temp = True
        word.scratch_temp = True
        word.fresh_dir = False

    def _safe_dirname_assignment(self, raw: _RawWord, word: Expanded) -> None:
        """Resolve straight-line ``d=$(dirname "$f")`` when ``$f`` is already
        a concrete, non-opaque, non-credential, ``..``-free path."""
        if (
            self.state.env.get("PATH") != self.inherited_path
            or bool(self.functions and "dirname" in self.functions)
            or raw.broken
            or len(raw.parts) != 2
            or raw.parts[0].kind != "bare"
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=", raw.parts[0].text)
            or raw.parts[1].kind != "sub"
        ):
            return
        body = raw.parts[1].text
        body_words, redirects = scan(body)
        if redirects or len(body_words) != 2:
            return
        if lex(body).segments != [(body, False, "")]:
            return
        args = [expand(w, self.state.env, self.state.home) for w in body_words]
        if any(w.opaque or w.empty or w.pattern or w.substitutions for w in args):
            return
        prog = args[0].text
        if prog not in ("dirname", "/usr/bin/dirname"):
            return
        if not self._trusted_system_program_path(prog):
            return
        arg = args[1].text
        if (
            not arg
            or arg.startswith("-")
            or ".." in arg.split("/")
            or any(c in arg for c in ("\x00", "\n", "\r"))
            or OPAQUE_MARK in arg
            or CREDENTIAL_MARK in arg
            or arg in self.state.credential_paths
        ):
            return
        stripped = arg.rstrip("/") or "/"
        parent = os.path.dirname(stripped) or "."
        if not parent or ".." in parent.split("/"):
            return
        word.text = raw.parts[0].text + parent
        word.opaque = False
        word.opaque_contained = True
        word.temp = False
        word.scratch_temp = False
        word.fresh_dir = False
        word.substitutions = []

    def _fresh_directory_assignment(self, raw: _RawWord, word: Expanded) -> None:
        """Pin only the parent of `R=$(mktemp -d TEMPLATE)`; R stays symbolic.

        The mac-proof capture wrote into its own scratch directory, but dropping
        the template's parent made its redirections look like opaque cwd writes.
        Never synthesize a random dirname or bless a template below an existing
        symlink: the freshness proof begins at a fully pinned existing parent.
        """
        if (
            self.state.env.get("PATH") != self.inherited_path
            or raw.broken
            or len(raw.parts) != 2
            or raw.parts[0].kind != "bare"
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=", raw.parts[0].text)
            or raw.parts[1].kind != "sub"
        ):
            return
        body_words, redirects = scan(raw.parts[1].text)
        if (
            redirects
            or len(body_words) != 3
            or lex(raw.parts[1].text).segments != [(raw.parts[1].text, False, "")]
        ):
            return
        args = [expand(w, self.state.env, self.state.home) for w in body_words]
        if any(w.opaque or w.empty or w.pattern or w.substitutions for w in args):
            return
        if [w.text for w in args[:2]] != ["mktemp", "-d"]:
            return
        if not self._trusted_mktemp():
            return
        template = args[2].text
        parent, leaf = os.path.split(template)
        scratch = self.scratch_parent
        if (
            not scratch
            or self.state.env.get("LOCAL_OPERATOR_SCRATCHPAD") != scratch
            or not os.path.isabs(parent)
            or ".." in template.split("/")
            or not re.fullmatch(r"[A-Za-z0-9_.-]*X{6}", leaf)
            or not os.path.isdir(parent)
            or os.path.realpath(parent) != parent
            or not os.path.isdir(scratch)
            or os.path.realpath(scratch) != scratch
            or not (parent == scratch or parent.startswith(scratch.rstrip("/") + "/"))
            or any(parent == p or parent.startswith(p.rstrip("/") + "/") for p in self.linked)
        ):
            return
        word.text = raw.parts[0].text + parent + "/" + OPAQUE_MARK
        word.opaque = word.opaque_contained = word.fresh_dir = True
        word.temp = False

    # -- program handlers ------------------------------------------------------
    def _invalidate(self, name: str) -> None:
        """Forget ``name``'s value: a builtin or construct the walker does not
        model set it. A credential value stays a credential (still unknowable)."""
        if not _NAME_RE.fullmatch(name) or name in _RAW_PATH_VARS or name in self.state.frozen:
            return
        old = self.state.env.get(name, "")
        if not old:
            # Unset or empty: keep main's empty reading. An opaque value here
            # turned ``let L=1; rm -rf "/$L"`` from CRITICAL (``/``) to HIGH,
            # and the guard never ranks a delete lower than main did.
            return
        self.state.env[name] = CREDENTIAL_MARK if CREDENTIAL_MARK in old else OPAQUE_MARK
        self.for_lists.pop(name, None)
        self.for_roots.pop(name, None)

    def _stored_assignment(self, word: Expanded, *, temp: bool = True) -> Expanded:
        """The ``NAME=value`` text an assignment word stores, markers swapped.

        * A single ``$(mktemp …)`` stretch becomes TEMP_MARK (R6) — only
          when ``temp`` (a bare ``NAME=`` word, as on main; not a
          declaration builtin's argument).
        * Every other opaque stretch stays a bare OPAQUE_MARK, contained or
          not: a later ``$NAME`` read is opaque and NOT contained, as on main.
          Carrying the proof through a variable was tried and withdrawn on
          PR #4147 — every gate around it (straight-line programs, a strict
          character allowlist) still let a climb back in (``$_``, review Q6),
          so the supported way to log under the scratchpad is a literal path.
        * ``NAME+=v`` (review R1, PR #4147) is rewritten to ``NAME=<old>v``
          against the CURRENT stored value, keeping its marker, so a climb
          appended to a contained value is checked like ``L=$L/..``. When the
          old value is one the concatenation cannot keep honest (a ``for``
          fan-out list, a mktemp/for-glob marker) or the appended text names
          a loop variable, the result is a bare OPAQUE_MARK instead.
        """
        text_value = word.text
        append = _APPEND_RE.match(text_value)
        name = append.group(1) if append else text_value.partition("=")[0]
        if (
            temp
            and not append
            and word.fresh_dir
            and word.opaque_contained
            and text_value.count(OPAQUE_MARK) == 1
            # A literal \x03/\x02 already in the word would be read back as a
            # second mark; keep such a value plain and opaque, as on main (B1).
            and FRESH_DIR_MARK not in text_value
            and TEMP_MARK not in text_value
        ):
            # PR #4116: a fail-closed ``$(mktemp -d "$SCRATCH/x.XXXXXXXX")``
            # keeps its pinned parent as FRESH_DIR_MARK. This is NOT the
            # withdrawn #4147 contained-variable proof: only a fresh mktemp
            # directory under an existing pinned scratch parent qualifies, and
            # every mutator below drops it again.
            text_value = text_value.replace(OPAQUE_MARK, FRESH_DIR_MARK)
            if append is None:
                return Expanded(
                    text=text_value, refs=list(word.refs), pattern=word.pattern, fresh_dir=True
                )
        elif (
            temp
            and not append
            and word.temp
            and word.scratch_temp
            and word.opaque_contained
            and text_value.count(OPAQUE_MARK) == 1
            and FRESH_DIR_MARK not in text_value
            and TEMP_MARK not in text_value
        ):
            text_value = text_value.replace(OPAQUE_MARK, TEMP_MARK)
            return Expanded(
                text=text_value,
                refs=list(word.refs),
                pattern=word.pattern,
                temp=True,
                scratch_temp=True,
            )
        elif temp and word.temp and text_value.count(OPAQUE_MARK) == 1 and not append:
            text_value = text_value.replace(OPAQUE_MARK, TEMP_MARK)
        if append is None:
            # Same length (one marker char for another): the refs still line up.
            return Expanded(text=text_value, refs=list(word.refs), pattern=word.pattern)
        old = self.state.env.get(name, "")
        suffix = text_value[append.end() :]
        if (
            word.refs
            or name in self.for_lists
            or TEMP_MARK in old
            or _is_fresh_binding(old)
            or FOR_GLOB_MARK in old
            or TEMP_MARK in suffix
        ):
            credential = CREDENTIAL_MARK in old or CREDENTIAL_MARK in suffix
            return Expanded(text=f"{name}=" + (CREDENTIAL_MARK if credential else OPAQUE_MARK))
        return Expanded(text=f"{name}={old}{suffix}")

    def _assign(self, text: str, *, fresh: bool = False, scratch_temp: bool = False) -> None:
        name, _, value = text.partition("=")
        if name in self.state.frozen:
            return  # bash refuses to assign a read-only variable
        value = _tilde_value(value, self.state.home)
        if fresh and FRESH_DIR_MARK in value:
            # The ONLY place fresh provenance is minted (B1): ``fresh`` comes
            # from ``_stored_assignment``'s proof, never from the text.
            value = _FreshDirValue(value)
        elif scratch_temp and TEMP_MARK in value:
            # Same out-of-band provenance guarantee for verified single-file
            # scratchpad ``mktemp`` values.
            value = _ScratchTempValue(value)
        self.state.env[name] = value
        if name in ("PATH", "SHELLOPTS", "BASH_ENV", "ENV"):
            self._forget_fresh_directories()
        if name == "HOME":
            # S7: a later ``~`` resolves against the NEW home, as bash does.
            self.state.home = value or self.state.home

    def _shell(
        self,
        args: list[Expanded],
        depth: int,
        segment: str,
        heredocs: list[str],
        herestrings: list[str],
        stdin_piped: bool,
        pipeline: str = "",
        feed: _Feed | None = None,
    ) -> None:
        """A shell word; see :meth:`_shell_body`.

        A child shell inherits this shell's functions only when exported
        (``export -f``): otherwise ``f(){ …; }; bash -c f`` runs no body, so
        the inline-functions pass hides the registered ones while it walks.
        """
        visible = self.functions
        proof = self.case_argv_selected
        if self.case_argv and (self.state.env != self.case_initial_env or self.functions_exported):
            # No export-lifetime model in this projection. A child of a shell
            # with changed bindings can still contribute ordinary rank evidence.
            self.case_argv_selected = None
        if visible is not None and not self.functions_exported:
            self.functions = {}
        try:
            self._shell_body(
                args, depth, segment, heredocs, herestrings, stdin_piped, pipeline, feed
            )
        finally:
            self.functions = visible
            self.case_argv_selected = proof

    def _shell_body(
        self,
        args: list[Expanded],
        depth: int,
        segment: str,
        heredocs: list[str],
        herestrings: list[str],
        stdin_piped: bool,
        pipeline: str = "",
        feed: _Feed | None = None,
    ) -> None:
        """A shell word: walk its ``-c`` script, or whatever feeds its stdin.

        Without ``-c`` the shell runs a script file or its stdin. A heredoc or
        herestring body is walked (R2). A pipe or a file is invisible here, and
        running a repo script through ``bash`` is everyday work, so it is opaque
        ONLY when the segment (or, for a pipe, the whole pipeline) names a
        delete, or when the pipe comes from a network fetch (S2-2/R2-1).
        """
        call = _shell_call([w.text for w in args])
        script = None if call.script is None else args[call.script]
        if script is not None:
            # R3-1: like ``eval``, ``-c`` re-parses the script's EXPANDED
            # text, dropping the refs span that marks a credential path value;
            # such a script stays opaque (as on base) instead of re-walked.
            credential = _credential_paths_in(script, self.state.credential_paths)
            if script.opaque or not script.text.strip() or credential:
                if _DELETE_WORD_RE.search(segment):
                    self.result.opaque_reasons.append("shell -c with an unresolvable script")
                    self._private_script_target(
                        _masked_credential_text(script, self.state.credential_paths)
                    )
                return
            self._isolated_walk(script.text, depth + 1)
            return
        if call.wants_c:
            if _DELETE_WORD_RE.search(segment):
                self.result.opaque_reasons.append("shell -c script could not be located")
            return
        self._walk_stdin_bodies(heredocs, herestrings, depth)
        if heredocs or herestrings:
            return
        self._piped_script(segment, stdin_piped, pipeline, feed, depth)

    def _native_shell(
        self,
        shell: str,
        args: list[Expanded],
        depth: int,
        segment: str,
        bodies: list[str],
        piped: str,
        stdin_fed: bool,
    ) -> None:
        """``cmd`` or PowerShell: walk its text as the bash with the same effect.

        :mod:`native_shell` only translates, so what it hands back is ranked by
        the rules a ``bash -c`` script is, with ``_shell_body``'s treatment of a
        credential path and of a script this command does not contain.
        """
        run = native_shell.command_text(shell, [w.text for w in args])
        if run.unresolved:
            self.result.opaque_reasons.append(run.unresolved)
            return
        if any(_credential_paths_in(w, self.state.credential_paths) for w in args):
            if native_shell.DELETE_WORD_RE.search(segment):
                self.result.opaque_reasons.append(f"{shell} with an unresolvable script")
                for w in args:
                    self._private_script_target(
                        _masked_credential_text(w, self.state.credential_paths)
                    )
            return
        if run.text is None and not bodies and native_shell.DELETE_WORD_RE.search(piped):
            self.result.opaque_reasons.append(_UNSEEN_SCRIPT_REASON)
        for text in bodies if run.text is None else [run.text]:
            script, unresolved = native_shell.translate(
                text, powershell=shell != "cmd", cwd=self.state.cwd, start_in=run.start_in
            )
            if any(w.opaque for w in args) and native_shell.DELETE_WORD_RE.search(segment):
                # As for ``bash -c "$(cat …)"``. What can be read is still walked.
                unresolved = unresolved or f"{shell} with an unresolvable script"
            if stdin_fed and native_shell.DELETE_WORD_RE.search(text):
                unresolved = unresolved or f"{shell} deletes what xargs feeds it (not resolved)"
            if unresolved:
                self.result.opaque_reasons.append(unresolved)
            if script:
                self._isolated_walk(script, depth + 1)

    def _piped_script(
        self, segment: str, stdin_piped: bool, pipeline: str, feed: _Feed | None, depth: int
    ) -> None:
        """A shell whose script is a pipe or a file (R3-1, R3-4, R5)."""
        if stdin_piped and feed is not None:
            walked = list(feed.bodies)
            # R5: plus every earlier delete-bearing body not provably sunk
            # elsewhere — the class of shapes precise attribution misses.
            walked += [
                item.body
                for item in feed.earlier
                if item.body not in walked and _DELETE_WORD_RE.search(item.body)
            ]
            if walked:
                self._walk_stdin_bodies(walked, [], depth)
                # R6-1: walking an earlier body says nothing about the stream
                # this shell actually reads, so a fetch upstream still counts.
                self._fetched_script(stdin_piped, feed)
                return
        self._unseen_script(segment, stdin_piped, pipeline, feed)

    def _walk_heredoc_substitutions(
        self, redirects: list[tuple[str, _RawWord]], bodies: list[str], depth: int
    ) -> None:
        """Walk the ``$(…)``/backtick commands an UNQUOTED heredoc body runs.

        Bash expands an unquoted-delimiter heredoc (``<<EOF``) before the reader
        sees it, so ``cat <<EOF`` with ``$(rm -rf ~/x)`` in its body runs that
        ``rm`` whatever ``cat`` does. A quoted delimiter (``<<'EOF'``,
        ``<<"EOF"``, ``<<\\EOF``) makes the body literal data: never walked
        here, so prose in a ``gh pr comment --body "$(cat <<'EOF' …)"`` is not
        a command. Bodies pair with the segment's ``<<`` openers in order; if
        the counts disagree (an opener sat inside a split substitution, R10)
        the pairing is a guess, so every body is walked (fails toward scrutiny).
        """
        delimiters = [raw for op, raw in redirects if op in ("<<", "<<-")]
        if not bodies:
            return
        if len(delimiters) == len(bodies):
            active = [
                body
                for delimiter, body in zip(delimiters, bodies)
                if all(part.kind == "bare" for part in delimiter.parts)
            ]
        else:
            active = list(bodies)
        st = self.state
        for data in active:
            if "$" not in data and "`" not in data:
                continue
            data_words, _ = scan(data, heredoc=True)
            for w in data_words:
                for exp in expand_all(w, st.env, st.home):
                    for body in exp.substitutions:
                        if body.strip() and body.strip() not in _EMPTY_BODIES:
                            self._isolated_walk(body, depth + 1)

    def _walk_redirect_process_substitutions(
        self,
        redirects: list[tuple[str, _RawWord]],
        depth: int,
        open_snap: _Snapshot | None = None,
    ) -> None:
        """Walk the commands a process substitution in a REDIRECT target runs.

        ``> >(…)``, ``2> >(…)``, ``< <(…)``, ``<<< <(…)``: bash runs the body as
        a command exactly as it does for an operand (``tee >(…)``), and the
        target becomes a ``/dev/fd`` path. :func:`expand_one` records the body
        in ``substitutions`` either way, but redirect words were only expanded
        for their target path (skipped as ``/dev/…``), so the body was never
        classified and ``printf x > >(rm -rf ~)`` ranked LOW. Each body is
        walked here like an operand's, in a child shell, so it gets its own
        tier. Heredoc delimiters (``<<``/``<<-``) are not expanded by bash and
        are skipped.

        Each body is first swapped for the WHOLE body read from this walk
        level's text (round 1 F2: the lexer's segments cut a body at ``|``,
        ``;``, ``&&``, newline or a ``case`` pattern's ``)``). A body with no
        whole match is unknowable, however the lexer cut it: it is still
        walked (it may name a target), and when the text from its opener
        onward names a delete-capable program it is also kept as an opaque
        reason, so it ranks at least HIGH and never LOW.
        """
        for op, raw in redirects:
            if op in ("<<", "<<-"):
                continue
            bodies = [part.text for part in raw.parts if part.kind == "proc"]
            if not bodies:
                continue
            whole = [self._whole_redirect_body(body) for body in bodies]
            unread = [body for body, full in zip(bodies, whole) if full is None]
            if (
                unread
                # Round 3 (R3-1/M1): ANY body with no whole match is
                # unreadable, including one the lexer cut cleanly (at an
                # unparenthesised ``case`` pattern's ``)``) after an earlier
                # word stopped the reader; the round-1 rule, not only broken
                # or open cuts. Round 2 (R2-1/S2-2): the cut body may stop
                # before the delete word, so read from its opener onward in
                # the whole command.
                and any(_psub_names_delete(self._psub_tail(body)) for body in unread)
            ):
                self.result.opaque_reasons.append(
                    "process substitution in a redirect target could not be parsed"
                )
            bodies = [full if full is not None else body for body, full in zip(bodies, whole)]
            for body in bodies:
                if not body.strip() or body.strip() in _EMPTY_BODIES:
                    continue
                if open_snap is None:
                    self._isolated_walk(body, depth + 1)
                    continue
                # Round 2 (S2-1): a compound command's redirections are set
                # up BEFORE its body runs, so bash starts this substitution in
                # the directory the compound OPENED in, not the one its body
                # left behind (the state here). Walk it there. If the body
                # moved the directory, walk it in the moved one as well: ranks
                # union, so a miscounted group can only raise the tier.
                here = self._save()
                # A copy: the walk mutates the restored env dict in place.
                self._restore(dataclasses.replace(open_snap, env=dict(open_snap.env)))
                try:
                    self._isolated_walk(body, depth + 1)
                finally:
                    self._restore(here)
                if _cwd_key(here) != _cwd_key(open_snap):
                    self._isolated_walk(body, depth + 1)

    def _walk_stdin_bodies(self, heredocs: list[str], herestrings: list[str], depth: int) -> None:
        for body in list(herestrings) + list(heredocs):
            self._isolated_walk(body, depth + 1)

    def _unseen_script(
        self, segment: str, stdin_piped: bool, pipeline: str, feed: _Feed | None = None
    ) -> None:
        """Record a shell running text this command does not contain — if it matters."""
        haystack = pipeline if stdin_piped else segment
        if _names_delete(haystack):
            self.result.opaque_reasons.append(_UNSEEN_SCRIPT_REASON)
        else:
            self._fetched_script(stdin_piped, feed)

    def _fetched_script(self, stdin_piped: bool, feed: _Feed | None) -> None:
        """R3-4: a fetch is a PROGRAM upstream (``curl …``, ``timeout 30 wget``),
        not a word in an argument (``cat ncat.log``, ``echo http://x``)."""
        if (
            stdin_piped
            and feed is not None
            and feed.pipeline.fetches_before(feed.stage)
            and _UNSEEN_SCRIPT_REASON not in self.result.opaque_reasons
        ):
            self.result.opaque_reasons.append(_UNSEEN_SCRIPT_REASON)

    def _source(
        self,
        args: list[Expanded],
        depth: int,
        segment: str,
        heredocs: list[str],
        herestrings: list[str],
        stdin_piped: bool,
        pipeline: str,
        feed: _Feed | None = None,
    ) -> None:
        """``source``/``.``: process substitutions were already walked as
        commands; a ``/dev/stdin`` source reads its heredoc/herestring or pipe."""
        if not args:
            return
        target = args[0].text
        for body in args[0].substitutions:
            # ``source <(producer)`` runs the producer's OUTPUT. An echo/printf
            # producer's payload is visible text — walk it; any other producer
            # is opaque when it names a delete.
            words = body.split(None, 1)
            if words and words[0] in ("echo", "printf") and len(words) > 1:
                self._isolated_walk(_unquote(words[1].strip()), depth + 1)
            elif _DELETE_WORD_RE.search(body):
                self.result.opaque_reasons.append("source of generated text (not resolved)")
        if target in ("/dev/stdin", "-", "/dev/fd/0"):
            self._walk_stdin_bodies(heredocs, herestrings, depth)
            if not (heredocs or herestrings):
                self._piped_script(segment, stdin_piped, pipeline or segment, feed, depth)
        # The sourced text runs in THIS shell and may change directory: a
        # file this check cannot read, and the bodies above are walked in a
        # child scope, so their ``cd`` never reaches the walk. The cwd is
        # unknown afterwards (a later relative target ranks HIGH), rather
        # than the directory the walk stood in before. A new reading, so the
        # ``legacy_reads`` twin still ranks the old directory too.
        if _new_readings():
            _engage_new_reading()
            self._forget_cwd()

    def _interpreter(self, name: str, args: list[Expanded]) -> None:
        """Q3 (v1 hardening): an interpreter one-liner whose code calls a delete."""
        flags = _INTERPRETER_CODE_FLAGS.get(name, ())
        for k, w in enumerate(args):
            if w.text in flags and k + 1 < len(args):
                if _INTERPRETER_DELETE_RE.search(args[k + 1].text):
                    self.result.opaque_reasons.append(
                        f"{name} one-liner calls a delete (not resolved)"
                    )
                return

    def _set_options(self, args: list[Expanded]) -> None:
        """Track ``set -P``/``set +P``/``set -o physical``: physical mode
        changes where a later ``cd a/..`` lands (review R2-MINOR-2)."""
        st = self.state
        i = 0
        while i < len(args):
            text = args[i].text
            if args[i].opaque:
                # ``set $X``: may switch physical mode on; assume the worse.
                st.physical = True
                self._restrict()
            elif text in ("-o", "+o") and i + 1 < len(args):
                if args[i + 1].opaque or args[i + 1].text == "physical":
                    st.physical = text == "-o"
                i += 1
            elif text == "--" or not text.startswith(("-", "+")):
                break
            else:
                if "P" in text[1:]:
                    st.physical = text[0] == "-"
                if "r" in text[1:] and text[0] == "-":
                    self._restrict()
            i += 1

    def _restrict(self) -> None:
        """``set -r`` (or a ``set $X`` that may be it): restricted mode.

        Bash then refuses every ``cd``/``pushd``/``popd``, so the shell
        stays where it was; reading them as moves ranked a later relative
        delete at a directory the shell never reached. A new reading: the
        ``legacy_reads`` twin still moves, and the union ranks both.
        """
        if _new_readings():
            _engage_new_reading()
            self.state.restricted = True

    def _cd(self, args: list[Expanded]) -> None:
        st = self.state
        # ``cd -P`` (or ``set -P``) resolves ``..`` AFTER following links, so
        # ``cd -P <pad>/sub/..`` with ``sub`` -> a session dir lands in
        # ``sessions/``, not the pad (review R2-MINOR-2). ``-L``/``-P``: the
        # last one wins, as in bash.
        physical = st.physical
        for w in args:
            if w.text == "--" or not w.text.startswith("-") or len(w.text) == 1:
                break
            for flag in w.text[1:]:
                if flag in "LP":
                    physical = flag == "P"
        operands = [w for w in args if not (w.text.startswith("-") and len(w.text) > 1)]
        previous = st.cwd
        st.cwd_loop = None
        # A privacy-hidden cd leaves relative deletion roots uninspectable too.
        # This is cwd provenance, not a whole-command taint: a later successful
        # literal cd clears it, and the existing shell snapshots isolate it.
        cd_text = operands[0].text if operands else st.home
        # A ``cd`` into (or through) a credential path value hides the cwd as
        # it did before such values resolved: a relative ``..`` from there
        # would otherwise rank and print the value's parent (R1, PR #3992).
        # Its path is left unresolved below, so this flag is what sticks.
        private_target = (
            st.private_cwd
            or CREDENTIAL_MARK in cd_text
            or bool(operands and _credential_paths_in(operands[0], st.credential_paths))
        )
        if not operands or (operands[0].vanished and not operands[0].opaque):
            path = st.home
        else:
            w = operands[0]
            if w.pattern is not None:
                # A glob cd lands somewhere the resolver cannot name; if the
                # pattern can reach session state, that is a mention (R6-MAJOR-2).
                self.result.touched.append(
                    Target(path=w.text, op="touch", program="cd", pattern=w.pattern)
                )
                path = None
            elif w.opaque or _credential_paths_in(w, st.credential_paths):
                # A credential path value: unresolved, as before such values
                # resolved, so ``private_target`` hides the cwd below.
                path = None
            elif st.env.get("CDPATH") and not w.text.startswith(("/", "~", "./", "../")):
                path = None  # CDPATH search: unresolvable (R6-MINOR-2)
            elif w.text == "-":
                # Bash updates OLDPWD after each cd, including cd -. Track it
                # in the existing env snapshot so subshells/pipelines cannot
                # leak it. An untracked/relative value still fails closed.
                oldpwd = st.env.get("OLDPWD", "")
                path = os.path.normpath(oldpwd) if oldpwd.startswith("/") else None
            elif physical:
                # Where the kernel lands it, links resolved: physical mode also
                # sets ``$PWD`` to that, so a later logical ``cd ..`` climbs
                # from the real directory. ``None`` (unknown cwd, which ranks
                # later relative words HIGH) when it cannot be pinned.
                raw = _joined(w.text, st.cwd)
                path = kernel_path(raw) if raw is not None else None
                # A component an earlier part of this command re-linked is
                # followed at RUN time, not as it is now (review round 2,
                # PR #3811): unknown cwd, so later relative words rank HIGH.
                if raw is not None and self._names_any(
                    {os.path.normpath(raw[: m.start()] or "/") for m in re.finditer(r"/|$", raw)}
                ):
                    path = None
            else:
                # Logical: lexical, as the shell itself canonicalises it.
                path = _logical(w.text, st.cwd)
        try:
            searchable = (
                path is not None
                and os.path.isdir(path)
                and os.access(path, os.X_OK, effective_ids=os.access in os.supports_effective_ids)
            )
        except OSError:
            searchable = False
        # Existence alone is not success: a mode-000 directory may pass isdir
        # while the shell cannot search it. Prefer effective IDs where supported.
        if not searchable:
            # A failed cd preserves the shell's old cwd/OLDPWD. We cannot
            # assume success (or recover it after an unmodelled popd), so
            # invalidate BOTH instead of letting cd - revive a stale path.
            st.cwd = None
            st.cwd_later_unknown = False  # ``cwd`` None already covers it
            st.oldpwd_later_unknown = False  # OLDPWD is dropped below
            st.oldpwd_fan = ()
            st.private_cwd = private_target
            if "OLDPWD" not in st.frozen:
                st.env.pop("OLDPWD", None)
            self._sync_pwd()
            return
        st.private_cwd = False
        previous_oldpwd = (
            os.path.normpath(st.env["OLDPWD"]) if st.env.get("OLDPWD", "").startswith("/") else None
        )
        # Bash copies the PWD VARIABLE into OLDPWD, and neither copy happens
        # into a read-only one. Only while PWD is tracked (not frozen) is
        # that copy the previous cwd, with its loop fan and flags.
        oldpwd_is_previous = not st.frozen
        if "OLDPWD" in st.frozen:
            pass  # ``cd -`` keeps returning to the frozen value
        elif "PWD" in st.frozen:
            frozen_pwd = st.env.get("PWD", "")
            if frozen_pwd.startswith("/") and OPAQUE_MARK not in frozen_pwd:
                st.env["OLDPWD"] = os.path.normpath(frozen_pwd)
            else:
                st.env.pop("OLDPWD", None)  # unknown or relative: unresolved
        elif previous is None:
            st.env.pop("OLDPWD", None)
        else:
            st.env["OLDPWD"] = previous
        word = operands[0] if operands else None
        outer_fan = st.cwd_fan
        # ``cd -`` / ``cd "$OLDPWD"`` returns to the cwd the previous ``cd``
        # left; if THAT one was iteration-dependent, so is this landing
        # (review R2-m1: ``for r in . ..; do cd $r; cd /tmp; cd -; rm …``).
        to_oldpwd = word is not None and (
            word.text == "-" or any(r[0] == "OLDPWD" for r in word.refs)
        )
        returns_to_unknown = to_oldpwd and st.oldpwd_later_unknown
        # A landing EXACTLY on OLDPWD (``cd -``, ``cd "$OLDPWD"``) is, in every
        # iteration, the cwd the previous ``cd`` left in that iteration, so
        # its fan is the one that ``cd`` left behind (review R3-M1). Anything
        # built on top (``cd "$OLDPWD/sub"``) is not modelled: if the left fan
        # was non-empty, later iterations are unknown (fail closed).
        oldpwd_fan = st.oldpwd_fan
        exact_oldpwd = to_oldpwd and (
            word is not None
            and (word.text == "-" or (previous_oldpwd is not None and path == previous_oldpwd))
        )
        st.oldpwd_later_unknown = st.cwd_later_unknown if oldpwd_is_previous else False
        st.oldpwd_fan = outer_fan if oldpwd_is_previous else ()
        fan = self._cwd_fan_for(word, physical, path, previous)
        # ``None``: a later iteration lands somewhere this walk cannot name
        # (review of this change: ``for r in /tmp ~; do cd $r; rm -rf
        # .local-operator; done`` read only the first iteration, LOW). The
        # FIRST iteration still lands at ``path`` — bash runs it before any
        # unknown one — so ``cwd`` keeps it and only the later iterations are
        # flagged unknown; ``_add`` ranks a relative word at both. Forgetting
        # ``cwd`` instead dropped a certain ``~/.local-operator`` delete from
        # CRITICAL to a judge-able HIGH (review R1-M1, PR #3964).
        st.cwd_fan = fan or ()
        st.cwd = path
        if fan is None:
            st.cwd_fan = self._surviving_fan(word, physical, outer_fan, path)
            st.cwd_later_unknown = True
        elif word is None or (
            (spun := self._iterations(word)) is not None
            and all(
                text.startswith(("/", "~"))
                for text in [word.text] + [_fan_out(word, values).text for _roots, values in spun]
            )
        ):
            # Every iteration lands somewhere named whatever cwd it started
            # in: home, or an absolute path in every iteration.
            st.cwd_later_unknown = False
        # Otherwise (a relative or ``cd -`` move from an already-unknown
        # later cwd) the later iterations stay unknown.
        if returns_to_unknown:
            st.cwd_later_unknown = True
        if oldpwd_fan:
            # ADDED to whatever the landing computed above (which may already
            # be fail-closed), never replacing it.
            if exact_oldpwd:
                st.cwd_fan = tuple(
                    dict.fromkeys(f for f in (*st.cwd_fan, *oldpwd_fan) if f != path)
                )
            elif to_oldpwd:
                st.cwd_later_unknown = True
        if fan and word is not None and not (outer_fan or to_oldpwd or st.cwd_later_unknown):
            refs = {r[0] for r in word.refs if r[0] in self.for_lists}
            if len(refs) == 1:
                var = refs.pop()
                st.cwd_loop = _LoopCwd(var, self.for_lists[var], word, previous)
        self._sync_pwd()

    def _forget_cwd(self) -> None:
        """The shell may now be anywhere (``popd``, a rotated ``pushd``, a
        ``source``): later relative words rank as unresolved, ``$PWD`` and
        ``cd -`` with them."""
        self.state.cwd = None
        if "OLDPWD" not in self.state.frozen:
            self.state.env.pop("OLDPWD", None)
        self._sync_pwd()

    def _freeze(self, builtin: str, args: list[Expanded], before: dict[str, str | None]) -> None:
        """Record ``PWD``/``OLDPWD`` made read-only by a declaration builtin.

        WHY (review of PR #5398, round 1): once ``PWD`` followed every ``cd``,
        a read-only one was rewritten too. Bash moves the shell but leaves a
        read-only ``PWD`` (and ``OLDPWD``) as it is, so a later word built
        from it names the frozen directory, not the new cwd, and ``cd -``
        returns to a frozen ``OLDPWD``. ``before`` holds both variables as
        they were before this declaration's own assignments.

        Rules, measured with bash 5.3 and 3.2:

        * ``readonly NAME[=v]`` freezes globally, inside a function too;
        * ``declare``/``typeset``/``local`` ``-r`` inside a called function
          make a LOCAL (unset unless assigned) that ends with the call
          (``freeze_frames``); with ``-g`` it is global in bash 5 but an
          error in 3.2, so the value is unknown. Outside a function they
          freeze globally (``local`` there is an error; freezing only
          over-approximates);
        * ``-p`` (display), ``-f``/``-F`` (functions) and ``-n`` (namerefs)
          freeze nothing; an opaque word may be either variable or ``-r``:
          both become frozen at an unknown value.

        A new reading (callers gate it on ``_new_readings``): the
        ``legacy_reads`` twin keeps the tracked value, so the union only adds.
        """
        st = self.state
        options = ""
        operands: list[Expanded] = []
        parsing = True
        for w in args:
            if parsing and not w.opaque and w.text == "--":
                parsing = False
            elif parsing and not w.opaque and len(w.text) > 1 and w.text[0] in "-+":
                if w.text[0] == "-":
                    options += w.text[1:]
            else:
                parsing = False
                operands.append(w)
        if set(options) & set("pfFn"):
            return
        readonly = builtin == "readonly" or "r" in options
        #: name -> (value unknown?, assigned in this declaration?)
        targets: dict[str, tuple[bool, bool]] = {}
        for w in operands:
            if w.opaque:
                targets.update(dict.fromkeys(_CWD_VARS, (True, False)))
                continue
            m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(\+?=)?", w.text)
            if readonly and m is not None and m.group(1) in _CWD_VARS:
                unknown, _assigned = targets.get(m.group(1), (False, False))
                targets[m.group(1)] = (unknown, m.group(2) is not None)
        in_call = bool(self.call_stack) and bool(self.freeze_frames)
        local = in_call and builtin != "readonly"
        for var, (unknown, assigned) in targets.items():
            if var in st.frozen:
                continue  # already read-only: bash refuses, the value stays
            _engage_new_reading()
            if unknown or (local and "g" in options):
                st.env[var] = OPAQUE_MARK
                if in_call:
                    # Not the call's own local for certain: whatever the
                    # function's local bookkeeping restores, stay unknown.
                    self.freeze_frames[-1].append((var, OPAQUE_MARK, False))
            elif local:
                self.freeze_frames[-1].append((var, before.get(var), True))
                if not assigned:
                    st.env.pop(var, None)  # a fresh local is unset
            st.frozen = st.frozen | {var}
            if var == "OLDPWD":
                # Every later iteration sees this same value: nothing fans.
                st.oldpwd_fan = ()
                st.oldpwd_later_unknown = False

    def _pushd_stack_only(self, args: list[Expanded]) -> bool:
        """Handle the ``pushd`` forms that are not a ``cd``; True when done.

        ``pushd -n DIR`` only edits the directory stack: the shell stays put,
        so the cwd is unchanged (it used to move to DIR, ranking a later
        relative delete at the wrong directory). ``pushd`` alone and
        ``pushd +N``/``-N`` rotate a stack this walk does not model, so the
        cwd becomes unknown. Anything else is a ``cd`` to its operand.

        Each True is a new reading (both forms used to read as ``cd``): the
        ``legacy_reads`` twin keeps the old one, so the union only adds.
        """
        operands: list[Expanded] = []
        options = True
        for w in args:
            if options and w.text == "--":
                options = False
            elif options and w.text == "-n":
                _engage_new_reading()
                return True
            elif not (w.vanished and not w.opaque):
                # An unquoted empty expansion is no argument at all. Options
                # lead, as bash parses them.
                options = False
                operands.append(w)
        if not operands or (
            not operands[0].opaque and re.fullmatch(r"[+-][0-9]+", operands[0].text)
        ):
            _engage_new_reading()
            self._forget_cwd()
            return True
        return False

    def _sync_pwd(self) -> None:
        """Set ``$PWD`` to the cwd this walk now models, as ``cd`` does in bash.

        Called after every cwd transition (``cd``/``pushd``, ``popd``). The
        value is unknown (opaque, so a word built from it ranks at least
        HIGH) whenever the cwd is: unresolved, or iteration-dependent in a
        ``for`` body (``cwd_fan``/``cwd_later_unknown``), where a single
        value would name only the first iteration and hide the others. A
        privacy-hidden cwd keeps the credential mark, never the value.
        Child shells need nothing extra: ``PWD`` lives in ``st.env``, which
        ``_save``/``_restore`` already scope with the cwd itself.
        """
        st = self.state
        if "PWD" in st.frozen:
            return  # read-only: bash moves the shell but cannot rewrite it
        if st.private_cwd:
            st.env["PWD"] = CREDENTIAL_MARK
        elif st.cwd is None or st.cwd_fan or st.cwd_later_unknown:
            st.env["PWD"] = OPAQUE_MARK
        else:
            st.env["PWD"] = st.cwd

    def _cwd_fan_for(
        self, w: Expanded | None, physical: bool, path: str | None, previous: str | None
    ) -> tuple[str, ...] | None:
        """Where a ``cd`` lands in every LATER ``for`` iteration.

        ``()`` when every iteration lands where the first does (no loop
        variable or a one-value loop with no enclosing fan, or an absolute
        ``cd`` ending a fan); ``None`` when some later iteration lands
        somewhere this walk cannot name — the caller keeps ``cwd`` (the
        first iteration) and what ``_surviving_fan`` can still move, and
        flags the rest ``cwd_later_unknown``.

        FIELD CASE (2026-11-14, subagent c40435c7fc86): ``for r in services
        terraform-cloud-bootstrap; do (cd $r; git worktree add .worktrees/x
        …); done`` made one worktree per repository, but the walker sees the
        body once, with ``cwd`` at the FIRST value, so the creation ledger
        could hold at most the first tree. Its family's later ``git worktree
        remove`` of the others then had no row to stand on and went to the
        judge. This carries the other iterations' cwds so ``_create`` can
        list their creations too.

        CONSTRAINTS. Only a LOGICAL cd of a literal-list loop word whose every
        iteration resolves to an existing directory fans out; anything else
        (physical mode, an opaque or glob word, a missing directory) gives
        ``None`` (unknown cwd) — never a guess. A relative cd after a fanned
        one moves every fanned cwd with it; an absolute or non-loop cd ends
        the fan. Creation candidates from the fan are kept by
        ``provenance.commit_creations`` only when absent before the call and
        a directory after it, so an over-listed path is never recorded; a
        relative delete target is ranked at the first cwd AND every fanned
        one (``_add``), which can only raise its rank.
        """
        st = self.state
        model = _CWD_MODEL.get()
        if model is not None and model.base:
            return ()  # the pre-PR model: no fan (see ``resolve_command``)
        if path is None or w is None or w.opaque or w.pattern is not None:
            return ()
        loop_word = bool(w.refs) and any(r[0] in self.for_lists for r in w.refs)
        iterations = self._iterations(w) if loop_word else []
        # A loop word with NO later iterations (a one-value list) is a literal
        # in every iteration of every enclosing loop, so it moves an outer fan
        # exactly as a literal does (review R2-M1, PR #3964: ``for r in a .;
        # do for s in .; do (cd $r; cd $s; rm -rf .local-operator)`` once
        # fell through to the inner loop's scope check, returned ``()`` and
        # dropped the outer iteration's ``~``: LOW where base was CRITICAL).
        if not iterations and iterations is not None:
            if st.cwd_fan and not w.text.startswith(("/", "~")):
                if physical or w.text == "-":
                    return None
                moved = tuple(_logical(w.text, c) for c in st.cwd_fan)
                if not all(m is not None and os.path.isdir(m) for m in moved):
                    return None
                return tuple(m for m in moved if m is not None)
            return ()
        if physical:
            return None
        relative = not w.text.startswith("/") or any(
            not _fan_out(w, values).text.startswith("/") for _roots, values in iterations or ()
        )
        if relative:
            # A RELATIVE loop cd lands per iteration only if every iteration
            # starts where the first did: inside a subshell opened in the
            # body, from the loop header's own cwd, in a body that never
            # moves outside a subshell. Anything else: no fan. ANY relative
            # value counts, not only the first (review R1-m1, PR #3964):
            # ``cd /tmp; for r in ~/a ..; do cd $r; …`` runs ``cd ..`` from
            # ``~/a``, not from ``/tmp``; that previous-iteration cwd is not
            # modelled, so it is unknown (``None``), never the header's.
            for root in {self.for_roots.get(r[0], r[0]) for r in w.refs if r[0] in self.for_lists}:
                keeps, header_cwd, header_depth = self.for_fan_scope.get(root, (False, None, 0))
                if not keeps or header_cwd != previous or self.subshell_depth <= header_depth:
                    return None
        if iterations is None:
            return None
        # Every iteration of THIS loop runs from every cwd an enclosing fan
        # carries too (the inner header runs once per outer iteration), so the
        # landings are the cross product, never only ``previous``'s.
        spellings = [w.text] + [_fan_out(w, values).text for _roots, values in iterations]
        fan: list[str] = []
        for start in (previous, *st.cwd_fan):
            for text in spellings:
                if OPAQUE_MARK in text:
                    return None
                landed = _logical(text, start)
                if landed is None or not os.path.isdir(landed):
                    return None
                fan.append(landed)
        return tuple(dict.fromkeys(f for f in fan if f != path))

    def _surviving_fan(
        self, w: Expanded | None, physical: bool, outer: tuple[str, ...], path: str | None
    ) -> tuple[str, ...]:
        """The enclosing fan's cwds moved by a ``cd`` whose own later
        iterations cannot be named (``_cwd_fan_for`` returned ``None``).

        The outer fan was proved per iteration (each outer iteration starts
        the body at its fanned cwd), so the first value's move from each of
        them is as certain as ``cwd`` is; the other values are a superset,
        which can only raise a rank (and ``commit_creations`` drops any
        over-listed creation). Only the later INNER iterations stay unknown,
        which the caller flags. Before this, ``None`` discarded the outer fan:
        a certain ``~/.local-operator`` delete fell to a judge-able HIGH
        (review R2-M1, PR #3964). ``()`` when nothing can be moved soundly.
        """
        if (
            not outer
            or w is None
            or physical
            or w.opaque
            or w.pattern is not None
            or w.text == "-"
            or w.text.startswith(("/", "~"))
        ):
            return ()
        spellings = [w.text] + [
            _fan_out(w, values).text for _roots, values in self._iterations(w) or ()
        ]
        moved: list[str] = []
        for start in outer:
            for text in spellings:
                if OPAQUE_MARK in text or text.startswith("~"):
                    continue
                landed = _logical(text, start)
                if landed is not None and os.path.isdir(landed):
                    moved.append(landed)
        return tuple(dict.fromkeys(m for m in moved if m != path))

    def _private_script_target(self, text: str) -> None:
        # A consuming shell/eval has an unresolved deleting script, not ordinary
        # argument data. Retain private-root provenance across that uncertainty
        # path so a judge cannot consent to roots it was deliberately not shown.
        if CREDENTIAL_MARK in text:
            self.result.targets.append(
                Target(None, "delete", "shell", opaque=True, credential_derived=True)
            )

    def _for(self, words: list[Expanded]) -> None:
        """``for VAR in WORDS``: R6 — literal lists bind VAR to their values."""
        st = self.state
        model = _CWD_MODEL.get()
        if model is not None:
            model.engaged = True  # loop-cd modelling may differ from base's
        var = words[0].text
        values: list[Expanded] = []
        seen_in = False
        for w in words[1:]:
            if not seen_in:
                seen_in = w.text == "in"
                continue
            if w.text.startswith("for") or w.text == "in":
                continue
            values.append(w)
        if not values:
            st.env[var] = OPAQUE_MARK
            return
        if (
            st.cwd is not None
            and any(v.pattern is not None for v in values)
            and len(values) <= _MAX_FOR_COMBINATIONS
            and all(not v.opaque and not v.empty and CREDENTIAL_MARK not in v.text for v in values)
        ):
            # FIELD CASE (2026-11-11, session a85e507ffdfa): ``for f in
            # src/i18n/catalogues/*/ui.teamBridge.json; do sed -i '' '/…/d' $f;
            # done`` in the session's own worktree bound ``$f`` to OPAQUE_MARK,
            # so the edit's target collapsed onto the worktree ROOT and went
            # to the judge as an opaque delete there. Bash iterates the glob's
            # matches (or the pattern itself when nothing matches), so
            # ``CMD $f`` inside the body touches exactly what ``CMD <glob>``
            # would: the target IS that glob, ranked by the existing glob rules
            # (CRITICAL when it reaches a protected name, LOW for an ordinary
            # match set). Resolved against the cwd of the ``for`` itself, as
            # bash expands it there. But bash binds ``$f`` to the RELATIVE match
            # (``config.yml``), so a ``cd``/``pushd`` in the body re-anchors it:
            # ``for f in *.yml; do cd ~/.local-operator && sed -i … $f`` edits
            # the state root's config.yml (review B1, reproduced in real bash).
            # The loop's cwd is recorded so ``_for_glob_words`` pins only where
            # the use site's cwd still equals it, or every word was absolute.
            key = str(len(self.for_globs))
            entries: list[tuple[str, str | None]] = []
            for v in values:
                text = v.text if v.text.startswith("/") else os.path.join(st.cwd, v.text)
                pattern = None
                if v.pattern is not None:
                    pattern = (
                        v.pattern
                        if v.pattern.startswith("/")
                        else os.path.join(_glob_escape(st.cwd), v.pattern)
                    )
                entries.append((text, pattern))
            # A relative word is never pinned when the body moves directory
            # ANYWHERE (review round 2 m1): ``absolute`` is then the only way
            # to pin, and a relative glob stays opaque at every use site.
            absolute = all(v.text.startswith("/") for v in values)
            if not absolute and self.for_body_moves:
                entries_cwd: str | None = None
            else:
                entries_cwd = st.cwd
            self.for_globs[key] = (entries, entries_cwd, absolute)
            st.env[var] = FOR_GLOB_MARK + key + OPAQUE_MARK
            return
        if any(v.opaque or v.pattern is not None for v in values):
            st.env[var] = (
                CREDENTIAL_MARK if any(CREDENTIAL_MARK in v.text for v in values) else OPAQUE_MARK
            )
            return
        if len(values) > _MAX_FOR_COMBINATIONS:
            # Review R1-B1 (PR #3710): a list too long to enumerate is
            # unknowable, exactly as ``MAX_BRACE_RESULTS`` treats a brace
            # list. Truncating it instead hid ``~`` at position 1101 and
            # ranked ``rm -rf $d`` LOW.
            st.env[var] = (
                CREDENTIAL_MARK if any(CREDENTIAL_MARK in v.text for v in values) else OPAQUE_MARK
            )
            return
        # The body runs once per value; the walker sees it once, so the variable
        # carries EVERY value and ``_add`` fans a target out per value.
        st.env[var] = values[0].text
        self.for_lists[var] = [v.text for v in values]
        self.for_roots[var] = var
        self.for_fan_scope[var] = (
            not self.for_body_moves_outer,
            st.cwd,
            self.subshell_depth,
        )

    def _ln(self, args: list[Expanded]) -> None:
        operands, flags = _operands(args, frozenset({"-t", "--target-directory"}))
        if not (_has_short(flags, "s") or "--symbolic" in flags):
            return
        target_dirs = _cluster_value(args, "t", "--target-directory")
        if target_dirs:
            # ``ln -s -t DIR TARGET...`` creates ``DIR/<basename(TARGET)> -> TARGET``;
            # record the link in ``linked``/``link_targets`` so later commands
            # (e.g. ``mv a DIR/TARGET/file``) resolve through it, without
            # calling ``_create`` (provenance only records plain 2-operand form).
            dest_dir = target_dirs[-1]
            if dest_dir.opaque or OPAQUE_MARK in dest_dir.text:
                return
            dest_text = dest_dir.text
            if dest_text.startswith("~"):
                dest_text, tilde_opaque = _tilde(dest_text, self.state.home)
                if tilde_opaque:
                    return
            dir_abs, _ = _absolute(dest_text, self.state.cwd)
            if dir_abs is None:
                return
            for pointee in operands:
                if pointee.opaque or OPAQUE_MARK in pointee.text or not pointee.text:
                    self.linked.add(dir_abs.rstrip("/") or "/")
                    continue
                base = os.path.basename(pointee.text.rstrip("/"))
                if not base or base in (".", ".."):
                    self.linked.add(dir_abs.rstrip("/") or "/")
                    continue
                link_path = os.path.join(dir_abs, base)
                self.linked.add(link_path.rstrip("/"))
                self._name(link_path)
                if (
                    pointee.pattern is None
                    and not pointee.empty
                    and not _credential_paths_in(pointee, self.state.credential_paths)
                ):
                    key = self._landing(link_path)
                    if key is not None:
                        self._set_link(key, pointee.text)
            return
        if len(operands) < 2:
            return
        for link, pointee in self._loop_links(operands[-1], operands[0]):
            self._ln_one(link, pointee, args, operands, flags)

    def _loop_links(self, link: Expanded, pointee: Expanded) -> list[tuple[Expanded, Expanded]]:
        """Every ``(link, pointee)`` pair a ``for`` body's ``ln -s`` makes, in loop order.

        WHY (cleanup follow-on, item F). The body is walked once, with each
        loop variable bound to its FIRST value, so ``for n in a b; do ln -sfn
        ~/.local-operator ~/w/link-$n; done; rm -f ~/w/link-b/config.yml``
        recorded only ``link-a``: the later ``rm`` through ``link-b`` was an
        ordinary path (LOW) while the kernel deletes the state root's
        ``config.yml``. Each iteration's link is fanned out with the same
        ``_iterations``/``_fan_out`` machinery targets use, so every link is in
        ``linked`` and, when literal, in ``link_targets`` (last iteration wins,
        as in bash).

        Fail closed, never ordinary: past ``_MAX_FOR_COMBINATIONS``, or when
        the pointee names a loop variable the link does not (its value per
        iteration is then not paired), only the first pair is recorded as a
        link and the link's whole DIRECTORY joins ``linked``, so every later
        target under it is opaque (HIGH, or CRITICAL by protected ancestry).
        """
        pairs = [(link, pointee)]
        loop_refs = {r[0] for r in link.refs if r[0] in self.for_lists}
        pointee_refs = {r[0] for r in pointee.refs if r[0] in self.for_lists}
        if not loop_refs and not pointee_refs:
            return pairs
        iterations = self._iterations(link) if loop_refs else None
        if iterations is None or not pointee_refs <= loop_refs:
            if not link.opaque and OPAQUE_MARK not in link.text:
                path, _ = _absolute(link.text, self.state.cwd)
                if path is not None:
                    self.linked.add(os.path.dirname(path.rstrip("/")) or "/")
            return pairs
        pairs.extend((_fan_out(link, v), _fan_out(pointee, v)) for _roots, v in iterations)
        return pairs

    def _ln_one(
        self,
        link: Expanded,
        pointee: Expanded,
        args: list[Expanded],
        operands: list[Expanded],
        flags: list[str],
    ) -> None:
        """One ``ln -s`` link (one loop iteration's, see :meth:`_loop_links`)."""
        # An opaque destination is already tracked via ``_note_opaque_link``
        # (``opaque_linked``); never pass symbolic ``OPAQUE_MARK`` text into
        # filesystem lookups or ``self.linked``/``self.named``.
        if link.opaque or OPAQUE_MARK in link.text:
            return
        path, _ = _absolute(link.text, self.state.cwd)
        if path is not None:
            self.linked.add(path.rstrip("/"))
        # Provenance (q1029 incident, remote node 0.101.44): a session that
        # made ``ln -s <pad> ~/q1029`` could not remove that link later. Only
        # the plain two-operand form names the link itself; ``-t DIR`` or
        # several sources put links INSIDE a directory, and a trailing slash
        # asks ln to place the link inside an existing directory. The ledger
        # re-checks after the call that the link really appeared there
        # (``provenance.commit_creations``), so a dereferenced directory
        # destination records nothing.
        if (
            len(operands) == 2
            and not _cluster_value(args, "t", "--target-directory")
            and not link.text.endswith("/")
        ):
            self._create("symlink", link)
        # AFTER the provenance record, never before: ``_create`` calls
        # ``_name``, which drops any ``link_targets`` entry for the path it
        # names. Run second, it erased the target ``_record_link`` had just
        # stored, so ``ln -sfn <secrets> PAD/l && rm -f PAD/l/../config.yml``
        # lost its re-linked landing and fell from CRITICAL to HIGH
        # (convergence of PR #3811 onto #3793). ``_record_link`` names the
        # path itself before storing, so this order invalidates the stale
        # target and keeps the new one.
        if len(operands) == 2:
            self._record_link(link, pointee, flags)

    def _find(self, args: list[Expanded]) -> None:
        roots: list[Expanded] = []
        i = 0
        while i < len(args) and not (
            args[i].text.startswith("-") or args[i].text in ("(", "!", "\\(")
        ):
            roots.append(args[i])
            i += 1
        rest = args[i:]
        texts = [w.text for w in rest]
        # ``find <tree> -exec chmod u+w {} +`` (review R1-m2) unlocks every
        # file find walks: the same forced removal as ``chmod -R u+w <tree>``.
        for j, t in enumerate(texts):
            if t not in _FIND_EXEC or j + 1 >= len(texts):
                continue
            prog = hostpath.program_name(texts[j + 1])
            if prog not in _UNPROTECT_PROGRAMS:
                continue
            end = next(
                (k for k in range(j + 2, len(texts)) if texts[k] in (";", "\\;", "+")),
                len(texts),
            )
            if _unprotected_operands(prog, rest[j + 2 : end], recursive=True):
                for w in roots or [Expanded(text=".")]:
                    self._add(w, "unprotect", f"find -exec {prog}")
        destructive = "-delete" in texts
        for j, t in enumerate(texts):
            if t in _FIND_EXEC and j + 1 < len(texts):
                prog = hostpath.program_name(texts[j + 1])
                if prog in DELETE_PROGRAMS or prog in _SHELL_C_WORDS:
                    destructive = True
        if not destructive:
            return
        # R6: a selecting predicate before the action narrows what is removed to
        # a subset of descendants; the root is then ranked only for CRITICAL
        # ancestry (a confused predicate under the state root is still refused).
        selected = False
        for j, t in enumerate(texts):
            if t in ("-delete", *_FIND_EXEC):
                break
            if t in _FIND_SELECTING:
                selected = True
            # ``-type f``/``-mindepth`` are NOT selecting (S2-3): they still
            # empty the directory, just as ``rm -rf X/*`` would.
        if not roots:
            roots = [Expanded(text=".")]
        for w in roots:
            self._add(w, "delete", "find", selected=selected)

    def _build_move_relation(
        self,
        src: Expanded,
        dest: Expanded | None,
        *,
        force_dir: bool,
        no_target_dir: bool,
        no_clobber: bool,
        invalid: bool = False,
    ) -> MoveRelation:
        """Compute the per-source landing path and clobber state for ``mv``."""
        st = self.state
        src_opaque = src.opaque or OPAQUE_MARK in src.text or CREDENTIAL_MARK in src.text
        dst_opaque = (
            dest is None or dest.opaque or OPAQUE_MARK in dest.text or CREDENTIAL_MARK in dest.text
        )
        src_is_proven_temp = (
            _is_bounded_temp(src.text, temp=src.temp, opaque=src.opaque, empty=src.empty)
            and _safe_temp_anchor(st) is not None
        ) or _is_scratch_bounded_temp(
            src.text,
            temp=src.temp,
            opaque=src.opaque,
            opaque_contained=src.opaque and src.opaque_contained,
            empty=src.empty,
        )
        src_path = _absolute(src.text, st.cwd)[0] if not src_opaque else None
        dst_path = _absolute(dest.text, st.cwd)[0] if dest is not None and not dst_opaque else None
        if (
            invalid
            or dest is None
            or (src_opaque and not src_is_proven_temp)
            or dst_opaque
            or src.pattern is not None
            or dest.pattern is not None
            or src.empty
            or dest.empty
            or src.vanished
            or dest.vanished
            or ".." in src.text.split("/")
            or ".." in dest.text.split("/")
            or st.cwd_fan
            or st.cwd_later_unknown
            or (
                st.private_cwd
                and (
                    (not src_is_proven_temp and not src.text.startswith("/"))
                    or not dest.text.startswith("/")
                )
            )
        ):
            return MoveRelation(
                source_path=src_path,
                destination_path=dst_path,
                landed_path=None,
                destination_exists=None,
                clobber=None,
                resolved=False,
            )
        src_abs: str | None = None
        if not src_is_proven_temp:
            src_abs, src_unk = _absolute(src.text, st.cwd)
            if src_unk or src_abs is None:
                return MoveRelation(
                    source_path=src_abs,
                    destination_path=dst_path,
                    landed_path=None,
                    destination_exists=None,
                    clobber=None,
                    resolved=False,
                )
        dst_abs, dst_unk = _absolute(dest.text, st.cwd)
        if dst_unk or dst_abs is None:
            return MoveRelation(
                source_path=src_abs,
                destination_path=dst_abs,
                landed_path=None,
                destination_exists=None,
                clobber=None,
                resolved=False,
            )
        dst_stripped = dst_abs.rstrip("/") or "/"
        # Any opaque link created earlier in this command covering ``dst_abs``
        # (or any covering same-command link whose pointee is not known in
        # ``link_targets``) leaves the landed destination unknown -> fail closed.
        for prefix in self.opaque_linked:
            if dst_stripped == prefix or dst_stripped.startswith(prefix.rstrip("/") + "/"):
                return MoveRelation(
                    source_path=src_abs,
                    destination_path=dst_abs,
                    landed_path=None,
                    destination_exists=None,
                    clobber=None,
                    resolved=False,
                )
        covering = [
            ln
            for ln in self.linked
            if dst_stripped == ln or dst_stripped.startswith(ln.rstrip("/") + "/")
        ]
        if any(self._landing(ln) not in self.link_targets for ln in covering):
            return MoveRelation(
                source_path=src_abs,
                destination_path=dst_abs,
                landed_path=None,
                destination_exists=None,
                clobber=None,
                resolved=False,
            )
        # Resolve both ``follow_last=True`` (for directory-mode detection and
        # joining into a symlinked directory) and ``follow_last=False`` (for
        # non-directory destinations whose parent components may traverse
        # pre-existing or same-command symlinks).
        dst_landing_follow = self._landing(dst_abs, follow_last=True)
        dst_landing_parent = self._landing(dst_abs, follow_last=False)
        if dst_landing_follow is None or dst_landing_parent is None:
            return MoveRelation(
                source_path=src_abs,
                destination_path=dst_abs,
                landed_path=None,
                destination_exists=None,
                clobber=None,
                resolved=False,
            )
        try:
            dst_is_dir = bool(
                force_dir
                or (
                    not no_target_dir
                    and (dest.text.endswith("/") or os.path.isdir(dst_landing_follow))
                )
            )
        except OSError:
            return MoveRelation(
                source_path=src_abs,
                destination_path=dst_abs,
                landed_path=None,
                destination_exists=None,
                clobber=None,
                resolved=False,
            )
        if dst_is_dir:
            if src_abs is None:
                return MoveRelation(
                    source_path=None,
                    destination_path=dst_landing_follow,
                    landed_path=None,
                    destination_exists=None,
                    clobber=None,
                    resolved=False,
                    destination_dir_resolved=True,
                )
            base = os.path.basename(src_abs.rstrip("/"))
            if not base or base in (".", ".."):
                return MoveRelation(
                    source_path=src_abs,
                    destination_path=dst_abs,
                    landed_path=None,
                    destination_exists=None,
                    clobber=None,
                    resolved=False,
                )
            landed = os.path.normpath(os.path.join(dst_landing_follow, base))
        else:
            landed = os.path.normpath(dst_landing_parent)
        try:
            dest_exists = os.path.lexists(landed) or landed in self.link_targets
        except OSError:
            return MoveRelation(
                source_path=src_abs,
                destination_path=dst_abs,
                landed_path=landed,
                destination_exists=None,
                clobber=None,
                resolved=False,
            )
        clobber = bool(dest_exists and not no_clobber)
        return MoveRelation(
            source_path=src_abs,
            destination_path=dst_abs,
            landed_path=landed,
            destination_exists=dest_exists,
            clobber=clobber,
            resolved=True,
        )

    def _mv(self, args: list[Expanded], stdin_fed: bool) -> None:
        operands, flags, target_dir, no_clobber, no_target_dir, exchange = _parse_mv_args(
            args, home=self.state.home
        )
        if stdin_fed:
            self._add_stdin("mv")
        dest_word: Expanded | None = None
        dest_is_dir = False
        if target_dir is not None:
            sources = operands
            dest_word = target_dir
            dest_is_dir = True
        else:
            sources = operands[:-1]
            if len(operands) >= 2:
                dest_word = operands[-1]
                # Multiple sources require directory mode even when the
                # destination directory does not yet exist on disk (e.g.
                # ``mkdir new_dir && mv a b new_dir``).
                if len(sources) > 1 and not no_target_dir:
                    dest_is_dir = True
        invalid_mode = exchange or (no_target_dir and (target_dir is not None or len(sources) > 1))
        # Compute MoveRelation before destination link/name updates mutate
        # walker state, so destination_exists reflects check-time disk state.
        relations = [
            self._build_move_relation(
                w,
                dest_word,
                force_dir=dest_is_dir,
                no_target_dir=no_target_dir,
                no_clobber=no_clobber,
                invalid=invalid_mode,
            )
            for w in sources
        ]
        if dest_is_dir:
            if dest_word is not None:
                self._add_into_dir(dest_word, "mv", sources)
        elif dest_word is not None:
            self._add_overwrite_dest(dest_word, "mv", sources, flags)
        for w, relation in zip(sources, relations, strict=True):
            self._add(w, "move", "mv", move_relation=relation)

    def _rsync(self, args: list[Expanded]) -> None:
        operands, flags = _operands(args, _RSYNC_VALUE_FLAGS)
        if not any(f.startswith("--delete") or f == "--remove-source-files" for f in flags):
            return
        if "--remove-source-files" in flags:
            for w in operands[:-1]:
                self._add(w, "move", "rsync")
        if any(f.startswith("--delete") for f in flags) and operands:
            dest = operands[-1]
            if ":" in dest.text.split("/", 1)[0]:
                return  # remote destination: not this machine's paths
            self._add(dest, "clean", "rsync")

    def _git(self, args: list[Expanded], *, pin_cwd: bool) -> None:
        cwd_override: Expanded | None = None
        # The parser models a single -C, not chained options or a separate
        # fan of Git bases that might move with an absolute destination.
        while args and args[0].text.startswith("-"):
            if args[0].text == "-C" and len(args) > 1:
                pin_cwd = pin_cwd and cwd_override is None
                cwd_override = args[1]
                args = args[2:]
                continue
            pin_cwd = False
            args = args[1:]
        if args and args[0].text in ("worktree", "clone"):
            self._git_tree(args, cwd_override, pin_cwd=pin_cwd)
            return
        if not args or args[0].text != "clean":
            return
        _operands_, flags = _operands(args[1:])
        if _has_short(flags, "n") or "--dry-run" in flags:
            return
        if not (_has_short(flags, "xXd")):
            return
        root = cwd_override or Expanded(text=".")
        self._add(root, "clean", "git clean")

    def _touch(self, name: str, args: list[Expanded]) -> set[int]:
        """Record a known writer's destinations as ``write`` touches.

        Returns the ids of words that are POSITIVELY identified sources of a
        fully modelled copy (``cp``/``rsync``/``zip``/``tar -c`` with its
        destination also identified): the only non-read-only words the
        backstop below may skip.
        """
        st = self.state
        surface = _write_surface(name, args, st.home)
        if name in ("ln", "gln"):
            self._link_targets(args)
        if name in ("cp", "gcp") and _has_flag(args, _CP_FLAGS, "l", ("--link",)):
            # ``cp -l``/``--link``/``-al`` makes a HARDLINK, exactly like ``ln
            # SRC DST``: the source inode gains a second, agent-writable name,
            # so the source is touched the way ``_link_targets`` touches an
            # ``ln`` source (PR #4383 review S-11). The responder policy handed
            # to it ranks CRITICAL in classify; other evidence keeps the
            # ask-liftable HIGH of a path handed to a program.
            for w in _copy_sources(args, _CP_FLAGS):
                if w.text and not w.vanished:
                    self.result.touched.append(_target(w, "touch", name, st))
        if name == "git":
            # A tree-writing subcommand rewrites its whole work tree, which
            # ``_git_writes`` names only through ``-C``/``--work-tree`` and as a
            # plain write; the S-12 rule needs it as a bulk landing, cwd included.
            for w in _git_work_trees(args):
                if w.text and not w.vanished:
                    tree = _target(w, "bulk", name, st)
                    tree.bulk = True
                    self.result.touched.append(tree)
        if surface is None:
            return set()
        dests, fully = surface
        bulk, bulk_names = _bulk_landing(name, args, dests, st.cwd)
        for w in dests:
            if w.text and not w.vanished:
                write = _target(w, "write", name, st)
                write.bulk, write.bulk_names = bulk, bulk_names
                self.result.touched.append(write)
                if name == "curl" and not w.text.startswith("/dev/"):
                    # PR #4116 Q1: ``curl -o F`` truncates F exactly like
                    # ``> F``, but as a touch alone only session-state paths
                    # ranked, so ``-o <state>/config.yml`` was LOW while
                    # ``printf > config.yml`` was CRITICAL. Rank it as the
                    # same overwrite target a redirection records (``/dev/``
                    # skipped there too), with no per-path special case.
                    self._add(w, "overwrite", name)
        if (
            fully
            and dests
            and name in _COPY_FAMILY
            and (name not in ("tar", "gtar", "bsdtar") or _tar_mode(args) == "create")
        ):
            dest_ids = {id(w) for w in dests}
            return {id(w) for w in args if id(w) not in dest_ids}
        return set()

    def _link_targets(self, args: list[Expanded]) -> None:
        """A link's TARGET, resolved where the link will live, is a touch.

        WHY (review round 7). A glob is expanded at check time to catch a
        symlink into session state — but a link made in the SAME command
        does not exist yet. ``ln -s ../../<child> $P/m && sed -i … $P/m*/…``
        would then pass, so a link pointing into ``sessions/``/``guardrails/``
        ranks HIGH on its own.
        """
        st = self.state
        operands, dest, additive, no_target_dir = _parse_ln_args(args)
        if dest:
            sources = operands
            link_word = next(
                (d for d in reversed(dest) if d.opaque or OPAQUE_MARK in d.text), dest[-1]
            )
        elif len(operands) >= 2:
            sources, link_word = operands[:-1], operands[-1]
        else:
            sources, link_word = operands, Expanded(text=".")
            if len(operands) == 1 and not additive:
                base_name = os.path.basename(operands[0].text.rstrip("/")) or "."
                if OPAQUE_MARK in base_name:
                    self._add(
                        Expanded(text=base_name, empty=operands[0].empty, opaque=True),
                        "overwrite",
                        "ln",
                    )
        if link_word.opaque or OPAQUE_MARK in link_word.text:
            # Never pass symbolic ``OPAQUE_MARK`` text to filesystem lookups or
            # emit a literal ``Target`` with embedded NUL. Preserve absolute
            # pointees, NUL-free lexical cancellations (under both link-name and
            # existing-directory destination interpretations), and an opaque
            # ``_target`` for remaining symbolic/climbing paths; any argv not
            # positively known additive ranks as an overwrite.
            if not additive:
                self._add(link_word, "overwrite", "ln")
            link_text = _masked_credential_text(link_word, st.credential_paths)
            link_lex = _joined(link_text, st.cwd)
            for w in sources:
                if not w.text or w.opaque or OPAQUE_MARK in w.text:
                    continue
                if w.text.startswith("/"):
                    self.result.touched.append(
                        Target(path=os.path.normpath(w.text), op="touch", program="ln")
                    )
                    continue
                if link_lex is None:
                    continue
                bases = [link_lex] if dest else [os.path.dirname(link_lex)]
                if not dest and not no_target_dir:
                    bases.append(link_lex)
                seen_norms: set[str] = set()
                need_opaque = ".." in w.text.split("/")
                sym_raw: str | None = None
                for base_lex in bases:
                    raw = os.path.join(base_lex, w.text)
                    norm = os.path.normpath(raw)
                    if OPAQUE_MARK not in norm:
                        if norm not in seen_norms:
                            seen_norms.add(norm)
                            self.result.touched.append(Target(path=norm, op="touch", program="ln"))
                    else:
                        need_opaque = True
                        if sym_raw is None:
                            sym_raw = raw
                if OPAQUE_MARK in link_lex and ".." in w.text.split("/"):
                    parts = os.path.normpath(w.text).split("/")
                    idx = next((k for k, p in enumerate(parts) if p != ".."), len(parts))
                    if idx > 0:
                        # An opaque component can hold multiple segments (e.g.
                        # ``p="a/b"``), so a leading ``..`` climb can exit
                        # ``prefix`` at any height ``0..min(idx, depth)`` —
                        # including a pure ``../..`` climb with empty tail.
                        prefix = link_lex[: link_lex.index(OPAQUE_MARK)]
                        prefix = prefix[: prefix.rfind("/") + 1] if "/" in prefix else ""
                        if prefix:
                            for up in range(min(idx, prefix.count("/")) + 1):
                                cand = os.path.normpath(
                                    os.path.join(prefix, *([".."] * up), *parts[idx:])
                                )
                                if OPAQUE_MARK not in cand and cand not in seen_norms:
                                    seen_norms.add(cand)
                                    self.result.touched.append(
                                        Target(path=cand, op="touch", program="ln")
                                    )
                if need_opaque:
                    sym = sym_raw if sym_raw is not None else os.path.join(link_lex, w.text)
                    opaque_word = Expanded(
                        text=sym, opaque=True, opaque_contained=False, empty=link_word.empty
                    )
                    self.result.touched.append(_target(opaque_word, "touch", "ln", st))
            return
        link_abs, _ = _absolute(link_word.text, st.cwd)
        if link_abs is None:
            return
        base = link_abs if (dest or os.path.isdir(link_abs)) else os.path.dirname(link_abs)
        for w in sources:
            if not w.text or w.opaque or OPAQUE_MARK in w.text:
                continue
            raw = w.text if w.text.startswith("/") else os.path.join(base, w.text)
            self.result.touched.append(Target(path=os.path.normpath(raw), op="touch", program="ln"))

    def _own_pad_redirects_safe(
        self,
        redirects: Sequence[tuple[str, Target]],
        redirect_targets: Sequence[Target],
        flags: set[str],
    ) -> bool:
        """May a provably read-only ``python -I/-P -c`` redirect its own stdout
        into this session's own scratchpad?

        WHY (2026-12-10 handoff incident): a manager reading and hashing a
        descendant's scratchpad artifacts and writing the manifest ONLY to its
        own ``$LOCAL_OPERATOR_SCRATCHPAD`` via stdout redirection is safe when
        the interpreter runs in isolated/safe-path mode (``-I`` or ``-P``, so
        ``cwd`` is never on ``sys.path``), every redirect stays physically
        inside this session's own non-symlink ``sessions/<id>/scratchpad``, and
        no redirect writes a Python importable suffix (``.py``/``.pth``/...).
        The redirect target itself is still ranked independently by
        ``classify_targets``; any redirect outside own pad or fanned across a
        loop fails closed here (review R2-MAJOR-1).
        """
        if not redirects and not redirect_targets:
            return True
        if not (flags & {"-I", "-P"}):
            return False
        # Loop fan-out (``for f in ...; do python3 -I -c ... > "$f"; done``)
        # appends multiple targets to ``self.result.targets`` for one segment
        # redirect; non-``>``/``>|``/``>>`` redirects emit zero targets. Either
        # mismatch fails closed before per-target checks run.
        if len(redirect_targets) != len(redirects):
            return False
        pad = self.verified_scratchpad
        if not pad or "\x00" in pad or not os.path.isabs(pad):
            return False
        pad_norm = os.path.normpath(pad)
        if (
            os.path.basename(pad_norm) != "scratchpad"
            or os.path.basename(os.path.dirname(os.path.dirname(pad_norm))) != "sessions"
            or os.path.islink(pad_norm)
            or not os.path.isdir(pad_norm)
        ):
            return False
        try:
            pad_real = os.path.realpath(pad_norm)
        except (OSError, ValueError):
            return False
        pad_prefix = pad_norm.rstrip("/") + "/"
        real_prefix = pad_real.rstrip("/") + "/"

        def _target_in_own_pad(target: Target) -> bool:
            path = target.path
            if (
                not path
                or target.opaque
                or target.pattern is not None
                or target.climbs
                or target.dotdot
                or target.unknown_cwd
                or target.credential_derived
                or "\x00" in path
                or "\x00" in (target.raw_path or "")
            ):
                return False
            norm = os.path.normpath(path)
            if not norm.startswith(pad_prefix):
                return False
            if os.path.islink(norm):
                return False
            try:
                real = os.path.realpath(norm)
            except (OSError, ValueError):
                return False
            if not real.startswith(real_prefix):
                return False
            for leaf in (os.path.basename(norm), os.path.basename(real)):
                if leaf.casefold().endswith(_PY_SHADOW_SUFFIXES):
                    return False
            return True

        for op, target in redirects:
            if op not in (">", ">|", ">>"):
                return False
            if not _target_in_own_pad(target):
                return False
        for target in redirect_targets:
            if not _target_in_own_pad(target):
                return False
        return True

    def _inline_read_only(
        self,
        name: str,
        words: list[Expanded],
        assigns: list[str],
        *,
        prior_targets: int | None = None,
        prior_named: bool | None = None,
        prior_writes: bool | None = None,
        segment_redirects: Sequence[tuple[str, Target]] = (),
        segment_redirect_targets: Sequence[Target] = (),
    ) -> bool:
        """Is this exactly ``python[3] [safe flags] -c CODE [argv…]`` with CODE
        proven read-only (:func:`python_code_read_only`)?

        Fail closed on everything the proof cannot see: a wrapper or inline
        assignment in front (``env``, ``PYTHONPATH=…``), start-up environment
        that imports other code, an opaque or substituted CODE word, an
        unknown cwd or one holding importable modules that would shadow the
        stdlib, and any earlier non-read-only program or write in the same
        command (it may plant such a module before python starts). Trailing
        argv words are inert: CODE cannot reach ``sys.argv`` without ``sys``.
        """
        st = self.state
        if not words or not _INTERPRETER_RE.fullmatch(name) or name.startswith("node"):
            return False
        # Every refusal below names its gap (field case, node2 lane, guard
        # 0.106.6): an unexplained refusal left the judge without the one fact
        # that sent the read to it. Fixed phrases only, never command text
        # (the judge reads the gap as proved fact; see ``_gap_name``).
        # Pin the interpreter (review r1 M2): ``./python3``, ``/abs/python3``
        # or a ``PATH`` this command rewrote can run a planted executable
        # named ``python3`` that ignores CODE. Only a bare word looked up on
        # the INHERITED ``PATH`` is the interpreter the proof is about.
        if words[0].text != name or "/" in words[0].text or words[0].opaque or assigns:
            self.read_only_gap = "the interpreter is wrapped, assigned to or not a bare name"
            return False
        if st.env.get("PATH") != self.inherited_path:
            self.read_only_gap = "the command changed PATH, so python3 may be another program"
            return False
        has_prior_targets = (
            bool(self.result.targets) if prior_targets is None else prior_targets > 0
        )
        has_prior_named = bool(self.named) if prior_named is None else prior_named
        if self.programs_run or has_prior_named or self.linked or has_prior_targets:
            self.read_only_gap = "an earlier program in the command may plant what python imports"
            return False
        has_prior_writes = (
            any(t.op != "touch" for t in self.result.touched)
            if prior_writes is None
            else prior_writes
        )
        if has_prior_writes or self.result.created:
            self.read_only_gap = "an earlier write in the command may plant what python imports"
            return False
        rest = words[1:]
        flags: set[str] = set()
        while rest and rest[0].text in _PY_SAFE_FLAGS:
            flags.add(rest[0].text)
            rest = rest[1:]
        if len(rest) < 2 or rest[0].text != "-c":
            self.read_only_gap = "an interpreter option outside the safe set precedes -c"
            return False
        # Under ``-I`` or ``-E``, CPython ignores ``PYTHONPYCACHEPREFIX``
        # (verified on 3.12 and 3.14: ``sys.pycache_prefix is None``). Desktop
        # ``local-operator-ui`` exports ``PYTHONPYCACHEPREFIX`` in every session
        # (``bytecode.py``), so permitting it under ``-I``/``-E`` lets isolated
        # read-only handoffs run there while keeping all other start-up vars
        # (including macOS ``PYTHONEXECUTABLE``) blocked (review R2-BLOCKER-2).
        ignored_startup = {"PYTHONPYCACHEPREFIX"} if (flags & {"-I", "-E"}) else set()
        startup = [k for k in _PY_STARTUP_ENV if k not in ignored_startup and st.env.get(k)]
        if startup:
            self.read_only_gap = f"start-up variable {startup[0]} is set"
            return False
        if not self._own_pad_redirects_safe(segment_redirects, segment_redirect_targets, flags):
            self.read_only_gap = (
                "the command redirects outside this session's scratchpad or without -I/-P"
            )
            return False
        # ``-I``/``-P`` keep the cwd off ``sys.path`` (an interpreter too old
        # for ``-P`` exits on the unknown option, running nothing), so nothing
        # there can shadow an import and the cwd need not be read at all.
        if not flags & {"-I", "-P"}:
            if st.cwd is None:
                self.read_only_gap = "the cwd is unknown"
                return False
            shadow = _cwd_shadowing_entry(st.cwd)
            if shadow is not None:
                self.read_only_gap = shadow
                return False
        code = rest[1]
        if code.opaque or code.pattern is not None or code.substitutions:
            self.read_only_gap = "the code is substituted or not literal"
            return False
        if OPAQUE_MARK in code.text or TEMP_MARK in code.text:
            self.read_only_gap = "the code is substituted or not literal"
            return False
        if python_code_read_only(code.text):
            return True
        node = _py_unsupported_node(code.text)
        self.read_only_gap = (
            f"unsupported syntax {node}"
            if node
            else "the code calls or binds outside the allow-list"
        )
        return False

    def _backstop(
        self,
        name: str,
        args: list[Expanded],
        assigns: list[str],
        exempt: set[int],
        executes: bool = False,
        prefix: int = 0,
        *,
        prior_targets: int | None = None,
        prior_named: bool | None = None,
        prior_writes: bool | None = None,
        segment_redirects: Sequence[tuple[str, Target]] = (),
        segment_redirect_targets: Sequence[Target] = (),
    ) -> None:
        """THE INVARIANT (review R5): a non-read-only call that MENTIONS
        protected state ranks at least HIGH.

        WHY A BACKSTOP. The writer table above is best-effort: five review
        waves each found a parser gap (a cluster, a dashless key, a glued
        value, a script-embedded ``w``) that turned a write into LOW. This
        pass does not parse programs at all. It marks, as a ``touch`` (HIGH
        in ``classify``), every path-looking SUBSTRING of every argument and
        inline assignment — so a path inside a quoted script (``1w <p>``,
        ``--pager=tee <p>``) or a glued value still counts — plus the
        effective cwd. ``classify._touch_reason`` keeps only those under
        ``<state>/sessions/`` (outside this session's scratchpad) or
        ``<state>/guardrails/``. Exempt: a strictly read-only program (never
        reaches here) and the identified sources of a fully modelled copy.
        A misparse can therefore cost a judge call, never a LOW.
        """
        st = self.state
        script = _interpreter_script(name, args, st.cwd)
        self.read_only_gap = None
        read_only_code = self._inline_read_only(
            name,
            args,
            assigns,
            prior_targets=prior_targets,
            prior_named=prior_named,
            prior_writes=prior_writes,
            segment_redirects=segment_redirects,
            segment_redirect_targets=segment_redirect_targets,
        )
        # ``args[prefix]`` is the interpreter word: ``args`` is the UNPEELED
        # argv, so without the slice a wrapper (``env python3 -c …``) hides
        # the ``-c`` and the write earns lineage credit (review m1).
        unproven_code = not read_only_code and _python_inline_code(name, args[prefix:])
        if unproven_code:
            from local_operator.guardrails.removals import CANDIDATES, python_removals

            if CANDIDATES.get() is not None:
                rest = args[prefix + 1 :]
                while rest and not rest[0].opaque and rest[0].text in _PY_SAFE_FLAGS:
                    rest = rest[1:]
                if (
                    len(rest) >= 2
                    and rest[0].text == "-c"
                    and not (
                        rest[0].opaque or rest[1].opaque or rest[1].pattern or rest[1].substitutions
                    )
                ):
                    self.result.python_removals.extend(python_removals(rest[1].text, st.cwd))
        self.programs_run += 1
        outputs = _output_word_ids(args)
        words = [w for w in args if id(w) not in exempt]
        # ``prefix``: how many leading words are wrappers (``env -u X A=…``)
        # before the program, so an ``A=…`` among them is an assignment, as
        # is a shell inline one. Recorded on the Target (``assigned``) so the
        # judge is told the path only arrives as an environment value.
        lead = {id(w) for w in args[:prefix]}
        texts = [
            (
                w.text,
                id(w) in outputs,
                (m.group(1) if id(w) in lead and (m := _ASSIGN_RE.match(w.text)) else None),
            )
            for w in words
        ] + [(a.split("=", 1)[1], False, a.split("=", 1)[0]) for a in assigns if "=" in a]
        for text, as_output, assigned in texts:
            for raw in _mentions(text):
                if OPAQUE_MARK in raw or TEMP_MARK in raw:
                    # An opaque prefix like ``$T/$UP$HOME/.local-operator/...``
                    # can pull a trailing literal absolute path behind a leading
                    # ``/`` before ``OPAQUE_MARK``. Recover only a non-credential
                    # literal suffix strictly after the last opaque marker (S-2)
                    # without exposing any preceding credential path.
                    suffix = raw.rsplit(OPAQUE_MARK, 1)[-1]
                    if (
                        not suffix.startswith("/")
                        or TEMP_MARK in suffix
                        or any(cred in suffix for cred in st.credential_paths)
                    ):
                        continue
                    raw = suffix
                path = _mention_path(raw, st.home, st.cwd)
                if path is None:
                    continue
                if _GLOB_CHARS.search(path):
                    # ``sess*``, ``s[e]ssions``, ``se?sions``: compared as a
                    # PATTERN in classify, never as a literal prefix (R6-MAJOR-2).
                    self.result.touched.append(
                        Target(
                            path=_literal_prefix(path),
                            op="touch",
                            program=name or "a program",
                            pattern=path,
                        )
                    )
                else:
                    self.result.touched.append(
                        Target(
                            path=path,
                            op="touch",
                            program=name or "a program",
                            script=script,
                            read_only_code=read_only_code and not as_output,
                            unproven_code=unproven_code,
                            proof_gap=self.read_only_gap if unproven_code else None,
                            as_output=as_output,
                            executes=executes,
                            assigned=assigned,
                        )
                    )
            if st.cwd is None:
                for part in re.split(r"[\s/'\"=]+", text):
                    if part and _names_evidence(part):
                        self.result.blind.append(part)
        for w in words:
            if w.opaque:
                self.result.touched.append(_target(w, "touch", name, st))
        if st.cwd and not st.private_cwd:
            self.result.touched.append(Target(path=st.cwd, op="touch", program=name))

    # -- creation (provenance ledger) ------------------------------------------
    def _literal_dir(self, exp: Expanded, base: str | None = None) -> str | None:
        """The absolute path a LITERAL word names, or ``None`` if not literal."""
        if exp.opaque or exp.pattern is not None or exp.empty or not exp.text:
            return None
        if self.state.private_cwd and not exp.text.startswith("/"):
            return None
        path, _unknown = _absolute(exp.text, base if base is not None else self.state.cwd)
        return path

    def _create(
        self,
        kind: str,
        exp: Expanded,
        base: str | None = None,
        *,
        name_of: Callable[[Expanded], Expanded | None] | None = None,
        cwd_fan: bool = False,
        pin_worktree_cwd: bool = False,
        worktree_override: Expanded | None = None,
    ) -> None:
        """Record a creation candidate for ``exp`` and every ``for`` value it takes.

        A creation inside a loop makes one directory per loop value, so it
        records one candidate per value, exactly as ``_add`` fans a delete
        target out. Recording only the first value (session 3ef6295a5545:
        ``for n in a b; do git worktree add .worktrees/i18n-$n; done`` got a
        ledger row for ``i18n-a`` alone) sent the creator's own later removal
        of ``i18n-b`` to the judge, which refused it. Over-listing is safe:
        ``provenance.commit_creations`` records only paths absent before the
        call and present as directories after it. An unenumerable loop
        (``_iterations`` is ``None``) records nothing at all — fail-closed, an
        unrecorded directory is merely judged rather than trusted. ``name_of``
        derives the created word from each fanned-out word (clone's URL to
        default directory name); ``None`` from it skips that value.

        ``cwd_fan`` (PR #3964): the base is the walk's cwd (not ``git -C``),
        so a RELATIVE word also lands under every later outer-loop iteration's
        cwd in ``state.cwd_fan`` (see ``_cwd_fan_for``); those paths are
        recorded too. For worktrees with a varying operand, pair only a
        proven shared loop binding, never the positions of two separate fans.
        """
        iterations = self._iterations(exp)
        if iterations is None:
            return
        moving = kind == "worktree" and bool(self.state.cwd_fan or self.state.cwd_later_unknown)
        loop = self.state.cwd_loop
        if worktree_override is not None:
            # A relative -C inherits a varying shell cwd. As with a varying
            # -C word itself, we have no verified fan of the Git bases.
            moving = (moving and not worktree_override.text.startswith("/")) or any(
                ref[0] in self.for_lists for ref in worktree_override.refs
            )
            pin_worktree_cwd = pin_worktree_cwd and not moving
            loop = None
        if (
            moving
            and iterations
            and (
                loop is None
                or self.for_lists.get(loop.variable) is not loop.binding
                or iterations[0][1].keys() != {loop.variable}
            )
        ):
            # Different loops (even equally long ones), an unknown later cd
            # or a rebound variable do not establish a common iteration.
            loop = None
            pin_worktree_cwd = False
        for _roots, values in [((), {}), *iterations]:
            word = _fan_out(exp, values) if values else exp
            named = name_of(word) if name_of is not None else word
            if named is None:
                continue
            here = base
            if moving and values:
                here = _logical(_fan_out(loop.word, values).text, loop.previous) if loop else None
                # Keep the old conservative first-base *write* for ranking,
                # not as a creation: even an unpinned relative guess could
                # claim a concurrent add in the ledger. Absolute operands
                # name their own path, but need a known cwd for history.
                if here != base and not named.text.startswith("/"):
                    prior = self._literal_dir(named, base)
                    if prior is not None:
                        self.result.touched.append(Target(path=prior, op="write", program=kind))
                        self._name(prior)
                    if here is None:
                        continue
            path = self._literal_dir(named, here)
            if path is not None:
                self.result.created.append(
                    Creation(kind=kind, path=path, worktree_cwd=here if pin_worktree_cwd else None)
                )
                self._name(path)
        if not cwd_fan or (exp.refs and any(r[0] in self.for_lists for r in exp.refs)):
            return
        named = name_of(exp) if name_of is not None else exp
        if named is None or named.text.startswith(("/", "~")):
            return
        first = self._literal_dir(named, base)
        if first is None:
            return
        for cwd in self.state.cwd_fan:
            other = self._literal_dir(named, cwd)
            if other is not None and other != first:
                self.result.created.append(
                    Creation(kind=kind, path=other, worktree_cwd=cwd if pin_worktree_cwd else None)
                )
                self._name(other)

    def _mkdir(self, args: list[Expanded]) -> None:
        operands, _flags = _operands(args, _MKDIR_VALUE_FLAGS)
        for w in operands:
            self._create("mkdir", w, cwd_fan=True)

    def _mktemp(self, args: list[Expanded]) -> None:
        operands, flags = _operands(args, _MKTEMP_VALUE_FLAGS)
        if not (_has_short(flags, "d") or "--directory" in flags):
            return
        if _has_short(flags, "tu") or "--dry-run" in flags or len(operands) != 1:
            # No template (a random name under $TMPDIR, already LOW) or a form
            # whose placement this parser does not model: record nothing.
            return
        template = operands[0]
        base = self.state.cwd
        for i, w in enumerate(args):
            t = w.text
            if t == "-p" and i + 1 < len(args):
                base = self._literal_dir(args[i + 1]) or None
            elif t.startswith("--tmpdir="):
                base = self._literal_dir(Expanded(text=t.split("=", 1)[1])) or None
        path = self._literal_dir(template, base)
        if path is None or "XXX" not in os.path.basename(path):
            return
        name = os.path.basename(path)
        stem = name.rstrip("X")
        pattern = _glob_escape(stem) + "?" * (len(name) - len(stem))
        self.result.created.append(
            Creation(kind="mktemp", parent=os.path.dirname(path), pattern=pattern)
        )

    def _git_tree(
        self, args: list[Expanded], cwd_override: Expanded | None, *, pin_cwd: bool
    ) -> None:
        base = self.state.cwd
        if cwd_override is not None:
            base = self._literal_dir(cwd_override)
            if base is None and not (
                len(args) >= 2 and args[0].text == "worktree" and args[1].text in ("add", "remove")
            ):
                return
        if args[0].text == "clone":
            operands, _ = _operands(args[1:], _GIT_CLONE_VALUE_FLAGS)
            if not operands:
                return
            if len(operands) >= 2:
                self._create("clone", operands[1], base, cwd_fan=cwd_override is None)
                return
            url = operands[0]
            if url.opaque or url.pattern is not None:
                return

            def default_name(word: Expanded) -> Expanded | None:
                # git's own default: the URL's last component minus ``.git``.
                name = re.split(r"[/:]", word.text.rstrip("/"))[-1]
                name = name[:-4] if name.endswith(".git") else name
                return Expanded(text=name) if name and name not in (".", "..") else None

            self._create("clone", url, base, name_of=default_name, cwd_fan=cwd_override is None)
            return
        if len(args) < 2:
            return
        sub = args[1].text
        if sub == "add":
            operands, forced = _parse_git_worktree_add_args(args[2:])
            if operands:
                if base is not None:
                    self._create(
                        "worktree",
                        operands[0],
                        base,
                        cwd_fan=cwd_override is None,
                        pin_worktree_cwd=pin_cwd,
                        worktree_override=cwd_override,
                    )
                if forced and (base is None or operands[0].opaque):
                    saved = self.state.cwd
                    self.state.cwd = base
                    try:
                        self._add(operands[0], "overwrite", "git worktree add")
                    finally:
                        self.state.cwd = saved
                    if base is None and cwd_override is not None:
                        self._add(cwd_override, "overwrite", "git worktree add")
        elif sub == "remove":
            operands, flags = _operands(args[2:])
            # git's parse-options accepts any unique prefix of a long option,
            # and ``--force`` is ``worktree remove``'s only ``--f…`` option, so
            # ``--f`` .. ``--forc`` force too (review R1-m2, PR #3964; measured
            # with git 2.55: ``git worktree remove --f`` of an untracked-dirty
            # tree, rc 0, tree gone). Kin admission keys on ``forced``.
            forced = _has_short(flags, "f") or any(_is_force_abbrev(f) for f in flags)
            for w in operands:
                saved = self.state.cwd
                self.state.cwd = base
                try:
                    before = len(self.result.targets)
                    self._add(w, "delete", "git worktree remove")
                    for target in self.result.targets[before:]:
                        target.worktree_remove = True
                        target.worktree_cwd = base
                        target.forced = forced
                        target.force_count = sum(
                            1 if _is_force_abbrev(f) else f[1:].count("f")
                            for f in flags
                            if f.startswith("-")
                        )
                finally:
                    self.state.cwd = saved

    # -- recording ---------------------------------------------------------------
    def _add(
        self,
        exp: Expanded,
        op: str,
        program: str,
        *,
        selected: bool = False,
        move_relation: MoveRelation | None = None,
    ) -> None:
        if exp.vanished and not exp.empty:
            return
        pinned = (
            self._for_glob_words(exp) if op in ("delete", "move", "overwrite", "append") else None
        )
        if pinned is not None:
            # ``$f`` (or ``$f/<clean-suffix>``) from ``for f in <glob>``: one
            # target per list word, each the glob (or literal) bash iterates —
            # never collapsing onto an opaque cwd/$HOME. Downstream ranking
            # still checks CRITICAL globs, _reached_worktrees and cache rules
            # on every expanded target.
            for word in pinned:
                self._add(word, op, program, selected=selected)
            return
        target = _target(exp, op, program, self.state)
        target.selected = selected
        target.move_relation = move_relation
        self._unpin_relinked(target, exp.text)
        self._through_new_link(target)
        self.result.targets.append(target)
        # R6: a literal ``for`` list binds its variable to each value in turn.
        # Only the spans the word's own ``$VAR`` references filled are
        # rewritten (``Expanded.refs``); a target that never names the loop
        # variable is recorded once, as written.
        iterations = self._iterations(exp)
        if iterations is None:
            # Too many combinations to enumerate: the word is unknowable,
            # never truncated (review R1-B1).
            target.opaque = True
            target.opaque_contained = False
            if target.move_relation is not None:
                target.move_relation = MoveRelation(
                    source_path=target.move_relation.source_path,
                    destination_path=target.move_relation.destination_path,
                    landed_path=None,
                    destination_exists=None,
                    clobber=None,
                    resolved=False,
                )
            return
        if iterations and target.move_relation is not None:
            # Fanned loop iterations have per-iteration sources/landings; do not
            # carry iteration-1's resolved non-clobbering relation across them.
            target.move_relation = MoveRelation(
                source_path=target.move_relation.source_path,
                destination_path=target.move_relation.destination_path,
                landed_path=None,
                destination_exists=None,
                clobber=None,
                resolved=False,
            )
        for _roots, values in iterations:
            fanned = _fan_out(exp, values)
            extra = _target(fanned, op, program, self.state)
            extra.selected = selected
            self._unpin_relinked(extra, fanned.text)
            # Each iteration's target can pass through a link this command
            # made (item F): the S7 test applies per fanned target, not only
            # to the first iteration's.
            self._through_new_link(extra)
            self.result.targets.append(extra)
        self._add_at_fanned_cwds(exp, op, program, selected, iterations)
        self._add_at_unknown_later_cwd(exp, op, program, selected, iterations)

    def _add_at_unknown_later_cwd(
        self,
        exp: Expanded,
        op: str,
        program: str,
        selected: bool,
        iterations: list[tuple[tuple[str, ...], dict[str, str]]],
    ) -> None:
        """Add an unresolved target for a relative word whose later loop
        iterations run in a cwd this walk cannot name (``cwd_later_unknown``).

        The word was already ranked at iteration 1's known cwd, so a certain
        CRITICAL there stays CRITICAL; this extra target makes the rest at
        least HIGH (review R1-M1, PR #3964).
        """
        st = self.state
        if not st.cwd_later_unknown or exp.opaque:
            return
        spellings = [exp.text] + [_fan_out(exp, values).text for _roots, values in iterations]
        if all(text.startswith(("/", "~")) for text in spellings):
            return
        saved = st.cwd
        try:
            st.cwd = None
            extra = _target(exp, op, program, st)
        finally:
            st.cwd = saved
        extra.selected = selected
        self.result.targets.append(extra)

    def _add_at_fanned_cwds(
        self,
        exp: Expanded,
        op: str,
        program: str,
        selected: bool,
        iterations: list[tuple[tuple[str, ...], dict[str, str]]],
    ) -> None:
        """Rank a RELATIVE word again at every later loop iteration's cwd.

        ``for r in a b; do (cd $r; rm -rf x); done`` deletes ``a/x`` AND
        ``b/x``; the walk sees the body once, at ``a`` (``_cwd_fan_for``).
        Every word spelling (the word and its own loop fan-out) is ranked at
        every fanned cwd — a superset of what bash runs, which can only
        raise the verdict.
        """
        st = self.state
        if not st.cwd_fan or exp.text.startswith(("/", "~")) or exp.opaque:
            return
        words = [exp] + [_fan_out(exp, values) for _roots, values in iterations]
        saved = st.cwd
        try:
            for cwd in st.cwd_fan:
                st.cwd = cwd
                for word in words:
                    extra = _target(word, op, program, st)
                    extra.selected = selected
                    self._unpin_relinked(extra, word.text)
                    self.result.targets.append(extra)
        finally:
            st.cwd = saved

    def _through_new_link(self, target: Target) -> None:
        """S7: a target at or under a symlink an earlier part of THIS command made.

        Its pointee is decided at run time, so the target is opaque — unless
        every such link was made from a LITERAL target this command recorded
        (``link_targets``) and the target lies strictly UNDER it: then the
        kernel's landing is known and is ranked alongside the lexical path
        (``Target.landings``; the worse reading wins), which is what lets
        ``ln -sfn ~/.local-operator L; rm -f L/config.yml`` rank CRITICAL
        instead of a generic opaque HIGH (item F). The link entry itself
        (``rm -rf L/``) keeps the opaque reading: whether that follows the
        link is platform behaviour, not something the landing walk models.
        """
        if target.path is None:
            return
        stripped = target.path.rstrip("/") or "/"
        for prefix in self.opaque_linked:
            under = stripped.startswith(prefix.rstrip("/") + "/")
            if under or (target.opaque and stripped == prefix):
                # QA Q1, PR #4147: ``ln -s ~ "<pad>/$(date +%s)"; rm -rf
                # "<pad>/$(date +%s)"/*`` — an opaque name here may be the
                # entry just linked or moved in, and any deeper path may pass
                # through it. No containment exemption: opaque, judge-ranked.
                target.opaque = True
                target.opaque_contained = False
                return
        covering = [
            ln for ln in self.linked if stripped == ln or stripped.startswith(ln.rstrip("/") + "/")
        ]
        if not covering:
            return
        known = (
            target.raw_path is not None
            and not target.landings
            and all(stripped != ln and self._landing(ln) in self.link_targets for ln in covering)
        )
        landing = self._landing(target.raw_path) if known and target.raw_path else None
        if landing is not None and landing != stripped:
            target.landings = (landing,)
            return
        target.opaque = True
        target.opaque_contained = False

    def _unpin_relinked(self, target: Target, text: str) -> None:
        """Mark ``target`` unpinned when a component before one of its ``..``
        was named earlier in this command, then remember ``target`` itself.

        WHY. ``physical_path`` resolves ``..`` against the filesystem as it is
        at CHECK time, but the command runs its parts in order: in
        ``ln -sfn ~/.local-operator/secrets <pad>/lnk && rm -f <pad>/lnk/../config.yml``
        the ``rm`` follows the NEW link, so the kernel deletes the state root's
        ``config.yml`` while the check-time lookup (``lnk`` -> ``<pad>/build``)
        reads ``<pad>/config.yml`` — LOW (review R1-1, PR #3811). The same goes
        for a path an earlier part deleted (and so may recreate), moved or
        copied onto, or created. Where the new link will point is often
        knowable, but not in general (``mv``, ``cp -a`` of a link, variables),
        so the target is ``unpinned``: ``classify`` keeps any CRITICAL its
        lexical or check-time reading earns and otherwise ranks it HIGH, never
        LOW. Only a component BEFORE a ``..`` matters — without a ``..`` the
        path is named through the link itself and S7 (``_add``) covers it.
        """
        raw = _joined(text, self.state.cwd)
        if raw and (self.linked or self.named) and ".." in raw.split("/"):
            parts = raw.split("/")
            last = max(k for k, part in enumerate(parts) if part == "..")
            prefixes = {
                os.path.normpath("/" + "/".join(parts[:k]).lstrip("/"))
                for k in range(1, last + 1)
                if parts[k - 1] not in ("", ".", "..")
            }
            if self._names_any(prefixes):
                target.unpinned = True
        if target.unpinned and target.raw_path is not None:
            landing = self._landing(target.raw_path)
            if landing is not None and landing != target.path:
                target.landings = (landing,)
        for spelled in (target.path, os.path.normpath(raw) if raw else None):
            if spelled:
                self._name(spelled)

    def _note_opaque_link(self, name: str, args: list[Expanded]) -> None:
        """Record the literal prefix of an opaque link/move/copy operand.

        ``ln`` (hard or symbolic), ``mv`` and a link-preserving ``cp`` put a
        new entry — possibly a link to anywhere — at their destination. When
        that destination's name has an opaque part (even a contained one),
        no later word can be matched against it, so ``_through_new_link``
        voids containment under its literal directory. Only DESTINATIONS are
        recorded (the last operand, a ``-t`` directory): a source moves away
        and links nothing, and marking one re-ranked an unrelated ``..``
        landing (``L=$(cat f); ln -sfn $L <pad>/lnk``).
        """
        if name in ("cp", "gcp"):
            flags = [a.text for a in args if a.text.startswith("-")]
            if not (
                _has_short(flags, "sPdaRr")
                or {"--symbolic-link", "--archive", "--no-dereference", "--recursive"}
                & {f.partition("=")[0] for f in flags}
            ):
                return
        elif name not in ("ln", "gln", "mv", "gmv"):
            return
        operands, _flags = _operands(args, frozenset({"-t", "--target-directory"}))
        dests = operands[-1:]
        for i, word in enumerate(args):
            if word.text in ("-t", "--target-directory") and i + 1 < len(args):
                dests.append(args[i + 1])
            for prefix in ("--target-directory=", "-t"):
                if word.text.startswith(prefix) and len(word.text) > len(prefix):
                    dests.append(
                        Expanded(
                            text=word.text[len(prefix) :],
                            opaque=word.opaque,
                            opaque_contained=word.opaque_contained,
                        )
                    )
                    break
        for word in dests:
            if not word.opaque:
                continue
            target = _target(word, "write", name, self.state)
            if target.path is not None:
                self.opaque_linked.add(target.path.rstrip("/") or "/")

    def _name(self, path: str) -> None:
        """Record that an earlier part of this command named ``path`` (see
        ``named``); it may no longer be the link ``link_targets`` recorded."""
        path = path.rstrip("/") or "/"
        self.named.add(path)
        if not self.link_targets:
            # Nothing to invalidate: skip the walk, which only maps ``path``
            # to its ``link_targets`` key (review R3-2, PR #3811).
            return
        key = self._landing(path)
        for stale in (path, key):
            if stale is not None and self.link_targets.pop(stale, None) is not None:
                self._landing_memo.clear()

    def _landing(self, path: str, *, follow_last: bool = False) -> str | None:
        """:func:`_relinked_landing` against this command's ``link_targets``,
        memoised until they change."""
        return _relinked_landing(
            path, self.link_targets, follow_last=follow_last, memo=self._landing_memo
        )

    def _set_link(self, key: str, pointee: str) -> None:
        self.link_targets[key] = pointee
        self._landing_memo.clear()

    def _names_any(self, prefixes: set[str]) -> bool:
        """Whether an earlier part of this command named (or linked) any of
        ``prefixes``, compared by spelling AND by physical location.

        WHY. After ``cd -P`` the cwd is the realpath (``/private/var/…`` on
        macOS), while a path named before it kept the spelling it was written
        with (``/var/…``): ``ln -sfn <state> <pad>/lnk && cd -P <pad> &&
        cd -P lnk`` missed the re-link and ranked a later delete LOW (review
        R3-3, PR #3811). The final component is kept as spelled — resolving it
        would follow the very link in question.
        """
        named = self.linked | self.named
        if not named or not prefixes:
            return False
        if prefixes & named:
            return True

        def physical(p: str) -> str:
            if "\x00" in p or OPAQUE_MARK in p:
                return p
            head, tail = os.path.split(p)
            try:
                return os.path.join(os.path.realpath(head), tail)
            except (OSError, ValueError):
                return p

        return bool({physical(p) for p in prefixes} & {physical(n) for n in named})

    def _record_link(self, link: Expanded, pointee: Expanded, flags: list[str]) -> None:
        """Remember ``link -> pointee`` for :func:`_relinked_landing` when both
        words are literal and ``link`` itself becomes the link: not ``-t``, and
        not an existing directory unless ``-n``/``-T`` (otherwise the link is
        made INSIDE it). Anything else stays unknown, which ranks HIGH."""
        if link.opaque or OPAQUE_MARK in link.text:
            return
        path, _ = _absolute(link.text, self.state.cwd)
        if path is None:
            return
        self._name(path)
        # A pointee spelled from a credential path value is never recorded:
        # a later ``rm L/x`` would land, and print, wherever that value (or
        # its parent, through ``..``) lives (R1, PR #3992). Unknown ranks HIGH.
        literal = all(
            not w.opaque and w.pattern is None and not w.empty and w.text for w in (link, pointee)
        ) and not _credential_paths_in(pointee, self.state.credential_paths)
        no_deref = _has_short(flags, "nT") or bool(
            {"--no-dereference", "--no-target-directory"} & set(flags)
        )
        if not literal or any(f.startswith(("-t", "--target-directory")) for f in flags):
            return
        if os.path.isdir(path) and not no_deref:
            return
        key = self._landing(path)
        if key is not None:
            self._set_link(key, pointee.text)

    def _link_state(self, src: Expanded) -> tuple[bool, str | None]:
        """``(known, link target)`` of what ``mv``/``cp`` of ``src`` puts at
        its destination: a link to ``target``, or (``target`` ``None``) not a
        link. Unknown for a non-literal source, one missing now (something
        unmodelled may create it), or one this command already changed in a
        way ``link_targets`` does not record.

        ``cp`` without ``-P``/``-a``/``-R`` copies what a link points at, not
        the link; treating it as a link anyway only ever reads the riskier
        landing (a copied link-to-directory without ``-R`` fails anyway).
        """
        if src.opaque or src.pattern is not None or src.empty or not src.text:
            return False, None
        path, _ = _absolute(src.text, self.state.cwd)
        if path is None:
            return False, None
        path = path.rstrip("/") or "/"
        key = self._landing(path)
        if key is None:
            return False, None
        if key in self.link_targets:
            return True, self.link_targets[key]
        if self._names_any({path, key}):
            return False, None
        try:
            if os.path.islink(key):
                return True, os.readlink(key)
            return os.path.lexists(key), None
        except OSError:
            return False, None

    def _carry_link(self, dest: str, state: tuple[bool, str | None]) -> None:
        """Record at ``dest`` the link ``state`` a move/copy put there.

        WHY (review R3-1, PR #3811). Naming the destination dropped any link
        it held, so ``ln -sfn <state>/secrets <pad>/a && mv <pad>/a <pad>/b &&
        rm -f <pad>/b/../config.yml`` read ``b`` as a fresh directory, and the
        refusal named ``<pad>/config.yml`` while rename(2) keeps the link and
        the kernel removes the state root's ``config.yml``. The target string
        moves as written, so a relative one resolves from the new place, as
        the kernel does. An unknown link state records nothing: the ``..``
        after ``dest`` is already unpinned (``dest`` is named), and an unpinned
        ``..`` landing lexically in session state is CRITICAL regardless.
        """
        known, pointee = state
        key = self._landing(dest)
        if known and pointee is not None and key is not None:
            self._set_link(key, pointee)

    def _for_glob_words(self, exp: Expanded) -> list[Expanded] | None:
        """The list words a ``$VAR`` (or ``$VAR/<clean-suffix>``) bound by a
        glob ``for`` stands for.

        Accepts either the exact binding (``$f``, ``"$f"``, ``${f}``) or the
        binding followed by a clean literal subpath starting with ``/`` (no
        ``..`` and no opaque/temp/credential markers, e.g. ``"$wt/target"``).
        Any prefix, traversal or second expansion stays opaque (fail closed).
        """
        text = exp.text
        if not text.startswith(FOR_GLOB_MARK):
            return None
        end = text.find(OPAQUE_MARK, len(FOR_GLOB_MARK))
        if end == -1:
            return None
        key = text[len(FOR_GLOB_MARK) : end]
        suffix = text[end + len(OPAQUE_MARK) :]
        if suffix:
            if (
                not suffix.startswith("/")
                or ".." in suffix.split("/")
                or OPAQUE_MARK in suffix
                or TEMP_MARK in suffix
                or CREDENTIAL_MARK in suffix
            ):
                return None
        binding = self.for_globs.get(key)
        if binding is None or exp.substitutions or exp.empty or exp.temp:
            return None
        entries, loop_cwd, absolute = binding
        # ``loop_cwd`` is ``None`` when the body moves directory anywhere
        # (review round 2 m1): a relative glob is then never pinned.
        if not absolute and (loop_cwd is None or self.state.cwd != loop_cwd):
            # Review B1: a relative match moved with a ``cd``/``pushd`` (or an
            # unknowable one, cwd ``None``) in the body; the pin would name
            # the wrong file. The opaque reading is the fail-closed one.
            return None
        if not suffix:
            return [Expanded(text=t, pattern=p, opaque_contained=False) for t, p in entries]
        return [
            Expanded(
                text=t.rstrip("/") + suffix,
                pattern=(p.rstrip("/") + suffix) if p is not None else None,
                opaque_contained=False,
            )
            for t, p in entries
        ]

    def _iterations(self, exp: Expanded) -> list[tuple[tuple[str, ...], dict[str, str]]] | None:
        """``(loop vars, {ref name: value})`` for every iteration after the first.

        ``None`` when the combinations exceed :data:`_MAX_FOR_COMBINATIONS`:
        the caller marks the word opaque. Never a truncated list (review
        R1-B1: values past the cap were silently dropped, hiding ``~``).
        """
        names = {r[0] for r in exp.refs if r[0] in self.for_lists}
        # Variables move in step only when they share a loop AND a list length.
        # A stale binding from an earlier loop of a different length (review
        # R1-M3: ``D=$y`` from a 3-value loop, ``$y`` rebound by a 2-value
        # one) is its own family, so the word takes the cartesian product —
        # a superset of what bash runs, never a dropped value.
        families: dict[tuple[str, int], list[str]] = {}
        for n in sorted(names):
            families.setdefault((self.for_roots[n], len(self.for_lists[n])), []).append(n)
        if not families:
            return []
        total = 1
        for _, length in families:
            total *= length
        if total > _MAX_FOR_COMBINATIONS:
            return None
        # Nested loops run every combination, so the word does too.
        ranges = [range(length) for _, length in families]
        out: list[tuple[tuple[str, ...], dict[str, str]]] = []
        for combo in itertools.islice(itertools.product(*ranges), 1, None):
            values: dict[str, str] = {}
            for family, i in zip(families.values(), combo, strict=True):
                values.update({n: self.for_lists[n][i] for n in family})
            out.append((tuple(root for root, _ in families), values))
        return out

    def _assign_word(self, word: Expanded) -> None:
        """Bind an assignment word, carrying any ``for`` fan-out it inherits.

        ``D=$S/x-$l`` inside a loop body binds D once per iteration, so a
        later ``$D`` target fans out with the loop like a direct ``$l`` one.
        """
        self._assign(word.text, fresh=word.fresh_dir, scratch_temp=word.scratch_temp)
        name = word.text.partition("=")[0]
        self.for_lists.pop(name, None)
        self.for_roots.pop(name, None)
        if "=" not in word.text or not word.refs:
            return
        iterations = self._iterations(word)
        if iterations is None:
            # Unenumerable: the variable is unknowable (review R1-B1).
            self.state.env[name] = OPAQUE_MARK
            return
        if not iterations:
            return
        # One loop: the variable moves in step with it. Several (nested): it
        # carries every combination as its own list, so a later ``$NAME``
        # still fans out over all of them.
        roots = iterations[0][0]
        self.for_roots[name] = roots[0] if len(roots) == 1 else name
        self.for_lists[name] = [self.state.env.get(name, "")] + [
            _tilde_value(_fan_out(word, values).text.partition("=")[2], self.state.home)
            for _, values in iterations
        ]

    def _add_overwrite_dest(
        self,
        exp: Expanded,
        program: str,
        sources: list[Expanded] | None = None,
        flags: list[str] | None = None,
    ) -> None:
        pinned = self._for_glob_words(exp)
        if pinned is not None:
            # Review m2 (PR #3816): ``for f in ~/.local-operator/*.yml; do cp x
            # $f`` hit the opaque early return below and named NOTHING (LOW),
            # while the direct ``cp x ~/.local-operator/config.yml`` is
            # CRITICAL. The destination is overwritten, so it takes the same
            # pin as a redirection; never looser, since before it named nothing.
            for word in pinned:
                self._add(word, "overwrite", program)
            return
        if exp.opaque or exp.pattern is not None:
            return
        path, _ = _absolute(exp.text, self.state.cwd)
        spec = _MV_FLAGS if program in ("mv", "gmv") else _CP_FLAGS
        no_target_dir = any(
            f == "--no-target-directory" or _short_has(f, "T", spec) for f in (flags or [])
        )
        # A destination this command itself made a link to an existing
        # directory stays that link: the move lands INSIDE it (review R3-1).
        resolved = None if path is None else self._landing(path, follow_last=True)
        into = not no_target_dir and resolved is not None and os.path.isdir(resolved)
        kept_link = (
            into
            and path is not None
            and self._landing(path.rstrip("/") or "/") in self.link_targets
        )
        if path is not None and not kept_link:
            # The destination may BECOME a link (``mv <link> <dest>`` after an
            # earlier ``rm -rf <dest>``): see ``_unpin_relinked``.
            self._name(path)
        if path is not None and into:
            self._add_into_dir(exp, program, sources or [])
            return
        states = [self._link_state(s) for s in sources or ()]
        self._add(exp, "overwrite", program)
        if path is not None and len(states) == 1:
            self._carry_link(path.rstrip("/") or "/", states[0])

    def _add_into_dir(self, exp: Expanded, program: str, sources: list[Expanded]) -> None:
        """``mv``/``cp`` of ``sources`` INTO the directory ``exp``."""
        if exp.opaque or exp.pattern is not None:
            return
        path, _ = _absolute(exp.text, self.state.cwd)
        if path is None:
            return
        # Moving/copying INTO a directory replaces nothing named here, but
        # it CREATES ``dir/<source name>``: recorded as an append so a
        # fake session directory moved into ``<state>/sessions/`` is ranked
        # (``classify._evidence_reason``) and nothing else changes.
        for src in sources:
            if src.opaque or src.pattern is not None or not src.text:
                continue
            name = os.path.basename(src.text.rstrip("/"))
            if name:
                state = self._link_state(src)
                landed = os.path.join(path, name)
                self._add(Expanded(text=landed), "append", program)
                self._carry_link(landed, state)

    def _add_found_stdin(
        self,
        program: str,
        feed: _Feed | None,
        unpeeled: list[Expanded],
        operands: list[Expanded],
        flags: list[str],
        redirects: list[tuple[str, _RawWord]],
    ) -> bool:
        """``find <roots> <tests> -print0 | xargs -0 rm -rf``: rank as find.

        WHY (PR #4493, disk-reclamation field report 2026-11-23, session
        ed88c11e4952): ``find . -name __pycache__ -type d -prune -print0 |
        xargs -0 rm -rf`` inside a worktree was refused as an opaque delete of
        the whole tree, while ``find . -name __pycache__ -exec rm -rf {} +``
        already ranks LOW (S2-3). The two delete the same set ONLY when what
        ``rm`` receives is exactly ``find``'s own NUL-separated path list.

        So this is an ALLOWLIST on both stages (review SEC-R2-B1); anything
        else returns ``False`` and the caller keeps the opaque stdin target:

        * the delete stage is literally ``xargs [-0|--null] [-r] rm|unlink
          [rm flags]`` with no operands of its own, no ``-I``/``-i``/``-a``
          or any other xargs option, and no redirection (``< file``);
        * the upstream stage is the IMMEDIATE previous one, a plain ``find``
          (no grouping, no ``;``/``&&`` list) with at least one literal root,
          then only :data:`_FIND_PIPE_VALUED` tests (each with its value)
          and :data:`_FIND_PIPE_BARE` words, and exactly one ``-print0`` as
          the last word. No ``-H/-L/-P``,
          ``-printf``/``-fprint*``/``-ls``/``-exec``/``-delete``/
          ``-files0-from``: each can make the printed text differ from the
          walked paths;
        * no heredoc/herestring feeds the pipe and no word is opaque.
        """
        if feed is None or feed.stage == 0 or feed.bodies:
            return False
        if any(op.startswith("<") for op, _ in redirects):
            return False
        xargs_words = [w.text for w in unpeeled]
        if not xargs_words or hostpath.program_name(xargs_words[0]) != "xargs":
            return False
        k = 1
        while k < len(xargs_words) and xargs_words[k] in _XARGS_PIPE_FLAGS:
            k += 1
        if k >= len(xargs_words) or hostpath.program_name(xargs_words[k]) != program:
            return False
        if "-0" not in xargs_words[1:k] and "--null" not in xargs_words[1:k]:
            return False
        if operands or any(f not in _RM_PIPE_FLAGS for f in flags):
            return False
        # A grouped stage (``(printf …; find …) | xargs -0 rm``) runs other
        # commands whose output reaches rm too (review SEC-R3-B1): only a bare
        # ``find`` stage is find's list.
        stage = feed.pipeline.stages[feed.stage - 1].strip()
        if _strip_grouping(stage) != stage:
            return False
        raw_words, stage_redirects = scan(stage)
        if stage_redirects:
            return False
        st = self.state
        words: list[Expanded] = []
        for raw in raw_words:
            words.extend(expand_all(raw, st.env, st.home))
        if not words or any(w.opaque or w.substitutions for w in words):
            return False
        if hostpath.program_name(words[0].text) not in ("find", "gfind"):
            return False
        args = words[1:]
        roots: list[Expanded] = []
        i = 0
        while i < len(args) and not (
            args[i].text.startswith("-") or args[i].text in ("(", "!", "\\(")
        ):
            roots.append(args[i])
            i += 1
        texts = [w.text for w in args[i:]]
        if not roots or not texts or texts[-1] != "-print0" or texts.count("-print0") != 1:
            return False
        j = 0
        selected = False
        while j < len(texts) - 1:
            t = texts[j]
            if t in _FIND_PIPE_VALUED:
                if j + 1 >= len(texts) - 1:
                    return False
                selected = selected or t in _FIND_SELECTING
                j += 2
                continue
            if t not in _FIND_PIPE_BARE:
                return False
            j += 1
        for w in roots:
            self._add(w, "delete", f"find | xargs {program}", selected=selected)
        return True

    def _add_stdin(self, program: str, op: str = "delete") -> None:
        self.result.targets.append(
            Target(
                path=self.state.cwd,
                op=op,
                program=f"xargs {program}",
                credential_derived=self.state.private_cwd,
                opaque=True,
                unknown_cwd=self.state.cwd is None,
            )
        )


#: Programs that only READ the paths they are given (review R2-MAJOR-1): the
#: one place the evidence check trusts a path operand under the state root.
#: Interpreters are never here — what ``python x.py <path>`` does with a path
#: is unknowable. ``echo``/``printf`` write only through a redirection, which
#: is checked separately for every program.
#:
#: STRICT (review R6): only programs that cannot write a file or run another
#: program by ANY flag. ``rg --pre``, ``less -o``, ``file -C``, ``sqlite3
#: .once/.shell`` and ``sed``'s own ``w`` each did, so they are not here: a
#: call to them that mentions session state goes through the backstop (HIGH,
#: liftable by the judge) instead of being trusted.
READ_ONLY_PROGRAMS = frozenset(
    {
        "ls",
        "cat",
        "head",
        "tail",
        "grep",
        "egrep",
        "fgrep",
        "stat",
        "du",
        "df",
        "wc",
        "jq",
        "echo",
        "printf",
        "true",
        "test",
        "[",
        "pwd",
        "which",
        "readlink",
        "realpath",
        "basename",
        "dirname",
        "sleep",
        # ``cut`` (field case, node2 lane, guard 0.106.6: ``test "$(sha256sum
        # F | cut -d' ' -f1)" = …`` before a proven-read python made the whole
        # check unprovable). GNU (-b -c -d -f -n -s -z --complement
        # --output-delimiter) and BSD (-b -c -d -f -n -s -w) cut have no
        # option that writes a file or runs a program: stdout only.
        "cut",
        # Shell words that move, bind or branch without writing a file; their
        # bodies and later segments are walked on their own.
        "cd",
        "pushd",
        "popd",
        "export",
        "declare",
        "local",
        "readonly",
        "typeset",
        "unset",
        "set",
        "for",
        "if",
        "while",
        "until",
        "case",
        "do",
        "then",
        "else",
        "elif",
        "fi",
        "done",
        "esac",
        "!",
    }
)
_READ_ONLY_GIT = frozenset({"log", "status", "show", "diff", "rev-parse", "ls-files"})
#: Git words that make even a read-only subcommand write a file or run a
#: program (review R3-MAJOR-1: ``git log --output=<file>`` wrote the lineage
#: registry at LOW). ``-c``/``--config-env`` can set ``core.pager`` and
#: friends; ``-p``/``--paginate``/``--pager`` start the pager.
_GIT_UNSAFE = (
    "--output",
    "-o",
    "-c",
    "--config-env",
    "--ext-diff",
    "--textconv",
    "--exec-path",
    "--git-dir",
    "--work-tree",
    "--pager",
    "--paginate",
    "-p",
    "--no-index",
)
#: Variables that make git (or its pager) run something else.
_GIT_UNSAFE_ENV_RE = re.compile(r"^(GIT_|PAGER$|LESS|EDITOR$|VISUAL$)")
_FIND_WRITES = frozenset(
    {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"}
)


#: Readers that are read-only EXCEPT for one known writing switch or shape,
#: so they cannot sit in :data:`READ_ONLY_PROGRAMS` (which admits no flag
#: inspection). WHY (operator case, 2026-11-09): ``for s in …; done | sort |
#: uniq`` with the cwd under ``<state>/sessions`` was refused as "session
#: state handed to sort/uniq" — reading stdin or a file is not a delete.
#: Writing shapes stay on the backstop:
#:
#: * ``sort -o FILE`` / ``--output`` writes (also a modelled write target in
#:   ``_write_surface``, so a write into evidence is CRITICAL);
#:   ``--compress-program`` runs a program; ``-T``/``--temporary-directory``
#:   writes temp files there.
#: * ``uniq IN OUT`` writes its second operand.
#: * ``file -C`` / ``--compile`` writes a ``.mgc`` (review R6).
#: * ``shasum``/``md5``/``*sum`` have no writing switch (``-c`` reads).
_GUARDED_READERS = frozenset(
    {"sort", "uniq", "file", "shasum", "md5", "md5sum", "sha1sum", "sha256sum", "sha512sum"}
)


#: Long options per guarded reader, split by whether they can write.
#: WHY a closed allowlist (review round 2, M2): getopt_long accepts any
#: unambiguous PREFIX, so ``sort --out=F``, ``--outp F``, ``--compress-prog=sh``,
#: ``--temp=D`` and ``file --comp`` are the writing switches under other
#: spellings — measured on this host (``/usr/bin/sort`` 2.3-Apple wrote ``o.txt``
#: from ``--out=``; ``file --comp`` wrote ``magic.mgc``). A long option counts as
#: read-only only when it is a prefix of a known read-only option AND of no
#: writing one; anything unknown (another platform's spelling, a typo) fails
#: closed to the backstop — a misread costs a judge call, never a LOW write.
_SORT_WRITING_LONGS = ("--output", "--compress-program", "--temporary-directory")
_SORT_READ_LONGS = (
    "--ignore-leading-blanks", "--dictionary-order", "--ignore-case",
    "--general-numeric-sort", "--ignore-nonprinting", "--month-sort",
    "--human-numeric-sort", "--numeric-sort", "--random-sort", "--random-source",
    "--reverse", "--sort", "--version-sort", "--batch-size", "--check", "--debug",
    "--files0-from", "--key", "--merge", "--buffer-size", "--field-separator",
    "--stable", "--unique", "--zero-terminated", "--parallel", "--help", "--version",
    "--mmap", "--radixsort", "--mergesort", "--qsort", "--heapsort",
)  # fmt: skip
_FILE_WRITING_LONGS = ("--compile",)
_FILE_READ_LONGS = (
    "--apple", "--brief", "--checking-printout", "--dereference", "--exclude",
    "--exclude-quiet", "--extension", "--files-from", "--keep-going", "--list",
    "--magic-file", "--mime", "--mime-type", "--mime-encoding", "--no-buffer",
    "--no-dereference", "--no-pad", "--print0", "--preserve-date", "--raw",
    "--separator", "--special-files", "--uncompress", "--uncompress-noreport",
    "--parameter", "--help", "--version",
)  # fmt: skip


def _long_prefixes(key: str, options: Sequence[str]) -> bool:
    """Could ``key`` (``--x``, value stripped) be getopt_long's abbreviation of
    any of ``options``? ``--`` alone ends options and abbreviates nothing."""
    return len(key) > 2 and any(o.startswith(key) for o in options)


def _longs_read_only(longs: list[str], reads: Sequence[str], writes: Sequence[str]) -> bool:
    return all(
        k == "--" or (_long_prefixes(k, reads) and not _long_prefixes(k, writes)) for k in longs
    )


def _guarded_reader_read_only(name: str, argv: list[str]) -> bool:
    shorts = [a[1:] for a in argv if a.startswith("-") and not a.startswith("--") and a != "-"]
    longs = [a.split("=", 1)[0] for a in argv if a.startswith("--")]
    if name == "sort":
        # Fail closed on any cluster holding o/T, even as another flag's value
        # (``-to``): a misread costs a judge call, never a LOW write.
        if any("o" in c or "T" in c for c in shorts):
            return False
        return _longs_read_only(longs, _SORT_READ_LONGS, _SORT_WRITING_LONGS)
    if name == "uniq":
        # A second operand is the output file. ``-f N``/``-s N`` values count
        # as operands here — fail closed, never an unseen write.
        operands = [a for a in argv if not a.startswith("-") or a == "-"]
        return len(operands) <= 1
    if name == "file":
        if any("C" in c for c in shorts):
            return False
        return _longs_read_only(longs, _FILE_READ_LONGS, _FILE_WRITING_LONGS)
    return True  # shasum/md5/*sum


#: Programs that only READ their path operands and print a digest or a
#: description (incident 2026-11-09: ``shasum`` of a subagent's receipts, kept
#: apart from ``READ_ONLY_PROGRAMS`` so a sibling edit there never conflicts).
#: None of them has a flag that writes a file. ``shasum``/``md5``/``*sum``
#: also sit in :data:`_GUARDED_READERS` (PR #3700); this set is checked
#: first in :func:`read_only_argv`, so the overlap is harmless.
_DIGEST_READERS = frozenset(
    {"shasum", "sha1sum", "sha224sum", "sha256sum", "sha384sum", "sha512sum", "b2sum"}
    | {"md5", "md5sum", "cksum", "sum", "cmp", "diff"}
)
#: ImageMagick ``-write`` and coder-prefixed inputs (``msl:script``, a script
#: format that can write files) make ``identify`` more than a read.
_MAGICK_CODER_RE = re.compile(r"^[A-Za-z0-9]{2,}:")


#: ``gh`` subcommands whose ``-F``/``--body-file``/``--notes-file`` value is a
#: file gh READS and posts (incident 2026-11-09: ``gh pr comment -F <child's
#: scratch file>`` was ranked as a write to another session's files).
_GH_BODY_FILE_COMMANDS = frozenset(
    {
        ("pr", "comment"),
        ("pr", "create"),
        ("pr", "edit"),
        ("pr", "review"),
        ("pr", "merge"),
        ("issue", "comment"),
        ("issue", "create"),
        ("issue", "edit"),
        ("release", "create"),
        ("release", "edit"),
    }
)
_GH_BODY_FILE_FLAGS = ("-F", "--body-file", "--notes-file")
_GH_PROSE_COMMANDS = frozenset(
    {
        ("pr", "comment"),
        ("pr", "create"),
        ("pr", "edit"),
        ("issue", "comment"),
        ("issue", "create"),
        ("issue", "edit"),
    }
)
_GLAB_PROSE_COMMANDS = frozenset(
    {
        ("mr", "note"),
        ("mr", "create"),
        ("mr", "update"),
        ("issue", "note"),
        ("issue", "create"),
        ("issue", "update"),
    }
)
_GIT_PROSE_SUBCOMMANDS = frozenset({"commit", "tag", "notes"})
_GIT_GLOBAL_VALUE_FLAGS = frozenset(
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"}
)
_GIT_PROSE_OTHER_VALUE_FLAGS = frozenset(
    {
        "-F",
        "--file",
        "-C",
        "--reuse-message",
        "-c",
        "--reedit-message",
        "-t",
        "--template",
        "--fixup",
        "--squash",
        "--author",
        "--date",
        "--cleanup",
        "--trailer",
        "--pathspec-from-file",
        "--ref",
        "-o",
        "--output",
    }
)
_GIT_PROSE_BOOL_SHORT: dict[str, str] = {
    "commit": "asnvqeoi",
    "tag": "asvf",
    "notes": "f",
}
_GH_OTHER_VALUE_FLAGS = frozenset(
    {
        "-F",
        "--body-file",
        "--notes-file",
        "-R",
        "--repo",
        "-B",
        "--base",
        "-H",
        "--head",
        "-a",
        "--assignee",
        "-l",
        "--label",
        "-m",
        "--milestone",
        "-p",
        "--project",
        "-r",
        "--reviewer",
        "-T",
        "--template",
    }
)
_GLAB_OTHER_VALUE_FLAGS = frozenset(
    {
        "-F",
        "--file",
        "-R",
        "--repo",
        "-a",
        "--assignee",
        "-l",
        "--label",
        "-b",
        "--target-branch",
        "-s",
        "--source-branch",
        "--milestone",
        "--reviewer",
        "--template",
    }
)


def _prose_flag_word_ids(
    args: list[Expanded],
    short_flags: tuple[str, ...],
    long_flags: tuple[str, ...],
    *,
    skip_value_flags: frozenset[str] = frozenset(),
    bool_short_chars: str = "",
) -> set[int]:
    """Collect word ids for prose-only flag values (both ``-m val``, combined
    short flags like ``-am val`` when preceding letters are known boolean
    switches, and glued ``-mval`` / ``--message=val``).

    Skips value tokens of preceding value-taking flags (such as ``-F`` /
    ``--file`` / ``-C``) so ``git commit -F -m <file>`` or ``gh pr comment 42
    -F -b <file>`` never exempts ``<file>``. Never exempts file flags.
    """
    short_chars = {sf[1:] for sf in short_flags if len(sf) == 2 and sf.startswith("-")}
    skip_short_chars = {sf[1:] for sf in skip_value_flags if len(sf) == 2 and sf.startswith("-")}
    out: set[int] = set()
    i = 0
    while i < len(args):
        text = args[i].text
        if text == "--":
            break
        if text in skip_value_flags:
            i += 2
            continue
        if text in short_flags or text in long_flags:
            if i + 1 < len(args):
                out.add(id(args[i + 1]))
            i += 2
            continue
        if any(text.startswith(f"{lf}=") for lf in long_flags):
            out.add(id(args[i]))
            i += 1
            continue
        if text.startswith("-") and not text.startswith("--") and len(text) > 2:
            # Combined short options: walk known boolean switches until we hit a
            # prose short flag (taking the remainder or next arg) or a
            # non-prose value flag (consuming the remainder or next arg).
            consumed_next = False
            for idx, ch in enumerate(text[1:]):
                if ch in short_chars:
                    if idx + 1 == len(text) - 1:
                        if i + 1 < len(args):
                            out.add(id(args[i + 1]))
                        consumed_next = True
                    else:
                        out.add(id(args[i]))
                    break
                if ch in skip_short_chars:
                    if idx + 1 == len(text) - 1:
                        consumed_next = True
                    break
                if ch not in bool_short_chars:
                    break
            i += 2 if consumed_next else 1
            continue
        i += 1
    return out


def _git_subcommand_with_index(args: list[Expanded]) -> tuple[str | None, int]:
    """Return ``(subcommand, index)`` skipping leading global git options."""
    i = 0
    while i < len(args):
        t = args[i].text
        if t == "--":
            return None, i
        if t in _GIT_GLOBAL_VALUE_FLAGS:
            i += 2
            continue
        if t.startswith("-"):
            i += 1
            continue
        return t, i
    return None, len(args)


def _read_inputs(name: str, args: list[Expanded]) -> set[int]:
    """Ids of words a non-read-only program provably only READS or treats as
    pure prose (never filesystem mutations).

    The backstop skips them so mentioning a path inside a commit message, PR
    comment/body/title or MR note/description does not trigger a false-positive
    path touch. File flags (``-F``/``--file``/``--body-file``) are NEVER treated
    as prose; ``gh``'s documented body/notes file reads keep their narrow
    read-input exemption.
    """
    if name == "git":
        sub, sub_idx = _git_subcommand_with_index(args)
        if sub in _GIT_PROSE_SUBCOMMANDS:
            return _prose_flag_word_ids(
                args[sub_idx + 1 :],
                ("-m",),
                ("--message",),
                skip_value_flags=_GIT_PROSE_OTHER_VALUE_FLAGS,
                bool_short_chars=_GIT_PROSE_BOOL_SHORT.get(sub, ""),
            )
        return set()
    if name == "glab":
        positional = [w.text for w in args if not w.text.startswith("-")][:2]
        if tuple(positional) in _GLAB_PROSE_COMMANDS:
            return _prose_flag_word_ids(
                args,
                ("-m", "-d", "-t"),
                ("--message", "--description", "--title"),
                skip_value_flags=_GLAB_OTHER_VALUE_FLAGS,
            )
        return set()
    if name != "gh":
        return set()
    positional = [w.text for w in args if not w.text.startswith("-")][:2]
    out: set[int] = set()
    body_file_ok = tuple(positional) in _GH_BODY_FILE_COMMANDS
    prose_ok = tuple(positional) in _GH_PROSE_COMMANDS
    if not body_file_ok and not prose_ok:
        return out
    # Single left-to-right pass so a value token for ``-F`` (e.g. ``-F -b file``)
    # is never misread as ``-b`` (and vice versa for ``-b -F file``).
    i = 0
    while i < len(args):
        w = args[i]
        text = w.text
        if text == "--":
            break
        if text in _GH_BODY_FILE_FLAGS:
            if body_file_ok and i + 1 < len(args):
                out.add(id(args[i + 1]))
            i += 2
            continue
        if text.startswith(("--body-file=", "--notes-file=")) or (
            text.startswith("-F") and len(text) > 2 and not text.startswith("--")
        ):
            if body_file_ok:
                out.add(id(w))
            i += 1
            continue
        if text in ("-b", "-t", "--body", "--title"):
            if prose_ok and i + 1 < len(args):
                out.add(id(args[i + 1]))
            i += 2
            continue
        if text.startswith(("--body=", "--title=")) or (
            (text.startswith("-b") or text.startswith("-t"))
            and len(text) > 2
            and not text.startswith("--")
        ):
            if prose_ok:
                out.add(id(w))
            i += 1
            continue
        if text in _GH_OTHER_VALUE_FLAGS:
            i += 2
            continue
        i += 1
    return out


#: ``sqlite3`` switches that change only how results are PRINTED (or make the
#: shell stricter: ``-safe``, ``-bail``, ``-nofollow``). Anything else —
#: ``-init FILE`` (runs a script file), ``-vfs`` (an arbitrary VFS),
#: ``-A``/``-append``/``-zip``/``-deserialize`` (archive and storage modes) or
#: a switch this table has never heard of — keeps the call off the read-only
#: route. Both spellings (``-x``/``--x``) are accepted by the shell.
_SQLITE_PRINT_FLAGS = frozenset(
    {
        "-readonly",
        "-safe",
        "-batch",
        "-bail",
        "-echo",
        "-nofollow",
        "-header",
        "-noheader",
        "-column",
        "-csv",
        "-json",
        "-line",
        "-list",
        "-box",
        "-markdown",
        "-table",
        "-tabs",
        "-html",
        "-quote",
        "-ascii",
    }
)
#: Value-taking switches whose value is printed text (``-cmd`` is handled on
#: its own: its value is a command and gets the statement check).
_SQLITE_PRINT_VALUE_FLAGS = frozenset({"-separator", "-newline", "-nullvalue"})
#: Dot-commands that only print or set display state. Deliberately absent:
#: ``.output``/``.once``/``.excel``/``.log``/``.trace`` (write a file),
#: ``.shell``/``.system`` (run a program), ``.save``/``.backup``/``.clone``/
#: ``.archive``/``.ar``/``.import``/``.recover`` (write a database or files),
#: ``.open`` (reopens read-write), ``.read``/``.load``/``.cd`` (unknowable).
_SQLITE_READ_DOT_COMMANDS = frozenset(
    {
        ".tables",
        ".schema",
        ".fullschema",
        ".indexes",
        ".indices",
        ".databases",
        ".dbinfo",
        ".headers",
        ".header",
        ".mode",
        ".show",
        ".width",
        ".nullvalue",
        ".separator",
        ".timer",
        ".changes",
        ".print",
        ".help",
    }
)
#: Words that write OUTSIDE the opened database even when it is read-only
#: (measured on sqlite 3.54: ``sqlite3 -readonly db "select writefile('f','x')"``
#: and ``"vacuum into 'f'"`` both create ``f``), or attach/extend the
#: connection. Matched as whole words anywhere in the text — inside a string
#: literal too, which costs a judge call, never a missed write.
#:
#: ``virtual`` closes a whole class (PR #4587 security round 1, M1): a TEMP
#: virtual table is creatable on a read-only connection, and its module then
#: writes wherever it likes — measured on sqlite 3.54: ``sqlite3 -readonly db
#: "create virtual table temp.z using zipfile('a.zip'); insert into temp.z
#: (name,data) values('f','x')"`` creates ``a.zip``. No read needs ``CREATE
#: VIRTUAL TABLE``, and a module cannot be reached for writing without it in
#: the same call (a persisted vtab, or the eponymous ``zipfile``, is refused
#: by sqlite on a read-only open — measured), so refusing the word refuses
#: the class whatever the module is named. ``zipfile`` is belt and braces:
#: it also drops ``select … from zipfile('x.zip')`` reads, which costs a
#: judge call, never a missed write.
_SQLITE_ESCAPE_WORDS = frozenset(
    {
        "attach",
        "vacuum",
        "writefile",
        "edit",
        "load_extension",
        "fts3_tokenizer",
        "virtual",
        "zipfile",
    }
)
#: Words that write the database itself. Only consulted when the database is
#: opened read-write; ``replace`` is also a scalar function, so ``replace()``
#: in a SELECT leaves the read-only route (conservative on purpose).
_SQLITE_WRITE_WORDS = frozenset(
    {
        "insert",
        "update",
        "delete",
        "create",
        "drop",
        "alter",
        "replace",
        "reindex",
        "analyze",
        "detach",
        "begin",
        "commit",
        "rollback",
        "savepoint",
        "release",
    }
)
_SQLITE_READ_LEADS = ("select", "with", "explain", "values", "pragma")
#: PRAGMAs that only report. ``_ARG`` ones take a table/index name in
#: parentheses; the bare ones would SET a value given ``=x`` or ``(x)``
#: (``journal_mode(wal)``), so for them any argument leaves the route.
_SQLITE_PRAGMA_ARG = frozenset(
    {
        "table_info",
        "table_xinfo",
        "index_list",
        "index_info",
        "index_xinfo",
        "foreign_key_list",
        "foreign_key_check",
        "integrity_check",
        "quick_check",
    }
)
_SQLITE_PRAGMA_BARE = _SQLITE_PRAGMA_ARG | frozenset(
    {
        "user_version",
        "schema_version",
        "application_id",
        "page_count",
        "page_size",
        "freelist_count",
        "encoding",
        "journal_mode",
        "database_list",
        "table_list",
        "compile_options",
        "function_list",
        "pragma_list",
        "collation_list",
        "module_list",
    }
)
_SQLITE_PRAGMA_RE = re.compile(
    r"^pragma\s+(?:[a-z_][a-z0-9_]*\.)?([a-z_][a-z0-9_]*)\s*+(\(\s*[\w\"'.]+\s*\))?\s*$"
)
_SQL_WORD_RE = re.compile(r"[a-z_][a-z0-9_]*")


def _sqlite_text_read_only(text: str, *, db_read_only: bool) -> bool:
    """Can this one ``sqlite3`` command argument (SQL or a dot-command) write?

    A dot-command must be one line from :data:`_SQLITE_READ_DOT_COMMANDS`.
    SQL never carries an escape word; on a read-write open every
    ``;``-separated statement must also LEAD with a read keyword and hold no
    write word, and a PRAGMA must be a reporting one. Splitting on ``;``
    ignores quoting, and a leading comment fails the lead check: both only
    ever push a call off the read-only route.
    """
    if text.startswith("."):
        if "\n" in text or "\r" in text or ";" in text:
            return False
        return text.split(None, 1)[0].casefold() in _SQLITE_READ_DOT_COMMANDS
    words = set(_SQL_WORD_RE.findall(text.casefold()))
    if words & _SQLITE_ESCAPE_WORDS:
        return False
    if db_read_only:
        return True
    if words & _SQLITE_WRITE_WORDS:
        return False
    statements = [s.strip().casefold() for s in text.split(";") if s.strip()]
    if not statements:
        return False
    for stmt in statements:
        lead = _SQL_WORD_RE.match(stmt)
        if lead is None or lead.group(0) not in _SQLITE_READ_LEADS:
            return False
        if lead.group(0) == "pragma":
            m = _SQLITE_PRAGMA_RE.match(stmt)
            if m is None:
                return False
            allowed = _SQLITE_PRAGMA_ARG if m.group(2) else _SQLITE_PRAGMA_BARE
            if m.group(1) not in allowed:
                return False
    return True


def _sqlite_read_only(args: list[Expanded], cwd: str | None) -> bool:
    """Is this ``sqlite3`` call provably unable to write anything?

    WHY (field case, 0.113.2 Team Bridge lane): a read-only query on
    ``~/.local-operator/team_bridge/state.sqlite3`` was refused CRITICAL as a
    delete — via the backstop's cwd/``?``-glob mention of the responder
    policy's directory — and ``sqlite3 <ledger> "select …"`` was refused as a
    planted write. A read cannot delete. Passing this proof makes the call
    read-only exactly like ``cat`` (no write targets, no backstop); its
    redirections are still ranked separately, as for every program.

    The parse is deliberately conservative — unknown means "not read-only",
    which keeps today's ranking, never a LOW:

    * every switch is a print-only one (``-cmd`` values get the statement
      check); ``--`` and every word after the database must be literal;
    * exactly one literal database operand (no glob, no opaque or empty
      expansion) and at least one command argument — with none, sqlite3
      reads commands from stdin, which this cannot see;
    * the database is opened read-only (``-readonly`` or a ``file:`` URI with
      ``mode=ro``) — then only escapes that write ELSEWHERE are refused —
      or every command is a read statement (``SELECT``/``WITH``/``EXPLAIN``/
      reporting ``PRAGMA``) or print-only dot-command;
    * a read-write (or ``immutable=1``) open must name an EXISTING regular
      file: sqlite3 creates a missing one (measured: ``sqlite3 new.db
      "select 1"`` and ``file:new.db?immutable=1`` leave an empty file),
      which could plant an empty evidence mark.

    Not covered, by design: ``~/.sqliterc``, which the shell runs at start
    (the same trust ``git status`` places in repo config).
    """
    db: Expanded | None = None
    commands: list[str] = []
    read_only_flag = False
    k = 0
    ended = False
    while k < len(args):
        w = args[k]
        if w.opaque or w.empty or w.pattern is not None or w.vanished:
            return False
        t = w.text
        if not ended and t == "--":
            ended = True
        elif not ended and t.startswith("-"):
            flag = t[1:] if t.startswith("--") else t
            if flag in ("-cmd", *_SQLITE_PRINT_VALUE_FLAGS):
                if k + 1 >= len(args):
                    return False
                value = args[k + 1]
                if value.opaque or value.empty or value.vanished:
                    return False
                if flag == "-cmd":
                    commands.append(value.text)
                k += 1
            elif flag in _SQLITE_PRINT_FLAGS:
                read_only_flag = read_only_flag or flag == "-readonly"
            else:
                return False
        elif db is None:
            db = w
        else:
            commands.append(t)
        k += 1
    if db is None or not commands:
        return False
    uri_read_only = False
    must_exist = not read_only_flag
    path = db.text
    if path.startswith("file:"):
        from urllib.parse import parse_qs, unquote

        # A ``#`` ends the URI for sqlite wherever it appears, so in
        # ``file:db#?mode=ro`` the ``?mode=ro`` is fragment text and the open
        # is read-write (PR #4587 security round 1, B1: measured on sqlite
        # 3.54, that spelling runs ``delete``/``drop``). Rather than mirror
        # sqlite's split exactly, any fragment leaves the read-only route.
        if "#" in path:
            return False
        body, _, query = path[5:].partition("?")
        params = parse_qs(query, keep_blank_values=True)
        if "vfs" in params or any(len(v) > 1 for v in params.values()):
            return False
        mode = params.get("mode", [""])[0]
        uri_read_only = mode == "ro"
        if mode not in ("", "ro"):
            # ``rw``/``rwc``/``memory``: never the read-only route, whatever
            # ``-readonly`` says (sqlite errors on the mix; unknown -> no).
            return False
        must_exist = not (read_only_flag or uri_read_only)
        if body.startswith("//"):
            authority, slash, rest = body[2:].partition("/")
            if authority not in ("", "localhost") or not slash:
                return False
            body = "/" + rest
        path = unquote(body)
    if must_exist:
        if not path or (not path.startswith("/") and cwd is None):
            return False
        full = path if path.startswith("/") else os.path.join(cwd or "", path)
        if not os.path.isfile(full):
            return False
    db_read_only = read_only_flag or uri_read_only
    return all(_sqlite_text_read_only(c, db_read_only=db_read_only) for c in commands)


def _sed_read_only(argv: list[str]) -> bool:
    """Is this ``sed`` call provably a pure read (prints, never writes)?

    WHY (field report 2026-11-12, case B): ``sed -n '1,135p' <file>`` is how
    agents page a file, yet sed was never trusted, so every path it named hit
    the backstop as "handed to sed" and a reviewer could not read the frozen
    files it was reviewing. Trusted only when every flag is a known non-writing
    one (no ``-i``, no ``-f``, no unknown or abbreviated long option) and the
    script — the ``-e`` values or the first operand, never the input files
    (``_sed_script_text``) — holds no ``w``/``W``/``e`` at all. That letter
    test is deliberately crude: it also rejects ``s/we/x/p``, which costs a
    judge call, never a missed ``w FILE`` or ``s///e``.
    """
    words = [Expanded(text=a) for a in argv]
    script = _sed_script_text(words)
    if script is None or _SED_WRITES_RE.search(script):
        return False
    return _flags_known(words, _SED_READ_FLAGS)


def _sed_executes(words: list[Expanded]) -> bool:
    """May this ``sed`` run code this check cannot see (``e``, ``s///e``, ``-f``)?

    WHY (QA Q2 on PR #3906): a sed that is not provably read-only reaches the
    backstop, and its FILE operands then looked like plain reads, so from a
    lineage caller ``sed 's/x/rm -rf ~/e' <parent file>`` or ``sed -f ~/x
    <parent file>`` earned ``classify._tree_read``'s read credit. Such a sed is
    an executor, not a reader: the caller marks its mentions ``executes`` and
    they get no lineage credit. Crude like ``_sed_read_only``: ANY ``e`` in the
    script counts (``/needle/p`` included), which costs a judge call, never a
    missed ``e`` command; a script in a file (``-f``/``--file``) is unknowable.
    """
    script = _sed_script_text(words)
    return script is None or "e" in script


def _identify_read_only(argv: list[str]) -> bool:
    return not any(a.lstrip("+-").startswith("write") or _MAGICK_CODER_RE.match(a) for a in argv)


def read_only_argv(name: str, argv: list[str], *, assigned: Sequence[str] = ()) -> bool:
    """Is ``name argv…`` a provably read-only invocation? Conservative: unknown → no."""
    if name in READ_ONLY_PROGRAMS or name in _DIGEST_READERS:
        return True
    if name in _GUARDED_READERS:
        return _guarded_reader_read_only(name, argv)
    if name == "identify":
        return _identify_read_only(argv)
    if name == "magick":
        return bool(argv) and argv[0] == "identify" and _identify_read_only(argv[1:])
    if name in ("sed", "gsed"):
        return _sed_read_only(argv)
    if name == "find":
        return not any(a in _FIND_WRITES for a in argv)
    if name == "git":
        if any(_GIT_UNSAFE_ENV_RE.match(a) for a in assigned):
            return False
        rest = list(argv)
        while rest and rest[0].startswith("-"):
            if rest[0] != "-C" and rest[0].split("=", 1)[0] in _GIT_UNSAFE:
                return False
            rest = rest[2:] if rest[0] == "-C" else rest[1:]
        if not rest or rest[0] not in _READ_ONLY_GIT:
            return False
        sub, tail = rest[0], rest[1:]
        for a in tail:
            if a == "--":
                break
            key = a.split("=", 1)[0]
            if key in _GIT_UNSAFE and not (key == "-p" and sub in ("log", "show", "diff")):
                return False
            # ``-o<file>`` / ``--output<…>`` glued forms.
            if a.startswith("--output") or (a.startswith("-o") and sub in ("log", "show", "diff")):
                return False
        return True
    return False


# -- the evidence writer table (review R4-MAJOR-1) ---------------------------
#
# WHY A TABLE THAT FAILS CLOSED. ``_touch`` used to stop at any program it had
# heard of, so an UNMODELLED write by a known program (``git -C <s> checkout``,
# ``tar -cf <s>/origin.json``, ``perl -e 'open…' <s>``) ranked LOW with no
# judge call. Now a program skips the HIGH fallback only when its WHOLE write
# surface for the given mode is enumerated below AND every flag it was given
# is one this table knows. Anything else — an unknown flag, an unlisted git
# subcommand, a perl without ``-i`` — keeps its known destinations as CRITICAL
# writes and ALSO sends every path-shaped word to the HIGH fallback.


_LN_VALUE_FLAGS = frozenset({"-t", "--target-directory", "-S", "--suffix"})
_TAR_VALUE_FLAGS = frozenset({"-f", "--file", "-C", "--directory", "-T", "--files-from", "-X"})


@dataclass(frozen=True)
class _Flags:
    """The flags a fully-modelled program may carry: short letters (clusters
    allowed), long names, and the flags whose value is the NEXT word."""

    letters: str = ""
    longs: frozenset[str] = frozenset()
    values: frozenset[str] = frozenset()


def _flags_known(args: list[Expanded], spec: _Flags) -> bool:
    """Is every flag in ``args`` one ``spec`` lists? ``--`` ends the flags."""
    skip = False
    for w in args:
        t = w.text
        if skip:
            skip = False
            continue
        if t == "--":
            return True
        if not t.startswith("-") or t == "-":
            continue
        if t.startswith("--"):
            key = t.split("=", 1)[0]
            if key not in spec.longs and key not in spec.values:
                return False
            skip = key in spec.values and "=" not in t
            continue
        if t in spec.values:
            skip = True
            continue
        cluster = t[1:]
        for k, c in enumerate(cluster):
            if f"-{c}" in spec.values:
                skip = k == len(cluster) - 1  # ``-f FILE`` vs glued ``-fFILE``
                break
            if c not in spec.letters:
                return False
    return True


_CP_FLAGS = _Flags(
    "aRrfinpvLPHlsxTXcEN",
    frozenset(
        {
            "--recursive",
            "--archive",
            "--force",
            "--interactive",
            "--no-clobber",
            "--verbose",
            "--preserve",
            "--no-preserve",
            "--parents",
            "--dereference",
            "--no-dereference",
            "--link",
            "--symbolic-link",
            "--update",
            "--reflink",
            "--sparse",
            "--one-file-system",
            "--no-target-directory",
            "--remove-destination",
            "--attributes-only",
            "--strip-trailing-slashes",
            "--backup",
        }
    ),
    frozenset({"-t", "--target-directory", "-S", "--suffix"}),
)
_LN_FLAGS = _Flags(
    "sfnvhiFTLPrb",
    frozenset(
        {
            "--symbolic",
            "--force",
            "--no-dereference",
            "--verbose",
            "--interactive",
            "--relative",
            "--logical",
            "--physical",
            "--no-target-directory",
            "--backup",
        }
    ),
    _LN_VALUE_FLAGS,
)
_LN_ADDITIVE_SHORTS = frozenset("snhvTLPr")
_LN_ADDITIVE_LONGS = frozenset(
    {
        "--symbolic",
        "--no-dereference",
        "--verbose",
        "--relative",
        "--logical",
        "--physical",
        "--no-target-directory",
    }
)


def _slice_expanded(w: Expanded, offset: int) -> Expanded:
    """Slice ``w.text[offset:]``, shifting contained ``refs`` spans by ``-offset``."""
    val = w.text[offset:]
    refs = [
        (name, ts - offset, te - offset, ps, pe, quoted)
        for name, ts, te, ps, pe, quoted in w.refs
        if ts >= offset
    ]
    return Expanded(
        text=val,
        empty=list(w.empty),
        opaque=w.opaque or OPAQUE_MARK in val,
        opaque_contained=w.opaque_contained,
        refs=refs,
    )


def _parse_ln_args(
    args: list[Expanded],
) -> tuple[list[Expanded], list[Expanded], bool, bool]:
    """Parse ``ln``/``gln`` argv without dropping opaque option clusters.

    ``additive`` stays ``True`` only when every pre-``--`` option is positively
    known non-overwriting (never ``-f``/``-F``/``-b``/``-i``/``-S``, GNU long
    abbreviations, unrecognized options, or bare opaque flag tokens).
    """
    operands: list[Expanded] = []
    target_dirs: list[Expanded] = []
    additive = True
    no_target_dir = ended = False
    i = 0
    while i < len(args):
        w = args[i]
        t = w.text
        i += 1
        if ended:
            if not w.vanished:
                operands.append(w)
            continue
        if t == "--":
            ended = True
            continue
        if t.startswith("--"):
            key, eq, _val = t.partition("=")
            if _long_prefixes(key, ("--target-directory",)):
                if eq:
                    target_dirs.append(_slice_expanded(w, len(key) + 1))
                elif i < len(args):
                    target_dirs.append(args[i])
                    i += 1
                else:
                    additive = False
                additive = additive and key == "--target-directory"
            elif len(key) >= 4 and "--suffix".startswith(key):
                if not eq and i < len(args):
                    i += 1
                additive = False
            elif key in _LN_ADDITIVE_LONGS and not eq and not w.opaque:
                no_target_dir = no_target_dir or key == "--no-target-directory"
            else:
                additive = False
            continue
        if t.startswith("-") and len(t) > 1:
            for j, c in enumerate(t[1:]):
                if c == "t":
                    rest = t[j + 2 :]
                    if rest:
                        target_dirs.append(_slice_expanded(w, j + 2))
                    elif i < len(args):
                        target_dirs.append(args[i])
                        i += 1
                    else:
                        additive = False
                    break
                if c == "S":
                    if j + 2 == len(t) and i < len(args):
                        i += 1
                    additive = False
                    break
                if c in _LN_ADDITIVE_SHORTS:
                    no_target_dir = no_target_dir or c == "T"
                    continue
                additive = False
                if c == OPAQUE_MARK:
                    break
            continue
        if t.startswith(OPAQUE_MARK) and "/" not in t:
            additive = False
        if not w.vanished:
            operands.append(w)
    if len(target_dirs) > 1:
        additive = False
    return operands, target_dirs, additive, no_target_dir


_RSYNC_FLAGS = _Flags(
    "avzrlptgoDhPnucqHAXWSxRbmiOJ8",
    frozenset(
        {
            "--archive",
            "--verbose",
            "--compress",
            "--recursive",
            "--links",
            "--perms",
            "--times",
            "--group",
            "--owner",
            "--devices",
            "--specials",
            "--human-readable",
            "--progress",
            "--partial",
            "--dry-run",
            "--update",
            "--checksum",
            "--quiet",
            "--hard-links",
            "--acls",
            "--xattrs",
            "--whole-file",
            "--sparse",
            "--one-file-system",
            "--relative",
            "--stats",
            "--info",
            "--itemize-changes",
            "--delete",
            "--delete-before",
            "--delete-during",
            "--delete-after",
            "--delete-delay",
            "--delete-excluded",
            "--exclude",
            "--include",
            "--filter",
            "--ignore-existing",
            "--size-only",
            "--no-perms",
            "--no-owner",
            "--no-group",
            "--omit-dir-times",
            "--prune-empty-dirs",
            "--mkpath",
            "--times",
            "--safe-links",
            "--copy-links",
            "--copy-unsafe-links",
        }
    ),
    _RSYNC_VALUE_FLAGS,
)
_DITTO_FLAGS = _Flags(
    "VXckx",
    frozenset(
        {
            "--keepParent",
            "--rsrc",
            "--norsrc",
            "--extattr",
            "--noextattr",
            "--acl",
            "--noacl",
            "--qtn",
            "--noqtn",
            "--sequesterRsrc",
            "--nocache",
            "--hfsCompression",
            "--nohfsCompression",
            "--zlibCompressionLevel",
        }
    ),
)
_INSTALL_FLAGS = _Flags(
    "dcpsvDCbS",
    frozenset({"--directory", "--verbose", "--compare", "--preserve-timestamps"}),
    frozenset({"-m", "--mode", "-o", "--owner", "-g", "--group", "-t", "--target-directory"}),
)
_TOUCH_FLAGS = _Flags(
    "amch",
    frozenset({"--no-create", "--no-dereference"}),
    frozenset({"-r", "--reference", "-d", "--date", "-t", "-A"}),
)
_TRUNCATE_FLAGS = _Flags(
    "co",
    frozenset({"--no-create", "--io-blocks"}),
    frozenset({"-s", "--size", "-r", "--reference"}),
)
_UNZIP_FLAGS = _Flags(
    "qonjluvfaLCDKXV",
    frozenset(),
    frozenset({"-d", "-x", "-P"}),
)
_ZIP_FLAGS = _Flags(
    "rqyj0123456789vumDTXgFS@",
    frozenset({"--recurse-paths", "--quiet", "--symlinks", "--junk-paths", "--move"}),
    frozenset({"-x", "-i", "-n", "-P", "-O", "--out"}),
)
_TAR_FLAGS = _Flags(
    "xctruvfzjJZapPkmhOSlw",
    frozenset(
        {
            "--extract",
            "--get",
            "--create",
            "--list",
            "--append",
            "--update",
            "--verbose",
            "--gzip",
            "--bzip2",
            "--xz",
            "--zstd",
            "--preserve-permissions",
            "--keep-old-files",
            "--strip-components",
            "--exclude",
            "--no-same-owner",
            "--same-owner",
            "--overwrite",
            "--to-stdout",
            "--numeric-owner",
            "--absolute-names",
        }
    ),
    _TAR_VALUE_FLAGS,
)
_MKDIR_FLAGS = _Flags("pv", frozenset({"--parents", "--verbose"}), _MKDIR_VALUE_FLAGS)
_META_FLAGS = _Flags(
    "RfvhHLPxsdcrlpw",
    frozenset(
        {
            "--recursive",
            "--verbose",
            "--silent",
            "--quiet",
            "--no-dereference",
            "--dereference",
            "--changes",
            "--reference",
        }
    ),
)
_MV_FLAGS = _Flags(
    "finvuhFTbc",
    frozenset(
        {
            "--force",
            "--interactive",
            "--no-clobber",
            "--verbose",
            "--update",
            "--no-target-directory",
            "--strip-trailing-slashes",
            "--backup",
        }
    ),
    _MV_VALUE_FLAGS,
)
_TEE_FLAGS = _Flags("aip", frozenset({"--append", "--ignore-interrupts"}))
_SED_FLAGS = _Flags(
    "nEreiIsuz",
    frozenset(
        {
            "--quiet",
            "--silent",
            "--regexp-extended",
            "--in-place",
            "--separate",
            "--unbuffered",
            "--null-data",
            "--posix",
        }
    ),
    frozenset({"-e", "--expression", "-f", "--file", "-l"}),
)
#: ``sed`` flags that never write: ``_SED_FLAGS`` without ``-i``/``--in-place``
#: and without ``-f`` (a script file cannot be inspected here).
_SED_READ_FLAGS = _Flags(
    "nErsuz",
    frozenset(
        {
            "--quiet",
            "--silent",
            "--regexp-extended",
            "--separate",
            "--unbuffered",
            "--null-data",
            "--posix",
        }
    ),
    frozenset({"-e", "--expression", "-l", "--line-length"}),
)


#: A sed script that writes a file of its own (``w FILE``, ``s/a/b/w FILE``).
_SED_WRITES_RE = re.compile(r"[wWe]")
#: A path-looking filename after a ``w``/``W`` (``1w /x``, ``s/a/b/gw ~/x``).
_SED_W_PATH_RE = re.compile(r"[wW]\s*((?:/|~|\$\{?HOME\}?)[^\s;}'\"]*)")
_DD_KEYS = frozenset(
    {
        "if",
        "of",
        "bs",
        "ibs",
        "obs",
        "count",
        "skip",
        "seek",
        "conv",
        "status",
        "iflag",
        "oflag",
        "cbs",
        "iseek",
        "oseek",
    }
)


def _flag_value(args: list[Expanded], short: str, long: str) -> list[Expanded]:
    """Values of ``-X v``, ``-Xv``, ``--long v`` and ``--long=v`` in ``args``."""
    out: list[Expanded] = []
    for k, w in enumerate(args):
        t = w.text
        if (t == long or (short and t == short)) and k + 1 < len(args):
            out.append(args[k + 1])
        elif t.startswith(long + "="):
            val = t.split("=", 1)[1]
            out.append(Expanded(text=val, empty=w.empty, opaque=w.opaque or OPAQUE_MARK in val))
        elif short and t.startswith(short) and len(t) > len(short) and not t.startswith("--"):
            val = t[len(short) :]
            out.append(Expanded(text=val, empty=w.empty, opaque=w.opaque or OPAQUE_MARK in val))
    return out


def _plain_operands(args: list[Expanded], spec: _Flags) -> list[Expanded]:
    operands, _ = _operands(args, spec.values)
    return operands


def _copy_dest(args: list[Expanded], spec: _Flags) -> list[Expanded]:
    # Cluster-aware: GNU ``-at<dir>`` / ``-st<dir>`` glue the value after
    # other letters (review R5-MINOR-3). ``-t`` only means a target directory
    # where the program's own table says so.
    target_dir = _cluster_value(args, "t", "--target-directory") if "-t" in spec.values else []
    if target_dir:
        return target_dir
    operands = _plain_operands(args, spec)
    return operands[-1:] if len(operands) >= 2 else []


#: git subcommands that rewrite files of the work tree they run in (``-C``,
#: ``--work-tree`` or the cwd). ``worktree``/``clone`` are creations
#: (``_git_tree``); ``clean`` deletes (its own target).
_GIT_TREE_WRITERS = frozenset(
    {
        "am",
        "apply",
        "bisect",
        "checkout",
        "checkout-index",
        "cherry-pick",
        "merge",
        "pull",
        "read-tree",
        "rebase",
        "reset",
        "restore",
        "revert",
        "sparse-checkout",
        "stash",
        "submodule",
        "switch",
    }
)


def _copy_sources(args: list[Expanded], spec: _Flags) -> list[Expanded]:
    """The SOURCE operands of a ``cp``/``rsync``-shaped call (``-t`` aware)."""
    operands = _plain_operands(args, spec)
    if "-t" in spec.values and _cluster_value(args, "t", "--target-directory"):
        return operands
    return operands[:-1] if len(operands) >= 2 else []


def _has_flag(args: list[Expanded], spec: _Flags, letters: str, longs: tuple[str, ...]) -> bool:
    _, flags = _operands(args, spec.values)
    return any(f in longs or any(_short_has(f, c, spec) for c in letters) for f in flags)


def _landing_name(src: Expanded) -> str | None:
    """The one name a recursive copy of ``src`` lands directly in its destination,
    or ``None`` when that is the source's CONTENTS (``x/``, ``x/.``: BSD ``cp -R``
    and ``rsync`` copy contents) or cannot be read from the word."""
    text = src.text
    if src.opaque or src.pattern is not None or not text or text.endswith("/"):
        return None
    name = os.path.basename(text)
    return None if name in ("", ".", "..") else name


def _parents_name(src: Expanded) -> str | None:
    """``cp --parents a/b D`` lands ``D/a/b``: the first component of the word."""
    if src.opaque or src.pattern is not None:
        return None
    parts = [c for c in src.text.split("/") if c not in ("", ".")]
    return parts[0] if parts and parts[0] != ".." else None


def _bulk_landing(
    name: str, args: list[Expanded], dests: list[Expanded], cwd: str | None
) -> tuple[bool, tuple[str, ...] | None]:
    """``(is_bulk, names)`` for a writer's destinations (``Target.bulk_names``).

    WHY (PR #4383 security round 2, S-12). A recursive copy, sync or extract
    INTO the state root lands ``team_bridge/responders.yaml`` (or ``guardrails/``)
    without naming it: the classifier saw only ``~/.local-operator`` as the
    destination, which is not itself evidence, so every one of these ranked LOW.
    Here the resolver says what lands directly in the destination — the
    sources' basenames when they are knowable, else ``None`` (unknown, which
    ``classify._bulk_reason`` reads as "could be anything").
    """
    if name == "ditto" or name == "unzip":
        return True, None  # ditto copies CONTENTS; an archive's names are its own
    if name in ("tar", "gtar", "bsdtar"):
        if args and args[0].text.isalpha():
            args = [Expanded(text="-" + args[0].text, empty=args[0].empty), *args[1:]]
        return _tar_mode(args) == "extract", None
    if name == "rsync":
        if _has_flag(args, _RSYNC_FLAGS, "R", ("--relative",)):
            return True, None
        sources = _copy_sources(args, _RSYNC_FLAGS)
        names = [_landing_name(s) for s in sources]
        if not names or any(n is None for n in names):
            return True, None
        return True, tuple(n for n in names if n)
    if name in ("cp", "gcp"):
        sources = _copy_sources(args, _CP_FLAGS)
        if _has_flag(args, _CP_FLAGS, "", ("--parents",)):
            names = [_parents_name(s) for s in sources]
        elif _has_flag(args, _CP_FLAGS, "Rra", ("--recursive", "--archive")):
            # ``cp -R src D`` with no directory at D makes D the copy itself:
            # src's CONTENTS land in D.
            for d in dests:
                path, _ = _absolute(d.text, cwd) if d.text and not d.opaque else (None, False)
                if path is None or not os.path.isdir(path):
                    return True, None
            names = [_landing_name(s) for s in sources]
        else:
            return False, None
        if not names or any(n is None for n in names):
            return True, None
        return True, tuple(n for n in names if n)
    return False, None


def _git_work_trees(args: list[Expanded]) -> list[Expanded]:
    """The work tree a tree-writing git subcommand rewrites (S-12): the
    ``--work-tree`` value, else the ``-C`` directory, else the cwd. Empty for
    any other subcommand."""
    work_tree: list[Expanded] = []
    chdirs: list[Expanded] = []
    rest = list(args)
    while rest and rest[0].text.startswith("-"):
        t = rest[0].text
        if t == "-C" and len(rest) > 1:
            chdirs.append(rest[1])
            rest = rest[2:]
            continue
        if t == "--work-tree" and len(rest) > 1:
            work_tree = [rest[1]]
            rest = rest[2:]
            continue
        if t.startswith("--work-tree="):
            val = t.split("=", 1)[1]
            work_tree = [_sliced_expanded(rest[0], val, allow_temp=True)]
        rest = rest[2:] if t in ("-c", "--git-dir", "--namespace") else rest[1:]
    if not rest or rest[0].text not in _GIT_TREE_WRITERS:
        return []
    if work_tree:
        return work_tree
    if chdirs:
        return _compose_chdirs(chdirs)
    return [Expanded(text=".")]


def _sed_script_text(args: list[Expanded]) -> str | None:
    """The text of sed's SCRIPT only, or ``None`` when it comes from a file.

    WHY (field report 2026-11-12): the write check used to scan every
    non-flag word, FILE operands included, so the ``e`` in ``…/sessions/…``
    matched ``_SED_WRITES_RE`` and a pure ``sed -n '1,135p' <pad file>`` was
    never fully modelled — the path went to the backstop as "handed to sed".
    The script is each ``-e``/``--expression`` value, else the first operand;
    every later operand is an input file. ``-f`` (script in a file) is
    unknowable, so the caller keeps the conservative ranking.
    """
    scripts: list[str] = []
    operands: list[str] = []
    i = 0
    while i < len(args):
        t = args[i].text
        i += 1
        if t == "--":
            operands.extend(w.text for w in args[i:])
            break
        if t.startswith("--"):
            key, eq, value = t.partition("=")
            if key in ("--file",):
                return None
            if key == "--expression":
                if eq:
                    scripts.append(value)
                elif i < len(args):
                    scripts.append(args[i].text)
                    i += 1
            elif key == "--line-length" and not eq:
                i += 1
            continue
        if t.startswith("-") and t != "-":
            for k, ch in enumerate(t[1:], start=1):
                if ch in "efl":
                    if ch == "f":
                        return None
                    glued = t[k + 1 :]
                    if glued:
                        value = glued
                    elif i < len(args):
                        value = args[i].text
                        i += 1
                    else:
                        value = ""
                    if ch == "e":
                        scripts.append(value)
                    break
            else:
                if t.endswith("I"):
                    i += 1  # R2-2: BSD ``-I <suffix>``; the suffix is no script
            continue
        operands.append(t)
    if not scripts and operands:
        scripts.append(operands[0])
    return " ".join(scripts)


def _write_surface(
    name: str, args: list[Expanded], home: str
) -> tuple[list[Expanded], bool] | None:
    """``(destinations, fully_modelled)`` for a known writer, else ``None``.

    ``destinations`` are the paths the call WRITES (sources and inputs are
    reads). ``fully_modelled`` is True only when that list is the program's
    whole write surface for this mode and every flag given is known; a False
    sends the call's path-shaped words to the HIGH fallback as well.
    """
    if name in DELETE_PROGRAMS:
        return [], True  # every operand is the resolver's own delete target
    if name in ("mv", "gmv"):
        # Sources and a literal destination are resolver targets; a GLOB
        # destination is not (``_add_overwrite_dest`` skips patterns), so name
        # it here too (review R6-MAJOR-2: ``mv f <state>/s[e]ssions/…``).
        mv_operands, _mv_flags, mv_target_dir, _nc, _ntd, _exch = _parse_mv_args(args, home=home)
        mv_dests = (
            [mv_target_dir]
            if mv_target_dir is not None
            else (mv_operands[-1:] if len(mv_operands) >= 2 else [])
        )
        return mv_dests, _flags_known(args, _MV_FLAGS)
    if name in ("tee",):
        return [], _flags_known(args, _TEE_FLAGS)  # resolver targets
    if name == "curl":
        # Name the common explicit output destination without declaring curl
        # read-only/fully modelled: config, remote-name and many other options
        # have additional writes. Unknown argv still reaches the backstop.
        return _cluster_value(args, "o", "--output"), False
    if name == "sort":
        # ``sort -o FILE`` writes FILE (it may also be an input: ``sort -o x x``).
        # Never fully modelled, so its other path words reach the backstop too.
        # ``--out=F``/``--outp F`` are getopt_long abbreviations of ``--output``
        # (review round 2, M2): name them too, so a write into evidence stays
        # CRITICAL rather than falling to the backstop's HIGH.
        return _cluster_value(args, "o", "--output") + _sort_output_abbrev(args), False
    if name in ("mkdir", "gmkdir"):
        return [], _flags_known(args, _MKDIR_FLAGS)  # resolver creations
    if name in ("chmod", "chown", "chgrp", "xattr"):
        return [], _flags_known(args, _META_FLAGS)  # metadata only, no content
    if name in ("sed", "gsed"):
        # ``-i`` operands are resolver targets; a script's own ``w`` is not.
        scripts = _sed_script_text(args)
        # Its own ``w``/``W`` commands write: a parseable filename there is a
        # destination (review R5-MINOR-1); a script that is not a provably
        # read-only one is never fully modelled, so the backstop sees it.
        dests = [
            _tilde_dest(m, home) for m in _SED_W_PATH_RE.findall(" ".join(w.text for w in args))
        ]
        if scripts is None:
            # ``-f FILE``: the script is a file this check cannot read.
            return dests, False
        return dests, _flags_known(args, _SED_FLAGS) and not _SED_WRITES_RE.search(scripts)
    if name in ("cp", "gcp"):
        return _copy_dest(args, _CP_FLAGS), _flags_known(args, _CP_FLAGS)
    if name in ("ln", "gln"):
        operands, dest, _additive, _no_target_dir = _parse_ln_args(args)
        if not dest and len(operands) == 1:
            # ``ln -s TARGET`` links into the cwd under the target's basename.
            base_name = os.path.basename(operands[0].text.rstrip("/")) or "."
            dest = [
                Expanded(
                    text=base_name,
                    empty=operands[0].empty,
                    opaque=OPAQUE_MARK in base_name,
                )
            ]
        elif not dest:
            dest = operands[-1:] if len(operands) >= 2 else []
        return dest, _flags_known(args, _LN_FLAGS)
    if name == "rsync":
        return _copy_dest(args, _RSYNC_FLAGS), _flags_known(args, _RSYNC_FLAGS)
    if name == "ditto":
        return _copy_dest(args, _DITTO_FLAGS), _flags_known(args, _DITTO_FLAGS)
    if name in ("install", "ginstall"):
        # ``-d`` may sit inside a cluster (``-dv``, ``-dm755``): a regression
        # in round 4 read only the bare spelling (review R5-MAJOR-1).
        if any(w.text == "--directory" or _short_has(w.text, "d", _INSTALL_FLAGS) for w in args):
            return _plain_operands(args, _INSTALL_FLAGS), _flags_known(args, _INSTALL_FLAGS)
        return _copy_dest(args, _INSTALL_FLAGS), _flags_known(args, _INSTALL_FLAGS)
    if name in ("touch", "gtouch"):
        return _plain_operands(args, _TOUCH_FLAGS), _flags_known(args, _TOUCH_FLAGS)
    if name in ("truncate", "gtruncate"):
        return _plain_operands(args, _TRUNCATE_FLAGS), _flags_known(args, _TRUNCATE_FLAGS)
    if name == "dd":
        dests = [_tilde_dest(w.text[3:], home, w.empty) for w in args if w.text.startswith("of=")]
        known = all("=" in w.text and w.text.split("=", 1)[0] in _DD_KEYS for w in args)
        return dests, known
    if name == "unzip":
        dest = _flag_value(args, "-d", "-d") or [Expanded(text=".")]
        return dest, _flags_known(args, _UNZIP_FLAGS)
    if name == "zip":
        out = _flag_value(args, "-O", "--out")
        operands = _plain_operands(args, _ZIP_FLAGS)
        return out + operands[:1], _flags_known(args, _ZIP_FLAGS)
    if name in ("tar", "gtar", "bsdtar"):
        if args and args[0].text.isalpha():
            # Old-style key (``tar cf OUT src``): the first word IS a flag
            # cluster, so read it as one (review R5-MAJOR-2).
            args = [Expanded(text="-" + args[0].text, empty=args[0].empty), *args[1:]]
        mode = _tar_mode(args)
        known = _flags_known(args, _TAR_FLAGS)
        if mode == "extract":
            return _cluster_value(args, "C", "--directory") or [Expanded(text=".")], known
        if mode == "create":
            # The ARCHIVE is written; ``-C`` names where inputs are read.
            return _cluster_value(args, "f", "--file"), known
        return [], known
    if name == "perl":
        # Never fully modelled: like every interpreter, what the script does
        # with a path is unknowable, so its paths also go to the fallback.
        return _perl_inplace(args), False
    if name == "sqlite3":
        # ``.output FILE``, ``.once``, ``.shell`` write or run elsewhere even
        # under ``-readonly``: never fully modelled, so a mention of session
        # state is HIGH through the backstop (review R6, pre-existing escapes).
        operands, _ = _operands(args, _SQLITE_VALUE_FLAGS)
        readonly = any(w.text == "-readonly" for w in args)
        return ([] if readonly else operands[:1]), False
    if name == "git":
        return _git_writes(args), False
    return None


def _sort_output_abbrev(args: list[Expanded]) -> list[Expanded]:
    """Values of ``--output`` abbreviations (``--o``…``--outpu``). No other sort
    long option starts with ``o``, so even ``--o`` means ``--output``."""
    out: list[Expanded] = []
    for k, w in enumerate(args):
        key, eq, value = w.text.partition("=")
        if key == "--output" or not _long_prefixes(key, ("--output",)):
            continue  # the full spelling is ``_cluster_value``'s
        if eq:
            out.append(_sliced_expanded(w, value))
        elif k + 1 < len(args):
            out.append(args[k + 1])
    return out


def _cluster_value(args: list[Expanded], letter: str, long: str) -> list[Expanded]:
    """Like ``_flag_value``, but finds ``letter`` inside a short cluster too:
    ``tar -czf OUT`` and ``tar -czfOUT`` both name ``OUT`` (review R4-MAJOR-1:
    ``tar -cf <s>/origin.json`` read the cluster as a mode and missed it)."""
    out = _flag_value(args, "", long)
    for k, w in enumerate(args):
        t = w.text
        if not t.startswith("-") or t.startswith("--") or letter not in t[1:]:
            continue
        rest = t[1:].split(letter, 1)[1]
        if rest:
            out.append(Expanded(text=rest, empty=w.empty, opaque=w.opaque or OPAQUE_MARK in rest))
        elif k + 1 < len(args):
            out.append(args[k + 1])
    return out


def _mv_flag_path(word: Expanded, value: str, home: str) -> Expanded:
    """Build an :class:`Expanded` path extracted from a glued ``-t``/``--target-directory=``."""
    if not value:
        return Expanded(text="", empty=["missing target-directory value"], opaque=True)
    if value.startswith("~"):
        expanded, tilde_opaque = _tilde(value, home)
        sliced = _sliced_expanded(word, expanded)
        if tilde_opaque:
            sliced.opaque = True
            sliced.opaque_contained = False
        return sliced
    return _sliced_expanded(word, value)


def _parse_mv_args(
    args: list[Expanded], *, home: str
) -> tuple[list[Expanded], list[str], Expanded | None, bool, bool, bool]:
    """Parse ``mv`` argv in order (stopping flags at ``--``).

    Returns ``(operands, flags, target_dir, no_clobber, no_target_dir, exchange)``:
    * Last-flag-wins across ``-n``/``-f``/``-i``/``-u`` and long equivalents
      (``--no-clobber``, ``--force``, ``--interactive``, ``--update``), both
      standalone and inside combined short clusters (``-nf``, ``-fn``, ``-ftDIR``).
    * Handles glued ``-t<dir>``, clustered ``-ft<dir>``, ``-t <dir>``,
      ``--target-directory=<dir>``, ``--target-directory <dir>`` (and GNU
      unambiguous ``--t…`` prefixes) plus ``-S``/``--suffix`` and ``--backup``.
    * Any opaque argument forces ``no_clobber=False`` (fail closed).
    """
    operands: list[Expanded] = []
    flags: list[str] = []
    target_dir: Expanded | None = None
    no_clobber = False
    no_target_dir = False
    exchange = False
    has_opaque_arg = False
    ended = False
    i = 0
    while i < len(args):
        w = args[i]
        i += 1
        t = w.text
        if w.opaque or OPAQUE_MARK in t:
            has_opaque_arg = True
            if not w.vanished:
                operands.append(w)
            continue
        if not ended and t == "--":
            ended = True
            continue
        if not ended and t.startswith("--") and len(t) > 2:
            flags.append(t)
            key, eq, value = t.partition("=")
            if len(key) >= 3 and "--target-directory".startswith(key):
                if eq:
                    target_dir = _mv_flag_path(w, value, home)
                elif i < len(args):
                    target_dir = args[i]
                    i += 1
                else:
                    target_dir = Expanded(
                        text="", empty=["missing --target-directory value"], opaque=True
                    )
            elif len(key) >= 4 and "--suffix".startswith(key):
                if not eq and i < len(args):
                    i += 1
            elif key == "--no-clobber":
                no_clobber = True
            elif key == "--update" and eq and value in ("none", "none-fail"):
                no_clobber = True
            elif len(key) >= 3 and any(
                opt.startswith(key) for opt in ("--force", "--interactive", "--update")
            ):
                no_clobber = False
            elif len(key) >= 5 and "--no-target-directory".startswith(key):
                no_target_dir = True
            elif len(key) >= 3 and "--exchange".startswith(key):
                exchange = True
                no_clobber = False
            elif key not in (
                "--backup",
                "--verbose",
                "--strip-trailing-slashes",
                "--debug",
                "--context",
            ):
                # Unknown long flag: never assume no-clobber remains active.
                no_clobber = False
            continue
        if not ended and t.startswith("-") and len(t) > 1:
            flags.append(t)
            for idx, ch in enumerate(t[1:], start=1):
                if ch == "n":
                    no_clobber = True
                elif ch in ("f", "i", "u"):
                    no_clobber = False
                elif ch == "T":
                    no_target_dir = True
                elif ch == "t":
                    rest = t[idx + 1 :]
                    if rest:
                        target_dir = _mv_flag_path(w, rest, home)
                    elif i < len(args):
                        target_dir = args[i]
                        i += 1
                    else:
                        target_dir = Expanded(text="", empty=["missing -t value"], opaque=True)
                    break
                elif ch == "S":
                    rest = t[idx + 1 :]
                    if not rest and i < len(args):
                        i += 1
                    break
                elif ch not in "vbZh":
                    no_clobber = False
            continue
        if w.vanished:
            continue
        operands.append(w)
    if has_opaque_arg:
        no_clobber = False
    return operands, flags, target_dir, no_clobber, no_target_dir, exchange


def _no_clobber_new(dest: Expanded, flags: list[str], cwd: str | None) -> bool:
    """``cp -n``/``--no-clobber``/``--update=none`` onto a path that does not exist.

    Only then is the destination a pure creation. Any flag that can force a
    replacement (``-f``, ``-i`` — which may be answered yes —, ``-u``,
    ``--remove-destination``, another ``--update``) keeps it an overwrite, and
    so does an existing entry (a dangling symlink included), a directory
    (``cp`` writes INTO it), an opaque or globbed word, or an unknown cwd.
    """
    no_clobber = False
    for flag in flags:
        if flag in ("--no-clobber", "--update=none", "--update=none-fail"):
            no_clobber = True
        elif flag.startswith("--"):
            key = flag.partition("=")[0]
            if len(key) >= 3 and any(
                opt.startswith(key)
                for opt in ("--force", "--remove-destination", "--update", "--interactive")
            ):
                return False
        elif flag.startswith("-") and len(flag) > 1:
            for ch in flag[1:]:
                if ch in "fiu":
                    return False
                if ch == "n":
                    no_clobber = True
                if f"-{ch}" in _CP_FLAGS.values:
                    break
    if not no_clobber or dest.opaque or dest.pattern is not None or not dest.text:
        return False
    path, _ = _absolute(dest.text, cwd)
    return path is not None and not os.path.lexists(path) and not dest.text.endswith("/")


def _short_has(text: str, letter: str, spec: _Flags) -> bool:
    """Is ``-<letter>`` inside the short cluster ``text`` (before any value)?"""
    if not text.startswith("-") or text.startswith("--"):
        return False
    for c in text[1:]:
        if c == letter:
            return True
        if f"-{c}" in spec.values:
            return False  # the rest of the cluster is that flag's value
    return False


def _perl_inplace(args: list[Expanded]) -> list[Expanded]:
    if not any(_PERL_INPLACE_RE.match(w.text) for w in args):
        return []
    out = []
    script_seen = False
    skip = False
    for w in args:
        if skip:
            skip = False
            continue
        if w.text.startswith("-"):
            if re.match(r"^-[a-zA-Z]*[eE]$", w.text):
                skip = script_seen = True  # the next word is the program text
            continue
        if not script_seen:
            script_seen = True  # the first operand is the script file
            continue
        out.append(w)
    return out


def _git_writes(args: list[Expanded]) -> list[Expanded]:
    """The paths a (non-read-only) git call is known to WRITE.

    ``-C``/``--git-dir``/``--work-tree`` count as writes: a non-read-only
    subcommand there can rewrite any file of that tree (``checkout``,
    ``reset --hard``, ``apply``, ``stash pop``). Clone and worktree-add
    destinations are the resolver's creations, checked as writes in classify.
    """
    out: list[Expanded] = []
    chdirs: list[Expanded] = []
    rest = list(args)
    while rest and rest[0].text.startswith("-"):
        t = rest[0].text
        if t in ("-C", "--git-dir", "--work-tree", "--namespace") and len(rest) > 1:
            if t == "-C":
                chdirs.append(rest[1])
            if t != "--namespace":
                out.append(rest[1])
            rest = rest[2:]
            continue
        if t.startswith(("--git-dir=", "--work-tree=")):
            val = t.split("=", 1)[1]
            out.append(_sliced_expanded(rest[0], val, allow_temp=True))
        rest = rest[2:] if t == "-c" else rest[1:]
    if len(chdirs) > 1:
        # Compose consecutive ``-C`` flags for write/evidence checks too so
        # ``git -C "$PAD" -C "$EVIL" checkout`` cannot bypass ``_touch_reason``
        # by keeping ``$PAD`` literal and resolving ``$EVIL`` against cwd (S-1).
        out.extend(_compose_chdirs(chdirs))
    sub = rest[0].text if rest else ""
    tail = rest[1:]
    out += _flag_value(tail, "", "--output") + _flag_value(tail, "", "--output-directory")
    out += _flag_value(tail, "", "--prefix")  # checkout-index --prefix=<dir>/
    for k, w in enumerate(tail):
        t = w.text
        if t == "-o" and k + 1 < len(tail):
            out.append(tail[k + 1])
        elif t.startswith("-o") and len(t) > 2 and not t.startswith("--"):
            val = t[2:]
            out.append(_sliced_expanded(w, val, allow_temp=True))
    operands = [w for w in tail if not w.text.startswith("-")]
    if sub == "init":
        out += operands[-1:] or [Expanded(text=".")]
    elif sub == "bundle" and len(operands) >= 2 and operands[0].text == "create":
        out.append(operands[1])
    return out


_PERL_INPLACE_RE = re.compile(r"^-[lnpaesw0]*i")


def _tar_mode(args: list[Expanded]) -> str:
    """``extract`` / ``create`` / ``list`` for a tar argv (unknown → ``extract``,
    the writing reading, so a planter is never missed)."""
    skip = False
    for k, w in enumerate(args):
        t = w.text
        if skip:
            skip = False
            continue
        if t in ("--create", "--append", "--update"):
            return "create"
        if t == "--list":
            return "list"
        if t in ("--extract", "--get"):
            return "extract"
        if t in _TAR_VALUE_FLAGS:
            skip = True  # ``-C DIR`` / ``-f FILE``: the value is not a mode
            continue
        # A short cluster (``-czf``), or the dashless first word (``tar xf``).
        if (t.startswith("-") and not t.startswith("--")) or (k == 0 and t.isalpha()):
            letters = t.lstrip("-")
            # Letters after ``f``/``C``/``T``/``X`` in a cluster are its value.
            letters = re.split(r"[fCTX]", letters, maxsplit=1)[0]
            if "x" in letters:
                return "extract"
            if any(c in letters for c in "cru"):
                return "create"
            if "t" in letters:
                return "list"
    return "extract"


#: Programs whose sources the backstop may skip once ``_write_surface`` has
#: identified their destination (review R5 exemption (b)).
_COPY_FAMILY = frozenset({"cp", "gcp", "rsync", "zip", "tar", "gtar", "bsdtar"})
#: A path-looking run inside any word: absolute, ``~/``, ``$HOME``/``${HOME}``,
#: or a relative run containing ``/``. Deliberately over-matching.
_MENTION_RE = re.compile(
    r"(?:\$\{?HOME\}?|~|\.{1,2})?/[^\s'\"`;|&<>(){}]*"
    # A relative run may not start mid-word (``-st/abs`` is the absolute
    # ``/abs`` glued to a flag, not a relative ``-st/…``).
    # Its first component may itself be a glob (``lnk*/origin.json``,
    # ``*/x``): that spelling skipped the backstop (review round 8, MAJOR-2).
    r"|(?<![\w.~$*?\[\]-])[\w.*?\[][\w.*?\[\]-]*/[^\s'\"`;|&<>(){}]*"
)


_GLOB_CHARS = re.compile(r"[*?\[{]")
#: Basenames of the files the guard reads as evidence (``classify``'s
#: ``_EVIDENCE_FILES`` plus the ``guardrails/`` records).
_EVIDENCE_NAMES = (
    "origin.json",
    "transcript.jsonl",
    "asks.jsonl",
    "subagent-roster*",
    "created.sqlite",
    "removed.sqlite",
    "lineage.jsonl",
)


def _names_evidence(word: str) -> bool:
    """Could ``word`` be an evidence file's name? Case-insensitive, with
    sqlite's ``-wal``/``-shm``/``-journal`` side files, and in BOTH
    directions so a glob word (``ORIG*.json``) counts (review round 7)."""
    folded = word.casefold()
    for name in _EVIDENCE_NAMES:
        for candidate in (name, name + "-wal", name + "-shm", name + "-journal"):
            if hostpath.name_matches(folded, candidate) or hostpath.name_matches(candidate, folded):
                return True
    return False


def _literal_prefix(pattern: str) -> str:
    """The deepest directory of ``pattern`` above its first glob component."""
    parts = pattern.split("/")
    for k, part in enumerate(parts):
        if _GLOB_CHARS.search(part):
            return "/".join(parts[:k]) or "/"
    return os.path.dirname(pattern) or "/"


def _mentions(text: str) -> list[str]:
    """Every ``_MENTION_RE`` match in ``text``, under each reading of its paths."""
    first, *others = hostpath.mention_texts(text)
    found = _MENTION_RE.findall(first)
    for reading in others:
        found += [m for m in _MENTION_RE.findall(reading) if m not in found]
    return found


def _mention_path(raw: str, home: str, cwd: str | None) -> str | None:
    """An absolute, normalised spelling of a ``_MENTION_RE`` match, or None."""
    # A function, not ``home`` itself: ``re.sub`` reads a replacement STRING as
    # a template, and ``C:\\Users`` raised "bad escape \\U" there. The walk
    # caught it, so a ranking on Windows was only ever a crash report.
    text = hostpath.internal(re.sub(r"^\$\{?HOME\}?", lambda _match: home, raw))
    if text.startswith("~/"):
        text = home + text[1:]
    if not text.startswith("/"):
        if cwd is None:
            return None
        text = os.path.join(cwd, text)
    # Physically where it can be pinned (a ``..`` after a link lands where the
    # kernel puts it); the lexical spelling otherwise, as before.
    return (None if _GLOB_CHARS.search(text) else physical_path(text)) or os.path.normpath(text)


#: Anything that can make ``**`` recursive for this command (review round 9,
#: MAJOR-1): the word ``globstar`` (``shopt -s globstar``, ``bash -O
#: globstar``) and shells where ``**/`` recurses by default or by ``setopt``.
#: A bare ``-O`` is NOT here (round 10, MINOR-1): ``curl -O``/``gcc -O2``
#: would turn on the deep walk for ordinary cleanups and hit the cap.
#: Over-matching only costs a wider, still bounded, walk; a cap overflow
#: ranks HIGH, never CRITICAL.
_RECURSIVE_GLOB_RE = re.compile(r"globstar|\b(?:zsh|ksh|fish|setopt)\b")


def resolve_command(
    command: str,
    *,
    cwd: str | None,
    env: Mapping[str, str],
    home: str,
    scratchpad: str | None | _UnsetType = _UNSET,
) -> Resolution:
    """Every path ``command`` would destroy, resolved statically. Never runs it.

    INVARIANT (review R3, PR #3964): the loop-cd modelling (``do (`` peel,
    per-iteration cwd fan, later-unknown flags) may only ADD what a command
    is ranked against, never remove it. Three review waves in a row found a
    shape where the new model computed a cwd that dropped one iteration's
    real cwd, so a certain ``~/.local-operator`` delete fell from base's
    CRITICAL to LOW. Rather than chase shapes, when that modelling ran at all
    the command is walked a second time under the pre-PR model (``base``:
    no peel, no fan) and its targets, touches, blind words and opaque
    reasons are UNIONED into the result. Ranking is a maximum over those,
    so the result ranks at least as high as either model alone.
    ``created`` comes from the current model only: creation recording is
    what the fan exists for (``do (cd $r; git worktree add …)``), and
    ``provenance.commit_creations`` keeps only paths that really appeared.
    ``tests/unit/guardrails/test_loop_cd_never_lowers.py`` pins the
    invariant against base ``3bb7023``.
    """
    env = hostpath.environment(env)
    home = hostpath.internal(home)
    cwd = None if cwd is None else hostpath.internal(cwd)
    scratchpad = hostpath.internal(scratchpad) if isinstance(scratchpad, str) else scratchpad
    result = _walk_ranked(
        command, cwd=cwd, env=env, home=home, case_arms=False, scratchpad=scratchpad
    )
    if _CASE_WORD_RE.search(command):
        # Re-segmentation can change inferred assignments, directories and
        # definition positions. Preserve legacy rank facts (and its creation
        # evidence) rather than letting a newly seen arm lower the rank.
        arms = _walk_ranked(
            command, cwd=cwd, env=env, home=home, case_arms=True, scratchpad=scratchpad
        )
        _union_ranked(result, arms, rank_creations=True)
        # Only the selected-arm walk may set the argv fact. If it finds a
        # concrete rm operand the rank walks missed, rank that path too: an
        # unrelated arm's empty assignment must not hide a protected target.
        # The old facts remain a subset. No opaque/write guesses, creation
        # candidates or cleanup authority come from this supplemental walk.
        argv = _walk_once(
            command,
            cwd=cwd,
            env=env,
            home=home,
            model=_CwdModel(),
            inline_functions=bool(_MAY_DEFINE_FUNCTION_RE.search(command)),
            case_arms=False,
            case_argv=True,
            scratchpad=scratchpad,
        )
        argv_passes = [argv]
        if argv.reads_engaged:
            # Same twin as ``_walk_ranked``: the old reading's argv facts too.
            argv_passes.append(
                _walk_once(
                    command,
                    cwd=cwd,
                    env=env,
                    home=home,
                    model=_CwdModel(legacy_reads=True),
                    inline_functions=bool(_MAY_DEFINE_FUNCTION_RE.search(command)),
                    case_arms=False,
                    case_argv=True,
                    scratchpad=scratchpad,
                )
            )
        result.vanished_delete_operands = any(
            p.resolution.vanished_delete_operands for p in argv_passes
        )
        for argv_pass in argv_passes:
            for target in argv_pass.case_argv_targets:
                if target not in result.targets:
                    result.targets.append(target)
    return result


def _walk_ranked(
    command: str,
    *,
    cwd: str | None,
    env: Mapping[str, str],
    home: str,
    case_arms: bool,
    scratchpad: str | None | _UnsetType = _UNSET,
) -> Resolution:
    result = _walk_once(
        command,
        cwd=cwd,
        env=env,
        home=home,
        model=_CwdModel(),
        case_arms=case_arms,
        scratchpad=scratchpad,
    )
    if result.engaged:
        base = _walk_once(
            command,
            cwd=cwd,
            env=env,
            home=home,
            model=_CwdModel(base=True),
            case_arms=case_arms,
            scratchpad=scratchpad,
        )
        _union_ranked(result.resolution, base.resolution, rank_creations=case_arms)
    if result.reads_engaged:
        # The PR #5082 readings ran: union this pass as it read before them
        # (loop-cd modelling kept, see ``_CwdModel.legacy_reads``). With the
        # BASE pass above, this pass's facts are a superset of the old ones.
        legacy = _walk_once(
            command,
            cwd=cwd,
            env=env,
            home=home,
            model=_CwdModel(legacy_reads=True),
            case_arms=case_arms,
            scratchpad=scratchpad,
        )
        _union_ranked(result.resolution, legacy.resolution, rank_creations=case_arms)
    if _MAY_DEFINE_FUNCTION_RE.search(command):
        # Shell functions (see "Shell functions" above): bodies are walked
        # where they are CALLED in a separate pass. Union its path and opaque
        # rank facts so it cannot erase main's evidence (PR #4147 Q5: walking
        # bodies inside the main pass dropped CRITICAL to LOW).
        called = _walk_once(
            command,
            cwd=cwd,
            env=env,
            home=home,
            model=_CwdModel(),
            inline_functions=True,
            case_arms=case_arms,
            scratchpad=scratchpad,
        )
        _union_ranked(result.resolution, called.resolution, rank_creations=case_arms)
        # The legacy walk can see later segments of an uncalled definition as
        # commands or miss assignments made by a call. Let the function-aware
        # walk decide this fact for the whole command, including outside bodies.
        # A real target from another invocation cannot clear a vanished operand.
        vanished = called.resolution.vanished_delete_operands
        if called.reads_engaged:
            # Security round 1 S1: the called pass needs the same twin as the
            # main one. Without it a ``cd`` the new readings carried inside a
            # called body (``f(){ cd ~; time ( cd /tmp ); rm -rf .ssh; }; f``)
            # ranked the delete at the wrong directory: CRITICAL -> LOW.
            called_legacy = _walk_once(
                command,
                cwd=cwd,
                env=env,
                home=home,
                model=_CwdModel(legacy_reads=True),
                inline_functions=True,
                case_arms=case_arms,
                scratchpad=scratchpad,
            )
            _union_ranked(result.resolution, called_legacy.resolution, rank_creations=case_arms)
            # Either reading's vanished operand refuses (it only raises rank).
            vanished = vanished or called_legacy.resolution.vanished_delete_operands
        result.resolution.vanished_delete_operands = vanished
    return result.resolution


@dataclass
class _Pass:
    resolution: Resolution
    engaged: bool
    case_argv_targets: list[Target] = field(default_factory=list)
    #: A PR #5082 reading ran (``_CwdModel.reads_engaged``): union a twin.
    reads_engaged: bool = False


def _walk_once(
    command: str,
    *,
    cwd: str | None,
    env: Mapping[str, str],
    home: str,
    model: _CwdModel,
    inline_functions: bool = False,
    case_arms: bool = False,
    case_argv: bool = False,
    scratchpad: str | None | _UnsetType = _UNSET,
) -> _Pass:
    walker = _Walker(
        env,
        cwd,
        home,
        inline_functions=inline_functions,
        case_arms=case_arms,
        case_argv=case_argv,
        scratchpad=scratchpad,
    )
    # Raw text, not parsed words, so a nested ``bash -c``/``zsh -c`` string
    # counts too. Deliberately one-way: ``shopt -u globstar`` is ignored
    # because a wider walk only errs safe (review round 9, NIT-1).
    walker.result.globstar = bool(_RECURSIVE_GLOB_RE.search(command))
    token = _CWD_MODEL.set(model)
    try:
        walker.walk(command)
        if inline_functions:
            # ``trap NAME EXIT`` runs NAME's definition current at exit.
            walker._run_trapped_functions(0)
    except Exception as exc:  # noqa: BLE001 — a parser fault must not wave a call through
        walker.result.opaque_reasons.append(f"resolver error: {type(exc).__name__}")
    finally:
        _CWD_MODEL.reset(token)
    return _Pass(walker.result, model.engaged, walker.case_argv_targets, model.reads_engaged)


def _union_ranked(into: Resolution, extra: Resolution, *, rank_creations: bool = False) -> None:
    """Union path/opaque rank facts, not provenance or the invocation's argv fact."""
    if rank_creations:
        # Concrete supplementary creations can write protected evidence, but
        # only the primary walk is allowed to nominate ledger candidates.
        for creation in extra.created:
            if creation.path is not None:
                write = Target(path=creation.path, op="write", program=creation.kind)
                if write not in into.touched:
                    into.touched.append(write)
    # Two loops, one per element type, rather than one tuple of mixed pairs:
    # a heterogeneous tuple widens each pair to ``list[Target] | list[str]`` and
    # pyright then rejects the append. Same pairs, same order, same dedupe.
    for mine_t, theirs_t in ((into.targets, extra.targets), (into.touched, extra.touched)):
        for target in theirs_t:
            if target not in mine_t:
                mine_t.append(target)
    for mine_s, theirs_s in (
        (into.blind, extra.blind),
        (into.opaque_reasons, extra.opaque_reasons),
        (into.python_removals, extra.python_removals),
    ):
        for reason in theirs_s:
            if reason not in mine_s:
                mine_s.append(reason)
