"""Block unbounded shell searches and steer them to the search tools.

Why this exists
---------------
Agents routinely bypass the ``grep``/``glob`` tools and shell out to a raw
recursive search from the top of a repository, where it walks vendored trees
that no one wants searched. Measured on the operator's own live session
``1418a2d96931``::

    grep -rn "was replaced while this app was running" --include=*.ts .   # 41 s

run in a repo whose root holds ``node_modules`` (5.0 GB / 110 602 files),
``.git`` (2.8 GB) and ``.worktrees`` (5.6 GB) against a 662-file source tree.
The same search scoped to ``src/`` is 0.06 s, and the ``grep`` TOOL — which
already carries ripgrep, .gitignore semantics and a fixed prune set — is
faster still. Nothing routed the model to it.

What it does, and what it deliberately refuses to do
----------------------------------------------------
It *blocks with a suggestion*, and never rewrites the command. A rewrite has to
substitute a path back into arbitrary shell (arrays, ``<(...)``, heredocs,
``$'...'``, backticks); a rewrite that gets that wrong silently changes what the
agent asked for, which is worse than a refusal. A refusal is deterministic, says
why, and leaves full expression intact through an explicit escape hatch.

The predicate is narrow on purpose. A segment is blocked only when ALL of these
hold, so the legitimate shapes pass untouched:

1. its first word is a recursive-capable search binary
   (``grep egrep fgrep rg ripgrep ag ack find fd locate``) — ``git grep`` is
   exempt because it is structured and honours .gitignore — or a walker that
   needs no recursive flag at all (``du``, which descends by construction and
   with no operand starts at ``.``);
2. a recursive flag is present (``-r``/``-R``/bundled ``-rn``), or it is
   ``find``/``fd`` with a name/type/path predicate and no ``-maxdepth``;
3. the search *root* is unbounded: no path operand at all, or a path that is
   ``.``/``./``/``..``/``/``/``~``, a bare glob, an unresolved ``$VAR``/``$(...)``,
   a known-heavy directory (``node_modules``, ``.git``, ``out``, ...), the
   SESSION STORE (``~/.local-operator`` and its ``sessions`` subtree), or a
   REPOSITORY ROOT (a resolved directory holding ``.git`` or ``node_modules``
   as a direct child).

A single named file, a scoped directory (``grep -rn PATTERN src/``), a piped
stage that reads stdin (``... | grep -v node_modules``, ``... | rg PATTERN``) and
a quoted mention (``echo "grep -rn x ."``) all pass. So does ``find``/``fd``
against a NAMED directory (``find ~/Downloads -name '*.png'``) — the author chose
that scope — and, at an unbounded/store/repo root, any ``find``/``fd`` that is
SHALLOW or TIME-BOUNDED (``-maxdepth``, or ``-mmin``/``-mtime``/``-newer``):
``find ~/.local-operator/sessions -maxdepth 2 -name transcript.jsonl -mmin -720``
is the shape agents should write, so it passes. Those are exactly the
false-positive classes the tests pin, and the segment splitter is quote- and
escape-aware so shell syntax the model writes never reads as a second command.

The two new root classes exist because "a named directory is the author's own
scope" is true for ``~/Downloads`` and false for a checkout or the store: a walk
of either is the multi-minute query this guard family exists to stop, and the
store one has an API (the ``sessions`` tool, and the digest index behind
``/resume``) that answers the same question in milliseconds.

Escape hatch: prepend ``LOCAL_OPERATOR_ALLOW_UNBOUNDED_SEARCH=1`` to the command
to run it as written. That is a per-call grant read off the command itself, so
the agent keeps full expression without a config edit.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import SupportsIndex

#: The env var an agent sets inline to run an unbounded search as written.
ALLOW_ENV = "LOCAL_OPERATOR_ALLOW_UNBOUNDED_SEARCH"

#: Programs that search file contents or the filesystem recursively. ``git`` is
#: NOT here: ``git grep`` is matched separately and exempted, because it is
#: structured, revspec-bounded and honours .gitignore.
SEARCH_PROGRAMS = frozenset(
    {"grep", "egrep", "fgrep", "rg", "ripgrep", "ag", "ack", "find", "fd", "locate"}
)

#: Directory basenames that make a recursion expensive rather than useful. This
#: is the shell-side mirror of ``builtin._GREP_PRUNE_DIRS``, widened by the
#: build/vendor trees the greps in the wild actually hit.
HEAVY_DIRS = frozenset(
    {
        "node_modules",
        ".git",
        "out",
        "dist",
        "build",
        ".venv",
        "venv",
        "vendor",
        "target",
        "coverage",
        ".next",
        ".worktrees",
        ".tox",
        "__pycache__",
    }
)

#: Bundled short flags containing a recursive ``r``/``R`` (``-rn``, ``-rni``,
#: ``-R``, ``-ir``). ``--recursive`` is matched separately.
_RECURSIVE_SHORT_RE = re.compile(r"(?<![\w-])-[A-Za-z]*[rR][A-Za-z]*(?![\w-])")
_RECURSIVE_LONG_RE = re.compile(r"(?<![\w-])--recursive(?![\w-])")
#: A find/fd predicate that means "walk for these files" (as opposed to a bare
#: `find .`), paired with the absence of ``-maxdepth`` below.
_FIND_PREDICATE_RE = re.compile(r"(?<![\w-])-(?:name|iname|path|ipath|type|regex)(?![\w-])")
_MAXDEPTH_RE = re.compile(r"(?<![\w-])-maxdepth(?![\w-])")
#: A token that is only glob metacharacters (``*``, ``*.ts`` is NOT bare — it
#: has a stem — but ``*`` and ``**`` are).
_BARE_GLOB_RE = re.compile(r"^[*?]+$")
#: Leading ``NAME=value`` assignments on a segment.
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
#: An operand that never resolves to a concrete, bounded location: ``$VAR``,
#: ``$(...)``, a backtick substitution, or a brace expansion.
_UNRESOLVED_RE = re.compile(r"[`$]|\$\(")

#: Search programs that recurse BY DEFAULT, so the absence of a `-r` flag says
#: nothing about the scope. `rg`/`ag`/`ack` walk the cwd unless given a path;
#: `fd`/`locate` walk the cwd (fd) or the whole filesystem index (locate) with
#: no path at all. `find` is deliberately NOT here — `find` needs a path or its
#: own predicate to do anything, which the predicate branch below handles.
_IMPLICITLY_RECURSIVE = frozenset({"rg", "ripgrep", "ag", "ack"})

#: Walkers that are recursive with no path operand and must not be exempted as a
#: pipe filter: `fd`/`locate` always walk. `find` is added to this reasoning by
#: its own predicate branch rather than the flag scan.
_ALWAYS_RECURSIVE = frozenset({"fd", "locate"})

#: Programs that walk the tree BY CONSTRUCTION and have no recursive flag to
#: scan for. `du` sums disk usage as it descends and, given no operand at all,
#: starts at `.` exactly as `find` does — which is why it is a walker here and
#: not a plain command. Kept OUT of ``SEARCH_PROGRAMS`` (whose members all have a
#: recursion flag the classifier reads) and folded into :data:`ALL_PROGRAMS`
#: instead, so the shared predicates that *are* flag-driven never see it.
WALK_BY_CONSTRUCTION = frozenset({"du"})

#: Every program this guard's ROOT rules apply to. A root class (store, repo,
#: unbounded) is a property of the PATH, not of the program, so it is decided
#: once and shared by the whole family.
ALL_PROGRAMS = SEARCH_PROGRAMS | WALK_BY_CONSTRUCTION

#: ``fd``'s own spelling of a depth bound (``-d N``, ``--max-depth N``). Accepted
#: for ``fd`` ALONE: in GNU ``find``, ``-depth`` is post-order traversal — it
#: changes the ORDER of the walk, not its size, so accepting ``-d`` for `find`
#: would trade a refusal for a slower walk.
_FD_DEPTH_RE = re.compile(r"(?<![\w-])(?:-d|--max-depth)(?![\w-])")

#: A LITERAL duration, for the wrapper peel below (``timeout 300 find …``).
_DURATION_RE = re.compile(r"^\d+(?:\.\d+)?[smhd]?$")

#: Programs that run ANOTHER command, so the command word is theirs and not the
#: first word's. Without this the guards have a blind spot precisely where an
#: agent already knows it is about to be slow: `timeout 300 find / …`,
#: `sudo find / …`, `env X=1 grep -rn …` all read as their wrapper (review m2).
#: `bash -c`/`sh -c` are handled separately, because their argument is a COMMAND
#: STRING that has to be parsed again rather than skipped.
WRAPPER_WORDS = frozenset({"timeout", "sudo", "env", "time", "nice", "command", "nohup", "xargs"})

#: Short flags of a wrapper that take their value as the NEXT token, so the value
#: is not read as the command word (``timeout -s KILL 300 find …``).
_WRAPPER_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "timeout": frozenset({"s", "k"}),
    "sudo": frozenset({"u", "g", "p", "C", "h", "r", "t", "U", "D"}),
    "nice": frozenset({"n"}),
    "xargs": frozenset({"I", "n", "P", "s", "L", "a", "d", "E"}),
    # ``env -u NAME`` unsets NAME: without this the variable name read as the
    # program (field report 2026-11-12: ``env -u NODE_OPTIONS … python
    # run_bounded.py -- node <pad>/x.mjs`` was ranked as paths "handed to
    # NODE_OPTIONS", so the real program's read-only inputs hit the backstop).
    #
    # Every valued short flag of GNU env (``-u``/``-C``/``-a``) and BSD env
    # (``-u``/``-P``/``-L``/``-U``), not just ``-u``: with ``-C`` missing,
    # ``env -C /tmp rm -rf ~`` read ``/tmp`` as the program and the ``rm``
    # vanished (QA Q-3-1 on PR #3906). ``resolve._env_split`` reads this same
    # entry, so the wrapper peel and the ``-S`` finder cannot drift apart.
    "env": frozenset({"u", "C", "a", "P", "L", "U"}),
}

#: The same, spelled long and with a space rather than an ``=``.
_WRAPPER_LONG_VALUE_FLAGS = frozenset(
    {
        "--signal",
        "--kill-after",
        "--user",
        "--group",
        "--prompt",
        "--chdir",
        "--adjustment",
        "--max-args",
        "--max-lines",
        "--max-chars",
        "--delimiter",
        "--arg-file",
    }
)

#: Long value flags only ONE wrapper takes. ``env --unset NAME`` (field report
#: 2026-11-12) lives here, not in the shared table above: shared, it made
#: ``sudo --unset rm -rf ~/work`` peel ``rm`` away as a flag value (review F2
#: on PR #3906), though sudo rejects ``--unset``.
_WRAPPER_OWN_LONG_VALUE_FLAGS: dict[str, frozenset[str]] = {
    # ``--chdir`` is also in the shared table (sudo takes it); listed here too so
    # this entry is env's complete long-option vocabulary for ``_env_split``.
    "env": frozenset({"--unset", "--chdir", "--argv0"}),
}

#: Shells whose ``-c`` argument is a command string. Their inner text is parsed
#: with the SAME rules, recursively — the wrapper an agent reaches for to make a
#: loop carry an inline grant (review Q3/m2).
_SHELL_C_WORDS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "ash"})

#: The deepest a ``bash -c '…'`` chain is followed. Bounded because the nesting is
#: written by the model, not by us: a guard that recurses without a floor can be
#: made to recurse for as long as the command is long.
_MAX_PEEL_DEPTH = 3

#: The store's directory name and the env var that can relocate it. Deliberately
#: a literal rather than an import of ``local_operator.paths``: this module is a
#: leaf (stdlib only) so the guard can be reasoned about — and tested — without
#: the config layer, and ``paths.config_dir()`` resolves exactly these two terms.
STORE_DIRNAME = ".local-operator"
#: The subtree that actually holds conversations. The store class is scoped to it
#: (plus the root itself) rather than to the whole config root — see
#: :func:`_is_store_root`.
_SESSIONS_DIRNAME = "sessions"
CONFIG_DIR_ENV = "LOCAL_OPERATOR_CONFIG_DIR"
#: The agent's scratch tree. It lives UNDER the store (``sessions/<id>/scratchpad``
#: on this install, or wherever ``LOCAL_OPERATOR_SCRATCHPAD`` points), and it is
#: the one part of the store an agent is TOLD to work in — so it is exempt from
#: the store class rather than lumped in with the transcripts (review M4).
SCRATCHPAD_DIRNAME = "scratchpad"
SCRATCHPAD_ENV = "LOCAL_OPERATOR_SCRATCHPAD"
#: A store root written as a shell would spell it: ``~/.local-operator``,
#: ``$HOME/.local-operator`` or ``${HOME}/.local-operator``. Checked before the
#: unresolved rule so the STORE nudge (which names the `sessions` tool) is what
#: the model reads, instead of the generic unresolved-root one. The TAIL decides
#: whether it is the store: the root itself and ``sessions/`` are, and a smaller
#: child (``skills/``, ``attachments/``, the scratchpad) is not.
_STORE_STR_RE = re.compile(r"^(?:~|\$HOME|\$\{HOME\})/\.local-operator")

#: Where a heredoc opener's delimiter word starts: `<<EOF`, `<<-EOF`,
#: `<<'EOF'`, `<<"EOF"`. Only the START is matched here; the whole word is
#: read by :func:`heredoc_opener`. Words not starting like this (``<<\EOF``,
#: ``<<1``) are not treated as openers at all, so the lines after them stay
#: commands to every guard (stricter, and unchanged from before).
_HEREDOC_START_RE = re.compile(r"<<-?\s*(?=['\"]?[A-Za-z_])")

#: Bash metacharacters: an unquoted one ends the delimiter word.
_WORD_END = frozenset(" \t\n|&;()<>")

#: ``name[`` at the start of a word. Bash reads the brackets as an arithmetic
#: subscript (``<<`` inside is a shift) only when this word sits where an
#: assignment is accepted; :func:`lex` decides that from :class:`_CommandContext`.
_IDENT_BRACKET_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\[")

#: A word starting with ``[`` inside a compound assignment: ``x=([k]=v)``.
_OPEN_BRACKET_RE = re.compile(r"\[")

#: An assignment word (``x=``, ``x+=``, ``a[i]=``, ``a[i]+=``). At an
#: assignment position it keeps the next word in assignment position too
#: (``FOO=1 a[i]=2``).
_ASSIGNMENT_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\[.*\])?\+?=", re.DOTALL)

#: The word before a compound assignment's ``(``: ``x=(…)`` / ``x+=(…)``.
_COMPOUND_PREFIX_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=")

#: A redirection word (``>f``, ``2>&1``, ``<<E``). It does not change where the
#: next word sits; one that ends at its operator (``> f``) takes the next word
#: as its target.
_REDIRECTION_WORD_RE = re.compile(
    r"(?:[0-9]+|\{[A-Za-z_][A-Za-z0-9_]*\})?(?:&>>?|<<<|<<-?|<>|<&|>&|>>|>\||<|>)"
)

#: Reserved words after which bash still reads the next word as a command (so
#: also as an assignment): bash's ``reserved_word_acceptable``. Recognised only
#: when the word itself is in command position (``echo then`` is an argument).
_KEEPS_COMMAND_POSITION = frozenset(
    {
        "if",
        "then",
        "else",
        "elif",
        "fi",
        "do",
        "done",
        "while",
        "until",
        "!",
        "time",
        "{",
        "}",
        "esac",
        "coproc",
    }
)

#: Finds the characters :func:`_matching_paren` cares about.
_PAREN_SCAN_RE = re.compile(r"[\\'\"`()]")

#: Returned by :func:`heredoc_opener` for an opener whose delimiter word this
#: reader will not guess at (expansion syntax, a backslash, an unclosed quote).
HEREDOC_UNREADABLE = ""


def heredoc_opener(text: str, i: int) -> tuple[str, int] | None:
    """Read a heredoc opener at ``text[i] == '<'``: ``(delimiter, index_after)``.

    Returns None when ``text[i:]`` is not an opener this scanner recognises.
    Returns ``(HEREDOC_UNREADABLE, index_after_start)`` when it is one but the
    delimiter word cannot be read safely; callers must then FAIL CLOSED (treat
    the line as open/unresolvable and keep reading later lines as commands).

    Why the whole word (security review R1, PR #3962): the old regex stopped
    at the first non-identifier character, so ``<<E"O"F`` read as ``E``,
    ``<<'EO'F`` as ``EO``, ``<<EOF-x`` as ``EOF`` and ``<<'EOF'.x`` as ``EOF``.
    Bash's delimiter is the whole word after quote removal (``EOF``,
    ``EOF``, ``EOF-x``, ``EOF.x``), so a body could end at a line bash still
    reads as data — or, worse, run past the line where bash's body ends and
    swallow the commands after it (``rm -rf ~`` hidden as "heredoc data").

    Constraints: bash does no expansion on the delimiter, but ``$``, backticks
    and backslashes inside it are rare enough and subtle enough (``$'…'``,
    escapes) that this reader refuses them rather than modelling them.

    Extglob (security review round 2 R3, PR #3962): with ``shopt -s extglob``
    in effect bash reads ``E@(x)`` (also ``?( *( +( !(``) as ONE word, so its
    delimiter is ``E@(x)``, not the ``E@`` this loop stops at. Whether extglob
    is on cannot be known from the text, so the word is refused (fail closed);
    with extglob off the shape is a bash syntax error, so refusing costs
    nothing real.

    The returned word is stripped of outer whitespace (round 2 M2): readers
    compare it with ``line.strip()``, so a word ending in ``\r`` (CRLF text)
    or a quoted ``'EOF '`` could otherwise never match any line and would
    always fall to the unterminated path. Stripping both sides keeps the match
    a superset of bash's exact-line match: a body can only end EARLIER than
    bash ends it, never later. A word that is all whitespace is refused.
    """
    m = _HEREDOC_START_RE.match(text, i)
    if m is None:
        return None
    j = m.end()
    n = len(text)
    parts: list[str] = []
    while j < n and text[j] not in _WORD_END:
        ch = text[j]
        if ch in "'\"":
            close = text.find(ch, j + 1)
            if close == -1:
                return HEREDOC_UNREADABLE, m.end()
            inner = text[j + 1 : close]
            if ch == '"' and any(c in inner for c in "$`\\"):
                return HEREDOC_UNREADABLE, m.end()
            parts.append(inner)
            j = close + 1
            continue
        if ch in "$`\\":
            return HEREDOC_UNREADABLE, m.end()
        parts.append(ch)
        j += 1
    if j < n and text[j] == "(" and j > m.end() and text[j - 1] in "?*+@!":
        # An extglob group continues the word under `shopt -s extglob` (R3).
        return HEREDOC_UNREADABLE, m.end()
    delim = "".join(parts).strip()
    if not delim:
        return HEREDOC_UNREADABLE, m.end()
    return delim, j


@dataclass
class Lexed:
    """One pass of :func:`lex` over a command line.

    ``segments`` is what :func:`_split` returns. ``bodies[k]`` holds the
    heredoc bodies whose ``<<`` opener sits in segment ``k`` (in order).
    ``open`` is True when the text ends inside a quote, ``$(``, ``${``,
    ``$((``, backtick or a heredoc with no delimiter line — the segments are
    then a guess about text a shell would reject or keep reading.
    """

    segments: list[tuple[str, bool, str]]
    bodies: list[list[str]]
    open: bool
    #: Parallel to ``bodies``: True only for a retained duplicate whose entire
    #: owning substitution opens AND closes in this same segment. Consumers
    #: must still prove they recursively walk that substitution before omitting
    #: the duplicate; split/unclosed substitutions deliberately remain False.
    nested_bodies: list[list[bool]] = field(default_factory=list)


#: Frames of :func:`lex`'s context stack. A QUOTE frame suppresses operators,
#: comments and heredoc openers for everything above it on the stack.
_QUOTE_FRAMES = frozenset({"'", '"', "$'"})


class _FrameStack(list[str]):
    """:func:`lex`'s context stack, with running counts by frame kind.

    m4: asking "is any quote frame open?" by scanning the stack made every
    operator character O(depth); the counts keep each question O(1).
    """

    def __init__(self) -> None:
        super().__init__()
        self.quotes = 0
        self.subs = 0
        self.arith = 0
        #: Arithmetic frames :func:`lex` inferred from context (``((`` and an
        #: assignment subscript ``a[``) rather than read off an unambiguous
        #: ``$((``/``${``/``$[``. A ``<<`` they alone suppress marks the result
        #: ``open`` (see :func:`lex`'s design rule).
        self.guessed = 0
        self.segment = 0
        self.sub_owners: list[tuple[int, int]] = []
        self.closed_subs: dict[int, int] = {}
        self.next_sub = 0

    def _count(self, frame: str, step: int) -> None:
        if frame in _QUOTE_FRAMES:
            self.quotes += step
        elif frame in ("$(", "`"):
            self.subs += step
        elif frame in ("$((", "${", "$[", "((", "a["):
            self.arith += step
            if frame in ("((", "a["):
                self.guessed += step

    def append(self, frame: str) -> None:
        super().append(frame)
        self._count(frame, 1)
        if frame in ("$(", "`"):
            self.sub_owners.append((self.next_sub, self.segment))
            self.next_sub += 1

    def pop(self, index: SupportsIndex = -1) -> str:
        frame = super().pop(index)
        self._count(frame, -1)
        if frame in ("$(", "`"):
            owner, _start = self.sub_owners.pop()
            self.closed_subs[owner] = self.segment
        return frame


def _skip_quoted(command: str, j: int) -> int:
    """Index just past the quote opened at ``command[j]`` (``'``, ``"`` or a
    backtick), or -1 when it never closes. Backslash escapes count only in
    ``"`` and backticks, as in bash."""
    q = command[j]
    k = j + 1
    n = len(command)
    while k < n:
        c = command[k]
        if c == "\\" and q != "'":
            k += 2
            continue
        if c == q:
            return k + 1
        k += 1
    return -1


def _matching_paren(command: str, start: int, memo: dict[int, int | None]) -> int | None:
    """Index of the ``)`` that closes the ``(`` at ``command[start]``, or None.

    A plain text scan, the way bash's ``parse_matched_pair`` reads ``((`` before
    deciding between the arithmetic command and two nested subshells: quotes
    and backslash escapes are skipped, nested parentheses counted, and ``#``,
    ``<<`` and newlines are ordinary characters (bash 5.2.15 agrees:
    ``((cat # )`` closes at that ``)``).

    ``memo`` keeps every pair a scan resolves (None for a ``(`` that never
    closes). A later scan reaching an unquoted ``(`` already in it is in the
    same state the earlier scan was, so it jumps over the pair (or stops at an
    unclosed one) instead of rescanning: a text of many ``((`` costs one pass,
    not one pass per opener.
    """
    if start in memo:
        return memo[start]
    opens = [start]
    pos = start + 1
    while True:
        m = _PAREN_SCAN_RE.search(command, pos)
        if m is None:
            break
        j = m.start()
        c = command[j]
        if c == "\\":
            pos = j + 2
        elif c in "'\"`":
            pos = _skip_quoted(command, j)
            if pos == -1:
                break
        elif c == "(":
            if j in memo:
                close = memo[j]
                if close is None:
                    break
                pos = close + 1
            else:
                opens.append(j)
                pos = j + 1
        else:
            memo[opens.pop()] = j
            if not opens:
                return j
            pos = j + 1
    for o in opens:
        memo[o] = None
    return None


def _dparen_is_arith(command: str, i: int, memo: dict[int, int | None]) -> bool:
    """``command[i:i+2] == "(("`` is the arithmetic command, not two subshells.

    Bash's test (``parse_arith_cmd``): the inner ``(`` must close right before
    another ``)``. ``((x<<E))`` is arithmetic; ``((cat <<E) )`` is a subshell
    in a subshell, and its ``<<E`` a real heredoc (PR #5079 round 1, B2/S1a).
    """
    close = _matching_paren(command, i + 1, memo)
    return close is not None and command.startswith(")", close + 1)


class _CommandContext:
    """Where the next word sits in one command list, for :func:`lex`.

    One per command list (the top level, each ``$(…)``/backtick, a subshell
    ``(…)`` inside a substitution) and one per open compound assignment
    ``name=(…)``. It tracks just enough of bash's grammar to answer one
    question: is a word starting here in a position where bash accepts an
    assignment (``assignment_acceptable`` in bash's parse.y)? Only there does
    bash read ``name[…]`` as an arithmetic subscript; inside a compound list a
    word starting with ``[`` is one too. Everywhere else ``<<`` inside brackets
    is a heredoc opener.
    """

    __slots__ = (
        "assign",
        "begin",
        "case",
        "command",
        "compound",
        "depth",
        "function",
        "target",
        "word_assign",
        "word_command",
        "word_target",
    )

    def __init__(self, depth: int, *, compound: bool = False) -> None:
        #: ``len(stack)`` while this context is the innermost one in force.
        self.depth = depth
        self.compound = compound
        #: Next word is the command word (reserved words count).
        self.command = not compound
        #: Next word is in assignment position (command word, or after
        #: assignment words / redirections in front of it).
        self.assign = not compound
        #: Start index of the word being read, -1 between words.
        self.begin = -1
        self.word_command = False
        self.word_assign = False
        self.word_target = False
        #: The next word is a redirection's target (``> f``).
        self.target = False
        #: 0 none, 1 after ``case``, 2 after its subject, 3 in a pattern.
        self.case = 0
        #: After ``function``: the next word is the name.
        self.function = False

    def end_word(self, command: str, end: int) -> None:
        """Close the word ``command[begin:end]`` and move to the next position."""
        if self.begin == -1:
            return
        word = command[self.begin : end]
        self.begin = -1
        if self.compound or self.word_target:
            return
        redirection = _REDIRECTION_WORD_RE.match(word)
        if redirection is not None:
            # ``>f a[i]=1`` still assigns; ``> f`` takes the next word.
            self.target = redirection.end() == len(word)
            return
        if self.case == 1:
            self.case = 2
            return
        if self.case == 2:
            self.case = 3 if word == "in" else 0
            return
        if self.case == 3:
            if word == "esac":
                self.case = 0
                self.command = self.assign = True
            return
        if self.function:
            # ``function f { …``: the body after the name is a command list.
            self.function = False
            self.command = self.assign = True
            return
        if self.word_command and word in _KEEPS_COMMAND_POSITION:
            self.command = self.assign = True
            return
        if self.word_command and word == "case":
            self.case = 1
        elif self.word_command and word == "function":
            self.function = True
        elif self.word_assign and _ASSIGNMENT_WORD_RE.match(word):
            self.command = False
            return
        self.command = self.assign = False

    def separator(self, command: str, i: int) -> None:
        """An unquoted ``; | & newline`` at ``command[i]``."""
        if self.compound:
            return
        ch = command[i]
        if self.case in (1, 2) and ch == "\n":
            return
        if ch == ";" and command[i + 1 : i + 2] in (";", "&"):
            # ``;;`` / ``;&`` / ``;;&``: the next word is a case pattern.
            self.case = 3
        elif ch == "&" and command[i - 1 : i] == ";":
            return
        elif self.case == 3 and ch in "|\n":
            # Pattern alternation, or a pattern on its own line.
            return
        else:
            self.case = 0
        self.target = False
        self.command = self.assign = self.case != 3


def lex(command: str, *, keep_empty_case_terminators: bool = False) -> Lexed:
    """THE shell-line scanner shared by every bash guard (search, sleep, delete).

    One scanner on purpose. The guardrail review found, round after round,
    that a second hand-written scanner beside this one (a comment detector, a
    "does the text end inside a quote" check) disagreed with it — an apostrophe
    in a ``#`` comment hid every later line (R7-1); a ``$(`` opened inside
    double quotes was never closed (R8 M1); ``#`` after a space inside
    ``${…}`` was read as a comment (R8 m1). Every question about the line's
    structure — where segments end, which ``#`` is a comment, which ``<<``
    opens a heredoc, whether the text is complete — is answered here, from
    the same context stack, so the answers cannot disagree.

    Model (deliberately bash-like, not a full parser):
    - Context stack frames: ``'``, ``"``, ``$'`` (ANSI-C, ``\\`` escapes),
      ``$(``, ``$((``, ``${``, ``$[`` (legacy arithmetic, ``[`` nested in it),
      `````, plain ``(`` inside a substitution.
    - Operators ``; | & newline`` split segments unless a QUOTE frame is on the
      stack. Splitting inside an unquoted ``$(…)`` is kept on purpose: the
      search guard has always looked at a ``grep`` behind ``$(cd x; …``.
    - ``#`` starts a comment (to the newline) only with an EMPTY stack, at the
      start of a word (input start, or after unescaped whitespace or one of
      ``; & | (``).
    - ``((`` (the arithmetic COMMAND, alone or in ``for``/``if``/``while``)
      and an assignment subscript (``a[1<<2]=x``, ``a=([1<<2]=x)``) are
      arithmetic frames too: bash reads ``<<`` there as a shift, so the lines
      after it are commands, never heredoc data. ``((`` is one only when its
      inner ``(`` closes right before another ``)`` (bash's own test, see
      :func:`_matching_paren`); otherwise bash reads two subshells. A subscript
      is one only on a ``name[`` word in assignment position (command word,
      after assignment words) or a ``[`` word inside ``name=(…)``
      (:class:`_CommandContext`); ``echo a[…``, ``declare a[…`` are not.
    - ``<<WORD`` opens a heredoc only with no quote frame and outside
      ``$((``/``${``/``$[``/``((``/subscripts; its body is captured at the next
      newline and blanked from the segment text (data is never read as
      commands), the opener kept.
      An opener with no delimiter line leaves the text in place and marks the
      result ``open`` (fail closed).

    Design rule for every guess between "arithmetic" and "heredoc": the
    lexer may be unsure in ONE direction only. Reading heredoc data as
    commands is NOT safe: data can hold a second opener or an unbalanced
    quote that then hides a later line bash runs (PR #5079 round 1). So:
    - when it cannot prove arithmetic, it reads a heredoc (bash's rule for
      ``((`` and subscripts, applied only where it is sure);
    - when it cannot prove a heredoc, it marks the result ``open``: a ``<<``
      suppressed only by an inferred frame (``((``, a subscript), a ``<<``
      inside a compound assignment (bash: syntax error, the next lines run),
      an unclosed ``((``;
    - it never silently picks the reading that hides text. ``open`` makes the
      delete check treat the line as opaque (``resolve.py``'s delete-word
      check) rather than LOW.
    """
    segments: list[tuple[str, bool, str]] = []
    # Bodies keyed by the index of the segment holding their ``<<`` opener.
    owned: dict[int, list[str]] = defaultdict(list)
    body_owners: dict[int, list[tuple[int, int] | None]] = defaultdict(list)
    buf: list[str] = []
    stack = _FrameStack()
    # (delimiter, owning segment index, inside substitution, retain ownership)
    # for openers awaiting the next newline.
    pending: list[tuple[str, int, bool, bool, tuple[int, int] | None]] = []
    piped = False
    word_start = True
    unterminated_heredoc = False
    # Set when the lexer had to guess where bash's reading is not provable
    # (see the design rule above); it marks the result ``open``.
    unsure = False
    i = 0
    n = len(command)
    # A subscript frame only opens when a ``]`` exists later in the text, so
    # ``a[`` with no ``]`` anywhere never leaves the line ``open``. Computed
    # once: a per-word search would be O(n^2).
    last_rbracket = command.rfind("]")
    # Innermost last; the root is never popped.
    ctxs = [_CommandContext(0)]
    paren_memo: dict[int, int | None] = {}

    def quoted() -> bool:
        return stack.quotes > 0

    while i < n:
        stack.segment = len(segments)
        ch = command[i]
        top = stack[-1] if stack else None
        # Keep the command contexts in step with the frame stack: a ``$(`` or
        # backtick pushed last step starts a fresh command list; a popped
        # frame takes the contexts above it along.
        depth = len(stack)
        ctx = ctxs[-1]
        if ctx.depth != depth:
            while ctxs[-1].depth > depth:
                ctxs.pop()
            if top in ("$(", "`") and ctxs[-1].depth < depth:
                ctxs.append(_CommandContext(depth))
            ctx = ctxs[-1]
        # Unquoted, directly in this command list (not inside a quote,
        # ``${``, an arithmetic frame): here words and positions are tracked.
        at_command_level = depth == ctx.depth
        if at_command_level:
            if ch in " \t\n;|&()" and not (
                ch in "|&"
                and (
                    command[i - 1 : i] in ("<", ">")
                    or (ch == "&" and command[i + 1 : i + 2] == ">")
                )
            ):
                if ch == "(":
                    if command.startswith("((", i) and _dparen_is_arith(command, i, paren_memo):
                        pass  # the arithmetic command; the ``((`` frame below
                    elif (
                        ctx.begin != -1
                        and not ctx.compound
                        and _COMPOUND_PREFIX_RE.fullmatch(command, ctx.begin, i)
                    ):
                        # ``x=(`` / ``x+=(``: a compound assignment. The
                        # word ``x=(…)`` goes on after its ``)``. Outside an
                        # assignment position bash rejects it (syntax error).
                        ctxs.append(
                            _CommandContext(len(stack) + (1 if stack else 0), compound=True)
                        )
                    else:
                        # A subshell, a ``f()`` definition, a pattern's ``(``.
                        ctx.end_word(command, i)
                        if ctx.case != 3:
                            ctx.command = ctx.assign = True
                            ctx.target = False
                            if stack:
                                ctxs.append(_CommandContext(len(stack) + 1))
                elif ch == ")":
                    ctx.end_word(command, i)
                    if ctx.compound:
                        if not stack:
                            ctxs.pop()  # a framed one pops with its ``(``
                    else:
                        # bash's reserved_word_acceptable(')'): a case arm's
                        # body, a function body; anything else is an error.
                        ctx.case = 0
                        ctx.command = ctx.assign = True
                        ctx.target = False
                else:
                    ctx.end_word(command, i)
                    if ch not in " \t":
                        ctx.separator(command, i)
            elif ch == "\\" and command[i + 1 : i + 2] == "\n":
                pass  # a line continuation: bash removes it, the word goes on
            elif ctx.begin == -1 and not (ch == "#" and not stack and word_start):
                ctx.begin = i
                ctx.word_command = ctx.command
                ctx.word_assign = ctx.assign and not ctx.target
                ctx.word_target = ctx.target
                ctx.target = False
        if top == "'":
            buf.append(ch)
            if ch == "'":
                stack.pop()
            i += 1
            continue
        if ch == "\\" and top != "'":
            buf.append(command[i : i + 2])
            i += 2
            word_start = False
            continue
        if top == "$'":
            buf.append(ch)
            if ch == "'":
                stack.pop()
            i += 1
            continue
        if top == '"':
            buf.append(ch)
            if ch == '"':
                stack.pop()
            elif command.startswith("$((", i):
                stack.append("$((")
                buf.append("((")
                i += 3
                continue
            elif command.startswith("$(", i) or command.startswith("${", i):
                stack.append(command[i : i + 2])
                buf.append(command[i + 1])
                i += 2
                continue
            elif ch == "`":
                stack.append("`")
            i += 1
            continue
        # Unquoted at this level (empty stack, or inside $( ${ $(( ` or "(").
        if ch == "#" and not stack and word_start:
            nl = command.find("\n", i)
            i = n if nl == -1 else nl
            continue
        if ch in ("'", '"'):
            stack.append(ch)
            buf.append(ch)
            i += 1
            word_start = False
            continue
        if command.startswith("$'", i):
            stack.append("$'")
            buf.append("$'")
            i += 2
            word_start = False
            continue
        if command.startswith("$((", i):
            stack.append("$((")
            buf.append("$((")
            i += 3
            word_start = False
            continue
        if command.startswith("((", i):
            # The arithmetic command ``((x=1<<E))`` (alone, ``for ((``, ``if
            # ((``, a case arm): bash reads ``<<`` in it as a shift, so a
            # heredoc misread here blanked the following lines as data while
            # bash ran them. ``$((`` was consumed above. Only when bash's own
            # look-ahead says arithmetic: ``((cat <<E) )`` is two subshells
            # around a REAL heredoc, and reading its data as commands let a
            # second opener or a quote in it hide a later line (round 1 B2).
            if _dparen_is_arith(command, i, paren_memo):
                stack.append("((")
                buf.append("((")
                i += 2
                word_start = False
                continue
            if _matching_paren(command, i + 1, paren_memo) is None:
                # Never closed: bash stops at end of input looking for ``)``.
                # Neither reading is provable, so the result is open.
                unsure = True
            # Otherwise two subshells: this ``(`` is read as one, and the
            # next is looked at again (``(((x)))`` is ``(`` + ``((x))``).
        if at_command_level and ctx.begin == i and i < last_rbracket:
            # An array subscript, read by bash as arithmetic (``<<`` a
            # shift): a ``[`` word inside ``x=(…)``, or ``name[`` where an
            # assignment is accepted (``a[1<<E]=3``, ``FOO=1 a[…]=2``, after
            # ``;``/``then``/``!``). Not an ordinary argument (``echo a[…``,
            # ``ls […``) nor a declaration builtin's (``declare a[…``,
            # ``local a[…``): there bash opens a heredoc at ``<<`` (round 1
            # B1/S1b-c). ``$(…)`` and quotes inside stay their own frames, so
            # a ``]`` in them does not end it.
            m = (
                (_OPEN_BRACKET_RE if ctx.compound else _IDENT_BRACKET_RE).match(command, i)
                if ctx.compound or ctx.word_assign
                else None
            )
            if m is not None:
                stack.append("a[")
                buf.append(m.group())
                i = m.end()
                word_start = False
                continue
        if command.startswith("$[", i):
            # Legacy arithmetic ``$[1<<2]`` (round 2 M1, PR #3962): its ``<<``
            # is a shift, exactly like ``$((``; reading it as a heredoc opener
            # let a later ``E]`` line "close" a body bash never opened.
            stack.append("$[")
            buf.append("$[")
            i += 2
            word_start = False
            continue
        if command.startswith("$(", i) or command.startswith("${", i):
            stack.append(command[i : i + 2])
            buf.append(command[i : i + 2])
            i += 2
            word_start = False
            continue
        if ch == "`":
            if top == "`":
                stack.pop()
            else:
                stack.append("`")
            buf.append(ch)
            i += 1
            word_start = False
            continue
        if top == "${" and ch == "}":
            stack.pop()
            buf.append(ch)
            i += 1
            continue
        if top in ("$((", "((") and command.startswith("))", i):
            stack.pop()
            buf.append("))")
            i += 2
            continue
        if top in ("$[", "[", "a[") and ch in "[]":
            # A subscript ``$[a[1]<<2]`` nests ``[``; only the matching ``]``
            # ends the arithmetic.
            if ch == "[":
                stack.append("[")
            else:
                stack.pop()
            buf.append(ch)
            i += 1
            continue
        if ch == "(" and stack:
            stack.append("(")
        elif ch == ")" and top in ("$(", "("):
            stack.pop()
        elif ch == ")" and top == "((":
            # A lone ``)`` closing ``((``: the look-ahead said arithmetic but
            # the frames disagree here. Keep the stack balanced (one ``(``
            # still open) and, per the design rule, mark the result open.
            stack.pop()
            stack.append("(")
            unsure = True
        if command.startswith("<<<", i):
            buf.append("<<<")
            i += 3
            word_start = False
            continue
        if ch == "<" and command.startswith("<<", i) and stack.arith:
            # A shift, not an opener. If only an inferred frame (``((``, a
            # subscript) says so, a wrong inference would read real heredoc
            # data as commands: mark the result open (backstop, round 1 S1).
            if stack.arith == stack.guessed and heredoc_opener(command, i) is not None:
                unsure = True
        elif (
            ch == "<"
            and command.startswith("<<", i)
            and at_command_level
            and ctx.compound
            and heredoc_opener(command, i) is not None
        ):
            # ``x=(v <<E``: bash rejects a redirection in a compound list
            # (syntax error) and runs the following lines; no heredoc. The
            # lines stay commands and the result is open.
            unsure = True
            buf.append("<<")
            i += 2
            word_start = False
            continue
        elif ch == "<" and command.startswith("<<", i):
            opener = heredoc_opener(command, i)
            if opener is not None and opener[0] == HEREDOC_UNREADABLE:
                # An opener whose delimiter we cannot read: no body is
                # skipped (its lines stay commands) and the line is open.
                unterminated_heredoc = True
            elif opener is not None:
                delim, end = opener
                sub_owner = stack.sub_owners[0] if stack.sub_owners else None
                pending.append((delim, len(segments), stack.subs > 0, not quoted(), sub_owner))
                buf.append(command[i:end])
                i = end
                word_start = False
                continue
        if ch == "\n" and pending:
            # Bodies start after this newline, one per opener, in order.
            pos = i + 1
            resume = i
            captured: list[tuple[str, int, bool, bool, tuple[int, int] | None]] = []
            ok = True
            for delim, owner, in_sub, retain_owned, sub_owner in pending:
                lines: list[str] = []
                found = False
                while pos <= n:
                    end = command.find("\n", pos)
                    line = command[pos : end if end != -1 else n]
                    if line.strip() == delim:
                        resume = end if end != -1 else n
                        pos = resume + 1
                        found = True
                        break
                    lines.append(line)
                    if end == -1:
                        break
                    pos = end + 1
                if not found:
                    ok = False
                    break
                captured.append(("\n".join(lines), owner, in_sub, retain_owned, sub_owner))
            pending = []
            if ok:
                if any(in_sub for _b, _o, in_sub, _r, _s in captured):
                    # R9-1: an opener inside ``$(…)``/backticks belongs to the
                    # command INSIDE the substitution (``x="$(bash <<EOF …)"``),
                    # not to the outer segment. Keep the body text inline so
                    # the substitution carries it to whoever walks it; it is
                    # still skipped here, so its newlines never split segments.
                    # Inside the substitution the delimiter line's newline is
                    # not a segment boundary either, so it is consumed too.
                    resume = min(resume + 1, n) if stack.subs else resume
                    buf.append(command[i:resume])
                else:
                    buf.append(" ")
                for body, owner, in_sub, retain_owned, sub_owner in captured:
                    # R10: an unquoted substitution can split before its shell
                    # stage; that piece has no opening substitution to recurse
                    # into. Retain its owned body as well as the inline text.
                    if not in_sub or retain_owned:
                        owned[owner].append(body)
                        body_owners[owner].append(sub_owner)
                # Otherwise resume AT the newline ending the last delimiter
                # line, so it still ends the segment.
                i = resume
                continue
            # No delimiter: keep the text so it is still read (fail closed).
            unterminated_heredoc = True
        if (
            ch in "|&"
            and not quoted()
            and (
                (buf and buf[-1] in "<>")
                or (ch == "&" and command[i + 1 : i + 2] == ">" and buf[-1:] != ["&"])
            )
        ):
            # Part of a redirection, not an operator: ``>|`` (clobber),
            # ``2>&1`` / ``<&3`` (fd duplication) and ``&>`` (both streams).
            # Splitting there cut ``echo x >| FILE`` into ``echo x >`` and a
            # stage named ``FILE``, so the file's write was never seen
            # (guardrail round 2, Q6: "every redirection form").
            buf.append(ch)
            word_start = False
            i += 1
            continue
        if ch in ";|&\n" and not quoted():
            # Collapse runs (``&&``, ``||``) and note a single ``|`` pipe.
            j = i
            while j < n and command[j] == ch:
                j += 1
            text = "".join(buf).strip()
            op = command[i:j] if ch != "\n" else "\n"
            # A case arm can end after a newline already flushed its body.
            # Only the case-aware consumer needs that separator on its own.
            if text or (keep_empty_case_terminators and op == ";;"):
                segments.append((text, piped, op))
            buf = []
            piped = ch == "|" and (j - i) == 1
            i = j
            word_start = True
            continue
        buf.append(ch)
        word_start = ch in " \t\n;&|("
        i += 1
    text = "".join(buf).strip()
    if text:
        segments.append((text, piped, ""))
    while ctxs[-1].depth > len(stack):
        ctxs.pop()
    return Lexed(
        segments=segments,
        bodies=[owned.get(k, []) for k in range(len(segments))],
        # A compound assignment still open at the end is bash's "unexpected
        # EOF" error: the lines read inside it are a guess.
        open=bool(stack) or bool(pending) or unterminated_heredoc or unsure or ctxs[-1].compound,
        nested_bodies=[
            [
                sub is not None and sub[1] == k and stack.closed_subs.get(sub[0]) == k
                for sub in body_owners.get(k, [])
            ]
            for k in range(len(segments))
        ],
    )


def _segments(command: str) -> list[tuple[str, bool]]:
    """Split ``command`` into flat command segments.

    Returns ``(text, consumes_stdin)`` per segment. ``consumes_stdin`` is True
    when the segment follows a single ``|`` (a pipe), which means it reads the
    previous stage's stdout — no path-based dedicated tool can replace a stream
    filter, so such a segment is never a block candidate.

    Splitting is quote- and escape-aware: a ``;``/``|``/``&`` inside quotes or
    behind a backslash is content, not an operator. The boundary is registered
    on the SEGMENTS so a piped downstream stage is distinguishable from a fresh
    command after ``&&``/``;``/``||``/``&``/newline.
    """
    return [(text, piped) for text, piped, _ in _split(command)]


def _split(command: str) -> list[tuple[str, bool, str]]:
    """:func:`_segments` plus the operator run that ENDED each segment.

    The third field is ``"&"``, ``"&&"``, ``";"``, ``"|"``, ``"||"``, ``"\\n"``
    (a run of newlines collapses to one) or ``""`` for the last segment. The
    search guard never needs it; ``sleep_guard`` does, because a segment ended
    by a single ``&`` runs in the background of the shell and blocks nothing —
    which is the one fact about a ``sleep`` that decides whether it holds the
    tool call. One splitter serves both guards so they cannot disagree about
    where a command ends.
    """
    return lex(command).segments


def _strip_env_assignments(segment: str) -> tuple[str, dict[str, str]]:
    """Drop leading ``NAME=value`` assignments; return them and the remainder.

    Only leading assignments are environment: once the first non-assignment
    word appears, later ``a=b`` tokens are operands. Values are unquoted so the
    caller can read the escape hatch off the command itself.
    """
    assigns: dict[str, str] = {}
    rest = segment.lstrip()
    while True:
        m = _ENV_ASSIGN_RE.match(rest)
        if not m:
            break
        name = rest[: m.end() - 1]
        value, after = _read_word(rest[m.end() :])
        assigns[name] = value
        rest = after.lstrip()
        if not rest:
            break
    return rest, assigns


def _read_word(text: str) -> tuple[str, str]:
    """Read one shell word, returning ``(unquoted_value, remainder_after_word)``."""
    out: list[str] = []
    quote: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            if ch == quote:
                quote = None
            elif ch == "\\" and quote == '"' and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            else:
                out.append(ch)
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            out.append(text[i + 1])
            i += 2
            continue
        if ch.isspace():
            break
        out.append(ch)
        i += 1
    return "".join(out), text[i:]


def _unquote(token: str) -> str:
    """Strip surrounding quotes from an already-whole token."""
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    return token


def _program(segment: str) -> str | None:
    """The command word of a segment, unquoted, path-stripped and wrapper-peeled.

    ``/usr/bin/rg`` -> ``rg``; ``timeout 300 find`` -> ``find``. The peel is what
    closes the wrapper blind spot (review m2) — see :func:`_peel`.
    """
    program, _rest = _peel(segment)
    return program


def _peel(segment: str) -> tuple[str | None, str]:
    """``(command word, text after it)`` with leading wrappers dropped.

    Both guards read the command word, and both were reading the WRAPPER's: an
    agent that writes ``timeout 300 find / …`` — which is what it does when it
    suspects the search is slow — got a clean bill of health. The peel skips a
    wrapper and its own flags, values and assignments, so the word that is
    classified is the one that walks.

    Best-effort by construction, and the failure mode is the OLD behaviour
    (returning the wrapper word), never a block: an unparseable wrapper chain
    returns what it has.
    """
    remainder, _assigns = _strip_env_assignments(segment)
    text = remainder or segment
    word, rest = _read_word(text)
    for _ in range(_MAX_PEEL_DEPTH + 1):
        literal = _unquote(word).strip()
        if literal not in WRAPPER_WORDS:
            return (os.path.basename(literal) or None), rest
        rest = rest.lstrip()
        value_flags = _WRAPPER_VALUE_FLAGS.get(literal, frozenset())
        while True:
            token, after = _read_word(rest)
            if not token:
                return None, ""
            spelling = _unquote(token)
            if spelling.startswith("-") and spelling != "-":
                takes_value = (
                    (len(spelling) == 2 and spelling[1] in value_flags)
                    or spelling in _WRAPPER_LONG_VALUE_FLAGS
                    or spelling in _WRAPPER_OWN_LONG_VALUE_FLAGS.get(literal, ())
                )
                rest = after.lstrip()
                if takes_value:
                    _value, rest = _read_word(rest)
                    rest = rest.lstrip()
                continue
            if _DURATION_RE.match(spelling) or ("=" in spelling and not spelling.startswith("=")):
                # A bare duration is `timeout`'s; an assignment is `env`'s. Both
                # are the wrapper's own arguments, never the command word.
                rest = after.lstrip()
                continue
            word, rest = token, after
            break
    return None, ""


def _shell_c_inner(segment: str, *, depth: int = 0) -> str | None:
    """The command string inside ``bash -c '…'`` / ``sh -c '…'``, or ``None``.

    The wrapper whose argument is a COMMAND rather than a target: skipping it
    would hide the loop behind the shell's own name, which is both the natural
    way to write a compound command and the only way to hang an inline grant on
    one (review Q3). Bounded by :data:`_MAX_PEEL_DEPTH`.
    """
    if depth > _MAX_PEEL_DEPTH:
        return None
    remainder, _assigns = _strip_env_assignments(segment)
    text = remainder or segment
    word, rest = _read_word(text)
    literal = _unquote(word).strip()
    if os.path.basename(literal) not in _SHELL_C_WORDS:
        return None
    rest = rest.lstrip()
    while True:
        token, after = _read_word(rest)
        spelling = _unquote(token)
        if not token:
            return None
        if spelling in ("-c", "--command"):
            inner, _tail = _read_word(after.lstrip())
            inner = inner.strip()
            return inner or None
        if not spelling.startswith("-"):
            # `bash script.sh` — a SCRIPT, not a command string. Nothing to parse.
            return None
        rest = after.lstrip()


_HOME_VAR_RE = re.compile(r"(?:\$\{HOME\}|\$HOME(?=/|$))")
_TMPDIR_VAR_RE = re.compile(r"(?:\$\{TMPDIR\}|\$TMPDIR(?=/|$))")
_CMD_SUB_RE = re.compile(r"`|\$\(")
_FOR_LOOP_RE = re.compile(r"\bfor\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+([^;\n]+)")
_SIMPLE_VAR_PATH_RE = re.compile(
    r"^\$(?:([A-Za-z_][A-Za-z0-9_]*)|\{([A-Za-z_][A-Za-z0-9_]*)\})(/.*)?$"
)


def _expand_known_env(path: str) -> str:
    """Expand ``$HOME``/``${HOME}`` (to ``~``) and ``$TMPDIR``/``${TMPDIR}``
    (when set in ``os.environ``) before unresolved-variable checks.

    Mapping ``$HOME`` to ``~`` ensures bare ``$HOME`` / ``$HOME/`` stays blocked
    as unbounded while ``$HOME/Library/Caches`` resolves cleanly to
    ``<home>/Library/Caches`` and ``$HOME/.local-operator`` stays classified as
    the session store.
    """
    out = _HOME_VAR_RE.sub("~", path)
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir:
        out = _TMPDIR_VAR_RE.sub(lambda _: tmpdir.rstrip("/") or "/", out)
    return out


def _is_file_like(path: str) -> bool:
    """Does the final segment read as a FILENAME rather than a directory?

    A single named file is never a tree walk, even under a heavy directory:
    ``grep -rn foo build/notes.txt`` and ``grep -rn foo .worktrees/wt/src/x.py``
    read one file, and the fleet reads worktrees by path every day (review M1).
    Recognised by a filename suffix on the last segment, or by a best-effort
    ``os.path.isfile`` check so existing extensionless files (``Makefile``,
    ``Dockerfile``, ``LICENSE``) never look like directory walks.
    """
    p = _expand_known_env(_unquote(path).strip())
    parts = [seg for seg in re.split(r"[/\\]", p) if seg and seg != "."]
    if not parts:
        return False
    last = parts[-1]
    if bool(re.search(r"\.[A-Za-z0-9]{1,6}$", last)) and not last.startswith("."):
        return True
    resolved = _resolve(p)
    if resolved is not None:
        try:
            return os.path.isfile(resolved)
        except OSError:
            return False
    return False


def _is_unbounded_root(path: str) -> bool:
    """Is ``path`` a root that reaches the whole tree rather than a part of it?

    This is the STRING rule only — the store and repository classes are decided
    by :func:`_classify_root`, which calls this last so an existing verdict is
    never lost to a probe.
    """
    p = _expand_known_env(_unquote(path).strip())
    if not p or _UNRESOLVED_RE.search(p):
        # No path, or one that does not resolve here ($VAR, $(...), backticks):
        # what it points at cannot be vouched for, so it is treated as unbounded.
        return True
    if p in (".", "./", "..", "../", "/", "~", "~/"):
        return True
    if _BARE_GLOB_RE.match(p):
        return True
    parts = [seg for seg in re.split(r"[/\\]", p) if seg and seg != "."]
    if not parts:
        return True
    # A filename is read, not walked — never a tree walk whatever it sits in.
    if _is_file_like(p):
        return False
    return any(part in HEAVY_DIRS for part in parts)


def _resolve(path: str) -> str | None:
    """Best-effort absolute path for a CONCRETE operand, or ``None``.

    Known environment roots (``$HOME``, ``$TMPDIR``) are expanded first via
    :func:`_expand_known_env`; other ``$VAR``/``$(...)``/backtick roots return
    ``None`` so the unresolved rule keeps them. Nothing here raises — a path
    this layer cannot even make absolute is simply not a candidate for the
    filesystem probes below.
    """
    p = _expand_known_env(_unquote(path).strip())
    if not p or _UNRESOLVED_RE.search(p):
        return None
    try:
        return os.path.abspath(os.path.expanduser(p))
    except Exception:  # noqa: BLE001 — a path this layer cannot read is not a block
        return None


def _store_roots() -> tuple[str, ...]:
    """This machine's session-store roots, most specific first.

    Resolved per call rather than cached: the env var is read from the
    environment on every call by ``paths.config_dir()`` too, and a session can
    set it inline — a cached root would then classify the store as bounded for
    the rest of the process. ``STORE_DIRNAME`` mirrors ``paths.DEFAULT_CONFIG_DIRNAME``;
    the two-term resolution (override, else ``$HOME``) mirrors ``paths.config_dir()``.
    """
    roots: list[str] = []
    override = os.environ.get(CONFIG_DIR_ENV)
    if override:
        roots.append(os.path.abspath(os.path.expanduser(override)))
    roots.append(os.path.join(os.path.expanduser("~"), STORE_DIRNAME))
    return tuple(roots)


def _is_store_root(path: str) -> bool:
    """Does ``path`` name the part of the store that holds conversations?

    NARROW ON PURPOSE (review M4). What this class exists for is the TRANSCRIPT
    store: a walk of it is the multi-minute query, and the `sessions` tool answers
    the same question in milliseconds. Everything else under the store root is an
    ordinary directory an agent may reasonably search — ``skills/``,
    ``attachments/``, ``agents/``, ``logs/``, the config file itself — and every
    one of those PASSED before this class existed, so classing the whole root
    would be a regression dressed as a guard.

    So: the store root itself, and anything under ``<root>/sessions/``, with the
    one exemption the agent is TOLD to work in — ``sessions/<id>/scratchpad/**``,
    including the directory itself, and wherever ``LOCAL_OPERATOR_SCRATCHPAD``
    points. A single named FILE is never a tree walk and passes, as it does under
    a heavy directory.
    """
    p = _unquote(path).strip()
    if not p or _is_file_like(p):
        return False
    if _is_scratchpad_path(p):
        return False
    literal = _STORE_STR_RE.match(p)
    if literal is not None:
        # A spelling we cannot resolve ($HOME): the TAIL decides, exactly as the
        # resolved arm does — the root itself and `sessions/` are the store, and
        # a smaller child is not.
        tail = [seg for seg in p[literal.end() :].split("/") if seg]
        return not tail or tail[0] == _SESSIONS_DIRNAME
    resolved = _resolve(p)
    if resolved is None:
        return False
    for root in _store_roots():
        if resolved == root:
            return True
        if _is_under(resolved, os.path.join(root, _SESSIONS_DIRNAME)):
            return True
    return False


def _is_under(path: str, root: str) -> bool:
    """Is ``path`` the root itself, or inside it? Path-component exact."""
    return path == root or path.startswith(root + os.sep)


def _scratchpad_roots() -> tuple[str, ...]:
    """Where ``LOCAL_OPERATOR_SCRATCHPAD`` points, when the variable is set.

    Read per call rather than cached, like the store roots: a session sets it, and
    a cached value would keep exempting a tree the current command is not in.
    """
    root = os.environ.get(SCRATCHPAD_ENV)
    if not root:
        return ()
    try:
        return (os.path.abspath(os.path.expanduser(root)),)
    except Exception:  # noqa: BLE001 — an unreadable var is simply not a root
        return ()


def _is_scratchpad_path(path: str) -> bool:
    """Is this the agent's own scratch tree rather than the transcript store?

    Three spellings, because all three reach a real scratch read: the literal
    ``$LOCAL_OPERATOR_SCRATCHPAD`` the harness prints at an agent, its resolved
    path, and the ``sessions/<id>/scratchpad`` shape the store uses by default.
    """
    if path.startswith(f"${SCRATCHPAD_ENV}") or path.startswith(f"${{{SCRATCHPAD_ENV}}}"):
        # The env spelling is the scratch tree exactly when the variable IS set;
        # with it unset the unresolved rule still decides, which is the honest
        # answer for a path this process cannot see.
        return bool(os.environ.get(SCRATCHPAD_ENV))
    resolved = _resolve(path)
    if resolved is None:
        return False
    for root in _scratchpad_roots():
        if _is_under(resolved, root):
            return True
    for root in _store_roots():
        sessions = os.path.join(root, _SESSIONS_DIRNAME)
        if not _is_under(resolved, sessions) or resolved == sessions:
            continue
        parts = resolved[len(sessions) + 1 :].split(os.sep)
        if len(parts) >= 2 and parts[1] == SCRATCHPAD_DIRNAME:
            return True
    return False


def _is_repo_root(path: str) -> bool:
    """Does ``path`` resolve to a checkout whose walk hits vendored trees?

    The probe is BEST-EFFORT and its failure mode is "not a repo", which is the
    whole safety property: a path that is absent, is a file, or cannot be
    stat'd falls back to the string rules and is never itself a reason to block.
    A guard that refused a command because ``os.path.isdir`` raised would start
    blocking legitimate searches on a host with an unreadable mount or a
    dangling symlink, which is a worse failure than missing one repo root.
    """
    resolved = _resolve(path)
    if resolved is None:
        return False
    try:
        if not os.path.isdir(resolved):
            return False
        # `.git` is a DIRECTORY in a normal checkout and a FILE in a linked
        # worktree, so it is tested with exists(); node_modules is a directory
        # or it is not the tree the exclusion list is about.
        return os.path.exists(os.path.join(resolved, ".git")) or os.path.isdir(
            os.path.join(resolved, "node_modules")
        )
    except OSError:
        return False


def _classify_root(path: str) -> str | None:
    """The class of an unbounded root (``store``/``repo``/``unbounded``), else None.

    STRING rules first, then the filesystem probe. The order is what keeps the
    MESSAGE honest: ``du -sh ~`` is an unbounded root because the author wrote
    ``~``, not because this host happens to have a checkout under it, and a
    message that called it "a repository root" was simply wrong (review m3).
    The probe may only ever ADD a class, never relabel one the string rules
    already reached.
    """
    if _is_scratchpad_path(path):
        # BOUNDED, not merely unclassed: the scratch spelling is often a `$VAR`,
        # which the unresolved rule below would otherwise call unbounded — and the
        # whole point of the exemption is that the tree an agent is TOLD to work
        # in is searchable (review M4).
        return None
    if _is_store_root(path):
        return "store"
    if _is_unbounded_root(path):
        return "unbounded"
    if _is_repo_root(path):
        return "repo"
    return None


def _is_depth_bounded(rest: str, program: str) -> bool:
    """Is this find-family walk bounded by DEPTH?

    Depth is the only bound that makes a walk smaller. A time filter does not:
    ``find`` still visits and stats every entry and filters afterwards, so
    ``-mmin``/``-mtime``/``-newer`` prune the OUTPUT, not the walk — measured on
    the real store, same predicate, ``find ~/.local-operator/sessions -name
    transcript.jsonl -mmin -720`` took 41.7 s against 2.3 s with ``-maxdepth 2``
    (review M3, and ``-atime``/``-ctime``/``-anewer`` are "older than" filters
    that select MORE of the tree, not less). So the relaxation is depth-only, and
    the measured shape still passes because it carries ``-maxdepth`` too.
    """
    if _MAXDEPTH_RE.search(rest):
        return True
    return program == "fd" and bool(_FD_DEPTH_RE.search(rest))


@dataclass(frozen=True)
class _Reason:
    """Why a segment is blocked, plus the advice that fits THAT class.

    A dataclass rather than a bare string because the class decides the fix: a
    repo-root grep wants the `grep` tool, a store-root walk wants the `sessions`
    tool, and `du` wants `df`. One flat message would either say nothing useful
    or name a tool that does not do the job (`grep` cannot replace `du`).
    """

    text: str
    advice: tuple[str, ...]
    allow_env: str = ALLOW_ENV


_VAR_ASSIGN_ANY_RE = re.compile(r"(?:^|[;\n|&(\s])([A-Za-z_][A-Za-z0-9_]*)=")


def _glob_base_prefix(item: str) -> str | None:
    """If ``item`` contains glob metacharacters, return the literal directory
    prefix before the first globbed path segment (or ``None`` if no glob)."""
    if not any(ch in item for ch in "*?["):
        return None
    leading_slash = item.startswith("/")
    parts = [seg for seg in item.split("/") if seg]
    prefix_parts: list[str] = []
    for seg in parts:
        if any(ch in seg for ch in "*?["):
            break
        prefix_parts.append(seg)
    if not prefix_parts:
        return "/" if leading_slash else ""
    joined = "/".join(prefix_parts)
    return f"/{joined}" if leading_slash else joined


def _safe_for_loop_vars(command: str) -> set[str]:
    """Variables bound by ``for <var> in <list>`` loops in ``command`` where
    EVERY binding of ``<var>`` is safe (no ``/``, ``~``, ``.``, ``..``, root
    glob, unresolved variable/command substitution, or session store) and the
    variable is not reassigned via ``var=...``."""
    safe: set[str] = set()
    unsafe: set[str] = set()
    for match in _FOR_LOOP_RE.finditer(command):
        var = match.group(1)
        items = _words(match.group(2))
        if not items:
            unsafe.add(var)
            continue
        ok = True
        for raw in items:
            item = _expand_known_env(_unquote(raw).strip())
            if (
                not item
                or _UNRESOLVED_RE.search(item)
                or ".." in re.split(r"[/\\]", item)
                or _BARE_GLOB_RE.match(item)
                or item.startswith(".*")
                or _du_root_class(item, loop_vars=set()) is not None
            ):
                ok = False
                break
            prefix = _glob_base_prefix(item)
            if (
                prefix is not None
                and prefix
                and _du_root_class(prefix, loop_vars=set()) is not None
            ):
                ok = False
                break
        if ok:
            safe.add(var)
        else:
            unsafe.add(var)
    for assign in _VAR_ASSIGN_ANY_RE.finditer(command):
        unsafe.add(assign.group(1))
    return safe - unsafe


def _du_root_class(path: str, *, loop_vars: set[str]) -> str | None:
    """Narrow root classification for ``du`` only.

    Unlike recursive content searches (``grep``/``rg``), measuring disk usage
    on ``HEAVY_DIRS`` (``target``, ``node_modules``, ``.worktrees``, ``.venv``,
    ``build``, ``dist``), named repository roots, ``$HOME/<subdir>``,
    ``$TMPDIR``, regular files, and safe ``for``-loop variables is the exact
    purpose of ``du``. Only bare/relative/filesystem/home roots, the session
    store, and unresolved command substitutions or unbound variables stay
    blocked.
    """
    p = _unquote(path).strip()
    if not p or _CMD_SUB_RE.search(p):
        return "unbounded"
    expanded = _expand_known_env(p)
    if _is_scratchpad_path(expanded):
        return None
    m = _SIMPLE_VAR_PATH_RE.match(expanded)
    if m is not None:
        var = m.group(1) or m.group(2)
        tail = m.group(3) or ""
        if (
            var in loop_vars
            and not _UNRESOLVED_RE.search(tail)
            and ".." not in re.split(r"[/\\]", tail)
        ):
            return None
        return "unbounded"
    if _UNRESOLVED_RE.search(expanded):
        return "unbounded"
    if _is_store_root(expanded):
        return "store"
    if expanded in (".", "./", "..", "../", "/", "~", "~/") or _BARE_GLOB_RE.match(expanded):
        return "unbounded"
    return None


def _search_reason(segment: str, *, full_command: str = "") -> _Reason | None:
    """The reason this segment is an unbounded search, or None if it is fine."""
    # `_peel` consumes the env assignments, the command word and any wrapper
    # chain, so `timeout 300 find /` is judged as `find` and its operands are read
    # from the text AFTER the word that walks (review m2).
    program, rest = _peel(segment)
    if program is None:
        return None
    if program in WALK_BY_CONSTRUCTION:
        return _walker_reason(program, segment, full_command=full_command)
    if program not in SEARCH_PROGRAMS:
        return None
    if not rest.strip():
        # Bare `grep` with no arguments reads stdin / errors — not a tree walk.
        return None

    if program in _IMPLICITLY_RECURSIVE or program in _ALWAYS_RECURSIVE:
        # Enumeration flags (`--files`, `--type-list`) list what WOULD be
        # searched — a cheap listing, never a walk. `--files-with-matches`/`-l`
        # is NOT one of them: it searches content and prints filenames, so it
        # still walks (round 2, M-b). (`fd`/`locate` have no such flag; the scan
        # is harmless.)
        for word in _words(rest):
            if _RG_ENUMERATION_RE.match(word):
                return None
        recursive = True
    else:
        recursive = bool(_RECURSIVE_SHORT_RE.search(rest) or _RECURSIVE_LONG_RE.search(rest))
    is_find = program in ("find", "fd", "locate")
    if not recursive and not is_find:
        return None

    # Operand tokens after the pattern: flags and their arguments are skipped.
    paths = _path_operands(rest, program)

    if is_find:
        # The FIND FAMILY is judged on its roots first, because a DEPTH bound makes
        # an otherwise unbounded root acceptable — and that decision has to happen
        # BEFORE the predicate rule below, or a bounded walk with no `-maxdepth`
        # spelled the predicate's way would still be refused.
        roots = paths or ["."]
        for root in roots:
            cls = _classify_root(root)
            if cls is None:
                continue
            if _is_depth_bounded(rest, program):
                return None
            return _Reason(
                text=_root_text(program, root, cls, walking=True), advice=_advice("find", cls)
            )
        # Every root is BOUNDED — the author named a scope, and at a named scope
        # the existing predicate rule already said this is fine (`find ~/Downloads
        # -name '*.png'` is a legitimate bounded search). No new block is added
        # here: the depth rule above only ever RELAXES what the root classes would
        # otherwise refuse, it never refuses a named root.
        return None

    if not recursive:
        return None
    # Every candidate root is classified, not just string-matched: the store and
    # repository classes are decided by a probe, and a grep rooted at either is
    # the walk this guard exists to stop.
    for root in paths or ["."]:
        cls = _classify_root(root)
        if cls is None:
            continue
        return _Reason(
            text=_root_text(program, root, cls, walking=False),
            advice=_advice("grep", cls),
        )
    return None


def _walker_reason(program: str, segment: str, *, full_command: str = "") -> _Reason | None:
    """The du-shaped arm: a walker with no recursive flag and no depth escape.

    ``du`` measures disk usage, so it uses its own narrow root check
    (:func:`_du_root_class`) instead of grep's ``HEAVY_DIRS`` / repo-root
    rules: measuring ``target``, ``node_modules``, ``.worktrees``, named repo
    roots, ``$HOME/<subdir>``, ``$TMPDIR``, files, and safe ``for``-loop
    variables is allowed, while bare/unbounded roots, the session store, and
    unresolved substitutions stay blocked.
    """
    _, rest = _peel(segment)
    if not rest.strip():
        # `du` with no operand: walks the cwd.
        return _Reason(
            text=_root_text(program, ".", "unbounded", walking=True), advice=_advice("du", None)
        )
    paths = _path_operands(rest, program) or ["."]
    loop_vars = _safe_for_loop_vars(full_command) if program == "du" and full_command else set()
    for root in paths:
        cls = _du_root_class(root, loop_vars=loop_vars) if program == "du" else _classify_root(root)
        if cls is None:
            continue
        return _Reason(text=_root_text(program, root, cls, walking=True), advice=_advice("du", cls))
    return None


#: How each root class reads in a refusal. `the session store` is spelled out
#: rather than left as the raw path because the useful information is WHICH
#: store the walk would read, not the string the model already typed.
_ROOT_WORDS = {
    "store": "the session store",
    "repo": "a repository root",
    "unbounded": "an unbounded root",
}


def _root_text(program: str, root: str, cls: str | None, *, walking: bool) -> str:
    kind = _ROOT_WORDS.get(cls or "unbounded", "an unbounded root")
    verb = "walks" if walking else "recurses from"
    return f"`{program}` {verb} {kind} ({root})"


#: The advice bullets, kept as named constants because the same sentence is
#: quoted in tests and in the AGENTS.md inventory — a copy that drifted would be
#: a second definition of what the escape hatch is called.
_GREP_TOOL_BULLET = (
    "use the `grep` tool — it is recursive, honours .gitignore, prunes those "
    "trees, and is far faster (glob for filename patterns);"
)
_NARROW_BULLET = "narrow the path, e.g. `grep -rn PATTERN src/` instead of `.`;"
_SESSIONS_BULLET = (
    "search the stored conversations with the `sessions` tool (its stored-session "
    "search and `peek`) or the `/resume` picker — both read a digest index, not "
    "every transcript, so the answer arrives in milliseconds;"
)
_BOUND_BULLET = (
    "bound the walk: `find ... -maxdepth N` or a time filter (`-mmin -60`), or use "
    "the `glob` tool for a filename pattern;"
)
_DU_BULLET = (
    "scope it, e.g. `du -sh <dir>` (add `-d 1` to keep the reporting shallow) "
    "rather than a whole tree;"
)
_DF_BULLET = "use `df -h` for filesystem headroom — it answers that without walking anything."


def _advice(family: str, cls: str | None) -> tuple[str, ...]:
    """The actionable bullets for a refusal, by tool family and root class.

    The STORE class leads with the `sessions` tool in every family: it is the
    only advice that answers the question the walk was asked, and for `du` it is
    the only one that is about conversations at all. The family then decides
    what else is true — `grep`/`glob` for content search, `df` for sizes, and
    never `grep` for `du`, which no search tool can replace.
    """
    store = cls == "store"
    if family == "du":
        return (_SESSIONS_BULLET, _DU_BULLET, _DF_BULLET) if store else (_DU_BULLET, _DF_BULLET)
    if family == "find":
        return (_SESSIONS_BULLET, _BOUND_BULLET) if store else (_BOUND_BULLET,)
    return (
        (_SESSIONS_BULLET, _GREP_TOOL_BULLET, _NARROW_BULLET)
        if store
        else (
            _GREP_TOOL_BULLET,
            _NARROW_BULLET,
        )
    )


#: Short flags that take a value as the NEXT token; that token is not a path.
#: NOT `g P E w l L` — for grep those select the engine or flip a boolean and
#: consume nothing, so listing them made `grep -rn -E 'a|b' src/` swallow the
#: pattern and lose `src/` (review B1). The set is deliberately small and every
#: member is a flag whose value is genuinely a separate token.
_FLAGS_WITH_VALUE = frozenset({"e", "f", "m", "A", "B", "C", "d", "D", "t"})
_LONG_FLAGS_WITH_VALUE_RE = re.compile(
    r"^--(?:include|exclude|exclude-dir|include-dir|glob|iglob|type|max-depth|maxdepth|depth|"
    r"max-count|context|after-context|before-context|regexp|file|label|encoding|color|colour)="
)

#: Long ENUMERATION flags: they LIST rather than search content, so they are
#: never a content walk. `--files` lists project files (our `glob` replaces it);
#: `--type-list` prints the regex-type table. `--files-with-matches` (`-l`) is
#: deliberately NOT here — it still SEARCHES content and prints filenames, so
#: `rg -l NEEDLE .` walks the tree (review round 2, M-b).
_RG_ENUMERATION_RE = re.compile(r"^--(?:files|type-list)$")


def _short_flag_bundle(bundle: str) -> tuple[bool, bool]:
    """Parse a short-flag bundle (the text after ``-``) left to right.

    Returns ``(consumes_next_token, supplies_pattern)``. A short flag's value is
    the REST OF THE TOKEN when anything follows it (``-efoo`` -> value ``foo``,
    ``-m5`` -> value ``5``), and the NEXT token only when the flag is the last
    character (``-e`` / ``-m``). Getting this wrong is what left `grep -rn -efoo
    src/` refused (review round 2, M-a): the inline value was ignored, the
    pattern was lost, and `src/` was read as the pattern.
    """
    for idx, ch in enumerate(bundle):
        if ch in _FLAGS_WITH_VALUE:
            rest = bundle[idx + 1 :]
            return (rest == "", ch in ("e", "f"))
    return (False, False)


def _path_operands(rest: str, program: str) -> list[str]:
    """Operand tokens that look like search roots (not flags, not the pattern).

    Best-effort by design and biased toward *not* finding a path: a token that
    could be a flag argument is skipped, and a flag that takes a value consumes
    the next token. ``include``/``type``/``glob`` filter arguments are never
    roots.

    The pattern is the first bare word UNLESS it arrived via ``-e``/``-f``/
    ``--regexp``/``--file``, in which case the first bare word is already a
    path — the distinction that made `grep -rn -e P src/` look like an unbounded
    search (review B1, QA Q1).
    """
    words = _words(rest)
    out: list[str] = []
    if not words:
        return out
    # The pattern is the first non-flag word for grep-family and for `fd`/`locate`
    # (both take `PATTERN [PATH...]`), unless a pattern flag supplied it. `find`
    # takes no pattern, so its first bare word is already a path — and `du` is
    # the same shape as `find`: every bare word it takes is a PATH, so treating
    # its first word as a pattern would swallow `du -sh src` and read it as
    # "no operand, walks the cwd".
    skip_next = False
    pattern_consumed = program in ("find", "du")
    for raw in words:
        if skip_next:
            skip_next = False
            continue
        if raw == "--":
            continue
        if raw.startswith("--"):
            # `--include=...` carries its value inline; a bare `--type` consumes
            # the next token. `--regexp`/`--file` supply the PATTERN, so they
            # also mark the pattern consumed.
            if "=" in raw:
                name, _, _val = raw.partition("=")
                if name in ("--regexp", "--file"):
                    pattern_consumed = True
                continue
            name = raw[2:]
            if name in ("regexp", "file"):
                pattern_consumed = True
                skip_next = True
                continue
            if _LONG_FLAGS_WITH_VALUE_RE.match(raw + "=") or name in (
                "include",
                "exclude",
                "exclude-dir",
                "include-dir",
                "glob",
                "iglob",
                "type",
                "max-count",
                "context",
                "after-context",
                "before-context",
                "label",
                "encoding",
                "color",
                "colour",
                "max-depth",
                "maxdepth",
                "depth",
            ):
                skip_next = True
            continue
        if raw.startswith("-") and len(raw) > 1:
            # A short-flag bundle. `-e`/`-f` supply the pattern; any other
            # value-taking flag's INLINE tail (>1 char follows) is its value.
            consumes_next, supplies_pattern = _short_flag_bundle(raw[1:])
            if supplies_pattern:
                pattern_consumed = True
            if consumes_next:
                skip_next = True
            continue
        # A bare word: the pattern unless it was supplied by a flag.
        if not pattern_consumed:
            pattern_consumed = True
            continue
        out.append(_unquote(raw))
    return out


def _words(segment: str) -> list[str]:
    """Split a segment into shell words, keeping quotes so a quoted path stays one word."""
    out: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            elif ch == "\\" and quote == '"' and i + 1 < n:
                buf.append(segment[i + 1])
                i += 2
                continue
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch.isspace():
            if buf:
                out.append("".join(buf))
                buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    if buf:
        out.append("".join(buf))
    return out


def _is_git_grep(segment: str) -> bool:
    """True for ``git grep …`` / ``git -c … grep …`` — structured and exempt."""
    words = _words(segment)
    for idx, w in enumerate(words):
        if w == "git":
            return "grep" in words[idx + 1 : idx + 4]
    return False


#: Programs that read STDIN instead of walking when they are the downstream of a
#: pipe and no path operand is given. `rg` filters stdin (verified: `printf x |
#: rg needle` prints the stdin line); `grep -r` does NOT — it still recurses the
#: cwd — which is why this is a per-program set and not a blanket pipe exemption
#: (review M2).
_STDIN_FILTER_PROGRAMS = frozenset({"rg", "ripgrep", "ag", "ack"})

#: Programs that walk the filesystem for FILES rather than searching content
#: stdin. A piped `find`/`fd`/`locate` still walks, so it is never exempted as a
#: stream filter.
_WALK_PROGRAMS = frozenset({"find", "fd", "locate"})


def check_search_interception(
    command: str,
    *,
    enabled: bool = True,
    block_unbounded: bool = True,
    _depth: int = 0,
) -> str | None:
    """Return a block message when ``command`` is an unbounded search, else None.

    ``enabled=False`` disables the check entirely; ``block_unbounded=False``
    leaves the caller to warn-and-run rather than refuse. The inline
    ``LOCAL_OPERATOR_ALLOW_UNBOUNDED_SEARCH`` grant is read per SEGMENT, so an
    agent can grant it to one command without a config change.

    ``bash -c '…'``/``sh -c '…'`` are PARSED, not skipped (review m2/Q3): the
    argument is a command string, so it is checked with these same rules — the
    wrapper is how a compound command is written, and it must not be a way to
    hide one. The grant on the wrapping segment carries into the inner command,
    which is what makes ``ALLOW=1 bash -c '<search>'`` the working form for it.
    """
    if not enabled or _depth > _MAX_PEEL_DEPTH:
        return None
    for segment, piped in _segments(command):
        if _is_git_grep(segment):
            continue
        stripped, assigns = _strip_env_assignments(segment)
        if not stripped:
            continue
        inner = _shell_c_inner(stripped)
        if inner is not None:
            if _truthy(assigns.get(ALLOW_ENV)):
                continue
            nested = check_search_interception(
                inner,
                enabled=enabled,
                block_unbounded=block_unbounded,
                _depth=_depth + 1,
            )
            if nested is not None:
                return nested
            continue
        program = _program(stripped)
        if piped and program in _STDIN_FILTER_PROGRAMS and not _has_path_operand(stripped):
            # A ripgrep stage with no path operand reads the previous stage's
            # stdout — a stream filter no file-search tool can replace, so it is
            # exempt. This is deliberately NOT a blanket pipe exemption: a piped
            # `grep -r` and a piped `find` still walk the cwd, and a piped stage
            # that names a path walks that path (review M2).
            continue
        # The inline grant is read PER SEGMENT, so it applies to the command the
        # agent wrote and never leaks to another. The process-environment arm is
        # deliberately NOT consulted: an inherited value would make the grant
        # silently global and invisible in the transcript (review m1).
        if _truthy(assigns.get(ALLOW_ENV)):
            continue
        reason = _search_reason(stripped, full_command=command)
        if reason is None:
            continue
        return _block_message(reason, command, blocked=block_unbounded)
    return None


def _has_path_operand(segment: str) -> bool:
    """Does this segment name a path for the search tool to walk?

    Used only to decide whether a PIPED stage is a stream filter or a real walk:
    `... | grep -v node_modules` has no operand, `cat f | grep -rn p .` does.
    """
    program, rest = _peel(segment)
    if program is None or program not in SEARCH_PROGRAMS:
        return False
    return bool(_path_operands(rest, program))


def _truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() not in ("", "0", "false", "no", "off")


def _block_message(reason: _Reason, command: str, *, blocked: bool) -> str:
    """The refusal, stated so the model can act on it rather than guess.

    ``command`` is accepted for the caller's symmetry and deliberately unused:
    echoing the command back would put a credential the model typed into a second
    place for no gain, and the model already knows what it asked for.
    """
    del command
    verb = "blocked" if blocked else "warning"
    lines = [
        f"{verb}: {reason.text} — a recursive search from the repository root "
        "walks vendored and generated trees (node_modules, .git, out) that will "
        "not contain the answer, and has taken tens of seconds where a scoped "
        "search takes milliseconds.",
        "Do one of:",
    ]
    lines.extend(f"  - {item}" for item in reason.advice)
    lines.append(f"  - to run it exactly as written, prefix it with `{reason.allow_env}=1`.")
    return "\n".join(lines)
