"""Raw-text tripwire for shell expansions the delete walker does not examine.

WHY (stopgap): ``resolve.py``'s walker models the common substitution and
process-substitution positions, but several shell expansion constructs still
hide a body it never walks — a substitution in an input/read-write/fd-dup or
here-string redirect word, a backtick body ending in a separator, a
substitution inside ``$(( ))`` arithmetic or an array subscript, ``exec``
re-pointing a descriptor a later shell reads, an interpreter fed generated
text, and an unparenthesised ``case`` arm inside a substitution. A delete
hidden in one of them ranked LOW and ran without a judge. Until the general
expansion-body walk lands (``docs/design/guard-expansion-walk.md``),
:func:`scan` answers two coarse questions about the RAW text and
``classify_bash`` raises a LOW verdict to HIGH when both are yes. It only
ever raises LOW; it never lowers a tier.

Data refinements (measured against benign twins, the committed corpus and a
day of real calls; see the PR that added this file):

* Bodies of QUOTED heredocs (``<<'EOF'``/``<<"EOF"``) that no shell reads
  are data, so they are removed before either question is asked; a body a
  shell consumes is code and stays (:func:`without_quoted_heredoc_data`).
  Their boundaries and owners come from
  :func:`~local_operator.tools.search_guard.lex` — the one structural
  scanner every bash guard shares — not from a regex: a regex boundary
  missed bodies whose quotes nest inside a substitution.
* An array subscript counts only when it HOLDS a substitution
  (``a[$(…)]``), not whenever a substitution sits near ``[[``/``test``.
* ``case`` counts only when a delete-capable word sits INSIDE a
  ``case … esac`` span and a substitution opens before it: a complete
  ``$(case a in a) echo;; esac)`` beside an ordinary ``rm -f x`` leaves
  the delete where the walker already ranks it, so it stays LOW.

NOT covered (declared open; they belong to the general expansion-body walk),
because a raw-text stopgap guards against accidents, not adversaries:

* Trap action strings, for every trap condition (``EXIT``, ``ERR``,
  ``DEBUG``, ``RETURN`` and signals). ``trap`` is deliberately no trigger
  here (literal or built at run time): the ordinary ``X=$(mktemp -d
  TEMPLATE); trap 'rm -rf -- "$X"' EXIT`` cleanup would rank HIGH, because a
  templated mktemp path has no freshness proof even inline. Covering traps
  needs that proof carried into a trap walk.
* Deliberately disguised command names (quote-split, escaped, brace-built or
  variable-built spellings of a delete command): the delete-word test reads
  the literal text.
* Generated or encoded text with no literal delete word, and subscripts
  built at run time (concatenated, ``printf -v``, ANSI-C brackets).
* A quoted heredoc's body written to a file (or stored in a variable) and
  run by a shell later, in this call or another: its own reader is not a
  shell (the resolver's write-then-run gap, review P2).

The construct patterns deliberately over-approximate (they also match inside
quotes): a false match costs a judge call only when a delete-capable word is
present as well, and the measured rate of that on real calls is well under 1%.

LINEAR TIME (review S5): the pass runs on every LOW verdict, synchronously on
the event loop, so no pattern here may backtrack across the text. There are
no repeat that can backtrack (alternatives start with different characters,
nested repeats are possessive), no lookahead that scans to the end of the
text (``a construct with a substitution LATER`` compares a first offset with
a last offset, each found in one pass), every per-match scan ends at a
delimiter the next match starts after, and the heredoc consumer check reads
each segment once. ``test_expansion_tripwire`` pins a
100 KB adversarial input and a 100 KB base64 echo under 2x the base pass.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from local_operator.guardrails import hostpath
from local_operator.guardrails.resolve import (
    _DELETE_WORD_RE,
    _NON_SHELL_CONSUMERS,
    _PSUB_OK,
    _psub_scan,
    _stage_program,
)
from local_operator.tools.search_guard import lex

#: The judge-facing reason's fixed part. Generic on purpose: it names the
#: construct KINDS (:data:`KINDS`), never a spelling from the command.
REASON = "potential unexamined shell expansion"

#: Generic description of each construct kind, for the judge prompt and the
#: preview. No command text is ever echoed. The arithmetic and shell checks
#: compare offsets across the whole call, not nesting or data flow.
KINDS: dict[str, str] = {
    "backtick": "a backtick command substitution",
    "arithmetic": "an arithmetic opener before a substitution",
    "redirect_word": "a substitution in a redirect target word",
    "exec_redirect": "exec re-pointing a descriptor for reading",
    "shell_fed": "a possible shell name or builtin (eval, source, .) before generated text",
    "subscript": "a substitution inside an array subscript",
    "case_in_substitution": "a case arm inside a substitution",
}

#: An opening command substitution: ``$(`` that is not ``$((``, or a
#: backtick; or ``$((…) )``, which bash reads as a SUBSHELL inside a command
#: substitution because the inner ``)`` is not followed by ``)`` (review S4,
#: class H). The ``$((`` branch scans only to the inner group's close, so a
#: run of openers cannot make it backtrack (possessive repeat).
_SUB = r"(?:\$\((?!\()|`|\$\(\((?:[^()]|\([^()]*\))*+\)(?!\)))"
_SUB_RE = re.compile(_SUB)
_HAS_SUB_RE = re.compile(_SUB + r"|<\(|>\(")

#: Arithmetic openers (``$((``, ``$[``, ``((``, ``let``).
_ARITH_RE = re.compile(r"\$\(\(|\$\[|\(\(|\blet\s")
#: A redirect operator, then its target WORD (quoted spans included: ``"a b
#: $(…)"``, ``'a'" b"``, ``a\\ b``, ``$'a b'``) up to the first substitution in
#: it (review S4, class A). Linear: no word piece holds a substitution opener,
#: the pieces start with different characters, and the repeat is possessive,
#: so a start reads its own word once and stops at the next unquoted blank,
#: operator, ``<`` or ``>``; the whole search runs inside the regex engine.
#: ``$((`` arithmetic is a piece, not a substitution, as in :data:`_SUB`.
#:
#: An escaped character outside double quotes never swallows ``<`` or ``>``
#: (review R2-6): every ``<``/``>`` is a match start, so a word reading
#: across ``\<`` made a run of escaped operators quadratic. Stopping there
#: loses nothing: the start at that ``<``/``>`` reads the rest of the word.
#:
#: A ``${…}`` word piece reads to its closing ``}``, blanks included, and
#: one holding a substitution ends the word as a hit (review R2-1; the
#: first head's ``${…$(`` alternative). Its body stops at ``<``/``>`` too, so
#: an unclosed ``${`` is read at most to the next match start (linear); an
#: operator inside ``${…}`` starts its own match over the rest of the word.
_DOLLAR = r"\$(?!\()|\$\(\("
_ESC = r"\\[^<>]"
_DQ_PLAIN = r'"(?:[^"\\$`]|\\.|' + _DOLLAR + r')*+"'
_DQ_SUB = r'"(?:[^"\\$`]|\\.|' + _DOLLAR + r")*+(?:\$\(|`)"
_BRACE_BODY = r"\$\{(?:[^}$`\\<>]|" + _ESC + "|" + _DOLLAR + r")*+"
_WORD_PIECE = (
    r"(?:[^\s;|&<>'\"\\$`]|\$(?![({])|\$\(\(|"
    + _BRACE_BODY
    + r"\}|"
    + _ESC
    + r"|'[^']*+'|"
    + _DQ_PLAIN
    + ")"
)
_REDIRECT_SUB_RE = re.compile(
    r"(?:<<<|<>|<&|>&|>\||&>>?|>>?|<)[ \t]*"
    + _WORD_PIECE
    + r"*+(?:\$\(|`|[<>]\(|"
    + _DQ_SUB
    + "|"
    + _BRACE_BODY
    + r"(?:\$\(|`))",
    re.S,
)
#: ``exec`` followed by a redirect (``exec<f`` included): the redirects it
#: carries persist in the shell. Only an INPUT-capable one can hand a later
#: read generated text (:func:`_exec_feeds_a_read`), so this regex only
#: finds the candidates. Possessive blanks: a failed lookahead never re-scans.
_EXEC_REDIRECT_RE = re.compile(r"\bexec\s*+(?=(?:\d+|\{\w+\})?[<>]|&>)")
#: A word in the exec's simple command, quoted spans and ``${…}`` whole, so
#: a separator inside one (``2>"a;b"``, ``2>${x:-a;b}``, ``2>a\;b``) never
#: ends the command early (that would hide a later ``3<f``). ``(`` is no word
#: piece: bash reads ``>(``/``<(`` inside a word as a process substitution,
#: so a word holding one is unreadable here and fails closed, as are
#: ``$(``, backticks and unclosed quotes. ``)`` is a piece, so a subshell's
#: close (``( exec 2>x )``) is read over, and ``$(( … ))`` reads whole.
_EXEC_WORD = (
    r"(?:[^\s;|&<>('\"\\$`]|\$(?![({])|\$\(\(|"
    + _BRACE_BODY
    + r"\}|\\.|'[^']*+'|"
    + _DQ_PLAIN
    + r")++"
)
#: An optional fd prefix: ``N`` or a named ``{var}``.
_EXEC_FD = r"(?:\d++|\{[A-Za-z_]\w*+\})?"
#: The rest of an exec's simple command when it only re-points descriptors
#: for OUTPUT: words, output redirects with a readable target (``>``,
#: ``>>``, ``>|``, ``>&``, ``&>``, ``&>>``, so ``N>&M`` and ``>&-`` too) and
#: the input close ``<&-``, up to an unquoted ``;``, ``|``, ``&`` (not ``&>``),
#: newline or the end. Whatever else stops it (an input redirect, an
#: unreadable word or target) makes the match fail: :func:`_exec_feeds_a_read`
#: counts that, so only a fully classified output-only command passes.
#: Linear: one possessive pass; an iteration that tries the redirect
#: alternatives first re-reads at most its own fd digits as a word.
_EXEC_OUTPUT_ONLY_RE = re.compile(
    r"(?:[ \t]*+(?:"
    + _EXEC_FD
    + r"(?:>>|>\||>&|>)[ \t]*+"
    + _EXEC_WORD
    + r"|&>>?[ \t]*+"
    + _EXEC_WORD
    + r"|"
    + _EXEC_FD
    + r"<&[ \t]*+-(?=[\s;|&<>)]|\Z)|"
    + _EXEC_WORD
    + r"))*+[ \t]*+(?=[;|\n]|&(?!>)|\Z)"
)
#: A shell, ``eval``/``source``, or ``.`` in command position ...
#: A name like ``demo-source`` is not a consumer of a later substitution.
#: Exclude only an embedded hyphen, not a leading one or a parameter default
#: (``${name-source}``). The possessive name scan cannot cross another ``${``.
_SHELL_WORD_RE = re.compile(
    r"(?:\b(?<!\w-)|\$\{!?\w++-)(?:bash|sh|zsh|dash|ksh|mksh|eval|source)\b"
)
_DOT_CMD_RE = re.compile(r"(?m)(?:^|[;&|({!]|\b(?:then|do|else|time)[ \t])[ \t]*\.[ \t]")
#: ... and generated text it may read (process substitution, here-string,
#: a descriptor, or a substitution).
_GENERATED_RE = re.compile(r"<\(|<<<|<&|" + _SUB)
#: An array name whose subscript HOLDS a substitution (``a[$(…)]``, review
#: S4 class H: ``$((…) )`` counts, see :data:`_SUB`), read up to the next
#: bracket or newline. Linear: a start is a word start (look-behind), the
#: subscript pieces never hold an opener and start with different
#: characters (a complete ``$(( … ))`` is one piece), and the repeat is
#: possessive.
_SUBSCRIPT_SUB_RE = re.compile(
    r"(?<!\w)[A-Za-z_]\w*+\["
    r"(?:[^\][\n$`<>]|\$(?!\()|\$\(\((?:[^()]|\([^()]*\))*+\)\)|[<>](?!\())*+"
    r"(?:" + _SUB + r"|<\(|>\()"
)
#: ``case`` / ``esac`` as words; the span between them is the arms' text.
_CASE_RE = re.compile(r"(?<![\w.-])case(?![\w.-])")
_ESAC_RE = re.compile(r"(?<![\w.-])esac(?![\w.-])")

#: ``git … clean`` (``git -C x clean -fdx``) is delete-capable too; the
#: resolver's delete-word set has no git subcommands. Matched per segment.
_SEGMENT_RE = re.compile(r"[^;|&\n]+")
_GIT_RE = re.compile(r"\bgit\b")
_CLEAN_RE = re.compile(r"\bclean\b")
#: Interpreter file-API deletes (review S2). ``_DELETE_WORD_RE`` refuses a
#: ``.`` before its words, so module-attribute calls (``os.remove``,
#: ``shutil.rmtree``, ``Path(…).unlink()``, ``fs.rmSync``) never match it;
#: inside an unexamined construct they are as delete-capable as ``rm``. The
#: subprocess spellings (``["rm", …]``, ``os.system("rm …")``) already match
#: ``_DELETE_WORD_RE`` through the quote before the word. This list is the
#: tripwire's only; the resolver's word set is unchanged.
_API_DELETE_RE = re.compile(
    r"\b(?:os\.(?:remove|unlink|rmdir|removedirs)|shutil\.(?:rmtree|move))\b"
    r"|\.(?:unlink|rmdir|rm|rmSync|rmdirSync|unlinkSync)[ \t]*\("
)

#: A program that runs text it reads as SHELL code (review M2/S1): with none
#: of these named outside the quoted bodies, every body is data; with one, a
#: body is data only when its owner is a proven non-shell sink.
_SHELL_CONSUMERS = frozenset(
    {
        "bash", "sh", "dash", "zsh", "ksh", "mksh", "ash", "yash", "posh", "rbash",
        "busybox", "fish", "csh", "tcsh", "eval", "source", "parallel", "su",
        "SHELL", "BASH",
    }
)  # fmt: skip
#: Owners that can hand a body to a shell without naming one (the resolver's
#: R6-3 exclusions).
_NEVER_SINKS = frozenset({".", "exec", "coproc", "command", "builtin", "xargs"})
#: A stdout redirect and its target, or a quoted span read as one token (so a
#: ``>`` inside a string is never a redirect). Fd-less, ``1>`` or ``&>``;
#: ``2>`` moves only stderr, so it is no sink (the resolver's R6-2 rule).
_STDOUT_TARGET_RE = re.compile(
    r"'[^']*+'|\"(?:[^\"\\]|\\.)*+\""
    r"|(?:(?<![\w&<>])1?|&)(?:>>|>\||>)(?!&)[ \t]*"
    r"('[^']*+'|\"(?:[^\"\\]|\\.)*+\"|[^\s;|&<>'\"]++)"
)
#: ``tee`` with a file operand (any word after ``tee`` not starting with ``-``).
_TEE_FILE_RE = re.compile(r"\btee\b(?:[ \t]++-\S*+)*+[ \t]++[^\s;|&<>-]")
_TOKEN_SPLIT_RE = re.compile(r"[\s;&|()<>'\"`{}$=,]+")


@dataclass
class Scan:
    #: Generic names of the unexamined constructs found (empty: none).
    constructs: list[str] = field(default_factory=list)
    #: A delete-capable word appears outside quoted-heredoc data.
    delete_word: bool = False

    @property
    def fires(self) -> bool:
        return bool(self.constructs) and self.delete_word

    @property
    def reason(self) -> str:
        """The judge-facing reason: the fixed text plus the construct kinds."""
        kinds = "; ".join(KINDS[c] for c in self.constructs)
        return (
            f"{REASON} ({kinds}) and a delete-capable token "
            "(not proof of deletion); review the whole command"
        )


def _shell_consumes(text: str) -> bool:
    """Does a shell (or ``eval``/``source``/``.``) appear as a word in ``text``?

    Over-approximate on purpose: any word naming a shell counts, whatever its
    position, so a body piped (``cat <<'E' | bash``), sourced, eval'd from a
    ``$(cat <<'E' …)``, fed by ``xargs sh -c``, read through a descriptor or
    written to a file a shell then runs is kept as code.
    """
    if _DOT_CMD_RE.search(text):
        return True
    return any(
        hostpath.program_name(tok) in _SHELL_CONSUMERS for tok in _TOKEN_SPLIT_RE.split(text) if tok
    )


def _without(command: str, spans: list[tuple[int, int, int]]) -> str:
    parts: list[str] = []
    last = 0
    for start, end, _owner in sorted(spans):
        if start < last:
            continue  # defensive: spans never overlap
        parts.append(command[last:start])
        last = end
    parts.append(command[last:])
    return "".join(parts)


def without_quoted_heredoc_data(command: str) -> str:
    """``command`` minus the quoted heredoc bodies no shell reads (review M2/S1).

    A QUOTED heredoc (``<<'EOF'``/``<<"EOF"``) body is expanded by nothing, so
    when the program reading it is not a shell it is data (a file's content,
    a PR body, a Python script). When a shell CONSUMES it (``bash <<'E'``,
    ``source /dev/stdin``, ``. /dev/stdin``, ``eval "$(cat <<'E' …)"``,
    ``cat <<'E' | bash``, ``xargs sh -c``) every construct inside runs, so it
    stays. Fail closed in two steps:

    1. No shell word anywhere outside the quoted bodies: nothing in this
       command can run them as shell code, so every body is data.
    2. Otherwise a body is data only when its owning segment is PROVABLY a
       non-shell sink (:func:`_sunk_owners`); an unknown program keeps it.

    A body written to a file is data here even when a later segment runs
    that file: the heredoc's own reader is not a shell (declared open, as the
    resolver's write-then-run gap; it belongs to the general walk).

    Boundaries and owners come from the shared structural lexer, not a regex.
    A command the lexer marks ``open`` is returned unchanged: there (#5079) an
    unclosed ``((``, ``name=(`` or ``[`` may make bash read ``<<`` as a shift,
    so the "body" can be lines bash runs, not inert heredoc data.
    """
    lexed = lex(command)
    spans = lexed.quoted_body_spans
    if not spans or lexed.open:
        return command
    outside = _without(command, spans)
    if not _shell_consumes(outside):
        return outside
    owners = _sunk_owners(lexed.segments, {owner for _s, _e, owner in spans})
    sunk = [span for span in spans if span[2] in owners]
    return _without(command, sunk) if sunk else command


#: What bash puts in place of a process substitution: a descriptor path.
_PSUB_PATH = "/dev/fd/63"
#: Most distinct backtick texts mapped back to the command per call. Each map
#: is one pass over the command, so the cap keeps the scan linear (review S5);
#: past it a body keeps its text (fail closed). Measured: at most 2 per
#: command on the stored review sets (116,830 commands), 0 on a 24-h journal
#: (363 calls holding a process substitution).
_MAX_BACKTICK_SOURCES = 32


def without_walked_redirect_bodies(command: str) -> str:
    """``command`` with each redirect-target ``<(…)``/``>(…)`` the resolver walks
    replaced by the path bash puts there (the #5070 seam).

    Since #5070 the resolver reads a REDIRECT target's process-substitution
    body whole with :func:`~local_operator.guardrails.resolve._psub_scan` and
    walks it as its own command, so a delete word there is examined, not
    hidden. The SAME reader decides here what counts as read; nothing is
    re-lexed. Fail closed, keeping the text, whenever the resolver may not
    have examined it:

    - the reader did not finish (``status`` not ok, a span with no end, a
      ``RecursionError``): every body stays, as #5070's own safety net keeps
      an unreadable body's delete-word test;
    - a shell word anywhere (:func:`_shell_consumes`): a ``< <(…)`` body's
      OUTPUT may be text a shell runs, which no walk sees;
    - the body itself holds a construct this tripwire counts, since the walk
      of the body has the same blind spots;
    - the body's offsets cannot be tied to ``command`` unambiguously (a body
      read from an escaped backtick text).

    Operand substitutions (``tee >(…)``) are not reported by the reader and
    are left alone.
    """
    if ("<(" not in command and ">(" not in command) or _shell_consumes(command):
        return command
    try:
        _end, status, spans = _psub_scan(command, 0, closing=False)
    except RecursionError:
        return command
    if status != _PSUB_OK or any(end < 0 for _src, _start, end in spans):
        return command
    cuts: list[tuple[int, int, int]] = []
    offsets: dict[str, int] = {}
    for source, start, end in spans:
        if source is not command:
            # A body inside backticks is read from the backtick text with its
            # escapes undone. Only an unescaped, unique copy maps back.
            if source not in offsets:
                if len(offsets) >= _MAX_BACKTICK_SOURCES:
                    continue
                unique = bool(source) and command.count(source) == 1
                offsets[source] = command.find(source) if unique else -1
            if offsets[source] < 0:
                continue
            start, end = start + offsets[source], end + offsets[source]
        if command[start - 2 : start] not in ("<(", ">(") or command[end : end + 1] != ")":
            continue
        if _scan_text(command[start:end]).constructs:
            continue
        cuts.append((start - 2, end + 1, 0))
    if not cuts:
        return command
    parts: list[str] = []
    last = 0
    for start, end, _owner in sorted(cuts):
        if start < last:
            continue  # nested in a body already replaced
        parts.append(command[last:start])
        parts.append(_PSUB_PATH)
        last = end
    parts.append(command[last:])
    return "".join(parts)


def _sunk_owners(segments: list[tuple[str, bool, str]], owners: set[int]) -> set[int]:
    """The ``owners`` whose bodies only non-shell programs read.

    Mirrors the resolver's ``_Produced.provably_sunk`` (R5/R6-3) with the
    tripwire's wider shell set: the owner's program must be known and not a
    shell; then the body is data when every later stage of its pipeline is a
    known non-shell, or when the owner writes its stdout to a file, or when
    the owner is a program that consumes its input as data (``git commit -F
    -``, ``gh … --body-file -``, ``python3 -``). Filters that echo their input
    (``cat``, ``tee``) count only through a file: inside a group whose output
    is piped on (``{ cat <<'E'; } | bash``) the echoed body is a script.

    One backward pass over the segments (each is read once, however many
    bodies there are), so the cost stays linear in the command (review S5).
    """
    sunk: set[int] = set()
    #: Every stage piped after the current segment is a known non-shell.
    clean_after = True
    for i in range(len(segments) - 1, -1, -1):
        text = segments[i][0]
        piped_on = i + 1 < len(segments) and segments[i + 1][1]
        if i in owners:
            program = _stage_program(text)
            if program is None or program in _SHELL_CONSUMERS or program in _NEVER_SINKS:
                pass
            elif piped_on:
                if clean_after:
                    sunk.add(i)
            elif _writes_to_file(text, program) or program in _NON_SHELL_CONSUMERS:
                sunk.add(i)
        if segments[i][1]:
            # This stage is fed by the one before it: fold it into the chain.
            known = not _shell_consumes(text) and _stage_program(text) is not None
            clean_after = known and (clean_after if piped_on else True)
        else:
            clean_after = True
    return sunk


def _writes_to_file(segment: str, program: str) -> bool:
    """Does ``segment`` send its stdout to a file or ``/dev/null`` (a quoted
    target too: ``cat > "$f"``), or ``tee`` it into a file?

    Quoted spans are read as whole tokens, so a ``>`` inside a string is
    never taken for a redirect. ``/dev/stdout``, ``/dev/fd/N`` and other
    ``/dev/*`` targets hand the body on, so they are no sink.
    """
    for m in _STDOUT_TARGET_RE.finditer(segment):
        target = m.group(1)
        if target is None:
            continue  # a quoted span outside any redirect
        target = target.strip("'\"")
        if target == "/dev/null" or not target.startswith("/dev/"):
            return True
    return program == "tee" and bool(_TEE_FILE_RE.search(segment))


def _delete_word(text: str) -> bool:
    if _DELETE_WORD_RE.search(text) or _API_DELETE_RE.search(text):
        return True
    for seg in _SEGMENT_RE.finditer(text):
        git = _GIT_RE.search(seg.group())
        if git and _CLEAN_RE.search(seg.group(), git.end()):
            return True
    return False


def _exec_feeds_a_read(text: str) -> bool:
    """Does an ``exec`` re-point a descriptor that a later read can use?

    The class is ``exec 3<<<'…'; bash <&3``: generated text parked on a
    descriptor a later command (a shell) reads. Only an input-capable
    redirect parks text there: ``<``, ``<>``, ``<&`` (``N<&M``, ``<&M-``),
    ``<<``/``<<-`` and ``<<<``, for any fd, ``exec <f`` and ``{var}<f``
    included. Output-only re-pointing cannot: ``>``, ``>>``, ``>|``, ``&>``,
    ``&>>``, ``N>&M`` and the closes ``>&-``/``<&-`` leave nothing a read
    sees, so the ubiquitous ``exec 2>/dev/null`` / ``exec >log 2>&1`` /
    ``exec 3>&-`` no longer send a delete to review (merge-gate failure on
    #5076: main's ``exec 2>/dev/null; rm …`` cwd row).

    Every redirect up to the end of the exec's simple command is read, words
    between them skipped, so an input redirect cannot ride behind an output
    one (``exec 2>/dev/null 3<f``, ``exec 2>/dev/null -- 3<f``,
    ``exec 2>/dev/null $EMPTY 3<f``: bash applies all of them). The command
    ends at an unquoted ``;``, ``|``, ``&`` (not ``&>``) or newline. Fail
    closed: a word or redirect target the reader cannot classify (a
    substitution, a process substitution, an unclosed quote, a missing
    target) counts.

    Linear (review S5): each exec's command is read by one possessive match
    that ends where the command ends, and the next search resumes there, so
    no text is read twice.
    """
    pos = 0
    while (m := _EXEC_REDIRECT_RE.search(text, pos)) is not None:
        rest = _EXEC_OUTPUT_ONLY_RE.match(text, m.end())
        if rest is None:
            return True  # an input redirect, or a word/target not classified
        pos = max(rest.end(), m.end() + 1)
    return False


def _last_start(rx: re.Pattern[str], text: str) -> int:
    """Start offset of ``rx``'s last match in ``text`` (-1: none). One pass."""
    last = -1
    for m in rx.finditer(text):
        last = m.start()
    return last


def _case_arm_delete(text: str) -> bool:
    """A delete word inside a ``case … esac`` span that follows a substitution.

    Bash ends ``$(case x in x) …`` at the arm's ``)`` in the walker's reading,
    so the arms are text it never ranks. Only a delete word INSIDE the span
    is hidden there; one outside is an ordinary command the walker saw. An
    unterminated span runs to the end of the text (fail closed). Spans are
    visited left to right without overlap (a nested ``case`` lies inside the
    span already read), so the text is read once.
    """
    first_sub = _HAS_SUB_RE.search(text)
    if first_sub is None:
        return False
    pos = first_sub.start()
    while (m := _CASE_RE.search(text, pos)) is not None:
        end = _ESAC_RE.search(text, m.end())
        if _delete_word(text[m.end() : end.start() if end else len(text)]):
            return True
        if end is None:
            return False
        pos = end.end()
    return False


def scan(command: str) -> Scan:
    """Answer the tripwire's questions about ``command``'s raw text.

    Removing quoted heredoc data only deletes whole lines, so it cannot add a
    delete word or a construct: no word, subscript or redirect target spans a
    newline, and order is kept. The one exception is a ``case`` span, which
    a removed ``esac`` would lengthen. Replacing a walked redirect body with a
    plain path (:func:`without_walked_redirect_bodies`) likewise only removes
    text. The structural readers, the costliest steps, therefore run only
    when the raw text has a delete word plus a construct or a ``case``, and
    each only when its opener (``<<``, ``<(``/``>(``) is present; that keeps
    the pass cheap beside the resolver on long inputs (review S5).
    """
    raw = _scan_text(command)
    if not raw.delete_word or not (raw.constructs or _CASE_RE.search(command)):
        return raw
    # Redirect bodies first, on the original text (the reader's offsets), then
    # quoted heredoc data on what is left.
    text = without_walked_redirect_bodies(command)
    if "<<" in text:
        text = without_quoted_heredoc_data(text)
    return raw if text == command else _scan_text(text)


def _scan_text(text: str) -> Scan:
    # A backslash-newline joins lines before bash reads words (review S4,
    # ``cat <\<newline>$(…)``). Removed only here, AFTER any heredoc spans
    # were applied, since those are offsets into the original text.
    text = text.replace("\\\n", "")
    found: list[str] = []
    last_sub = _last_start(_SUB_RE, text)
    if "`" in text:
        found.append("backtick")
    arith = _ARITH_RE.search(text)
    if arith and last_sub >= arith.end():
        found.append("arithmetic")
    if _REDIRECT_SUB_RE.search(text):
        found.append("redirect_word")
    if _exec_feeds_a_read(text):
        found.append("exec_redirect")
    ends = [m.end() for m in (_SHELL_WORD_RE.search(text), _DOT_CMD_RE.search(text)) if m]
    if ends and _last_start(_GENERATED_RE, text) >= min(ends):
        found.append("shell_fed")
    if _SUBSCRIPT_SUB_RE.search(text):
        found.append("subscript")
    if _case_arm_delete(text):
        found.append("case_in_substitution")
    return Scan(constructs=found, delete_word=_delete_word(text))
