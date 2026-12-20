"""Refuse a foreground ``bash`` call that is mostly a long literal ``sleep``.

Why this exists
---------------
A foreground ``bash`` call cannot be interrupted by a ``hub`` NOTE. Notes ride
``Session.queue_aside``, which is delivered at the next tool-batch boundary
and wakes a parked ``wait`` — but a running ``bash`` is not a boundary, so the
note waits for the command to return. Measured on the live child session
``f7318cc06bdd`` (``backend-catalogue-paging``, 2026-09-24): it spent most of
4.4 hours in calls such as::

    sleep 1500; tail -c 250 "$LOCAL_OPERATOR_SCRATCHPAD/suite-final2.log"; echo; uptime
    sleep 1800; tail -c 200 "$LOCAL_OPERATOR_SCRATCHPAD/suite-final3.log"; ...

polling a pytest run, and every one of its parent's three notes was read only
when the sleep ran out — the last one a decision to STOP the work, delivered
after a 30-minute sleep. The desktop page showed the call as "Monitoring
suite", so nobody watching could tell it was a sleep either.

The better shape already exists: start the long work with ``background: true``
and block on it with ``wait``, which returns the moment the job settles, a
message arrives, or the session is steered. This guard is what routes the model
there — a refusal at decision time, with the replacement spelled out.

What it deliberately does not do
--------------------------------
Same posture as :mod:`local_operator.tools.search_guard`: it BLOCKS WITH A
SUGGESTION and never rewrites the command, and it errs toward allowing. A
segment is refused only when ALL of these hold:

1. it is a plain top-level ``sleep`` whose every operand is a literal duration
   (``900``, ``1.5``, ``25m``, ``1h``, ``infinity``; a ``2>/dev/null``-style
   redirection is ignored) — ``sleep "$N"``, ``sleep $((60*30))`` or anything
   else the parser cannot read as a number passes. So does ``sleep 900 2>&1``:
   the shared splitter reads that ``&`` as a background operator, and erring
   toward allowing is the posture;
2. it runs in the FOREGROUND of the shell — a segment ended by a single ``&``
   blocks nothing and passes, and so does a later pipeline stage (``x | sleep
   N``). The FIRST stage of a pipeline (``sleep 900 | cat``) is refused: the
   pipeline waits for it;
3. it sits at compound depth 0 — a sleep inside ``( … )``, ``{ … }``, or a
   ``while``/``until``/``for``/``if``/``case`` body passes, because that body
   may itself be backgrounded (``( sleep 900; notify ) &``) and a guard that
   cannot tell must not refuse;
4. the foreground top-level sleeps in the command add up to MORE than
   :data:`LONG_SLEEP_THRESHOLD_SECONDS`.

The whole check is skipped for ``background: true`` calls (the caller does
that): a sleep inside a background job holds no turn.

Escape hatch: prefix EACH long sleep with
``LOCAL_OPERATOR_ALLOW_LONG_SLEEP=1`` — read off the command itself, per
segment, exactly like the search guard's grant, so it is visible in the
transcript and never leaks from an inherited environment. Per segment is
load-bearing and is what the copy must say: a command holding two long sleeps
needs the prefix twice, and an ``export``ed value is not read at all (design
review D3).
"""

from __future__ import annotations

import os
import re

from local_operator.tools import search_guard

#: The env var an agent sets inline (``LOCAL_OPERATOR_ALLOW_LONG_SLEEP=1 sleep
#: 900``) to run a long foreground sleep as written.
ALLOW_ENV = "LOCAL_OPERATOR_ALLOW_LONG_SLEEP"

#: Seconds of top-level foreground ``sleep`` above which a call is refused.
#:
#: 120 s because it is the bash tool's own DEFAULT timeout
#: (``builtin.BASH_DEFAULT_TIMEOUT_SECONDS``): a call the harness would size as
#: "ordinary" is never refused on its sleep, while the minutes-long waits that
#: made a child unsteerable (180 s to 1800 s in the evidence above) all are.
#: Short settle-sleeps (``sleep 2`` after a kill, ``sleep 1`` in a readiness
#: loop) are nowhere near it. Deliberately NOT derived from that constant: the
#: two answer different questions, and a change to the default timeout should
#: not silently move what counts as a steering hazard.
LONG_SLEEP_THRESHOLD_SECONDS = 120.0

#: One ``sleep`` operand: a non-negative decimal with an optional GNU suffix.
#: BSD ``sleep`` on macOS takes the bare number; the suffixes are GNU's (and
#: newer BSD's). Either way the parse only has to RECOGNISE a literal duration.
_DURATION_RE = re.compile(r"^(\d+(?:\.\d*)?|\.\d+)([smhd]?)$")
#: A redirection word: optional fd, then `<`/`>`/`>>` and a target.
_REDIRECT_RE = re.compile(r"^\d*(?:>>?|<)\S+$")
_SUFFIX_SECONDS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}

#: Words that open / close a compound command. Counted per segment to know
#: whether a ``sleep`` is at the top level of the shell. ``while``/``until``/
#: ``for``/``select``/``if`` are NOT openers: each is paired with the ``do`` or
#: ``then`` that follows it, and counting both against one ``done``/``fi``
#: would leave every command after a loop looking nested (and so unguarded).
_OPENERS = frozenset({"{", "do", "then", "case"})
_CLOSERS = frozenset({"}", "done", "fi", "esac"})


def _without_comment(words: list[str]) -> list[str]:
    """Drop a shell comment, so `sleep 121  # poll the suite` is still seen.

    A comment is a word whose FIRST character is ``#`` (bash starts one at the
    start of a word, not mid-word): everything from there on is not part of the
    command, so leaving it in makes the operand list unparsable and the sleep
    invisible. ``_words`` keeps quotes, so a ``#`` inside a quoted argument is
    not the first character of its word and survives — ``sleep "1#2"`` is
    still a literal the guard reads.
    """
    for index, word in enumerate(words):
        if word.startswith("#"):
            return words[:index]
    return words


def _duration_seconds(words: list[str]) -> float | None:
    """Total seconds of ``sleep``'s operands, or None when any is not a literal.

    ``sleep`` sums its operands (``sleep 1m 30`` is 90 s). ``infinity`` is
    GNU's spelling of forever and counts as unbounded.
    """
    if not words:
        return None
    total = 0.0
    for raw in words:
        word = search_guard._unquote(raw)
        if word == "infinity":
            return float("inf")
        m = _DURATION_RE.match(word)
        if m is None:
            return None
        total += float(m.group(1)) * _SUFFIX_SECONDS[m.group(2)]
    return total


def _depth_delta(segment: str) -> int:
    """How much this segment moves the compound-command depth.

    Parentheses are counted outside quotes and outside ``$( … )``, whose
    parentheses balance within the word; the keyword/brace openers and closers
    are counted as whole words. Approximate on purpose: the only use is "is a
    sleep at the top level?", and every error in either direction is caught by
    the fact that a mis-counted segment almost never parses as a bare sleep.
    """
    delta = 0
    for word in search_guard._words(segment):
        if word.startswith(("'", '"')):
            continue
        if word in _OPENERS:
            delta += 1
        elif word in _CLOSERS:
            delta -= 1
        # `(` / `)` at the edges of a word: `(sleep`, `echo)`, `)`. A `$(`
        # substitution opens and closes inside one word, so strip those first.
        bare = re.sub(r"\$\([^()]*\)", "", word)
        delta += len(bare) - len(bare.lstrip("(")) if bare.startswith("(") else 0
        delta -= len(bare) - len(bare.rstrip(")")) if bare.endswith(")") else 0
    return delta


def check_long_sleep(command: str, *, offered: frozenset[str] | None = None) -> str | None:
    """Return a refusal when ``command`` is dominated by a long foreground sleep.

    ``None`` means run it. The caller skips this entirely for
    ``background: true`` calls.

    ``offered`` is the reader's live tool inventory when the caller has it — the
    plan-time hook does, because ``_plan_call`` holds ``context.tools``. It
    decides which replacements the refusal may name; see :func:`_block_message`.
    """
    total = foreground_sleep_seconds(command)
    if total > LONG_SLEEP_THRESHOLD_SECONDS:
        return _block_message(total, offered)
    return None


def foreground_sleep_seconds(command: str) -> float:
    """Seconds of top-level foreground ``sleep`` in ``command`` (rules 1-3 above).

    Split out of :func:`check_long_sleep` so a caller with a different limit
    (the owed-reply gate in ``session.owed_reply``, which asks "is the operator
    left waiting" rather than "is this deaf to steering") reuses the one shell
    parse instead of growing a second.
    """
    total = 0.0
    depth = 0
    for segment, piped, terminator in search_guard._split(command):
        at_top = depth == 0
        depth = max(depth + _depth_delta(segment), 0)
        if not at_top or piped or terminator == "&":
            # Inside a compound that may be backgrounded, a stage of a pipeline,
            # or backgrounded by the shell itself: not ours to judge.
            continue
        stripped, assigns = search_guard._strip_env_assignments(segment)
        if search_guard._truthy(assigns.get(ALLOW_ENV)):
            continue
        words = _without_comment(search_guard._words(stripped))
        if not words or os.path.basename(search_guard._unquote(words[0])) != "sleep":
            continue
        # A redirection (`2>/dev/null`, `>log`) changes nothing about how long
        # the sleep holds the call, so it must not hide one.
        seconds = _duration_seconds([w for w in words[1:] if not _REDIRECT_RE.match(w)])
        if seconds is None:
            continue
        total += seconds
    return total


def _format_seconds(seconds: float) -> str:
    if seconds == float("inf"):
        return "forever"
    if seconds >= 60 and seconds % 60 == 0:
        return f"{int(seconds)} s ({int(seconds // 60)} min)"
    return f"{seconds:g} s"


#: The three tools the advice can hand the waiting to, in the order it names
#: them, and the only names it may assert: a reader that does not hold one is
#: the reader this copy must not route into ``Tool not found`` (design review
#: D2 — a coder child has no ``wake``, a declared-inventory session has none of
#: the three).
_ADVICE_TOOLS = ("wait", "jobs", "wake")


def _block_message(seconds: float, offered: frozenset[str] | None = None) -> str:
    """The refusal, stated so the model can act on it rather than guess.

    Who can read this, stated as measured rather than as intended:

    * the MODEL always gets every line, uncropped — the refusal rides the tool
      result verbatim;
    * the operator sees the bullets on the failed-call card, whose advice rows
      are painted as ONE cropped row each — a measured ``card_width - 2 -
      OUTPUT_INDENT``, so 92 cells at a 100-column frame, 72 at 80, 52 at 60,
      42 at 50 (design review round 3, D11: one measure for every site);
    * the operator does NOT see them on this refusal's LIVE row: a plan-time
      refusal settles on the not-run ending, whose reason is clipped at
      ``NOT_RUN_REASON_MAX_CHARS`` (200) by the producer and whose row cannot
      expand, so the live frame carries ``blocked: this command…`` at 100
      columns, ``blocked: this c…`` at 80, ``blocked:…`` at 60 and ``block…``
      at 50 — the clip follows the width, and an earlier revision of this
      comment claimed the 80-column reading at every width (design review
      round 3, D10).
      That is a pre-existing property of the not-run surface, not of this copy,
      and it is recorded as a follow-up on the PR rather than fixed here — the
      row is a ``ToolCard``/loop change (design review D6).

    So the two constraints below shape the copy that the MODEL reads and that
    the operator reads once the card is rebuilt (a resumed session, a child's
    trajectory):

    * every bullet LEADS with its actionable token, because such a card crops
      each advice line at the widths above, and the unhedged copy put ``wait``
      at cells 86-92 and the hatch variable at 57-90, i.e. cut the two most
      useful tokens exactly on the frames operators run (design review D1);
    * bullets name ONLY tools the reader holds (``offered``), because the
      hedge-everything middle ground asks the reader to audit its own inventory:
      with none of the three it says so and leads with the hatch, the one bullet
      that works for such a reader (design review D2).

    ``offered=None`` is the caller having no inventory to hand (the direct
    ``execute`` path); that is the only case that names tools speculatively.
    """
    limit = int(LONG_SLEEP_THRESHOLD_SECONDS)
    head = (
        f"blocked: this command sleeps {_format_seconds(seconds)} in the foreground "
        f"(over {limit} s), where it is deaf to a hub note — a note from your parent "
        "or a peer waits until the sleep ends, while a steer does reach it and "
        "detaches the command to a background job. Until one of those happens the "
        "session looks busy while it does nothing."
    )
    hatch = (
        f"  - `{ALLOW_ENV}=1` prefixed on each long sleep — inline, per segment, "
        "since an exported value is not read"
    )
    if offered is not None and not offered.intersection(_ADVICE_TOOLS):
        return (
            f"{head}\n"
            # Short on purpose: this line is the one place the copy speaks in
            # prose where the others put `Do one of:`, and at 108 cells it
            # painted as `…so there is nothing he…` with the bullets' lead-in
            # swallowed at every width (design review D8). 33 cells fits the
            # 41-cell painted lane at 50 columns — the suggested wording
            # ("This session has no `wait`, `jobs` or `wake`.") measures 45 and
            # would still lose its own full stop there, so it is shortened to the
            # same claim. No sentence here is worth losing the lead-in.
            "No `wait`, `jobs` or `wake` here.\n"
            "Do one of:\n"
            f"{hatch};\n"
            "  - write the command so nothing waits: this call holds until the last "
            "long sleep in it ends, whatever else the session offers."
        )
    bullets = []
    if offered is None or "wait" in offered:
        # `wait` leads, not `background: true`: with the other order the second
        # token ended at cell 52 against a 52-cell painted lane at 60 columns, so
        # it rendered as `` then `wait… `` — an unclosed token is not the remedy
        # (design review D7).
        bullets.append(
            "  - `wait` on the job id of a `background: true` long work — it returns "
            "on the job settling, on a note arriving while it is parked, or when the "
            "wait is cancelled (size `wait_ms` in ms)"
        )
    if offered is None or "jobs" in offered:
        bullets.append(
            "  - `jobs op='peek'` (job_id, since=<seq>) to check progress instead of "
            "sleeping and tailing a log"
        )
    if offered is None or "wake" in offered:
        bullets.append("  - `wake` to check back much later")
    lines = [head, "Do one of:"]
    lines.extend(f"{bullet};" for bullet in bullets)
    lines.append(f"{hatch}.")
    return "\n".join(lines)


#: Inline escape hatch matching ``LOCAL_OPERATOR_ALLOW_LONG_SLEEP=1`` (or truthy).
_ALLOW_INLINE_RE = re.compile(
    r"(?:^|[\s;&|(])" + re.escape(ALLOW_ENV) + r"=(['\"]?)(1|true|yes|on)\1(?=$|[\s;&|)])",
    re.IGNORECASE,
)
#: Canonical bracket-escape idiom (`[s]eqfit.py`) that prevents `pgrep -f` from
#: matching the shell's own `bash -c` command string.
_BRACKET_ESCAPE_RE = re.compile(r"\[[^\]]+\]")
#: Self-PID exclusion patterns inside a loop condition (`$$`, `${$}`, `$PPID`,
#: `${PPID}`, or `grep` with `-v` / combined short flag containing `v` / `--invert-match`).
_SELF_PID_EXCLUSION_RE = re.compile(
    r"\$\$|\$\{\$\}|\$PPID\b|\$\{PPID\}"
    r"|(?:^|[\s|&;(`])(?:/\S*/)?(?:e|f|r)?grep\b[^;\n|&)`]*"
    r"(?:\s--invert-match\b|\s-[A-Za-z]*v[A-Za-z]*\b)",
)
#: ``pgrep`` short flags that consume the remainder of the flag cluster (e.g.
#: ``-ufrank``) or the NEXT token (e.g. ``-u frank``) as their argument, so a
#: flag value is never mistaken for ``-f`` or a pattern.
_PGREP_SHORT_VALUE_FLAGS = frozenset({"d", "F", "g", "G", "j", "O", "P", "r", "s", "t", "u", "U"})
_PGREP_LONG_VALUE_FLAGS = frozenset(
    {
        "--delimiter",
        "--pidfile",
        "--pgroup",
        "--group",
        "--parent",
        "--session",
        "--terminal",
        "--euid",
        "--uid",
        "--older",
        "--ns",
        "--nslist",
        "--cgroup",
        "--signal",
    }
)
#: Bare redirection operators whose target lives in the NEXT token (checked BEFORE
#: attached redirects so ``> /dev/null`` and ``2> /tmp/[a]b`` skip both tokens).
_BARE_REDIRECT_RE = re.compile(r"^(?:\d*(?:>>?|<>|<&?|>&|<<-?)|&>>?)$")
#: Self-contained redirection tokens with an attached target (``>/dev/null``, ``2>&1``).
_ATTACHED_REDIRECT_RE = re.compile(r"^(?:\d*(?:>>?|<>|<&?|>&|<<-?)|&>>?).+$")
#: Shell command-position prefix keywords that leave the following word in command position.
_CMD_PREFIX_KEYWORDS = frozenset({"!", "if", "then", "else", "elif", "time", "nohup", "command"})


def _scan_single_quoted(text: str, i: int) -> int:
    """Advance past a single-quoted span starting at ``text[i] == "'"``."""
    n = len(text)
    i += 1
    while i < n and text[i] != "'":
        i += 1
    return i + 1 if i < n else i


def _scan_backtick(text: str, i: int) -> int:
    """Advance past a backtick command substitution starting at ``text[i] == "`"``."""
    n = len(text)
    i += 1
    while i < n and text[i] != "`":
        if text[i] == "\\" and i + 1 < n:
            i += 2
        else:
            i += 1
    return i + 1 if i < n else i


def _scan_double_quoted(text: str, i: int) -> int:
    """Advance past a double-quoted span starting at ``text[i] == '"'`` with nested ``$(...)``."""
    n = len(text)
    i += 1
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c == '"':
            return i + 1
        if c == "$" and i + 1 < n and text[i + 1] == "(":
            i = _scan_cmd_subst(text, i)
            continue
        if c == "`":
            i = _scan_backtick(text, i)
            continue
        i += 1
    return i


def _scan_cmd_subst(text: str, i: int) -> int:
    """Advance past a ``$(...)`` command substitution starting at ``text[i:i+2] == '$('``."""
    n = len(text)
    i += 2
    depth = 1
    while i < n and depth > 0:
        c = text[i]
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c == "'":
            i = _scan_single_quoted(text, i)
            continue
        if c == '"':
            i = _scan_double_quoted(text, i)
            continue
        if c == "`":
            i = _scan_backtick(text, i)
            continue
        if c == "$" and i + 1 < n and text[i + 1] == "(":
            i = _scan_cmd_subst(text, i)
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        i += 1
    return i


def _parse_heredoc_delimiter(command: str, start: int) -> tuple[str, int]:
    """Read a heredoc delimiter word starting at ``start`` (after ``<<``/``<<-``).

    Returns ``(unquoted_delimiter, end_index)`` so ``<<'EOF'``, ``<<"EOF"``,
    ``<<\\EOF``, and ``<<EOF`` all match their terminating line accurately.
    """
    n = len(command)
    i = start
    chars: list[str] = []
    while i < n:
        c = command[i]
        if c in " \t\r\n;|&()<>":
            break
        if c == "\\":
            if i + 1 < n:
                chars.append(command[i + 1])
                i += 2
            else:
                i += 1
            continue
        if c == "'":
            i += 1
            while i < n and command[i] != "'":
                chars.append(command[i])
                i += 1
            if i < n:
                i += 1
            continue
        if c == '"':
            i += 1
            while i < n and command[i] != '"':
                if command[i] == "\\" and i + 1 < n:
                    chars.append(command[i + 1])
                    i += 2
                else:
                    chars.append(command[i])
                    i += 1
            if i < n:
                i += 1
            continue
        chars.append(c)
        i += 1
    return "".join(chars), i


def _skip_heredoc_bodies(command: str, i: int, pending: list[tuple[str, bool]]) -> int:
    """Skip pending heredoc bodies starting immediately after a newline at ``i``."""
    n = len(command)
    while pending and i < n:
        delim, strip_tabs = pending.pop(0)
        while i < n:
            nl = command.find("\n", i)
            if nl == -1:
                line = command[i:]
                i = n
            else:
                line = command[i:nl]
                i = nl + 1
            candidate = line.rstrip("\r")
            if strip_tabs:
                candidate = candidate.lstrip("\t")
            if candidate == delim:
                break
    pending.clear()
    return i


def _scan_shell_tokens(command: str) -> list[tuple[str, str, int, int]]:
    """Lightweight quote-, heredoc-, and comment-aware shell tokenizer for loop analysis.

    Returns ``(kind, text, start, end)`` where ``kind`` is ``"word"`` or ``"op"``.
    Skips heredoc bodies (``<<EOF`` / ``<<'EOF'`` / ``<<-EOF``, ignoring here-strings
    ``<<<``), distinguishes true background ``&`` from redirections (``2>&1``,
    ``>&2``, ``&>``) and logical ``&&``, recognizes ``case`` terminators (``;;``,
    ``;&``, ``;;&``), and keeps nested double-quoted ``$(...)`` inside its enclosing
    word so command-substitution quotes/parentheses never fragment tokens or look like
    subshell ``( ... )`` groups.
    """
    tokens: list[tuple[str, str, int, int]] = []
    pending_heredocs: list[tuple[str, bool]] = []
    n = len(command)
    i = 0
    at_word_start = True
    while i < n:
        ch = command[i]
        if ch in " \t\r":
            i += 1
            continue
        if ch == "\n":
            tokens.append(("op", "\n", i, i + 1))
            i += 1
            if pending_heredocs:
                i = _skip_heredoc_bodies(command, i, pending_heredocs)
            at_word_start = True
            continue
        if ch == "#" and at_word_start:
            while i < n and command[i] != "\n":
                i += 1
            continue
        # Three-char operators: here-string `<<<` (NOT a heredoc!) and case `;;&`
        three = command[i : i + 3]
        if three == ";;&":
            tokens.append(("op", three, i, i + 3))
            i += 3
            at_word_start = True
            continue
        if three == "<<<":
            start = i
            i += 3
            while i < n and command[i] not in " \t\r\n;|&()<>":
                if command[i] == "'":
                    i = _scan_single_quoted(command, i)
                elif command[i] == '"':
                    i = _scan_double_quoted(command, i)
                else:
                    i += 1
            tokens.append(("word", command[start:i], start, i))
            at_word_start = False
            continue
        # Two-char control/redirection operators
        two = command[i : i + 2]
        if two in ("&&", "||", ";;", ";&"):
            tokens.append(("op", two, i, i + 2))
            i += 2
            at_word_start = True
            continue
        if two == "<<":
            # Heredoc operator (`<<` or `<<-`); record delimiter so lines after
            # the next newline up to the closing delimiter are skipped cleanly.
            start = i
            i += 2
            strip_tabs = False
            if i < n and command[i] == "-":
                strip_tabs = True
                i += 1
            op_end = i
            delim_scan = i
            while delim_scan < n and command[delim_scan] in " \t":
                delim_scan += 1
            delim, delim_end = _parse_heredoc_delimiter(command, delim_scan)
            if delim:
                pending_heredocs.append((delim, strip_tabs))
            if delim_scan == op_end and delim_end > op_end:
                # Attached delimiter (`<<EOF` / `<<'EOF'`): single redirect word.
                i = delim_end
                tokens.append(("word", command[start:i], start, i))
            else:
                # Spaced delimiter (`<< 'EOF'`): emit bare `<<`/`<<-` and delimiter word.
                tokens.append(("word", command[start:op_end], start, op_end))
                if delim_end > delim_scan:
                    tokens.append(("word", command[delim_scan:delim_end], delim_scan, delim_end))
                    i = delim_end
            at_word_start = False
            continue
        if two in (">&", "<&", "&>", ">>"):
            # Consume the redirection operator plus any immediately attached target
            # word so ``2>&1`` / ``&>/dev/null`` never produces a standalone ``&``.
            start = i
            i += 2
            if two == "&>" and i < n and command[i] == ">":
                i += 1
            while i < n and command[i] not in " \t\r\n;|&()<>":
                if command[i] == "\\":
                    i += 2 if i + 1 < n else 1
                elif command[i] == "'":
                    i = _scan_single_quoted(command, i)
                elif command[i] == '"':
                    i = _scan_double_quoted(command, i)
                else:
                    i += 1
            tokens.append(("word", command[start:i], start, i))
            at_word_start = False
            continue
        if ch in ";|&()":
            tokens.append(("op", ch, i, i + 1))
            i += 1
            at_word_start = True
            continue
        if ch in "<>":
            start = i
            i += 1
            while i < n and command[i] not in " \t\r\n;|&()<>":
                if command[i] == "\\":
                    i += 2 if i + 1 < n else 1
                elif command[i] == "'":
                    i = _scan_single_quoted(command, i)
                elif command[i] == '"':
                    i = _scan_double_quoted(command, i)
                else:
                    i += 1
            tokens.append(("word", command[start:i], start, i))
            at_word_start = False
            continue
        # Ordinary word (may include quotes, escapes, `$(...)`, backticks, or `2>&1`)
        start = i
        while i < n:
            c = command[i]
            if c == "\\":
                i += 2 if i + 1 < n else 1
                continue
            if c == "'":
                i = _scan_single_quoted(command, i)
                continue
            if c == '"':
                i = _scan_double_quoted(command, i)
                continue
            if c == "`":
                i = _scan_backtick(command, i)
                continue
            if c == "$" and i + 1 < n and command[i + 1] == "(":
                i = _scan_cmd_subst(command, i)
                continue
            # Keep fd-prefixed redirections like `2>&1`, `1>/dev/null`, or `0<<EOF` as one word.
            if c in "<>" and command[start:i].isdigit():
                if command[i : i + 2] == "<<" and command[i : i + 3] != "<<<":
                    i += 2
                    strip_tabs = False
                    if i < n and command[i] == "-":
                        strip_tabs = True
                        i += 1
                    delim_scan = i
                    while delim_scan < n and command[delim_scan] in " \t":
                        delim_scan += 1
                    delim, delim_end = _parse_heredoc_delimiter(command, delim_scan)
                    if delim:
                        pending_heredocs.append((delim, strip_tabs))
                    if delim_scan == i and delim_end > i:
                        i = delim_end
                    break
                i += 1
                if i < n and command[i] in "&<>":
                    i += 1
                continue
            if c in " \t\r\n;|&()<>":
                break
            i += 1
        word = command[start:i]
        if word in ("{", "}"):
            tokens.append(("op", word, start, i))
            at_word_start = True
        else:
            tokens.append(("word", word, start, i))
            at_word_start = False
    return tokens


def _token_followed_by_background(tokens: list[tuple[str, str, int, int]], close_idx: int) -> bool:
    """Return True if token at ``close_idx`` is terminated by a background ``&``."""
    j = close_idx + 1
    while j < len(tokens):
        kind, text, _s, _e = tokens[j]
        if kind == "op":
            return text == "&"
        # Check bare 2-token redirects (`> /dev/null`, `2> err.log`) BEFORE attached
        # redirects (`>/dev/null`, `2>&1`) so spaced targets are skipped cleanly.
        if _BARE_REDIRECT_RE.match(text):
            if j + 1 < len(tokens) and tokens[j + 1][0] == "word":
                j += 2
                continue
            return False
        if _ATTACHED_REDIRECT_RE.match(text) or _REDIRECT_RE.match(text):
            j += 1
            continue
        return False
    return False


def _extract_foreground_while_loops(command: str) -> list[tuple[str, str]]:
    """Return ``(condition_text, body_text)`` for each foreground ``while``/``until`` loop."""
    tokens = _scan_shell_tokens(command)
    # Track open grouping frames `(` / `{` with the loops nested inside them so
    # `( while ...; done ) &` marks every enclosed loop as backgrounded.
    group_stack: list[tuple[str, list[int]]] = []
    # Pending loops: [loop_kind ("while" | "other"), cond_start, do_start, body_start].
    # Tracking `for` / `select` alongside `while` / `until` prevents an inner
    # `for ... done` from prematurely popping an enclosing `while` loop.
    loop_stack: list[list[object]] = []
    # Active `case ... in ... esac` frames: "header" | "pattern" | "body" so
    # case-branch pattern `(` / `)` never corrupt `group_stack`.
    case_stack: list[str] = []
    # Completed loops: [cond_text, body_text, is_backgrounded]
    completed: list[list[object]] = []
    # Tracks whether the next word sits in command position (where keywords like
    # `while`/`until`/`do`/`done`/`for`/`case` are recognised by bash).
    cmd_pos = True

    for idx, (kind, text, start, end) in enumerate(tokens):
        # Handle `case` header/pattern states before general op/keyword parsing so
        # pattern `(` / `)` / `|` never touch `group_stack` or `loop_stack`.
        if case_stack:
            state = case_stack[-1]
            if state == "header":
                if kind == "word" and text == "in":
                    case_stack[-1] = "pattern"
                    cmd_pos = True
                continue
            if state == "pattern":
                if kind == "word" and text == "esac":
                    case_stack.pop()
                    cmd_pos = False
                    continue
                if kind == "op" and text == ")":
                    case_stack[-1] = "body"
                    cmd_pos = True
                    continue
                # Pattern words, optional leading `(`, alternation `|`, or newlines.
                continue

        if kind == "op":
            if text in (";;", ";&", ";;&"):
                if case_stack and case_stack[-1] == "body":
                    case_stack[-1] = "pattern"
                cmd_pos = True
                continue
            if text in ("(", "{"):
                group_stack.append((text, []))
                cmd_pos = True
            elif text in (")", "}"):
                expected_open = "(" if text == ")" else "{"
                if group_stack and group_stack[-1][0] == expected_open:
                    _opener, enclosed = group_stack.pop()
                    if _token_followed_by_background(tokens, idx):
                        for comp_idx in enclosed:
                            completed[comp_idx][2] = True
                    elif group_stack:
                        group_stack[-1][1].extend(enclosed)
                cmd_pos = False
            else:
                cmd_pos = True
            continue

        if cmd_pos and text == "case":
            case_stack.append("header")
            cmd_pos = False
            continue
        if cmd_pos and text == "esac" and case_stack:
            case_stack.pop()
            cmd_pos = False
            continue
        if cmd_pos and text in ("while", "until"):
            loop_stack.append(["while", end, None, None])
            cmd_pos = True
            continue
        if cmd_pos and text in ("for", "select"):
            loop_stack.append(["other", None, None, None])
            cmd_pos = False
            continue
        if cmd_pos and text == "do" and loop_stack and loop_stack[-1][2] is None:
            loop_stack[-1][2] = start
            loop_stack[-1][3] = end
            cmd_pos = True
            continue
        if cmd_pos and text == "done" and loop_stack:
            loop_kind, cond_start, do_start, body_start = loop_stack.pop()
            if (
                loop_kind == "while"
                and isinstance(cond_start, int)
                and isinstance(do_start, int)
                and isinstance(body_start, int)
            ):
                is_bg = _token_followed_by_background(tokens, idx)
                comp_idx = len(completed)
                completed.append([command[cond_start:do_start], command[body_start:start], is_bg])
                if group_stack:
                    group_stack[-1][1].append(comp_idx)
            cmd_pos = False
            continue
        # Preserve command position across control-flow / prefix keywords
        # (`if`/`then`/`else`/`elif`/`time`/`nohup`/`command`/`!`) and inline
        # env assignments (`FOO=bar while ...`).
        if cmd_pos and text in _CMD_PREFIX_KEYWORDS:
            cmd_pos = True
        elif cmd_pos and "=" in text and not text.startswith(("'", '"', "=")):
            cmd_pos = True
        else:
            cmd_pos = False

    return [(str(cond), str(body)) for cond, body, is_bg in completed if not bool(is_bg)]


def _body_contains_sleep(body: str) -> bool:
    """Return True if ``body`` invokes ``sleep`` outside quotes/comments/heredocs."""
    tokens = _scan_shell_tokens(body)
    cmd_pos = True
    for kind, text, _start, _end in tokens:
        if kind == "op":
            cmd_pos = True
            continue
        if cmd_pos:
            if text in _CMD_PREFIX_KEYWORDS or text == "do":
                cmd_pos = True
                continue
            if "=" in text and not text.startswith(("'", '"', "=")):
                cmd_pos = True
                continue
            prog = os.path.basename(search_guard._unquote(text))
            if prog == "sleep":
                return True
            cmd_pos = False
    return False


def _extract_cmd_substs_in_word(word: str) -> list[str]:
    """Return inner command strings from ``$(...)`` and backticks outside single quotes."""
    inner_cmds: list[str] = []
    n = len(word)
    i = 0
    in_double = False
    while i < n:
        c = word[i]
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if not in_double and c == "'":
            i = _scan_single_quoted(word, i)
            continue
        if c == '"':
            in_double = not in_double
            i += 1
            continue
        if c == "$" and i + 1 < n and word[i + 1] == "(":
            end = _scan_cmd_subst(word, i)
            inner = word[i + 2 : end - 1] if end > i + 2 and word[end - 1] == ")" else word[i + 2 :]
            inner_cmds.append(inner)
            i = end
            continue
        if c == "`":
            end = _scan_backtick(word, i)
            inner = word[i + 1 : end - 1] if end > i + 1 and word[end - 1] == "`" else word[i + 1 :]
            inner_cmds.append(inner)
            i = end
            continue
        i += 1
    return inner_cmds


def _pgrep_segments_from_condition(condition: str) -> list[list[str]]:
    """Extract word lists for every ``pgrep`` invocation inside a loop condition.

    Descends into ``$(...)`` and backtick command substitutions (including nested
    double-quoted ``"$(pgrep -fc "...")"``) so every ``pgrep`` call is inspected cleanly.
    """
    found: list[list[str]] = []

    def _collect(snippet: str, depth: int) -> None:
        if depth > 4 or "pgrep" not in snippet:
            return
        tokens = _scan_shell_tokens(snippet)
        # First descend into any command substitutions embedded inside tokens.
        for kind, text, _s, _e in tokens:
            if kind != "word":
                continue
            if "$(" in text or "`" in text:
                for inner in _extract_cmd_substs_in_word(text):
                    _collect(inner, depth + 1)

        # Now scan simple commands in ``snippet`` for direct ``pgrep`` calls.
        current_cmd: list[str] = []

        def _flush() -> None:
            if not current_cmd:
                return
            idx = 0
            while idx < len(current_cmd) and (
                current_cmd[idx] in _CMD_PREFIX_KEYWORDS
                or ("=" in current_cmd[idx] and not current_cmd[idx].startswith(("'", '"', "=")))
            ):
                idx += 1
            if idx < len(current_cmd):
                prog = os.path.basename(search_guard._unquote(current_cmd[idx]))
                if prog == "pgrep":
                    found.append(current_cmd[idx + 1 :])
            current_cmd.clear()

        for kind, text, _s, _e in tokens:
            if kind == "op":
                _flush()
            else:
                current_cmd.append(text)
        _flush()

    _collect(condition, 0)
    return found


def _is_self_matching_pgrep_args(args: list[str]) -> bool:
    """Return True if ``pgrep`` args use ``-f``/``--full`` without bracket-escaping."""
    has_full = False
    patterns: list[str] = []
    i = 0
    end_of_opts = False
    while i < len(args):
        raw = args[i]
        i += 1
        # Check bare 2-token redirects (`> /tmp/[a]b`, `2> /dev/null`) BEFORE
        # attached redirects so redirect targets are never parsed as patterns.
        if _BARE_REDIRECT_RE.match(raw):
            i += 1
            continue
        if _ATTACHED_REDIRECT_RE.match(raw) or _REDIRECT_RE.match(raw):
            continue
        word = search_guard._unquote(raw)
        if not end_of_opts and word == "--":
            end_of_opts = True
            continue
        if not end_of_opts and word.startswith("--"):
            if word == "--full":
                has_full = True
            elif word in _PGREP_LONG_VALUE_FLAGS:
                i += 1
            continue
        if not end_of_opts and word.startswith("-") and len(word) > 1:
            flags = word[1:]
            for pos, flag in enumerate(flags):
                if flag in _PGREP_SHORT_VALUE_FLAGS:
                    # A value-taking short flag consumes either the remainder of
                    # this cluster (e.g. ``-ufrank``) or the next token (``-u frank``).
                    if pos == len(flags) - 1:
                        i += 1
                    break
                if flag == "f":
                    has_full = True
            continue
        patterns.append(word)

    if not has_full or not patterns:
        return False
    # Bracket-escape idiom (`pgrep -f "[s]eqfit.py"`) prevents self-matching.
    return not any(_BRACKET_ESCAPE_RE.search(pat) is not None for pat in patterns)


def _pgrep_loop_block_message(offered: frozenset[str] | None = None) -> str:
    """Clear refusal explaining why ``while pgrep -f ...; do sleep ...`` hangs forever."""
    head = (  # i18n: ignore model-facing tool refusal
        "blocked: this foreground loop polls `pgrep -f` with `sleep`, which "
        "always self-matches the enclosing `bash -c` command line and loops "
        "until timeout."
    )
    bullets = [
        (  # i18n: ignore model-facing tool refusal
            "  - `wait $pid` (for a child started in this shell) or "
            "`tail --pid=$pid -f /dev/null` (for an existing PID)"
        ),
    ]
    if offered is None or "wait" in offered:
        bullets.append(  # i18n: ignore model-facing tool refusal
            "  - `background: true` for the long-running command + `wait` on its job id"
        )
    bullets.append(  # i18n: ignore model-facing tool refusal
        "  - `pgrep -f '[p]attern'` (bracket-escape the first character so "
        "`pgrep -f` cannot match its own shell command line) or exclude `$$`/`$PPID`"
    )
    bullets.append(  # i18n: ignore model-facing tool refusal
        f"  - `{ALLOW_ENV}=1` prefixed inline if you intentionally want this loop as written"
    )
    return "\n".join(
        [
            head,
            "Do one of:",  # i18n: ignore model-facing tool refusal
            *(f"{b};" for b in bullets[:-1]),
            f"{bullets[-1]}.",
        ]
    )


def check_self_matching_pgrep_loop(
    command: str, *, offered: frozenset[str] | None = None
) -> str | None:
    """Refuse a foreground ``while``/``until`` sleep loop polling unescaped ``pgrep -f``.

    Why: ``bash`` executes every tool command as ``bash -c "<command>"``, so the
    entire command text lives in the shell process's own ``/proc/<pid>/cmdline``.
    A foreground loop such as ``while pgrep -f seqfit.py; do sleep 5; done`` or
    ``while [ $(pgrep -fc "python3 seqfit2.py") -gt 0 ]; do sleep 10; done``
    matches its own ``bash -c`` process on every iteration and hangs until the
    command timeout expires.

    Zero-FP posture — fires ONLY when ALL four hold:
    1. foreground ``while``/``until`` loop with ``sleep`` in its body (skipped
       when backgrounded via ``done &`` or ``( while ...; done ) &``, when
       ``background=True`` at the caller, or when ``LOCAL_OPERATOR_ALLOW_LONG_SLEEP=1``
       is present inline);
    2. loop condition invokes ``pgrep`` with ``-f`` / combined short flag
       containing ``f`` (``-fc``, ``-fl``, ``-fa``, ``-fx``) / ``--full``;
    3. pattern does NOT use the bracket-escape idiom ``[x]foo``;
    4. loop condition does NOT exclude ``$$`` / ``$PPID`` / ``grep -v``.
    """
    if "pgrep" not in command or "sleep" not in command:
        return None
    if _ALLOW_INLINE_RE.search(command) is not None:
        return None
    for condition, body in _extract_foreground_while_loops(command):
        if "pgrep" not in condition or "sleep" not in body:
            continue
        if not _body_contains_sleep(body):
            continue
        if _SELF_PID_EXCLUSION_RE.search(condition) is not None:
            continue
        for pgrep_args in _pgrep_segments_from_condition(condition):
            if _is_self_matching_pgrep_args(pgrep_args):
                return _pgrep_loop_block_message(offered)
    return None
