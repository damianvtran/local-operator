"""Exact-value credential scrubbing primitives (stdlib-only, Python 3.10+ safe).

**Why this module exists beside :mod:`local_operator.redaction_shapes`.**
:mod:`local_operator.redaction_shapes` carries the full credential-shape regex
table, which relies on Python 3.11+ possessive quantifiers and atomic groups
(``*+``, ``++``, ``(?>...)``). External ``eval`` workers spawned under a
workspace or system Python 3.10 interpreter (for example Ubuntu 22.04
``/usr/bin/python3``) only ever need the exact-value scrubber
(:class:`StreamMasker` and :func:`scrub_values`) — never the shape table.

Keeping these stdlib-only, Python 3.10-compatible primitives here lets
:mod:`local_operator.tools.eval_worker` and
:mod:`local_operator.secrets.runtime` run on Python 3.10+ with zero internal
package dependencies, while :mod:`local_operator.redaction_shapes` re-exports
every symbol verbatim so existing callers are unchanged.
"""

from __future__ import annotations

import base64
import functools
import json
import re
import urllib.parse
from typing import Iterable, Optional, Pattern, Sequence

REDACTION_MARKER = "[redacted]"
"""What a credential is replaced with in anything about to be surfaced.

Defined here rather than in the HTTP client because every surface shares it: a
second marker string in a second module is how two redaction paths drift into
disagreeing about what a scrubbed value looks like, and the marker is also what
:func:`scrub_shapes` uses to avoid re-masking what it has already masked.
"""


# --- the exact-VALUE pass: WHICH SPELLINGS of a known value are masked ---------
#
# A known value used to be masked by its own bytes, and the incident this
# section was written for is why that is not enough: an agent that could not
# read a hostname the mask kept replacing printed it REVERSED
# (``moc.avrenimog.aq.ppa-aq``) and the reversal walked straight past the mask.
# The control here is an output FILTER, so transforming the value before
# printing it defeats the filter for exactly as long as the filter knows one
# spelling of it.
#
# The fix is a CLOSED SET OF SPELLINGS per value — the cheap transforms, each
# one deterministic and reversible by inspection — and deliberately not an
# entropy or "looks random" heuristic. See the note on :data:`CREDENTIAL_SHAPES`:
# such a rule cannot tell a credential from a build id, and a mask that eats
# build ids is one the operator learns to distrust.
#
# WHAT THIS DOES NOT COVER, stated rather than implied. This is a spelling list,
# not a decoder. A value put through a transform the list does not enumerate
# (rot13, a double base64, a byte-wise Caesar shift, an escape form nobody
# prints) still passes, and a value SHORTER than the floor below gets its
# permutations skipped entirely (its JSON escaping is still enumerated, under
# the second and separate SPELLING-length bound — see
# :data:`_SHORT_ESCAPE_MIN_SPELLING_LEN`). Both residuals have the same shape as
# the shape table's own (see the module docstring): the pass narrows the gap, it
# does not close it.

#: The shortest value whose TRANSFORMED spellings are masked at all.
#:
#: A floor, not a tuning knob, and it comes from the other direction of this
#: same policy: over-masking is a defect. Every family below is a permutation of
#: the value, so the shorter the value, the likelier its permutation is a string
#: ordinary output already contains — the reversal of an eight-character value
#: is a real English word often enough (``atled``/``delta``), and a two-byte hex
#: spelling is a plausible run in any hex dump. Masking those by accident blinds
#: the agent to ordinary tool output, which is the failure this module's
#: negative corpus exists to prevent.
#:
#: 12 is chosen against what a credential LOOKS like rather than against a
#: computed probability: the shortest real API key, session token or password
#: worth registering is far longer. What the floor costs is bounded and
#: understood — a six-character registered value still has its verbatim spelling
#: masked by the pre-existing rule, unchanged; only its permutations are
#: skipped, so a value under the floor keeps its permutations unenumerated. One
#: family is NOT a permutation and is enumerated for it anyway, under a separate
#: bound: the JSON escaping of the value — see
#: :data:`_SHORT_ESCAPE_MIN_SPELLING_LEN` for that bound and for why the two
#: cannot be one number.
_TRANSFORM_MIN_VALUE_LEN = 12

#: The shortest JSON-ESCAPED spelling a value BELOW the floor above may contribute.
#:
#: A second bound rather than a lowering of the first, because it answers a
#: different question. ``_TRANSFORM_MIN_VALUE_LEN`` is about a PERMUTATION of the
#: value colliding with ordinary output; this one is about how much escaped text a
#: collision would have to be before it is a plausible run in someone else's
#: document. One escape is a plausible run inside any JSON body (``\\u00e9`` is six
#: characters), so it never qualifies on its own; twelve characters is two escapes
#: at minimum, which is the shortest and weakest spelling this admits.
#:
#: **A bound is not a guarantee, and the risk it leaves is real rather than a
#: rounding-off.** These are VALUE-SPECIFIC sequences, so a collision means
#: ordinary output that happens to carry THIS value's escaping. Whether that
#: happens is a property of the corpus being read and of how short the needle is,
#: so no zero-collision claim is made at any length, and the shortest spelling this
#: bound admits is the one most likely to collide by construction. It is reachable
#: on the real path — a two-character registered value masked an unrelated escaped
#: document, one marker where the unpatched base produced none. The consequence is
#: OVER-masking, never a release, and it is strictly narrower than what the same
#: value already had: its verbatim spelling has no floor at all, so two adjacent
#: characters of ordinary text were already being rewritten before this family
#: existed. The sampled rates behind that reading are review evidence on the pull
#: request, deliberately not restated here — a product comment quoting a
#: simulation figure invites it to be read as a probability guarantee.
#:
#: The bound is on the SPELLING, not on the value, and the two are far apart: an
#: eight-character CJK value escapes to forty-eight characters. The COVERAGE
#: residual it leaves is stated rather than implied: a value whose escaping is
#: shorter than this keeps its verbatim spelling alone, so a one-character CJK
#: value (``\\u79d8``, six characters) is still unclosed here. The OVER-MASKING
#: residual is the at-the-bound collision above.
_SHORT_ESCAPE_MIN_SPELLING_LEN = 12

#: The separators a "characters spread out" spelling may be built from.
#:
#: ``sed 's/./& /g'``-style evasion inserts ONE uniform separator between every
#: character of the value, which is deterministically decidable — one spelling
#: per separator, and the set is closed and short. A MIXED run (a space after
#: one character, a dot after the next) is deliberately NOT in the set:
#: enumerating separator combinations is exponential in the value's length,
#: which is the shape a bounded policy has to refuse.
_SEPARATOR_RUN_SEPARATORS = (" ", "-", ".", ":", "\n")

#: A percent-escape and a ``\\uXXXX`` escape, for the case-swapped spellings.
#: Anchored on the escape's own introducer so the substitution can only ever
#: touch digits INSIDE an escape — an ordinary character of the value is left
#: exactly as the encoder wrote it (see :func:`_lowered_escape_digits`).
_PERCENT_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_UNICODE_ESCAPE_RE = re.compile(r"\\u[0-9A-Fa-f]{4}")

#: The same escape with its introducer and its four hex digits in separate groups,
#: for the one rewrite that has to touch the digits and leave the ``\u`` alone —
#: see :func:`_uppercased_json_escape_digits` for what uppercasing the whole match
#: produces (it is not a JSON escape).
_UNICODE_ESCAPE_DIGITS_RE = re.compile(r"(\\u)([0-9A-Fa-f]{4})")


def _lowered_escape_digits(text: str) -> str:
    """``text`` with every escape's HEX DIGITS lowercased, and nothing else.

    Only the digits: a percent-encoded spelling carries ordinary characters of
    the value beside its escapes (``quote`` leaves unreserved bytes alone), and
    lowercasing those would produce a string that is not a spelling of the value
    at all — over-masking a different string, which is a defect in this module.
    """
    return _PERCENT_ESCAPE_RE.sub(lambda match: match.group(0).lower(), text)


def _uppered_unicode_digits(text: str) -> str:
    """``text`` with every ``\\uXXXX`` escape uppercased, introducer included.

    The same discipline as :func:`_lowered_escape_digits` and for the same
    reason: ``json.dumps`` writes ``\\n``, ``\\"`` and ``\\\\`` with lowercase
    letters that are part of the escape's SPELLING, and uppercasing those would
    yield a string no encoder emits.

    **It uppercases the ``\\u`` as well as the digits, so what it returns is not a
    JSON escape** (``\\u00e9`` becomes ``\\U00E9``, which a decoder refuses). The
    family list below carries that string as a needle and is deliberately left as
    it is — those spellings are the floor's own and must not move — while the
    below-floor family, whose candidates have to decode back to their value, uses
    :func:`_uppercased_json_escape_digits` instead.

    **A TEXTUAL rule, so it is correct only where the ``\\u`` introducers it sees
    are real escapes.** A value carrying a LITERAL backslash-u sequence is escaped
    by ``json.dumps`` to ``\\\\uXXXX``, and the introducer this regex then finds is
    the SECOND backslash — the rewrite yields the escape of a different scalar.
    """
    return _UNICODE_ESCAPE_RE.sub(lambda match: match.group(0).upper(), text)


def _uppercased_json_escape_digits(text: str) -> str:
    """``text`` with every ``\\uXXXX`` escape's HEX DIGITS uppercased, ``\\u`` intact.

    The sibling of :func:`_uppered_unicode_digits`, and the reason it exists
    rather than that one being reused: that helper uppercases the whole match, so
    it rewrites the introducer too and emits ``\\U00E9`` — which is not a JSON
    escape, so no decoder accepts it and it is not a spelling of the value it was
    derived from. No encoder in this tree produces that form either, so where it
    is already used it is a needle that can only match text already carrying it;
    the floor's family list keeps it, because those spellings must not move, while
    the below-floor family — whose candidates have to decode back to their value —
    uses this function instead.
    """
    return _UNICODE_ESCAPE_DIGITS_RE.sub(
        lambda match: match.group(1) + match.group(2).upper(), text
    )


def _decodes_to_value(candidate: str, value: str) -> bool:
    """Whether ``candidate`` is a JSON string BODY that decodes to ``value``.

    The guard that stops a TEXTUAL rewrite being trusted as a spelling:
    ``json.loads`` is the decoder a reader of that output would use, so asking it
    is the same question the mask is answering. A candidate it refuses (a form no
    encoder produces) is not a spelling, and neither is one that decodes to a
    different string — masking that would rewrite text no session registered.
    """
    try:
        return json.loads('"' + candidate + '"') == value
    except ValueError:  # a candidate the decoder refuses is not a spelling
        return False


def _json_escape_spellings(value: str) -> list[str]:
    """The JSON-string spellings of ``value``, each verified to decode back to it.

    Both spellings an encoder emits for one scalar: the default ASCII-escaped
    interior (``json.dumps`` writes everything outside ASCII as ``\\uXXXX``) and
    the same with every escape's hex digits uppercased, which is what a
    hand-rolled encoder or an upper-casing tool leaves behind and is the same
    scalar either way (``\\u00E9`` and ``\\u00e9`` decode identically).

    The uppercased candidate is offered only when it SURVIVES the round trip.
    Two ways it can fail, both textual-rule failures rather than decoder ones:
    :func:`_uppercased_json_escape_digits` only ever rewrites digits, but a value
    carrying a LITERAL backslash-u sequence has that sequence rewritten instead of
    an escape (``json.dumps`` escapes the value's own backslash first, so the
    ``\\u`` the regex finds is content, not an introducer), which yields the
    escape of a DIFFERENT scalar; and the decoder refuses anything that is not an
    escape at all. Either would be a needle for text this session never
    registered — masking it is the over-masking defect — so a candidate that does
    not decode to ``value`` is dropped.

    Deliberately narrower than the family list at or over the floor: the
    ``ensure_ascii=False`` interior is not here (for a value needing no escaping
    it IS the value, and for one that does it is a spelling no producer in this
    tree emits), nor are the reversal, base64, hex, percent or separator-spread
    families, whose PERMUTATIONS stay behind the value floor.
    """
    escaped = json.dumps(value)[1:-1]
    candidates = [escaped, _uppercased_json_escape_digits(escaped)]
    return [candidate for candidate in candidates if _decodes_to_value(candidate, value)]


def _below_floor_forms(value: str) -> tuple[str, ...]:
    """The spellings a value BELOW the transform floor gets, longest first.

    Every family behind the floor stays skipped — a short value's reversal,
    base64, hex, percent and spread spellings are strings ordinary output already
    contains, which is the whole reason the floor exists. ONE family is a
    different kind of thing and is enumerated anyway: the JSON ESCAPING of the
    value, which is not a permutation but the value's own bytes written the way
    every JSON producer writes them. It is the case the floor left open where a
    short value still travels — a multi-byte value (CJK, Cyrillic, Devanagari), a
    newline, a quote — arriving in a tool result as a ``\\uXXXX`` run while the
    session holds only the verbatim bytes.

    Two bounds hold that widening back, neither of them a guarantee: only a
    spelling of at least :data:`_SHORT_ESCAPE_MIN_SPELLING_LEN` characters is
    offered, and each one must decode back to the value
    (:func:`_json_escape_spellings`). What the spelling bound still admits — an
    unrelated document carrying this value's escaping — is measured beside that
    constant rather than claimed away. The verbatim spelling is always masked,
    unchanged.
    """
    forms = [value]
    forms += [
        spelling
        for spelling in _json_escape_spellings(value)
        if len(spelling) >= _SHORT_ESCAPE_MIN_SPELLING_LEN
    ]
    # The same de-duplication and longest-first rule as the full family list
    # below, for the same reasons (a shorter spelling that is a prefix of a longer
    # one must not run first and leave the longer one's tail on screen).
    unique = dict.fromkeys(form for form in forms if form)
    return tuple(sorted(unique, key=len, reverse=True))


def credential_forms(value: str) -> tuple[str, ...]:
    """Every spelling of ``value`` the exact-VALUE pass masks, longest first.

    The list is CLOSED and bounded, and both properties are load-bearing: this
    runs over every settled tool result, so a policy whose cost grows with the
    text it is handed is one review rejects (see :func:`scrub_values` for the
    measurement and the bound).

    **Longest spelling first**, which is the same rule the value list itself
    carries one level up: a shorter spelling that happens to be a prefix of a
    longer one must not run first and leave the longer one's tail on screen.

    The families, and why each is a SPELLING rather than a guess:

    * the verbatim value and its REVERSAL — the evasion measured in production;
    * base64 in all four spellings a command may produce: standard and URL-safe,
      each padded and unpadded;
    * hex, lower and upper case;
    * the three SPACED hex spellings the dump tools actually print — single-space
      byte pairs (``hexdump -C``, ``' '.join(f'{b:02x}' …)``), double-space byte
      pairs (``od -An -tx1``'s column layout) and ``xxd``'s DEFAULT 2-byte
      grouping. ``xxd -p`` is the contiguous form above; plain ``xxd`` is not,
      and a dump is a real accident path (``lop secret get X | xxd``);
    * hex behind a backslash escape (``\\x71``, ``\\x7A``), which is what
      ``repr``, ``xxd -p | sed`` and a shell ``printf`` leave behind;
    * percent-encoding, both the path form (``%20``) and the form-value form
      (``+``), each also with its escape digits lowercased (``%2f`` — the two
      cases are the same encoding, and which one a command emits is a librarian
      choice: ``urllib`` uses upper, hand-rolled encoders use lower);
    * JSON string escaping, both the ASCII-escaped form (``\\u00e9``) and the
      raw-Unicode form, the first also with its digits uppercased;
    * the characters of the value spread by one uniform separator;
    * **below the floor, only the JSON ESCAPING of the value** — the families
      above stay behind the floor, and that one is enumerated under the separate
      SPELLING-length bound (:data:`_SHORT_ESCAPE_MIN_SPELLING_LEN`).

    A value shorter than :data:`_TRANSFORM_MIN_VALUE_LEN` gets its verbatim
    spelling, plus its JSON escaping when that escaping is at least
    :data:`_SHORT_ESCAPE_MIN_SPELLING_LEN` characters and decodes back to the
    value — see both constants for why the two bounds are separate numbers.

    **What the families still do not reach, stated rather than implied.** A hex
    dump of a value longer than one ``xxd`` line (16 bytes) is broken by the
    tool's own line wrap — a newline plus an 8-digit offset prefix every 16
    bytes — so no contiguous needle spans it; and MIXED-case hex digits inside
    one escape (``\\x71Ab``) are not enumerated, because enumerating them is
    2**k forms, which is the exponential shape this policy refuses. The pure
    lower and upper spellings, which is what encoders emit, are covered.
    """
    if not value:
        # The empty value has no spelling; returning ``("",)`` here would let a
        # direct caller put the marker between every character of every text.
        return ()
    if len(value) < _TRANSFORM_MIN_VALUE_LEN:
        return _below_floor_forms(value)
    raw = value.encode("utf-8")
    forms = [value, value[::-1]]
    standard = base64.b64encode(raw).decode("ascii")
    urlsafe = base64.urlsafe_b64encode(raw).decode("ascii")
    forms += [standard, standard.rstrip("="), urlsafe, urlsafe.rstrip("=")]
    hex_lower = raw.hex()
    forms += [hex_lower, hex_lower.upper()]
    # Group from the left like xxd (an odd final byte stands alone). Uppercase
    # the digits before inserting escapes so both spellings keep a lowercase x.
    spaced = raw.hex(" ")
    forms += [
        spaced,
        spaced.replace(" ", "  "),
        raw.hex(" ", -2),
        "\\x" + spaced.replace(" ", "\\x"),
        "\\x" + spaced.upper().replace(" ", "\\x"),
    ]
    quoted = urllib.parse.quote(value, safe="")
    quoted_plus = urllib.parse.quote_plus(value, safe="")
    forms += [quoted, quoted_plus, _lowered_escape_digits(quoted)]
    forms += [quoted_plus, _lowered_escape_digits(quoted_plus)]
    escaped_json = json.dumps(value)[1:-1]
    forms += [
        escaped_json,
        _uppered_unicode_digits(escaped_json),
        json.dumps(value, ensure_ascii=False)[1:-1],
    ]
    forms += [separator.join(value) for separator in _SEPARATOR_RUN_SEPARATORS]
    forms += _requoted_forms(value)
    # De-duplicated first: an alphanumeric value's URL-safe spelling IS its
    # standard one and its percent-encoded spelling IS itself, so without the
    # dedupe a plain value pays several whole-text searches for spellings it has
    # already tried. ``dict.fromkeys`` keeps insertion order, so the sort below
    # is deterministic for ties.
    unique = dict.fromkeys(form for form in forms if form)
    return tuple(sorted(unique, key=len, reverse=True))


def _requoted_forms(value: str) -> list[str]:
    """The spellings shells and Python print a value in when they RE-QUOTE it.

    Why: the bash and eval tools let a verbatim print of a stored value run
    masked (``harness/secret_sinks.py``), and `export -p`, `declare -p`,
    `set -x` xtrace and `repr()` print the value escaped whenever it holds a
    quote, `$`, a backslash or a backtick — most generated passwords and
    every JSON secret. The exact value no longer matched, so the whole value
    reached the result (QA round 1, Q1). Measured on this host for a
    printable-ASCII value: bash 3.2 and 5 `declare -p`/`export -p` (and
    `sh`'s `export -p`) use the double-quote escaping below, bash/zsh xtrace
    and zsh `export -p` the `'\\''` splice, dash the `'"'"'` splice, and
    `repr` its own. Only the INNER text is listed: the delimiters are not the
    value. A value with a newline, a tab or non-ASCII bytes gets ANSI-C
    `$'…'` quoting that differs between shell versions; that case is not
    enumerated here, and the bash tool refuses a re-quoting printer of such a
    value instead (``tools/builtin.py`` ``_preregister_printed_secrets``).
    """
    double_quoted = (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")
    )
    return [
        double_quoted,
        value.replace("'", "'\\''"),
        value.replace("'", "'\"'\"'"),
        repr(value)[1:-1],
    ]


def longest_redaction_form(values: Iterable[Optional[str]]) -> int:
    """The longest spelling any of ``values`` can be published as, in characters.

    For a caller that PUBLISHES a stream in chunks, this is the size of the tail
    it has to keep in hand: a spelling that straddles a cut begins no further
    back than this from the cut, so a chunker that retains this much can always
    find the straddling spelling and move the cut off it (:class:`StreamMasker`).
    It is a property of the VALUE SET, not of the text, which is what makes the
    window bounded by what the session knows rather than by what a command
    prints.

    It is NOT a whole-buffer bound and must not be described as one: the retained
    tail is this much PLUS the spelling it is holding off (window plus needle), so
    a value of N characters whose escaped spelling is 4N holds up to 4N plus the
    window. See :func:`stream_hold_window` for the window itself and
    :data:`_STREAM_HOLD_LIMIT` for the cap on the first term only.
    """
    longest = 0
    for value in values:
        if isinstance(value, str) and value:
            longest = max(longest, max(len(form) for form in credential_forms(value)))
    return longest


#: The cap on the WINDOW a chunker holds back (not on its buffer — see
#: :func:`stream_hold_window`).
#:
#: A bound on the first term of ``window + needle``, deliberately NOT a
#: value-length bound. A registered value is otherwise unbounded (a session can
#: register a pasted blob), and a chunker whose window grew with it would be one
#: a caller can wedge by registering a large one. 64 KiB is far above the longest
#: spelling a real credential has — a 32-character secret's backslash-escaped
#: form is 128 characters — and far below the retention caps the rest of the
#: pipeline uses.
_STREAM_HOLD_LIMIT = 65536


def stream_hold_window(values: Iterable[Optional[str]]) -> int:
    """How many characters a chunker must hold back for ``values``.

    ``min(longest_redaction_form(values), _STREAM_HOLD_LIMIT)`` — one function
    rather than the expression twice, because BOTH chunked surfaces must agree on
    the number: :class:`StreamMasker` for the eval worker's frames and
    ``tools/builtin._PipeRedactor`` for the bash live stream and the peekable job
    tail. A surface that holds a different amount publishes a spelling the other
    one would have held, which is how the bash pipe came to publish a multi-line
    registered value one line at a time (the round-1 blocker: 0 held windows on
    that side against a spelling that contains its own line terminator).

    The number this returns is the WINDOW, not the whole buffer: the buffer a
    caller needs is the window plus the spelling it is holding off.
    """
    return min(longest_redaction_form(values), _STREAM_HOLD_LIMIT)


def straddling_form_start(text: str, cut: int, forms: Sequence[str]) -> int:
    """The start offset of a spelling that straddles ``cut``, or ``-1``.

    A spelling that straddles a cut STARTS in ``[cut - len(form) + 1, cut)`` —
    it begins before the cut and ends after it — so the search is confined to
    that window plus the spelling's own length instead of scanning the buffer to
    its end. That confinement is what makes the rule affordable on an oversized
    registered value, where the unbounded scan dominated the per-read cost
    (round-1 review, F5).

    Returns the EARLIEST straddling start found, and the caller moves its cut
    there and re-checks: moving a cut back can put it inside a spelling that was
    previously clear, so both callers (``StreamMasker._safe_cut`` and
    ``tools/builtin._PipeRedactor._release_point``) run this to a fixed point.

    A one-character spelling is skipped: it cannot straddle a position. Neither
    can an empty one, which :func:`credential_forms` no longer produces.
    """
    for form in forms:
        length = len(form)
        if length <= 1:
            continue
        window_start = max(cut - length + 1, 0)
        # `end` is the last offset a whole match may END at, so it is
        # `cut - 1 + length`: a match starting one character before the cut needs
        # exactly that much room. `str.find` needs the whole needle inside
        # `[start, end)`, so passing anything less would hide the very match the
        # rule exists to find.
        window_end = cut + length - 1
        start = text.find(form, window_start, window_end)
        while start != -1 and start < cut:
            if start + length > cut:
                return start
            start = text.find(form, start + 1, window_end)
    return -1


class StreamMasker:
    """Mask known VALUES across a stream of chunks, without ever splitting one.

    **Why a window and not a per-chunk pass.** :func:`scrub_values` is a
    WHOLE-TEXT pass, and a stream is not one text. Mask each write independently
    and a value split across two writes is present in NEITHER half — no
    ``replace`` fires in either — so both halves are published and whatever reads
    them as one document has the value back. That is not hypothetical: the eval
    worker emits one frame per ``write``, the parent appends each frame to a
    background job's tail, and ``jobs(op='peek')`` JOINS them back into the one
    string the model reads.

    **The hold is a window and the cut is moved off a spelling.** Only the first
    ``len(pending) - hold`` characters are candidates for publication, where
    ``hold`` is :func:`longest_redaction_form` of the values currently
    registered, and the cut is then moved back to the start of any spelling that
    would straddle it — so a spelling is published whole and masked, or held
    whole, and never in two halves.

    ``hold`` alone is NOT sufficient, and this class does not pretend otherwise:
    a cut is a POSITION, so a spelling that begins before it and ends after it is
    split however much text is held back. The window is what bounds the search
    that moves the cut, and what bounds the buffer: ``pending`` never exceeds
    ``hold`` plus the longest spelling, and both terms come from what the SESSION
    knows rather than from what a caller writes. The bound is
    :data:`_STREAM_HOLD_LIMIT` characters at most, and the residual is the other
    side of it — a value whose longest spelling exceeds the limit is held by the
    limit and no further, so a spelling longer than that can still be split. The
    limit is a bound on the BUFFER, deliberately not a value-length bound, so a
    caller that needs an exact guarantee for one enormous value has to bound its
    own input instead.

    With no values registered the hold is zero and NOTHING is delayed: a stream
    that has touched no secret behaves exactly as it did before this class
    existed, which is the property that keeps it off the latency of ordinary
    output.

    Publication is DELAYED, never lost: ``push(..., final=True)`` releases the
    held tail, and a caller that drops it loses only streamed liveliness, because
    the settled text is scrubbed whole by :func:`scrub_values`.

    Deliberately values-only. The shapes pass is line-anchored and is not
    reachable from every process that streams a value (the eval worker has no
    session store), so a caller that HAS shapes should use the pipe filter in
    ``tools/builtin`` instead — this class is for the surfaces whose whole
    vocabulary is the values they registered.
    """

    def __init__(self, values: Iterable[Optional[str]] = ()) -> None:
        #: The registered values, longest first. Re-read per chunk by the caller
        #: (``refresh``), because a value can be registered DURING the stream.
        self.values: list[str] = []
        #: Every spelling of every registered value, longest first — the needles
        #: the cut rule is checked against. Derived here rather than per push so
        #: a stream pays for the spelling list once per registration change.
        self._forms: tuple[str, ...] = ()
        self._hold = 0
        self._pending = ""
        self.refresh(values)

    def refresh(self, values: Iterable[Optional[str]]) -> None:
        """Adopt a widened value set mid-stream.

        The hold can only GROW here, never shrink below what is already held
        back, for the same reason the bash pipe filter's can: ``pending`` is
        untouched, and a value that arrives at the same moment as the bytes it
        has to mask is resolved on the next ``push`` rather than released
        unmasked now.
        """
        current = sorted(
            {value for value in values if isinstance(value, str) and value},
            key=len,
            reverse=True,
        )
        if current == self.values:
            return
        self.values = current
        self._forms = tuple(
            sorted(
                {form for value in current for form in credential_forms(value)},
                key=len,
                reverse=True,
            )
        )
        # The SAME window the bash pipe filter sizes its hold from, through the
        # one function that computes it: two surfaces that disagree here publish
        # what the other one holds.
        self._hold = stream_hold_window(current)

    def push(self, text: str, *, final: bool = False) -> str:
        """Mask what may be published now; hold the rest until it is decidable."""
        self._pending += text
        if final:
            ready, self._pending = self._pending, ""
            return scrub_values(ready, self.values)
        cut = self._safe_cut()
        if cut <= 0:
            return ""
        ready, self._pending = self._pending[:cut], self._pending[cut:]
        return scrub_values(ready, self.values)

    def _safe_cut(self) -> int:
        """The largest prefix that cannot contain part of a spelling.

        The window is where the cut STARTS, not what makes it safe — see the
        class docstring — so the candidate is moved back to the start of any
        spelling that would straddle it. The same rule the bash pipe filter
        applies to a released chunk (``_PipeRedactor._release_point``), with the
        same fixed-point loop: moving the cut can put it inside a spelling that
        was previously clear, so the check is repeated until the cut stops
        moving.

        Nothing is cut when the hold already covers the whole buffer, and nothing
        is cut at all when no value is registered — the empty case is the one
        that must cost no latency.
        """
        if self._hold <= 0:
            return len(self._pending)
        cut = len(self._pending) - self._hold
        if cut <= 0:
            return 0
        while True:
            start = straddling_form_start(self._pending, cut, self._forms)
            if start < 0:
                return cut
            cut = start

    @property
    def withheld(self) -> int:
        """Characters held back right now — the live card's 'pending' reading."""
        return len(self._pending)


#: The letters a word-like value is delimited by. ASCII only, on purpose, on BOTH
#: sides of the decision (see :func:`_is_word_like`).
_ASCII_LETTER_CLASS = "A-Za-z"


def _is_word_like(value: str) -> bool:
    """Whether ``value`` is a plain ASCII word: letters only, no digit, symbol or space.

    **Why the exact-value pass distinguishes these at all (2026-10-09, the display
    half of the edit-corruption loop).** A registered value is matched as a
    SUBSTRING, which is right for anything with a digit, a symbol or mixed shape:
    such a string is a credential wherever it appears, including glued into a
    longer token. A plain word is the opposite case. ``PASSWORD=synthetic`` is
    registered (:func:`is_registerable_component` needs only length), and a
    substring match then rewrote ordinary prose — ``a synthetic store`` became
    ``a [mask] store`` and ``unsynthetically`` became ``un[mask]ally`` — in tool
    output the model reads and copies back into source files, which is how a
    mask ends up on disk. Matching a word-like value on WORD BOUNDARIES
    (:func:`_word_pattern`) keeps it masked wherever it stands alone and stops it
    mangling larger words.

    **The accepted residual, stated here and pinned in the tests:** a plain-word
    secret embedded INSIDE a longer run of letters is no longer masked
    (``unsynthetically`` keeps the word). Such a string is indistinguishable from
    ordinary vocabulary, and mangling vocabulary is the worse failure — it blinds
    the model and corrupts files. A word glued to a digit, an underscore or any
    symbol is NOT a longer run of letters and is still masked
    (``synthetic1``, ``my_synthetic``, ``synthetic.``). A backslash ESCAPE is a
    boundary too, not its last letter: in raw provider JSON a value at the start of a
    line sits after ``\\n`` (or after a ``\\uXXXX`` whose last hex digit is a letter),
    and the token must stay masked there — :func:`_word_pattern` carries the why and
    the regression it fixes.

    ASCII only, deliberately: a boundary is the edge of a run of letters, and
    scripts that are written without spaces (CJK) have no such edge, so a
    boundary rule over them would leave a secret unmasked beside any neighbouring
    character. Those values keep the substring match, which fails toward masking.

    Applied to the two spellings of a word-like value that are themselves a run of
    letters a reader can meet in prose: the verbatim value and its reversal — a
    letters-only value reverses to letters-only, so the reversal is the same case
    whenever it exists. It exists only at or over ``_TRANSFORM_MIN_VALUE_LEN``:
    a letters-only value's JSON escaping IS the value (``json.dumps`` escapes no
    ASCII letter) and every other family stays behind the floor, so below it
    ``credential_forms`` offers no spelling beside the verbatim one and the stock
    pair (``stressed``/``desserts``, 8 letters each) illustrates the shape without
    being reachable. Every ENCODED spelling (base64, hex, percent, escaped,
    separator-spread) keeps the substring match even when it happens to be all
    letters: it is an opaque string that is not ordinary vocabulary, and a base64
    spelling glued into a longer base64 blob is a leak, so that side fails toward
    masking.

    **Chunked surfaces over-mask, never under-mask, at a cut.** A stream cut can
    leave the word at the very edge of a chunk, where the missing neighbour reads as
    a boundary: ``synthetic`` | ``ally`` published as two chunks masks the first
    half. That errs toward masking, and only at a chunk edge; the cut rules in
    :class:`StreamMasker` and the bash pipe filter are unchanged and still never
    publish a spelling in two halves.
    """
    return value.isascii() and value.isalpha()


@functools.lru_cache(maxsize=2048)
def _word_pattern(form: str) -> Pattern[str]:
    """``form`` as a pattern that refuses to match inside a longer run of letters.

    Lookarounds, not ``\\b``: ``\\b`` treats an underscore and a digit as part of a
    word, so ``my_synthetic`` and ``synthetic1`` would escape the mask, and those
    are exactly the spellings a credential is glued into. Cached because the pass
    runs over every settled tool result; the key set is bounded by the session's
    registration cap times the (closed) spelling list.

    **A backslash escape is the boundary, not its last letter** (QA round 1, Q-1).
    The pass runs over RAW provider JSON as well as prose: ``raw_arguments`` is what
    the transcript persists and the wire replays, and there a value at the start of
    a line or after a tab sits immediately after ``\\n``, ``\\t`` ... — whose last
    character is a letter — or after the fourth hex digit of a ``\\uXXXX`` when that
    digit is ``a``-``f``. Reading that character as an ordinary letter released the
    token on this surface while the parsed ``arguments`` stayed masked: a leak, not
    prose protection, and one ``origin/main`` did not have (its substring match
    masked there). So ``\\`` + letter and ``\\uXXXX`` count as separators; a letter
    run that is NOT an escape still suppresses the match, so ``un<word>ally`` stays
    readable. The extra alternatives are fixed-width, which bounds the KIND of the
    cost and not its magnitude: the three-branch scan measures ~3x the
    one-lookbehind pattern it replaced (agent review round 2, R6 — best of seven:
    22.6 vs 7.6 ms per 1 MB here, 37.3 vs 12.4 ms on the review host; the ratio is
    the claim, the absolute figure tracks the host). It is the same class of cost
    the ``guard`` field comment records for a fixed-width assertion at every
    character position.
    """
    letters = _ASCII_LETTER_CLASS
    return re.compile(
        f"(?:(?<![{letters}])|(?<=\\\\[{letters}])|(?<=\\\\u[0-9A-Fa-f]{{4}}))"
        f"{re.escape(form)}(?![{letters}])"
    )


def scrub_values(text: str, values: Iterable[Optional[str]]) -> str:
    """Mask every known value in ``text``, in every spelling it may be printed in.

    The exact-value half of :func:`scrub_secrets`, published so the surfaces that
    mask VALUES ALONE (the eval worker's frames, a bare ledger with no session
    store behind it, an MCP diagnostic line) read one policy instead of keeping
    their own copy of the loop.

    Values LONGEST FIRST, so a value that is a prefix of another cannot leave the
    longer one's tail behind; and inside one value, its longest spelling first,
    for the same reason one level down. Empties are skipped — replacing the empty
    string would insert the marker between every character — and a non-``str``
    entry (a bug in whatever built the list) is skipped rather than raised on,
    because a redaction failure that raises turns a tool result into a tool
    crash.

    **Bounded, and measured rather than assumed.** The pass costs one C-level
    ``str.find``/``str.replace`` per spelling, the spelling count per value is
    closed (:func:`credential_forms` — 13 for a 26-character value) and the value
    set is bounded by the session's registration cap. Measured on this host (M3
    Max, CPython 3.12, best of seven, a 1 MB ordinary-log text): ~7.4 ms with five
    registered values, ~1.0 ms of which the verbatim-only loop cost before this
    change, and ~0.0 ms with no values at all — against ~83 ms for the SHAPE pass
    that runs over the same text immediately afterwards, i.e. the mask is an order
    of magnitude cheaper than the table it sits beside. The dominant new term is
    the spelling count, not the value count, which is why the count is what the
    policy bounds and what a test pins.

    **One term is NOT cheap, and it is the feature's own case: a PRESENT word form.**
    A letters-only value's form is matched with the boundary regex
    (:func:`_word_pattern`), which scans the whole text, so the numbers above hold
    while no registered word form occurs in it. One present form costs ~3x the
    round-1 single-lookbehind pattern after the escape alternatives were added:
    ~37 ms per present word form per 1 MB on the review host, ~23 ms here, linear in
    the text, against ~0.4-0.9 ms for the substring pass it replaced (agent review
    rounds 1-2, R2/R6 — best of five/seven; the RATIO is the claim, the absolute
    figure tracks the host). Absent forms add nothing: the ``str.find`` gate skips
    the scan entirely (measured 0.23 vs 0.00 ms per 1 MB here). A typical tool
    result is a few hundred KB and presents a form once at most, so the added cost
    is ≲ 15 ms there; the term to watch is linear, not quadratic.
    """
    result = text
    # The `str` filter is in the GENERATOR, not a guard inside the loop: `key=len`
    # is applied by `sorted` while it builds the list, so a truthy non-`str` entry
    # (a bug in whatever built the list) would raise `TypeError` from `len()`
    # before any guard could skip it — turning a tool result into a tool crash,
    # which is the one failure a redaction pass must never have.
    ordered = sorted(
        (value for value in values if isinstance(value, str) and value),
        key=len,
        reverse=True,
    )
    for value in ordered:
        # For plain ASCII, every spelling preserves or expands the character
        # count (even unpadded base64 and the inner repr). Check the current
        # result: earlier replacements can grow it. Subclasses can override len
        # or repr, and non-ASCII retains the existing encoding/error path.
        if (
            type(value) is str
            and type(result) is str
            and len(value) > len(result)
            and value.isascii()
        ):
            continue
        word_like = _is_word_like(value)
        for form in credential_forms(value):
            if form not in result:
                continue
            if word_like and (form == value or form == value[::-1]):
                result = _word_pattern(form).sub(REDACTION_MARKER, result)
            else:
                result = result.replace(form, REDACTION_MARKER)
    return result
