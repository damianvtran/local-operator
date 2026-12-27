"""Parse the agent-teams review-round convention out of PR/MR comments. Pure, no I/O.

WHY A PARSER AND NOT A PROMPT. Every round of every review on this fleet posts a
comment whose first line follows one convention (``### Agent review — round 2
(delta verification)``), and the merge gate is defined in terms of those comments:
"no blocker/major findings remain, and the round is fresh on head". A reader that
answers "where is this PR up to?" therefore has to read the convention, and the
alternative — asking a model — would make the answer non-deterministic and cost a
provider call per poll.

The grammar below is not invented: the spike ran it over 44 real comments (37
GitHub, 7 GitLab) and this module carries the fixtures it was measured on
(``tests/fixtures/code_requests/``). Two findings from that spike shape the code:

* **Verdicts classify by the LEADING TOKEN, never by substring search.** A
  substring version marked a real ``PASS — 0 FAIL, 0 BLOCKED`` verdict as failing
  because it contained the word FAIL. A verdict that cannot be classified is
  ``unstated``, and the copy says so; nothing is guessed.
* **The same round number can appear twice.** ``round 1`` and ``round 1 (fix
  verification)`` are two PASSES of round 1, not rounds 1 and 2. Passes are
  recorded in order, and the newest pass decides the lane's state.

WHAT IT RETURNS. Per lane (``agent``/``design``/``qa``/``ux``), the passes and
remediations in order, plus one :class:`LaneState` summarising the lane against a
known head SHA. Freshness is a prefix comparison: ``fresh`` when the head starts
with the reviewed SHA (7+ hex), ``stale`` when it does not, ``unknown`` when the
comment named no SHA. The "non-conflicting parallel fixes since review" judgement
that the merge gate also allows is deliberately NOT automated — it is a reviewer's
call, and the design says so (design §C.5).

CONSTRAINTS.

* **Comments are remote, untrusted text.** Nothing here executes or interpolates
  it; the parser only reads lines, and the returned strings are quoted data.
* **The author is never used.** The fleet shares one forge account, so a comment's
  author proves nothing about independence (operator rule). ``reviewer`` is
  reported verbatim from the ``Reviewer:`` field and no independence claim is
  derived from it.
* **Bounded work.** Fields are scanned in the first :data:`FIELD_SCAN_LINES` lines
  (the verdict alone also past them) and every regex is linear. Fixture bodies are a
  few KB; a huge comment costs one pass, not a backtracking blowup.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field as _field
from typing import Any, Iterable, Mapping, Sequence

#: Lanes, in the order a UI shows them. ``agent`` is the code lane.
LANES: tuple[str, ...] = ("agent", "design", "qa", "ux")

#: The lane's state, as a word the UI can render directly (see :data:`STATE_COPY`).
STATE_AWAITING = "awaiting_review"
STATE_FINDINGS_OPEN = "findings_open"
STATE_REMEDIATION_POSTED = "remediation_posted"
STATE_CLEAN = "clean"
STATE_TERMINAL = "terminal"
STATE_UNSTATED = "unstated"

STATE_COPY: dict[str, str] = {
    STATE_AWAITING: "awaiting review",
    STATE_FINDINGS_OPEN: "findings open",
    STATE_REMEDIATION_POSTED: "remediation posted",
    STATE_CLEAN: "clean",
    STATE_TERMINAL: "terminal",
    STATE_UNSTATED: "reviewed, verdict not stated",
}

FRESHNESS_FRESH = "fresh"
FRESHNESS_STALE = "stale"
FRESHNESS_UNKNOWN = "unknown"

#: Fewer than this many hex characters is a short SHA, not a truncated one: the
#: gate's own instruction says "prefix ≥ 7", and a 4-char prefix would match too
#: many commits to be a freshness claim.
MIN_SHA_PREFIX = 7

#: Fields are read from the top of the comment. Real ones put them in the first
#: six lines; 40 leaves room for a preamble without scanning a whole review body.
#: The ``Verdict`` is the one field also read past this window (see
#: ``_scan_fields``): a long review closes with it.
FIELD_SCAN_LINES = 40

_DASH = "\u2014\u2013\\-:"
#: ``### Agent review — round 2 (delta)`` and its siblings, including
#: ``### QA remediation — round 1`` (the bare "qa" lane spelling a QA review
#: itself uses). The round number may sit later in the line, inside a
#: parenthetical: real clients write ``fold convergence (round 1 scope, fold #8)``.
_HEADER = re.compile(
    rf"^\s*#{{2,4}}\s*\**\s*"
    rf"(?P<lane>agent review|design review|qa report|qa remediation|qa|ux review|ux remediation|ux)"
    rf"(?P<remediation>\s+remediation)?"
    rf"\s*[{_DASH}]\s*"
    rf"(?P<prefix>[^\n]*?)\bround\s+(?P<round>\d+)\b(?P<tail>.*)$",
    re.IGNORECASE,
)
#: The same lane words with no round number at all: a header we recognise as a
#: convention comment but cannot place. It is reported with ``round=None`` rather
#: than dropped, because dropping it would silently hide a review.
_HEADER_NO_ROUND = re.compile(
    r"^\s*#{2,4}\s*\**\s*"
    r"(?P<lane>agent review|design review|qa report|qa remediation|qa|ux review|ux remediation|ux)"
    r"(?P<remediation>\s+remediation)?\s*$",
    re.IGNORECASE,
)

# A code-formatted metadata label is still authoritative. Don't broaden verdict
# syntax to match it: a code span containing a decision can be an example.
_METADATA = re.compile(
    r"^[-+*#_`•\s]*+(?P<name>reviewer|scope|head(?:\s+under\s+test)?)[*_`\s]*+"
    rf"[{_DASH}]\s*(?P<value>.*)$",
    re.IGNORECASE,
)
_VERDICT_LABEL = re.compile(rf"^[-+*#_\s]*+verdict[*_\s]*+[{_DASH}]\s*(.*)$", re.IGNORECASE)
#: ``##`` is accepted beside ``###``/``####``: #2112's agent reviews r1-r3 (the
#: first three of the four rounds) head their verdict ``## Verdict`` and read as
#: ``unstated`` without it. A survey of the 27 real convention comments on
#: #2094/#2106/#2112 found ``## Verdict`` only ever as the verdict section (never
#: as an unrelated heading); the match stays exact-line, and the classifier still
#: reads only a recognised leading token of the line that follows, so a
#: misplaced heading degrades to ``unstated`` rather than inventing a verdict.
_VERDICT_HEADING = re.compile(r"^#{2,4}[\s*_]*verdict[\s*_]*:?$", re.IGNORECASE)
_SUMMARY_HEADING = re.compile(r"^(?:#{2,4}\s*)?(?:findings|summary|conclusion):?$", re.IGNORECASE)
_EXAMPLE = re.compile(
    r"\b(?:(?:examples?|sample|template)(?: (?:output|verdict|response))?|"
    r"(?:previous|prior|earlier) (?:round|verdict|review)(?: #?\d+)?)\b[:* ]*+$|"
    r"^(?:if|once|when|only if|provided|assuming)\b|(?:said|wrote|quoted|reads?)\s*:$",
    re.IGNORECASE,
)

#: ``base..head``, with or without backticks. Both sides must be hex for the END
#: to be a reviewed head; a symbolic base (``main..72bea95``) is fine.
#:
#: A backtick may wrap the WHOLE range or sit on just one side of the ``..``: real
#: reviews write ``(`82adb042eb`..`3ea522cc21`)`` as readily as ``` `a..b` ```, and
#: the per-token spelling is the shape a base-first fallback misread as the reviewed
#: head (local-operator#2345, comment 6152890889). Git's three-dot ``A...B`` is a
#: range as well, and its right-hand side is still the head (review round 2, F7).
#:
#: EVERY GUARD HERE IS LOAD-BEARING, and three review rounds had to teach it. The
#: lookbehind stops a match starting mid-token. The whitespace runs are POSSESSIVE and
#: BOUNDED (``[ \t]{0,8}+``): possessive so the engine cannot re-try an alignment, and
#: bounded because an unbounded possessive run still costs one scan per start position —
#: which made a 32 kB run of TABS quadratic even after the space case was fixed (round 3).
#: The base is bounded, and BOTH separators (``..`` and ``...``) carry non-dot
#: lookarounds, so a longer dot run is never a range — dropping them from the three-dot
#: arm let ``main....`def5678abc` `` read FRESH (review round 4, F16; QA round 4, Q9).
#: Without these guards a ``Scope:`` line of ``a-a-a-…`` measured **18.2 s at 32 kB and
#: 72.9 s at 64 kB** against well under 1 ms here (review round 2, F5; QA round 2, Q6),
#: on a parse that runs inline on the event loop over forge-supplied bodies.
_SHA_RANGE = re.compile(
    r"`?[ \t]{0,8}+(?<![0-9A-Za-z._/-])(?P<base>[0-9a-f]{7,40}|[A-Za-z0-9._/-]{1,100}?)"
    # Two dots may have room around them; THREE dots must sit tight against the base
    # (one backtick is fine) and against the head, or a prose ellipsis — "rebased onto
    # main... `def5678abc`" — becomes a range and reports a head the review never
    # named. That is the false-FRESH direction, the one this field exists to prevent
    # (review round 3, F10).
    r"(?:[ \t]{0,8}+`?[ \t]{0,8}+(?<!\.)\.\.(?!\.)[ \t]{0,8}+`?[ \t]{0,8}+"
    r"|`?(?<!\.)\.\.\.(?!\.)`?)"
    r"(?P<head>[0-9a-f]{7,40})[ \t]{0,8}+`?"
)
_SHA = re.compile(r"\b(?P<sha>[0-9a-f]{7,40})\b")

#: The verdict vocabulary, applied to the LEADING TOKEN of the verdict line after
#: ``**``, backticks and a ``Verdict:`` label are stripped.
_CHANGES = r"(?:changes[\s_-]+(?:required|requested)|request(?:ed)?[\s_-]+changes)"
# Require a decision boundary for changes requests. 'Changes requested last
# time are resolved' describes the history, not the decision at this head.
_REFUSAL = (
    r"not\s+(?:yet\s+)?(?:clean|terminal|safe|approved?)|"
    rf"{_CHANGES}(?=$|\s*[{_DASH}.,;!(]|\s+(?:to|before|for|on this)\b)|"
    r"i\s+(?:still\s+)?request\s+changes|do\s+not\s+merge"
)
# A FAIL/BLOCKED vote isn't a QA counter or a baseline comparison.
_VERDICT_OPEN = re.compile(
    rf"^(?:{_REFUSAL}|(?:fail(?:ed)?|blocked)"
    rf"(?!\s*[{_DASH}]\s*(?:0|none|base(?:line)?|before)\b))\b",
    re.IGNORECASE,
)
_VERDICT_CLEAN = re.compile(
    r"^(?:clean|pass(?:ed)?|approved?|terminal|lgtm|signs?\s+off)\b"
    r"(?:\s+with\s+(?:nits?|follow[- ]?ups?)\b)?",
    re.IGNORECASE,
)
# Read conditions even when the token isn't followed by an allowed positive
# suffix: 'Approved if ...' can veto a prior summary but can never approve.
_CLEAN_TAIL = re.compile(rf"^(?:$|[.!;,(:—–]|-\s|\s+(?:[({_DASH}]|(?:at|on|for)\b))", re.IGNORECASE)

#: A summary is a complete statement, not just the first promising word. Keep
#: its span, not the explanation (often the whole review on the same line).
_NO_FINDINGS = (
    r"no\s+(?:(?:blockers?|blocking)\s*(?:/|,|\bor\b|\band\b)\s*(?:no\s+)?majors?"
    r"(?:\s+findings?)?|blocking\s+findings?|blockers|findings)(?:\s+remain)?"
)
_SEPARATOR = rf"\s*(?:[{_DASH},;/]|\band\b)\s*"
_SUMMARY = re.compile(
    rf"^(?:{_NO_FINDINGS}|(?:approved?|clean)(?:{_SEPARATOR}{_NO_FINDINGS})?)"
    rf"(?:(?:{_SEPARATOR}|\.\s+)terminal|\s*\(terminal\))?(?:[.!](?=\s|$)|$)",
    re.IGNORECASE,
)
#: A terminal cursor, a terminal window, etc. in the explanation is NOT a
#: terminal review. Accept a sign-off clause or an explicit round declaration.
_TERMINAL = re.compile(
    rf"(?:^|[{_DASH}.,;/(]\s*|\band\s+)terminal(?=$|[.!;,)]|\s+(?:on|for)\b|\s*[—–(\-])",
    re.IGNORECASE,
)
_ROUND_TERMINAL = re.compile(
    r"(?:^|[—–-]\s*)(?:round\s+(\d+)\s+is|delta verification)\s+terminal"
    r"(?=$|[.!;,)]|\s+(?:on|for)\b)",
    re.IGNORECASE,
)
_CONDITION = (
    r"if|only if|once|when|unless|pending|provided|assuming|subject to|after|until|but|except|"
    r"conditional(?:ly)?|with changes"
)
_QUALIFIED = re.compile(
    rf"^[\s{_DASH},;.!()]*+(?:terminal\b[\s{_DASH},;.!()]*+)?"
    rf"(?:(?:{_CONDITION}|not|only|would|{_REFUSAL})\b|\?)",
    re.IGNORECASE,
)
_CONTINUATION = re.compile(rf"^(?:{_CONDITION})\b", re.IGNORECASE)
#: Contrary evidence can veto an inferred approval, never create one. Look
#: for a finding label or count, not e.g. the word FAIL in '0 FAIL'.
_OPEN_STATUS = r"(?:open|outstanding|unresolved)"
_CLOSED_STATUS = r"(?:fixed|resolved|closed|rejected|deferred)"
_FINDING_COUNT = re.compile(
    rf"\b(?:(?P<discount>was|were|had|{_CLOSED_STATUS}|no longer|not(?: find| see)?|didn['’]t find)"
    r"\s+(?:still\s+)?)?"
    rf"(?:[1-9]\d*|one|two|an?)\s+(?:(?P<status>{_OPEN_STATUS})\s+)?"
    r"(?:blockers?|majors?)\b(?:\s+(?:findings?|issues?)\b)?"
    r"(?P<history>\s+(?:on|in) (?:the )?(?:previous|prior|last) (?:head|round|review)\b,?)?",
    re.IGNORECASE,
)
_HISTORY_END = re.compile(r"\s*(?:[.!?;)]|$)")
_OPEN_COUNT_TAIL = re.compile(
    r"\s*(?:[:.!;()]|$)|\s+(?:(?:is|are)\s+)?(?:still\s+)?"
    rf"(?:remains?|must|needs?|affecting|to fix|{_OPEN_STATUS})\b",
    re.IGNORECASE,
)
_CLOSED_COUNT_TAIL = re.compile(
    rf"\s+(?:(?:is|are|was|were|has been|have been)\s+)?(?:now\s+)?{_CLOSED_STATUS}\b|"
    # Require an attached disposition, not a description like '(fixed-width layout)'.
    rf"\s*\(\s*(?:now\s+)?{_CLOSED_STATUS}(?:\s+in\s[^()]+|\s*)\)",
    re.IGNORECASE,
)
_OPEN_FINDING = re.compile(
    r"^(?:\d+[.)]\s+)?[-+#|\s\[]*+(?:[A-Z]{1,3}-?\d+\b[\s:·(—|\[-]*+)?"
    r"(?:blocker|major|blocking issue)\b(?!\s*:\s*(?:none|0)\b)",
    re.IGNORECASE,
)
_CLOSED_FINDING = re.compile(
    r"(?:^(?:-\d+)?[\s)\]]++(?:was |is )?|[—–:|-]\s*|\bverified\s+)"
    r"(?:fixed|resolved|rejected|deferred)\b",
    re.IGNORECASE,
)
# A separate objection, not a word somewhere in an explanation or an example.
_CONTRADICTION = re.compile(
    rf"(?:^|[.!;,]\s+)(?:(?:however|actually|but)[, ]+)?"
    rf"(?:{_REFUSAL})\b|[.!;]\s+blocking issue:",
    re.IGNORECASE,
)


_FINDING_ID = re.compile(r"\b(?P<id>[A-Z]{1,3}-?\d{1,3})(?![0-9A-Za-z])")
_DISPOSITION = re.compile(r"\b(?P<word>fixed|resolved|rejected|deferred|recorded)\b", re.IGNORECASE)
_DISPOSITION_SHA = re.compile(r"[`(](?P<sha>[0-9a-f]{7,40})[`)]")
#: A finding id and its disposition must be close together: the real forms are
#: ``**F1 — fixed (cd3a94d605).**``, ``| **R1** (MAJOR) — … | **fixed (d3d2f900).** |``
#: and ``- N1 (NIT): **deferred** — …``. The window stops at the next finding id,
#: so a disposition can never be borrowed from a neighbouring finding.
_DISPOSITION_WINDOW = 160

#: How far past a disposition word its SHA may sit. The real spellings are
#: ``fixed (`d3d2f900`)`` and ``fixed in `f0eb645f21```, so the window has to clear the
#: bracket or the word ``in`` plus eight hex characters — a tight 8-character window
#: matched neither and reported every real fix as having no commit.
_DISPOSITION_SHA_WINDOW = 24


@dataclass(frozen=True)
class Comment:
    """One normalised PR/MR comment: what the parser actually reads."""

    id: str
    body: str
    created_at: str = ""
    url: str = ""

    @staticmethod
    def from_payload(raw: object) -> "Comment | None":
        if not isinstance(raw, Mapping):
            return None
        body = raw.get("body")
        if not isinstance(body, str) or not body.strip():
            return None
        return Comment(
            id=str(raw.get("id") or ""),
            body=body,
            created_at=str(raw.get("created_at") or ""),
            url=str(raw.get("url") or ""),
        )


@dataclass(frozen=True)
class Remediation:
    """One finding's disposition inside a remediation comment."""

    finding: str
    disposition: str  # fixed | rejected | deferred | recorded
    sha: str | None = None
    verbatim: str = ""

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "finding": self.finding,
            "disposition": self.disposition,
        }
        if self.sha:
            payload["sha"] = self.sha
        if self.verbatim and self.verbatim.lower() != self.disposition:
            payload["verbatim"] = self.verbatim
        return payload


@dataclass(frozen=True)
class ReviewPass:
    """One convention comment: a lane's review or remediation at some pass number."""

    lane: str
    kind: str  # "review" | "remediation"
    round: int | None
    qualifier: str = ""
    sequence: int = 0  # pass order within (lane, round, kind); 1-based
    reviewer: str = ""
    scope: str = ""
    head: str = ""
    reviewed_head: str | None = None
    verdict: str = ""
    verdict_class: str = STATE_UNSTATED  # findings_open | clean | terminal | unstated
    remediation: tuple[Remediation, ...] = ()
    comment_id: str = ""
    created_at: str = ""
    url: str = ""

    @property
    def is_verdict_clean(self) -> bool:
        return self.verdict_class in (STATE_CLEAN, STATE_TERMINAL)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "lane": self.lane,
            "kind": self.kind,
            "round": self.round,
            "sequence": self.sequence,
            "verdict_class": self.verdict_class,
        }
        for name in ("qualifier", "reviewer", "reviewed_head", "verdict", "comment_id"):
            value = getattr(self, name)
            if value:
                payload[name] = value
        if self.created_at:
            # Carried so per-piece stored parses can be re-ordered into ONE
            # union by the same key ``merge_comments`` sorts on (N2); the
            # parser's own ordering contract is created_at, so the replay can
            # reproduce it exactly.
            payload["created_at"] = self.created_at
        if self.remediation:
            payload["remediation"] = [item.to_payload() for item in self.remediation]
        return payload

    @staticmethod
    def from_payload(raw: object) -> "ReviewPass | None":
        """Reconstruct one pass from :meth:`to_payload` — a fetch-time parse, replayed.

        The service parses comment bodies ONCE, at fetch time, from the full
        text and stores the result; a later rebuild that did not refetch the
        comments re-reads this payload instead of re-parsing bodies the size
        bound has since truncated (cross-round finding X1: a verdict past the
        4 KiB cap used to degrade to ``unstated`` on the next 304)."""
        if not isinstance(raw, Mapping):
            return None
        lane = str(raw.get("lane") or "")
        kind = str(raw.get("kind") or "")
        if not lane or not kind:
            return None
        remediation = tuple(
            Remediation(
                finding=str(item.get("finding") or ""),
                disposition=str(item.get("disposition") or ""),
                sha=str(item["sha"]) if item.get("sha") else None,
                verbatim=str(item.get("verbatim") or ""),
            )
            for item in raw.get("remediation") or ()
            if isinstance(item, Mapping)
        )
        round_value = raw.get("round")
        sequence_value = raw.get("sequence")
        return ReviewPass(
            lane=lane,
            kind=kind,
            round=int(round_value) if isinstance(round_value, (int, float)) else None,
            qualifier=str(raw.get("qualifier") or ""),
            sequence=int(sequence_value) if isinstance(sequence_value, (int, float)) else 0,
            reviewer=str(raw.get("reviewer") or ""),
            reviewed_head=str(raw["reviewed_head"]) if raw.get("reviewed_head") else None,
            verdict=str(raw.get("verdict") or ""),
            verdict_class=str(raw.get("verdict_class") or STATE_UNSTATED),
            remediation=remediation,
            comment_id=str(raw.get("comment_id") or ""),
            created_at=str(raw.get("created_at") or ""),
        )


@dataclass(frozen=True)
class LaneState:
    """One lane's answer for a UI: what state it is in, and how fresh that is."""

    lane: str
    state: str
    round: int | None = None
    qualifier: str = ""
    reviewed_head: str | None = None
    freshness: str = FRESHNESS_UNKNOWN
    reviewer: str = ""
    verdict: str = ""
    verdict_class: str = STATE_UNSTATED
    remediation: tuple[Remediation, ...] = ()
    # Derived from the lane's passes so a reader can see the review budget
    # being spent: the round number is the WAVE count (a later pass at the
    # same round is a delta check of that wave, guide://delivery), so the
    # number of distinct rounds and the number of review passes are what say
    # whether a lane has left the 2-wave budget.
    rounds_used: int = 0
    passes: int = 0

    @property
    def copy(self) -> str:
        """The state word plus its freshness, one derived string for tooltip and aria."""
        text = STATE_COPY.get(self.state, self.state)
        if self.freshness == FRESHNESS_FRESH:
            return f"{text}, fresh"
        if self.freshness == FRESHNESS_STALE:
            reviewed = (self.reviewed_head or "")[:7]
            return f"{text}, stale (reviewed {reviewed})"
        return f"{text}, freshness unknown"

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "lane": self.lane,
            "state": self.state,
            "state_copy": self.copy,
            "freshness": self.freshness,
            "verdict_class": self.verdict_class,
        }
        if self.round is not None:
            payload["round"] = self.round
        for name in ("qualifier", "reviewed_head", "reviewer", "verdict"):
            value = getattr(self, name)
            if value:
                payload[name] = value
        if self.remediation:
            payload["remediation"] = [item.to_payload() for item in self.remediation]
        # Omitted at zero so a single clean round keeps the payload (and the
        # rendered line) as short as it was before these fields existed.
        if self.rounds_used:
            payload["rounds_used"] = self.rounds_used
        if self.passes:
            payload["passes"] = self.passes
        return payload


@dataclass
class RoundReport:
    """Every convention comment in one code request, and the derived lane states."""

    passes: list[ReviewPass] = _field(default_factory=list)
    ignored: list[str] = _field(default_factory=list)

    def lane_passes(self, lane: str) -> list[ReviewPass]:
        return [item for item in self.passes if item.lane == lane]

    @classmethod
    def from_payload(cls, raw: object) -> "RoundReport | None":
        """Reconstruct a report from ``{passes, ignored}`` — see ``ReviewPass.from_payload``."""
        if not isinstance(raw, Mapping):
            return None
        passes = [ReviewPass.from_payload(item) for item in raw.get("passes") or ()]
        return cls(
            passes=[item for item in passes if item is not None],
            ignored=[str(item) for item in raw.get("ignored") or ()],
        )

    @classmethod
    def combine(cls, groups: "Iterable[Sequence[ReviewPass]]") -> "RoundReport":
        """Merge per-piece pass groups into the report a one-shot parse would give.

        ``parse``'s order contract is ``created_at`` (the adapter's own
        ``merge_comments`` sort), and the stored passes carry it, so sorting
        the union by ``(created_at, comment_id)`` and re-numbering reproduces
        the exact one-shot result. This is what lets a fetcher keep ONE stored
        parse per comment PIECE: the piece that answered 304 replays its
        full-body passes while only the refetched piece is re-parsed (review
        round 2, N2).
        """
        flat = [item for group in groups for item in group]
        flat.sort(key=lambda item: (item.created_at, item.comment_id))
        counters: dict[tuple[str, int | None, str], int] = {}
        passes: list[ReviewPass] = []
        for item in flat:
            key = (item.lane, item.round, item.kind)
            counters[key] = counters.get(key, 0) + 1
            passes.append(_with_sequence(item, counters[key]))
        return cls(passes=passes)

    def states(self, head_sha: str | None = None, *, is_open: bool = True) -> list[LaneState]:
        """One :class:`LaneState` per lane that has a comment (plus ``agent`` on an open PR).

        The lane order is :data:`LANES`, and a lane with no comment is absent —
        except the code lane on an open code request, which is ``awaiting_review``:
        "no agent review yet" is an answer, while "no design review yet" on a PR
        that needs none is noise.
        """
        out: list[LaneState] = []
        for lane in LANES:
            items = self.lane_passes(lane)
            if not items:
                if lane == "agent" and is_open:
                    out.append(LaneState(lane=lane, state=STATE_AWAITING))
                continue
            out.append(self._state_for(lane, items, head_sha))
        return out

    @staticmethod
    def _state_for(lane: str, items: Sequence[ReviewPass], head_sha: str | None) -> LaneState:
        newest = items[-1]
        state = STATE_UNSTATED
        if newest.kind == "remediation":
            state = STATE_REMEDIATION_POSTED
        elif newest.verdict_class == STATE_FINDINGS_OPEN:
            state = STATE_FINDINGS_OPEN
        elif newest.verdict_class == STATE_TERMINAL:
            state = STATE_TERMINAL
        elif newest.verdict_class == STATE_CLEAN:
            state = STATE_CLEAN
        else:
            state = STATE_UNSTATED
        return LaneState(
            lane=lane,
            state=state,
            round=newest.round,
            qualifier=newest.qualifier,
            reviewed_head=newest.reviewed_head,
            freshness=freshness(newest.reviewed_head, head_sha),
            reviewer=newest.reviewer,
            verdict=newest.verdict,
            verdict_class=newest.verdict_class,
            remediation=newest.remediation,
            rounds_used=len({item.round for item in items if item.round is not None}),
            passes=sum(1 for item in items if item.kind == "review"),
        )

    def to_payload(self, head_sha: str | None = None, *, is_open: bool = True) -> dict[str, Any]:
        return {
            "lanes": [state.to_payload() for state in self.states(head_sha, is_open=is_open)],
            "passes": [item.to_payload() for item in self.passes],
            "ignored": list(self.ignored),
        }


def freshness(reviewed_head: str | None, head_sha: str | None) -> str:
    """``fresh`` / ``stale`` / ``unknown`` for a reviewed head against the live head.

    Unknown on either side is ``unknown``: a review with no SHA claims no
    freshness, and a code request whose head could not be read cannot invalidate a
    review that named one.
    """
    if not reviewed_head or not head_sha:
        return FRESHNESS_UNKNOWN
    reviewed = reviewed_head.lower()
    head = head_sha.lower()
    if len(reviewed) < MIN_SHA_PREFIX:
        return FRESHNESS_UNKNOWN
    return FRESHNESS_FRESH if head.startswith(reviewed) else FRESHNESS_STALE


# ---------------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------------


def parse_comment(comment: Comment) -> ReviewPass | None:
    """One comment as a :class:`ReviewPass`, or ``None`` when it is not a convention comment.

    A comment is a convention comment when its FIRST line is a lane heading. A
    heading with no round number is still accepted (``round=None``): the comment is
    a review, and the copy can say so without inventing a number. Everything else is
    ignored — including the real non-convention headers (``### Merge disclosure``,
    ``### v0.68.18 released``, ``### Sir Knight Lop the Second — verdict``) and the
    unheaded comments (``**Addendum to the round above …**``, ``Shipped in …``).
    """
    lines = comment.body.strip().splitlines()
    if not lines:
        return None
    header = _HEADER.match(lines[0])
    if header is not None:
        lane = _lane_of(header.group("lane"))
        kind = "remediation" if header.group("remediation") else "review"
        round_number = int(header.group("round"))
        qualifier = _qualifier(header.group("prefix"), header.group("tail"))
    else:
        plain = _HEADER_NO_ROUND.match(lines[0])
        if plain is None:
            return None
        lane = _lane_of(plain.group("lane"))
        kind = "remediation" if plain.group("remediation") else "review"
        round_number = None
        qualifier = ""
    fields = _scan_fields(lines, review=kind == "review", round_number=round_number)
    verdict = fields.get("verdict", "")
    head_field = fields.get("head", "")
    scope = fields.get("scope", "")
    reviewed_head = _reviewed_head(scope, head_field)
    verdict_class = (
        classify_verdict(verdict, round_number=round_number) if kind == "review" else STATE_UNSTATED
    )
    remediation = parse_remediation(comment.body) if kind == "remediation" else ()
    return ReviewPass(
        lane=lane,
        kind=kind,
        round=round_number,
        qualifier=qualifier,
        reviewer=fields.get("reviewer", "").strip(),
        scope=scope.strip(),
        head=head_field.strip(),
        reviewed_head=reviewed_head,
        verdict=verdict.strip(),
        verdict_class=verdict_class,
        remediation=remediation,
        comment_id=comment.id,
        created_at=comment.created_at,
        url=comment.url,
    )


def _lane_of(word: str) -> str:
    lowered = word.strip().lower()
    if lowered.startswith("agent"):
        return "agent"
    if lowered.startswith("design"):
        return "design"
    if lowered.startswith("qa"):
        return "qa"
    return "ux"


def _qualifier(prefix: str, tail: str) -> str:
    """The words around the round number, with the number itself removed.

    ``### Agent review — round 2 (delta verification)`` → ``delta verification``;
    ``### Agent review — fold convergence (round 1 scope, fold #8)`` →
    ``fold convergence (scope, fold #8)``.

    The qualifier is kept as text because it carries real meaning for a reader
    ("fix verification" is a re-review of the same round, "release bump" is a scope
    note) and no rule consults it — so it is normalised, never interpreted.
    """
    text = f"{(prefix or '').strip()} {(tail or '').strip()}".strip()
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = _strip_wrapping_parens(text.strip())
    text = re.sub(r"^[\s\u2014\u2013:,-]+", "", text)
    return re.sub(r"\s+", " ", text).strip(" .")


def _strip_wrapping_parens(text: str) -> str:
    """Drop ONE wrapping paren pair, and only a BALANCED one.

    ``(delta)`` → ``delta``; ``fold convergence (scope, fold #8)`` keeps its
    brackets, because the opening one is not at the start. A plain ``strip("()")``
    removed the closer of the second spelling and produced ``…fold #8`` — a
    qualifier a reader would read as truncated.
    """
    if text.startswith("(") and text.endswith(")") and text.count("(") == text.count(")"):
        return text[1:-1].strip()
    return text


def _review_lines(lines: Sequence[str]) -> list[str]:
    """Mask quoted/sample lines without losing line numbers or paragraph breaks.

    A sample heading owns its section; a plain introduction owns the following
    statement. Blank lines, metadata and nested verdict headings aren't the
    statement. A shorter or different fence can't end an outer code sample.
    """
    visible = [""] * len(lines)
    fence = ""
    example = False
    section = 0
    for index, line in enumerate(lines):
        text = line.strip()
        if fence:
            if text.startswith(fence) and not text.strip(fence[0]):
                fence = ""
            continue
        if text.startswith(("```", "~~~")):
            fence = text[: len(text) - len(text.lstrip(text[0]))]
            example = False
            continue
        if not text or line.startswith(("    ", "\t")) or text.startswith((">", '"', "'", "“")):
            continue
        depth = len(text) - len(text.lstrip("#"))
        heading = _SUMMARY_HEADING.fullmatch(text) or _VERDICT_HEADING.fullmatch(text)
        if (example or section) and _HEADER.match(text):
            continue
        if section and depth and depth <= section and not heading:
            section = 0
            example = False
        if section:
            continue
        if not example:
            visible[index] = text
        if heading or _METADATA.match(text):
            continue
        example = not _VERDICT_LABEL.match(text) and bool(_EXAMPLE.search(text))
        if example:
            section = depth
    return visible


def _scan_fields(lines: Sequence[str], *, review: bool, round_number: int | None) -> dict[str, str]:
    """First real metadata spelling wins; only decisions reach past the window."""
    fields: dict[str, str] = {}
    visible = _review_lines(lines)
    labels: list[tuple[int, str]] = []
    body: list[int] = []
    late = None
    heading = None
    fallback = None
    for index, text in enumerate(visible[1:], 1):
        if not text:
            continue
        if match := _METADATA.match(text):
            if index < FIELD_SCAN_LINES:
                key = match.group("name").lower().split()[0]
                fields.setdefault(key, match.group("value").strip())
        elif _VERDICT_HEADING.fullmatch(text):
            # Check the original lines: don't reach through a masked sample.
            heading = next(
                (i for i in range(index + 1, min(index + 6, len(lines))) if lines[i].strip()),
                None,
            )
        elif label := _VERDICT_LABEL.match(text):
            value = label.group(1).strip()
            if index < FIELD_SCAN_LINES:
                labels.append((index, value))
            else:
                # Only the closing late label speaks for a long review (#2112).
                late = (index, value)
        elif not _SUMMARY_HEADING.fullmatch(text):
            # A Verdict section can open with prose and end in a more specific
            # label (#5156). Still check that prose for refusals/conditions.
            if index == heading and not text.startswith("|") and not fallback:
                fallback = (index, text)
            body.append(index)
    if late:
        labels.append(late)
    if fallback and not labels:
        labels.append(fallback)
    if review:
        fields["verdict"] = _review_verdict(visible, labels, body, round_number)
    elif labels:
        fields["verdict"] = labels[0][1]
    return fields


def _contradicts_approval(text: str) -> bool:
    # Unlike a refusal, a count can sit anywhere ("I found one MAJOR", even
    # inside a parenthesis). Only discount history for that particular count:
    # a resolved finding and a current one can share the same line.
    if _CONTRADICTION.search(text):
        return True
    for count in _FINDING_COUNT.finditer(text):
        if count["discount"] or _CLOSED_COUNT_TAIL.match(text, count.end()):
            continue
        # A previous head dates the finding, not its resolution. Unless the
        # thought ends there, read the predicate after it ("still needs fixing").
        if count["history"] and _HISTORY_END.match(text, count.end()):
            continue
        if count["status"] or _OPEN_COUNT_TAIL.match(text, count.end()):
            return True
    return False


def _review_verdict(
    lines: Sequence[str], labels: list[tuple[int, str]], body: list[int], round_number: int | None
) -> str:
    """A sign-off can strengthen a clean verdict, never reverse a current refusal."""

    def continued(index: int) -> bool:
        return index + 1 < len(lines) and bool(_CONTINUATION.match(_strip_markup(lines[index + 1])))

    verdict = ""
    closing = ""
    conflict = False
    for index, label in labels:
        state = classify_verdict(label, round_number=round_number)
        if state == STATE_FINDINGS_OPEN:
            return label
        if continued(index):
            conflict = True
        if not verdict or state == STATE_UNSTATED:
            verdict = label

    for position, index in enumerate(body):
        line = lines[index]
        text = _strip_markup(line)
        finding = _OPEN_FINDING.match(text)
        if finding and not _CLOSED_FINDING.search(text[finding.end() :]):
            conflict = True
        if line.startswith("|"):
            continue
        if objection := _VERDICT_OPEN.match(text):
            # A bare refusal is a vote; 'Failed to reproduce' is not.
            tail = text[objection.end() :].strip()
            if tail.startswith("."):
                return text[: objection.end() + 1]
            if (
                not text.lower().startswith(("fail", "blocked"))
                or not tail
                or tail.startswith(("—", "–", "-", ":", "(", "!"))
            ):
                return line
        if _contradicts_approval(text):
            conflict = True
        # Check conditions on every candidate, even when an earlier summary
        # already won. The following physical line may complete the sentence.
        statement = _SUMMARY.match(text)
        lead = statement or _VERDICT_CLEAN.match(text) or re.match(_NO_FINDINGS, text, re.I)
        if lead and (_QUALIFIED.match(text[lead.end() :]) or continued(index)):
            conflict = True
        if line.startswith(("`", "-", ">")):
            continue
        if not verdict and position == 0 and statement:
            verdict = text
        elif not verdict and index < FIELD_SCAN_LINES and lead:
            # The existing standalone **Clean — merge-ready.** form.
            if (
                line.startswith(("**", "__"))
                and line.endswith(("**", "__"))
                and _CLEAN_TAIL.match(text[lead.end() :])
            ):
                verdict = line
        if index == len(lines) - 1:
            if statement and statement.end() == len(text) and _TERMINAL.search(text):
                closing = text
            elif verdict and re.fullmatch(r"terminal[.!]?", text, re.IGNORECASE):
                closing = text

    state = classify_verdict(verdict, round_number=round_number)
    if conflict:
        return ""
    if verdict and state == STATE_UNSTATED:
        return verdict
    if closing:
        return closing
    short = _SUMMARY.match(_strip_markup(verdict))
    if short and classify_verdict(short.group(), round_number=round_number) == state:
        return short.group()
    return verdict


def _strip_markup(text: str) -> str:
    """A verdict line reduced to the leading words the classifier reads."""
    text = text.strip().lstrip("*-| ")
    text = text.replace("**", "").replace("__", "").replace("`", "").strip("*_ ")
    return re.sub(r"^verdict\s*:\s*", "", text, flags=re.IGNORECASE).strip()


def classify_verdict(verdict: str, *, round_number: int | None = None) -> str:
    """Classify the reviewer's statement, never search the body for approval."""
    text = _strip_markup(verdict)
    if _VERDICT_OPEN.match(text):
        return STATE_FINDINGS_OPEN
    summary = _SUMMARY.match(text)
    signal = summary or _VERDICT_CLEAN.match(text)
    if not signal or _contradicts_approval(text):
        return STATE_UNSTATED
    tail = text[signal.end() :]
    if _QUALIFIED.match(tail) or (not summary and not _CLEAN_TAIL.match(tail)):
        return STATE_UNSTATED
    # Only the decision and its immediate round declaration can close this
    # pass. A different round or an example in the explanation can't do so.
    decision, _, rest = text.partition(". ")
    if _TERMINAL.search(summary.group() if summary else decision):
        return STATE_TERMINAL
    declaration = _ROUND_TERMINAL.search(decision) or _ROUND_TERMINAL.match(rest.lstrip())
    if declaration and declaration.group(1) in (None, str(round_number)):
        return STATE_TERMINAL
    return STATE_CLEAN


#: A bare SHA is hex, and only hex may be compared by prefix.
_HEX_ONLY = re.compile(r"[0-9a-f]{7,40}")

#: A run of spaces costs the range pattern one scan per start position, so a 32 kB run
#: measured 3 s even with possessive quantifiers (review round 2, F5). Collapsing runs
#: first makes the scan linear and changes nothing about which hashes are found.
_WHITESPACE_RUN = re.compile(r"[ \t]{2,}")

#: No real ``Scope:`` field comes close to this — the longest on the fleet is 1081
#: characters — so a longer one is a payload, not a scope, and is treated as absent
#: rather than scanned.
_MAX_FIELD = 4096

#: A hash introduced by one of these labels names something OTHER than the reviewed
#: head — the base of a diff, its parent, the merge commit, the tree — so it must not
#: compete for the single-hash rule. Reading the label is not a guess; guessing the
#: order instead was wrong-stale on 29 of 45 real passes (QA round 2, Q4).
#:
#: The window is DELIBERATELY NARROW — the label must sit within five of
#: ``[\s`:=*]`` from the hash (``*`` so a bold ``**Base:**`` still counts, F17).
#: A wider window was tried and reverted: written as
#: ``[^0-9a-f]`` it missed labels whose window contained a hex LETTER (the ``a`` in
#: "main", QA round 3 Q7), and widened to "anything that is not the start of a hex
#: run" it then reached across prose — ``(origin/main, the PR base) ..`` and
#: ``(#2104's head = this PR's base) ..`` — and made #2223 and #2114 record their
#: range BASE as the head (review round 3, F12). A wrong head can read FRESH; a lost
#: one reads ``unknown``, so the narrow window wins and the lanes it costs are named
#: on the PR rather than hidden.
_LABELLED_ELSEWHERE = re.compile(
    r"(?i)\b(?:base|parent|merge(?:[- ]base)?|tree|root|onto)\b[\s`:=*]{0,5}$"
)

#: A weak label is ordinary prose, so it has to sit right against the hash to count:
#: ``Round-1 report: `sha` `` is a reference to a report, not a reviewed head.
#:
#: DELIBERATELY EXCLUDED — ``on`` and ``vs``. Both are two-sided: "reviewed on `X`"
#: would lose a real head, and ``vs`` would record the wrong hash on #2133 even though
#: its freshness comes out the same (QA round 3, Q7). The two lanes they would recover
#: stay ``unknown`` rather than carry a head nobody can trust.
_LABELLED_ADJACENT = re.compile(r"(?i)\breport\b[\s`*:]{0,4}$")


def _collapse(text: str) -> str:
    """Runs of spaces collapse to one — see :data:`_WHITESPACE_RUN`."""
    return _WHITESPACE_RUN.sub(" ", text or "")


def _bare_heads(text: str) -> list[str]:
    """Hashes in the field that no label marks as something other than the head."""
    kept: list[str] = []
    for match in _SHA.finditer(text):
        prefix = text[max(0, match.start() - 40) : match.start()]
        if _LABELLED_ELSEWHERE.search(prefix) or _LABELLED_ADJACENT.search(prefix):
            continue
        kept.append(match.group("sha").lower())
    return kept


def _same_sha(left: str, right: str) -> bool:
    """One commit written twice: a SHA and any longer spelling of it agree.

    Prefixes compare as prefixes only when BOTH sides are hex: a branch named ``b``
    must never chain through a head that merely starts with ``b`` (review round 2, F9).
    The same head is routinely named at two prefix lengths — ``ec9a5e628f4`` and
    ``ec9a5e628f4d0e1…`` — and treating those as two heads threw away a correct
    reading (review round 1, F2; QA round 1, Q2).
    """
    left = left.lower()
    right = right.lower()
    if left == right:
        return True
    if _HEX_ONLY.fullmatch(left) and _HEX_ONLY.fullmatch(right):
        return left.startswith(right) or right.startswith(left)
    return False


def _distinct_heads(heads: Sequence[str]) -> list[str]:
    """The heads that are genuinely different commits, longest spelling kept."""
    collapsed: list[str] = []
    for head in heads:
        for index, seen in enumerate(collapsed):
            if _same_sha(head, seen):
                if len(head) > len(seen):
                    collapsed[index] = head
                break
        else:
            collapsed.append(head)
    return collapsed


def _chain_head(ranges: Sequence[tuple[str, str]]) -> str | None:
    """The final head of a fold chain, in whatever order the comment wrote it.

    ``old..new + fold new..final`` is the spelling this fleet uses, but the ranges can
    be written in either order, so the walk follows prefix-agreement rather than the
    string order it found them in (review round 1, F3). A set that forms no single
    path from its root — a fork, two unrelated chains, or a cycle that returns to
    where it started — says nothing about which head was reviewed, and ``None`` is the
    honest answer.
    """
    remaining = list(ranges)
    heads = [head for _, head in remaining]
    root = next(
        (item for item in remaining if not any(_same_sha(item[0], head) for head in heads)),
        remaining[0],
    )
    chain = [root]
    seen_heads = {root[1]}
    while True:
        tail = chain[-1][1]
        following = next(
            (item for item in remaining if item not in chain and _same_sha(item[0], tail)),
            None,
        )
        if following is None:
            break
        if any(_same_sha(following[1], seen) for seen in seen_heads):
            return None
        seen_heads.add(following[1])
        chain.append(following)
    if len(chain) != len(remaining):
        return None
    if _same_sha(chain[-1][1], chain[0][0]):
        return None
    return chain[-1][1]


def _reviewed_head(scope: str, head: str) -> str | None:
    """The reviewed SHA: a ``sha..sha`` range's END in Scope, else Scope's hash, else Head's.

    Priority comes from the gate's own rule — the round is fresh when the reviewed head
    IS the current head, and that head is the RIGHT-hand side of the scope range. The
    ``Head:``/``Head under test:`` field is consulted last because a scope that quotes a
    range has already said the same thing more precisely.

    **Scope.** Well-formed ranges decide it: one distinct head after collapsing the same
    commit written at two prefix lengths; otherwise the ranges must form a single fold
    chain (``old..new + fold new..final``), whose final head is the answer. Short of a
    range, the field's bare hashes decide — but only those no label marks as something
    else (``base``, ``parent``, ``merge``, ``tree`` …), so a scope that names the head
    beside its base keeps the head (QA round 2, Q4).

    **Head.** Consulted when Scope is empty or says nothing decisive (review round 2,
    Q5). It names ONE head, and its standard spelling quotes the head first and any
    earlier head after it — ``\"X\" (was \"Y\")``, ``X (one commit on top of Y)`` — so the
    LEADING hash is the head (review round 1, F1: applying the scope's set rule here
    dropped 116 correct heads across 49 real PRs); a range quoted as the FIRST thing
    the field says gives that range's head (review round 2, F6), while a range quoted
    after the leading hash describes a delta and does not override it (round 3, F11).

    The cost of every rejection is recall, never safety: a rejected shape degrades to
    ``unknown``, and no rejected shape can report a stale round as fresh.
    """
    if scope:
        scope_text = _collapse(scope)
        if len(scope_text) > _MAX_FIELD:
            scope_text = ""
        ranges = [
            (match.group("base").lower(), match.group("head").lower())
            for match in _SHA_RANGE.finditer(scope_text)
        ]
        if ranges:
            heads = _distinct_heads([head_sha for _, head_sha in ranges])
            if len(heads) == 1:
                return heads[0]
            chained = _chain_head(ranges)
            if chained is not None:
                return chained
        else:
            found = _distinct_heads(_bare_heads(scope_text))
            if len(found) == 1:
                return found[0]
    head_text = _collapse(head or "")[: _MAX_FIELD + 1]
    quoted = _SHA_RANGE.search(head_text)
    leading = _SHA.search(head_text)
    # A quoted range wins only when it is the FIRST thing the field says. A range
    # mentioned after the head — ``Head: `fd0683986b` (merge of …) … delta
    # `04f8b3e0..02eb44ef9e` `` — is a description of the delta, not the head itself
    # (review round 3, F11).
    if quoted is not None and (leading is None or quoted.start() <= leading.start()):
        return quoted.group("head").lower()
    return leading.group("sha").lower() if leading else None


def parse_remediation(body: str, limit: int = 40) -> tuple[Remediation, ...]:
    """Every finding's disposition in a remediation comment, in the order found.

    ``No findings to remediate`` (a real comment on a clean round) yields nothing,
    which is the correct answer: there is no finding to record a disposition for. A
    count of OPEN findings is never inferred here — the design forbids it, because
    prose is not a ledger.
    """
    out: list[Remediation] = []
    seen: set[tuple[str, str]] = set()
    for match in _FINDING_ID.finditer(body):
        if len(out) >= limit:
            break
        finding = match.group("id")
        window = body[match.end() : match.end() + _DISPOSITION_WINDOW]
        following = _FINDING_ID.search(window)
        if following is not None:
            window = window[: following.start()]
        disposition = _DISPOSITION.search(window)
        if disposition is None:
            continue
        sha_match = _DISPOSITION_SHA.search(window[: disposition.end() + _DISPOSITION_SHA_WINDOW])
        sha = sha_match.group("sha").lower() if sha_match is not None else None
        key = (finding, disposition.group("word").lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(
            Remediation(
                finding=finding,
                disposition=_canonical_disposition(disposition.group("word")),
                sha=sha,
                verbatim=disposition.group("word").lower(),
            )
        )
    return tuple(out)


def _canonical_disposition(word: str) -> str:
    lowered = word.lower()
    if lowered == "resolved":
        return "fixed"
    return lowered


def parse(
    comments: Iterable[Comment] | Iterable[Mapping[str, Any]],
    *,
    head_sha: str | None = None,
    is_open: bool = True,
) -> RoundReport:
    """Parse comments **already ordered by ``created_at``** into a :class:`RoundReport`.

    Ordering is the caller's because the forge returns comments in order and a
    parser that re-sorted would have to guess at ties. Passes of the same
    (lane, round, kind) are numbered in the order given, which is what lets the
    same round appear twice (``round 1`` then ``round 1 (fix verification)``) and
    still leave the newest pass deciding the lane.
    """
    report = RoundReport()
    counters: dict[tuple[str, int | None, str], int] = {}
    for raw in comments:
        comment = raw if isinstance(raw, Comment) else Comment.from_payload(raw)
        if comment is None:
            continue
        parsed = parse_comment(comment)
        if parsed is None:
            report.ignored.append(comment.id)
            continue
        key = (parsed.lane, parsed.round, parsed.kind)
        counters[key] = counters.get(key, 0) + 1
        report.passes.append(_with_sequence(parsed, counters[key]))
    return report


def _with_sequence(item: ReviewPass, sequence: int) -> ReviewPass:
    return ReviewPass(
        lane=item.lane,
        kind=item.kind,
        round=item.round,
        qualifier=item.qualifier,
        sequence=sequence,
        reviewer=item.reviewer,
        scope=item.scope,
        head=item.head,
        reviewed_head=item.reviewed_head,
        verdict=item.verdict,
        verdict_class=item.verdict_class,
        remediation=item.remediation,
        comment_id=item.comment_id,
        created_at=item.created_at,
        url=item.url,
    )


__all__ = [
    "Comment",
    "FIELD_SCAN_LINES",
    "FRESHNESS_FRESH",
    "FRESHNESS_STALE",
    "FRESHNESS_UNKNOWN",
    "LANES",
    "LaneState",
    "MIN_SHA_PREFIX",
    "Remediation",
    "ReviewPass",
    "RoundReport",
    "STATE_AWAITING",
    "STATE_CLEAN",
    "STATE_COPY",
    "STATE_FINDINGS_OPEN",
    "STATE_REMEDIATION_POSTED",
    "STATE_TERMINAL",
    "STATE_UNSTATED",
    "classify_verdict",
    "freshness",
    "parse",
    "parse_comment",
    "parse_remediation",
]
