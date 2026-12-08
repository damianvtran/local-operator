"""The delivery envelope (contract §9.1).

One material delta arrives as a ``monitor_prompt`` custom message. This module
owns the text: the envelope line (id, name, counts, skipped/held clauses), the
optional description and source, the cancel hint, and the bounded delta body
the scheduler rendered. Mirrors ``format_wake_delivery_text`` — id and name
ride the first line because an agent that cannot name its own monitor cannot
cancel it; the counts are absolute; the cancel hint is dropped in the final
delivery once ``until`` is within one interval (the monitor will not check
again, so "cancel once its goal is met" no longer applies).

Envelope rules, measured (§17): envelope ≈ 163 chars, representative body
≈ 668, worst case ≈ 1,406 — the "~≤500 tokens" budget, hit per message. One
message per material monitor: a fold could not name one id or one cancel hint,
and each message carries its own delta budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

#: The clause the source note uses when the tool is not obvious from the name.
#: "Not obvious" is a simple, testable predicate: the monitor's name contains
#: the tool's name (case-insensitive) or it does not.
SOURCE_NOTE_TEMPLATE = " (via {tool})"

#: Model-facing posture-cue prefixes emitted by :func:`format_monitor_delivery_text`
#: so the human-surface headline stripper (``harness.rows.monitor_receipt_headline``)
#: drops the same lines this formatter writes instead of maintaining a second copy.
MONITOR_POSTURE_LINE_PREFIXES: tuple[str, ...] = (
    "quiet monitor (notify: false):",
    "notifying monitor:",
)

CLOCK_FORMAT = "%H:%M"

#: The lifecycle notice's whole-text budget. A notice is a PUSH into the
#: conversation (unlike the list surfaces, which are read on demand), so it is
#: one bounded block: a long failure reason is clipped rather than allowed to
#: turn a disable into a wall of text, and the total is asserted in tests. The
#: live shape is ~380-560 chars.
NOTICE_MAX_CHARS = 700

#: How much of a stored ``last_error`` a notice repeats. A transport error can
#: carry a whole traceback; the first line is what names the failure.
NOTICE_ERROR_CHARS = 200


@dataclass(frozen=True)
class MonitorDelivery:
    """Everything one delivery message needs, computed by the scheduler."""

    monitor_id: str
    name: str
    tool: str
    changes: int
    checks: int
    skipped: int
    delta_text: str
    at_ms: int
    held_by_cap: int = 0
    final: bool = False
    description: str = ""
    #: §14.4: copied from the spec so the session can read it off the delivered
    #: message's ``details``. Default False (a monitor is quiet unless armed
    #: with notify), so existing construction sites keep today's behaviour.
    notify: bool = False


def format_monitor_delivery_text(delivery: MonitorDelivery) -> str:
    """The complete model-facing text of one monitor delivery."""
    clock = datetime.fromtimestamp(delivery.at_ms / 1000).strftime(CLOCK_FORMAT)
    source_note = (
        "" if delivery.tool.lower() in delivery.name.lower() else f" (via {delivery.tool})"
    )
    clauses: list[str] = []
    if delivery.skipped:
        clauses.append(f"{delivery.skipped} skipped while the session was down")
    if delivery.held_by_cap:
        clauses.append(f"{delivery.held_by_cap} earlier changes were held by the hourly cap")
    clause_text = f" ({'; '.join(clauses)})" if clauses else ""

    plural = "" if delivery.changes == 1 else "s"
    lines = [
        f"(monitor) '{delivery.name}' {delivery.monitor_id}{source_note}: "
        f"{delivery.changes} change{plural} at {clock} — check {delivery.checks}{clause_text}."
    ]
    if delivery.description:
        lines.append(f"Watching for: {delivery.description}")
    if not delivery.final:
        lines.append(
            f'Cancel with monitor({{op:"cancel",id:"{delivery.monitor_id}"}}) once its goal is met.'
        )
    # Runtime posture cue (0 base prompt token cost): tell the turn explicitly
    # whether this monitor was armed quiet or notifying so routine deltas stay
    # out of the Notifications inbox and actionable ones reuse one stable key.
    if delivery.notify:
        lines.append(
            "Notifying monitor: call no_reply() if no action is needed; "
            f'call notify(key="monitor:{delivery.monitor_id}") only if the operator '
            "must act or see this delta."
        )
    else:
        lines.append(
            "Quiet monitor (notify: false): handle in chat or call no_reply(); "
            f'call notify(key="monitor:{delivery.monitor_id}") only on failures or '
            "operator-actionable issues."
        )
    lines.append("")
    lines.append("Diff vs the previous check:")
    lines.append(delivery.delta_text)
    return "\n".join(lines)


#: The lifecycle kinds a notice carries. ``delta`` is the ordinary delivery and
#: is NOT one of these: it rides ``MonitorDelivery``. ``blind`` names a check
#: whose result cannot be compared (the watch is armed but reports nothing);
#: ``seeing`` is its matching clear, sent only when the blind notice was told.
#: ``failing`` names a call that RAN and could not do its job (a non-zero exit
#: with a complaint — the shape ``bash`` reports as an ordinary success result),
#: ``striking`` the OTHER failure class (a timeout, a tool error: the check itself
#: cannot complete, so it charges the ordinary strike ladder and announces itself
#: at the second consecutive failure), and ``empty`` a call that has never
#: returned anything to compare. ``failing`` and ``striking`` are both cleared by
#: ``restored`` when a check succeeds again; ``empty`` is cleared silently,
#: because the first result is its own news and arrives as a delivery.
NOTICE_KINDS = (
    "disabled",
    "stalled",
    "restored",
    "blind",
    "seeing",
    "failing",
    "striking",
    "empty",
)


@dataclass(frozen=True)
class MonitorNotice:
    """One lifecycle notice about a monitor: disabled, stalled, restored, blind
    or seeing again.

    Deliberately NOT a :class:`MonitorDelivery`: a notice carries no delta and
    no ``changes``, it never counts as a delivery (§9.4's rate window is for
    material changes), and it exists because the operator's live store showed
    monitors silently auto-disabling — the disable itself was durable state
    that nothing ever told anyone about.
    """

    monitor_id: str
    name: str
    tool: str
    kind: str
    at_ms: int
    checks: int = 0
    deliveries: int = 0
    #: For ``disabled``: the consecutive failed checks that disabled the watch.
    #: For ``failing``: the consecutive failing checks when it was announced. For
    #: ``striking``: the consecutive ORDINARY failures when it was announced. For
    #: ``empty``: the consecutive empty results (the count the notice names).
    failures: int = 0
    #: For ``striking``: the consecutive failures that disable the watch, so the
    #: sentence can name the limit it is heading for instead of "repeated
    #: failures" with no number.
    failure_limit: int = 0
    #: The failure that caused a disable, or the reason a stall is not
    #: self-healing (auth-required names its own fix).
    detail: str = ""
    #: WHAT the failure count counts, because the two are not the same fact and
    #: saying "failed" for a check that never ran is a false claim (QA round 1
    #: Q2): ``checks`` is the strike ladder's consecutive failed checks,
    #: ``unreachable`` is the 24-hour unavailable episode, during which no
    #: strike was charged at all, and ``fatal`` is the deterministic failure
    #: that disables on the first occurrence.
    failure_kind: str = "checks"
    #: §14.4, the delivery's control parameter: only the disable notice
    #: defaults it on, because a disabled watch is the one notice that needs
    #: the operator's attention.
    notify: bool = False
    #: For ``blind``/``seeing``: whether a comparable baseline existed when the
    #: episode began. False means the first check was already blind, so the
    #: recovery adopts its first full result as the baseline silently and the
    #: notice must not promise a "everything it missed as one delta" delivery
    #: (review round 1, F4/QA Q1 — the live m2 notice made that false promise).
    no_baseline: bool = False


def format_monitor_notice_text(notice: MonitorNotice) -> str:
    """The complete model-facing text of one lifecycle notice.

    SHAPE: every kind leads with the NEWS, and the source note rides directly
    behind the clock — ``… was DISABLED at 10:46 (via bash) — it is no longer
    watching …`` — because the collapsed transcript card shows one line and
    drops notes wherever they sit (design review round 2, D13). A LEADING
    ``(via mcp__datadog_search_datadog_hosts)`` clause spent 36 cells before the
    reader reached "was DISABLED" and cut both facts that matter (design review
    round 1, D4).
    """
    if notice.kind not in NOTICE_KINDS:
        # ``NOTICE_KINDS`` is the dispatch's own vocabulary, so an unknown kind
        # is a programming error rather than a rendering question: falling
        # through to the "restored" wording (what this used to do) would tell
        # the operator a watch is running again because a producer misspelled
        # its kind.
        raise ValueError(f"unknown monitor notice kind {notice.kind!r}")
    clock = datetime.fromtimestamp(notice.at_ms / 1000).strftime(CLOCK_FORMAT)
    source_note = "" if notice.tool.lower() in notice.name.lower() else f" (via {notice.tool})"
    who = f"'{notice.name}' {notice.monitor_id}"

    if notice.kind == "disabled":
        if notice.failure_kind == "unreachable":
            cause = "its tool stayed unreachable for 24 hours"
        elif notice.failure_kind == "failing":
            # A ``failing`` episode charges no strike (``_apply_failing``), so it
            # must not be told as one: the wording names the horizon the episode
            # actually ended on.
            cause = "its call failed for 24 hours"
        elif notice.failure_kind == "fatal":
            cause = "a check that cannot succeed"
        elif notice.failures:
            plural = "" if notice.failures == 1 else "s"
            cause = f"{notice.failures} consecutive failed check{plural}"
        else:
            # A legacy counters file that lost the count: state the fact without
            # a number rather than printing "after 0 consecutive failed checks"
            # (review round 1, R3).
            cause = "repeated failed checks"
        # CONSEQUENCE FIRST, cause in the parentheses (design round 2, D13; UX
        # round 1, U5). The collapsed card is one line, and the CAUSE was the
        # half that survived while "it is no longer watching" — the sentence
        # that says the watch has stopped — fell off at every width <= 110. The
        # source note rides right after the clock, where the collapsed headline
        # can drop it whole.
        lines = [
            f"(monitor) {who} was DISABLED at {clock}{source_note} — it is no "
            f"longer watching ({cause})."
        ]
        if notice.detail:
            lines.append(f"Last error: {_clip(notice.detail)}")
        if notice.deliveries == 0:
            lines.append(
                f"It never delivered a change since arming ({notice.checks} checks). "
                "The call may not observe what you expected."
            )
        else:
            lines.append(f"{notice.deliveries} {_deliveries_word(notice.deliveries)} so far.")
        lines.append(
            'To restore: re-create the same call with monitor({op:"create",…}) '
            f'(reactivates it) or cancel it with monitor({{op:"cancel",id:"{notice.monitor_id}"}}).'
        )
        lines.append("Monitors tick only while this session is open.")
        return _bounded("\n".join(lines))

    if notice.kind == "stalled":
        lines = [
            f"(monitor) {who} could not run its check at {clock}{source_note} — it is "
            "retrying, without counting failures."
        ]
        if notice.detail:
            lines.append(f"Reason: {_clip(notice.detail)}")
        lines.append(
            "Its baseline is unchanged, so the next successful check reports everything "
            "it missed as one delta."
        )
        lines.append(f'Cancel with monitor({{op:"cancel",id:"{notice.monitor_id}"}}) if unwanted.')
        # The same dormancy sentence the disable notice carries (UX round 1,
        # U8): a stalled watch is equally dormant when its session closes, and
        # this is the one sentence that explains why nothing is running. Not on
        # ``restored`` — there the watch IS running, and the sentence would
        # explain a state the reader is not in.
        lines.append("Monitors tick only while this session is open.")
        return _bounded("\n".join(lines))

    # restored
    if notice.kind == "restored":
        # THE GAP SENTENCE IS ONLY TRUE IF A BASELINE SURVIVED IT (QA round 2,
        # Q-R2-5). An episode that began before the watch had ever produced a
        # result — the failing-at-arm shape this PR exists for — missed nothing:
        # the first good result is adopted silently, so promising a delta here
        # described a diff that cannot arrive. Same split, and same words, as the
        # ``blind``/``seeing`` pair above.
        gap = (
            "No comparable baseline existed, so there is no gap to report: the first "
            "result after it became the baseline silently (no delta for that one)."
            if notice.no_baseline
            else "The next check diffs against the old baseline, so changes during the "
            "gap arrive as one delta."
        )
        return _bounded(
            f"(monitor) {who} is running again as of {clock}{source_note} — the earlier "
            f"interruption has ended.\n{gap} "
            f'Cancel with monitor({{op:"cancel",id:"{notice.monitor_id}"}}) once its goal '
            "is met."
        )

    if notice.kind == "blind":
        lines = [
            f"(monitor) {who} cannot compare its result at {clock}{source_note} — it is "
            "BLIND, so changes are not being reported."
        ]
        if notice.detail:
            lines.append(f"Reason: {_clip(notice.detail)}")
        if notice.no_baseline:
            # The first check was already blind: there is no baseline to keep,
            # so the recovery captures one silently instead of delivering the
            # gap (QA round 1, Q1: the live m2 notice promised a delta that
            # could not arrive).
            lines.append(
                "No comparable baseline existed, so this episode has nothing to diff against: "
                "the first full result after it becomes the baseline silently (no delta for "
                "that one)."
            )
        else:
            lines.append(
                "It keeps its last comparable baseline, so the next comparable check reports "
                "everything it missed as one delta."
            )
        lines.append(f'Cancel with monitor({{op:"cancel",id:"{notice.monitor_id}"}}) if unwanted.')
        lines.append("Monitors tick only while this session is open.")
        return _bounded("\n".join(lines))

    if notice.kind == "failing":
        # SHAPE (D7): the news LEADS and the failing part is named verbatim. The
        # incident this kind exists for was 90 minutes of silence about a call
        # that never ran, so the first clause is the fact and the reason follows
        # on its own line. The source note rides after the clock like every other
        # kind, because the collapsed card drops notes wherever they sit.
        lines = [
            f"(monitor) {who} at {clock}{source_note} — watch is failing: "
            f"{_clip(notice.detail or 'the call returned an error')}"
        ]
        if notice.no_baseline:
            lines.append(
                f"It has never produced a result to compare ({notice.failures} failed check"
                f"{'s' if notice.failures != 1 else ''} in a row), so nothing is being "
                "watched yet."
            )
        else:
            lines.append(
                f"{notice.failures} consecutive checks failed. Nothing is reported while it "
                "continues, and it keeps its last good baseline: the next successful check "
                "reports everything it missed as one delta."
            )
        lines.append(
            "If it fails because of WHERE it runs (a gh/git command outside its repo), "
            're-create it with monitor({op:"create",…,cwd:"<dir>"}) to name the directory '
            "the checks run in."
        )
        lines.append(f'Cancel with monitor({{op:"cancel",id:"{notice.monitor_id}"}}) if unwanted.')
        lines.append("Monitors tick only while this session is open.")
        return _bounded("\n".join(lines))

    if notice.kind == "striking":
        # THE OTHER FAULT CLASS (round-2 manager decision; review round 1,
        # MINOR-5). Here the CHECK keeps failing — a timeout, a tool error — so
        # this watch really is on its way to the five-strike disable, and the
        # notice says so. It must not be confused with ``failing`` above: there
        # the call ran and reported it could not do the job, so the watch keeps
        # waiting for a resource that may still appear; here the watch will stop.
        lines = [
            f"(monitor) {who} at {clock}{source_note} — the check keeps failing: "
            f"{_clip(notice.detail or 'the check returned an error')}"
        ]
        limit = notice.failure_limit
        consequence = (
            f"repeated failures disable it at {limit} consecutive failed checks — this "
            "watch stops unless the check recovers"
            if limit
            else "repeated failures disable it, so it stops unless the check recovers"
        )
        lines.append(
            f"{notice.failures} consecutive checks failed. Nothing is reported while it "
            f"continues, and {consequence}."
        )
        lines.append(f'Cancel with monitor({{op:"cancel",id:"{notice.monitor_id}"}}) if unwanted.')
        lines.append("Monitors tick only while this session is open.")
        return _bounded("\n".join(lines))

    if notice.kind == "empty":
        # Not a failure (D4) and not a delivery: the call works and answers with
        # nothing. Said once because it is the state a reader would otherwise wait
        # through forever — but ONLY the fact (review round 1, MAJOR-2). The first
        # version of this text claimed "an empty result can never change, so this
        # watch cannot report anything": false, because ``content_hash("")`` is a
        # real digest, so the first non-empty result IS a detected change and IS
        # delivered (executed: a clean ``git status --porcelain`` notice, then
        # ``+ M file.txt`` delivered on the very next check).
        count = notice.failures or notice.checks
        lines = [
            f"(monitor) {who} at {clock}{source_note} — the call returns nothing: "
            f"{count} checks in a row produced no output."
        ]
        lines.append(
            "That is the fact so far, not a verdict — the watch is still armed, and the "
            "first check that does return output is compared and reported like any other "
            "change. If you expected output already, check that the call observes "
            "something (a path that exists, a filter that matches)."
        )
        lines.append("Monitors tick only while this session is open.")
        return _bounded("\n".join(lines))

    # seeing: the clear for a blind episode the operator was told about.
    if notice.no_baseline:
        consequence = (
            "The blind episode began before any comparable baseline existed, so the first "
            "full result was adopted as the baseline — no delta covers the gap."
        )
    else:
        consequence = (
            "The next check diffs against the last comparable baseline, so changes during "
            "the gap arrive as one delta."
        )
    return _bounded(
        f"(monitor) {who} is seeing its full result again as of {clock}{source_note} — "
        "the earlier blind episode has ended.\n"
        f'{consequence} Cancel with monitor({{op:"cancel",id:"{notice.monitor_id}"}}) '
        "once its goal is met."
    )


def _deliveries_word(count: int) -> str:
    """``1 delivery`` / ``2 deliveries`` — the plan's own wording for the line
    (QA round 1, Q1: the shipped text said ``1 deliver``)."""
    return "delivery of change" if count == 1 else "deliveries of change"


def _clip(text: str) -> str:
    clipped = " ".join(str(text or "").split())
    if len(clipped) <= NOTICE_ERROR_CHARS:
        return clipped
    return clipped[: NOTICE_ERROR_CHARS - 1] + "…"


def _bounded(text: str) -> str:
    """Enforce ``NOTICE_MAX_CHARS`` as a hard bound (tests assert it)."""
    if len(text) <= NOTICE_MAX_CHARS:
        return text
    return text[: NOTICE_MAX_CHARS - 1] + "…"
