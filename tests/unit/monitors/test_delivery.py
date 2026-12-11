"""The delivery envelope (contract §9.1): its clauses, and nothing else."""

from __future__ import annotations

from typing import Any

from local_operator.monitors.delivery import (
    NOTICE_KINDS,
    NOTICE_MAX_CHARS,
    MonitorDelivery,
    MonitorNotice,
    format_monitor_delivery_text,
    format_monitor_notice_text,
)


def delivery(**overrides: Any) -> MonitorDelivery:
    base = dict(
        monitor_id="m1",
        name="loom-pr-1710",
        tool="bash",
        changes=3,
        checks=41,
        skipped=0,
        delta_text="+2/-1 changed lines\n- FAILURE\n+ SUCCESS",
        at_ms=1_756_000_000_000,
        held_by_cap=0,
        final=False,
        description="",
    )
    base.update(overrides)
    return MonitorDelivery(**base)  # type: ignore[arg-type]


def test_the_envelope_names_id_counts_clock_and_cancel() -> None:
    from datetime import datetime

    clock = datetime.fromtimestamp(1_756_000_000_000 / 1000).strftime("%H:%M")
    text = format_monitor_delivery_text(delivery())
    lines = text.splitlines()
    assert lines[0] == (f"(monitor) 'loom-pr-1710' m1 (via bash): 3 changes at {clock} — check 41.")
    assert lines[1] == 'Cancel with monitor({op:"cancel",id:"m1"}) once its goal is met.'
    assert lines[2] == (
        "Quiet monitor (notify: false): handle in chat or call no_reply(); "
        'call notify(key="monitor:m1") only on failures or operator-actionable issues.'
    )
    assert lines[3] == ""
    assert lines[4] == "Diff vs the previous check:"
    assert lines[5].startswith("+2/-1 changed lines")


def test_posture_cues_reflect_notify_flag_and_strip_from_human_headline() -> None:
    from local_operator.harness.rows import monitor_receipt_headline

    quiet_text = format_monitor_delivery_text(delivery(notify=False))
    assert "Quiet monitor (notify: false):" in quiet_text
    assert 'notify(key="monitor:m1")' in quiet_text
    quiet_headline = monitor_receipt_headline(quiet_text)
    assert "Quiet monitor" not in quiet_headline
    assert "no_reply" not in quiet_headline
    assert "'loom-pr-1710' m1" in quiet_headline

    notifying_text = format_monitor_delivery_text(delivery(notify=True))
    assert "Notifying monitor: call no_reply() if no action is needed;" in notifying_text
    assert 'notify(key="monitor:m1")' in notifying_text
    notifying_headline = monitor_receipt_headline(notifying_text)
    assert "Notifying monitor" not in notifying_headline
    assert "no_reply" not in notifying_headline
    assert "'loom-pr-1710' m1" in notifying_headline


def test_a_bash_named_monitor_omits_the_source_note() -> None:
    text = format_monitor_delivery_text(delivery(name="bash-pr-check"))
    assert "(via bash)" not in text


def test_skipped_and_held_clauses_ride_the_first_line() -> None:
    text = format_monitor_delivery_text(delivery(skipped=2, held_by_cap=3))
    first = text.splitlines()[0]
    assert "(2 skipped while the session was down;" in first
    assert "3 earlier changes were held by the hourly cap)" in first


def test_the_cancel_hint_is_dropped_on_the_final_delivery() -> None:
    text = format_monitor_delivery_text(delivery(final=True))
    assert "Cancel with monitor" not in text


def test_the_description_gets_its_own_line_when_set() -> None:
    with_description = format_monitor_delivery_text(delivery(description="tell me when CI flips"))
    assert "Watching for: tell me when CI flips" in with_description
    without = format_monitor_delivery_text(delivery())
    assert "Watching for" not in without


def test_singular_counts_and_the_no_clock_dependency() -> None:
    text = format_monitor_delivery_text(
        delivery(changes=1, delta_text="+1/-0 changed lines\n+ x", at_ms=0)
    )
    assert "1 change at" in text


# ---------------------------------------------------------------------------
# §D4: lifecycle notices — bounded, and never mistakable for a delivery
# ---------------------------------------------------------------------------


def notice(kind: str = "disabled", **overrides: Any) -> MonitorNotice:
    fields: dict[str, Any] = {
        "monitor_id": "m1",
        "name": "watch",
        "tool": "bash",
        "kind": kind,
        "at_ms": 1_756_000_000_000,
        "checks": 7,
        "deliveries": 0,
        "failures": 5,
        "detail": "check timed out after 120s",
    }
    fields.update(overrides)
    return MonitorNotice(**fields)


def test_the_disable_notice_names_the_id_the_cause_and_the_restore_path() -> None:
    text = format_monitor_notice_text(notice())
    assert "was DISABLED" in text
    assert "5 consecutive failed checks" in text
    assert "Last error: check timed out after 120s" in text
    assert 'monitor({op:"cancel",id:"m1"})' in text
    # The hosting caveat rides the notice as well as the arm receipt (§D8):
    # this is the message an operator reads when a watch stops silently.
    assert "Monitors tick only while this session is open." in text


def test_the_zero_delivery_clause_appears_only_at_zero() -> None:
    never = format_monitor_notice_text(notice(deliveries=0))
    assert "It never delivered a change since arming (7 checks)." in never
    with_deliveries = format_monitor_notice_text(notice(deliveries=3))
    assert "never delivered" not in with_deliveries
    assert "3 deliveries of change so far." in with_deliveries
    # QA round 1, Q1: the shipped text said "1 deliver"; the plan's wording is
    # "N deliveries so far".
    assert "1 delivery of change so far." in format_monitor_notice_text(notice(deliveries=1))


def test_the_stalled_notice_names_the_remedy_and_the_baseline() -> None:
    text = format_monitor_notice_text(
        notice(
            kind="stalled",
            detail='MCP server "datadog" needs re-authentication — run /mcp reauth',
        )
    )
    assert "could not run its check" in text
    assert "/mcp reauth" in text
    assert "without counting failures" in text
    assert "one delta" in text


def test_the_restored_notice_closes_the_episode() -> None:
    text = format_monitor_notice_text(notice(kind="restored"))
    assert "is running again" in text
    assert "old baseline" in text


def test_a_restored_notice_promises_no_delta_when_the_episode_had_no_baseline() -> None:
    """QA round 2, Q-R2-5: the recovery copy described a gap that never existed.

    An episode that began BEFORE the watch had ever produced a result (the
    failing-at-arm shape) missed nothing — the first good result becomes the
    baseline — so "changes during the gap arrive as one delta" is a promise the
    next check cannot keep. The ``blind``/``seeing`` pair already splits on this,
    and the same ``no_baseline`` field now carries it here.
    """
    text = format_monitor_notice_text(notice(kind="restored", no_baseline=True))
    assert "is running again" in text
    assert "no gap to report" in text, text
    assert "one delta" not in text, text
    # The cancel tail is shared by both halves, so a reader always has the out.
    assert 'monitor({op:"cancel",id:"m1"})' in text, text


def test_every_notice_kind_is_bounded_and_one_block() -> None:
    """A notice is a PUSH into the conversation, so its size is a contract: a
    long failure reason is clipped rather than allowed to turn a disable into a
    wall of text.
    """
    for kind in NOTICE_KINDS:
        text = format_monitor_notice_text(
            notice(
                kind,
                name="x" * 200,
                tool="mcp__" + "y" * 200,
                detail="boom " * 500,
            )
        )
        assert len(text) <= NOTICE_MAX_CHARS, (kind, len(text))
        assert text.count("\n") <= 6, kind


def test_the_notice_error_is_clipped_to_one_line() -> None:
    text = format_monitor_notice_text(notice(detail="first line\nsecond line\t" + "z" * 400))
    assert "\n" not in text.split("Last error: ")[1].split("\n")[0]
    assert "second line" in text  # whitespace-collapsed, not dropped
    assert len(text) <= NOTICE_MAX_CHARS


# ---------------------------------------------------------------------------
# Remediation round 1 — the notice copy (review R3/R6, QA Q1/Q2, design D4/D9)
# ---------------------------------------------------------------------------


def test_an_unknown_kind_raises_rather_than_reading_as_restored() -> None:
    """R6: ``NOTICE_KINDS`` is the dispatch's vocabulary, not a test fixture.

    The formatter used to fall through to the "running again" wording, so a
    producer that misspelled a kind told the operator a watch had recovered.
    """
    import pytest

    assert set(NOTICE_KINDS) == {
        "disabled",
        "stalled",
        "restored",
        "blind",
        "seeing",
        # The two failure classes, which are NOT the same fault: ``failing`` is a
        # call that ran and could not do its job (no strike; the resource may
        # still appear), and ``striking`` is a check that cannot complete at all
        # (a timeout, a tool error) — it charges the ordinary ladder and says so
        # before the disable. Plus ``empty``: a call that has never returned
        # anything, which is not a failure at all.
        "failing",
        "striking",
        "empty",
    }
    with pytest.raises(ValueError) as caught:
        format_monitor_notice_text(notice(kind="expired"))
    assert "expired" in str(caught.value)


def test_a_notice_leads_with_the_news_on_its_first_line() -> None:
    """D4: the collapsed card shows ONE line, so the news has to be on it."""
    first = format_monitor_notice_text(notice()).splitlines()[0]
    assert first.index("was DISABLED") < first.index("no longer watching")
    # The CONSEQUENCE leads and the cause is parenthesised (design round 2,
    # D13; UX round 1, U5): the collapsed card is one line, and the cause was
    # the half that survived while "it is no longer watching" fell off.
    assert first.rstrip().endswith("(5 consecutive failed checks).")
    # The source note rides right after the clock, where the collapsed headline
    # can drop it whole without touching the news (D13).
    assert "(via bash)" in first.split("—")[0]


def test_an_unreachable_disable_is_not_reported_as_failed_checks() -> None:
    """R3 + Q2: unavailable ticks charge no strike, so the notice must not say
    "failed" — and it must not print a count it does not have."""
    unreachable = format_monitor_notice_text(notice(failure_kind="unreachable", failures=0))
    assert "(its tool stayed unreachable for 24 hours)" in unreachable
    assert "consecutive failed check" not in unreachable

    legacy = format_monitor_notice_text(notice(failures=0))
    assert "0 consecutive" not in legacy
    assert "(repeated failed checks)" in legacy

    fatal = format_monitor_notice_text(notice(failure_kind="fatal", failures=0))
    assert "(a check that cannot succeed)" in fatal


def test_the_stalled_notice_keeps_its_first_line_short() -> None:
    """The stalled line's headline is the news, not the record: the reason and
    the baseline consequence are on later lines."""
    lines = format_monitor_notice_text(notice(kind="stalled")).splitlines()
    assert lines[0].startswith("(monitor) 'watch' m1 could not run its check at ")
    assert lines[0].rstrip().endswith("it is retrying, without counting failures.")
    # The source note sits after the clock, where the collapsed headline drops
    # it whole (D13).
    assert "(via bash)" in lines[0].split("—")[0]
    assert any(line.startswith("Reason: ") for line in lines[1:])


def test_the_stalled_notice_explains_the_dormancy_and_the_restored_one_does_not() -> None:
    """R13: UX round 1's U8, both halves pinned — the sentence that says why
    nothing runs now rides the stalled notice as well as the disable one, and
    ``restored`` is exempt because there the watch IS running."""
    sentence = "Monitors tick only while this session is open."
    assert sentence in format_monitor_notice_text(notice())
    assert sentence in format_monitor_notice_text(notice(kind="stalled"))
    assert sentence not in format_monitor_notice_text(notice(kind="restored"))


def test_the_human_remedy_rides_a_broken_watch_but_not_a_recovery() -> None:
    """U9 / D14: the remedy answers "what do I do about this broken watch", so
    it belongs on the notices that report one."""
    from local_operator.harness.rows import MONITOR_HUMAN_REMEDY, monitor_receipt_body

    assert MONITOR_HUMAN_REMEDY in monitor_receipt_body(
        format_monitor_notice_text(notice(kind="disabled"))
    )
    assert MONITOR_HUMAN_REMEDY in monitor_receipt_body(
        format_monitor_notice_text(notice(kind="stalled"))
    )
    assert MONITOR_HUMAN_REMEDY not in monitor_receipt_body(
        format_monitor_notice_text(notice(kind="restored"))
    )


# ---------------------------------------------------------------------------
# The blind episode (2026-10-20): the words a watch that cannot compare says
# ---------------------------------------------------------------------------


def test_a_blind_notice_names_the_state_and_the_consequence() -> None:
    text = format_monitor_notice_text(
        notice(kind="blind", detail="its full result is no longer in the spill store")
    )
    first = text.splitlines()[0]
    assert "cannot compare its result" in first
    assert "BLIND" in first
    assert "changes are not being reported" in first
    assert "Reason: its full result is no longer in the spill store" in text
    # The baseline is kept, so the notice must promise the consolidated delta.
    assert "last comparable baseline" in text
    assert "Monitors tick only while this session is open." in text
    assert len(text) <= NOTICE_MAX_CHARS


def test_a_seeing_notice_closes_the_blind_episode() -> None:
    text = format_monitor_notice_text(notice(kind="seeing"))
    assert "seeing its full result again" in text
    assert "blind episode has ended" in text
    assert len(text) <= NOTICE_MAX_CHARS


def test_a_blind_notice_without_a_baseline_promises_no_delta() -> None:
    """Review round 1, F4 / QA round 1, Q1: there is nothing to diff against.

    The live m2 monitor's FIRST check was already blind (its 4.5 MB result
    exceeded the spill cap), but the notice said it kept "its last comparable
    baseline" and would report everything missed as one delta. It had none.
    """
    text = format_monitor_notice_text(notice(kind="blind", no_baseline=True))
    assert "No comparable baseline existed" in text
    assert "everything it missed as one delta" not in text
    assert len(text) <= NOTICE_MAX_CHARS


def test_a_seeing_notice_without_a_baseline_says_the_first_result_became_it() -> None:
    text = format_monitor_notice_text(notice(kind="seeing", no_baseline=True))
    assert "no delta covers the gap" in text
    assert "diffs against the last comparable baseline" not in text
    # The default (a baseline existed) keeps the consolidated-delta sentence.
    with_baseline = format_monitor_notice_text(notice(kind="seeing"))
    assert "diffs against the last comparable baseline" in with_baseline
