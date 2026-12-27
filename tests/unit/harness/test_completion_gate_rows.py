"""The completion-gate recogniser and the verification-segment boundary.

``harness.rows.is_completion_gate_injection`` answers ONE question — "did the
host's completion gate append this user row?" — and
``verification_segment_ids`` turns a run of those rows into the segment every
surface folds. Both read raw transcript payloads as readily as messages, so the
tests drive them with the raw shape (the way replay and the phone see a
transcript) and pin the legacy prompt-head fallback against the builders that
produce those heads.
"""

from __future__ import annotations

import pytest

from local_operator.compaction.cutpoint import (
    COMPLETION_GATE_INJECTION_KIND,
    INJECTION_KIND_KEY,
    RENDERED_INJECTION_KEY,
)
from local_operator.harness import completion_gate as gate
from local_operator.harness.rows import (
    _COMPLETION_GATE_PROMPT_HEADS,
    is_completion_gate_injection,
    verification_segment_ids,
)


def _row(
    row_id: str, role: str, text: str, payload: dict[str, object] | None = None
) -> dict[str, object]:
    """A raw transcript payload row, shaped the way the TUI replays one."""
    row: dict[str, object] = {"id": row_id, "role": role, "content": [{"text": text}]}
    if payload is not None:
        row["provider_payload"] = payload
    return row


def _stamped(
    row_id: str, text: str, kind: str = COMPLETION_GATE_INJECTION_KIND
) -> dict[str, object]:
    return _row(row_id, "user", text, {RENDERED_INJECTION_KEY: True, INJECTION_KIND_KEY: kind})


def test_the_stamped_gate_row_is_recognised() -> None:
    row = _stamped("g1", "whatever the gate said")
    assert is_completion_gate_injection(row) is True


def test_a_step_qualified_kind_stays_in_the_family() -> None:
    row = _stamped("g1", "whatever", kind=f"{COMPLETION_GATE_INJECTION_KIND}:warm_evidence_verify")
    assert is_completion_gate_injection(row) is True


def test_another_injected_family_is_not_the_gate() -> None:
    """An explicit stamp wins: another family is answered False with no text guess."""
    row = _row(
        "u1",
        "user",
        "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ===",
        {RENDERED_INJECTION_KEY: True, INJECTION_KIND_KEY: "steer_ping"},
    )
    assert is_completion_gate_injection(row) is False


def test_an_arrow_less_gate_prompt_is_answered_from_its_words() -> None:
    """Legacy transcript (pre-stamp): only ``harness_injected`` + the gate's head."""
    row = _row(
        "g1",
        "user",
        "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ===",
        {RENDERED_INJECTION_KEY: True},
    )
    assert is_completion_gate_injection(row) is True


def test_an_assistant_message_quoting_a_gate_prompt_is_not_an_injection() -> None:
    row = _row(
        "a1",
        "assistant",
        "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ===",
        {RENDERED_INJECTION_KEY: True},
    )
    assert is_completion_gate_injection(row) is False


def test_ordinary_operator_prose_is_never_a_gate_injection() -> None:
    assert is_completion_gate_injection(_row("u1", "user", "please check the tests")) is False


@pytest.mark.parametrize(
    ("head", "builder"),
    [
        (
            "=== FINAL EVIDENCE-GROUNDED VERIFICATION",
            lambda: gate.build_warm_evidence_verify_prompt(),
        ),
        ("Pre-completion adversarial check (assume ", gate.build_warm_adversarial_verify_prompt),
        (
            "Before finishing, review the gap(s) you noted",
            lambda: gate.build_self_confession_fix_prompt(["a gap"]),
        ),
        (
            "Your final summary indicated you left a requested action",
            lambda: gate.build_skipped_verification_prompt(["a gap"]),
        ),
        ("No tool ran during final verification", gate.build_warm_evidence_zero_tool_nudge),
        ("Completion audit:", gate.build_warm_completion_audit_prompt),
    ],
)
def test_every_legacy_head_is_the_builders_own_opening(head: str, builder) -> None:
    """The text fallback is the builders' first words, pinned so copy drift fails here."""
    assert head in _COMPLETION_GATE_PROMPT_HEADS
    assert builder().lstrip().startswith(head)


def test_a_segment_runs_to_the_next_real_operator_row() -> None:
    rows = [
        _row("u1", "user", "do the thing"),
        _row("a1", "assistant", "done"),
        _stamped("g1", "gate prompt"),
        _row("a2", "assistant", "let me check"),
        _row("t1", "tool", "ls"),
        _row("a3", "assistant", "verified"),
        _row("u2", "user", "next question"),
        _row("a4", "assistant", "next answer"),
    ]
    ids = verification_segment_ids(rows)
    assert ids == {"g1", "a2", "t1", "a3"}
    assert "u2" not in ids, "the operator's own row closes the segment and is not in it"
    assert "u1" not in ids and "a1" not in ids, "the answer the gate followed is not in it"


def test_a_harness_injected_row_inside_the_segment_never_closes_it() -> None:
    rows = [
        _row("u1", "user", "do the thing"),
        _stamped("g1", "gate prompt"),
        _row("t1", "tool", "ls"),
        _row(
            "h1",
            "user",
            "No tool ran during final verification.",
            {RENDERED_INJECTION_KEY: True, INJECTION_KIND_KEY: COMPLETION_GATE_INJECTION_KIND},
        ),
        _row("t2", "tool", "ls again"),
        _row(
            "h2",
            "user",
            "<session_state>",
            {RENDERED_INJECTION_KEY: True, INJECTION_KIND_KEY: "session_state"},
        ),
        _row("a2", "assistant", "verified"),
    ]
    assert verification_segment_ids(rows) == {"g1", "t1", "h1", "t2", "h2", "a2"}


def test_two_gate_injections_in_one_turn_are_one_segment() -> None:
    rows = [
        _row("u1", "user", "do the thing"),
        _stamped("g1", "warm evidence verify"),
        _row("t1", "tool", "ls"),
        _stamped("g2", "adversarial check"),
        _row("t2", "tool", "grep"),
        _row("a2", "assistant", "verified"),
        _row("u2", "user", "thanks"),
    ]
    assert verification_segment_ids(rows) == {"g1", "t1", "g2", "t2", "a2"}


def test_a_steer_ends_the_segment_and_opens_no_second_one() -> None:
    rows = [
        _row("u1", "user", "do the thing"),
        _stamped("g1", "warm evidence verify"),
        _row("t1", "tool", "ls"),
        _row("u2", "user", "actually stop, do this instead"),
        _row("t2", "tool", "echo"),
        _row("a3", "assistant", "done instead"),
    ]
    assert verification_segment_ids(rows) == {"g1", "t1"}


def test_a_transcript_with_no_gate_row_has_no_segment() -> None:
    rows = [
        _row("u1", "user", "do the thing"),
        _row("t1", "tool", "ls"),
        _row("a1", "assistant", "done"),
    ]
    assert verification_segment_ids(rows) == set()
