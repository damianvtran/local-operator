"""Structural cost checks for both cold paging and background index projection."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from unittest.mock import patch

from local_operator.session import condensed_projection as cp


class _JournalRows(list[cp.RawRunRow]):
    """Count visits, not wall time: one turn may contain hundreds of tool bars."""

    visits = 0

    def __iter__(self) -> Iterator[cp.RawRunRow]:
        for row in super().__iter__():
            self.visits += 1
            yield row


def _narrated_run(count: int) -> _JournalRows:
    rows = _JournalRows()

    def emit(record: cp.CondenseRecord, *calls: str) -> None:
        # Ordinals are deliberately sparse: the index skips silent bookkeeping
        # rows, so a segment's row_count is not last_seq - first_seq + 1.
        seq = 3 * len(rows)
        rows.append(cp.RawRunRow(seq, record.id, 0.0, replace(record, seq=seq), calls))

    emit(cp.CondenseRecord("user", "u"))
    for i in range(count):
        emit(cp.CondenseRecord("assistant", f"text{i}", text=f"Step {i}"))
        emit(cp.CondenseRecord("assistant", f"owner{i}", calls_tools=True), f"call{i}")
        emit(
            cp.CondenseRecord(
                "tool", f"result{i}", tool_name="read", tool_call_id=f"call{i}", intent="Read..."
            )
        )
    emit(cp.CondenseRecord("assistant", "answer", text="Done", stop_reason="stop"))
    return rows


def test_narration_does_not_rescan_the_raw_run_for_each_tool_bar() -> None:
    rows = _narrated_run(64)
    summary = cp.project_run(rows)
    assert summary is not None and summary.closing_answer_id == "answer"
    assert summary.visible_seqs_by_turn == (0, *(3 + i * 9 for i in range(64)), rows[-1].seq)
    assert [
        (s.span_start_id, s.span_end_id, s.row_count, s.intents) for s in summary.segments_by_turn
    ] == [(f"owner{i}", f"result{i}", 2, ("Read",)) for i in range(64)]
    # Doubling the number of bars must not add a traversal per bar.
    small = _narrated_run(32)
    assert cp.project_run(small) is not None
    assert rows.visits * len(small) <= small.visits * len(rows)


def test_settled_segment_projection_reuses_the_painted_runs_and_intents() -> None:
    rows = _narrated_run(4)
    with (
        patch.object(cp, "runs_of", wraps=cp.runs_of) as runs,
        patch.object(cp, "collect_segment_intents", wraps=cp.collect_segment_intents) as collect,
    ):
        summary = cp.project_run(rows)
    assert summary is not None and [s.intents for s in summary.segments_by_turn] == [("Read",)] * 4
    assert runs.call_count == 1
    # No cross-session filtering: the planner already normalized the same rows.
    collect.assert_not_called()


def test_unsettled_run_keeps_elected_answer_without_planning_discarded_bars() -> None:
    rows = _narrated_run(4)
    with patch.object(cp, "collapse_plan", wraps=cp.collapse_plan) as plan:
        summary = cp.project_run(rows, settled=False, is_tail_run=True)
    assert summary is not None and not summary.settled
    assert summary.opening_user_id == "u"
    assert summary.run_key == summary.closing_answer_id == "answer"
    assert summary.visible_seqs_by_turn == tuple(row.seq for row in rows)
    assert not summary.segments_by_turn
    assert plan.call_count == 0
