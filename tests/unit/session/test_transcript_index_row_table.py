"""Packed row storage: the transcript index holds arrays, not one dict per row."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from local_operator.session import transcript_index as ti
from local_operator.session.row_table import FactTable, JournalRanges, RowTable

SID = "abcdef123456"


def _journal(root: Path) -> Path:
    return root / "sessions" / SID / "transcript.jsonl"


def _write(root: Path, rows: list[dict[str, Any]]) -> Path:
    path = _journal(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return path


def _message(id_: str, role: str, text: str = "hi", **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"kind": "message", "role": role, "content": [{"text": text}]}
    payload.update(extra)
    return {"id": id_, "ts": 1.0, "type": "message", "payload": payload}


def _mixed_rows() -> list[dict[str, Any]]:
    return [
        _message("u1", "user", "question"),
        _message(
            "a1",
            "assistant",
            "answer",
            tool_calls=[{"id": "call-1", "name": "bash", "arguments": {}}],
        ),
        _message("r1", "tool", "output", tool_call_id="call-1"),
        {"id": "p1", "ts": 2.0, "type": "prune", "payload": {"target": "r1"}},
        {
            "id": "c1",
            "ts": 3.0,
            "type": "compaction",
            "payload": {
                "first_kept_entry_id": "u1",
                "tokens_before": 100,
                "preserved_user_turns": [{"id": "u1"}],
            },
        },
        _message("u1", "user", "again"),
        _message("u2", "user", "last"),
    ]


def test_scan_reload_and_incremental_agree_with_the_plain_scan(tmp_path: Path) -> None:
    rows = _mixed_rows()
    path = _write(tmp_path, rows)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    assert isinstance(index.source_projection_facts, FactTable)
    assert isinstance(index.source_projection_facts.rows, RowTable)
    assert isinstance(index.journal_ranges, JournalRanges)
    full = ti._scan_full(path, None)
    assert index.source_projection_facts == full.source_projection_facts
    assert index.source_views == full.source_views
    assert dict(index.journal_ranges) == dict(full.journal_ranges)
    assert index.source_views.owners == {"call-1": ["a1"]}
    assert index.source_views.results == {"call-1": ["r1"]}
    assert [p["id"] for p in index.source_views.prunes["r1"]] == ["p1"]
    assert index.source_views.duplicates == {"u1"}
    # A cold reader rebuilds the same index from the document on disk.
    with ti._PARSED_LOCK:
        ti._PARSED.clear()
    reloaded = ti.read_index(tmp_path, SID)
    assert reloaded is not None
    assert reloaded.source_projection_facts == index.source_projection_facts
    assert reloaded.source_views == index.source_views
    assert dict(reloaded.journal_ranges) == dict(index.journal_ranges)
    # An append takes the incremental path and must equal a fresh scan again.
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_message("u3", "user", "later")) + "\n")
    grown = ti.refresh_index(tmp_path, SID)
    assert grown is not None and grown.scan.rows == index.scan.rows + 1
    fresh = ti._scan_full(path, None)
    assert grown.source_projection_facts == fresh.source_projection_facts
    assert grown.source_views == fresh.source_views
    assert dict(grown.journal_ranges) == dict(fresh.journal_ranges)


def test_unnamed_and_malformed_lines_keep_the_spans_of_the_named_rows(tmp_path: Path) -> None:
    path = _write(tmp_path, _mixed_rows())
    with path.open("a", encoding="utf-8") as handle:
        handle.write("not json at all\n")
        handle.write(json.dumps(_message("z1", "user", "after junk")) + "\n")
    index = ti.refresh_index(tmp_path, SID)
    full = ti._scan_full(path, None)
    assert index is not None
    assert index.source_projection_facts == full.source_projection_facts
    assert dict(index.journal_ranges) == dict(full.journal_ranges)
    # Named spans stay exact even though the unnamed row's span is unknown.
    for row_id, (start, end) in full.journal_ranges.items():
        assert index.journal_ranges[row_id] == (start, end)
        assert path.read_bytes()[start:end].endswith(b"\n")


def test_one_dict_per_row_is_not_held(tmp_path: Path) -> None:
    """The table holds packed columns (tens of bytes a row), not a dict per row."""
    rows = [_message(f"m{i:04d}", "user" if i % 2 else "assistant", "x" * 200) for i in range(200)]
    _write(tmp_path, rows)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    assert isinstance(index.source_projection_facts, FactTable)
    table = index.source_projection_facts.rows
    packed = sum(sys.getsizeof(column) for column in (table.offsets, table.classes, table.flags))
    assert packed < 64 * len(rows)
    # The old representation would have known facts by identity; here a lookup
    # builds a fresh dict on demand and every source_class is one shared string.
    first = index.source_projection_facts[0]
    assert first is not index.source_projection_facts[0]
    assert first == {
        "id": "m0000",
        "seq": 0,
        "source_class": "plain_message",
        "flags": [],
    }
    assert len({id(fact["source_class"]) for fact in index.source_projection_facts}) == 1


def test_replacing_the_facts_with_a_plain_list_still_normalizes(tmp_path: Path) -> None:
    _write(tmp_path, _mixed_rows())
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    partial = replace(index, source_projection_facts=[])
    assert len(partial.source_projection_facts) == 0
    assert not partial.source_views.origins_complete
    rebuilt = ti.TranscriptIndex(
        checkpoints=[],
        messages=[],
        sig={"size": index.sig["size"], "mtime": index.sig["mtime"], "inode": index.sig["inode"]},
        coverage={"complete": True},
        naming={},
        scan=index.scan,
        journal_rows=dict(index.journal_rows),
        journal_ranges=dict(index.journal_ranges),
        source_projection_facts=list(index.source_projection_facts),
    )
    assert rebuilt.source_projection_facts == index.source_projection_facts
    assert dict(rebuilt.journal_ranges) == dict(index.journal_ranges)
    assert rebuilt.source_views.origins_complete


def test_prune_target_counts_only_on_a_prune_row(tmp_path: Path) -> None:
    """Cold build and incremental append agree on a validator-accepted stray prune_target."""
    facts = [
        {"id": "a", "seq": 0, "source_class": "plain_message", "flags": [], "prune_target": "x"},
        {"id": "b", "seq": 1, "source_class": "prune", "flags": [], "prune_target": "x"},
    ]

    def build(subset: list[dict[str, Any]], rows: dict[str, int]) -> ti.TranscriptIndex:
        return ti.TranscriptIndex(
            checkpoints=[],
            messages=[],
            sig={"size": 2, "mtime": 1.0, "inode": 1},
            coverage={"complete": True},
            naming={},
            scan=ti.ScanState(rows=len(subset), offset=2, window_offset=0, window_rows=0),
            journal_rows=rows,
            journal_ranges={key: (seq, seq + 1) for key, seq in rows.items()},
            source_projection_facts=subset,
        )

    whole = build(facts, {"a": 0, "b": 1})
    assert whole.source_views.prunes == {"x": [facts[1]]}
    previous = build(facts[:1], {"a": 0})
    extended = previous.source_views.extend_append_only(whole._row_table, origins_complete=True)
    assert extended == whole.source_views


def test_validated_and_general_row_table_builders_agree(tmp_path: Path) -> None:
    """``from_validated_facts`` is the same table as ``from_facts`` on a real document."""
    _write(tmp_path, _mixed_rows())
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    raw = ti._read_raw(tmp_path, SID)
    assert raw is not None
    facts = raw["source_projection_facts"]
    ranges = raw["journal_ranges"]
    rows = raw["journal_rows"]
    scan = ti.ScanState.from_payload(raw["scan"])
    assert scan is not None
    assert ti.valid_source_projection_facts(facts, scan, rows)
    general = RowTable.from_facts(facts, ranges, rows)
    validated = RowTable.from_validated_facts(facts, ranges, rows)
    assert validated == general
    assert validated.offsets.tolist() == general.offsets.tolist()
    assert validated.ends == general.ends
    assert validated.classes == general.classes
    assert validated.flags.tolist() == general.flags.tolist()
    assert validated.ids == general.ids
    assert validated.call_ids == general.call_ids
    assert validated.results == general.results
    assert validated.prunes == general.prunes
    assert validated.compactions == general.compactions
    assert validated.extra == general.extra
    assert [validated.fact(i) for i in range(validated.n)] == [
        general.fact(i) for i in range(general.n)
    ]
    powered = ti._index_from_raw(raw)
    assert powered is not None
    assert powered.source_views.origins_complete is True


@pytest.mark.parametrize(
    "mutation",
    [
        lambda f: [f, "not-a-dict"],
        lambda f: [{**f, "unknown_key": 1}],
        lambda f: [{**f, "seq": 7}],
        lambda f: [{**f, "seq": True}],
        lambda f: [{**f, "id": 3}],
        lambda f: [{**f, "source_class": "mystery"}],
        lambda f: [{**f, "flags": "hidden"}],
        lambda f: [{**f, "flags": ["not_a_flag"]}],
        lambda f: [{**f, "flags": [1]}],
        lambda f: [{**f, "call_ids": "c1"}],
        lambda f: [{**f, "call_ids": [1]}],
        lambda f: [{**f, "call_ids": ["x" * 129]}],
        lambda f: [{**f, "call_ids": ["c"] * 513}],
        lambda f: [{**f, "result_call_id": ""}],
        lambda f: [{**f, "result_call_id": 4}],
        lambda f: [{**f, "source_class": "invalid"}],
        lambda f: [{**f, "source_class": "opaque", "flags": []}],
        lambda f: [{**f, "source_class": "prune"}],
        lambda f: [{**f, "source_class": "compaction"}],
    ],
)
def test_validator_still_rejects_malformed_facts(mutation: Any) -> None:
    fact = {"id": "a", "seq": 0, "source_class": "plain_message", "flags": []}
    scan = ti.ScanState(rows=1, offset=1, window_offset=0, window_rows=0)
    assert ti.valid_source_projection_facts([fact], scan, {"a": 0}) is True
    assert ti.valid_source_projection_facts(mutation(fact), scan, {"a": 0}) is False


def test_validator_still_checks_origins_and_window() -> None:
    fact = {"id": "a", "seq": 0, "source_class": "plain_message", "flags": []}
    scan = ti.ScanState(rows=1, offset=1, window_offset=0, window_rows=0)
    assert ti.valid_source_projection_facts([fact], scan, {"b": 0}) is False
    assert ti.valid_source_projection_facts([fact], scan, {"a": 1}) is False
    too_windowed = ti.ScanState(rows=1, offset=1, window_offset=0, window_rows=2)
    assert ti.valid_source_projection_facts([fact], too_windowed, {"a": 0}) is False


def test_transcript_index_shares_ordinals_untracks_preserved_sets_and_estimates_message_bytes() -> (
    None
):
    """TranscriptIndex shares journal_rows with source_views._ordinals and accounts text bytes."""
    import gc

    facts = [
        {"id": "u1", "seq": 0, "source_class": "plain_message", "flags": []},
        {
            "id": "c1",
            "seq": 1,
            "source_class": "compaction",
            "flags": [],
            "first_kept_entry_id": "u1",
            "preserved_candidate_ids": ["u1", "u2"],
        },
        {"id": "u2", "seq": 2, "source_class": "plain_message", "flags": []},
    ]
    journal_rows = {"u1": 0, "c1": 1, "u2": 2}
    short_msg = ti.MessageDoc(id="u1", role="user", ts=1.0, seq=0, injected=False, text="hi")
    big_msg = ti.MessageDoc(id="u1", role="user", ts=1.0, seq=0, injected=False, text="x" * 20_000)

    def _make_idx(msg: ti.MessageDoc) -> ti.TranscriptIndex:
        return ti.TranscriptIndex(
            checkpoints=[],
            messages=[msg],
            sig={},
            coverage={},
            naming={},
            scan=ti.ScanState(rows=3, offset=100, window_offset=0, window_rows=0),
            journal_rows=journal_rows,
            source_projection_facts=facts,
        )

    small_idx = _make_idx(short_msg)
    big_idx = _make_idx(big_msg)

    assert small_idx.source_views.origins_complete is True
    assert small_idx.source_views._ordinals is small_idx.journal_rows
    assert small_idx.source_views.by_id._ordinals is small_idx.journal_rows

    preserved = small_idx.source_views.preserved_sets[1]
    assert isinstance(preserved, tuple)
    assert "u1" in preserved and "u2" in preserved
    gc.collect()
    assert not gc.is_tracked(preserved)

    # _estimate_index_bytes must reflect real MessageDoc.text size (not a flat 320 B/msg).
    delta = ti._estimate_index_bytes(big_idx) - ti._estimate_index_bytes(small_idx)
    assert delta == len(big_msg.text) - len(short_msg.text)
    assert ti._PARSED_MAX_BYTES == 48 * 1024 * 1024
    assert ti._PARSED_IN_USE_MAX_BYTES == 96 * 1024 * 1024
    assert ti._PARSED_SESSIONS == 16
    assert ti._RESIDENT_MAX_BYTES == 48 * 1024 * 1024
    assert ti._RESIDENT_IN_USE_MAX_BYTES == 96 * 1024 * 1024


def _estimate_segment(idx: int, buckets: int = 0) -> Any:
    from local_operator.session.condensed_projection import (
        ActionBucket,
        CondensedSegmentSummary,
    )

    return CondensedSegmentSummary(
        id=f"seg-span:a{idx}",
        run_key="run-1",
        segment_key=f"seg-{idx}",
        first_id=f"a{idx}",
        span_start_id=f"a{idx}",
        span_end_id=f"b{idx}",
        first_seq=idx * 2,
        last_seq=idx * 2 + 1,
        first_ts=1.0,
        last_ts=1.5,
        row_count=2,
        paintable_count=2,
        saw_work=True,
        is_step=False,
        closes_quietly=False,
        quiet_close_id=None,
        after_answer=False,
        completed=True,
        has_narration_rows=False,
        all_cross_session=False,
        label_kind=None,
        action_count=buckets,
        failed_count=0,
        worked_seconds=1.0,
        partial=False,
        complete=True,
        cross_session_action_count=0,
        cross_session_worked_seconds=None,
        action_buckets=tuple(ActionBucket(name="bash", op=None, count=1) for _ in range(buckets)),
        group=None,
        internal=None,
        media_seqs=(),
        media_count=0,
        stamp_ts=None,
        carries_turn_head=False,
    )


def _estimate_run(segments: list[Any]) -> Any:
    from local_operator.session.condensed_projection import CondensedRunSummary

    return CondensedRunSummary(
        run_key="run-1",
        first_seq=0,
        last_seq=100,
        first_id="u1",
        last_id="a1",
        opening_user_id="u1",
        closing_answer_id="a1",
        quiet_close_id=None,
        settled=True,
        complete=True,
        has_narration_rows=False,
        visible_seqs_by_turn=(0, 1),
        narration_seqs=(),
        cross_session_visible_seqs=(),
        segments_by_turn=tuple(segments),
    )


def test_estimate_index_bytes_charges_condensed_run_segments_and_buckets() -> None:
    """A condensed run is charged its segments/action buckets, not 512 B flat.

    The old estimate gave one run a flat 512 B whatever it retained: on a real
    80 MB session 16 runs holding 3,116 ``CondensedSegmentSummary`` objects and
    6,857 ``ActionBucket``s (6.47 MB measured) were charged 8 KiB.
    """
    from local_operator.session.condensed_projection import condensed_run_bytes

    facts = [{"id": "u1", "seq": 0, "source_class": "plain_message", "flags": []}]

    def _idx(runs: list[Any]) -> ti.TranscriptIndex:
        return ti.TranscriptIndex(
            checkpoints=[],
            messages=[],
            sig={},
            coverage={},
            naming={},
            scan=ti.ScanState(rows=1, offset=10, window_offset=0, window_rows=0),
            journal_rows={"u1": 0},
            source_projection_facts=facts,
            condensed_runs=list(runs),
        )

    empty = _idx([])
    plain = _estimate_run([_estimate_segment(i) for i in range(10)])
    bucketed = _estimate_run([_estimate_segment(i, buckets=4) for i in range(10)])
    base = ti._estimate_index_bytes(empty)
    plain_idx = _idx([plain])
    bucketed_idx = _idx([bucketed])

    assert condensed_run_bytes(plain) >= 10 * 1024
    assert ti._estimate_index_bytes(plain_idx) >= base + condensed_run_bytes(plain) - 1024
    assert ti._estimate_index_bytes(plain_idx) >= condensed_run_bytes(plain)
    bucket_delta = condensed_run_bytes(bucketed) - condensed_run_bytes(plain)
    assert bucket_delta == 10 * 4 * 208
    assert ti._estimate_index_bytes(bucketed_idx) - ti._estimate_index_bytes(plain_idx) == (
        bucket_delta
    )

    # A quiet-group wire dict's per-sender entries and the filtered non-cross
    # intent tuple are retained objects too.
    seg0 = _estimate_segment(0)
    plain_one = _estimate_run([seg0])
    extras = _estimate_run(
        [
            replace(
                seg0,
                group={"senders": [{"label": "peer-1", "count": 1}] * 60},
                non_cross_session_intents=("send", "send"),
            )
        ]
    )
    assert condensed_run_bytes(extras) - condensed_run_bytes(plain_one) == (
        896 + 60 * 256 + 2 * 112
    )


def test_estimate_index_bytes_charges_pep393_text_storage() -> None:
    """MessageDoc.text weighs its real str storage (PEP-393), not its codepoint count."""
    facts = [{"id": "u1", "seq": 0, "source_class": "plain_message", "flags": []}]

    def _idx(text: str) -> ti.TranscriptIndex:
        return ti.TranscriptIndex(
            checkpoints=[],
            messages=[
                ti.MessageDoc(id="u1", role="user", ts=1.0, seq=0, injected=False, text=text)
            ],
            sig={},
            coverage={},
            naming={},
            scan=ti.ScanState(rows=1, offset=10, window_offset=0, window_rows=0),
            journal_rows={"u1": 0},
            source_projection_facts=facts,
        )

    ascii_idx = _idx("a" * 2000)
    wide_idx = _idx("\u4e2d" * 2000)
    assert ti._estimate_index_bytes(wide_idx) - ti._estimate_index_bytes(ascii_idx) == (
        sys.getsizeof("\u4e2d" * 2000) - sys.getsizeof("a" * 2000)
    )
