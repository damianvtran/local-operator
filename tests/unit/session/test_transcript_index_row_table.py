"""Packed row storage: the transcript index holds arrays, not one dict per row."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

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
