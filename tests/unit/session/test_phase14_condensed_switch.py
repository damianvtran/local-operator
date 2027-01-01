"""Phase 14 regression tests: complete ``defer_older_runs`` (active ``is_prefix=True``,
settled tails, PK-only SQL BLOB deferral) and Slice 2 CPU optimizations.
"""

from __future__ import annotations

import json
import os
import sqlite3
import zlib
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from local_operator import ansi
from local_operator.harness import rows as harness_rows
from local_operator.session import (
    condensed_projection,
    condensed_reader,
    index_read_model,
    open_frame,
    row_clip,
)
from local_operator.session import transcript_index as ti
from local_operator.session.transcript import TRANSCRIPT_FILENAME, TranscriptEntry


def _entry_line(
    eid: str,
    ts: float,
    etype: str,
    payload: dict[str, Any],
) -> bytes:
    return (
        json.dumps(
            {"id": eid, "ts": ts, "type": etype, "payload": payload},
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _settled_turn(
    turn_idx: int,
    *,
    tool_pairs: int = 2,
    payload_chars: int = 120,
    base_ts: float = 1_700_000_000.0,
    cross_session: bool = False,
) -> list[bytes]:
    t = base_ts + turn_idx * 1000.0
    lines: list[bytes] = []
    if cross_session:
        lines.append(
            _entry_line(
                f"cs-u-{turn_idx}",
                t,
                "custom",
                {
                    "custom_type": "hub_message",
                    "text": f"peer ping {turn_idx}",
                    "details": {"sender": "peer-a", "direction": "inbound"},
                },
            )
        )
    else:
        lines.append(
            _entry_line(
                f"u-{turn_idx}",
                t,
                "message",
                {
                    "role": "user",
                    "content": [{"type": "text", "text": f"Question {turn_idx} " + ("q" * 40)}],
                },
            )
        )
    for k in range(tool_pairs):
        cid = f"call-{turn_idx}-{k}"
        t += 1.0
        lines.append(
            _entry_line(
                f"ac-{turn_idx}-{k}",
                t,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [
                        {
                            "id": cid,
                            "name": "bash",
                            "arguments": {
                                "command": f"echo {turn_idx}-{k}",
                                "i": f"Running step {k}",
                            },
                        }
                    ],
                },
            )
        )
        t += 1.0
        lines.append(
            _entry_line(
                f"tr-{turn_idx}-{k}",
                t,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": "bash",
                    "content": [
                        {"type": "text", "text": f"res-{turn_idx}-{k}-" + ("x" * payload_chars)}
                    ],
                },
            )
        )
    t += 1.0
    lines.append(
        _entry_line(
            f"a-{turn_idx}",
            t,
            "message",
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": f"Answer {turn_idx}: " + ("A" * payload_chars)}
                ],
            },
        )
    )
    t += 1.0
    lines.append(
        _entry_line(
            f"ca-{turn_idx}",
            t,
            "custom",
            {"custom_type": "completion_attention", "details": {"reason": "done"}},
        )
    )
    return lines


def _unsettled_turn(
    prefix: str,
    *,
    tool_pairs: int = 12,
    payload_chars: int = 300,
    base_ts: float = 1_701_000_000.0,
) -> list[bytes]:
    t = base_ts
    lines: list[bytes] = [
        _entry_line(
            f"{prefix}-u",
            t,
            "message",
            {
                "role": "user",
                "content": [{"type": "text", "text": f"Start {prefix}"}],
            },
        )
    ]
    for k in range(tool_pairs):
        cid = f"{prefix}-c-{k}"
        t += 1.0
        lines.append(
            _entry_line(
                f"{prefix}-ac-{k}",
                t,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [
                        {
                            "id": cid,
                            "name": "bash",
                            "arguments": {"command": f"echo {k}", "i": f"Checking {k}"},
                        }
                    ],
                },
            )
        )
        t += 1.0
        lines.append(
            _entry_line(
                f"{prefix}-tr-{k}",
                t,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": "bash",
                    "content": [
                        {"type": "text", "text": f"{prefix}-out-{k}-" + ("Z" * payload_chars)}
                    ],
                },
            )
        )
    return lines


def _build_session(root: Path, sid: str, lines: list[bytes]) -> tuple[Path, Path]:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    journal = sdir / TRANSCRIPT_FILENAME
    journal.write_bytes(b"".join(lines))
    ti._reset_for_tests()
    idx = ti.refresh_index(root, sid)
    assert idx is not None
    assert index_read_model.publish(root, sid, idx) is not None
    index_read_model.reset_for_tests()
    with index_read_model._CONDENSED_RUN_CACHE_LOCK:
        index_read_model._CONDENSED_RUN_CACHE.clear()
        index_read_model._CONDENSED_RUN_CACHE_BYTES = 0
    return sdir, journal


def _page_json(page: condensed_reader.CondensedPageResult) -> str:
    return json.dumps(
        {
            "entries": page.entries,
            "collapsed_segments": page.collapsed_segments,
            "has_more": page.has_more,
            "has_newer": page.has_newer,
            "next_before_id": page.next_before_id,
            "condensed_state": page.condensed_state,
            "journal_ordinals": page.journal_ordinals,
            "wire_bytes": page.wire_bytes,
            "needs_index_refresh": page.needs_index_refresh,
        },
        sort_keys=True,
    )


def _read_eager(
    monkeypatch: pytest.MonkeyPatch, sdir: Path, **kw: Any
) -> condensed_reader.CondensedPageResult:
    orig_cw = index_read_model.condensed_window

    def _eager_cw(*a: Any, **cw_kw: Any) -> index_read_model.Result:
        cw_kw["defer_older_runs"] = False
        cw_kw["raw_batch_rows"] = None
        return orig_cw(*a, **cw_kw)

    with monkeypatch.context() as m:
        m.setattr(index_read_model, "condensed_window", _eager_cw)
        return condensed_reader.read_condensed_page(sdir, **kw)


class _SqlSpy:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.statements: list[str] = []
        self.decodes = 0
        orig_connect = sqlite3.connect
        orig_run = index_read_model._condensed_run

        def _connect(*a: Any, **kw: Any) -> sqlite3.Connection:
            conn = orig_connect(*a, **kw)
            conn.set_trace_callback(self.statements.append)
            return conn

        def _run(payload: Any) -> Any:
            self.decodes += 1
            return orig_run(payload)

        monkeypatch.setattr(sqlite3, "connect", _connect)
        monkeypatch.setattr(index_read_model, "_condensed_run", _run)

    def reset(self) -> None:
        self.statements.clear()
        self.decodes = 0

    @property
    def condensed_run_payload_queries(self) -> list[str]:
        return [s for s in self.statements if "FROM condensed_runs" in s and "payload" in s]


# ---------------------------------------------------------------------------
# Slice 1: PK-only SQL deferral, is_prefix=True, settled tails & append branches
# ---------------------------------------------------------------------------


def test_pk_only_deferral_skips_older_blobs_on_settled_and_unsettled_tails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PK-only SQL deferral reads ONLY the newest run's BLOB when it saturates the budget."""
    # 1. Giant settled tail behind 8 older settled runs.
    sid_settled = "p14-pk-settled"
    lines: list[bytes] = []
    for t in range(8):
        lines.extend(_settled_turn(t, tool_pairs=2, payload_chars=200))
    # Giant newest settled run with large answer so it saturates a 10 KiB budget alone.
    lines.extend(_settled_turn(8, tool_pairs=4, payload_chars=12_000))
    sdir, _journal = _build_session(tmp_path, sid_settled, lines)

    spy = _SqlSpy(monkeypatch)
    got = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, session_id=sid_settled, max_wire_bytes=10_000, journal_order=True
    )
    assert got.condensed_state == "indexed" and got.has_more is True
    assert spy.decodes == 1, "only the newest settled run is decoded"
    # Strictly ONE payload query (for position = 8), ZERO older BLOBs read!
    payload_qs = spy.condensed_run_payload_queries
    assert len(payload_qs) == 1 and "WHERE position = 8" in payload_qs[0], payload_qs

    want = _read_eager(
        monkeypatch,
        sdir,
        limit_turns=12,
        session_id=sid_settled,
        max_wire_bytes=10_000,
        journal_order=True,
    )
    assert _page_json(got) == _page_json(want)


def test_pk_only_step_back_reads_only_needed_older_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stepping back 1 older run reads ONLY that 1 position's BLOB, never the other 9."""
    sid = "p14-pk-stepback"
    lines: list[bytes] = []
    for t in range(10):
        # Each older run's answer is ~8 KiB so stepping back 1 older run fills a 12 KiB budget.
        lines.extend(_settled_turn(t, tool_pairs=1, payload_chars=8_000))
    # Tiny newest unsettled run (~1 KiB).
    lines.extend(_unsettled_turn("tiny", tool_pairs=1, payload_chars=100))
    sdir, _journal = _build_session(tmp_path, sid, lines)

    spy = _SqlSpy(monkeypatch)
    got = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, session_id=sid, max_wire_bytes=8_500, journal_order=True
    )
    assert got.condensed_state == "indexed" and got.has_more is True
    # Decoded newest (pos 10, ~1 KiB) + 1 older run (pos 9, ~8.5 KiB) = 2 decodes, NOT 11!
    assert spy.decodes == 2, f"expected 2 decodes (pos 10 and 9), got {spy.decodes}"
    payload_qs = spy.condensed_run_payload_queries
    assert len(payload_qs) == 2, payload_qs
    assert any("WHERE position = 10" in q for q in payload_qs)
    assert any("WHERE position = 9" in q for q in payload_qs)

    want = _read_eager(
        monkeypatch,
        sdir,
        limit_turns=12,
        session_id=sid,
        max_wire_bytes=8_500,
        journal_order=True,
    )
    assert _page_json(got) == _page_json(want)


def test_is_prefix_deferral_across_append_branches_matches_eager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active ``is_prefix=True`` deferral works across extend, settle transition,
    new runs exceeding ``limit_turns``, and ``reuse_base`` with exact parity."""
    # Branch A: unsettled tail extended under is_prefix=True (saturated + unsaturated).
    sid = "p14-prefix-branches"
    lines: list[bytes] = []
    for t in range(6):
        lines.extend(_settled_turn(t, tool_pairs=1, payload_chars=300))
    lines.extend(_unsettled_turn("tail", tool_pairs=20, payload_chars=400))
    sdir, journal = _build_session(tmp_path, sid, lines)

    # Append a live tool call + tool result -> keeps tail unsettled for BOTH
    # ``live=False`` and ``live=True`` via ``can_extend_unsettled_tail``.
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "ext-ac-1",
                1_702_000_000.0,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [
                        {"id": "ext-c-1", "name": "bash", "arguments": {"command": "echo ext"}}
                    ],
                },
            )
        )
        fh.write(
            _entry_line(
                "ext-tr-1",
                1_702_000_001.0,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": "ext-c-1",
                    "tool_name": "bash",
                    "content": [{"type": "text", "text": "Streaming update " + ("s" * 200)}],
                },
            )
        )

    spy = _SqlSpy(monkeypatch)
    for live_flag in (False, True):
        for budget in (8_000, 700_000):
            spy.reset()
            got = condensed_reader.read_condensed_page(
                sdir,
                limit_turns=8,
                session_id=sid,
                live=live_flag,
                max_wire_bytes=budget,
                journal_order=True,
            )
            if budget == 8_000:
                assert (
                    spy.decodes == 1
                ), f"saturated is_prefix should decode 1 run (live={live_flag})"
                assert len(spy.condensed_run_payload_queries) == 1
            want = _read_eager(
                monkeypatch,
                sdir,
                limit_turns=8,
                session_id=sid,
                live=live_flag,
                max_wire_bytes=budget,
                journal_order=True,
            )
            assert _page_json(got) == _page_json(want), (live_flag, budget)

    # Branch B: tail transitions unsettled -> settled AND appends 3 new runs
    # exceeding limit_turns=4 (trims oldest from deferred and sets has_more=True).
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "tail-ca",
                1_702_000_010.0,
                "custom",
                {"custom_type": "completion_attention", "details": {"reason": "done"}},
            )
        )
        for new_t in range(3):
            for ln in _settled_turn(
                100 + new_t, tool_pairs=1, payload_chars=250, base_ts=1_703_000_000.0
            ):
                fh.write(ln)

    for limit_turns in (2, 4, 8):
        for budget in (6_000, 700_000):
            got = condensed_reader.read_condensed_page(
                sdir,
                limit_turns=limit_turns,
                session_id=sid,
                max_wire_bytes=budget,
                journal_order=True,
            )
            want = _read_eager(
                monkeypatch,
                sdir,
                limit_turns=limit_turns,
                session_id=sid,
                max_wire_bytes=budget,
                journal_order=True,
            )
            assert _page_json(got) == _page_json(want), (limit_turns, budget)

    # Branch C: reuse_base replaces runs and clears deferred.
    sid_reuse = "p14-prefix-reuse"
    base_lines: list[bytes] = []
    for t in range(5):
        base_lines.extend(_settled_turn(t, tool_pairs=1, payload_chars=200))
    sdir_r, journal_r = _build_session(tmp_path, sid_reuse, base_lines)
    base_out: list[condensed_reader.CondensedAppendBase | None] = []
    first_page = condensed_reader.read_condensed_page(
        sdir_r, limit_turns=4, session_id=sid_reuse, append_base_out=base_out
    )
    assert base_out and base_out[0] is not None
    # Append a new settled turn -> triggers reuse_base while companion still defers older runs.
    with journal_r.open("ab") as fh:
        for ln in _settled_turn(99, tool_pairs=1, payload_chars=200, base_ts=1_704_000_000.0):
            fh.write(ln)
    got_reuse = condensed_reader.read_condensed_page(
        sdir_r,
        limit_turns=4,
        session_id=sid_reuse,
        append_base=base_out[0],
        append_previous=first_page,
    )
    want_reuse = _read_eager(monkeypatch, sdir_r, limit_turns=4, session_id=sid_reuse)
    assert _page_json(got_reuse) == _page_json(want_reuse)


@pytest.mark.parametrize("race", ["delete", "replace", "generation"])
def test_is_prefix_deferred_witness_change_mid_read_redoes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, race: str
) -> None:
    """Witness loss during deferred materialization under ``is_prefix=True`` redoes once eagerly."""
    sid = f"p14-prefix-race-{race}"
    lines: list[bytes] = []
    for t in range(4):
        lines.extend(_settled_turn(t, tool_pairs=1, payload_chars=200))
    lines.extend(_unsettled_turn("live", tool_pairs=2, payload_chars=100))
    sdir, journal = _build_session(tmp_path, sid, lines)
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "live-more",
                1_702_500_000.0,
                "message",
                {"role": "assistant", "content": [{"type": "text", "text": "more"}]},
            )
        )

    orig_mat = index_read_model.materialize_deferred_runs
    triggered = False

    def _racy_mat(deferred: index_read_model.DeferredOlderRuns) -> Any:
        nonlocal triggered
        if not triggered:
            triggered = True
            assert deferred.witness.is_prefix is True
            path = deferred.witness.path
            if race == "delete":
                os.unlink(path)
            elif race == "replace":
                tmp_copy = path.with_name(path.name + ".tmpcopy")
                tmp_copy.write_bytes(path.read_bytes())
                os.replace(tmp_copy, path)
            else:
                deferred = replace(
                    deferred, witness=replace(deferred.witness, journal_generation="stale-gen")
                )
        return orig_mat(deferred)

    monkeypatch.setattr(index_read_model, "materialize_deferred_runs", _racy_mat)
    got = condensed_reader.read_condensed_page(sdir, limit_turns=12, session_id=sid)
    assert triggered is True
    with monkeypatch.context() as m:
        m.setattr(index_read_model, "materialize_deferred_runs", orig_mat)
        want = _read_eager(m, sdir, limit_turns=12, session_id=sid)
    assert _page_json(got) == _page_json(want)


def test_parity_across_modes_and_hide_cross_session_all_cross_older_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Byte-for-byte parity across modes including hide_cross_session with all-cross older runs."""
    sid = "p14-modes-parity"
    lines: list[bytes] = []
    # Older runs are pure cross-session; newest settled run has a large answer.
    for t in range(3):
        lines.extend(_settled_turn(t, tool_pairs=1, payload_chars=150, cross_session=True))
    lines.extend(_settled_turn(3, tool_pairs=3, payload_chars=4_000, cross_session=False))
    sdir, _journal = _build_session(tmp_path, sid, lines)

    for display_mode in ("by-turn", "by-response"):
        for hide in (False, True):
            for live_flag in (False, True):
                for budget in (5_000, 50_000, condensed_reader.CONDENSED_HISTORY_MAX_WIRE_BYTES):
                    got = condensed_reader.read_condensed_page(
                        sdir,
                        limit_turns=10,
                        session_id=sid,
                        display_mode=display_mode,
                        hide_cross_session=hide,
                        live=live_flag,
                        max_wire_bytes=budget,
                        journal_order=True,
                    )
                    want = _read_eager(
                        monkeypatch,
                        sdir,
                        limit_turns=10,
                        session_id=sid,
                        display_mode=display_mode,
                        hide_cross_session=hide,
                        live=live_flag,
                        max_wire_bytes=budget,
                        journal_order=True,
                    )
                    assert _page_json(got) == _page_json(want), (
                        display_mode,
                        hide,
                        live_flag,
                        budget,
                    )
                    if got.next_before_id:
                        got_b = condensed_reader.read_condensed_page(
                            sdir,
                            before_id=got.next_before_id,
                            limit_turns=10,
                            session_id=sid,
                            display_mode=display_mode,
                            hide_cross_session=hide,
                            max_wire_bytes=budget,
                            journal_order=True,
                        )
                        want_b = _read_eager(
                            monkeypatch,
                            sdir,
                            before_id=got.next_before_id,
                            limit_turns=10,
                            session_id=sid,
                            display_mode=display_mode,
                            hide_cross_session=hide,
                            max_wire_bytes=budget,
                            journal_order=True,
                        )
                        assert _page_json(got_b) == _page_json(want_b)

    # Also verify around_id parity.
    got_a = condensed_reader.read_condensed_page(
        sdir, around_id="a-3", limit_turns=10, session_id=sid, hide_cross_session=True
    )
    want_a = _read_eager(
        monkeypatch,
        sdir,
        around_id="a-3",
        limit_turns=10,
        session_id=sid,
        hide_cross_session=True,
    )
    assert _page_json(got_a) == _page_json(want_a)


# ---------------------------------------------------------------------------
# Slice 2: ASCII fast paths, pydantic_core.from_json, & wire-size invalidation
# ---------------------------------------------------------------------------


def _ref_sanitize_prompt_line(text: str, limit: int = 500, *, keep_isolates: bool = False) -> str:
    import unicodedata

    stripped = ansi.strip_control_sequences(text)
    paired = ansi._balanced_isolates(stripped) if keep_isolates else set()
    visible = "".join(
        (
            ch
            if index in paired or unicodedata.category(ch) != "Cf"
            else ch.encode("unicode_escape").decode("ascii")
        )
        for index, ch in enumerate(stripped)
    )
    flattened = " ".join(visible.split())[:limit]
    if keep_isolates:
        orphaned = {
            index
            for index, ch in enumerate(flattened)
            if (ch in ansi._ISOLATE_OPENERS or ch == ansi._PDI)
        } - ansi._balanced_isolates(flattened)
        flattened = "".join(ch for index, ch in enumerate(flattened) if index not in orphaned)
    return flattened


@pytest.mark.parametrize(
    "sample",
    [
        "",
        "   ",
        "Reading config file",
        " leading and trailing ",
        "double  spaces   inside",
        "tab\there\nnewline\rreturn",
        "\x1b[31mred\x1b[0m text",
        "\x9b31mC1 control",
        "DEL\x7fchar",
        "bidi \u202ereversed",
        "isolates \u2066/login test\u2069 done",
        "unmatched \u2066isolate",
        "zwj a\u200db",
        "日本語 emoji 🚀 café",
        "A" * 250,
    ],
)
@pytest.mark.parametrize("limit", [0, 10, 120, 500])
@pytest.mark.parametrize("keep_isolates", [False, True])
def test_sanitize_prompt_line_ascii_fast_path_parity(
    sample: str, limit: int, keep_isolates: bool
) -> None:
    assert ansi.sanitize_prompt_line(
        sample, limit=limit, keep_isolates=keep_isolates
    ) == _ref_sanitize_prompt_line(sample, limit=limit, keep_isolates=keep_isolates)


def test_normalize_intent_and_dedupe_fast_path_parity() -> None:
    samples = [
        "",
        "   ",
        "Reading config file",
        "Reading config file.",
        "Reading config file:",
        "Reading config file\u2026",
        "  Leading   and   trailing.  ",
        "Has\ttab\nand\x1b[31mansi\x1b[0m",
        "Bidi \u202etext",
        "x" * 119 + ".",
        "x" * 120,
        "x" * 118 + " : " + "y" * 20,
        "Strasse",
        "Straße",
        "STRASSE",
    ]
    for s in samples:
        condensed_projection._normalize_intent_text.cache_clear()
        got = condensed_projection.normalize_intent(s)
        # Reference calculation without ASCII fast path.
        cleaned = condensed_projection._sanitize_intent_value(s)
        if not cleaned:
            want = None
        else:
            cleaned = condensed_projection._strip_trailing_intent_punct(cleaned)
            if len(cleaned) > condensed_projection.SEGMENT_INTENT_MAX_CHARS:
                cleaned = condensed_projection._strip_trailing_intent_punct(
                    cleaned[: condensed_projection.SEGMENT_INTENT_MAX_CHARS]
                )
            want = cleaned or None
        assert got == want, f"mismatch for {s!r}: got={got!r}, want={want!r}"

    # 0-item, 1-item, and multi-item dedup (ASCII + non-ASCII casefold).
    assert condensed_projection._dedupe_normalized_intents([]) == ()
    assert condensed_projection._dedupe_normalized_intents(["Reading file"]) == ("Reading file",)
    assert condensed_projection._dedupe_normalized_intents(["   "]) == ()
    assert condensed_projection._dedupe_normalized_intents(
        ["Reading file", "reading file.", "Editing file"]
    ) == ("Reading file", "Editing file")
    assert condensed_projection._dedupe_normalized_intents(["Straße", "STRASSE"]) == ("Straße",)


def test_row_clip_wire_size_ascii_fast_path_parity() -> None:
    class _CustomMap(Mapping[str, Any]):
        def __init__(self, inner: dict[str, Any]) -> None:
            self._inner = inner

        def __getitem__(self, k: str) -> Any:
            return self._inner[k]

        def __iter__(self) -> Any:
            return iter(self._inner)

        def __len__(self) -> int:
            return len(self._inner)

    # Every single ASCII codepoint 0..127 plus non-ASCII & containers.
    for cp in range(0x100):
        s = f"pre{chr(cp)}post"
        assert row_clip.wire_size(s) == len(json.dumps(s, separators=(",", ":")))
    for sample in [
        "",
        "plain_ascii_id_12345",
        'quote"inside',
        r"backslash\inside",
        "control\x00\x08\x0a\x1f\x7f",
        "emoji 🚀 cyrillic привет",
        {"k": ["a", 'b"c', {"nested": 123, "flag": True, "none": None}]},
    ]:
        assert row_clip.wire_size(sample) == len(json.dumps(sample, separators=(",", ":")))
    # Verify custom Mapping still works in _string_leaves / _cut_strings.
    cm = _CustomMap({"a": "hello world", "b": ["abcdef"]})
    leaves: list[int] = []
    row_clip._string_leaves(cm, leaves)
    assert leaves == [11, 6]
    assert row_clip._cut_strings(cm, 4) == {"a": "hell", "b": ["abcd"]}


def test_pydantic_core_from_json_parity_and_fallbacks() -> None:
    # TranscriptEntry.from_json_bytes: valid, Unicode, lossy UTF-8, lone surrogate, NaN, malformed.
    cases = [
        (
            b'{"id":"e1","ts":1.5,"type":"message",'
            b'"payload":{"role":"user","content":[{"type":"text","text":"hello"}]}}'
        ),
        '{"id":"e2","ts":2.0,"type":"message","payload":{"text":"日本語 🚀"}}'.encode("utf-8"),
        b'{"id":"e3","ts":3.0,"type":"message","payload":{"text":"lossy\xff\xfebytes"}}',
        b'{"id":"e4","ts":4.0,"type":"message","payload":{"text":"lone\\ud800surrogate"}}',
        b'{"id":"e5","ts":5.0,"type":"message","payload":{"val":NaN}}',
        b"null",
        b"[1, 2, 3]",
        b"{not valid json",
    ]
    for raw in cases:
        got = TranscriptEntry.from_json_bytes(raw, warn_malformed=False)
        want = TranscriptEntry.from_json(
            raw.decode("utf-8", errors="replace"), warn_malformed=False
        )
        if want is None:
            assert got is None, raw
        else:
            assert got is not None
            assert (got.id, got.ts, got.type) == (want.id, want.ts, want.type)
            if raw != cases[4]:  # NaN != NaN
                assert got.payload == want.payload
            else:
                import math

                assert math.isnan(got.payload["val"])

    # index_read_model._unpacked: valid compressed, lone surrogate compressed, non-dict raises.
    valid_blob = zlib.compress(b'{"a":1,"b":"ok"}', 1)
    assert index_read_model._unpacked(valid_blob) == {"a": 1, "b": "ok"}
    surr_blob = zlib.compress(b'{"s":"\\ud800"}', 1)
    assert index_read_model._unpacked(surr_blob) == {"s": "\ud800"}
    assert index_read_model._unpacked('{"str":true}') == {"str": True}
    with pytest.raises(ValueError, match="invalid packed record"):
        index_read_model._unpacked(zlib.compress(b"[1,2,3]", 1))


def test_entry_wire_size_cache_invalidates_on_all_envelope_mutations() -> None:
    memo = open_frame.StripMemo()
    row: dict[str, Any] = {
        "id": "m-1",
        "ts": 100.0,
        "type": "message",
        "payload": {"role": "user", "content": [{"type": "text", "text": "hello"}]},
    }
    assert condensed_reader._entry_wire_size(row, memo) == row_clip.wire_size(row)
    # Cached hit still matches.
    assert condensed_reader._entry_wire_size(row, memo) == row_clip.wire_size(row)

    # Mutate journal_seq (added then updated).
    row["journal_seq"] = 42
    assert condensed_reader._entry_wire_size(row, memo) == row_clip.wire_size(row)
    row["journal_seq"] = 999999
    assert condensed_reader._entry_wire_size(row, memo) == row_clip.wire_size(row)

    # Mutate invocation_start.
    row["invocation_start"] = True
    assert condensed_reader._entry_wire_size(row, memo) == row_clip.wire_size(row)

    # Mutate id / ts / ts_source / extra key / payload replacement.
    row["id"] = "much-longer-entry-id-0123456789"
    assert condensed_reader._entry_wire_size(row, memo) == row_clip.wire_size(row)
    row["ts"] = 1700000123.456789
    assert condensed_reader._entry_wire_size(row, memo) == row_clip.wire_size(row)
    row["ts_source"] = "wall"
    assert condensed_reader._entry_wire_size(row, memo) == row_clip.wire_size(row)
    row["extra_field"] = "custom-extra"
    assert condensed_reader._entry_wire_size(row, memo) == row_clip.wire_size(row)
    row["payload"] = {"role": "user", "content": [{"type": "text", "text": "a" * 500}]}
    assert condensed_reader._entry_wire_size(row, memo) == row_clip.wire_size(row)

    # Wave 1 Finding #2 regressions: exact scalar type changes with equal Python
    # values (1 vs 1.0, True vs 1) and swapping a None-valued known key for an
    # unknown key at the same dict length must all invalidate the cache.
    typed_row: dict[str, Any] = {
        "id": "m-typed",
        "ts": 1,
        "type": "message",
        "invocation_start": True,
        "ts_source": None,
        "payload": {"role": "user", "content": [{"type": "text", "text": "ok"}]},
    }
    assert condensed_reader._entry_wire_size(typed_row, memo) == row_clip.wire_size(typed_row)
    typed_row["ts"] = 1.0
    assert condensed_reader._entry_wire_size(typed_row, memo) == row_clip.wire_size(typed_row)
    typed_row["invocation_start"] = 1
    assert condensed_reader._entry_wire_size(typed_row, memo) == row_clip.wire_size(typed_row)
    del typed_row["ts_source"]
    typed_row["extra_key_long"] = "hello"
    assert condensed_reader._entry_wire_size(typed_row, memo) == row_clip.wire_size(typed_row)


@pytest.mark.parametrize("tail_settled", [True, False])
def test_strict_deferred_tail_suffix_preserves_logical_offset_and_trimmed_hide_cross_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tail_settled: bool
) -> None:
    """Wave 1 Finding #1 regression: strict suffix splice under ``hide_cross_session=True``.

    Four runs (R0..R3) where R1 contains a large internal wake episode
    (``seg.internal is not None``, so ``_run_needs_hide_cross_reprojection``
    stays True even after hide-cross reprojection) and 50 narration/tool steps,
    while R2 + R3 occupy ~30 KiB. Under ``max_wire_bytes=45_000`` the deferred
    tail suffix keeps ``[R1_trimmed, R2]`` and drops R0:
    - ``older_rows_exist`` for R1 MUST remain ``True`` (never reprojected with
      ``older_rows_exist=False``).
    - Warm Calls 2 and 3 MUST hit ``_HIDE_CROSS_REPROJECT_CACHE`` (0 extra
      reprojections) and pread ONLY the trimmed suffix rows (never the full
      untrimmed R1).
    - Output MUST match forced-eager byte-for-byte on every call.
    """
    sid = f"p14-strict-suffix-hide-cross-{int(tail_settled)}"
    lines: list[bytes] = []
    # R0: ordinary settled run that will be dropped by the 45 KiB tail budget.
    lines.extend(_settled_turn(0, tool_pairs=1, payload_chars=200, base_ts=1_700_000_000.0))

    # R1: settled user turn with 50 narration/tool steps + 2 KiB answer + internal
    # wake episode (``seg.internal is not None`` stays True even after hide-cross
    # reprojection, triggering Step 2's cache lookup on warm opens).
    t = 1_700_010_000.0
    lines.append(
        _entry_line(
            "r1-u",
            t,
            "message",
            {
                "role": "user",
                "content": [{"type": "text", "text": "Open R1 before wake"}],
            },
        )
    )
    for step in range(80):
        cid = f"r1-call-{step}"
        t += 1.0
        lines.append(
            _entry_line(
                f"r1-narr-{step}",
                t,
                "message",
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Narration step {step}: " + ("N" * 400),
                        }
                    ],
                    "tool_calls": [
                        {
                            "id": cid,
                            "name": "bash",
                            "arguments": {"command": f"echo {step}", "i": f"Step {step}"},
                        }
                    ],
                },
            )
        )
        t += 1.0
        lines.append(
            _entry_line(
                f"r1-res-{step}",
                t,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": "bash",
                    "content": [{"type": "text", "text": f"out-{step}-" + ("x" * 120)}],
                },
            )
        )
    t += 1.0
    lines.append(
        _entry_line(
            "r1-ans",
            t,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "R1 final answer " + ("R" * 2_000)}],
            },
        )
    )
    t += 1.0
    lines.append(
        _entry_line(
            "r1-wake",
            t,
            "message",
            {
                "kind": "custom",
                "custom_type": "wake_prompt",
                "details": {"text": "Scheduled wake check", "wake_id": "w-1"},
            },
        )
    )
    t += 1.0
    lines.append(
        _entry_line(
            "r1-wake-ac",
            t,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "r1-wake-c",
                        "name": "bash",
                        "arguments": {"command": "echo wake", "i": "Checking wake"},
                    }
                ],
            },
        )
    )
    t += 1.0
    lines.append(
        _entry_line(
            "r1-wake-tr",
            t,
            "message",
            {
                "role": "tool",
                "tool_call_id": "r1-wake-c",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "wake ok"}],
            },
        )
    )
    t += 1.0
    lines.append(
        _entry_line(
            "r1-wake-ans",
            t,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Wake check complete"}],
            },
        )
    )
    t += 1.0
    lines.append(
        _entry_line(
            "r1-ca",
            t,
            "custom",
            {"custom_type": "completion_attention", "details": {"reason": "done"}},
        )
    )

    # R2: settled ~15 KiB run.
    lines.extend(_settled_turn(2, tool_pairs=1, payload_chars=15_000, base_ts=1_700_050_000.0))
    # R3: either settled ~15 KiB run (Pre-Step-2 splice) or unsettled ~15 KiB run (Step-1 splice).
    if tail_settled:
        lines.extend(_settled_turn(3, tool_pairs=1, payload_chars=15_000, base_ts=1_700_060_000.0))
    else:
        lines.extend(
            _unsettled_turn("r3-live", tool_pairs=5, payload_chars=2_400, base_ts=1_700_060_000.0)
        )

    sdir, _journal = _build_session(tmp_path, sid, lines)
    condensed_reader._HIDE_CROSS_REPROJECT_CACHE.clear()

    reproj_calls: list[tuple[tuple[int, int] | None, bool]] = []
    pread_counts: list[int] = []
    orig_reproj = condensed_reader._reproject_run_hide_cross
    orig_pread = condensed_reader._pread_entries_by_seq

    def _spy_reproj(*a: Any, **kw: Any) -> Any:
        reproj_calls.append((kw.get("seq_span"), bool(kw.get("older_rows_exist"))))
        return orig_reproj(*a, **kw)

    def _spy_pread(journal: Path, ranges: Any, **kw: Any) -> Any:
        if pread_counts:
            pread_counts[-1] += len(ranges)
        return orig_pread(journal, ranges, **kw)

    monkeypatch.setattr(condensed_reader, "_reproject_run_hide_cross", _spy_reproj)
    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _spy_pread)

    read_kw: dict[str, Any] = dict(
        limit_turns=12,
        session_id=sid,
        max_wire_bytes=45_000,
        display_mode="by-response",
        hide_cross_session=True,
        journal_order=True,
    )

    eager_want = _page_json(_read_eager(monkeypatch, sdir, **read_kw))
    # Reset cache/spies after computing eager reference so Call 1 is truly cold.
    condensed_reader._HIDE_CROSS_REPROJECT_CACHE.clear()
    reproj_calls.clear()
    pread_counts.clear()

    call_reprojs: list[list[tuple[tuple[int, int] | None, bool]]] = []
    for _call_idx in range(3):
        before_reproj = len(reproj_calls)
        pread_counts.append(0)
        got = condensed_reader.read_condensed_page(sdir, **read_kw)
        assert _page_json(got) == eager_want
        call_reprojs.append(reproj_calls[before_reproj:])

    # R1 must NEVER be reprojected with ``older_rows_exist=False``.
    assert all(older for _span, older in reproj_calls), reproj_calls
    # Call 1 populates the hide-cross cache; warm Calls 2 and 3 must NOT miss
    # the cache or trigger any additional reprojection.
    assert len(call_reprojs[0]) >= 1, call_reprojs
    assert call_reprojs[1] == [], f"Call 2 should hit hide-cross cache, got {call_reprojs[1]}"
    assert call_reprojs[2] == [], f"Call 3 should hit hide-cross cache, got {call_reprojs[2]}"
    # Warm Calls 2 and 3 must pread only the trimmed suffix (far below R1's 80+
    # visible narration rows and 165+ total rows).
    assert pread_counts[1] < 55, f"Call 2 pread too many rows (untrimmed?): {pread_counts}"
    assert pread_counts[2] < 55, f"Call 3 pread too many rows (untrimmed?): {pread_counts}"
    assert pread_counts[2] == pread_counts[1], pread_counts


def test_strip_entry_deferred_copy_and_already_visible_parity() -> None:
    """Silent custom rows drop with zero payload copy; standalone strip_entry unchanged."""
    silent_payload = {"custom_type": "file_provenance_native_v1", "files": ["a.py"]}
    silent_row = {"id": "c1", "ts": 1.0, "type": "custom", "payload": silent_payload}
    assert open_frame.strip_entry(silent_row) is None
    assert open_frame.strip_entry(silent_row, _already_visible=True) is None

    # Internal notice still dropped by standalone strip_entry (default _already_visible=False).
    notice_row = {
        "id": "n1",
        "ts": 1.0,
        "type": "custom",
        "payload": {"custom_type": "fork_boundary", "text": "internal"},
    }
    assert harness_rows.is_visible_transcript_row(notice_row) is False
    assert open_frame.strip_entry(notice_row) is None
