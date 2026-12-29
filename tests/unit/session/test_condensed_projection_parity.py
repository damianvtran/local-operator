"""Cross-surface parity tests for `local_operator.session.condensed_projection`.

Replays 100% of:
1. `local_operator/mobile/web/src/lib/condense.parity.json` (all cases × all 5
   permutations, INCLUDING `Z`/`R` quiet `no_reply` cases, plus the latch
   sequence) — 0 skips, 0 mismatches.
2. `local_operator/mobile/web/src/lib/quiet-groups.parity.json` (all cases,
   INCLUDING monitor-only and job-only `custom` rows, plus `clauseFacts`) —
   0 skips, 0 mismatches.
3. Positive-collapse fail-safe, legacy inline-base64 media pinning, leading
   empty tool-call-only assistant span inclusion, `by-turn` vs `by-response`,
   and `hide_cross_session` invariants.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.session.condensed_projection import (
    FOLD_MIN_ACTIONS,
    SEGMENT_INTENT_MAX_CHARS,
    SEGMENT_MAX_INTENTS,
    CondensedRunSummary,
    CondensedSegmentSummary,
    CondenseRecord,
    HubReceipt,
    PeerSender,
    RawRunRow,
    SegmentSpan,
    build_rows,
    collapse_plan,
    durable_record_from_entry,
    fold_runs,
    internal_episode_boundary,
    internal_episode_pins,
    is_trace_foldable,
    latch_folded_runs,
    normalize_intent,
    owns_material_artifact,
    project_run,
    quiet_group_clause_facts,
    quiet_group_of_segment,
    quiet_groups_of,
    stays_visible_while_collapsed,
    tool_op,
    visible_records,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MOBILE_LIB = REPO_ROOT / "local_operator" / "mobile" / "web" / "src" / "lib"
CONDENSE_FIXTURE = json.loads((MOBILE_LIB / "condense.parity.json").read_text(encoding="utf-8"))
QUIET_GROUPS_FIXTURE = json.loads(
    (MOBILE_LIB / "quiet-groups.parity.json").read_text(encoding="utf-8")
)

_TS = 1_000_000


def _fold_tool(
    rec_id: str,
    idx: int,
    tool_name: str,
    *,
    is_error: bool = False,
    duration_s: float | None = None,
    op: str = "",
    phase: str = "done",
) -> CondenseRecord:
    return CondenseRecord(
        kind="tool",
        id=rec_id,
        ts=float(_TS + idx),
        tool_name=tool_name,
        tool_op=op,
        phase=phase,
        is_error=is_error,
        duration_s=duration_s,
    )


def _custom(rec_id: str, idx: int, custom_type: str, level: str = "info") -> CondenseRecord:
    return CondenseRecord(
        kind="custom",
        id=rec_id,
        ts=float(_TS + idx),
        text="t",
        custom_type=custom_type,
        level=level,
    )


def _token_record(token: str, rec_id: str, idx: int) -> CondenseRecord:
    """Exact Python mirror of desktop `scripts/fixtures/record-tokens.mjs`."""
    ts = float(_TS + idx)
    if token == "U":
        return CondenseRecord(kind="user", id=rec_id, ts=ts, text="hi")
    if token == "T":
        return _fold_tool(rec_id, idx, "bash")
    if token == "N":
        return CondenseRecord(
            kind="assistant", id=rec_id, ts=ts, text="text", streaming=False, calls_tools=True
        )
    if token == "F":
        return CondenseRecord(kind="assistant", id=rec_id, ts=ts, text="text", streaming=False)
    if token == "A":
        return CondenseRecord(
            kind="assistant", id=rec_id, ts=ts, text="text", streaming=False, stop_reason="stop"
        )
    if token == "L":
        return CondenseRecord(
            kind="assistant",
            id=rec_id,
            ts=ts,
            text="text",
            streaming=False,
            stop_reason="toolUse",
            calls_tools=True,
        )
    if token == "S":
        return CondenseRecord(kind="assistant", id=rec_id, ts=ts, text="text", streaming=True)
    if token == "E":
        return CondenseRecord(
            kind="assistant", id=rec_id, ts=ts, text="", streaming=False, calls_tools=True
        )
    if token == "W":
        return CondenseRecord(kind="wake", id=rec_id, ts=ts, text="wake")
    if token == "P":
        return CondenseRecord(kind="peer", id=rec_id, ts=ts, body="peer", sender=PeerSender())
    if token == "J":
        return _custom(rec_id, idx, "job_result")
    if token == "H":
        return _custom(rec_id, idx, "hub_message")
    if token == "Bi":
        return _custom(rec_id, idx, "team_bridge_message")
    if token == "X":
        return _custom(rec_id, idx, "monitor_prompt")
    if token == "Q":
        return _custom(rec_id, idx, "session_mcp_unavailable")
    if token == "I":
        return _custom(rec_id, idx, "session_incident", "error")
    if token == "Z":
        return _fold_tool(rec_id, idx, "no_reply", phase="done")
    if token == "R":
        return _fold_tool(rec_id, idx, "no_reply", phase="running")
    if token == "M":
        return CondenseRecord(
            kind="notice",
            id=rec_id,
            ts=ts,
            text="Stopped with an error",
            level="error",
            complete=True,
        )
    if token == "K":
        return CondenseRecord(
            kind="notice", id=rec_id, ts=ts, text="Completed", level="info", complete=True
        )
    if token == "O":
        return CondenseRecord(
            kind="notice", id=rec_id, ts=ts, text="n", level="info", complete=False
        )
    if token == "C":
        return CondenseRecord(kind="compaction", id=rec_id, ts=ts, text="Context")
    if token == "Rd":
        return _fold_tool(rec_id, idx, "read")
    if token == "Wr":
        return _fold_tool(rec_id, idx, "write")
    if token == "Sr":
        return _fold_tool(rec_id, idx, "web_fetch")
    if token == "Wb":
        return _fold_tool(rec_id, idx, "web_search")
    if token == "Mc":
        return _fold_tool(rec_id, idx, "mcp__datadog_search_datadog_metrics")
    if token == "Ag":
        return _fold_tool(rec_id, idx, "task")
    if token == "Py":
        return _fold_tool(rec_id, idx, "eval")
    if token == "Ak":
        return _fold_tool(rec_id, idx, "agent")
    if token == "Td":
        return _fold_tool(rec_id, idx, "todo")
    if token == "Fa":
        return _fold_tool(rec_id, idx, "bash", is_error=True)
    if token == "Du":
        return _fold_tool(rec_id, idx, "bash", duration_s=7.0)
    if token == "Bp":
        return _fold_tool(
            rec_id,
            idx,
            "bridge",
            op=tool_op({"op": "channel_post", "channel_id": "bcv_1", "body": "b"}),
        )
    if token == "Ba":
        return _fold_tool(
            rec_id,
            idx,
            "bridge",
            op=tool_op({"op": "channel_history", "channel_id": "bcv_1"}),
        )
    raise KeyError(f"Unknown parity token: {token!r}")


def _seq(spec: str) -> list[CondenseRecord]:
    tokens = spec.strip().split()
    return [_token_record(tok, f"{tok}{idx}", idx) for idx, tok in enumerate(tokens)]


def _parse_options(option_token: str) -> tuple[str, bool, bool]:
    parts = option_token.split("|")
    mode = parts[0]
    flags = set(parts[1:])
    return mode, ("live" in flags), ("older" in flags)


def _label_token(label_kind: dict[str, str] | None) -> str | None:
    if label_kind is None:
        return None
    if label_kind["kind"] == "group":
        return f"group:{label_kind['family']}"
    return label_kind["kind"]


def _norm_duration(val: float | None) -> int | float | None:
    if val is None:
        return None
    return int(val) if float(val).is_integer() else val


def _decide(records: list[CondenseRecord], option_token: str) -> dict[str, Any]:
    mode, live, older = _parse_options(option_token)
    rows = build_rows(records)
    groups = fold_runs(rows, live_turn=False, latched_fold_ids=set())
    plan = collapse_plan(
        rows,
        live=live,
        mode="by-response" if mode == "by-response" else "by-turn",
        older_rows_exist=older,
    )
    hidden = {
        row.record.id
        for run in plan.runs
        for seg in run.segments
        if seg.collapsed
        for row in seg.rows
    }
    return {
        "visibleIds": [r.record.id for r in rows if r.record.id not in hidden],
        "groups": [
            {
                "id": g.id,
                "rowIds": [r.record.id for r in g.rows],
                "countUnits": [{"key": u.key, "count": u.count} for u in g.count_units],
                "failedCount": g.failed_count,
                "live": g.live,
            }
            for g in groups
            if g.kind == "run"
        ],
        "runs": [
            {
                "key": run.key,
                "answerId": run.answer_id,
                "collapses": run.collapses,
                "recordIds": list(run.record_ids),
                "facts": {
                    "actions": run.facts.actions,
                    "partial": run.facts.partial,
                    "durationS": _norm_duration(run.facts.duration_s),
                    "failed": run.facts.failed,
                    "firstFailedId": run.facts.first_failed_id,
                    "countUnits": [{"key": u.key, "count": u.count} for u in run.facts.count_units],
                },
                "segments": [
                    {
                        "key": seg.key,
                        "rowIds": [r.record.id for r in seg.rows],
                        "labelKind": _label_token(seg.label_kind),
                        "collapsed": seg.collapsed,
                        "completed": seg.completed,
                        "afterAnswer": seg.after_answer,
                        "group": seg.facts.group.family if seg.facts.group is not None else None,
                        "groupCount": (
                            seg.facts.group.count if seg.facts.group is not None else None
                        ),
                        "facts": {
                            "actions": seg.facts.actions,
                            "partial": seg.facts.partial,
                            "durationS": _norm_duration(seg.facts.duration_s),
                            "failed": seg.facts.failed,
                            "countUnits": [
                                {"key": u.key, "count": u.count} for u in seg.facts.count_units
                            ],
                        },
                    }
                    for seg in run.segments
                ],
            }
            for run in plan.runs
        ],
    }


def test_condense_parity_all_cases_zero_skips() -> None:
    """Assert 0 mismatches across 100% of condense.parity.json (every case & permutation)."""
    assert FOLD_MIN_ACTIONS == 3
    cases = CONDENSE_FIXTURE["cases"]
    assert len(cases) >= 600  # 120 property cases * 5 permutations + curated cases
    mismatches: list[str] = []
    for case in cases:
        actual = _decide(_seq(case["tokens"]), case["options"])
        if actual != case["expected"]:
            mismatches.append(
                f"{case['tokens']} [{case['options']}]:\n"
                f"  actual:   {json.dumps(actual, sort_keys=True)}\n"
                f"  expected: {json.dumps(case['expected'], sort_keys=True)}"
            )
            if len(mismatches) >= 5:
                break
    assert not mismatches, "Condense parity mismatches:\n" + "\n".join(mismatches)


def test_display_modes_share_the_same_settled_plan() -> None:
    """Keep the single-plan optimization honest if the visibility rules change."""
    cases = {case["tokens"] for case in CONDENSE_FIXTURE["cases"]}
    for tokens in sorted(cases):
        rows = build_rows(_seq(tokens))
        for older in (False, True):
            by_turn = collapse_plan(rows, mode="by-turn", older_rows_exist=older)
            by_response = collapse_plan(rows, mode="by-response", older_rows_exist=older)
            assert by_turn == by_response, (tokens, older)


def test_condense_parity_latch_sequence() -> None:
    """Assert exact match with the fixture's multi-pass live fold latch."""
    latched: set[str] = set()
    for step in CONDENSE_FIXTURE["latch"]["passes"]:
        rows = build_rows(_seq(step["tokens"]))
        groups = fold_runs(rows, live_turn=True, latched_fold_ids=latched)
        folded_ids = [g.id for g in groups if g.kind == "run"]
        assert folded_ids == step["foldedIds"]
        held = {r.record.id for r in rows}
        latched = latch_folded_runs(latched, held, groups)
        assert sorted(latched) == sorted(step["latched"])


def _quiet_group_record_from_fixture(row: dict[str, Any]) -> CondenseRecord:
    kind = row["kind"]
    rec_id = row["id"]
    ts = float(row.get("ts", 0))
    if kind == "peer":
        raw_s = row.get("sender") or {}
        sender = PeerSender(
            pid=str(raw_s.get("pid", "")),
            conversation_name=str(raw_s.get("conversationName", "")),
            cwd=str(raw_s.get("cwd", "")),
            session_id=str(raw_s.get("sessionId", "")),
            model_label=str(raw_s.get("modelLabel", "")),
        )
        return CondenseRecord(
            kind="peer", id=rec_id, ts=ts, body=row.get("body", ""), sender=sender
        )
    if kind == "wake":
        return CondenseRecord(kind="wake", id=rec_id, ts=ts, text=row.get("text", "wake"))
    if kind == "tool":
        return CondenseRecord(
            kind="tool",
            id=rec_id,
            ts=ts,
            tool_name=row.get("toolName", ""),
            phase=row.get("phase", "done"),
            is_error=bool(row.get("isError", False)),
            duration_s=row.get("durationS"),
        )
    if kind == "user":
        return CondenseRecord(kind="user", id=rec_id, ts=ts, text=row.get("text", "hi"))
    if kind == "assistant":
        return CondenseRecord(kind="assistant", id=rec_id, ts=ts, text=row.get("text", ""))
    if kind == "notice":
        return CondenseRecord(
            kind="notice",
            id=rec_id,
            ts=ts,
            text=row.get("text", ""),
            level=row.get("level", "info"),
            complete=bool(row.get("complete", False)),
        )
    if kind == "compaction":
        return CondenseRecord(kind="compaction", id=rec_id, ts=ts, text=row.get("text", "Context"))
    if kind == "custom":
        raw_rcpt = row.get("receipt")
        receipt = None
        if isinstance(raw_rcpt, dict):
            receipt = HubReceipt(
                direction=str(raw_rcpt.get("direction", "")),
                expects_reply=raw_rcpt.get("expectsReply"),
                steer=raw_rcpt.get("steer"),
            )
        return CondenseRecord(
            kind="custom",
            id=rec_id,
            ts=ts,
            text=row.get("text", ""),
            custom_type=row.get("customType", ""),
            level=row.get("level", "info"),
            receipt=receipt,
        )
    raise KeyError(f"Unsupported quiet-groups fixture kind: {kind!r}")


def _strip_clause_facts(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_clause_facts(v) for v in value]
    if isinstance(value, dict):
        return {k: _strip_clause_facts(v) for k, v in value.items() if k != "clauseFacts"}
    return value


@pytest.mark.parametrize(
    "case",
    QUIET_GROUPS_FIXTURE["cases"],
    ids=[c["name"] for c in QUIET_GROUPS_FIXTURE["cases"]],
)
def test_quiet_groups_parity_all_cases_zero_skips(case: dict[str, Any]) -> None:
    """Assert 0 mismatches across 100% of quiet-groups.parity.json (incl. monitor/job)."""
    records = [_quiet_group_record_from_fixture(r) for r in case["rows"]]
    if "span" in case:
        span_from, span_to = case["span"]
        actual = quiet_group_of_segment(
            records,
            SegmentSpan(span_from, span_to),
            span_head_loaded=case.get("spanHeadLoaded", True),
            open_tail=case.get("open"),
        )
        actual_json = actual.to_parity_dict() if actual is not None else None
        actual_groups = [actual] if actual is not None else []
        want_clauses = [] if case["expected"] is None else [case["expected"]["clauseFacts"]]
    else:
        actual_groups = quiet_groups_of(records)
        actual_json = [g.to_parity_dict() for g in actual_groups]
        want_clauses = [g["clauseFacts"] for g in case["expected"]]

    assert actual_json == _strip_clause_facts(case["expected"])
    partial = case.get("spanHeadLoaded") is False
    got_clauses = [quiet_group_clause_facts(g, partial=partial) for g in actual_groups]
    assert got_clauses == want_clauses


def test_project_run_positive_collapse_failsafe_and_empty_assistant_span() -> None:
    """Verify:
    1. Leading empty tool-call-only assistant row is included in `[span_start_id..span_end_id]`
       while `first_id` remains the first painting row (`tool:c1`).
    2. Unknown future entry types stay visible verbatim (never collapsed).
    3. Legacy non-attachment inline base64 media rows stay visible verbatim.
    4. Active/unsettled tail runs remain completely raw.
    """
    entries = [
        {
            "id": "u1",
            "ts": 1000.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"text": "do work"}]},
        },
        {
            "id": "a_call",
            "ts": 1001.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c1", "name": "bash", "arguments": {"command": "ls"}}],
                "stop_reason": "toolUse",
            },
        },
        {
            "id": "t1",
            "ts": 1002.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c1",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 2.5},
            },
        },
        {
            "id": "unk1",
            "ts": 1003.0,
            "type": "future_widget_v99",
            "payload": {"foo": "bar"},
        },
        {
            "id": "t_inline",
            "ts": 1004.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c2",
                "tool_name": "read",
                "content": [{"data": "iVBORw0KGgo=", "mime_type": "image/png"}],
            },
        },
        {
            "id": "a_final",
            "ts": 1005.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "All done!"}],
                "stop_reason": "stop",
            },
        },
    ]

    raw_rows: list[RawRunRow] = []
    for seq, entry in enumerate(entries):
        rec = durable_record_from_entry(entry, seq=seq)
        declared: tuple[str, ...] = ()
        if entry["type"] == "message" and entry["payload"].get("role") == "assistant":
            declared = tuple(
                str(tc.get("id") or "")
                for tc in (entry["payload"].get("tool_calls") or ())
                if isinstance(tc, dict) and tc.get("id")
            )
        raw_rows.append(
            RawRunRow(
                seq=seq,
                entry_id=entry["id"],
                ts_s=entry["ts"],
                record=rec,
                declared_call_ids=declared,
            )
        )

    summary = project_run(raw_rows, settled=True)
    assert summary is not None
    # u1 (0), unk1 (3), t_inline (4), a_final (5) must all stay visible
    assert set(summary.visible_seqs_by_turn) == {0, 3, 4, 5}
    assert len(summary.segments_by_turn) == 1
    seg = summary.segments_by_turn[0]
    # `first_id` is the painting tool row (`tool:c1`), while `span_start_id` includes `a_call`!
    assert seg.first_id == "tool:c1"
    assert seg.span_start_id == "a_call"
    assert seg.span_end_id == "t1"
    assert seg.first_seq == 1
    assert seg.last_seq == 2
    assert seg.row_count == 2
    assert seg.paintable_count == 1
    assert seg.action_count == 1
    assert seg.worked_seconds == 2.5

    # Active / unsettled tail run stays completely raw (zero collapsed segments)
    unsettled = project_run(raw_rows, settled=False, is_tail_run=True)
    assert unsettled is not None
    assert unsettled.settled is False
    assert unsettled.segments_by_turn == ()
    assert set(unsettled.visible_seqs_by_turn) == {0, 1, 2, 3, 4, 5}


def test_project_run_by_turn_vs_by_response_and_hide_cross_session() -> None:
    """Verify shared narration visibility and `all_cross_session` tracking."""
    from unittest.mock import patch

    entries = [
        {
            "id": "u1",
            "ts": 100.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"text": "check"}]},
        },
        {
            "id": "a_narr",
            "ts": 101.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "Checking files..."}],
                "tool_calls": [{"id": "c1", "name": "send", "arguments": {}}],
                "stop_reason": "toolUse",
            },
        },
        {
            "id": "t_send",
            "ts": 102.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c1",
                "tool_name": "send",
                "content": [{"text": "sent"}],
                "provider_payload": {"duration_s": 1.25},
            },
        },
        {
            "id": "a_done",
            "ts": 103.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "Done"}],
                "stop_reason": "stop",
            },
        },
    ]
    raw_rows = [
        RawRunRow(
            seq=i,
            entry_id=e["id"],
            ts_s=e["ts"],
            record=durable_record_from_entry(e, seq=i),
        )
        for i, e in enumerate(entries)
    ]
    # Count the real work, not elapsed time: this is paid for every turn in
    # a cold page and again for every turn in a background index scan.
    with patch(
        "local_operator.session.condensed_projection.collapse_plan", wraps=collapse_plan
    ) as plan:
        summary = project_run(raw_rows, settled=True)
    assert plan.call_count == 1
    assert summary is not None
    # Paintable between-call assistant narration stays visible in both by-turn
    # and by-response modes, splitting tool groups around it rather than being
    # swallowed, so only `t_send` collapses and IS all_cross_session in both.
    assert summary.has_narration_rows is False
    assert summary.narration_seqs == ()
    assert len(summary.segments_by_turn) == 1
    seg_turn = summary.segments_by_turn[0]
    assert seg_turn.has_narration_rows is False
    assert seg_turn.all_cross_session is True
    assert seg_turn.cross_session_action_count == 1
    assert seg_turn.cross_session_worked_seconds == 1.25
    assert summary.segments_by_response is None

    # Already published runs may have a distinct response override. A reader
    # must not normalize these away just because new plans share visibility.
    legacy = summary.to_payload()
    legacy.update(has_narration_rows=True, narration_seqs=[1], visible_seqs_by_turn=[0, 3])
    legacy["segments_by_response"] = [seg_turn.to_dict()]
    legacy["segments_by_turn"][0].update(
        has_narration_rows=True, span_start_id="a_narr", first_seq=1, row_count=2
    )
    restored = CondensedRunSummary.from_payload(legacy)
    assert restored is not None and restored.to_payload() == legacy

    # Cross-session filter helper drops peer + send
    recs = [r.record for r in raw_rows if r.record is not None]
    assert [r.id for r in visible_records(recs, True)] == ["u1", "a_narr", "a_done"]


def test_all_cross_session_excludes_quiet_close_no_reply() -> None:
    """B3(a): pure cross-session quiet turn sets ``all_cross_session`` despite ``no_reply``."""
    entries = [
        {
            "id": "p1",
            "ts": 100.0,
            "type": "message",
            "payload": {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {
                    "body": "ping from peer",
                    "sender": {"conversation_name": "PeerA"},
                },
            },
        },
        {
            "id": "a_send",
            "ts": 101.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c_send", "name": "send", "arguments": {}}],
                "stop_reason": "toolUse",
            },
        },
        {
            "id": "t_send",
            "ts": 102.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_send",
                "tool_name": "send",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 0.6},
            },
        },
        {
            "id": "a_nr",
            "ts": 103.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c_nr", "name": "no_reply", "arguments": {}}],
                "stop_reason": "toolUse",
            },
        },
        {
            "id": "t_nr",
            "ts": 104.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_nr",
                "tool_name": "no_reply",
                "content": [{"text": ""}],
            },
        },
    ]
    raw_rows = [
        RawRunRow(
            seq=i,
            entry_id=e["id"],
            ts_s=e["ts"],
            record=durable_record_from_entry(e, seq=i),
            declared_call_ids=(
                tuple(tc["id"] for tc in e["payload"].get("tool_calls", []))
                if e["payload"].get("role") == "assistant"
                else ()
            ),
        )
        for i, e in enumerate(entries)
    ]
    summary = project_run(raw_rows, settled=True)
    assert summary is not None
    assert len(summary.segments_by_turn) == 1
    seg = summary.segments_by_turn[0]
    assert seg.closes_quietly is True
    assert seg.all_cross_session is True
    assert seg.has_cross_session is True
    assert seg.cross_session_action_count == 1
    assert seg.cross_session_worked_seconds == pytest.approx(0.6)


def test_project_run_preserves_unclamped_sub_second_worked_seconds() -> None:
    """B5: multi-segment run with 0.4s + 2.7s emits unclamped worked_seconds summing to 3.1s."""
    entries = [
        {
            "id": "u1",
            "ts": 100.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"text": "two steps"}]},
        },
        {
            "id": "t_fast",
            "ts": 101.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c1",
                "tool_name": "read",
                "content": [{"text": "a"}],
                "provider_payload": {"duration_s": 0.4},
            },
        },
        {
            "id": "a_mid",
            "ts": 102.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "Mid narration"}],
                "tool_calls": [{"id": "c2", "name": "bash", "arguments": {}}],
                "stop_reason": "toolUse",
            },
        },
        {
            "id": "t_slow",
            "ts": 103.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c2",
                "tool_name": "bash",
                "content": [{"text": "b"}],
                "provider_payload": {"duration_s": 2.7},
            },
        },
        {
            "id": "a_done",
            "ts": 104.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "Done"}],
                "stop_reason": "stop",
            },
        },
    ]
    raw_rows = [
        RawRunRow(
            seq=i,
            entry_id=e["id"],
            ts_s=e["ts"],
            record=durable_record_from_entry(e, seq=i),
        )
        for i, e in enumerate(entries)
    ]
    summary = project_run(raw_rows, settled=True)
    assert summary is not None
    # `a_mid` stays visible in both modes, splitting `t_fast` and `t_slow` into
    # two segments in `segments_by_turn` (making `segments_by_response` identical).
    assert summary.segments_by_response is None
    assert len(summary.segments_by_turn) == 2
    s0, s1 = summary.segments_by_turn
    assert s0.worked_seconds == pytest.approx(0.4)
    assert s1.worked_seconds == pytest.approx(2.7)
    assert (s0.worked_seconds or 0.0) + (s1.worked_seconds or 0.0) == pytest.approx(3.1)


def test_owns_detached_music_job_requires_progress_details_discriminator() -> None:
    """M1: align detached music job pinning with UI ``progressDetailsFrom`` discriminator keys."""
    no_disc = durable_record_from_entry(
        {
            "id": "m0",
            "ts": 100.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "mc0",
                "tool_name": "generate_music",
                "content": [{"text": "started"}],
                "provider_payload": {"details": {"material": "music", "job_id": "job-plain"}},
            },
        },
        seq=1,
    )
    assert no_disc is not None
    assert no_disc.is_music_job is False

    with_stage = durable_record_from_entry(
        {
            "id": "m1",
            "ts": 101.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "mc1",
                "tool_name": "generate_music",
                "content": [{"text": "queued"}],
                "provider_payload": {
                    "details": {"material": "music", "job_id": "job-stage", "stage": "queued"}
                },
            },
        },
        seq=2,
    )
    assert with_stage is not None
    assert with_stage.is_music_job is True

    with_total_item = durable_record_from_entry(
        {
            "id": "m2",
            "ts": 102.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "mc2",
                "tool_name": "modify_music",
                "content": [{"text": "running"}],
                "provider_payload": {
                    "details": {
                        "material": "music",
                        "job_id": "job-batch",
                        "total": 2,
                        "item": 1,
                    }
                },
            },
        },
        seq=3,
    )
    assert with_total_item is not None
    assert with_total_item.is_music_job is True


def test_segment_internal_origin_and_receipt_context_flags_when_internal_is_none() -> None:
    """B2-residual: emit internal-origin and receipt-context flags even when internal is None."""
    from local_operator.session.condensed_projection import CondensedSegmentSummary

    # 1. Single-receipt peer turn (no prior answer): peer -> bash -> send -> gen_image -> no_reply
    peer_img_entries = [
        {
            "id": "p0",
            "ts": 100.0,
            "type": "message",
            "payload": {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "make an image", "sender": {"conversation_name": "PeerA"}},
            },
        },
        {
            "id": "t_bash",
            "ts": 101.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_bash",
                "tool_name": "bash",
                "content": [{"text": "prep"}],
                "provider_payload": {"duration_s": 0.7},
            },
        },
        {
            "id": "t_send",
            "ts": 102.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_send",
                "tool_name": "send",
                "content": [{"text": "ack"}],
                "provider_payload": {"duration_s": 0.4},
            },
        },
        {
            "id": "t_img",
            "ts": 103.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_img",
                "tool_name": "generate_image",
                "content": [{"text": "generated"}],
                "provider_payload": {"duration_s": 2.0},
            },
        },
        {
            "id": "t_nr",
            "ts": 104.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_nr",
                "tool_name": "no_reply",
                "content": [{"text": ""}],
            },
        },
    ]
    raw_peer_img = [
        RawRunRow(
            seq=i,
            entry_id=e["id"],
            ts_s=e["ts"],
            record=durable_record_from_entry(e, seq=i),
        )
        for i, e in enumerate(peer_img_entries)
    ]
    summary1 = project_run(raw_peer_img, settled=True)
    assert summary1 is not None
    # generate_image (seq 3) stays pinned visible
    assert 3 in summary1.visible_seqs_by_turn
    assert len(summary1.segments_by_turn) == 2
    seg_lead, seg_tail = summary1.segments_by_turn
    assert seg_lead.internal is None
    assert seg_lead.has_internal_origin is True
    assert seg_lead.exits_receipt_context is True
    assert seg_tail.has_internal_origin is False
    assert seg_tail.exits_receipt_context is False

    # Backwards-compat deserialization when older SQLite companions omit the new keys
    legacy_dict = seg_lead.to_dict()
    legacy_dict.pop("has_internal_origin")
    legacy_dict.pop("exits_receipt_context")
    restored_legacy = CondensedSegmentSummary.from_dict(legacy_dict)
    assert restored_legacy.has_internal_origin is False
    assert restored_legacy.exits_receipt_context is False
    restored_full = CondensedSegmentSummary.from_dict(seg_lead.to_dict())
    assert restored_full.has_internal_origin is True
    assert restored_full.exits_receipt_context is True

    # 2. Chained peer episode after no_reply: no_reply -> peer -> bash -> failed bash -> answer
    chained_entries = [
        {
            "id": "t_nr0",
            "ts": 200.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_nr0",
                "tool_name": "no_reply",
                "content": [{"text": ""}],
            },
        },
        {
            "id": "p1",
            "ts": 201.0,
            "type": "message",
            "payload": {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "follow-up", "sender": {"conversation_name": "PeerB"}},
            },
        },
        {
            "id": "t_ok",
            "ts": 202.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_ok",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 0.8},
            },
        },
        {
            "id": "t_fail",
            "ts": 203.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_fail",
                "tool_name": "bash",
                "is_error": True,
                "content": [{"text": "boom"}],
                "provider_payload": {"duration_s": 0.5},
            },
        },
        {
            "id": "a_done",
            "ts": 204.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "handled error"}],
                "stop_reason": "stop",
            },
        },
    ]
    raw_chained = [
        RawRunRow(
            seq=i,
            entry_id=e["id"],
            ts_s=e["ts"],
            record=durable_record_from_entry(e, seq=i),
        )
        for i, e in enumerate(chained_entries)
    ]
    summary2 = project_run(raw_chained, settled=True)
    assert summary2 is not None
    # Failed bash (seq 3) rolls up cleanly inside the tool group instead of splitting it;
    # only the settled answer (seq 4) stays pinned visible.
    assert 3 not in summary2.visible_seqs_by_turn
    assert 4 in summary2.visible_seqs_by_turn
    assert len(summary2.segments_by_turn) == 1
    seg_chain = summary2.segments_by_turn[0]
    assert seg_chain.action_count == 2
    assert seg_chain.failed_count == 1
    assert seg_chain.internal is None
    assert seg_chain.has_internal_origin is True
    assert seg_chain.exits_receipt_context is True


def test_normalize_intent_and_segment_intent_extraction_bounds_and_compat() -> None:
    """Intent normalization, dedupe, bounds, cross-session split, and legacy dict compat."""
    # 1. Pure normalization matching Desktop's normalizeIntent.
    assert normalize_intent("  Checking\tbuild\nstatus...  ") == "Checking build status"
    assert normalize_intent("Inspecting routes : … . ") == "Inspecting routes"
    assert normalize_intent("Checking foo.bar:8080.") == "Checking foo.bar:8080"
    assert normalize_intent("\x1b[32mReading logs\x1b[0m…") == "Reading logs"
    assert normalize_intent("   ... : …  ") is None
    assert normalize_intent("") is None
    assert normalize_intent(None) is None
    assert normalize_intent(42) is None
    assert normalize_intent({"i": "nested"}) is None

    # Max 120 chars, stripping any trailing whitespace/punctuation exposed by truncation.
    long_text = "x" * 150
    assert normalize_intent(long_text) == "x" * SEGMENT_INTENT_MAX_CHARS
    boundary_space = ("a" * 119) + " extra words"
    assert normalize_intent(boundary_space) == "a" * 119
    boundary_punct = ("b" * 119) + ".extra"
    assert normalize_intent(boundary_punct) == "b" * 119

    # 2. durable_record_from_entry: call_intents wins over direct payload["intent"],
    # and details.args["i"] is NEVER mistaken for an injected intent.
    tool_with_direct = {
        "id": "t_direct",
        "ts": 10.0,
        "type": "message",
        "payload": {
            "role": "tool",
            "tool_call_id": "c_direct",
            "tool_name": "bash",
            "intent": "Direct tool intent:",
            "content": [{"text": "ok"}],
            "provider_payload": {"duration_s": 0.4, "details": {"args": {"i": "foreign_arg"}}},
        },
    }
    rec_override = durable_record_from_entry(
        tool_with_direct, seq=1, call_intents={"c_direct": "Assistant intent..."}
    )
    assert rec_override is not None and rec_override.intent == "Assistant intent..."

    rec_direct = durable_record_from_entry(tool_with_direct, seq=1)
    assert rec_direct is not None and rec_direct.intent == "Direct tool intent:"

    tool_with_foreign_i_only = {
        "id": "t_foreign",
        "ts": 11.0,
        "type": "message",
        "payload": {
            "role": "tool",
            "tool_call_id": "c_foreign",
            "tool_name": "custom_math",
            "content": [{"text": "ok"}],
            "provider_payload": {"duration_s": 0.2, "details": {"args": {"i": "not-an-intent"}}},
        },
    }
    rec_foreign = durable_record_from_entry(tool_with_foreign_i_only, seq=2)
    assert rec_foreign is not None and rec_foreign.intent is None

    # 3. project_run collects case-insensitively deduplicated intents in chronological order,
    # capped at 8, skipping quiet no_reply tools, and splits non_cross_session_intents.
    raw_intents_in = [
        ("send", "Messaging peer session..."),
        ("bash", "  Reading   config.py:  "),
        ("read", "reading config.py"),  # case-insensitive duplicate
        ("bash", "Step 2…"),
        ("bash", "Step 3"),
        ("bash", "Step 4"),
        ("bash", "Step 5"),
        ("bash", "Step 6"),
        ("bash", "Step 7"),
        ("bash", "Step 8"),
        ("bash", "Step 9"),  # exceeds SEGMENT_MAX_INTENTS=8 in both full and non-cross lists
        ("no_reply", "Should never appear"),
    ]
    entries: list[dict[str, Any]] = [
        {
            "id": "u0",
            "ts": 100.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "go"}]},
        }
    ]
    call_intents: dict[str, str] = {}
    for idx, (tname, intent_val) in enumerate(raw_intents_in):
        cid = f"c-{idx}"
        call_intents[cid] = intent_val
        entries.append(
            {
                "id": f"ac-{idx}",
                "ts": 101.0 + idx * 2,
                "type": "message",
                "payload": {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": cid, "name": tname, "arguments": {"i": intent_val}}],
                },
            }
        )
        entries.append(
            {
                "id": f"tr-{idx}",
                "ts": 102.0 + idx * 2,
                "type": "message",
                "payload": {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": tname,
                    "content": [{"text": "ok"}],
                    "provider_payload": {"duration_s": 0.5},
                },
            }
        )
    entries.append(
        {
            "id": "ans0",
            "ts": 200.0,
            "type": "message",
            "payload": {"role": "assistant", "content": [{"text": "done"}], "stop_reason": "stop"},
        }
    )

    raw_rows = [
        RawRunRow(
            seq=i,
            entry_id=e["id"],
            ts_s=e["ts"],
            record=durable_record_from_entry(e, seq=i, call_intents=call_intents),
            declared_call_ids=(
                tuple(tc["id"] for tc in e["payload"].get("tool_calls", []))
                if e["payload"].get("role") == "assistant"
                else ()
            ),
        )
        for i, e in enumerate(entries)
    ]
    summary = project_run(raw_rows, settled=True)
    assert summary is not None and len(summary.segments_by_turn) == 1
    seg = summary.segments_by_turn[0]
    assert len(seg.intents) == SEGMENT_MAX_INTENTS == 8
    assert seg.intents == (
        "Messaging peer session",
        "Reading config.py",
        "Step 2",
        "Step 3",
        "Step 4",
        "Step 5",
        "Step 6",
        "Step 7",
    )
    assert seg.non_cross_session_intents == (
        "Reading config.py",
        "Step 2",
        "Step 3",
        "Step 4",
        "Step 5",
        "Step 6",
        "Step 7",
        "Step 8",
    )

    # Round-trip serialization + backwards-compatible deserialization without "intents".
    serialized = seg.to_dict()
    assert serialized["intents"] == list(seg.intents)
    assert seg.non_cross_session_intents is not None
    assert serialized["non_cross_session_intents"] == list(seg.non_cross_session_intents)
    restored = CondensedSegmentSummary.from_dict(serialized)
    assert restored.intents == seg.intents
    assert restored.non_cross_session_intents == seg.non_cross_session_intents

    legacy_dict = dict(serialized)
    legacy_dict.pop("intents")
    legacy_dict.pop("non_cross_session_intents")
    restored_legacy = CondensedSegmentSummary.from_dict(legacy_dict)
    assert restored_legacy.intents == ()
    assert restored_legacy.non_cross_session_intents is None

    # 4. Legacy / no-intent tool calls produce empty intents and omit non_cross_session_intents.
    legacy_entries = [
        {
            "id": "u-leg",
            "ts": 300.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "legacy"}]},
        },
        {
            "id": "t-leg",
            "ts": 301.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c-leg",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.0},
            },
        },
        {
            "id": "a-leg",
            "ts": 302.0,
            "type": "message",
            "payload": {"role": "assistant", "content": [{"text": "done"}], "stop_reason": "stop"},
        },
    ]
    legacy_summary = project_run(
        [
            RawRunRow(
                seq=i,
                entry_id=e["id"],
                ts_s=e["ts"],
                record=durable_record_from_entry(e, seq=i),
            )
            for i, e in enumerate(legacy_entries)
        ],
        settled=True,
    )
    assert legacy_summary is not None and len(legacy_summary.segments_by_turn) == 1
    leg_seg = legacy_summary.segments_by_turn[0]
    assert leg_seg.intents == ()
    assert leg_seg.non_cross_session_intents is None
    assert "non_cross_session_intents" not in leg_seg.to_dict()


def test_failed_and_stopped_tools_roll_up_without_splitting_tool_groups() -> None:
    """Failed, stopped, and never-sent tools must roll up inside their tool group
    without popping out and splitting the group, in both ordinary turns and
    receipt-origin internal episodes — while interactive `ask` tools and material
    artifacts still stay pinned.
    """
    # 1. Ordinary turn: [user, read(ok), bash(failed), bash(aborted), read(ok), answer]
    ordinary_entries = [
        {
            "id": "u1",
            "ts": 100.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "run checks"}]},
        },
        {
            "id": "t1",
            "ts": 101.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c1",
                "tool_name": "read",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.0},
            },
        },
        {
            "id": "t2",
            "ts": 102.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c2",
                "tool_name": "bash",
                "is_error": True,
                "content": [{"text": "exit 1"}],
                "provider_payload": {"duration_s": 2.0},
            },
        },
        {
            "id": "t3",
            "ts": 103.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c3",
                "tool_name": "bash",
                "is_error": True,
                "content": [{"text": "aborted"}],
                "provider_payload": {
                    "details": {"__fault": "aborted"},
                    "duration_s": 1.0,
                },
            },
        },
        {
            "id": "t4",
            "ts": 104.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c4",
                "tool_name": "read",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.0},
            },
        },
        {
            "id": "a1",
            "ts": 105.0,
            "type": "message",
            "payload": {"role": "assistant", "content": [{"text": "done"}], "stop_reason": "stop"},
        },
    ]
    ordinary_summary = project_run(
        [
            RawRunRow(
                seq=i,
                entry_id=e["id"],
                ts_s=e["ts"],
                record=durable_record_from_entry(e, seq=i),
            )
            for i, e in enumerate(ordinary_entries)
        ],
        settled=True,
    )
    assert ordinary_summary is not None
    assert len(ordinary_summary.segments_by_turn) == 1
    seg = ordinary_summary.segments_by_turn[0]
    assert seg.action_count == 4
    assert seg.failed_count == 1
    assert seg.span_start_id == "t1"
    assert seg.span_end_id == "t4"

    # 2. Internal peer-receipt episode: [user, answer, peer, read(ok), bash(failed), read(ok)]
    # Failed bash rolls up cleanly into the single post-answer receipt segment;
    # an `ask` tool still splits as an interactive boundary.
    internal_entries = [
        {
            "id": "u2",
            "ts": 200.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "watch"}]},
        },
        {
            "id": "a2",
            "ts": 201.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "watching"}],
                "stop_reason": "stop",
            },
        },
        {
            "id": "p2",
            "ts": 202.0,
            "type": "message",
            "payload": {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {
                    "body": "ping",
                    "sender": {"conversation_name": "Scout"},
                },
            },
        },
        {
            "id": "t5",
            "ts": 203.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c5",
                "tool_name": "read",
                "content": [{"text": "ok"}],
            },
        },
        {
            "id": "t6",
            "ts": 204.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c6",
                "tool_name": "bash",
                "is_error": True,
                "content": [{"text": "failed"}],
            },
        },
        {
            "id": "t7",
            "ts": 205.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c7",
                "tool_name": "read",
                "content": [{"text": "ok"}],
            },
        },
    ]
    internal_summary = project_run(
        [
            RawRunRow(
                seq=i,
                entry_id=e["id"],
                ts_s=e["ts"],
                record=durable_record_from_entry(e, seq=i),
            )
            for i, e in enumerate(internal_entries)
        ],
        settled=True,
    )
    assert internal_summary is not None
    assert len(internal_summary.segments_by_turn) == 1
    iseg = internal_summary.segments_by_turn[0]
    assert iseg.has_internal_origin is True
    assert iseg.action_count == 3
    assert iseg.failed_count == 1
    assert iseg.span_start_id == "p2"
    assert iseg.span_end_id == "t7"


def test_between_call_prose_splits_groups_while_empty_assistant_and_image_read_roll_up() -> None:
    """Verify:
    1. Helpful between-call assistant text stays visible and splits tool groups,
       while empty tool-call-only assistant rows coalesce consecutive tools into
       ONE unified tool group.
    2. Picture-only `read` tool calls roll cleanly into their tool group (with
       `media_count` tracked for collapsed thumbnail previews) rather than
       splitting the group, while `generate_image` and video tools stay pinned.
    """
    entries = [
        {
            "id": "u1",
            "ts": 100.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "check screenshot"}]},
        },
        # Empty tool-call-only assistant + read(image) + bash -> ONE single group!
        {
            "id": "a_empty_1",
            "ts": 101.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c1", "name": "read", "arguments": {"path": "shot.png"}}],
                "stop_reason": "toolUse",
            },
        },
        {
            "id": "t_img_read",
            "ts": 102.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c1",
                "tool_name": "read",
                "content": [
                    {"type": "image", "attachment": "att-shot-1", "mime_type": "image/png"}
                ],
                "provider_payload": {"duration_s": 1.0},
            },
        },
        {
            "id": "a_empty_2",
            "ts": 103.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c2", "name": "bash", "arguments": {"command": "ls"}}],
                "stop_reason": "toolUse",
            },
        },
        {
            "id": "t_bash",
            "ts": 104.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c2",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.5},
            },
        },
        # Paintable between-call assistant text -> stays visible and splits!
        {
            "id": "a_mid_prose",
            "ts": 105.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "I see the layout issue; running the fix now."}],
                "tool_calls": [{"id": "c3", "name": "edit", "arguments": {}}],
                "stop_reason": "toolUse",
            },
        },
        {
            "id": "t_edit",
            "ts": 106.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c3",
                "tool_name": "edit",
                "content": [{"text": "edited"}],
                "provider_payload": {"duration_s": 1.0},
            },
        },
        {
            "id": "a_final",
            "ts": 107.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "All fixed."}],
                "stop_reason": "stop",
            },
        },
    ]
    raw_rows = [
        RawRunRow(
            seq=i,
            entry_id=e["id"],
            ts_s=e["ts"],
            record=durable_record_from_entry(e, seq=i),
            declared_call_ids=(
                tuple(tc["id"] for tc in e["payload"].get("tool_calls", []))
                if e["payload"].get("role") == "assistant"
                else ()
            ),
        )
        for i, e in enumerate(entries)
    ]
    summary = project_run(raw_rows, settled=True)
    assert summary is not None
    # Two segments split around visible `a_mid_prose` (seq 5), NOT split by `t_img_read`!
    assert len(summary.segments_by_turn) == 2
    assert 5 in summary.visible_seqs_by_turn
    first_seg, second_seg = summary.segments_by_turn
    assert first_seg.action_count == 2
    assert first_seg.media_count == 1
    assert first_seg.media_seqs == (2,)
    assert second_seg.action_count == 1

    # Verify `owns_material_artifact`: picture-only `read` is False, while
    # `generate_image` and video-bearing tool calls remain True.
    read_pic = durable_record_from_entry(entries[2], seq=2)
    assert read_pic is not None and owns_material_artifact(read_pic) is False

    gen_img = durable_record_from_entry(
        {
            "id": "t_gen",
            "ts": 108.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_gen",
                "tool_name": "generate_image",
                "content": [{"type": "image", "attachment": "att-gen-1", "mime_type": "image/png"}],
            },
        },
        seq=8,
    )
    assert gen_img is not None and owns_material_artifact(gen_img) is True

    vid_tool = durable_record_from_entry(
        {
            "id": "t_vid",
            "ts": 109.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c_vid",
                "tool_name": "read",
                "content": [
                    {
                        "type": "artifact",
                        "kind": "video",
                        "attachment": "att-vid-1",
                        "content_type": "video/mp4",
                    }
                ],
            },
        },
        seq=9,
    )
    assert vid_tool is not None and owns_material_artifact(vid_tool) is True


def test_mid_turn_compaction_rolls_into_tool_group_without_splitting() -> None:
    """Mid-turn context compaction rolls cleanly into its enclosing tool group
    rather than splitting `[tool 1, compaction, tool 2]` into two bars, while
    standalone post-answer compaction stays visible and quiet groups keep
    compaction as a splitter.
    """
    entries = [
        {
            "id": "u1",
            "ts": 100.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "long audit"}]},
        },
        {
            "id": "t1",
            "ts": 101.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c1",
                "tool_name": "read",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.0},
            },
        },
        {
            "id": "cx1",
            "ts": 102.0,
            "type": "compaction",
            "payload": {"summary": "compacted", "tokens_before": 90000},
        },
        {
            "id": "t2",
            "ts": 103.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c2",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 2.0},
            },
        },
        {
            "id": "a1",
            "ts": 104.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "Audit done."}],
                "stop_reason": "stop",
            },
        },
        {
            "id": "cx_post",
            "ts": 105.0,
            "type": "compaction",
            "payload": {"summary": "post-answer compaction", "tokens_before": 95000},
        },
    ]
    raw_rows = [
        RawRunRow(
            seq=i,
            entry_id=e["id"],
            ts_s=e["ts"],
            record=durable_record_from_entry(e, seq=i),
        )
        for i, e in enumerate(entries)
    ]
    summary = project_run(raw_rows, settled=True)
    assert summary is not None
    # One single tool group spanning t1..t2 (containing cx1); post-answer cx_post stays visible!
    assert len(summary.segments_by_turn) == 1
    seg = summary.segments_by_turn[0]
    assert seg.action_count == 2
    assert seg.span_start_id == "t1"
    assert seg.span_end_id == "t2"
    assert 5 in summary.visible_seqs_by_turn


def test_non_error_hub_messages_roll_up_into_tool_group_while_incidents_stay_pinned() -> None:
    """Non-error `hub_message` rows (`expects_reply=True`, `steer=True`, or
    legacy rows without a receipt) must roll up cleanly inside their enclosing
    tool group rather than splitting one continuous tool run into alternating
    bars and hub notices, while error-level `session_incident` rows remain pinned.
    """
    entries = [
        {
            "id": "u1",
            "ts": 100.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "coordinate"}]},
        },
        {
            "id": "a1",
            "ts": 101.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"text": "Ready."}],
                "stop_reason": "stop",
            },
        },
        {
            "id": "p1",
            "ts": 102.0,
            "type": "message",
            "payload": {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "start check", "sender": {"conversation_name": "Scout"}},
            },
        },
        {
            "id": "t1",
            "ts": 103.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c1",
                "tool_name": "read",
                "content": [{"text": "ok"}],
            },
        },
        {
            "id": "hub_reply",
            "ts": 104.0,
            "type": "message",
            "payload": {
                "kind": "custom",
                "custom_type": "hub_message",
                "details": {
                    "body": "report status",
                    "direction": "to_child",
                    "expects_reply": True,
                    "steer": False,
                },
            },
        },
        {
            "id": "hub_steer",
            "ts": 105.0,
            "type": "message",
            "payload": {
                "kind": "custom",
                "custom_type": "hub_message",
                "details": {
                    "body": "focus on tests",
                    "direction": "to_child",
                    "expects_reply": False,
                    "steer": True,
                },
            },
        },
        {
            "id": "t2",
            "ts": 106.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c2",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
            },
        },
        {
            "id": "inc1",
            "ts": 107.0,
            "type": "message",
            "payload": {
                "kind": "custom",
                "custom_type": "session_incident",
                "details": {"text": "Fatal worker crash"},
            },
        },
        {
            "id": "t3",
            "ts": 108.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c3",
                "tool_name": "read",
                "content": [{"text": "ok"}],
            },
        },
    ]
    raw_rows = [
        RawRunRow(
            seq=i,
            entry_id=e["id"],
            ts_s=e["ts"],
            record=durable_record_from_entry(e, seq=i),
        )
        for i, e in enumerate(entries)
    ]
    summary = project_run(raw_rows, settled=True)
    assert summary is not None
    # Two segments: [p1..t2] (with hub_reply & hub_steer rolled up!) and [t3] after pinned inc1!
    assert len(summary.segments_by_turn) == 2
    first_seg, second_seg = summary.segments_by_turn
    assert first_seg.span_start_id == "p1"
    assert first_seg.span_end_id == "t2"
    assert first_seg.action_count == 2
    assert 7 in summary.visible_seqs_by_turn
    assert second_seg.span_start_id == "t3"
    assert second_seg.action_count == 1


def test_single_receipt_sender_projection_and_round_trip() -> None:
    """Single collapsed peer, hub_message, and team_bridge_message segments populate
    ``receipt_sender`` cleanly; multi-receipt, tool-bearing, non-named, and other
    receipt kinds return ``None`` and omit the key from serialized dicts."""
    from local_operator.session.condensed_projection import (
        HubReceipt,
        PeerSender,
        _single_receipt_sender_of,
    )

    # Direct helper checks for all sender extraction ladders and exclusions
    assert (
        _single_receipt_sender_of(
            [CondenseRecord(kind="peer", id="p1", sender=PeerSender(conversation_name="Scout"))]
        )
        == "Scout"
    )
    assert (
        _single_receipt_sender_of(
            [CondenseRecord(kind="peer", id="p2", sender=PeerSender(model_label="claude-sonnet"))]
        )
        == "claude-sonnet"
    )
    assert (
        _single_receipt_sender_of(
            [CondenseRecord(kind="peer", id="p3", sender=PeerSender(pid="4210"))]
        )
        == "pid 4210"
    )
    for bad_pid in ("0", "-1", "-42", "abc", "12.5", ""):
        assert (
            _single_receipt_sender_of(
                [CondenseRecord(kind="peer", id="p-bad", sender=PeerSender(pid=bad_pid))]
            )
            is None
        )
    assert _single_receipt_sender_of([CondenseRecord(kind="peer", id="p4")]) is None

    assert (
        _single_receipt_sender_of(
            [
                CondenseRecord(
                    kind="custom",
                    id="h-op",
                    custom_type="hub_message",
                    receipt=HubReceipt(
                        direction="to_child",
                        label="Parent",
                        actor="operator",
                    ),
                )
            ]
        )
        is None
    )

    assert (
        _single_receipt_sender_of(
            [
                CondenseRecord(
                    kind="custom",
                    id="h1",
                    custom_type="hub_message",
                    receipt=HubReceipt(
                        direction="to_parent",
                        label="Coordinator",
                        expects_reply=True,
                        steer=True,
                    ),
                )
            ]
        )
        == "Coordinator"
    )
    assert (
        _single_receipt_sender_of(
            [
                CondenseRecord(
                    kind="custom",
                    id="h2",
                    custom_type="hub_message",
                    receipt=HubReceipt(
                        direction="to_child",
                        sender=PeerSender(conversation_name="Manager"),
                    ),
                )
            ]
        )
        == "Manager"
    )
    assert (
        _single_receipt_sender_of(
            [
                CondenseRecord(
                    kind="custom",
                    id="h3",
                    custom_type="hub_message",
                    receipt=HubReceipt(direction="to_parent", job_id="job-77"),
                )
            ]
        )
        == "job-77"
    )
    assert (
        _single_receipt_sender_of(
            [
                CondenseRecord(
                    kind="custom",
                    id="b1",
                    custom_type="team_bridge_message",
                    bridge_sender="Aida (Damian)",
                )
            ]
        )
        == "Aida (Damian)"
    )

    # Non-named triggers (wake / job_result / monitor_prompt) and >1 receipts return None
    assert _single_receipt_sender_of([CondenseRecord(kind="wake", id="w1", text="ping")]) is None
    assert (
        _single_receipt_sender_of(
            [CondenseRecord(kind="custom", id="j1", custom_type="job_result", text="done")]
        )
        is None
    )
    assert (
        _single_receipt_sender_of(
            [CondenseRecord(kind="custom", id="m1", custom_type="monitor_prompt", text="tick")]
        )
        is None
    )
    assert (
        _single_receipt_sender_of(
            [
                CondenseRecord(kind="peer", id="p1", sender=PeerSender(conversation_name="A")),
                CondenseRecord(kind="peer", id="p2", sender=PeerSender(conversation_name="B")),
            ]
        )
        is None
    )

    # Full journal entry projection: team_bridge_message via bridge_receipt AND details.sender.name
    for idx, (details, expected) in enumerate(
        [
            (
                {
                    "text": "Thread reply",
                    "bridge_receipt": {
                        "v": 1,
                        "sender": {"name": "Priya Shah", "kind": "human"},
                        "conversation": {"kind": "dm"},
                    },
                },
                "Priya Shah",
            ),
            (
                {
                    "text": "Direct bridge note",
                    "sender": {"name": "Ops Bot"},
                },
                "Ops Bot",
            ),
            (
                {
                    "text": "Legacy pre-receipt bridge card",
                    "sender": {"source": "team_bridge_message"},
                },
                None,
            ),
        ]
    ):
        entries = [
            {
                "id": f"u-{idx}",
                "ts": 100.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            },
            {
                "id": f"a-{idx}",
                "ts": 101.0,
                "type": "message",
                "payload": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Ready."}],
                    "stop_reason": "stop",
                },
            },
            {
                "id": f"b-{idx}",
                "ts": 102.0,
                "type": "message",
                "payload": {
                    "kind": "custom",
                    "custom_type": "team_bridge_message",
                    "details": details,
                },
            },
            {
                "id": f"nr-{idx}",
                "ts": 103.0,
                "type": "message",
                "payload": {
                    "role": "tool",
                    "tool_call_id": f"cnr-{idx}",
                    "tool_name": "no_reply",
                    "content": [{"text": ""}],
                },
            },
        ]
        summary = project_run(
            [
                RawRunRow(
                    seq=i,
                    entry_id=e["id"],
                    ts_s=e["ts"],
                    record=durable_record_from_entry(e, seq=i),
                )
                for i, e in enumerate(entries)
            ],
            settled=True,
        )
        assert summary is not None and len(summary.segments_by_turn) == 1
        seg = summary.segments_by_turn[0]
        assert seg.receipt_sender == expected
        serialized = seg.to_dict()
        if expected is None:
            assert "receipt_sender" not in serialized
        else:
            assert serialized["receipt_sender"] == expected
        restored = CondensedSegmentSummary.from_dict(serialized)
        assert restored.receipt_sender == expected


def test_stays_visible_while_collapsed_pins_ask_response_and_ask_timeout() -> None:
    """Ask answers and deadline notices stay visible outside collapsed groups."""
    ask_timeout = CondenseRecord(
        kind="ask_timeout",
        id="at-1",
        ts=float(_TS + 2),
        text="Timed out after 10m",
        level="warning",
    )
    ask_response = CondenseRecord(
        kind="ask_response",
        id="ar-1",
        ts=float(_TS + 4),
        text="Answered — the agent was told",
        level="info",
    )
    assert stays_visible_while_collapsed(ask_timeout) is True
    assert stays_visible_while_collapsed(ask_response) is True

    records = [
        CondenseRecord(kind="user", id="u-0", ts=float(_TS), text="Deploy"),
        _fold_tool("t-1", 1, "read"),
        ask_timeout,
        _fold_tool("t-2", 3, "bash"),
        ask_response,
        _fold_tool("t-3", 5, "bash"),
        CondenseRecord(
            kind="assistant",
            id="a-0",
            ts=float(_TS + 6),
            text="Done.",
            streaming=False,
            stop_reason="stop",
        ),
    ]
    rows = build_rows(records)
    plan = collapse_plan(rows, live=False, mode="by-turn")
    hidden = {
        row.record.id
        for run in plan.runs
        for seg in run.segments
        if seg.collapsed
        for row in seg.rows
    }
    visible = [r.record.id for r in rows if r.record.id not in hidden]
    assert "at-1" in visible
    assert "ar-1" in visible
    assert "t-1" in hidden and "t-2" in hidden and "t-3" in hidden

    # Quiet groups also split across ask_timeout / ask_response (never swallowing them).
    peer_with_timeout = [
        CondenseRecord(kind="peer", id="p-1", ts=float(_TS), body="hi", sender=PeerSender()),
        ask_timeout,
        CondenseRecord(kind="peer", id="p-2", ts=float(_TS + 3), body="hey", sender=PeerSender()),
    ]
    assert quiet_groups_of(peer_with_timeout) == []


def test_only_reviewable_background_proposals_are_pinned_outside_trace_folds() -> None:
    """A caption, matching call arguments or just a picture cannot open a review action."""
    digest = "a" * 32
    receipt = {"attachment": digest, "target": "both", "opacity": 28}
    details = {"key": "desktop.background", "background": receipt}
    image = {"kind": "image", "attachment": digest, "content_type": "image/png"}

    def check(
        visible: bool,
        *,
        facts: dict[str, Any] = details,
        block: dict[str, Any] = image,
        tool: str = "setting",
        error: bool = False,
    ) -> None:
        payload = {
            "role": "tool",
            "tool_call_id": "proposal",
            "tool_name": tool,
            "is_error": error,
            "content": [{"text": json.dumps(details)}, block],
            "provider_payload": {"details": facts},
        }
        row = {"id": "tool", "ts": 123.0, "type": "message", "payload": payload}
        record = durable_record_from_entry(row, seq=1)
        assert record is not None
        assert stays_visible_while_collapsed(record) is visible
        assert is_trace_foldable(record) is not visible

    check(True)
    check(False, error=True)
    check(False, tool="read")
    check(False, facts={**details, "__fault": "aborted"})
    check(False, facts={**details, "key": "language"})
    check(False, facts={"args": details})
    check(False, block={**image, "attachment": "b" * 32})
    check(False, block={**image, "data": "inline"})
    check(False, block={"attachment": digest, "mime_type": "image/png"})
    check(False, block={**image, "kind": "video"})
    for invalid in ({"opacity": True}, {"opacity": 12.5}, {"opacity": 101}, {"target": "all"}):
        check(False, facts={**details, "background": {**receipt, **invalid}})
    check(
        False,
        facts={**details, "background": {**receipt, "attachment": "invalid"}},
        block={**image, "attachment": "invalid"},
    )


def test_queued_local_and_relayed_asks_stay_visible_and_split_tool_groups() -> None:
    """Queued local & relayed ``ask`` calls stay visible and split long collapsed groups."""

    def _ask_entry(
        entry_id: str,
        call_id: str,
        details: dict[str, Any] | None,
        *,
        is_error: bool = False,
        ts: float = 1_700_000_000.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": call_id,
            "tool_name": "ask",
            "is_error": is_error,
            "content": [{"type": "text", "text": "ok"}],
        }
        if details is not None:
            payload["provider_payload"] = {"details": details}
        return {"id": entry_id, "ts": ts, "type": "message", "payload": payload}

    local_ask = durable_record_from_entry(
        _ask_entry("e-local", "c-local", {"ask_id": "a-2560", "status": "queued"}), seq=2
    )
    relayed_ask = durable_record_from_entry(
        _ask_entry(
            "e-relay",
            "c-relay",
            {
                "ask_id": "a-f214",
                "status": "queued",
                "relay": {"session_id": "2a1e4054b106", "ask_id": "a-6a4a"},
            },
        ),
        seq=5,
    )
    legacy_ask = durable_record_from_entry(
        _ask_entry("e-legacy", "c-legacy", {"ask_id": "a-old1", "question_ids": ["q1"]}), seq=6
    )
    errored_ask = durable_record_from_entry(
        _ask_entry("e-err", "c-err", None, is_error=True), seq=7
    )
    withdrawn_ask = durable_record_from_entry(
        _ask_entry("e-wd", "c-wd", {"ask_id": "a-wd1", "status": "withdrawn"}), seq=8
    )
    aborted_ask = durable_record_from_entry(
        _ask_entry("e-ab", "c-ab", {"ask_id": "a-ab1", "status": "queued", "__fault": "aborted"}),
        seq=9,
    )
    remote_resurface = durable_record_from_entry(
        _ask_entry(
            "e-rem",
            "c-rem",
            {"status": "resurfaced", "relay": {"session_id": "s", "ask_id": "a", "remote": True}},
        ),
        seq=10,
    )

    assert local_ask is not None and local_ask.is_queued_ask is True
    assert relayed_ask is not None and relayed_ask.is_queued_ask is True
    assert legacy_ask is not None and legacy_ask.is_queued_ask is True
    assert errored_ask is not None and errored_ask.is_queued_ask is False
    assert withdrawn_ask is not None and withdrawn_ask.is_queued_ask is False
    assert aborted_ask is not None and aborted_ask.is_queued_ask is False
    assert remote_resurface is not None and remote_resurface.is_queued_ask is False

    assert stays_visible_while_collapsed(local_ask) is True
    assert stays_visible_while_collapsed(relayed_ask) is True
    assert stays_visible_while_collapsed(errored_ask) is False
    assert stays_visible_while_collapsed(withdrawn_ask) is False

    # Long tool group splits around local_ask and relayed_ask while errored_ask folds inside.
    records = [
        CondenseRecord(kind="user", id="u-0", ts=float(_TS), text="Ship it"),
        _fold_tool("t-1", 1, "read"),
        CondenseRecord(
            kind="tool",
            id="tool:c-local",
            ts=float(_TS + 2),
            tool_name="ask",
            tool_call_id="c-local",
            is_queued_ask=True,
        ),
        _fold_tool("t-2", 3, "bash"),
        CondenseRecord(
            kind="tool",
            id="tool:c-err",
            ts=float(_TS + 4),
            tool_name="ask",
            tool_call_id="c-err",
            is_error=True,
            is_queued_ask=False,
        ),
        _fold_tool("t-3", 5, "read"),
        CondenseRecord(
            kind="tool",
            id="tool:c-relay",
            ts=float(_TS + 6),
            tool_name="ask",
            tool_call_id="c-relay",
            is_queued_ask=True,
        ),
        _fold_tool("t-4", 7, "bash"),
        CondenseRecord(
            kind="assistant",
            id="a-0",
            ts=float(_TS + 8),
            text="All set.",
            streaming=False,
            stop_reason="stop",
        ),
    ]
    rows = build_rows(records)
    plan = collapse_plan(rows, live=False, mode="by-turn")
    collapsed_segs = [seg for run in plan.runs for seg in run.segments if seg.collapsed]
    assert len(collapsed_segs) == 3
    assert [[r.record.id for r in seg.rows] for seg in collapsed_segs] == [
        ["t-1"],
        ["t-2", "tool:c-err", "t-3"],
        ["t-4"],
    ]
    hidden = {r.record.id for seg in collapsed_segs for r in seg.rows}
    visible = [r.record.id for r in rows if r.record.id not in hidden]
    assert "tool:c-local" in visible
    assert "tool:c-relay" in visible
    assert "tool:c-err" in hidden

    # Quiet groups also split across queued asks.
    peer_with_ask = [
        CondenseRecord(kind="peer", id="p-1", ts=float(_TS), body="hi", sender=PeerSender()),
        CondenseRecord(
            kind="tool",
            id="tool:c-local",
            ts=float(_TS + 1),
            tool_name="ask",
            tool_call_id="c-local",
            is_queued_ask=True,
        ),
        CondenseRecord(kind="peer", id="p-2", ts=float(_TS + 2), body="hey", sender=PeerSender()),
    ]
    assert quiet_groups_of(peer_with_ask) == []


def test_internal_episode_boundary_keeps_non_queued_asks_collapsed_and_pins_queued_asks() -> None:
    """Inside internal episodes, only queued asks are boundaries; withdrawn,
    remote-resurfaced, and non-error refused ``ask`` calls stay collapsed."""

    def _ask_rec(entry_id: str, call_id: str, details: dict[str, Any], seq: int) -> CondenseRecord:
        rec = durable_record_from_entry(
            {
                "id": entry_id,
                "ts": 1_700_000_000.0 + seq,
                "type": "message",
                "payload": {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "tool_name": "ask",
                    "is_error": False,
                    "content": [{"type": "text", "text": "ok"}],
                    "provider_payload": {"details": details},
                },
            },
            seq=seq,
        )
        assert rec is not None
        return rec

    withdrawn_ask = _ask_rec("e-wd", "c-wd", {"ask_id": "a-wd1", "status": "withdrawn"}, 2)
    remote_resurface = _ask_rec(
        "e-rem",
        "c-rem",
        {"status": "resurfaced", "relay": {"session_id": "s", "ask_id": "a", "remote": True}},
        3,
    )
    refused_ask = _ask_rec("e-ref", "c-ref", {"ask_id": "a-ref1", "refused": True}, 4)
    local_queued = _ask_rec("e-q", "c-q", {"ask_id": "a-q1", "status": "queued"}, 5)
    relayed_queued = _ask_rec(
        "e-rq",
        "c-rq",
        {"ask_id": "a-rq1", "status": "queued", "relay": {"session_id": "s", "ask_id": "a"}},
        6,
    )

    for non_queued in (withdrawn_ask, remote_resurface, refused_ask):
        assert non_queued.is_queued_ask is False
        assert internal_episode_boundary(non_queued) is False

        episode = [
            CondenseRecord(kind="user", id="u-0", ts=float(_TS), text="Watch peers"),
            CondenseRecord(
                kind="peer", id="p-0", ts=float(_TS + 1), body="ping", sender=PeerSender()
            ),
            non_queued,
            _fold_tool("t-bash", 10, "bash"),
            CondenseRecord(
                kind="assistant",
                id="a-0",
                ts=float(_TS + 20),
                text="Handled.",
                streaming=False,
                stop_reason="stop",
            ),
        ]
        assert internal_episode_pins(episode) == set()
        rows = build_rows(episode)
        plan = collapse_plan(rows, live=False, mode="by-turn")
        collapsed_segs = [seg for run in plan.runs for seg in run.segments if seg.collapsed]
        assert [[r.record.id for r in seg.rows] for seg in collapsed_segs] == [
            ["p-0", non_queued.id, "t-bash"]
        ]

    for queued in (local_queued, relayed_queued):
        assert queued.is_queued_ask is True
        assert internal_episode_boundary(queued) is True

        episode = [
            CondenseRecord(kind="user", id="u-0", ts=float(_TS), text="Watch peers"),
            CondenseRecord(
                kind="peer", id="p-0", ts=float(_TS + 1), body="ping", sender=PeerSender()
            ),
            queued,
            _fold_tool("t-bash", 10, "bash"),
            CondenseRecord(
                kind="assistant",
                id="a-0",
                ts=float(_TS + 20),
                text="Handled.",
                streaming=False,
                stop_reason="stop",
            ),
        ]
        assert internal_episode_pins(episode) == {2}
        rows = build_rows(episode)
        plan = collapse_plan(rows, live=False, mode="by-turn")
        hidden = {
            row.record.id
            for run in plan.runs
            for seg in run.segments
            if seg.collapsed
            for row in seg.rows
        }
        visible = [r.record.id for r in rows if r.record.id not in hidden]
        assert queued.id in visible
        assert "t-bash" in hidden


def test_wake_invocation_separation_invariants_r2_r3_r6_d1_and_busy_control() -> None:
    """Verify multi-wake separation matches Desktop PR #2276 across R2, R3, R6, D1,
    settled quiet-group preservation, and mid-turn ``busy=true`` negative control."""
    t0 = 1_700_000_000_000.0
    t4h = t0 + 4 * 3600 * 1000.0

    # 1. R2 + D1: Prior wake (4h earlier) + answering hidden/job wake -> split tail keeps
    #    its local label (not prior wake's "wake") and sole answering bar keeps stamp_ts!
    r2_d1_records = [
        CondenseRecord(kind="user", id="u0", ts=t0, text="Monitor"),
        CondenseRecord(
            kind="wake", id="w1", ts=t0 + 1000, text="Morning check", invocation_start=True
        ),
        CondenseRecord(
            kind="tool",
            id="t1",
            ts=t0 + 2000,
            tool_name="bash",
            phase="done",
            duration_s=4.0,
            intent="Checking morning",
        ),
        CondenseRecord(kind="tool", id="z1", ts=t0 + 3000, tool_name="no_reply", phase="done"),
        CondenseRecord(
            kind="tool",
            id="t2",
            ts=t4h,
            tool_name="read",
            phase="done",
            duration_s=2.0,
            intent="Reading fresh report",
            invocation_start=True,
        ),
        CondenseRecord(
            kind="assistant",
            id="a2",
            ts=t4h + 5000,
            text="Fresh report ready.",
            streaming=False,
            stop_reason="stop",
        ),
    ]
    plan_r2_d1 = collapse_plan(build_rows(r2_d1_records), live=False)
    segs = plan_r2_d1.runs[0].segments
    assert len(segs) == 2
    assert [r.record.id for r in segs[0].rows] == ["w1", "t1", "z1"]
    assert segs[0].label_kind == {"kind": "wake"}
    assert segs[0].stamp_ts is None
    assert [r.record.id for r in segs[1].rows] == ["t2"]
    assert segs[1].label_kind is None  # R2: never inherits prior "wake" label!
    assert segs[1].stamp_ts == t4h + 5000  # D1: sole answering bar keeps stamp_ts!

    # 2. R6: 3+ consecutive time-separated hidden wakes (>5m apart, non-quiet-group prefix)
    # split cleanly into 3 individual past-tense/live bars.
    r6_records = [
        CondenseRecord(kind="user", id="u0", ts=t0, text="Start"),
        CondenseRecord(kind="assistant", id="a0", ts=t0 + 500, text="On it.", stop_reason="stop"),
        CondenseRecord(
            kind="tool",
            id="t1",
            ts=t0 + 10_000,
            tool_name="bash",
            phase="done",
            duration_s=1.0,
            invocation_start=True,
        ),
        CondenseRecord(
            kind="tool",
            id="t2",
            ts=t0 + 10 * 60_000,
            tool_name="read",
            phase="done",
            duration_s=2.0,
            invocation_start=True,
        ),
        CondenseRecord(
            kind="tool", id="t3", ts=t4h, tool_name="grep", phase="running", invocation_start=True
        ),
    ]
    plan_r6 = collapse_plan(build_rows(r6_records), live=True)
    r6_segs = plan_r6.runs[0].segments
    assert [[r.record.id for r in s.rows] for s in r6_segs] == [["t1"], ["t2"], ["t3"]]
    assert [s.key for s in r6_segs] == ["qg:t1", "seg:t2", "qg:t3"]

    # 3. Settled quiet wakes still fold into ONE QuietGroup; active 3rd wake splits below it.
    qg_settled = [
        CondenseRecord(kind="user", id="u0", ts=t0, text="Watch"),
        CondenseRecord(kind="assistant", id="a0", ts=t0 + 100, text="Ready.", stop_reason="stop"),
        CondenseRecord(kind="wake", id="w1", ts=t0 + 1000, text="w1", invocation_start=True),
        CondenseRecord(
            kind="tool", id="t1", ts=t0 + 2000, tool_name="bash", phase="done", duration_s=1.0
        ),
        CondenseRecord(kind="tool", id="z1", ts=t0 + 3000, tool_name="no_reply", phase="done"),
        CondenseRecord(kind="wake", id="w2", ts=t0 + 60_000, text="w2", invocation_start=True),
        CondenseRecord(
            kind="tool", id="t2", ts=t0 + 61_000, tool_name="bash", phase="done", duration_s=1.0
        ),
        CondenseRecord(kind="tool", id="z2", ts=t0 + 62_000, tool_name="no_reply", phase="done"),
    ]
    plan_qg = collapse_plan(build_rows(qg_settled), live=False)
    assert len(plan_qg.runs[0].segments) == 1
    assert plan_qg.runs[0].segments[0].facts.group is not None
    assert plan_qg.runs[0].segments[0].facts.group.count == 2

    qg_plus_active = [
        *qg_settled,
        CondenseRecord(kind="wake", id="w3", ts=t4h, text="w3", invocation_start=True),
        CondenseRecord(kind="tool", id="t3", ts=t4h + 1000, tool_name="read", phase="running"),
    ]
    plan_qg_live = collapse_plan(build_rows(qg_plus_active), live=True)
    assert len(plan_qg_live.runs[0].segments) == 2
    assert plan_qg_live.runs[0].segments[0].facts.group is not None
    assert plan_qg_live.runs[0].segments[0].facts.group.count == 2
    assert [r.record.id for r in plan_qg_live.runs[0].segments[1].rows] == ["w3", "t3"]

    # 4. R3: Non-substantive bare no_reply prefix/tail never splits into a phantom bar.
    r3_records = [
        CondenseRecord(kind="tool", id="z0", ts=t0, tool_name="no_reply", phase="done"),
        CondenseRecord(
            kind="tool", id="t1", ts=t0 + 1000, tool_name="bash", phase="done", duration_s=2.0
        ),
        CondenseRecord(kind="tool", id="z1", ts=t0 + 2000, tool_name="no_reply", phase="done"),
        CondenseRecord(kind="tool", id="r2", ts=t0 + 3000, tool_name="no_reply", phase="running"),
    ]
    plan_r3 = collapse_plan(build_rows(r3_records), live=True)
    assert [[r.record.id for r in s.rows] for s in plan_r3.runs[0].segments] == [
        ["z0", "t1", "z1", "r2"]
    ]

    # 5. Negative control: mid-turn busy=true wake (no invocation_start or quiet close) stays ONE.
    busy_records = [
        CondenseRecord(kind="user", id="u0", ts=t0, text="Work"),
        CondenseRecord(kind="wake", id="w1", ts=t0 + 1000, text="Start", invocation_start=True),
        CondenseRecord(
            kind="tool", id="t1", ts=t0 + 2000, tool_name="bash", phase="done", duration_s=2.0
        ),
        CondenseRecord(kind="wake", id="w-busy", ts=t0 + 3000, text="Busy courtesy wake"),
        CondenseRecord(kind="tool", id="t2", ts=t0 + 4000, tool_name="read", phase="running"),
    ]
    plan_busy = collapse_plan(build_rows(busy_records), live=True)
    assert [[r.record.id for r in s.rows] for s in plan_busy.runs[0].segments] == [
        ["w1", "t1", "w-busy", "t2"]
    ]


def test_sequential_wake_grouping_and_wire_invocation_start() -> None:
    """Port parity with Desktop PR #2302: pinned-boundary quiet groups, 5m/15m
    time-proximity clustering, R5 backward clock guard, D2 multi-cluster guard,
    R2 head-cut last_ts retention, honest live active_elapsed_base_s / tail
    latest_intent, and sparse invocation_start on projected segments."""
    from local_operator.session.condensed_projection import (
        INVOCATION_LUMP_GAP_MS,
        INVOCATION_LUMP_MAX_SPAN_MS,
        CondensedSegmentSummary,
        RawRunRow,
        _are_invocations_close,
        project_run,
    )

    t0 = 1_700_000_000_000.0
    m = 60_000.0

    # 1. Stage 0 screenshot shape: wake 0 -> pinned `session_mcp_unavailable`
    # (pinned by `internal_episode_pins` because `receipt_context` is active,
    # NOT a `group_splitter_of`) + 6 periodic quiet wakes (every 30m) + 7th
    # answering wake -> wake 0 bar + pinned mcp0 + 1 QuietGroup(count=6) + 1 answering bar.
    screenshot_records: list[CondenseRecord] = [
        CondenseRecord(kind="user", id="u0", seq=1, ts=t0, text="Monitor feeds"),
        CondenseRecord(
            kind="assistant",
            id="a0",
            seq=2,
            ts=t0 + 1_000,
            text="Monitoring enabled.",
            stop_reason="stop",
        ),
        CondenseRecord(
            kind="wake",
            id="w0",
            seq=3,
            ts=t0 + 5_000,
            text="Initial check",
            invocation_start=True,
        ),
        CondenseRecord(
            kind="tool",
            id="t0",
            seq=4,
            ts=t0 + 7_000,
            tool_name="bash",
            phase="done",
            duration_s=2.0,
            intent="Bootstrapping feed",
        ),
        CondenseRecord(
            kind="tool",
            id="z0",
            seq=5,
            ts=t0 + 8_000,
            tool_name="no_reply",
            phase="done",
        ),
        CondenseRecord(
            kind="custom",
            id="mcp0",
            seq=6,
            ts=t0 + 9_000,
            custom_type="session_mcp_unavailable",
            text="MCP server offline",
            level="info",
        ),
    ]
    seq_cursor = 7
    for idx in range(1, 7):
        wt = t0 + idx * 30 * m
        screenshot_records.extend(
            [
                CondenseRecord(
                    kind="wake",
                    id=f"w{idx}",
                    seq=seq_cursor,
                    ts=wt,
                    text=f"Periodic check {idx}",
                    invocation_start=True,
                ),
                CondenseRecord(
                    kind="tool",
                    id=f"t{idx}",
                    seq=seq_cursor + 1,
                    ts=wt + 3_000,
                    tool_name="bash",
                    phase="done",
                    duration_s=3.0,
                    intent=f"Checking feed {idx}",
                ),
                CondenseRecord(
                    kind="tool",
                    id=f"z{idx}",
                    seq=seq_cursor + 2,
                    ts=wt + 4_000,
                    tool_name="no_reply",
                    phase="done",
                ),
            ]
        )
        seq_cursor += 3
    t7 = t0 + 7 * 30 * m
    screenshot_records.extend(
        [
            CondenseRecord(
                kind="wake",
                id="w7",
                seq=seq_cursor,
                ts=t7,
                text="Alert wake",
                invocation_start=True,
            ),
            CondenseRecord(
                kind="tool",
                id="t7",
                seq=seq_cursor + 1,
                ts=t7 + 5_000,
                tool_name="read",
                phase="done",
                duration_s=5.0,
                intent="Inspecting alert",
            ),
            CondenseRecord(
                kind="assistant",
                id="a7",
                seq=seq_cursor + 2,
                ts=t7 + 6_000,
                text="Alert triaged.",
                streaming=False,
                stop_reason="stop",
            ),
        ]
    )
    plan_screen = collapse_plan(build_rows(screenshot_records), live=False)
    segs = plan_screen.runs[0].segments
    # mcp0 is pinned visible outside all segments, and the 6 wakes after it fold into 1 QuietGroup!
    hidden_ids = {r.record.id for r in plan_screen.runs[0].hidden}
    assert "mcp0" not in hidden_ids
    assert len(segs) == 3
    assert [r.record.id for r in segs[0].rows] == ["w0", "t0", "z0"]
    assert segs[1].facts.group is not None
    assert segs[1].facts.group.family == "wake"
    assert segs[1].facts.group.count == 6
    assert segs[1].facts.actions == 6
    assert segs[1].facts.duration_s == pytest.approx(18.0)
    assert segs[1].label_kind == {"kind": "group", "family": "wake"}
    assert segs[1].stamp_ts is None
    assert [r.record.id for r in segs[2].rows] == ["w7", "t7"]
    assert segs[2].label_kind == {"kind": "wake"}
    # Pinned `mcp0` splits `[w0]` and `[w7]` into 2 non-prefix pre-answer spans,
    # so neither individual bar claims the whole-turn `stamp_ts`.
    assert segs[2].stamp_ts is None
    assert segs[2].is_split_tail is True

    # Project the same run and verify sparse `invocation_start` serialization.
    raw_rows = [
        RawRunRow(seq=rec.seq or idx, entry_id=rec.id, ts_s=rec.ts / 1000.0, record=rec)
        for idx, rec in enumerate(screenshot_records, start=1)
    ]
    projected = project_run(raw_rows, settled=True, is_tail_run=True)
    assert projected is not None
    assert len(projected.segments_by_turn) == 3
    assert projected.segments_by_turn[0].invocation_start is True
    assert projected.segments_by_turn[1].invocation_start is True
    assert projected.segments_by_turn[2].invocation_start is True
    assert projected.segments_by_turn[2].to_dict().get("invocation_start") is True
    reloaded = CondensedSegmentSummary.from_dict(projected.segments_by_turn[2].to_dict())
    assert reloaded.invocation_start is True

    # Also verify a leading non-substantive notice coalesced before an invocation-starting wake
    # still sets `invocation_start=True` on the projected segment.
    coalesced_raw = [
        RawRunRow(
            seq=1,
            entry_id="u0",
            ts_s=t0 / 1000.0,
            record=CondenseRecord(kind="user", id="u0", seq=1, ts=t0, text="Go"),
        ),
        RawRunRow(
            seq=2,
            entry_id="a0",
            ts_s=(t0 + 1000) / 1000.0,
            record=CondenseRecord(
                kind="assistant", id="a0", seq=2, ts=t0 + 1000, text="Ok.", stop_reason="stop"
            ),
        ),
        RawRunRow(
            seq=3,
            entry_id="mcp-pre",
            ts_s=(t0 + 2000) / 1000.0,
            record=CondenseRecord(
                kind="custom",
                id="mcp-pre",
                seq=3,
                ts=t0 + 2000,
                custom_type="session_mcp_unavailable",
                text="offline",
                level="info",
            ),
        ),
        RawRunRow(
            seq=4,
            entry_id="w-pre",
            ts_s=(t0 + 3000) / 1000.0,
            record=CondenseRecord(
                kind="wake", id="w-pre", seq=4, ts=t0 + 3000, text="Wake", invocation_start=True
            ),
        ),
        RawRunRow(
            seq=5,
            entry_id="t-pre",
            ts_s=(t0 + 4000) / 1000.0,
            record=CondenseRecord(
                kind="tool",
                id="t-pre",
                seq=5,
                ts=t0 + 4000,
                tool_name="bash",
                phase="done",
                duration_s=1.0,
            ),
        ),
        RawRunRow(
            seq=6,
            entry_id="z-pre",
            ts_s=(t0 + 5000) / 1000.0,
            record=CondenseRecord(
                kind="tool", id="z-pre", seq=6, ts=t0 + 5000, tool_name="no_reply", phase="done"
            ),
        ),
    ]
    coalesced_proj = project_run(coalesced_raw, settled=True, is_tail_run=True)
    assert coalesced_proj is not None
    assert len(coalesced_proj.segments_by_turn) == 1
    assert coalesced_proj.segments_by_turn[0].invocation_start is True

    # Ordinary user turn omits `invocation_start` sparsely.
    plain_raw = [
        RawRunRow(
            seq=1,
            entry_id="u0",
            ts_s=t0 / 1000.0,
            record=CondenseRecord(kind="user", id="u0", seq=1, ts=t0, text="Hi"),
        ),
        RawRunRow(
            seq=2,
            entry_id="t0",
            ts_s=(t0 + 2000) / 1000.0,
            record=CondenseRecord(
                kind="tool",
                id="t0",
                seq=2,
                ts=t0 + 2000,
                tool_name="read",
                phase="done",
                duration_s=2.0,
            ),
        ),
        RawRunRow(
            seq=3,
            entry_id="a0",
            ts_s=(t0 + 3000) / 1000.0,
            record=CondenseRecord(
                kind="assistant", id="a0", seq=3, ts=t0 + 3000, text="Done.", stop_reason="stop"
            ),
        ),
    ]
    plain_proj = project_run(plain_raw, settled=True, is_tail_run=True)
    assert plain_proj is not None
    assert len(plain_proj.segments_by_turn) == 1
    assert plain_proj.segments_by_turn[0].invocation_start is False
    assert "invocation_start" not in plain_proj.segments_by_turn[0].to_dict()

    # 2. Close sequential wakes (<= 5m gap, <= 15m span cap) lump with honest
    # active_elapsed_base_s and tail-scoped active_started_at_ms / latest_intent.
    close_thinking = [
        CondenseRecord(kind="user", id="u0", ts=t0, text="Watch"),
        CondenseRecord(
            kind="assistant", id="a0", ts=t0 + 500, text="Watching.", stop_reason="stop"
        ),
        CondenseRecord(kind="wake", id="w1", ts=t0 + 10_000, text="Wake 1", invocation_start=True),
        CondenseRecord(
            kind="tool",
            id="t1",
            ts=t0 + 45_000,
            tool_name="bash",
            phase="done",
            duration_s=35.0,
            intent="Checking morning build",
        ),
        CondenseRecord(kind="tool", id="z1", ts=t0 + 46_000, tool_name="no_reply", phase="done"),
        # 2 minutes later (<= 5m): Wake 2 starts and is still thinking before its first tool!
        CondenseRecord(
            kind="wake",
            id="w2",
            ts=t0 + 46_000 + 2 * m,
            text="Wake 2",
            invocation_start=True,
        ),
    ]
    plan_close_think = collapse_plan(
        build_rows(close_thinking),
        live=True,
        active_turn_started_at_ms=t0 + 46_000 + 2 * m,
    )
    assert len(plan_close_think.runs[0].segments) == 1
    seg_think = plan_close_think.runs[0].segments[0]
    assert seg_think.facts.active_elapsed_base_s == pytest.approx(35.0)
    assert seg_think.facts.active_started_at_ms == t0 + 46_000 + 2 * m
    assert seg_think.facts.intents == ("Checking morning build",)
    assert seg_think.facts.latest_intent is None  # Tail-scoped: no prior intent bleed!

    # Once Wake 2 runs a tool, latest_intent updates to Wake 2's tool intent.
    close_running = [
        *close_thinking,
        CondenseRecord(
            kind="tool",
            id="t2",
            ts=t0 + 46_000 + 2 * m + 3_000,
            started_at=t0 + 46_000 + 2 * m + 2_000,
            tool_name="read",
            phase="running",
            intent="Reading new logs",
        ),
    ]
    plan_close_run = collapse_plan(
        build_rows(close_running),
        live=True,
        active_turn_started_at_ms=t0 + 46_000 + 2 * m,
    )
    assert len(plan_close_run.runs[0].segments) == 1
    seg_run = plan_close_run.runs[0].segments[0]
    assert seg_run.facts.active_elapsed_base_s == pytest.approx(35.0)
    assert seg_run.facts.active_started_at_ms == t0 + 46_000 + 2 * m + 2_000
    assert seg_run.facts.latest_intent == "Reading new logs"

    # > 5m gap separates; 4m chain crossing > 15m cap separates; -3h jump fails closed (R5).
    assert _are_invocations_close(t0, t0 + INVOCATION_LUMP_GAP_MS, t0) is True
    assert _are_invocations_close(t0, t0 + INVOCATION_LUMP_GAP_MS + 1, t0) is False
    assert _are_invocations_close(t0 + 12 * m, t0 + INVOCATION_LUMP_MAX_SPAN_MS, t0) is True
    assert _are_invocations_close(t0 + 12 * m, t0 + INVOCATION_LUMP_MAX_SPAN_MS + 1, t0) is False
    assert _are_invocations_close(t0, t0 - 3 * 60 * m, t0) is False  # R5 backward jump!
    assert _are_invocations_close(0.0, t0, 0.0) is False

    # Backward clock jump (-3h) inside records must fail closed and split into 2 bars.
    backward_records = [
        CondenseRecord(kind="user", id="u0", ts=t0, text="Watch"),
        CondenseRecord(kind="assistant", id="a0", ts=t0 + 500, text="Ok.", stop_reason="stop"),
        CondenseRecord(kind="wake", id="w1", ts=t0 + 10_000, text="Wake 1", invocation_start=True),
        CondenseRecord(
            kind="tool", id="t1", ts=t0 + 20_000, tool_name="bash", phase="done", duration_s=10.0
        ),
        CondenseRecord(kind="tool", id="z1", ts=t0 + 21_000, tool_name="no_reply", phase="done"),
        CondenseRecord(
            kind="wake",
            id="w2",
            ts=t0 - 3 * 60 * m,
            text="Clock jumped backward",
            invocation_start=True,
        ),
        CondenseRecord(
            kind="tool",
            id="t2",
            ts=t0 - 3 * 60 * m + 2_000,
            tool_name="read",
            phase="running",
        ),
    ]
    plan_back = collapse_plan(build_rows(backward_records), live=True)
    assert len(plan_back.runs[0].segments) == 2

    # 3. D2 guard: 12 periodic settled peers (every 30m) + live 13th peer arriving 3s
    # after peer #12 must preserve all 12 settled peers in ONE QuietGroup (never stealing #12).
    d2_records: list[CondenseRecord] = [
        CondenseRecord(kind="user", id="u0", ts=t0, text="Listen"),
        CondenseRecord(
            kind="assistant", id="a0", ts=t0 + 500, text="Listening.", stop_reason="stop"
        ),
    ]
    for idx in range(1, 13):
        pt = t0 + idx * 30 * m
        d2_records.extend(
            [
                CondenseRecord(
                    kind="peer",
                    id=f"p{idx}",
                    ts=pt,
                    body=f"Ping {idx}",
                    invocation_start=True,
                ),
                CondenseRecord(
                    kind="tool",
                    id=f"pt{idx}",
                    ts=pt + 2_000,
                    tool_name="read",
                    phase="done",
                    duration_s=2.0,
                ),
                CondenseRecord(
                    kind="tool",
                    id=f"pz{idx}",
                    ts=pt + 3_000,
                    tool_name="no_reply",
                    phase="done",
                ),
            ]
        )
    p13_ts = t0 + 12 * 30 * m + 6_000  # only 3s after pz12!
    d2_records.extend(
        [
            CondenseRecord(kind="peer", id="p13", ts=p13_ts, body="Urgent", invocation_start=True),
            CondenseRecord(
                kind="tool", id="pt13", ts=p13_ts + 1_000, tool_name="bash", phase="running"
            ),
        ]
    )
    plan_d2 = collapse_plan(build_rows(d2_records), live=True)
    assert len(plan_d2.runs[0].segments) == 2
    assert plan_d2.runs[0].segments[0].facts.group is not None
    assert plan_d2.runs[0].segments[0].facts.group.count == 12
    assert [r.record.id for r in plan_d2.runs[0].segments[1].rows] == ["p13", "pt13"]

    # 4. R2: Head-cut span retains loaded tail `last_ts` while keeping `first_ts`/group None.
    head_cut_records = [
        CondenseRecord(kind="wake", id="w1", ts=t0 + 10_000, text="Wake 1", invocation_start=True),
        CondenseRecord(
            kind="tool", id="t1", ts=t0 + 20_000, tool_name="bash", phase="done", duration_s=5.0
        ),
        CondenseRecord(kind="tool", id="z1", ts=t0 + 21_000, tool_name="no_reply", phase="done"),
        CondenseRecord(kind="wake", id="w2", ts=t0 + 30 * m, text="Wake 2", invocation_start=True),
        CondenseRecord(
            kind="tool",
            id="t2",
            ts=t0 + 30 * m + 4_000,
            tool_name="read",
            phase="done",
            duration_s=4.0,
        ),
        CondenseRecord(
            kind="tool", id="z2", ts=t0 + 30 * m + 5_000, tool_name="no_reply", phase="done"
        ),
    ]
    plan_hc = collapse_plan(build_rows(head_cut_records), live=False, older_rows_exist=True)
    hc_seg = plan_hc.runs[0].segments[0]
    assert hc_seg.facts.partial is True
    assert hc_seg.facts.first_ts is None
    assert hc_seg.facts.last_ts == t0 + 30 * m + 5_000
    assert hc_seg.facts.group is not None
    assert hc_seg.facts.group.first_ts is None
    assert hc_seg.facts.group.last_ts is None


def test_monitor_prompt_lifecycle_alerts_stay_visible_and_split_quiet_groups() -> None:
    """Desktop #2354: producer-typed monitor_prompt alerts (disabled/stalled/blind)
    stay visible while collapsed, split quiet groups, and never fold as internal
    episode origins — whereas routine deltas/restored notices condense normally
    even when prose mentions 'disabled' or notify=True."""
    from local_operator.session.condensed_projection import is_internal_episode_origin

    for alert_kind in ("disabled", "stalled", "blind"):
        alert = durable_record_from_entry(
            {
                "id": f"m-{alert_kind}",
                "ts": 102.0,
                "type": "message",
                "payload": {
                    "kind": "custom",
                    "custom_type": "monitor_prompt",
                    "details": {
                        "kind": alert_kind,
                        "name": "CI watch",
                        "text": f"Monitor {alert_kind}",
                    },
                },
            },
            seq=2,
        )
        assert alert is not None
        assert alert.monitor_alert is True
        assert stays_visible_while_collapsed(alert) is True
        assert is_internal_episode_origin(alert) is False

        # Splits a quiet group of routine monitor prompts instead of folding inside it.
        routine_before = CondenseRecord(
            kind="custom",
            id="m-before",
            ts=float(_TS + 1),
            text="delta 1",
            custom_type="monitor_prompt",
        )
        routine_after = CondenseRecord(
            kind="custom",
            id="m-after",
            ts=float(_TS + 3),
            text="delta 2",
            custom_type="monitor_prompt",
        )
        assert quiet_groups_of([routine_before, alert, routine_after]) == []

        # Splits collapsed tool work inside a turn and stays visible.
        records = [
            CondenseRecord(kind="user", id="u-0", ts=float(_TS), text="Watch CI"),
            _fold_tool("t-1", 1, "read"),
            alert,
            _fold_tool("t-2", 3, "bash"),
            CondenseRecord(
                kind="assistant",
                id="a-0",
                ts=float(_TS + 4),
                text="Investigating.",
                streaming=False,
                stop_reason="stop",
            ),
        ]
        plan = collapse_plan(build_rows(records), live=False, mode="by-turn")
        hidden = {
            r.record.id
            for run in plan.runs
            for seg in run.segments
            if seg.collapsed
            for r in seg.rows
        }
        assert alert.id not in hidden
        assert "t-1" in hidden and "t-2" in hidden

    # Routine deltas and non-alert kinds (including restored, notify=True, prose
    # containing "disabled", and unhashable/non-string kinds) must NOT crash or
    # become monitor alerts and still condense.
    for idx, details in enumerate(
        [
            {"kind": "restored", "name": "CI watch", "text": "Monitor restored"},
            {"notify": True, "text": "Service disabled in staging diff"},
            {"text": "Routine monitor delta"},
            {"kind": ["disabled"], "text": "x"},
            {"kind": {"a": 1}, "text": "x"},
            {"kind": 123, "text": "x"},
            {"kind": None, "text": "x"},
        ]
    ):
        routine = durable_record_from_entry(
            {
                "id": f"m-routine-{idx}",
                "ts": 200.0 + idx,
                "type": "message",
                "payload": {
                    "kind": "custom",
                    "custom_type": "monitor_prompt",
                    "details": details,
                },
            },
            seq=idx,
        )
        assert routine is not None
        assert routine.monitor_alert is False
        assert stays_visible_while_collapsed(routine) is False
        assert is_internal_episode_origin(routine) is True


def test_detached_video_jobs_video_status_and_video_job_results_parity() -> None:
    """Desktop #2357: detached generate_video registrations, in-flight generate_video
    calls, completed video_status polls, and standalone video job_result receipts
    (including empty-text media receipts) stay inline, split quiet groups, and
    attach bounded video MediaRefs while rejecting invalid/faulted shapes."""
    from local_operator.session.condensed_projection import (
        is_trace_foldable,
        is_video_receipt,
        owns_detached_media_job,
        video_job_id_of,
    )

    digest_a = "0123456789abcdef0123456789abcdef"
    digest_b = "fedcba9876543210fedcba9876543210"

    # 1. Queued detached generate_video registration pins inline, splits quiet groups,
    #    and is excluded from trace folds.
    gv_queued = durable_record_from_entry(
        {
            "id": "e-gv-q",
            "ts": 100.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c-gv-q",
                "tool_name": "generate_video",
                "content": [{"text": "Queued video job vid_1"}],
                "provider_payload": {"details": {"stage": "queued", "job_id": "vid_1"}},
            },
        },
        seq=1,
    )
    assert gv_queued is not None
    assert gv_queued.is_video_job is True
    assert owns_detached_media_job(gv_queued) is True
    assert owns_material_artifact(gv_queued) is True
    assert is_trace_foldable(gv_queued) is False

    # Negative controls for video_job_id_of: failed, stopped, skipped/__fault, inline media, bad id
    assert (
        video_job_id_of(
            "generate_video",
            phase="done",
            is_error=True,
            stopped=False,
            never_sent=False,
            not_run_kind=None,
            not_run_reason=None,
            has_media=False,
            details={"stage": "queued", "job_id": "vid_1"},
        )
        is None
    )
    assert (
        video_job_id_of(
            "generate_video",
            phase="done",
            is_error=False,
            stopped=True,
            never_sent=False,
            not_run_kind=None,
            not_run_reason=None,
            has_media=False,
            details={"stage": "queued", "job_id": "vid_1"},
        )
        is None
    )
    assert (
        video_job_id_of(
            "generate_video",
            phase="done",
            is_error=False,
            stopped=False,
            never_sent=False,
            not_run_kind="skipped",
            not_run_reason=None,
            has_media=False,
            details={"stage": "queued", "job_id": "vid_1"},
        )
        is None
    )
    assert (
        video_job_id_of(
            "generate_video",
            phase="done",
            is_error=False,
            stopped=False,
            never_sent=False,
            not_run_kind=None,
            not_run_reason=None,
            has_media=False,
            details={"stage": "queued", "job_id": "vid_1", "__fault": "denied"},
        )
        is None
    )
    assert (
        video_job_id_of(
            "generate_video",
            phase="done",
            is_error=False,
            stopped=False,
            never_sent=False,
            not_run_kind=None,
            not_run_reason=None,
            has_media=True,
            details={"stage": "queued", "job_id": "vid_1"},
        )
        is None
    )
    assert (
        video_job_id_of(
            "generate_video",
            phase="done",
            is_error=False,
            stopped=False,
            never_sent=False,
            not_run_kind=None,
            not_run_reason=None,
            has_media=False,
            details={"stage": "queued", "job_id": "bad/id\n"},
        )
        is None
    )

    # 2. In-flight generate_video is excluded from trace folds and pinned inline.
    gv_running = _fold_tool("tool:gv-run", 2, "generate_video", phase="running")
    assert is_trace_foldable(gv_running) is False
    live_plan = collapse_plan(
        build_rows(
            [
                CondenseRecord(kind="user", id="u-live", ts=float(_TS), text="Make a clip"),
                _fold_tool("t-1", 1, "read"),
                gv_running,
            ]
        ),
        live=True,
        mode="by-turn",
    )
    live_hidden = {
        r.record.id
        for run in live_plan.runs
        for seg in run.segments
        if seg.collapsed
        for r in seg.rows
    }
    assert gv_running.id not in live_hidden

    # 3. Completed video_status (state="completed" AND direct cold poll)
    #    pins inline + attaches Video MediaRef.
    vs_completed = durable_record_from_entry(
        {
            "id": "e-vs-done",
            "ts": 101.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c-vs-done",
                "tool_name": "video_status",
                "content": [{"text": "Video ready"}],
                "provider_payload": {
                    "details": {
                        "job_id": "vid_2",
                        "state": "completed",
                        "content_type": "video/mp4",
                        "digest": digest_a,
                        "duration_s": 5.5,
                    }
                },
            },
        },
        seq=2,
    )
    assert vs_completed is not None
    assert vs_completed.has_video_receipt is True
    assert owns_detached_media_job(vs_completed) is True
    assert is_trace_foldable(vs_completed) is False
    assert len(vs_completed.media_refs) == 1
    assert vs_completed.media_refs[0].id == f"video:vid_2:{digest_a}"
    assert vs_completed.media_refs[0].kind == "video"
    assert vs_completed.media_refs[0].duration_s == 5.5

    vs_direct = durable_record_from_entry(
        {
            "id": "e-vs-direct",
            "ts": 102.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c-vs-direct",
                "tool_name": "video_status",
                "content": [{"text": "Video ready"}],
                "provider_payload": {
                    "details": {
                        "job": "vid_3",
                        "content_type": "video/webm",
                        "digests": ["not-a-digest", digest_b],
                    }
                },
            },
        },
        seq=3,
    )
    assert vs_direct is not None
    assert vs_direct.has_video_receipt is True
    assert vs_direct.media_refs[0].id == f"video:vid_3:{digest_b}"
    assert vs_direct.media_refs[0].mime_type == "video/webm"

    # Non-completed / failed / non-video / faulted video_status must NOT pin as video receipt.
    for bad_idx, (bad_details, bad_err) in enumerate(
        [
            ({"job_id": "vid_4", "state": "running"}, False),
            ({"job_id": "vid_4", "state": "failed"}, False),
            ({"job_id": "vid_4", "state": "completed", "content_type": "image/png"}, False),
            (
                {
                    "job_id": "vid_4",
                    "state": "completed",
                    "content_type": "video/mp4",
                    "material": "music",
                },
                False,
            ),
            (
                {
                    "job_id": "vid_4",
                    "state": "completed",
                    "content_type": "video/mp4",
                    "material": None,
                },
                False,
            ),
            (
                {
                    "job_id": "vid_4",
                    "state": "completed",
                    "content_type": "video/mp4",
                    "__fault": "aborted",
                },
                False,
            ),
            ({"job_id": "vid_4", "state": "completed", "content_type": "video/mp4"}, True),
        ]
    ):
        bad_vs = durable_record_from_entry(
            {
                "id": f"e-vs-bad-{bad_idx}",
                "ts": 110.0 + bad_idx,
                "type": "message",
                "payload": {
                    "role": "tool",
                    "tool_call_id": f"c-vs-bad-{bad_idx}",
                    "tool_name": "video_status",
                    "is_error": bad_err,
                    "content": [{"text": "status"}],
                    "provider_payload": {"details": bad_details},
                },
            },
            seq=10 + bad_idx,
        )
        assert bad_vs is not None
        assert bad_vs.has_video_receipt is False
        assert owns_detached_media_job(bad_vs) is False

    # 4. job_result video receipt (including empty-text row!) admits, pins inline,
    #    splits quiet groups, and attaches video MediaRef.
    jr_empty_video = durable_record_from_entry(
        {
            "id": "e-jr-vid",
            "ts": 120.0,
            "type": "message",
            "payload": {
                "kind": "custom",
                "custom_type": "job_result",
                "details": {
                    "text": "",
                    "job": "vid_1",
                    "job_id": "obs_1",
                    "content_type": "video/mp4",
                    "digest": digest_a,
                    "duration_s": 8,
                },
            },
        },
        seq=20,
    )
    assert jr_empty_video is not None
    assert jr_empty_video.has_video_receipt is True
    assert owns_material_artifact(jr_empty_video) is True
    assert len(jr_empty_video.media_refs) == 1
    assert jr_empty_video.media_refs[0].id == f"video:vid_1:{digest_a}"

    # Empty non-media job_result still returns None; malformed video details fail is_video_receipt.
    assert (
        durable_record_from_entry(
            {
                "id": "e-jr-empty",
                "ts": 121.0,
                "type": "message",
                "payload": {"kind": "custom", "custom_type": "job_result", "details": {"text": ""}},
            },
            seq=21,
        )
        is None
    )
    assert is_video_receipt({"job_id": "vid_1", "content_type": "video/mp4"}) is False
    assert (
        is_video_receipt(
            {
                "job_id": "vid_1",
                "content_type": "video/mp4",
                "media_result": True,
                "material": "music",
            }
        )
        is False
    )
    assert (
        is_video_receipt(
            {
                "job": "vid_1",
                "job_id": "obs_1",
                "content_type": "video/mp4",
                "media_result": True,
                "material": None,
            }
        )
        is False
    )
    assert (
        is_video_receipt({"job_id": "vid_1", "content_type": "audio/mpeg", "media_result": True})
        is False
    )

    # All three (generate_video queued, video_status completed, job_result video)
    # pin inline and split quiet groups in collapse_plan + quiet_groups_of.
    for splitter in (gv_queued, vs_completed, jr_empty_video):
        assert (
            quiet_groups_of(
                [
                    CondenseRecord(
                        kind="peer", id="p-a", ts=float(_TS), body="ping", sender=PeerSender()
                    ),
                    splitter,
                    CondenseRecord(
                        kind="peer", id="p-b", ts=float(_TS + 5), body="pong", sender=PeerSender()
                    ),
                ]
            )
            == []
        )
        turn_plan = collapse_plan(
            build_rows(
                [
                    CondenseRecord(kind="user", id="u-s", ts=float(_TS), text="Make video"),
                    _fold_tool("t-before", 1, "read"),
                    splitter,
                    _fold_tool("t-after", 3, "bash"),
                    CondenseRecord(
                        kind="assistant",
                        id="a-s",
                        ts=float(_TS + 4),
                        text="Done.",
                        streaming=False,
                        stop_reason="stop",
                    ),
                ]
            ),
            live=False,
            mode="by-turn",
        )
        turn_hidden = {
            r.record.id
            for run in turn_plan.runs
            for seg in run.segments
            if seg.collapsed
            for r in seg.rows
        }
        assert splitter.id not in turn_hidden
        assert "t-before" in turn_hidden and "t-after" in turn_hidden
