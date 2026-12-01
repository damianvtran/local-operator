"""TD-L1a fixtures for the private agent-server b7278a32 trace array, not live timing."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest

from local_operator.guard import _trace_recorder as trace

_MS = 1_000_000
_ORIGIN = 7_654_321_000_123
_END_MS = 86_400_000
_MAX_BYTES = 65_536
# DecisionToolClass at b7278a32, kept literal so vocabulary drift fails visibly.
_GO_CLASSES = ("shell", "file_write", "file_read", "browser", "web", "other")
_KIND = trace._SpanKind


def _span(
    clock: trace._LocalMonotonic,
    kind: trace._SpanKind,
    start_ns: int,
    end_ns: int,
    *,
    parent: trace._MeasuredSpan | None = None,
    tool_class: str | None = None,
    origin: int = _ORIGIN,
) -> trace._MeasuredSpan:
    return trace._MeasuredSpan(
        trace._SpanRef(),
        kind,
        clock,
        origin + start_ns,
        origin + end_ns,
        None if parent is None else parent.ref,
        tool_class,
    )


def _forest(origin: int = _ORIGIN) -> trace._SettledTaskTiming:
    clock = trace._LocalMonotonic()
    outer = _span(clock, _KIND.TOOL_WORK, 10 * _MS, 90 * _MS, tool_class="other", origin=origin)
    # The two tools overlap in the real ticks, not just after rounding. Approval
    # is inside shell, and queue ends before work; no enclosing job span exists.
    shell = _span(
        clock,
        _KIND.TOOL_WORK,
        20_200_000,
        64_100_000,
        parent=outer,
        tool_class="shell",
        origin=origin,
    )
    read = _span(
        clock,
        _KIND.TOOL_WORK,
        42 * _MS,
        72 * _MS,
        parent=outer,
        tool_class="file_read",
        origin=origin,
    )
    approval = _span(
        clock, _KIND.APPROVAL_WAIT, 43_800_000, 44_001_000, parent=shell, origin=origin
    )
    queue = _span(clock, _KIND.SUBAGENT_QUEUE, 0, 5 * _MS, origin=origin)
    model = _span(clock, _KIND.MODEL_CALL, 96 * _MS, 124 * _MS, origin=origin)
    zero = _span(clock, _KIND.MODEL_CALL, 19 * _MS, 19 * _MS, parent=outer, origin=origin)
    return trace._SettledTaskTiming(
        clock, origin, origin + 150 * _MS, (shell, zero, outer, read, approval, queue, model)
    )


def _single() -> trace._SettledTaskTiming:
    clock = trace._LocalMonotonic()
    span = _span(clock, _KIND.MODEL_CALL, 0, _MS)
    return trace._SettledTaskTiming(clock, _ORIGIN, _ORIGIN + _MS, (span,))


def _fixture_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = iter(uuid.UUID(int=i) for i in range(1, 13))
    monkeypatch.setattr(trace, "uuid", SimpleNamespace(uuid4=lambda: next(ids)))


def test_closed_forest_bytes_and_fresh_scoped_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    _fixture_ids(monkeypatch)
    task = _forest()
    body = trace._record_task_trace(task)
    # Compare complete bytes: roots omit the field (not null), no origin or
    # caller labels survive, and the forward link resolves past the omitted zero.
    assert body == (
        b'[{"span_id":"00000000000000000000000000000001",'
        b'"parent_span_id":"00000000000000000000000000000002",'
        b'"kind":"tool_work:shell","offset_ms":20,"duration_ms":45},'
        b'{"span_id":"00000000000000000000000000000002",'
        b'"kind":"tool_work:other","offset_ms":10,"duration_ms":80},'
        b'{"span_id":"00000000000000000000000000000003",'
        b'"parent_span_id":"00000000000000000000000000000002",'
        b'"kind":"tool_work:file_read","offset_ms":42,"duration_ms":30},'
        b'{"span_id":"00000000000000000000000000000004",'
        b'"parent_span_id":"00000000000000000000000000000001",'
        b'"kind":"external_wait","offset_ms":43,"duration_ms":2},'
        b'{"span_id":"00000000000000000000000000000005",'
        b'"kind":"queue","offset_ms":0,"duration_ms":5},'
        b'{"span_id":"00000000000000000000000000000006",'
        b'"kind":"model_call","offset_ms":96,"duration_ms":28}]'
    )
    # Nothing is joined by absolute tick values or by refs reused across arrays.
    assert trace._normalize_task_trace(task) == trace._normalize_task_trace(_forest(-_ORIGIN))
    again = trace._record_task_trace(task)
    assert again is not None
    assert {row["span_id"] for row in json.loads(body)}.isdisjoint(
        row["span_id"] for row in json.loads(again)
    )
    assert json.loads(again)[0]["parent_span_id"] == json.loads(again)[1]["span_id"]


def test_tool_vocabulary_matches_go_subset() -> None:
    assert trace.TOOL_CLASSES == frozenset(_GO_CLASSES)
    task = _single()
    for tool_class in _GO_CLASSES:
        tool = replace(task.spans[0], kind=_KIND.TOOL_WORK, tool_class=tool_class)
        body = trace._record_task_trace(replace(task, spans=(tool,)))
        assert body is not None and json.loads(body)[0]["kind"] == f"tool_work:{tool_class}"


@pytest.mark.parametrize("kind", ["plan", "review_wait", "ci_wait", "queue", "job_work"])
def test_unmeasured_or_synthetic_kinds_not_admitted(kind: str) -> None:
    task = _single()
    untyped = replace(task.spans[0], kind=cast(trace._SpanKind, kind))
    assert trace._record_task_trace(replace(task, spans=(untyped,))) is None


@pytest.mark.parametrize("source", list(trace._UnavailableTiming))
def test_unavailable_clock_at_any_level_withholds_all(source: trace._UnavailableTiming) -> None:
    task = _single()
    assert trace._record_task_trace(replace(task, clock=source)) is None
    unavailable = replace(task.spans[0], ref=trace._SpanRef(), clock=source)
    assert trace._record_task_trace(replace(task, spans=(*task.spans, unavailable))) is None


@pytest.mark.parametrize("changes", [{"settled_ns": None}, {"origin_ns": None}, {"settled_ns": 0}])
def test_needs_origin_and_settle(changes: dict[str, int | None]) -> None:
    assert trace._record_task_trace(replace(_single(), **changes)) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"start_ns": None},
        {"end_ns": None},
        {"start_ns": _ORIGIN - 1},
        {"end_ns": _ORIGIN + _MS + 1},
        {"start_ns": _ORIGIN + 2, "end_ns": _ORIGIN + 1},
        {"end_ns": float(_ORIGIN + 1)},
        {"end_ns": True},
        {"clock": trace._LocalMonotonic()},
        {"kind": _KIND.TOOL_WORK},
        {"kind": _KIND.TOOL_WORK, "tool_class": "command:/private/fixture"},
        {"tool_class": "shell"},
        {"ref": "raw-forge-id"},
        {"parent_ref": "raw-parent-job"},
    ],
)
def test_bad_span_withholds_whole_task(changes: dict[str, object]) -> None:
    task = _single()
    bad = replace(task.spans[0], ref=trace._SpanRef())
    broken = replace(bad, **changes)
    assert trace._record_task_trace(replace(task, spans=(*task.spans, broken))) is None


def test_exact_zero_is_omitted_but_one_ns_is_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    _fixture_ids(monkeypatch)
    task = _single()
    span = task.spans[0]
    zero = replace(span, start_ns=_ORIGIN + 1, end_ns=_ORIGIN + 1)
    sub_ms = replace(span, ref=trace._SpanRef(), start_ns=_ORIGIN + 2, end_ns=_ORIGIN + 3)
    assert trace._record_task_trace(replace(task, spans=(zero,))) is None
    assert trace._record_task_trace(replace(task, spans=(zero, sub_ms))) == (
        b'[{"span_id":"00000000000000000000000000000001",'
        b'"kind":"model_call","offset_ms":0,"duration_ms":1}]'
    )


def test_broken_links_never_become_roots_or_stretch_parent() -> None:
    task = _single()
    parent = replace(task.spans[0], start_ns=_ORIGIN + 10, end_ns=_ORIGIN + 20)
    child = replace(parent, ref=trace._SpanRef(), parent_ref=parent.ref)
    # Both one-ns containment failures round to exactly [0, 1) ms. Check raw ticks.
    for spans in (
        (parent, replace(child, start_ns=_ORIGIN + 9)),
        (parent, replace(child, end_ns=_ORIGIN + 21)),
        (replace(parent, end_ns=parent.start_ns), child),
        (child,),
        (parent, parent),
        (replace(parent, parent_ref=parent.ref),),
        (replace(parent, parent_ref=child.ref), child),
    ):
        assert trace._record_task_trace(replace(task, spans=spans)) is None


def test_exact_extent_and_span_count_match_go_limits() -> None:
    task = _single()
    assert isinstance(task.clock, trace._LocalMonotonic)
    clock = task.clock
    # The same longest-class chain as Go's capacity case, with parents later
    # in the array. This checks flat serialization at maximum graph depth.
    end_ns = _END_MS * _MS
    refs = tuple(trace._SpanRef() for _ in range(256))
    spans = tuple(
        trace._MeasuredSpan(
            ref,
            _KIND.TOOL_WORK,
            clock,
            _ORIGIN + 10_000_000 * _MS,
            _ORIGIN + end_ns,
            refs[i + 1] if i + 1 < len(refs) else None,
            "file_write",
        )
        for i, ref in enumerate(refs)
    )
    limit = replace(task, settled_ns=_ORIGIN + end_ns, spans=spans)
    body = trace._record_task_trace(limit)
    assert body is not None and len(body) < _MAX_BYTES
    rows = json.loads(body)
    assert len(rows) == 256
    assert rows[-2]["parent_span_id"] == rows[-1]["span_id"]
    assert "parent_span_id" not in rows[-1]
    assert rows[0]["offset_ms"] + rows[0]["duration_ms"] == _END_MS
    assert trace._record_task_trace(replace(limit, settled_ns=_ORIGIN + end_ns + 1)) is None
    # Even a 257th span that rounds to no record must not bypass the input cap.
    zero = _span(clock, _KIND.MODEL_CALL, 0, 0)
    assert trace._record_task_trace(replace(limit, spans=(*spans, zero))) is None


def test_byte_cap_and_overflow_without_trimming(monkeypatch: pytest.MonkeyPatch) -> None:
    # Canonical compact output cannot naturally fill 64 KiB. Like Go's boundary
    # test, pad a valid array to exercise the actual byte cap, not a lowered one.
    task = _single()

    def padded(rows: object, *, separators: tuple[str, str]) -> str:
        return json.dumps(rows, separators=separators).ljust(size)

    monkeypatch.setattr(trace, "json", SimpleNamespace(dumps=padded))
    size = _MAX_BYTES
    body = trace._record_task_trace(task)
    assert body is not None and len(body) == _MAX_BYTES and len(json.loads(body)) == 1
    size += 1
    assert trace._record_task_trace(task) is None


def test_success_refusal_and_rng_failure_are_silent(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _single()
    with caplog.at_level(logging.DEBUG):
        assert trace._record_task_trace(task) is not None
        assert trace._record_task_trace(replace(task, settled_ns=None)) is None

        def failed_entropy() -> uuid.UUID:
            raise OSError("/private/fixture-path/raw-id")

        monkeypatch.setattr(trace, "uuid", SimpleNamespace(uuid4=failed_entropy))
        assert trace._record_task_trace(task) is None
        monkeypatch.setattr(trace, "uuid", SimpleNamespace(uuid4=lambda: uuid.UUID(int=1)))
        assert trace._record_task_trace(_forest()) is None  # Duplicate entropy never ships a graph.

    assert not caplog.records
    assert capsys.readouterr() == ("", "")
