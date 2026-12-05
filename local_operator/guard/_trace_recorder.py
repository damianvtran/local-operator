"""TD-L1a: reduce a settled task fixture to the private trace-detail array.

This is an unwired fixture boundary, not an event collector, store, or consent
check. The caller supplies actual start/end readings on one uninterrupted local
monotonic clock; the job's origin and settle bound the array but are not spans.
No trace means not recorded, not zero activity. Aggregate activity is separate.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from enum import Enum, auto
from typing import Final

from local_operator.guard.decisions import TOOL_CLASSES

# Private parser bounds from agent-server b7278a32, not a coverage promise.
_NS_PER_MS: Final = 1_000_000
_MAX_END_MS: Final = 86_400_000
_MAX_SPANS: Final = 256
_MAX_BYTES: Final = 64 * 1024


class _LocalMonotonic:
    """Identity of an uninterrupted local clock epoch, supplied by the fixture.

    Share only with observations verified to use the origin's clock. Equal-looking
    tick values across hosts or restarts are not proof of a shared clock.
    """

    __slots__ = ()


class _UnavailableTiming(Enum):
    UNTRUSTED = auto()
    UNMEASURED = auto()
    RESTARTED = auto()
    REMOTE = auto()


class _SpanRef:
    """An in-memory link, not a job/call id or a value to serialize."""

    __slots__ = ()


class _SpanKind(Enum):
    # Only admitted measurement sources, not every kind accepted by the parser.
    MODEL_CALL = "model_call"
    TOOL_WORK = "tool_work"
    APPROVAL_WAIT = "external_wait"
    SUBAGENT_QUEUE = "queue"  # Real registration to runner entry, not a job-work span.


@dataclass(frozen=True, slots=True, repr=False)
class _MeasuredSpan:
    ref: _SpanRef
    kind: _SpanKind
    clock: _LocalMonotonic | _UnavailableTiming
    start_ns: int | None
    end_ns: int | None
    # None is the caller's explicit assertion of an independent root, not a
    # fallback for a missing parent. An early-returning launch tool isn't a parent.
    parent_ref: _SpanRef | None
    tool_class: str | None = None


@dataclass(frozen=True, slots=True, repr=False)
class _SettledTaskTiming:
    """All observations for a task, including known unavailable ones.

    A fixture must mark lost or untrusted observations, not filter them out to
    make a partial trace pass. The clock token is an assertion, not attestation.
    """

    clock: _LocalMonotonic | _UnavailableTiming
    origin_ns: int | None
    settled_ns: int | None
    spans: tuple[_MeasuredSpan, ...]


@dataclass(frozen=True, slots=True)
class _RelativeSpan:
    kind: str
    offset_ms: int
    duration_ms: int
    parent_index: int | None


def _kind_of(span: _MeasuredSpan) -> str | None:
    if type(span.kind) is not _SpanKind:
        return None
    if span.kind is _SpanKind.TOOL_WORK:
        tool_class = span.tool_class
        if type(tool_class) is str and tool_class in TOOL_CLASSES:
            return f"tool_work:{tool_class}"
        return None
    # The decision class belongs to tool work only; never accept extra labels.
    return span.kind.value if span.tool_class is None else None


def _acyclic(parents: list[int | None]) -> bool:
    # Equal intervals can contain each other (even before rounding). Check the
    # links separately, with no recursion and no assumed parent-before-child order.
    done: set[int] = set()
    for i in range(len(parents)):
        path: set[int] = set()
        node: int | None = i
        while node is not None and node not in done:
            if node in path:
                return False
            path.add(node)
            node = parents[node]
        done.update(path)
    return True


def _normalize_task_trace(task: _SettledTaskTiming) -> tuple[_RelativeSpan, ...] | None:
    if type(task) is not _SettledTaskTiming or type(task.clock) is not _LocalMonotonic:
        return None
    origin, settled = task.origin_ns, task.settled_ns
    if (
        type(origin) is not int
        or type(settled) is not int
        or not 0 <= settled - origin <= _MAX_END_MS * _NS_PER_MS
        or type(task.spans) is not tuple
        or not 0 < len(task.spans) <= _MAX_SPANS
    ):
        return None

    by_ref: dict[_SpanRef, int] = {}
    bounds: list[tuple[int, int]] = []
    kinds: list[str] = []
    for i, span in enumerate(task.spans):
        if type(span) is not _MeasuredSpan or span.clock is not task.clock:
            return None
        start, end = span.start_ns, span.end_ns
        if (
            type(span.ref) is not _SpanRef
            or span.ref in by_ref
            or type(start) is not int
            or type(end) is not int
            or not origin <= start <= end <= settled
        ):
            return None
        kind = _kind_of(span)
        if kind is None:
            return None
        by_ref[span.ref] = i
        bounds.append((start, end))
        kinds.append(kind)

    # Validate the complete input, including zero-length intervals, before rounding
    # or emitting anything. Rounding alone can hide real containment violations.
    parents: list[int | None] = []
    for span, (start, end) in zip(task.spans, bounds, strict=True):
        parent_ref = span.parent_ref
        if parent_ref is None:
            parents.append(None)
            continue
        if type(parent_ref) is not _SpanRef or parent_ref not in by_ref:
            return None
        parent = by_ref[parent_ref]
        parent_start, parent_end = bounds[parent]
        if not parent_start <= start <= end <= parent_end:
            return None
        parents.append(parent)
    if not _acyclic(parents):
        return None

    # Zero is not a positive observation. A kept interval cannot have an omitted
    # parent: exact containment rules out positive work inside a zero interval.
    kept = [i for i, (start, end) in enumerate(bounds) if start < end]
    ordinals = {i: ordinal for ordinal, i in enumerate(kept)}
    rows: list[_RelativeSpan] = []
    for i in kept:
        start, end = bounds[i]
        # Round endpoints outward (<1 ms per endpoint), not independent durations.
        # Monotone rounding preserves containment and a real sub-ms interval stays positive.
        offset_ms = (start - origin) // _NS_PER_MS
        end_ms = (end - origin + _NS_PER_MS - 1) // _NS_PER_MS
        parent_index = parents[i]
        rows.append(
            _RelativeSpan(
                kinds[i],
                offset_ms,
                end_ms - offset_ms,
                None if parent_index is None else ordinals[parent_index],
            )
        )
    return tuple(rows) or None


def _record_task_trace(task: _SettledTaskTiming) -> bytes | None:
    """Return a compact private candidate or nothing, without logging or storing it."""
    spans = _normalize_task_trace(task)
    if spans is None:
        return None
    # A call creates a fresh id namespace. The pure reducer resolved local links
    # to ordinals, so not even a hash of the task or its raw references is carried.
    try:
        ids = [uuid.uuid4().hex for _ in spans]
    except OSError:
        return None
    if len(set(ids)) != len(ids):
        return None
    rows: list[dict[str, str | int]] = []
    for span_id, span in zip(ids, spans, strict=True):
        row: dict[str, str | int] = {"span_id": span_id}
        if span.parent_index is not None:
            row["parent_span_id"] = ids[span.parent_index]
        row.update(kind=span.kind, offset_ms=span.offset_ms, duration_ms=span.duration_ms)
        rows.append(row)
    body = json.dumps(rows, separators=(",", ":")).encode("ascii")
    # Test the exact bytes; there is no trimming or partial trace on overflow.
    return body if len(body) <= _MAX_BYTES else None
