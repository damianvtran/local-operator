"""C4 work-only session buffers, trace capture, Finish flow, and single-destination v2 uploader.

ELIMINATES MULTI-ORG FAN-OUT AND FIXES THE PROCESS-BOUNDARY SINK GAP.
* Every captured decision, settled task span, attributed review cycle, and
  normalized monotonic trace is buffered IN MEMORY per bound work session
  (:class:`WorkSessionBuffer`) — never in a shared install-wide queue and
  never carrying raw prompt or tool content.
* :func:`ensure_work_runtime_sinks` installs lightweight ContextVar-gated sinks
  during session runtime initialization (TUI, CLI, ``exec_worker``, AND
  ``lop serve``), closing the process-boundary gap at zero cost for unshared
  and non-Team sessions.
* Only on **Finish work session** (:func:`finish_work_session`) — after durable
  ``.guard-sealed`` sealing, fresh privacy/authority rechecks, and zero-egress
  :mod:`local_operator.guard.local_checker` returning ``work_only`` — are typed
  records promoted into :class:`~local_operator.guard.v2_queue.GuardV2Queue`,
  strictly pinned to ONE ``(account_id, tenant_id, install_id)``.
* :class:`WorkV2Uploader` signs and sends ``guard_batch_v2`` (NO ``posture``!)
  to ``POST /v1/guard/ingest`` and ``guard_trace_v2`` to ``POST /v1/guard/traces``
  for each destination independently, serialized under :func:`handoff_lock`
  against Pause, Guard Stop, local-team move, and privacy vetoes.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import functools
import hashlib
import inspect
import json
import logging
import os
import secrets
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from local_operator.atomic_files import is_link
from local_operator.session import temporary as _temp

from . import _trace_recorder as _tr
from . import activity as _act
from . import decisions as _dec
from . import diagnostics as _diag
from . import dispatch_gate
from . import friction as _friction
from . import ingest, install_key, team_names
from .consent import (
    OFFER_WORK_SAFETY_V1,
    GuardConsentHost,
    guard_consent_path,
    read_observability_enrichment,
)
from .local_checker import VERDICT_WORK_ONLY, check_session
from .optional_consent import OptionalConsent, Witness, witness
from .session_scope import (
    SHARE_STATE_CHECKING,
    SHARE_STATE_NOT_SHARED,
    SHARE_STATE_PRIVATE,
    SHARE_STATE_QUEUED,
    SHARE_STATE_SHARED,
    WORK_SCOPE_FILENAME,
    get_session_guard_status,
    is_session_sealed,
    load_bounded_session_messages,
    read_work_binding,
    seal_work_session,
    update_binding_state,
)
from .v2_queue import (
    FAMILY_DECISIONS,
    FAMILY_REVIEW_CYCLES,
    FAMILY_TASK_TIME,
    FAMILY_TRACES,
    V2_BATCH_FAMILIES,
    V2_TTL_DAYS,
    GuardV2Queue,
    QueuedV2Row,
)
from .work_safety import Approval, SafetyCounters
from .work_safety_approval import ApprovalSessionTracker, read_standing_policy_v1
from .work_scope import (
    TEAM_SOURCE_ORG,
    WorkScopeStore,
    account_id_for_config,
    handoff_lock,
    work_scope_path,
)

logger = logging.getLogger(__name__)

_MAX_BUFFER_DECISIONS: Final = 1024
_MAX_BUFFER_TASKS: Final = 256
_MAX_BUFFER_REVIEWS: Final = 64
_MAX_BUFFER_TRACES: Final = 64

_OPEN_REVIEW_STATES: Final = frozenset({"open", "draft"})

# ContextVars binding the active async/thread execution context to ONE session.
_ACTIVE_SESSION: contextvars.ContextVar[tuple[Path, str] | None] = contextvars.ContextVar(
    "guard_active_work_session", default=None
)
_ACTIVE_TEAM: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "guard_active_work_team", default=None
)

# Process-local refcount of sessions currently executing a live turn pipeline (S-9).
_RUNNING_TURNS_LOCK = threading.Lock()
_RUNNING_TURNS: dict[tuple[str, str], int] = {}
_LAST_TURN_EXIT_NS: dict[tuple[str, str], int] = {}

# Deduplication gate for non-blocking background v2 uploads per destination.
_FLUSH_LOCK = threading.Lock()
_IN_FLIGHT_FLUSHES: set[tuple[str, str, str, str]] = set()


@dataclass(frozen=True)
class AutoWorkDestination:
    """Resolved destination for seamless automatic selected-team Guard tracking."""

    account_id: str
    install_id: str
    tenant_id: str
    team_id: str
    team_name: str
    policy_gen: int
    live_scopes: frozenset[str]
    # A new base consent must not adopt a prior grant's in-memory backlog.
    consent_binding: tuple[int | None, int, int, float] | None = None


def current_work_session() -> tuple[Path, str] | None:
    """Return ``(config_dir, session_id)`` of the active work turn, or ``None``."""

    return _ACTIVE_SESSION.get()


def enter_work_turn(config_dir: Path | str, session_id: str) -> None:
    """Mark ``session_id`` as executing an active turn so Finish refuses to seal mid-turn."""

    key = _buffer_key(config_dir, session_id)
    with _RUNNING_TURNS_LOCK:
        _RUNNING_TURNS[key] = _RUNNING_TURNS.get(key, 0) + 1


def exit_work_turn(config_dir: Path | str, session_id: str) -> None:
    """Decrement the active-turn refcount for ``session_id``."""

    key = _buffer_key(config_dir, session_id)
    with _RUNNING_TURNS_LOCK:
        cur = _RUNNING_TURNS.get(key, 0)
        if cur <= 1:
            _RUNNING_TURNS.pop(key, None)
            _LAST_TURN_EXIT_NS[key] = time.monotonic_ns()
        else:
            _RUNNING_TURNS[key] = cur - 1


def clear_detached_work_context() -> None:
    """Explicitly clear inherited work-session ContextVars in detached background tasks (S-23)."""

    _ACTIVE_SESSION.set(None)
    _ACTIVE_TEAM.set(None)


def is_work_turn_running(config_dir: Path | str, session_id: str) -> bool:
    """Return ``True`` while a turn pipeline is actively running for ``session_id``."""

    key = _buffer_key(config_dir, session_id)
    with _RUNNING_TURNS_LOCK:
        return _RUNNING_TURNS.get(key, 0) > 0


@contextlib.contextmanager
def active_work_session(
    config_dir: Path | str, session_id: str, *, team_id: str | None = None
) -> Iterator[None]:
    """Scope guardrail decisions, settled tasks, traces, and review cycles to ``session_id``."""

    token = _ACTIVE_SESSION.set((Path(config_dir), session_id))
    team_token = _ACTIVE_TEAM.set(team_id or None) if team_id is not None else None
    try:
        yield
    finally:
        if team_token is not None:
            _ACTIVE_TEAM.reset(team_token)
        _ACTIVE_SESSION.reset(token)


# ---------------------------------------------------------------------------
# Active monotonic trace builder (wired to _trace_recorder.py)
# ---------------------------------------------------------------------------


class ActiveTraceBuilder:
    """Collects real ``time.monotonic_ns()`` spans for one task/turn inside a work session."""

    def __init__(self, *, workflow_class: str = _act.WORKFLOW_GENERAL) -> None:
        self.trace_id: str = uuid.uuid4().hex
        self.workflow_class = (
            workflow_class if workflow_class in _act.WORKFLOW_CLASSES else _act.WORKFLOW_OTHER
        )
        self._clock = _tr._LocalMonotonic()
        self._origin_ns = time.monotonic_ns()
        self.safety: SafetyCounters | None = None
        self.safety_only = False
        self._approval_evidence: object | None = None
        self._spans: list[_tr._MeasuredSpan] = []
        self._corrupted = False

    def external_wait_span_count(self) -> int:
        return sum(1 for span in self._spans if span.kind is _tr._SpanKind.APPROVAL_WAIT)

    def tool_work_span_count(self) -> int:
        return sum(1 for span in self._spans if span.kind is _tr._SpanKind.TOOL_WORK)

    def pin_safety(self, proof: Witness, root: Path, session_id: str) -> None:
        self.safety = SafetyCounters(proof)
        # Keep policy I/O and dispatch instrumentation off the unselected path.
        # A missing observer must not take down ordinary work or refusal counts.
        with contextlib.suppress(Exception):
            from . import approval_evidence

            approval_evidence.begin(self, root, session_id)

    def tool_wait(self) -> None:
        if self.safety is None or self.safety_only:
            return
        if self._approval_evidence is None:
            self.safety.tool_wait()
            return
        # The card and its dispatcher may both see this wait. Only the bound
        # observer can deduplicate it or reject a callback from an older turn;
        # a fallback count in parallel would resurrect a rejected callback.
        with contextlib.suppress(Exception):
            from . import approval_evidence

            approval_evidence.tool_wait(self)

    def finish_approvals(self, root: Path) -> None:
        if self._approval_evidence is not None:
            with contextlib.suppress(Exception):
                from . import approval_evidence

                approval_evidence.finish(self, root)

    def start_span(
        self,
        kind: _tr._SpanKind,
        *,
        tool_class: str | None = None,
        parent_ref: _tr._SpanRef | None = None,
    ) -> tuple[_tr._SpanRef, int, _tr._SpanKind, str | None, _tr._SpanRef | None]:
        return (_tr._SpanRef(), time.monotonic_ns(), kind, tool_class, parent_ref)

    def end_span(
        self,
        token: tuple[_tr._SpanRef, int, _tr._SpanKind, str | None, _tr._SpanRef | None],
    ) -> _tr._SpanRef | None:
        ref, start_ns, kind, tool_class, parent_ref = token
        end_ns = time.monotonic_ns()
        if len(self._spans) >= _tr._MAX_SPANS:
            self._corrupted = True
            return None
        self._spans.append(
            _tr._MeasuredSpan(
                ref=ref,
                kind=kind,
                clock=self._clock,
                start_ns=start_ns,
                end_ns=end_ns,
                parent_ref=parent_ref,
                tool_class=tool_class,
            )
        )
        return ref

    def record_measured_span(
        self,
        kind: _tr._SpanKind,
        start_ns: int,
        end_ns: int,
        *,
        tool_class: str | None = None,
        parent_ref: _tr._SpanRef | None = None,
    ) -> _tr._SpanRef | None:
        if len(self._spans) >= _tr._MAX_SPANS:
            self._corrupted = True
            return None
        ref = _tr._SpanRef()
        self._spans.append(
            _tr._MeasuredSpan(
                ref=ref,
                kind=kind,
                clock=self._clock,
                start_ns=start_ns,
                end_ns=end_ns,
                parent_ref=parent_ref,
                tool_class=tool_class,
            )
        )
        return ref

    def mark_unavailable(self) -> None:
        self._corrupted = True

    def finalize(
        self,
        *,
        outcome: str = _act.TERMINAL_DONE,
        day: str | None = None,
        enrichment: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Reduce collected monotonic spans via ``_trace_recorder._record_task_trace``."""

        if self._corrupted or not self._spans or outcome not in _act.TERMINAL_STATES:
            return None
        settled_ns = max(time.monotonic_ns(), *(s.end_ns or self._origin_ns for s in self._spans))
        task = _tr._SettledTaskTiming(
            clock=self._clock,
            origin_ns=self._origin_ns,
            settled_ns=settled_ns,
            spans=tuple(self._spans),
        )
        raw = _tr._record_task_trace(task)
        if raw is None:
            return None
        try:
            spans = json.loads(raw.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            return None
        record: dict[str, Any] = {
            "trace_id": self.trace_id,
            "day": day or _dt.datetime.now(_dt.UTC).date().isoformat(),
            "workflow_class": self.workflow_class,
            "outcome": outcome,
            "spans": spans,
        }
        if enrichment:
            record.update(ingest.sanitize_trace_enrichment(enrichment))
        return record if ingest.validate_trace_record(record) else None


# ---------------------------------------------------------------------------
# In-memory per-session work buffer (NO raw content)
# ---------------------------------------------------------------------------


def _v2_min_day(clock: Callable[[], float]) -> str:
    """Oldest UTC day still eligible for both promotion and upload (inclusive)."""

    today = _dt.datetime.fromtimestamp(clock(), _dt.UTC).date()
    return (today - _dt.timedelta(days=V2_TTL_DAYS)).isoformat()


@dataclass
class _AutoPending:
    """Settled candidates, not part of the next turn's attribution or manual Finish."""

    decisions: dict[str, _dec.GuardDecisionRecord] = field(default_factory=dict)
    contexts: dict[str, dict[str, Any]] = field(default_factory=dict)
    task_time: dict[str, _act.TaskTimeRecord] = field(default_factory=dict)
    review_cycles: dict[str, _act.ReviewCycleRecord] = field(default_factory=dict)
    traces: dict[str, dict[str, Any]] = field(default_factory=dict)

    def expire(self, min_day: str) -> None:
        # Staging validates canonical ISO days. Use each record's day, never
        # the time of the last failed attempt, so retries cannot renew the TTL.
        expired = [
            (family, rid)
            for family, records in (
                (FAMILY_DECISIONS, self.decisions),
                (FAMILY_TASK_TIME, self.task_time),
                (FAMILY_REVIEW_CYCLES, self.review_cycles),
            )
            for rid, record in records.items()
            if record.day < min_day
        ]
        expired.extend(
            (FAMILY_TRACES, rid) for rid, trace in self.traces.items() if trace["day"] < min_day
        )
        self.discard(expired)

    def discard(self, keys: Iterable[tuple[str, str]]) -> None:
        for family, rid in keys:
            if family == FAMILY_DECISIONS:
                self.decisions.pop(rid, None)
                self.contexts.pop(rid, None)
            elif family == FAMILY_TASK_TIME:
                self.task_time.pop(rid, None)
            elif family == FAMILY_REVIEW_CYCLES:
                self.review_cycles.pop(rid, None)
            elif family == FAMILY_TRACES:
                self.traces.pop(rid, None)


@dataclass
class WorkSessionBuffer:
    """In-memory typed-record buffer pinned to ONE bound work session."""

    config_dir: Path
    session_id: str
    account_id: str
    install_id: str
    tenant_id: str
    team_id: str
    policy_gen: int
    decisions: list[_dec.GuardDecisionRecord] = field(default_factory=list)
    task_time: list[_act.TaskTimeRecord] = field(default_factory=list)
    review_cycles: list[_act.ReviewCycleRecord] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)
    team_name: str = ""
    auto_bound: bool = False
    _review_salt: str = field(default_factory=lambda: secrets.token_hex(16))
    _review_seen: dict[str, str] = field(default_factory=dict)
    _decision_context: dict[str, dict[str, Any]] = field(default_factory=dict)
    _active_context: dict[str, Any] = field(default_factory=dict)
    _trace_decision_start_idx: int = 0
    _active_trace: ActiveTraceBuilder | None = None
    approval_tracker: ApprovalSessionTracker = field(default_factory=ApprovalSessionTracker)
    friction_tracker: _friction.FrictionSessionTracker = field(
        default_factory=_friction.FrictionSessionTracker
    )
    _has_settled_turn: bool = False
    consent_binding: tuple[int | None, int, int, float] | None = None
    _pending: _AutoPending = field(default_factory=_AutoPending, repr=False)
    promotion_failures: int = 0

    def clear(self) -> None:
        self.decisions.clear()
        self.task_time.clear()
        self.review_cycles.clear()
        self.traces.clear()
        self._review_seen.clear()
        self._decision_context.clear()
        self._active_context.clear()
        self._trace_decision_start_idx = 0
        self._active_trace = None
        self.approval_tracker.clear()
        self.friction_tracker.clear()
        self._has_settled_turn = False
        self._pending = _AutoPending()
        self.promotion_failures = 0

    def discard_work_safety(self) -> None:
        self.approval_tracker.clear()
        for trace in self._pending.traces.values():
            trace.pop("work_safety_v1", None)

    def set_active_context(
        self,
        *,
        model_id: str | None = None,
        team_label: str | None = None,
    ) -> None:
        """Stash sanitized active turn metadata so decisions capture exact context when firing."""

        raw: dict[str, Any] = {}
        if model_id is not None:
            raw["model_id"] = model_id
        if team_label is not None:
            raw["team_label"] = team_label
        if raw:
            self._active_context.update(ingest.sanitize_decision_metadata(raw))

    def snapshot_decision_contexts(self) -> dict[str, dict[str, Any]]:
        """Return a shallow copy of per-decision captured attribution contexts."""

        return {rid: dict(ctx) for rid, ctx in self._decision_context.items()}

    def stage_auto_turn(self, dest: AutoWorkDestination, enrichment: Mapping[str, Any]) -> None:
        """Freeze this turn before serialization. Older IDs never acquire new fields."""

        pending = self._pending
        if FAMILY_DECISIONS in dest.live_scopes:
            base = ingest.sanitize_decision_metadata(enrichment)
            for decision in self.decisions:
                # Typed producers accept some values outside the wire grammar
                # (e.g. compact ISO dates). Never let one poison every retry.
                if not ingest.validate_record(FAMILY_DECISIONS, _decision_body(decision)):
                    continue
                rid = decision.record_id
                pending.decisions.setdefault(rid, decision)
                pending.contexts.setdefault(rid, {**base, **self._decision_context.get(rid, {})})
        else:
            pending.decisions.clear()
            pending.contexts.clear()
        if FAMILY_TASK_TIME in dest.live_scopes:
            for task in self.task_time:
                if ingest.validate_record(FAMILY_TASK_TIME, task.wire()):
                    pending.task_time.setdefault(task.record_id, task)
        else:
            pending.task_time.clear()
        if FAMILY_REVIEW_CYCLES in dest.live_scopes:
            for review in self.review_cycles:
                if ingest.validate_record(FAMILY_REVIEW_CYCLES, review.wire()):
                    pending.review_cycles.setdefault(review.record_id, review)
        else:
            pending.review_cycles.clear()
        if "trace_detail" in dest.live_scopes:
            clean_env = ingest.sanitize_trace_enrichment(enrichment)
            for trace in self.traces:
                if (entry := _enrich_trace(trace, clean_env)) is not None:
                    pending.traces.setdefault(entry["trace_id"], entry)
        else:
            pending.traces.clear()
        # The active lists and retained candidates share the original family
        # limits. Transfer ownership without disturbing review-cycle tracking.
        self.decisions.clear()
        self.task_time.clear()
        self.review_cycles.clear()
        self.traces.clear()
        self._decision_context.clear()
        self._trace_decision_start_idx = 0

    def _at_capacity(self, active: Sequence[Any], pending: Mapping[str, Any], limit: int) -> bool:
        # The next turn collects before settlement. Reclaim expired retry slots
        # before dropping a new record, without scanning on every healthy append.
        if pending and len(active) + len(pending) >= limit:
            self._pending.expire(_v2_min_day(time.time))
        return len(active) + len(pending) >= limit

    def add_decision(
        self,
        record: _dec.GuardDecisionRecord,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> bool:
        if self._at_capacity(self.decisions, self._pending.decisions, _MAX_BUFFER_DECISIONS):
            return False
        self.decisions.append(record)
        captured: dict[str, Any] = dict(self._active_context)
        if self.team_name and "team_label" not in captured:
            captured["team_label"] = self.team_name
        if context:
            captured.update(context)
        clean_ctx = ingest.sanitize_decision_metadata(captured)
        if clean_ctx:
            self._decision_context[record.record_id] = clean_ctx
        return True

    def add_task_time(self, record: _act.TaskTimeRecord) -> bool:
        if self._at_capacity(self.task_time, self._pending.task_time, _MAX_BUFFER_TASKS):
            return False
        self.task_time.append(record)
        return True

    def add_review_cycle(self, record: _act.ReviewCycleRecord) -> bool:
        if self._at_capacity(self.review_cycles, self._pending.review_cycles, _MAX_BUFFER_REVIEWS):
            return False
        self.review_cycles.append(record)
        return True

    def add_trace(self, trace: Mapping[str, Any]) -> bool:
        if self._at_capacity(self.traces, self._pending.traces, _MAX_BUFFER_TRACES):
            return False
        if not ingest.validate_trace_record(trace):
            return False
        from copy import deepcopy

        self.traces.append(deepcopy(dict(trace)))
        return True

    def observe_code_request(
        self, entry: Mapping[str, Any], *, day: str | None = None
    ) -> _act.ReviewCycleRecord | None:
        """Attribute a PR/MR observation strictly to THIS bound work session.

        Only emits a ``ReviewCycleRecord`` when THIS work session saw the change
        open and later saw it terminal (``merged`` or ``closed``) with at least
        one parsed agent review round. Never reads or backfills the global cache.
        """

        raw_key = entry.get("key")
        state = str(entry.get("state") or "")
        if not isinstance(raw_key, str) or not raw_key or not state:
            return None
        hashed = hashlib.sha256(f"{self._review_salt}:{raw_key}".encode()).hexdigest()
        prior = self._review_seen.get(hashed)
        if prior is None:
            # Only track changes that are open AND have zero pre-existing agent review rounds
            # when first observed by this bound work session (MAJOR-4: never attribute
            # pre-existing/partial review history predating this session).
            if state in _OPEN_REVIEW_STATES and not _act.agent_rounds(entry):
                self._review_seen[hashed] = "tracking"
            else:
                self._review_seen[hashed] = "skipped"
            return None
        if prior != "tracking" or state not in _act.REVIEW_OUTCOMES:
            return None
        rounds = _act.agent_rounds(entry)
        if not rounds:
            self._review_seen[hashed] = "incomplete"
            return None
        self._review_seen[hashed] = "emitted"
        record = _act.ReviewCycleRecord(
            terminal_outcome=state,
            rounds_band=_act.rounds_band(rounds),
            day=day or _dt.datetime.now(_dt.UTC).date().isoformat(),
        )
        self.add_review_cycle(record)
        return record

    def begin_trace(self, *, workflow_class: str = _act.WORKFLOW_GENERAL) -> ActiveTraceBuilder:
        self._trace_decision_start_idx = len(self.decisions)
        self._active_trace = ActiveTraceBuilder(workflow_class=workflow_class)
        # Pin before any observations. No network, no adoption of a grant that
        # appears during the turn, at manual Finish, or on an upload retry.
        proof, safety_only = self._witness()
        if proof is not None:
            if safety_only:
                self._active_trace.safety_only = True
                self._active_trace.safety = SafetyCounters(proof)
            else:
                self._active_trace.pin_safety(proof, self.config_dir, self.session_id)
        return self._active_trace

    def _witness(self) -> tuple[Witness | None, bool]:
        # Select one owner at both boundaries. An expired or stopped typed
        # choice must not fall through to an earlier safety-only lease.
        try:
            host = GuardConsentHost(self.config_dir, mirror=False)
            choices = OptionalConsent(host)
            if choices.managed(self.tenant_id):
                return (
                    choices.collection_witness(self.account_id, self.tenant_id, self.install_id),
                    False,
                )
            safety, _, epoch = _live_safety_witnesses(self.config_dir, self.tenant_id, host=host)
            if safety and epoch:
                return Witness(epoch, safety, None), True
        except Exception:  # optional diagnostics must never prevent base tracking
            logger.debug("Guard safety lease unavailable")
        return None, False

    def current_trace(self) -> ActiveTraceBuilder | None:
        return self._active_trace

    def snapshot_friction_receipts(
        self,
        *,
        outcome: str = _act.TERMINAL_DONE,
        enrichment: Mapping[str, Any] | None = None,
        builder: ActiveTraceBuilder | None = None,
    ) -> _friction.FrictionReceipts:
        """Snapshot purely structural behavioral receipts for this trace (zero text)."""

        active_builder = builder if builder is not None else self._active_trace
        turn_decisions = self.decisions[self._trace_decision_start_idx :]
        decision_blocks = sum(1 for d in turn_decisions if d.outcome == _dec.OUTCOME_BLOCK)
        enriched_blocks = 0
        fallback_tools: int | None = None
        if isinstance(enrichment, Mapping):
            raw_blocks = enrichment.get("guardrail_blocks")
            if type(raw_blocks) is int and raw_blocks > 0:
                enriched_blocks = raw_blocks
            raw_tool_calls = enrichment.get("tool_call_count")
            if type(raw_tool_calls) is int and raw_tool_calls >= 0:
                fallback_tools = raw_tool_calls
        ext_waits = active_builder.external_wait_span_count() if active_builder is not None else 0
        if fallback_tools is None and active_builder is not None:
            tool_spans = active_builder.tool_work_span_count()
            if tool_spans > 0:
                fallback_tools = tool_spans
        return self.friction_tracker.snapshot(
            outcome=outcome,
            guardrail_blocks=max(decision_blocks, enriched_blocks),
            external_wait_spans=ext_waits,
            fallback_tool_calls=fallback_tools,
        )

    def end_trace(
        self,
        *,
        outcome: str = _act.TERMINAL_DONE,
        day: str | None = None,
        enrichment: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        builder = self._active_trace
        self._active_trace = None
        if builder is None:
            return None
        merged: dict[str, Any] = dict(enrichment) if enrichment else {}
        if self.team_name and "team_label" not in merged:
            merged["team_label"] = self.team_name
        # Backfill per-turn attribution (e.g. model_id, team_label) onto decisions captured
        # during this trace without overwriting any exact context already captured at emit time.
        turn_decisions = self.decisions[self._trace_decision_start_idx :]
        turn_meta = ingest.sanitize_decision_metadata(merged)
        if turn_meta:
            for rec in turn_decisions:
                existing = self._decision_context.setdefault(rec.record_id, {})
                for k, v in turn_meta.items():
                    existing.setdefault(k, v)
        if turn_decisions:
            counts = _diag.count_guardrail_decisions(turn_decisions)
            for key, val in counts.items():
                if key not in merged:
                    merged[key] = val
        # The compatibility tracker supplies only the approval partition, never
        # a second wire record. It cannot borrow another trace's processor.
        tracker = self.approval_tracker
        if (
            builder.safety_only
            and builder.safety
            and tracker.observed_grant_gen == builder.safety.witness.safety
        ):
            with contextlib.suppress(TypeError, ValueError):
                if (approval := tracker.to_wire_approval()) is not None:
                    builder.safety.approval(Approval.model_validate(approval))
        tracker.clear()
        # Reconcile optional friction_v1 (Path B system1_reasoning preferred over
        # deduplicated Path A agent_self_report for the same trace).
        incoming_friction = merged.pop("friction_v1", None)
        self_report_payload: dict[str, Any] | None = None
        if self.friction_tracker.self_report_friction_kind is not None:
            receipts = self.snapshot_friction_receipts(
                outcome=outcome, enrichment=merged, builder=builder
            )
            self_report_payload = _friction.build_self_report_friction_v1(
                self.friction_tracker.self_report_friction_kind,
                receipts,
            )
        reconciled_friction = _friction.merge_friction_v1(
            incoming_friction if isinstance(incoming_friction, Mapping) else None,
            self_report_payload,
        )
        if reconciled_friction is not None:
            merged["friction_v1"] = reconciled_friction
        self.friction_tracker.clear()
        self._has_settled_turn = True
        trace = builder.finalize(outcome=outcome, day=day, enrichment=merged or None)
        if trace is not None:
            if (
                builder.safety is not None
                and (builder.safety.witness, builder.safety_only) == self._witness()
            ):
                # The typed partition belongs to the original collection and
                # processor generations. Freeze erases its correlation salt.
                builder.finish_approvals(self.config_dir)
                try:
                    frozen = builder.safety.freeze()
                    if frozen is not None:
                        trace["work_safety_v1"] = frozen.wire()
                except (TypeError, ValueError):
                    # Never clamp an unbalanced counter partition into evidence.
                    logger.debug("invalid Guard safety observations omitted")
            self.add_trace(trace)
        return trace


_BUFFERS_LOCK = threading.RLock()
_BUFFERS: dict[tuple[str, str], WorkSessionBuffer] = {}
_SESSION_TEAMS: dict[tuple[str, str], str] = {}


@functools.lru_cache(maxsize=64)
def _resolved_root(config_dir: str) -> str:
    """The canonical spelling of an ABSOLUTE config root, resolved once.

    Every key below is built several times per tool call, on the loop, and
    ``resolve`` is an ``lstat`` per path component. The answer is only an
    in-memory key for this process's own root, so pinning the first one is also
    what keeps a session's buffers reachable if a link above it is repointed.
    """
    return str(Path(config_dir).resolve())


def _root_key(config_dir: Path | str) -> str:
    """The root half of every key here. The discards must use it too: one that
    resolved the root afresh would miss entries filed under the pinned answer."""
    text = str(config_dir)
    # A relative root means something else after a chdir, so it is never pinned.
    return _resolved_root(text) if os.path.isabs(text) else str(Path(text).resolve())


def _buffer_key(config_dir: Path | str, session_id: str) -> tuple[str, str]:
    return (_root_key(config_dir), session_id)


def set_session_team(config_dir: Path | str, session_id: str, team_id: str | None) -> None:
    """Record the currently attached ``team_id`` for ``session_id`` (in-memory only).

    Stores an explicit ``""`` sentinel when detached so live session state
    remains authoritative over any stale ContextVar ``_ACTIVE_TEAM`` value.
    """

    key = _buffer_key(config_dir, session_id)
    tid = str(team_id or "").strip()
    with _BUFFERS_LOCK:
        _SESSION_TEAMS[key] = tid


def clear_session_team(config_dir: Path | str, session_id: str) -> None:
    """Remove the live in-memory team entry for ``session_id`` on turn exit."""

    key = _buffer_key(config_dir, session_id)
    with _BUFFERS_LOCK:
        _SESSION_TEAMS.pop(key, None)


def _resolve_effective_team(
    config_dir: Path | str, session_id: str, team_id: str | None = None
) -> str:
    """Resolve current team with ``_SESSION_TEAMS`` authoritative over ``_ACTIVE_TEAM`` (B-1).

    When ``(config_dir, session_id)`` is present in ``_SESSION_TEAMS`` — including
    the explicit ``""`` detach sentinel — it overrides any stale turn-start
    ``team_id`` or ``_ACTIVE_TEAM`` ContextVar value so a mid-turn team switch
    or detach can never leak telemetry to the old organization.
    """

    key = _buffer_key(config_dir, session_id)
    with _BUFFERS_LOCK:
        if key in _SESSION_TEAMS:
            return _SESSION_TEAMS[key]
    explicit = str(team_id or "").strip()
    if explicit:
        return explicit
    # Cross-session fence (S-5): only consult ContextVar ``_ACTIVE_TEAM`` when
    # ``_ACTIVE_SESSION`` actually names THIS ``(config_dir, session_id)``.
    active = current_work_session()
    if active is not None and _buffer_key(active[0], active[1]) == key:
        return str(_ACTIVE_TEAM.get() or "").strip()
    return ""


def on_session_team_changed(config_dir: Path | str, session_id: str, team_id: str | None) -> None:
    """Re-evaluate automatic Guard tracking when ``/team`` switches mid-session.

    Switching to an unselected team or detaching (``team_id=None`` -> explicit
    ``""`` sentinel in ``_SESSION_TEAMS``) stops collection immediately and
    discards any auto-bound buffer so records never leak to the previous org.
    Explicitly bound manual work sessions (``.guard-work-scope.json``) retain
    their explicit binding.
    """

    key = _buffer_key(config_dir, session_id)
    new_tid = str(team_id or "").strip()
    with _BUFFERS_LOCK:
        _SESSION_TEAMS[key] = new_tid
        buf = _BUFFERS.get(key)
        if buf is not None and buf.auto_bound and buf.team_id != new_tid:
            buf.clear()
            _BUFFERS.pop(key, None)


def resolve_auto_work_destination(
    config_dir: Path | str,
    session_id: str,
    team_id: str | None,
) -> AutoWorkDestination | None:
    """Resolve the single pinned org destination for an opted-in selected-team session.

    Zero-cost fail-closed check (no SQLite writes, no network): returns ``None``
    when no team is attached, Guard is not configured/consented, the org is
    paused, the team is not selected, or privacy/temporary/seal markers exist.
    """

    tid = str(team_id or "").strip()
    if not tid:
        return None
    root = Path(config_dir)
    if not work_scope_path(root).is_file() or not guard_consent_path(root).is_file():
        return None
    session_dir = root / "sessions" / session_id
    if not session_dir.is_dir() or is_link(session_dir):
        return None
    if is_session_sealed(root, session_id):
        return None
    if not _temp.guard_privacy_markers_absent(root, session_id, expected_session_dir=session_dir):
        return None

    account_id = account_id_for_config(root)
    if not account_id:
        return None

    store = WorkScopeStore(root)
    matched_tenants: list[str] = []
    for tenant_id, rows in store.all_selections(account_id).items():
        if any(str(row.get("team_id") or "") == tid for row in rows):
            matched_tenants.append(tenant_id)
    if len(matched_tenants) != 1:
        return None
    tenant_id = matched_tenants[0]

    eligible, policy_gen, team_name = store.is_team_eligible(account_id, tenant_id, tid)
    if not eligible:
        return None

    host = GuardConsentHost(root, transport=None, mirror=False)
    if host.namespace_reset_pending():
        return None
    live = next((c for c in host.live_consents() if c["tenant"] == tenant_id), None)
    if live is None:
        return None
    install_id = host.enrolled_install_id()
    if not install_id:
        return None
    return AutoWorkDestination(
        account_id=account_id,
        install_id=install_id,
        tenant_id=tenant_id,
        team_id=tid,
        team_name=team_name,
        policy_gen=policy_gen,
        live_scopes=frozenset(str(s) for s in live["scopes"]),
        consent_binding=(
            live["namespace_epoch"],
            live["revocation_gen"],
            live["collection_rev"],
            live["granted_at"],
        ),
    )


def is_session_guard_eligible(
    config_dir: Path | str,
    session_id: str,
    *,
    team_id: str | None = None,
) -> bool:
    """True when ``session_id`` is an eligible Guard work session (explicit or auto-bound).

    Enforces the exact same live checks as :func:`_live_buffer_for` (B-2):
    refuses sealed sessions, fails closed on corrupt/symlinked
    ``.guard-work-scope.json`` (never falling through to auto-bound mode), and
    verifies live ``WorkScopeStore.is_team_eligible`` + live consent + no
    pending namespace reset.
    """

    root = Path(config_dir)
    session_dir = root / "sessions" / session_id
    if not session_dir.is_dir() or is_link(session_dir):
        return False
    if is_session_sealed(root, session_id):
        return False
    if not _temp.guard_privacy_markers_absent(root, session_id, expected_session_dir=session_dir):
        return False
    if os.path.lexists(session_dir / WORK_SCOPE_FILENAME):
        binding = read_work_binding(root, session_id)
        if binding is None:
            return False
        store = WorkScopeStore(root)
        eligible, _gen, _name = store.is_team_eligible(
            binding.account_id,
            binding.tenant_id,
            binding.team_id,
            expected_policy_gen=binding.policy_gen,
        )
        if not eligible:
            return False
        host = GuardConsentHost(root, transport=None, mirror=False)
        if host.namespace_reset_pending():
            return False
        return any(c["tenant"] == binding.tenant_id for c in host.live_consents())
    effective_team = _resolve_effective_team(root, session_id, team_id)
    return resolve_auto_work_destination(root, session_id, effective_team) is not None


def _live_buffer_for(
    config_dir: Path | str,
    session_id: str,
    *,
    team_id: str | None = None,
) -> WorkSessionBuffer | None:
    """Return (creating if eligible) a live session buffer, else discard & return ``None``.

    Supports both:
    1. Explicitly bound manual work sessions (``.guard-work-scope.json``), and
    2. Seamless automatic selected-team sessions (attached team in
       ``WorkScopeStore.selected_team_ids`` under an unpaused, live-consented org).

    Rechecks privacy markers (``.guard-private`` and ``temporary.json``),
    sealed state, and live work-scope policy on capture so any veto stops
    buffering immediately and discards prior in-memory candidates.
    """

    root = Path(config_dir)
    key = _buffer_key(root, session_id)
    session_dir = root / "sessions" / session_id
    has_work_scope_file = os.path.lexists(session_dir / WORK_SCOPE_FILENAME)
    effective_team = _resolve_effective_team(root, session_id, team_id)

    # Fast-path O(1) bailout for non-Team and unshared sessions (MAJOR-7):
    # avoid opening SQLite stores or scanning TeamRegistry when no buffer, no
    # explicit work-scope file, and no selected-team eligibility can exist.
    with _BUFFERS_LOCK:
        has_existing_buf = key in _BUFFERS
    if not has_existing_buf and not has_work_scope_file and not effective_team:
        return None
    if not session_dir.is_dir():
        discard_session_buffer(root, session_id)
        return None
    if is_session_sealed(root, session_id):
        return None
    if not _temp.guard_privacy_markers_absent(root, session_id, expected_session_dir=session_dir):
        discard_session_buffer(root, session_id)
        return None

    if has_work_scope_file:
        binding = read_work_binding(root, session_id)
        if binding is None:
            discard_session_buffer(root, session_id)
            return None

        store = WorkScopeStore(root)
        eligible, _gen, resolved_name = store.is_team_eligible(
            binding.account_id,
            binding.tenant_id,
            binding.team_id,
            expected_policy_gen=binding.policy_gen,
        )
        if not eligible:
            discard_session_buffer(root, session_id)
            return None

        # Verify Guard consent is still live for the pinned org (never cross-org).
        host = GuardConsentHost(root, transport=None, mirror=False)
        if not any(c["tenant"] == binding.tenant_id for c in host.live_consents()):
            discard_session_buffer(root, session_id)
            return None

        target_account = binding.account_id
        target_install = binding.install_id
        target_tenant = binding.tenant_id
        target_team = binding.team_id
        target_gen = binding.policy_gen
        target_team_name = binding.team_name or resolved_name
        consent_binding = None
        auto_bound = False
    else:
        dest = resolve_auto_work_destination(root, session_id, effective_team)
        if dest is None:
            discard_session_buffer(root, session_id)
            return None
        target_account = dest.account_id
        target_install = dest.install_id
        target_tenant = dest.tenant_id
        target_team = dest.team_id
        target_gen = dest.policy_gen
        target_team_name = dest.team_name
        consent_binding = dest.consent_binding
        auto_bound = True

    with _BUFFERS_LOCK:
        buf = _BUFFERS.get(key)
        if buf is not None:
            if (
                buf.account_id != target_account
                or buf.tenant_id != target_tenant
                or buf.team_id != target_team
                or buf.policy_gen != target_gen
                or buf.install_id != target_install
                or buf.auto_bound != auto_bound
                or buf.consent_binding != consent_binding
            ):
                buf.clear()
                _BUFFERS.pop(key, None)
                buf = None
        if buf is None:
            buf = WorkSessionBuffer(
                config_dir=root,
                session_id=session_id,
                account_id=target_account,
                install_id=target_install,
                tenant_id=target_tenant,
                team_id=target_team,
                policy_gen=target_gen,
                team_name=target_team_name,
                auto_bound=auto_bound,
                consent_binding=consent_binding,
            )
            _BUFFERS[key] = buf
        elif target_team_name and not buf.team_name:
            buf.team_name = target_team_name
        return buf


def get_session_buffer(config_dir: Path | str, session_id: str) -> WorkSessionBuffer | None:
    """Inspect an existing in-memory buffer without creating one (for Finish and tests)."""

    with _BUFFERS_LOCK:
        return _BUFFERS.get(_buffer_key(config_dir, session_id))


def set_turn_context(
    config_dir: Path | str,
    session_id: str,
    *,
    model_id: str | None = None,
    team_label: str | None = None,
) -> None:
    """Stash sanitized active turn context on an existing work buffer (O(1) no-op otherwise)."""

    buf = get_session_buffer(config_dir, session_id)
    if buf is not None:
        buf.set_active_context(model_id=model_id, team_label=team_label)


def _resolve_session_team_id_from_attachment(root: Path, session_dir: Path) -> str:
    """Resolve an attached team's local ID from ``attachment.json`` via TeamRegistry."""

    try:
        from local_operator.resume import read_session_attachment
        from local_operator.teams import TeamRegistry

        att = read_session_attachment(session_dir)
        if att is None or not att.team:
            return ""
        raw_ref = att.team.strip()
        if not raw_ref:
            return ""
        reg = TeamRegistry(root)
        # Iterate list_teams() directly: TeamRegistry.get_team() raises KeyError for
        # team names, and attachment.json stores the team name rather than UUID.
        teams = reg.list_teams()
        for team in teams:
            tid = str(getattr(team, "id", "") or "")
            if tid and tid == raw_ref:
                return tid
        for team in teams:
            if (
                str(getattr(team, "name", "") or "").casefold() == raw_ref.casefold()
                or str(getattr(team, "label", "") or "").casefold() == raw_ref.casefold()
            ):
                tid = str(getattr(team, "id", "") or "")
                if tid:
                    return tid
    except Exception:  # noqa: BLE001 -- fail closed on unreadable attachment sidecar
        return ""
    return ""


def _read_session_model_id(session_dir: Path) -> str | None:
    """Read durable ``model_id`` from ``session_dir`` without mutating the transcript."""

    try:
        from local_operator.session.model_selection import read_model_selection

        sel = read_model_selection(session_dir, read_only=True)
        if sel is not None and isinstance(sel.model_id, str) and sel.model_id.strip():
            return sel.model_id.strip()
    except Exception:  # noqa: BLE001 -- best-effort metadata read
        return None
    return None


def resolve_session_report_context(
    config_dir: Path | str,
    session_id: str,
    tenant_id: str,
) -> dict[str, str]:
    """Resolve scrubbed ``team_label``/``model_id`` for ``session_id`` bound to ``tenant_id``.

    Verifies that ``session_id`` is non-private, non-temporary, and authorized for
    THAT exact ``tenant_id`` via either:
    1. An explicit ``.guard-work-scope.json`` binding pinned to ``tenant_id`` (corrupt
       or cross-tenant bindings fail closed and NEVER fall through to auto-bound mode); or
    2. An active session team (live ``_SESSION_TEAMS``, live buffer for ``tenant_id``,
       or durable ``attachment.json``) resolving via :func:`resolve_auto_work_destination`
       to ``tenant_id``.

    Never substitutes another session or another tenant's context; returns ``{}``
    when unavailable or belonging to a different tenant.
    """

    if not isinstance(session_id, str) or not isinstance(tenant_id, str):
        return {}
    sid = session_id.strip()
    tid_tenant = tenant_id.strip()
    if not sid or not tid_tenant or not _temp._plain_id(sid):
        return {}
    root = Path(config_dir)
    session_dir = root / "sessions" / sid
    if not session_dir.is_dir() or is_link(session_dir):
        return {}
    if not _temp.guard_privacy_markers_absent(root, sid, expected_session_dir=session_dir):
        return {}

    buf = get_session_buffer(root, sid)
    verified_team_label = ""

    if os.path.lexists(session_dir / WORK_SCOPE_FILENAME):
        binding = read_work_binding(root, sid)
        if binding is None or binding.tenant_id != tid_tenant:
            return {}
        account_id = account_id_for_config(root)
        if account_id and binding.account_id != account_id:
            return {}
        host = GuardConsentHost(root, transport=None, mirror=False)
        if host.namespace_reset_pending():
            return {}
        if not any(c["tenant"] == tid_tenant for c in host.live_consents()):
            return {}
        store = WorkScopeStore(root)
        eligible, _gen, resolved_name = store.is_team_eligible(
            binding.account_id,
            binding.tenant_id,
            binding.team_id,
            expected_policy_gen=binding.policy_gen,
        )
        if not eligible:
            return {}
        if buf is not None and buf.tenant_id == tid_tenant:
            verified_team_label = str(
                buf._active_context.get("team_label")
                or buf.team_name
                or binding.team_name
                or resolved_name
                or ""
            )
        else:
            verified_team_label = str(binding.team_name or resolved_name or "")
    else:
        key = _buffer_key(root, sid)
        with _BUFFERS_LOCK:
            has_live_team = key in _SESSION_TEAMS
            live_team_id = _SESSION_TEAMS.get(key, "")
        if has_live_team:
            effective_team_id = live_team_id
        elif buf is not None:
            if buf.tenant_id != tid_tenant:
                return {}
            effective_team_id = buf.team_id
        else:
            effective_team_id = _resolve_session_team_id_from_attachment(root, session_dir)
        if not effective_team_id:
            return {}
        dest = resolve_auto_work_destination(root, sid, effective_team_id)
        if dest is None or dest.tenant_id != tid_tenant:
            return {}
        if buf is not None and buf.tenant_id == tid_tenant:
            verified_team_label = str(
                buf._active_context.get("team_label") or buf.team_name or dest.team_name or ""
            )
        else:
            verified_team_label = str(dest.team_name or "")

    raw: dict[str, Any] = {}
    if verified_team_label.strip():
        raw["team_label"] = verified_team_label.strip()

    model_id: str | None = None
    if buf is not None and buf.tenant_id == tid_tenant:
        cand_active = buf._active_context.get("model_id")
        if isinstance(cand_active, str) and cand_active.strip():
            model_id = cand_active.strip()
        if not model_id and buf.traces:
            for tr_rec in reversed(buf.traces):
                cand = tr_rec.get("model_id")
                if isinstance(cand, str) and cand.strip():
                    model_id = cand.strip()
                    break
    if not model_id:
        model_id = _read_session_model_id(session_dir)
    if isinstance(model_id, str) and model_id.strip():
        raw["model_id"] = model_id.strip()

    cleaned = ingest.sanitize_decision_metadata(raw)
    return {k: v for k, v in cleaned.items() if k in ("team_label", "model_id")}


def active_report_context(config_dir: Path | str, tenant_id: str) -> dict[str, str]:
    """Return scrubbed active-session ``team_label``/``model_id`` strictly for ``tenant_id``."""

    active = current_work_session()
    if active is None:
        return {}
    active_root, active_sid = active
    try:
        if Path(active_root).resolve() != Path(config_dir).resolve():
            return {}
    except OSError:
        return {}
    buf = get_session_buffer(active_root, active_sid)
    if buf is None or buf.tenant_id != tenant_id:
        return {}
    raw: dict[str, Any] = {}
    team_label = buf._active_context.get("team_label") or buf.team_name
    if isinstance(team_label, str) and team_label.strip():
        raw["team_label"] = team_label.strip()
    model_id = buf._active_context.get("model_id")
    if not model_id and buf.traces:
        for tr_rec in reversed(buf.traces):
            cand = tr_rec.get("model_id")
            if isinstance(cand, str) and cand.strip():
                model_id = cand.strip()
                break
    if isinstance(model_id, str) and model_id.strip():
        raw["model_id"] = model_id.strip()
    cleaned = ingest.sanitize_decision_metadata(raw)
    return {k: v for k, v in cleaned.items() if k in ("team_label", "model_id")}


def discard_session_buffer(config_dir: Path | str, session_id: str) -> None:
    with _BUFFERS_LOCK:
        buf = _BUFFERS.pop(_buffer_key(config_dir, session_id), None)
        if buf is not None:
            buf.clear()


def discard_buffers_for_org(config_dir: Path | str, account_id: str, tenant_id: str) -> int:
    root_key = _root_key(config_dir)
    removed = 0
    with _BUFFERS_LOCK:
        targets = [
            k
            for k, buf in _BUFFERS.items()
            if k[0] == root_key
            and buf.tenant_id == tenant_id
            and (not account_id or buf.account_id == account_id)
        ]
        for k in targets:
            buf = _BUFFERS.pop(k)
            buf.clear()
            removed += 1
    return removed


def discard_approval_trackers_for_org(config_dir: Path | str, tenant_id: str) -> int:
    """Clear approval state and pending optional evidence for this tenant, keeping base rows."""

    root_key = _root_key(config_dir)
    cleared = 0
    with _BUFFERS_LOCK:
        for k, buf in _BUFFERS.items():
            if k[0] == root_key and buf.tenant_id == tenant_id:
                buf.discard_work_safety()
                cleared += 1
    return cleared


def discard_all_approval_trackers(config_dir: Path | str) -> int:
    """Clear approval state and pending optional evidence on device revoke."""

    root_key = _root_key(config_dir)
    cleared = 0
    with _BUFFERS_LOCK:
        for k, buf in _BUFFERS.items():
            if k[0] == root_key:
                buf.discard_work_safety()
                cleared += 1
    return cleared


def _live_safety_witnesses(
    config_dir: Path | str,
    tenant_id: str,
    *,
    host: GuardConsentHost | None = None,
    namespace_epoch: int | None = None,
) -> tuple[str | None, str | None, int | None]:
    """Return ``(safety_grant_gen, processor_grant_gen, clean_epoch)`` if live, else Nones."""

    try:
        consent_host = host or GuardConsentHost(config_dir, transport=None, mirror=False)
        clean_epoch = consent_host.observed_namespace_epoch()
        if clean_epoch is None:
            return None, None, None
        if namespace_epoch is not None and clean_epoch != namespace_epoch:
            return None, None, None
        choices = OptionalConsent(consent_host)
        if choices.managed(tenant_id):
            bound = choices.settings(tenant_id).authority
            if bound is None or bound.epoch != clean_epoch:
                return None, None, None
            return bound.safety, bound.processor, clean_epoch
        # Earlier clients never disclosed a processor. A status entry on
        # its own must not turn a legacy turn into a processor-eligible one.
        safety_gen = consent_host.active_optional_grant(
            tenant_id, OFFER_WORK_SAFETY_V1, namespace_epoch=clean_epoch
        )
        return safety_gen, None, clean_epoch
    except Exception:  # noqa: BLE001 -- fail closed on unreadable consent state
        return None, None, None


def _compatibility_grant(buf: WorkSessionBuffer) -> str | None:
    # Only the pre-processor safety surface uses session-level observations.
    # A queued callback can arrive after a different trace has already started.
    trace = buf.current_trace()
    if trace is not None and not trace.safety_only:
        return None
    host = GuardConsentHost(buf.config_dir, transport=None, mirror=False)
    if OptionalConsent(host).managed(buf.tenant_id):
        return None
    return host.active_optional_grant(buf.tenant_id, OFFER_WORK_SAFETY_V1)


def _reconcile_trace_work_safety(
    trace: Mapping[str, Any],
    *,
    live_safety_gen: str | None,
    live_proc_gen: str | None,
    namespace_epoch: int | None,
) -> dict[str, Any]:
    """Strip stale/withdrawn ``work_safety_v1`` while preserving the base trace."""

    entry = dict(trace)
    raw_ws = entry.get("work_safety_v1")
    if raw_ws is None:
        return entry
    if (
        live_safety_gen is None
        or namespace_epoch is None
        or not isinstance(raw_ws, Mapping)
        or raw_ws.get("grant_gen") != live_safety_gen
    ):
        entry.pop("work_safety_v1", None)
        return entry
    ws = dict(raw_ws)
    if "processor_grant_gen" in ws and ws["processor_grant_gen"] != live_proc_gen:
        # A dual binding cannot be relabelled safety-only after capture.
        entry.pop("work_safety_v1", None)
        return entry
    entry["work_safety_v1"] = ws
    if not ingest.validate_trace_record(entry):
        entry.pop("work_safety_v1", None)
    return entry


def _extract_result_text(result: Any) -> str:
    """Extract plain text from a ``ToolResult`` transiently for closed milestone recognition."""

    if result is None:
        return ""
    if isinstance(result, str):
        return result
    content = getattr(result, "content", None)
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for item in content:
            txt = getattr(item, "text", None)
            if isinstance(txt, str) and txt:
                parts.append(txt)
        return "\n".join(parts)
    return ""


def _extract_exit_code(result: Any) -> int | None:
    if result is None:
        return None
    details = getattr(result, "details", None)
    if isinstance(details, Mapping):
        raw = details.get("exit_code")
        if type(raw) is int:
            return raw
    return None


def observe_blocking_ask_pause(
    questions: Sequence[Any],
    *,
    start_ns: int | None,
    end_ns: int | None,
    outcome: str = "answered",
    browser_handoff: bool = False,
    compatibility: bool = True,
) -> None:
    """Record one actual blocking ``await ask_user(questions)`` pause in host RAM.

    ``compatibility=False`` records only the friction ask call: the pause did
    not belong to the safety-only trace pinned when the ask began.
    """

    try:
        active = current_work_session()
        if active is None:
            return
        config_dir, session_id = active
        buf = _live_buffer_for(config_dir, session_id)
        if buf is None:
            return
        if outcome != "unavailable":
            buf.friction_tracker.observe_ask_call(timed_out=(outcome == "timed_out"))
        safety_gen = _compatibility_grant(buf) if compatibility else None
        if safety_gen is None:
            return
        policy = read_standing_policy_v1(buf.config_dir)
        buf.approval_tracker.observe_ask_pause(
            questions,
            start_ns=start_ns,
            end_ns=end_ns,
            outcome=outcome,
            policy=policy,
            grant_gen=safety_gen,
            browser_handoff=browser_handoff,
            session_paused=True,
        )
    except Exception:  # noqa: BLE001 -- telemetry observer never breaks ask execution
        logger.debug("work_safety blocking ask observer failed", exc_info=True)


def observe_settled_queued_ask(
    config_dir: Path | str,
    session_id: str,
    *,
    record: Mapping[str, Any],
    outcome: str,
    start_ns: int | None,
    end_ns: int | None,
    session_paused: bool | None = None,
    team_id: str | None = None,
) -> None:
    """Record a settled queued ask ONLY if the session genuinely paused awaiting it."""

    try:
        if not isinstance(record, Mapping):
            return
        if record.get("relay"):
            return
        key = _buffer_key(config_dir, session_id)
        with _RUNNING_TURNS_LOCK:
            last_exit_ns = _LAST_TURN_EXIT_NS.get(key)
        if session_paused is not None:
            paused = bool(session_paused)
        else:
            if is_work_turn_running(config_dir, session_id):
                return
            # A queued ask that was enqueued while no work turn subsequently exited
            # (e.g., idle/background enqueue after a turn already ended) did NOT
            # stall an active turn and must not inflate approval-pause counts.
            if start_ns is not None:
                if last_exit_ns is None or last_exit_ns < start_ns:
                    return
                paused = True
            else:
                paused = last_exit_ns is not None
        if not paused:
            return
        buf = _live_buffer_for(config_dir, session_id, team_id=team_id)
        if buf is None:
            return
        if outcome == "timed_out":
            buf.friction_tracker.observe_ask_timeout()
        safety_gen = _compatibility_grant(buf)
        if safety_gen is None:
            return
        pause_start_ns = start_ns
        if (
            pause_start_ns is not None
            and last_exit_ns is not None
            and last_exit_ns > pause_start_ns
        ):
            pause_start_ns = last_exit_ns
        questions = record.get("questions") or ()
        is_consent = bool(record.get("consent"))
        # Both kinds of human interaction are holds, never approval shortcuts.
        browser_handoff = bool(
            record.get("browser_handoff")
            or record.get("browser_ref")
            or record.get("console_handoff")
        )
        policy = read_standing_policy_v1(buf.config_dir)
        buf.approval_tracker.observe_ask_pause(
            questions,
            start_ns=pause_start_ns,
            end_ns=end_ns,
            outcome=outcome,
            policy=policy,
            grant_gen=safety_gen,
            browser_handoff=browser_handoff,
            is_consent=is_consent,
            session_paused=True,
        )
    except Exception:  # noqa: BLE001 -- telemetry observer never breaks ask settlement
        logger.debug("work_safety queued ask observer failed", exc_info=True)


def observe_tool_tier_approval(*, approved: bool) -> None:
    """Record an awaited ``tool_context.request_approval`` in breakdown only."""

    try:
        active = current_work_session()
        if active is None:
            return
        config_dir, session_id = active
        buf = _live_buffer_for(config_dir, session_id)
        if buf is None:
            return
        safety_gen = _compatibility_grant(buf)
        if safety_gen is None:
            return
        buf.approval_tracker.observe_tool_tier_approval(approved=approved, grant_gen=safety_gen)
    except Exception:  # noqa: BLE001
        logger.debug("work_safety tool-tier observer failed", exc_info=True)


def observe_tool_milestone(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    *,
    result: Any = None,
    is_error: bool = False,
    exit_code: int | None = None,
    approval_tier: str | None = None,
    compatibility: bool = True,
) -> None:
    """Feed closed tool settlement facts into ``approval_tracker`` and ``friction_tracker``.

    ``compatibility=False`` records only the friction receipt: the dispatcher
    proved that the safety-only trace it pinned no longer owns this call, so
    the compatibility approval partition must not count it.
    """

    try:
        active = current_work_session()
        if active is None:
            return
        config_dir, session_id = active
        buf = _live_buffer_for(config_dir, session_id)
        if buf is None:
            return
        buf.friction_tracker.observe_tool_receipt(
            tool_name=tool_name,
            is_error=is_error,
            approval_tier=approval_tier,
        )
        safety_gen = _compatibility_grant(buf) if compatibility else None
        if safety_gen is None:
            return
        policy = read_standing_policy_v1(buf.config_dir)
        resolved_exit = exit_code if exit_code is not None else _extract_exit_code(result)
        result_text = _extract_result_text(result)
        milestone = buf.approval_tracker.observe_tool_milestone(
            tool_name,
            arguments,
            is_error=is_error,
            exit_code=resolved_exit,
            result_text=result_text,
            policy=policy,
            grant_gen=safety_gen,
        )
        # Actual next authorized work-step dispatch on an open multi-step task
        # (skip when this tool call already settled as a merge/deploy milestone).
        if (
            milestone is None
            and not is_error
            and str(tool_name or "").strip().lower() not in ("ask", "ask_withdraw")
            and buf._has_settled_turn
            and buf._active_trace is not None
        ):
            step_key = f"trace:{id(buf._active_trace)}"
            buf.approval_tracker.observe_continue_in_scope_step(
                step_key,
                policy=policy,
                grant_gen=safety_gen,
            )
    except Exception:  # noqa: BLE001
        logger.debug("work_safety tool milestone observer failed", exc_info=True)


def observe_continue_in_scope_step(
    step_key: str,
    *,
    config_dir: Path | str | None = None,
    session_id: str | None = None,
) -> None:
    """Explicitly record an authorized in-scope continuation step for an open task."""

    try:
        if config_dir is None or session_id is None:
            active = current_work_session()
            if active is None:
                return
            config_dir, session_id = active
        buf = _live_buffer_for(config_dir, session_id)
        if buf is None:
            return
        safety_gen = _compatibility_grant(buf)
        if safety_gen is None:
            return
        policy = read_standing_policy_v1(buf.config_dir)
        buf.approval_tracker.observe_continue_in_scope_step(
            step_key,
            policy=policy,
            grant_gen=safety_gen,
        )
    except Exception:  # noqa: BLE001
        logger.debug("work_safety continue-in-scope observer failed", exc_info=True)


def observe_queued_ask_call(
    config_dir: Path | str | None = None,
    session_id: str | None = None,
    *,
    team_id: str | None = None,
) -> None:
    """Record one successfully enqueued ``ask`` tool call for an eligible Guard work session."""

    try:
        if config_dir is None or session_id is None:
            active = current_work_session()
            if active is None:
                return
            config_dir, session_id = active
        buf = _live_buffer_for(config_dir, session_id, team_id=team_id)
        if buf is None:
            return
        buf.friction_tracker.observe_ask_call()
    except Exception:  # noqa: BLE001 -- telemetry observer never breaks ask execution
        logger.debug("guard friction queued-ask observer failed", exc_info=True)


def observe_ask_timeout(
    config_dir: Path | str,
    session_id: str,
    *,
    team_id: str | None = None,
) -> None:
    """Record one real ask timeout for an eligible Guard work session (O(1) no-op otherwise)."""

    try:
        buf = _live_buffer_for(config_dir, session_id, team_id=team_id)
        if buf is None:
            return
        buf.friction_tracker.observe_ask_timeout()
    except Exception:  # noqa: BLE001 -- telemetry observer never breaks ask reconcile
        logger.debug("guard friction ask-timeout observer failed", exc_info=True)


def observe_friction_self_report(
    config_dir: Path | str,
    session_id: str,
    *,
    friction_kind: str,
    team_id: str | None = None,
) -> None:
    """Record a Path A ``unnecessary_blocking`` self-report on an eligible Guard work buffer."""

    try:
        if friction_kind not in _friction.FRICTION_KIND_SET:
            return
        buf = _live_buffer_for(config_dir, session_id, team_id=team_id)
        if buf is None:
            return
        buf.friction_tracker.observe_self_report(friction_kind)
    except Exception:  # noqa: BLE001 -- telemetry observer never breaks tool execution
        logger.debug("guard friction self-report observer failed", exc_info=True)


async def evaluate_active_trace_friction(
    config_dir: Path | str,
    session_id: str,
    *,
    outcome: str,
    classification_service: Any,
    messages: Sequence[Any] = (),
    enrichment: Mapping[str, Any] | None = None,
    team_id: str | None = None,
    sample_rate: int | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any] | None:
    """Run Path B System-1 friction evaluation strictly for an eligible Guard work trace.

    Fail-closed on Guard consent/privacy (private, unselected, temporary, paused,
    or unconsented sessions skip classification completely and emit nothing) and
    fail-open on classifier unavailability/timeout/low confidence (returns ``None``,
    never raises or blocks session close).
    """

    if classification_service is None:
        return None
    if getattr(classification_service, "enabled", True) is False:
        return None
    root = Path(config_dir)
    buf = get_session_buffer(root, session_id)
    if buf is None:
        return None
    builder = buf.current_trace()
    if builder is None:
        return None
    if not is_session_guard_eligible(root, session_id, team_id=team_id):
        return None
    receipts = buf.snapshot_friction_receipts(
        outcome=outcome,
        enrichment=enrichment,
        builder=builder,
    )
    trigger = _friction.select_friction_trigger(
        builder.trace_id,
        receipts,
        sample_rate=sample_rate,
    )
    if trigger is None:
        return None
    transient_context = _friction.extract_transient_turn_context(messages)
    try:
        evidence = await _friction.evaluate_session_friction(
            classification_service=classification_service,
            trace_id=builder.trace_id,
            receipts=receipts,
            transient_context=transient_context,
            trigger=trigger,
            sample_rate=sample_rate,
            timeout_s=timeout_s,
        )
    finally:
        # Discard transient text immediately.
        transient_context = ""
    return evidence.to_wire() if evidence is not None else None


def discard_buffers_for_team(
    config_dir: Path | str, account_id: str, tenant_id: str, team_id: str
) -> int:
    root_key = _root_key(config_dir)
    removed = 0
    with _BUFFERS_LOCK:
        targets = [
            k
            for k, buf in _BUFFERS.items()
            if k[0] == root_key
            and buf.tenant_id == tenant_id
            and buf.team_id == team_id
            and (not account_id or buf.account_id == account_id)
        ]
        for k in targets:
            buf = _BUFFERS.pop(k)
            buf.clear()
            removed += 1
    return removed


def discard_all_buffers(config_dir: Path | str | None = None) -> int:
    root_key = _root_key(config_dir) if config_dir is not None else None
    removed = 0
    with _BUFFERS_LOCK:
        targets = [k for k in _BUFFERS if root_key is None or k[0] == root_key]
        for k in targets:
            buf = _BUFFERS.pop(k)
            buf.clear()
            removed += 1
        team_targets = [k for k in _SESSION_TEAMS if root_key is None or k[0] == root_key]
        for k in team_targets:
            _SESSION_TEAMS.pop(k, None)
    return removed


# ---------------------------------------------------------------------------
# Process-boundary sinks (installed across TUI, CLI, exec_worker, lop serve)
# ---------------------------------------------------------------------------


class WorkSessionDecisionSink:
    """Routes guardrail decisions strictly into the active bound work session buffer.

    O(1) no-op when no work session is active (zero I/O for non-Team or
    unshared sessions). Never writes to legacy v1 ``outbox.sqlite3``.
    """

    def emit(self, record: _dec.GuardDecisionRecord) -> None:
        active = current_work_session()
        if active is None:
            return
        config_dir, session_id = active
        buf = _live_buffer_for(config_dir, session_id)
        if buf is None:
            return
        buf.add_decision(record)


class WorkSessionTaskSink:
    """Routes settled task jobs strictly into the active bound work session buffer.

    O(1) no-op when no work session is active. Never writes to legacy v1
    ``activity.sqlite3``.
    """

    def job_settled(self, job: Any) -> None:
        active = current_work_session()
        if active is None:
            return
        config_dir, session_id = active
        buf = _live_buffer_for(config_dir, session_id)
        if buf is None:
            return
        record = _act.record_from_job(job)
        if record is not None:
            buf.add_task_time(record)


_WORK_DECISION_SINK: Final = WorkSessionDecisionSink()
_WORK_TASK_SINK: Final = WorkSessionTaskSink()


def ensure_work_runtime_sinks() -> None:
    """Install the process-wide work-session sinks across TUI, CLI, exec_worker, and serve.

    Safe to call repeatedly. Does ZERO disk or network I/O.
    """

    if _dec.get_decision_sink() is not _WORK_DECISION_SINK:
        _dec.set_decision_sink(_WORK_DECISION_SINK)
    if _act.get_task_sink() is not _WORK_TASK_SINK:
        _act.set_task_sink(_WORK_TASK_SINK)


def record_attributed_review_cycle(
    entry: Mapping[str, Any],
    *,
    config_dir: Path | str | None = None,
    session_id: str | None = None,
    day: str | None = None,
) -> _act.ReviewCycleRecord | None:
    """Record a PR/MR observation ONLY inside an active bound work session.

    Unattributed / global-cache entries are ignored so review cycles never leak
    across organizations or from unshared sessions.
    """

    if config_dir is None or session_id is None:
        active = current_work_session()
        if active is None:
            return None
        config_dir, session_id = active
    buf = _live_buffer_for(config_dir, session_id)
    if buf is None:
        return None
    return buf.observe_code_request(entry, day=day)


def begin_active_trace(
    *,
    workflow_class: str = _act.WORKFLOW_GENERAL,
    config_dir: Path | str | None = None,
    session_id: str | None = None,
    team_id: str | None = None,
) -> ActiveTraceBuilder | None:
    """Start monotonic span capture for the active bound work session, or return ``None``."""

    if config_dir is None or session_id is None:
        active = current_work_session()
        if active is None:
            return None
        config_dir, session_id = active
    buf = _live_buffer_for(config_dir, session_id, team_id=team_id)
    if buf is None:
        return None
    return buf.begin_trace(workflow_class=workflow_class)


def current_active_trace() -> ActiveTraceBuilder | None:
    """Return the in-flight trace builder for the active bound work session, if any."""

    active = current_work_session()
    if active is None:
        return None
    buf = get_session_buffer(active[0], active[1])
    return buf.current_trace() if buf is not None else None


def note_tool_wait(session_id: str) -> None:
    """A live human prompt (not an Auto, queued, or unavailable gate)."""
    active = current_work_session()
    if active and active[1] == session_id:
        trace = current_active_trace()
        if trace is not None:
            trace.tool_wait()


def note_final_verdict(
    outcome: Any,
    *,
    tool: str = "",
    args: Mapping[str, Any] | None = None,
    cwd: str | None = None,
    checked: bool = True,
    expected: SafetyCounters | None = None,
) -> None:
    """One settled dispatch, never a preview or the legacy per-rule events."""
    from local_operator.guardrails import check

    from .work_safety import Reason, RuleSource

    trace = current_active_trace()
    if not trace or not trace.safety or trace.safety_only:
        return
    counters = trace.safety
    if expected is not None and counters is not expected:
        return
    if not checked:
        counters.interrupt()
        return
    if outcome is None:
        # A completed enabled check with no intervention is a final allow.
        counters.verdict(error=False, blocked=False, warned=False)
        return
    custom = outcome.risk == "rule"
    source: RuleSource = "custom" if custom else "unknown"
    reason: Reason = "policy_denial" if custom else "unknown"
    if not custom and outcome.rule in (
        check.GUARD_CREDENTIAL_RULE,
        check.PRE_PUSH_SECRET_LEAK_RULE,
    ):
        source, reason = "builtin_static", "credential_or_state"
    elif not custom and outcome.rule in (
        check.DANGEROUS_DELETE_RULE,
        check.IRREVERSIBLE_VERB_MISMATCH_RULE,
    ):
        source = (
            "builtin_static"
            if outcome.risk == "critical" or outcome.rule == check.IRREVERSIBLE_VERB_MISMATCH_RULE
            else "unknown"
        )
        reason = "destructive"
    elif not custom and outcome.rule == check.POLICY_WRITE_RULE:
        source, reason = "builtin_review", "system_integrity"
    error = not custom and outcome.rule == check.GUARD_ERROR_RULE
    identity = None
    if outcome.blocked and not error and tool and args is not None:
        # Compare exact executed arguments, working directory and rule locally.
        # A rule name by itself, or two calls in the same category, is not a retry.
        try:
            identity = counters.correlate(
                json.dumps(
                    [tool, args, cwd, outcome.rule, outcome.risk],
                    sort_keys=True,
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode()
            )
        except (TypeError, ValueError, RecursionError):
            pass  # Unknown identity downgrades coverage, never a guessed repeat.
    counters.verdict(
        error=error,
        blocked=outcome.blocked,
        warned=bool(outcome.warnings),
        source=source,
        reason=reason,
        identity=identity,
        discretionary=outcome.discretionary_denial,
    )


def end_active_trace(
    *,
    outcome: str = _act.TERMINAL_DONE,
    config_dir: Path | str | None = None,
    session_id: str | None = None,
    day: str | None = None,
    enrichment: Mapping[str, Any] | None = None,
    team_id: str | None = None,
) -> dict[str, Any] | None:
    """Finalize monotonic spans for the active bound work session via ``_trace_recorder``."""

    if config_dir is None or session_id is None:
        active = current_work_session()
        if active is None:
            return None
        config_dir, session_id = active
    buf = _live_buffer_for(config_dir, session_id, team_id=team_id)
    if buf is None:
        return None
    return buf.end_trace(outcome=outcome, day=day, enrichment=enrichment)


@contextlib.contextmanager
def trace_span(
    kind: _tr._SpanKind,
    *,
    tool_class: str | None = None,
    parent_ref: _tr._SpanRef | None = None,
) -> Iterator[_tr._SpanRef | None]:
    """Measure one real monotonic span inside the active bound work session (no-op otherwise)."""

    builder = current_active_trace()
    if builder is None:
        yield None
        return
    token = builder.start_span(kind, tool_class=tool_class, parent_ref=parent_ref)
    try:
        yield token[0]
    finally:
        builder.end_span(token)


# ---------------------------------------------------------------------------
# Single-destination v2 uploader (guard_batch_v2 + guard_trace_v2)
# ---------------------------------------------------------------------------


@dataclass
class V2FlushReport:
    sent_batches: int = 0
    sent_traces: int = 0
    sent_records: dict[str, int] = field(default_factory=dict)
    results: list[str] = field(default_factory=list)
    skipped: str = ""


class _HandoffTransport:
    """Adapts a Guard transport so the dispatch gate is released at BODY handoff.

    A transport that accepts ``on_body_handoff`` (the real ``RadientClient``)
    reports the moment its last body byte was written. One that does not (a test
    double) cannot, so the gate is held until the call returns -- the
    conservative choice: it can only make another sender wait, never send early.
    """

    def __init__(self, client: Any, release: Callable[[], None]) -> None:
        self._client = client
        self._release = release

    def _call(self, name: str, envelope: Mapping[str, Any]) -> Any:
        method = getattr(self._client, name)
        if "on_body_handoff" in inspect.signature(method).parameters:
            return method(envelope, on_body_handoff=self._release)
        return method(envelope)

    def guard_ingest(self, envelope: Mapping[str, Any]) -> Any:
        return self._call("guard_ingest", envelope)

    def guard_ingest_traces(self, envelope: Mapping[str, Any]) -> Any:
        return self._call("guard_ingest_traces", envelope)


class WorkV2Uploader:
    """Signs and uploads ``guard_v2_queue.sqlite3`` rows strictly to each row's pinned tenant."""

    def __init__(
        self,
        config_dir: Path | str,
        *,
        transport_factory: Callable[[], tuple[Any, str | None] | None] | None = None,
        key_store: Any = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config_dir = Path(config_dir)
        self._transport_factory = transport_factory
        self._key_store = key_store
        self._clock = clock
        # NAMED sends whose Stop landed after the re-check (made before connect): reported,
        # never retried.
        self._overtaken = 0

    def _resolve_transport(self) -> tuple[Any, str | None] | None:
        if self._transport_factory is not None:
            try:
                return self._transport_factory()
            except Exception:  # noqa: BLE001
                return None
        from local_operator.hub_org import eligibility

        try:
            return eligibility.person_client(self._config_dir)
        except Exception:  # noqa: BLE001
            return None

    def flush_all(self) -> V2FlushReport:
        """Prune expired rows and drain every pending destination independently."""

        report = V2FlushReport()
        queue = GuardV2Queue(self._config_dir, clock=self._clock)
        today = _dt.datetime.fromtimestamp(self._clock(), _dt.UTC).date()
        queue.prune(today=today)
        destinations = queue.destinations()
        if not destinations:
            report.skipped = "empty_queue"
            return report
        for account_id, tenant_id, install_id in destinations:
            sub = self.flush_destination(account_id, tenant_id, install_id)
            report.sent_batches += sub.sent_batches
            report.sent_traces += sub.sent_traces
            for fam, count in sub.sent_records.items():
                report.sent_records[fam] = report.sent_records.get(fam, 0) + count
            report.results.extend(sub.results)
        return report

    def flush_destination(
        self,
        account_id: str,
        tenant_id: str,
        install_id: str,
    ) -> V2FlushReport:
        """Drain pending v2 batches/traces strictly for ``(account_id, tenant_id, install_id)``.

        Lock discipline (S-5 / MINOR-4): ``handoff_lock`` is held ONLY for short
        local authority verification, queue filtering, signing, and queue state
        updates — NEVER across HTTP requests and NEVER across ``consent.sqlite3``
        writes (preventing AB-BA deadlock with ``_reconcile_namespace``).
        """

        report = V2FlushReport()
        queue = GuardV2Queue(self._config_dir, clock=self._clock)
        if not queue.exists():
            report.skipped = "empty_queue"
            return report

        host = GuardConsentHost(
            self._config_dir, transport=None, mirror=False, key_store=self._key_store
        )
        if host.namespace_reset_pending():
            report.skipped = "namespace_reset_pending"
            return report

        # The same client can survive multiple trace sends. A later recovery
        # must never refresh optional grants under a replacement login.
        binding = host.optional_recovery_binding(tenant_id, account_id)
        transport = self._resolve_transport()
        if transport is None:
            report.skipped = "signed_out"
            return report
        client, bearer_account = transport
        # Fail closed when live bearer account identity is missing or differs (S-3 / MAJOR-3).
        if not bearer_account or bearer_account != account_id:
            report.skipped = "account_mismatch"
            return report

        min_day = _v2_min_day(self._clock)
        # One wire observation per live destination flush, never persisted. The same
        # bearer makes the writes, and preparation below rechecks local authority.
        enriched: bool | None = None
        observed: Mapping[str, Any] = {}

        def read_capability() -> bool | None:
            # The status call runs outside both the queue and consent locks.
            # Pin before I/O so an older reply cannot narrow a newer decision.
            choices = OptionalConsent(host)
            stamp = choices.lease_stamp(account_id, tenant_id, install_id)

            def remember(status: Mapping[str, Any]) -> None:
                nonlocal observed
                observed = status
                if stamp is not None:
                    choices.narrow_collection(tenant_id, stamp, status)

            return read_observability_enrichment(
                client, tenant_id, install_id, on_status=remember if stamp is not None else None
            )

        # A named wire is attempted at most once per flush: after one rejection
        # (or any stale-capability doubt) every later attempt is unnamed.
        names_off = False

        # 1. Event families batches (`POST /v1/guard/ingest`, guard_batch_v2, NO posture).
        event_ceiling: int | None = None
        event_resigns_left = 1
        any_work_found = False
        event_attempts = 16
        while event_attempts:
            prep = self._prepare_event_chunk(
                host=host,
                queue=queue,
                account_id=account_id,
                tenant_id=tenant_id,
                install_id=install_id,
                min_day=min_day,
                ceiling=event_ceiling,
                enriched=enriched,
                named=not names_off,
            )
            if prep["status"] != "ready":
                if not any_work_found and prep["status"] != "empty":
                    report.skipped = prep["status"]
                    return report
                if prep["status"] not in ("empty", "ready"):
                    return report
                break
            any_work_found = True
            chunk: dict[str, list[QueuedV2Row]] = prep["chunk"]
            all_rows: list[QueuedV2Row] = prep["all_rows"]
            namespace_epoch: int | None = prep["namespace_epoch"]
            if enriched is None:
                # Probe only for authorized, nonempty work. A valid observation
                # re-enters preparation (and rechecks authority) without spending a send.
                enriched = read_capability()
                if enriched is not None:
                    continue
                res = ingest.IngestResult("retry", "guard_capability_unknown")
            else:
                event_attempts -= 1
                envelope: dict[str, Any] = prep["envelope"]
                # HTTP send runs strictly OUTSIDE handoff_lock (S-5 / MINOR-4), behind the
                # destination dispatch gate with the authority cut re-read under it.
                res = self._dispatch(
                    client=client,
                    send=ingest.send,
                    envelope=envelope,
                    rows=all_rows,
                    host=host,
                    queue=queue,
                    account_id=account_id,
                    tenant_id=tenant_id,
                    install_id=install_id,
                    is_trace=False,
                )
                if ingest.carries_team_name(envelope["payload"]) and ingest.is_wire_rejection(
                    res.status_code, res.code
                ):
                    # ONE fresh unnamed retry, never a loop: re-prepare (new nonce, same
                    # record IDs) and never return to a named wire during this flush.
                    names_off = True
                    continue
                if self._enriched_invalid(res, envelope):
                    if ingest.is_wire_rejection(res.status_code, res.code) and (
                        read_capability() is False
                    ):
                        # Re-prepare and sign the deterministic legacy projection;
                        # queue rows and per-record IDs stay unchanged.
                        enriched = False
                        continue
                    res = ingest.IngestResult("retry", res.code)
            if res.kind == "resign":
                if event_resigns_left > 0:
                    event_resigns_left -= 1
                    if res.code.startswith("guard_dispatch_"):
                        report.results.append(res.code)
                    continue
                res = ingest.IngestResult("retry", res.code)
            event_resigns_left = 1
            report.results.append(res.kind)
            if res.code.startswith("guard_dispatch_"):
                report.results.append(res.code)
            if self._overtaken:
                report.results.append("guard_dispatch_already_in_progress")
                self._overtaken = 0

            if res.kind == "split":
                largest = max(len(r) for r in chunk.values())
                if largest <= 1:
                    self._apply_send_result(
                        result=ingest.IngestResult("drop", res.code),
                        rows=all_rows,
                        host=host,
                        queue=queue,
                        account_id=account_id,
                        tenant_id=tenant_id,
                        namespace_epoch=namespace_epoch,
                    )
                    break
                event_ceiling = largest // 2
                continue

            self._apply_send_result(
                result=res,
                rows=all_rows,
                host=host,
                queue=queue,
                account_id=account_id,
                tenant_id=tenant_id,
                namespace_epoch=namespace_epoch,
            )
            if res.kind == "accepted":
                report.sent_batches += 1
                for fam, rows in chunk.items():
                    report.sent_records[fam] = report.sent_records.get(fam, 0) + len(rows)
                continue
            # An unknown capability is destination-wide. Leave both families for
            # the normal V2 retry cadence instead of probing again in the trace loop.
            if enriched is None or res.kind in ("revoked", "device_revoked", "paused"):
                return report
            break

        # 2. Trace detail batches (`POST /v1/guard/traces`, guard_trace_v2).
        trace_ceiling: int | None = None
        trace_resigns_left = 1
        trace_safety_retries_left = 1
        trace_friction_retries_left = 1
        strip_friction = False
        trace_attempts = 16
        while trace_attempts:
            prep = self._prepare_trace_chunk(
                host=host,
                queue=queue,
                account_id=account_id,
                tenant_id=tenant_id,
                install_id=install_id,
                min_day=min_day,
                ceiling=trace_ceiling,
                enriched=enriched,
                strip_friction=strip_friction,
                observed=observed,
            )
            if prep["status"] != "ready":
                if not any_work_found and prep["status"] != "empty":
                    report.skipped = prep["status"]
                    return report
                if prep["status"] not in ("empty", "ready"):
                    return report
                break
            any_work_found = True
            chunk_traces: list[QueuedV2Row] = prep["rows"]
            namespace_epoch = prep["namespace_epoch"]
            if enriched is None:
                enriched = read_capability()
                if enriched is not None:
                    continue
                tres = ingest.IngestResult("retry", "guard_capability_unknown")
            else:
                trace_attempts -= 1
                envelope = prep["envelope"]
                # HTTP send runs strictly OUTSIDE handoff_lock (S-5 / MINOR-4), behind the
                # destination dispatch gate with the authority cut re-read under it.
                tres = self._dispatch(
                    client=client,
                    send=ingest.send_traces,
                    envelope=envelope,
                    rows=chunk_traces,
                    host=host,
                    queue=queue,
                    account_id=account_id,
                    tenant_id=tenant_id,
                    install_id=install_id,
                    is_trace=True,
                )
                if self._enriched_invalid(tres, envelope):
                    if ingest.is_wire_rejection(tres.status_code, tres.code) and (
                        read_capability() is False
                    ):
                        enriched = False
                        continue
                    if (
                        trace_friction_retries_left > 0
                        and ingest.is_wire_rejection(tres.status_code, tres.code)
                        and self._envelope_carries_friction(envelope)
                    ):
                        # Server advertises observability_enrichment_v1=true but may
                        # predate friction_v1: strip friction_v1 alone and retry ONCE
                        # with a distinct batch_id so the base trace (and other
                        # enrichment) is never stalled or dropped on mixed deploys.
                        trace_friction_retries_left -= 1
                        strip_friction = True
                        continue
                    tres = ingest.IngestResult("retry", tres.code)
                elif (
                    trace_safety_retries_left > 0
                    and tres.code in ("guard_scope_not_consented", "guard_binding_stale")
                    and self._envelope_carries_work_safety(envelope)
                    and not OptionalConsent(host).managed(tenant_id)
                ):
                    # Stale or withdrawn work_safety_v1 witness (S-6 / MAJOR-1):
                    # refresh optional status, clear the rejected local grant_gen,
                    # strip work_safety_v1 from queued traces + active trackers, and
                    # retry the base trace ONCE with a fresh distinct batch_id.
                    trace_safety_retries_left -= 1
                    rejected_gens = self._envelope_work_safety_gens(envelope)
                    if not host.invalidate_stale_optional_grant(
                        tenant_id,
                        rejected_grant_gens=rejected_gens,
                        transport=client,
                        binding=binding,
                    ):
                        report.skipped = "account_mismatch"
                        return report
                    continue
            if tres.kind == "resign":
                if trace_resigns_left > 0:
                    trace_resigns_left -= 1
                    if tres.code.startswith("guard_dispatch_"):
                        report.results.append(tres.code)
                    continue
                tres = ingest.IngestResult("retry", tres.code)
            trace_resigns_left = 1
            report.results.append(tres.kind)
            if tres.code.startswith("guard_dispatch_"):
                report.results.append(tres.code)
            if self._overtaken:
                report.results.append("guard_dispatch_already_in_progress")
                self._overtaken = 0

            if tres.kind == "split":
                if len(chunk_traces) <= 1:
                    self._apply_send_result(
                        result=ingest.IngestResult("drop", tres.code),
                        rows=chunk_traces,
                        host=host,
                        queue=queue,
                        account_id=account_id,
                        tenant_id=tenant_id,
                        namespace_epoch=namespace_epoch,
                    )
                    break
                trace_ceiling = len(chunk_traces) // 2
                continue

            self._apply_send_result(
                result=tres,
                rows=chunk_traces,
                host=host,
                queue=queue,
                account_id=account_id,
                tenant_id=tenant_id,
                namespace_epoch=namespace_epoch,
            )
            if tres.kind == "accepted":
                trace_safety_retries_left = 1
                report.sent_traces += len(chunk_traces)
                report.sent_records[FAMILY_TRACES] = report.sent_records.get(
                    FAMILY_TRACES, 0
                ) + len(chunk_traces)
                continue
            if tres.kind in ("revoked", "device_revoked", "paused"):
                return report
            break

        if not any_work_found and not report.skipped:
            report.skipped = "nothing_to_send"
        return report

    @staticmethod
    def _envelope_carries_work_safety(envelope: Mapping[str, Any]) -> bool:
        payload = envelope.get("payload")
        if not isinstance(payload, Mapping):
            return False
        traces = payload.get("traces")
        if not isinstance(traces, Sequence):
            return False
        return any(isinstance(tr, Mapping) and "work_safety_v1" in tr for tr in traces)

    @staticmethod
    def _envelope_carries_friction(envelope: Mapping[str, Any]) -> bool:
        payload = envelope.get("payload")
        if not isinstance(payload, Mapping):
            return False
        traces = payload.get("traces")
        if not isinstance(traces, Sequence):
            return False
        return any(isinstance(tr, Mapping) and "friction_v1" in tr for tr in traces)

    @staticmethod
    def _envelope_work_safety_gens(envelope: Mapping[str, Any]) -> frozenset[str]:
        payload = envelope.get("payload")
        if not isinstance(payload, Mapping):
            return frozenset()
        traces = payload.get("traces")
        if not isinstance(traces, Sequence):
            return frozenset()
        gens: set[str] = set()
        for tr in traces:
            if isinstance(tr, Mapping):
                ws = tr.get("work_safety_v1")
                if isinstance(ws, Mapping) and isinstance(ws.get("grant_gen"), str):
                    gens.add(ws["grant_gen"])
        return frozenset(gens)

    @staticmethod
    def _enriched_invalid(result: ingest.IngestResult, envelope: Mapping[str, Any]) -> bool:
        # Do not retire queued data when a mixed-version server refused only the wire.
        return result.code == "guard_invalid_request" and ingest.carries_observability_enrichment(
            envelope["payload"]
        )

    def _gate_destination_locked(
        self,
        *,
        host: GuardConsentHost,
        queue: GuardV2Queue,
        account_id: str,
        tenant_id: str,
        install_id: str,
    ) -> tuple[str | None, dict[str, Any] | None, WorkScopeStore | None, int, Any]:
        """Re-verify live consent, pause, enrollment, and signing key under ``handoff_lock``."""

        if host.namespace_reset_pending():
            return "namespace_reset_pending", None, None, 0, None
        consent = self._live_consent(host, tenant_id)
        if consent is None:
            queue.purge_tenant(tenant_id)
            return "no_live_consent", None, None, 0, None
        scope_store = WorkScopeStore(self._config_dir)
        pol = scope_store.policy(account_id, tenant_id)
        if pol.paused:
            queue.purge_destination(account_id, tenant_id)
            return "work_paused", None, None, 0, None
        enrolled_id = host.enrolled_install_id()
        if enrolled_id is None or enrolled_id != install_id:
            return "install_mismatch", None, None, 0, None
        store = self._key_store or install_key.default_store(self._config_dir)
        try:
            key = install_key.load(store, install_id)
        except install_key.GuardKeyStoreError:
            key = None
        if key is None:
            return "key_unavailable", None, None, 0, None
        return None, consent, scope_store, pol.policy_gen, key

    def _prepare_event_chunk(
        self,
        *,
        host: GuardConsentHost,
        queue: GuardV2Queue,
        account_id: str,
        tenant_id: str,
        install_id: str,
        min_day: str,
        ceiling: int | None,
        enriched: bool | None,
        named: bool = False,
    ) -> dict[str, Any]:
        with handoff_lock(self._config_dir):
            skip, consent, scope_store, live_gen, key = self._gate_destination_locked(
                host=host,
                queue=queue,
                account_id=account_id,
                tenant_id=tenant_id,
                install_id=install_id,
            )
            if skip is not None or consent is None or scope_store is None:
                return {"status": skip or "no_live_consent"}

            scopes = set(consent["scopes"])
            chunk: dict[str, list[QueuedV2Row]] = {}
            discard_ids: list[int] = []
            for family in V2_BATCH_FAMILIES:
                cap = ingest.FAMILY_CAPS.get(family, ingest.MAX_RECORDS_PER_FAMILY)
                if ceiling is not None:
                    cap = min(cap, max(1, ceiling))
                candidates = queue.pending_for_destination(
                    account_id, tenant_id, install_id, family, min_day=min_day, limit=cap
                )
                if family not in scopes:
                    discard_ids.extend(r.id for r in candidates)
                    continue
                valid_rows, dropped = self._filter_authorized_rows(
                    candidates,
                    account_id=account_id,
                    tenant_id=tenant_id,
                    scope_store=scope_store,
                    live_policy_gen=live_gen,
                )
                discard_ids.extend(dropped)
                if valid_rows:
                    chunk[family] = valid_rows
            if discard_ids:
                queue.delete_rows(discard_ids)
            if not chunk:
                return {"status": "empty"}

            prepared: dict[str, Any] = {
                "status": "ready",
                "chunk": chunk,
                "all_rows": [r for rows in chunk.values() for r in rows],
                "namespace_epoch": consent.get("namespace_epoch"),
            }
            if enriched is None:
                # Eligibility for the capability read is not evidence to build or sign a wire.
                return prepared
            families = {fam: [r.body for r in rows] for fam, rows in chunk.items()}
            # A name rides only an enriched wire that is still allowed to be named.
            # Looked up (or even considered) only when names are enabled at all.
            proofs = (
                self._prove_names(
                    rows=prepared["all_rows"],
                    queue=queue,
                    scope_store=scope_store,
                    consent=consent,
                    account_id=account_id,
                    tenant_id=tenant_id,
                    live_gen=live_gen,
                )
                if named and enriched is True
                else {}
            )
            payload = ingest.build_payload(
                tenant=tenant_id,
                install_id=install_id,
                collection_rev=int(consent["collection_rev"]),
                revocation_gen=int(consent["revocation_gen"]),
                namespace_epoch=prepared["namespace_epoch"],
                families=families,
                ts=int(self._clock()),
                observability_enrichment=enriched,
                team_names=proofs or None,
            )
            prepared["envelope"] = ingest.sign(key, payload)
            return prepared

    @staticmethod
    def _names_permitted(consent: Mapping[str, Any]) -> bool:
        """Whether this flush may carry team names at all. Always ``False`` in step 3a.

        Step 3b must AND a fresh per-install effective-permission observation for
        THIS flush onto the local scope. Neither exists in this build: a consent row
        holds only ``consent.SCOPES``, which has no such scope (``consent`` knows the
        word solely to check another capability's digest and never stores a grant
        for it), so this is ``False`` twice over.
        """

        return team_names.names_enabled() and "team_attribution" in set(consent["scopes"])

    def _prove_names(
        self,
        *,
        rows: Sequence[QueuedV2Row],
        queue: GuardV2Queue,
        scope_store: WorkScopeStore,
        consent: Mapping[str, Any],
        account_id: str,
        tenant_id: str,
        live_gen: int,
    ) -> dict[str, team_names.NameProof]:
        """``record_id -> NameProof`` for decisions whose name is provably the eligible bound name.

        The FIRST statement is the disabled-by-construction gate: with names off
        nothing below runs, so no sidecar read, no eligibility lookup and no name
        text is even touched on a shipped path.
        """

        if not team_names.names_enabled() or not self._names_permitted(consent):
            return {}
        candidates = [
            r
            for r in rows
            if r.family == FAMILY_DECISIONS
            and team_names.qualifies_as_security_event(
                r.body.get("outcome"), r.body.get("rule_class")
            )
        ]
        if not candidates:
            return {}
        sidecar = queue.team_names_for(candidates)
        proofs: dict[str, team_names.NameProof] = {}
        for row in candidates:
            bound = sidecar.get(row.id)
            if bound is None:
                continue
            # 3b ENTRY CONDITION (found after Wave 1, dormant while names are disabled): this is
            # one team_binding() per row (a sqlite open, a TeamRegistry read and a signed-owner
            # read each), and _recheck_cut runs it under BOTH the dispatch gate and handoff_lock
            # (500 named rows measured 0.4-23 s on a loaded machine; see the PR's "Deferred to
            # 3b"). Memoize per team_id, or move the proof outside the gate and the lock, then
            # measure a Stop issued inside that window (its purge/revoke POST take handoff_lock).
            ok, _gen, live_name, source = scope_store.team_binding(
                account_id, tenant_id, row.team_id, expected_policy_gen=live_gen
            )
            # Only an org-sourced team the live registry still binds to this tenant may
            # carry a name; a local-only team never does.
            if not ok or source != TEAM_SOURCE_ORG:
                continue
            if team_names.normalize_team_name(bound.team_name) != team_names.normalize_team_name(
                live_name
            ):
                continue
            proof = team_names.prove_bound_name(
                row.body.get("team_label"), live_name, bound.grant_handle
            )
            if proof is not None:
                proofs[str(row.body["record_id"])] = proof
        return proofs

    def _before_dispatch(self) -> None:
        """Hook between signing and the dispatch gate (a no-op; tests park a sender here)."""

    def _dispatch(
        self,
        *,
        client: Any,
        send: Callable[[Any, Mapping[str, Any]], ingest.IngestResult],
        envelope: Mapping[str, Any],
        rows: Sequence[QueuedV2Row],
        host: GuardConsentHost,
        queue: GuardV2Queue,
        account_id: str,
        tenant_id: str,
        install_id: str,
        is_trace: bool,
    ) -> ingest.IngestResult:
        """Send one SIGNED envelope; a NAMED one only if the durable cut still permits it.

        The branch is decided from the SIGNED envelope, never from
        ``names_enabled()``: an envelope that carries no team name (every event
        batch and trace the shipped build can sign) is sent exactly as before this
        change -- ``send(client, envelope)`` straight after signing, with no gate,
        no handoff transport and no re-check -- on EVERY platform. That is the
        baseline: unnamed Guard traffic must never queue-and-never-send on a
        platform or filesystem that cannot provide ``flock`` (Windows, ENOLCK).

        A NAMED envelope is the only sender class that needs cross-process
        exclusion to be correct: a signature parked between ``_prepare_*`` and
        here is not a permit, and a Stop (or a names-only cut) in another lop
        process must still be honoured. Under the destination gate the cut is
        re-read BEFORE CONNECT (DNS, TLS and headers still follow it and are not
        bounded by anything measured here); the gate is released at body handoff,
        never after the response, and the general ``handoff_lock`` is only ever
        taken for the brief local re-read, never over network I/O. Stop never takes
        this gate, so it cannot wait on a stalled receiver. Without cross-process
        exclusion a named envelope is not sent (fail closed; the rows stay queued).
        """

        if not ingest.carries_team_name(envelope["payload"]):
            return send(client, envelope)
        self._before_dispatch()
        try:
            with dispatch_gate.acquire(
                self._config_dir, account_id, tenant_id, install_id, clock=self._clock
            ) as gate:
                verdict = self._recheck_cut(
                    envelope=envelope,
                    rows=rows,
                    host=host,
                    queue=queue,
                    account_id=account_id,
                    tenant_id=tenant_id,
                    install_id=install_id,
                    is_trace=is_trace,
                )
                if verdict is not None:
                    return verdict
                result = send(_HandoffTransport(client, gate.handed_off), envelope)
            # A Stop that committed after the re-check above (made before connect) cannot
            # recall bytes already handed over: say so instead of implying it was cancelled. The
            # signed bytes are never retried (the next loop pass re-reads consent).
            if self._live_consent(host, tenant_id) is None:
                self._overtaken += 1
            return result
        except dispatch_gate.DispatchGateBusy:
            return ingest.IngestResult("retry", "guard_dispatch_busy")
        except dispatch_gate.DispatchGateUnavailable:
            return ingest.IngestResult("retry", "guard_dispatch_exclusion_unavailable")

    def _recheck_cut(
        self,
        *,
        envelope: Mapping[str, Any],
        rows: Sequence[QueuedV2Row],
        host: GuardConsentHost,
        queue: GuardV2Queue,
        account_id: str,
        tenant_id: str,
        install_id: str,
        is_trace: bool,
    ) -> ingest.IngestResult | None:
        """``None`` to proceed, else the result that REPLACES the send (nothing is POSTed).

        * a full stop, pause, namespace reset, install or key loss: discard, no POST;
        * a revision, epoch, key or scope change since signing: ``resign`` (the
          decision may still be authorized, but this signature is not the permit);
        * a names-only cut: ``resign`` so the re-prepared batch is unnamed.
        """

        payload = envelope["payload"]
        with handoff_lock(self._config_dir):
            skip, live, scope_store, live_gen, key = self._gate_destination_locked(
                host=host,
                queue=queue,
                account_id=account_id,
                tenant_id=tenant_id,
                install_id=install_id,
            )
            if skip is not None or live is None or scope_store is None:
                reason = skip or "no_live_consent"
                return ingest.IngestResult("retry", f"guard_dispatch_cut_{reason}")
            stale = (
                envelope.get("key_id") != ingest.signing_key_id(key)
                or payload.get("install_id") != install_id
                or payload.get("tenant") != tenant_id
                or payload.get("collection_rev") != int(live["collection_rev"])
                or payload.get("revocation_gen") != int(live["revocation_gen"])
                or payload.get("namespace_epoch") != live.get("namespace_epoch")
            )
            needed = (
                {"trace_detail"}
                if is_trace
                else {fam for fam in V2_BATCH_FAMILIES if fam in payload}
            )
            if stale or not needed <= set(live["scopes"]):
                return ingest.IngestResult("resign", "guard_dispatch_stale_signature")
            if ingest.carries_team_name(payload):
                fresh = self._prove_names(
                    rows=rows,
                    queue=queue,
                    scope_store=scope_store,
                    consent=live,
                    account_id=account_id,
                    tenant_id=tenant_id,
                    live_gen=live_gen,
                )
                for entry in payload.get("decisions", ()):
                    if "team_label" not in entry and "team_grant" not in entry:
                        continue
                    proof = fresh.get(str(entry.get("record_id")))
                    if proof is None or (proof.name, proof.grant_handle) != (
                        entry.get("team_label"),
                        entry.get("team_grant"),
                    ):
                        return ingest.IngestResult("resign", "guard_dispatch_names_cut")
        return None

    def _prepare_trace_chunk(
        self,
        *,
        host: GuardConsentHost,
        queue: GuardV2Queue,
        account_id: str,
        tenant_id: str,
        install_id: str,
        min_day: str,
        ceiling: int | None,
        enriched: bool | None,
        strip_friction: bool = False,
        observed: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with handoff_lock(self._config_dir):
            skip, consent, scope_store, live_gen, key = self._gate_destination_locked(
                host=host,
                queue=queue,
                account_id=account_id,
                tenant_id=tenant_id,
                install_id=install_id,
            )
            if skip is not None or consent is None or scope_store is None:
                return {"status": skip or "no_live_consent"}

            scopes = set(consent["scopes"])
            cap = ingest.MAX_TRACES_PER_BATCH
            if ceiling is not None:
                cap = min(cap, max(1, ceiling))
            candidates = queue.pending_for_destination(
                account_id, tenant_id, install_id, FAMILY_TRACES, min_day=min_day, limit=cap
            )
            discard_ids: list[int] = []
            valid_traces: list[QueuedV2Row] = []
            if "trace_detail" not in scopes:
                discard_ids.extend(r.id for r in candidates)
            else:
                valid_traces, dropped = self._filter_authorized_rows(
                    candidates,
                    account_id=account_id,
                    tenant_id=tenant_id,
                    scope_store=scope_store,
                    live_policy_gen=live_gen,
                )
                discard_ids.extend(dropped)
            typed = OptionalConsent(host).managed(tenant_id)
            if (
                typed
                and enriched is not None
                and any("work_safety_v1" in r.body for r in valid_traces)
            ):
                # A fresh live read can veto but NEVER supply a generation. Drop
                # stale rows alone: stripping a witness would change their receipt.
                remote = witness(observed or {}, consent.get("namespace_epoch"))
                local = OptionalConsent(host).settings(tenant_id).authority
                keep = []
                for row in valid_traces:
                    evidence = row.body.get("work_safety_v1")
                    if evidence is not None and not (
                        remote and local and remote.matches(evidence) and local.matches(evidence)
                    ):
                        discard_ids.append(row.id)
                    else:
                        keep.append(row)
                valid_traces = keep
            if discard_ids:
                queue.delete_rows(discard_ids)
            if not valid_traces:
                return {"status": "empty"}

            prepared: dict[str, Any] = {
                "status": "ready",
                "rows": valid_traces,
                "namespace_epoch": consent.get("namespace_epoch"),
            }
            if enriched is None:
                return prepared
            live_safety_gen, live_proc_gen, clean_epoch = _live_safety_witnesses(
                self._config_dir,
                tenant_id,
                host=host,
                namespace_epoch=prepared["namespace_epoch"],
            )
            upload_traces = [
                (
                    body
                    if typed
                    else _reconcile_trace_work_safety(
                        body,
                        live_safety_gen=live_safety_gen,
                        live_proc_gen=live_proc_gen,
                        namespace_epoch=clean_epoch,
                    )
                )
                for body in (
                    (
                        ingest.strip_friction(ingest.trace_for_upload(r.body))
                        if strip_friction
                        else ingest.trace_for_upload(r.body)
                    )
                    for r in valid_traces
                )
            ]
            payload = ingest.build_trace_payload(
                tenant=tenant_id,
                install_id=install_id,
                collection_rev=int(consent["collection_rev"]),
                revocation_gen=int(consent["revocation_gen"]),
                namespace_epoch=prepared["namespace_epoch"],
                traces=upload_traces,
                ts=int(self._clock()),
                observability_enrichment=enriched,
            )
            prepared["envelope"] = ingest.sign_trace(key, payload)
            return prepared

    @staticmethod
    def _live_consent(host: GuardConsentHost, tenant_id: str) -> dict[str, Any] | None:
        for c in host.live_consents():
            if c["tenant"] == tenant_id:
                return c
        return None

    def _filter_authorized_rows(
        self,
        rows: Sequence[QueuedV2Row],
        *,
        account_id: str,
        tenant_id: str,
        scope_store: WorkScopeStore,
        live_policy_gen: int,
    ) -> tuple[list[QueuedV2Row], list[int]]:
        """Keep ONLY rows whose live team provenance, seal, privacy, and grammar still hold."""

        valid: list[QueuedV2Row] = []
        discard: list[int] = []
        team_ok_cache: dict[str, bool] = {}
        session_ok_cache: dict[str, bool] = {}
        for row in rows:
            if row.policy_gen != live_policy_gen:
                discard.append(row.id)
                continue
            ok_team = team_ok_cache.get(row.team_id)
            if ok_team is None:
                ok_team, _gen, _name = scope_store.is_team_eligible(
                    account_id,
                    tenant_id,
                    row.team_id,
                    expected_policy_gen=live_policy_gen,
                )
                team_ok_cache[row.team_id] = ok_team
            if not ok_team:
                discard.append(row.id)
                continue
            # Re-validate every stored JSON body against its closed grammar before signing
            # so a hand-edited SQLite row is retired alone without blocking valid rows.
            if row.family == FAMILY_TRACES:
                # A row queued by an earlier build may have enrichment this
                # build would no longer sign. Validate the still-usable core.
                if not ingest.validate_trace_record(
                    ingest.legacy_trace(ingest.trace_for_upload(row.body))
                ):
                    discard.append(row.id)
                    continue
            elif not ingest.validate_record(
                row.family,
                ingest.legacy_event(row.family, row.body),
            ):
                discard.append(row.id)
                continue
            ok_session = session_ok_cache.get(row.session_id)
            if ok_session is None:
                sdir = self._config_dir / "sessions" / row.session_id
                ok_privacy = _temp.guard_privacy_markers_absent(
                    self._config_dir, row.session_id, expected_session_dir=sdir
                )
                # Explicitly bound manual work sessions (.guard-work-scope.json)
                # MUST be valid and sealed via Finish before uploading — even a
                # corrupt or symlinked binding file fails closed (B-2) rather
                # than falling through to auto-bound mode. Seamless auto-bound
                # selected-team sessions (no binding file) upload per settled
                # turn without sealing (still strictly gated on privacy markers,
                # live team selection, unpaused state, and policy_gen above).
                if os.path.lexists(sdir / WORK_SCOPE_FILENAME):
                    explicit_binding = read_work_binding(self._config_dir, row.session_id)
                    ok_session = bool(
                        ok_privacy
                        and explicit_binding is not None
                        and is_session_sealed(self._config_dir, row.session_id)
                    )
                else:
                    ok_session = bool(ok_privacy)
                session_ok_cache[row.session_id] = ok_session
            if not ok_session:
                discard.append(row.id)
                continue
            valid.append(row)
        return valid, discard

    def _apply_send_result(
        self,
        *,
        result: ingest.IngestResult,
        rows: Sequence[QueuedV2Row],
        host: GuardConsentHost,
        queue: GuardV2Queue,
        account_id: str,
        tenant_id: str,
        namespace_epoch: int | None,
    ) -> None:
        row_ids = [r.id for r in rows]
        session_ids = sorted({r.session_id for r in rows})
        if result.kind == "accepted":
            with handoff_lock(self._config_dir):
                queue.mark_sent(row_ids)
                for sid in session_ids:
                    if queue.pending_count_for_session(sid) == 0:
                        with contextlib.suppress(OSError):
                            update_binding_state(
                                self._config_dir, sid, share_state=SHARE_STATE_SHARED
                            )
            return
        if result.kind == "drop":
            with handoff_lock(self._config_dir):
                queue.delete_rows(row_ids)
                for sid in session_ids:
                    if (
                        queue.pending_count_for_session(sid) == 0
                        and queue.sent_count_for_session(sid) == 0
                    ):
                        with contextlib.suppress(OSError):
                            update_binding_state(
                                self._config_dir,
                                sid,
                                share_state=SHARE_STATE_NOT_SHARED,
                                reason_code=result.code[:64],
                            )
            return
        if result.kind == "revoked":
            # Update consent.sqlite3 OUTSIDE handoff_lock to prevent AB-BA lock inversion (S-5).
            host.observe_console_revoke(tenant_id, namespace_epoch=namespace_epoch)
            with handoff_lock(self._config_dir):
                queue.purge_tenant(tenant_id)
                discard_buffers_for_org(self._config_dir, account_id, tenant_id)
            return
        if result.kind == "device_revoked":
            host.observe_device_revoked(namespace_epoch=namespace_epoch)
            with handoff_lock(self._config_dir):
                queue.purge()
                discard_all_buffers(self._config_dir)
            return
        if result.kind == "paused":
            with handoff_lock(self._config_dir):
                queue.purge_destination(account_id, tenant_id)
                discard_buffers_for_org(self._config_dir, account_id, tenant_id)
            return


# ---------------------------------------------------------------------------
# Non-blocking background uploader + seamless auto selected-team settlement
# ---------------------------------------------------------------------------


def trigger_background_v2_flush(
    config_dir: Path | str,
    account_id: str,
    tenant_id: str,
    install_id: str,
    *,
    transport_factory: Callable[[], tuple[Any, str | None] | None] | None = None,
    key_store: Any = None,
    clock: Callable[[], float] = time.time,
) -> bool:
    """Launch ONE deduplicated daemon thread to flush ``(account, tenant, install)``.

    Returns ``True`` if a thread was spawned, ``False`` if one is already in flight
    for that destination. Never raises and never blocks the user's turn.
    """

    root = Path(config_dir)
    flush_key = (str(root.resolve()), account_id, tenant_id, install_id)
    with _FLUSH_LOCK:
        if flush_key in _IN_FLIGHT_FLUSHES:
            return False
        _IN_FLIGHT_FLUSHES.add(flush_key)

    def _run() -> None:
        try:
            uploader = WorkV2Uploader(
                root,
                transport_factory=transport_factory,
                key_store=key_store,
                clock=clock,
            )
            uploader.flush_destination(account_id, tenant_id, install_id)
        except Exception:  # noqa: BLE001 -- background telemetry never raises
            logger.debug("guard background v2 flush failed", exc_info=True)
        finally:
            with _FLUSH_LOCK:
                _IN_FLIGHT_FLUSHES.discard(flush_key)

    thread = threading.Thread(target=_run, name="guard-v2-flush", daemon=True)
    thread.start()
    return True


def _decision_body(record: _dec.GuardDecisionRecord) -> dict[str, Any]:
    return {
        "record_id": record.record_id,
        "schema": record.schema,
        "day": record.day,
        "outcome": record.outcome,
        "rule_class": record.rule_class,
        "tool_class": record.tool_class,
    }


def _enrich_trace(
    raw_trace: Mapping[str, Any], clean_env: Mapping[str, Any]
) -> dict[str, Any] | None:
    enriched = dict(raw_trace)
    for k, v in clean_env.items():
        # Per-trace evidence blocks must never backfill onto earlier traces.
        if k in ("friction_v1", "work_safety_v1"):
            continue
        # A multi-call trace can deliberately omit an ambiguous route.
        # Manual Finish's active model must not label earlier calls.
        if k in ("provider", "model_id") and raw_trace.get("turn_count", 0) > 1:
            continue
        enriched.setdefault(k, v)
    if ingest.validate_trace_record(enriched):
        return enriched
    return dict(raw_trace) if ingest.validate_trace_record(raw_trace) else None


def _serialize_buffer_records(
    decisions: Sequence[_dec.GuardDecisionRecord],
    task_time: Sequence[_act.TaskTimeRecord],
    review_cycles: Sequence[_act.ReviewCycleRecord],
    traces: Sequence[Mapping[str, Any]],
    *,
    live_scopes: set[str] | frozenset[str],
    env_enrichment: Mapping[str, Any] | None = None,
    decision_contexts: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    decisions_payload: list[dict[str, Any]] = []
    tasks_payload: list[dict[str, Any]] = []
    reviews_payload: list[dict[str, Any]] = []
    traces_payload: list[dict[str, Any]] = []
    if FAMILY_DECISIONS in live_scopes:
        # Enrich every decision record with scrubbed optional attribution metadata,
        # preferring per-decision captured context over session-wide env_enrichment.
        base_meta = ingest.sanitize_decision_metadata(env_enrichment)
        for r in decisions:
            base_entry = _decision_body(r)
            merged_meta = dict(base_meta)
            if decision_contexts and r.record_id in decision_contexts:
                merged_meta.update(
                    ingest.sanitize_decision_metadata(decision_contexts[r.record_id])
                )
            enriched_entry = {**base_entry, **merged_meta}
            if ingest.validate_record(FAMILY_DECISIONS, enriched_entry):
                decisions_payload.append(enriched_entry)
            else:
                decisions_payload.append(base_entry)
    if FAMILY_TASK_TIME in live_scopes:
        tasks_payload = [r.wire() for r in task_time]
    if FAMILY_REVIEW_CYCLES in live_scopes:
        reviews_payload = [r.wire() for r in review_cycles]
    if "trace_detail" in live_scopes:
        clean_env = ingest.sanitize_trace_enrichment(env_enrichment) if env_enrichment else {}
        for raw_trace in traces:
            if (enriched := _enrich_trace(raw_trace, clean_env)) is not None:
                traces_payload.append(enriched)
    return decisions_payload, tasks_payload, reviews_payload, traces_payload


def settle_auto_work_turn(
    config_dir: Path | str,
    session_id: str,
    *,
    team_id: str | None = None,
    outcome: str = _act.TERMINAL_DONE,
    enrichment: Mapping[str, Any] | None = None,
    settled_normally: bool = True,
    day: str | None = None,
    clock: Callable[[], float] = time.time,
    background_flush: bool = True,
    transport_factory: Callable[[], tuple[Any, str | None] | None] | None = None,
    key_store: Any = None,
) -> int:
    """Settle one turn's Guard telemetry for either manual or automatic selected-team mode.

    * Explicit manual work sessions (``.guard-work-scope.json``): finalize the
      open trace with enriched metadata and keep records buffered until manual
      :func:`finish_work_session`. Returns ``0``.
    * Seamless automatic selected-team sessions: when ``settled_normally`` is
      True and the session is still eligible, unpaused, non-private, and
      non-temporary, promote this turn's scrubbed trace + decisions + task_time +
      review_cycles directly into :class:`GuardV2Queue` (pinned strictly to the
      single resolved destination) and trigger a non-blocking background flush.
      Returns the number of promoted records.
    """

    root = Path(config_dir)
    session_dir = root / "sessions" / session_id
    # Explicit manual work sessions keep their Finish-gated lifecycle untouched;
    # a corrupt or symlinked .guard-work-scope.json fails closed (B-2) and NEVER
    # falls through to auto-bound promotion.
    if os.path.lexists(session_dir / WORK_SCOPE_FILENAME):
        if read_work_binding(root, session_id) is not None:
            end_active_trace(
                outcome=outcome,
                config_dir=root,
                session_id=session_id,
                day=day,
                enrichment=enrichment,
                team_id=team_id,
            )
        else:
            discard_session_buffer(root, session_id)
        return 0

    if not settled_normally:
        buf = get_session_buffer(root, session_id)
        if buf is not None and buf.auto_bound:
            buf.clear()
        return 0

    effective_team = _resolve_effective_team(root, session_id, team_id)
    if not effective_team:
        discard_session_buffer(root, session_id)
        return 0

    # Fast pre-check before acquiring handoff_lock.
    if resolve_auto_work_destination(root, session_id, effective_team) is None:
        discard_session_buffer(root, session_id)
        return 0

    promoted = 0
    dest: AutoWorkDestination | None = None
    with handoff_lock(root):
        dest = resolve_auto_work_destination(root, session_id, effective_team)
        if dest is None:
            discard_session_buffer(root, session_id)
            return 0
        buf = get_session_buffer(root, session_id)
        if buf is None or not buf.auto_bound:
            return 0
        if (
            buf.account_id != dest.account_id
            or buf.tenant_id != dest.tenant_id
            or buf.team_id != dest.team_id
            or buf.policy_gen != dest.policy_gen
            or buf.install_id != dest.install_id
            or buf.consent_binding != dest.consent_binding
        ):
            discard_session_buffer(root, session_id)
            return 0

        env_diag = _diag.collect_environment_diagnostics(
            root,
            tenant_id=dest.tenant_id,
            team_id=dest.team_id,
        )
        merged_enrichment: dict[str, Any] = dict(env_diag)
        if dest.team_name:
            merged_enrichment.setdefault("team_label", dest.team_name)
        if enrichment:
            merged_enrichment.update(enrichment)
        if buf.current_trace() is not None:
            buf.end_trace(outcome=outcome, day=day, enrichment=merged_enrichment)

        try:
            buf.stage_auto_turn(dest, merged_enrichment)
            pending = buf._pending
            pending.expire(_v2_min_day(clock))
            if pending.traces:
                safety, processor, epoch = _live_safety_witnesses(
                    root,
                    dest.tenant_id,
                    namespace_epoch=dest.consent_binding[0] if dest.consent_binding else None,
                )
                # Narrow the retained copy itself BEFORE attempting the write. A
                # later grant cannot restore evidence removed on a failed attempt.
                for rid, trace in pending.traces.items():
                    pending.traces[rid] = _reconcile_trace_work_safety(
                        trace,
                        live_safety_gen=safety,
                        live_proc_gen=processor,
                        namespace_epoch=epoch,
                    )
            decisions, tasks, reviews, traces = _serialize_buffer_records(
                list(pending.decisions.values()),
                list(pending.task_time.values()),
                list(pending.review_cycles.values()),
                list(pending.traces.values()),
                live_scopes=dest.live_scopes,
                decision_contexts=pending.contexts,
            )
            result = GuardV2Queue(root, clock=clock).promote_with_result(
                account_id=dest.account_id,
                tenant_id=dest.tenant_id,
                install_id=dest.install_id,
                team_id=dest.team_id,
                policy_gen=dest.policy_gen,
                session_id=session_id,
                decisions=decisions,
                task_time=tasks,
                review_cycles=reviews,
                traces=traces,
            )
        except Exception:  # noqa: BLE001 -- no payloads or exception text in diagnostics
            # No acknowledgment on rollback or an uncertain commit. Only another
            # authorized settlement in this process can retry these exact IDs.
            buf.promotion_failures += 1
            return 0
        pending.discard(result.durable)
        if result.deferred:
            buf.promotion_failures += 1
        promoted = result.inserted

    if promoted > 0 and dest is not None:
        if background_flush:
            trigger_background_v2_flush(
                root,
                dest.account_id,
                dest.tenant_id,
                dest.install_id,
                transport_factory=transport_factory,
                key_store=key_store,
                clock=clock,
            )
        else:
            uploader = WorkV2Uploader(
                root,
                transport_factory=transport_factory,
                key_store=key_store,
                clock=clock,
            )
            uploader.flush_destination(dest.account_id, dest.tenant_id, dest.install_id)
    return promoted


# ---------------------------------------------------------------------------
# Finish work session (seal -> local check -> promote -> attempt upload)
# ---------------------------------------------------------------------------


def finish_work_session(
    config_dir: Path | str,
    session_id: str,
    *,
    messages: Sequence[Mapping[str, Any]] | None = None,
    has_uninspected_binary: bool = False,
    transport_factory: Callable[[], tuple[Any, str | None] | None] | None = None,
    key_store: Any = None,
    clock: Callable[[], float] = time.time,
    enable_loopback_llm: bool = True,
) -> dict[str, Any]:
    """Durably seal a work session, run the zero-egress checker, promote & upload if ``work_only``.

    Exact ordering:
    1. Seal ``.guard-sealed`` durably (one-way read-only) so no further turns
       can enter during or after checking.
    2. Recheck privacy markers (``.guard-private`` and ``temporary.json``).
    3. If unbound -> return unshared/private status (nothing checked or sent).
    4. Run two-stage zero-egress :func:`check_session`.
    5. Under :func:`handoff_lock`: recheck privacy, work-scope authority, and
       live Guard consent; promote typed records (filtered to live consent
       scopes, NEVER ``posture``) into :class:`GuardV2Queue`.
    6. Attempt immediate upload flush via :class:`WorkV2Uploader` (honestly
       reporting ``queued`` if offline/retrying or ``shared`` if accepted).
    """

    root = Path(config_dir)
    session_dir = root / "sessions" / session_id
    if not session_dir.is_dir():
        from .session_scope import SessionScopeError

        raise SessionScopeError("session_not_found", "Session does not exist.")

    # Refuse sealing while a turn is actively running in this process (S-9).
    if is_work_turn_running(root, session_id):
        from .session_scope import SessionScopeError

        raise SessionScopeError(
            "session_turn_in_progress",
            "Wait for the current turn to finish before finishing this work session.",
        )

    # Step 1: Check binding BEFORE sealing so unshared sessions are never sealed (MINOR-2).
    binding = read_work_binding(root, session_id)
    if binding is None:
        discard_session_buffer(root, session_id)
        return get_session_guard_status(root, session_id)

    # Step 2: Durable one-way seal FIRST for bound work sessions (S-2).
    if not seal_work_session(root, session_id):
        from .session_scope import SessionScopeError

        raise SessionScopeError("session_seal_failed", "Could not seal work session durably.")

    if not _temp.guard_privacy_markers_absent(root, session_id, expected_session_dir=session_dir):
        discard_session_buffer(root, session_id)
        GuardV2Queue(root, clock=clock).purge_session(session_id)
        status_now = get_session_guard_status(root, session_id)
        final_state = SHARE_STATE_PRIVATE if status_now["private"] else SHARE_STATE_NOT_SHARED
        with contextlib.suppress(OSError):
            update_binding_state(
                root, session_id, share_state=final_state, reason_code="privacy_marker_present"
            )
        return get_session_guard_status(root, session_id)

    # Already finalized -> idempotent finish (never re-check or overwrite an exclusion).
    if binding.share_state in (SHARE_STATE_SHARED, SHARE_STATE_PRIVATE, SHARE_STATE_NOT_SHARED):
        discard_session_buffer(root, session_id)
        return get_session_guard_status(root, session_id)
    if binding.share_state == SHARE_STATE_QUEUED:
        discard_session_buffer(root, session_id)
        uploader = WorkV2Uploader(
            root, transport_factory=transport_factory, key_store=key_store, clock=clock
        )
        uploader.flush_destination(binding.account_id, binding.tenant_id, binding.install_id)
        return get_session_guard_status(root, session_id)

    # Step 3: Mark checking and load bounded user-visible messages if caller didn't pass them.
    update_binding_state(root, session_id, share_state=SHARE_STATE_CHECKING)
    if messages is None:
        loaded_msgs, loaded_binary = load_bounded_session_messages(root, session_id)
        check_messages = loaded_msgs
        check_binary = has_uninspected_binary or loaded_binary
    else:
        check_messages = list(messages)
        check_binary = has_uninspected_binary

    # Step 4: Run zero-egress local content checker.
    verdict = check_session(
        root,
        session_id,
        messages=check_messages,
        has_uninspected_binary=check_binary,
        expected_binding=binding,
        enable_loopback_llm=enable_loopback_llm,
    )
    if verdict.verdict != VERDICT_WORK_ONLY:
        discard_session_buffer(root, session_id)
        GuardV2Queue(root, clock=clock).purge_session(session_id)
        update_binding_state(
            root, session_id, share_state=SHARE_STATE_NOT_SHARED, reason_code=verdict.reason_code
        )
        return get_session_guard_status(root, session_id)

    # Step 5: Promote under handoff_lock with fresh authority & privacy rechecks.
    promoted = 0
    with handoff_lock(root):
        if not _temp.guard_privacy_markers_absent(
            root, session_id, expected_session_dir=session_dir
        ):
            discard_session_buffer(root, session_id)
            GuardV2Queue(root, clock=clock).purge_session(session_id)
            update_binding_state(
                root,
                session_id,
                share_state=SHARE_STATE_NOT_SHARED,
                reason_code="privacy_marker_present",
            )
            return get_session_guard_status(root, session_id)

        store = WorkScopeStore(root, clock=clock)
        eligible, _gen, _tname = store.is_team_eligible(
            binding.account_id,
            binding.tenant_id,
            binding.team_id,
            expected_policy_gen=binding.policy_gen,
        )
        host = GuardConsentHost(root, transport=None, mirror=False, key_store=key_store)
        live = next((c for c in host.live_consents() if c["tenant"] == binding.tenant_id), None)
        if not eligible or live is None or host.namespace_reset_pending():
            discard_session_buffer(root, session_id)
            update_binding_state(
                root,
                session_id,
                share_state=SHARE_STATE_NOT_SHARED,
                reason_code="authority_changed",
            )
            return get_session_guard_status(root, session_id)

        buf = get_session_buffer(root, session_id)
        live_scopes = set(live["scopes"])
        decisions_payload: list[dict[str, Any]] = []
        tasks_payload: list[dict[str, Any]] = []
        reviews_payload: list[dict[str, Any]] = []
        traces_payload: list[dict[str, Any]] = []

        if buf is not None:
            env_diag = _diag.collect_environment_diagnostics(
                root,
                tenant_id=binding.tenant_id,
                team_id=binding.team_id,
            )
            finish_enrichment: dict[str, Any] = dict(env_diag)
            if binding.team_name:
                finish_enrichment.setdefault("team_label", binding.team_name)
            # Finalize any still-open trace on Finish. The buffer supplies its
            # turn-local decision counts; session totals must never backfill a trace.
            if buf.current_trace() is not None:
                buf.end_trace(outcome=_act.TERMINAL_DONE, enrichment=finish_enrichment)
            if "model_id" not in finish_enrichment:
                active_model = buf._active_context.get("model_id")
                if isinstance(active_model, str) and active_model.strip():
                    finish_enrichment["model_id"] = active_model.strip()
                else:
                    for tr_rec in reversed(buf.traces):
                        cand = tr_rec.get("model_id")
                        if isinstance(cand, str) and cand.strip():
                            finish_enrichment["model_id"] = cand.strip()
                            break
            decisions_payload, tasks_payload, reviews_payload, traces_payload = (
                _serialize_buffer_records(
                    buf.decisions,
                    buf.task_time,
                    buf.review_cycles,
                    buf.traces,
                    live_scopes=live_scopes,
                    env_enrichment=finish_enrichment,
                    decision_contexts=buf.snapshot_decision_contexts(),
                )
            )
            if traces_payload:
                live_safety_gen, live_proc_gen, clean_epoch = _live_safety_witnesses(
                    root, binding.tenant_id, host=host
                )
                traces_payload = [
                    _reconcile_trace_work_safety(
                        t,
                        live_safety_gen=live_safety_gen,
                        live_proc_gen=live_proc_gen,
                        namespace_epoch=clean_epoch,
                    )
                    for t in traces_payload
                ]
            discard_session_buffer(root, session_id)

        queue = GuardV2Queue(root, clock=clock)
        promoted = queue.promote(
            account_id=binding.account_id,
            tenant_id=binding.tenant_id,
            install_id=binding.install_id,
            team_id=binding.team_id,
            policy_gen=binding.policy_gen,
            session_id=session_id,
            decisions=decisions_payload,
            task_time=tasks_payload,
            review_cycles=reviews_payload,
            traces=traces_payload,
        )
        if promoted == 0 and queue.pending_count_for_session(session_id) == 0:
            update_binding_state(
                root, session_id, share_state=SHARE_STATE_NOT_SHARED, reason_code="no_records"
            )
            return get_session_guard_status(root, session_id)
        update_binding_state(root, session_id, share_state=SHARE_STATE_QUEUED, reason_code="")

    # Step 6: Attempt immediate upload flush (gracefully stays "queued" if offline/retryable).
    uploader = WorkV2Uploader(
        root, transport_factory=transport_factory, key_store=key_store, clock=clock
    )
    uploader.flush_destination(binding.account_id, binding.tenant_id, binding.install_id)
    return get_session_guard_status(root, session_id)


__all__ = [
    "ActiveTraceBuilder",
    "AutoWorkDestination",
    "V2FlushReport",
    "WorkSessionBuffer",
    "WorkSessionDecisionSink",
    "WorkSessionTaskSink",
    "WorkV2Uploader",
    "active_report_context",
    "active_work_session",
    "begin_active_trace",
    "clear_detached_work_context",
    "clear_session_team",
    "current_active_trace",
    "current_work_session",
    "discard_all_buffers",
    "discard_approval_trackers_for_org",
    "discard_buffers_for_org",
    "discard_buffers_for_team",
    "discard_session_buffer",
    "end_active_trace",
    "ensure_work_runtime_sinks",
    "enter_work_turn",
    "evaluate_active_trace_friction",
    "exit_work_turn",
    "finish_work_session",
    "get_session_buffer",
    "is_session_guard_eligible",
    "is_work_turn_running",
    "observe_ask_timeout",
    "observe_blocking_ask_pause",
    "observe_continue_in_scope_step",
    "observe_friction_self_report",
    "observe_queued_ask_call",
    "observe_settled_queued_ask",
    "observe_tool_milestone",
    "observe_tool_tier_approval",
    "on_session_team_changed",
    "record_attributed_review_cycle",
    "resolve_auto_work_destination",
    "resolve_session_report_context",
    "set_session_team",
    "set_turn_context",
    "settle_auto_work_turn",
    "trace_span",
    "trigger_background_v2_flush",
]
