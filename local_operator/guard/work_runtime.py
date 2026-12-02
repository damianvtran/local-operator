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
import errno
import hashlib
import json
import logging
import math
import os
import secrets
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from local_operator.session import temporary as _temp

from . import _trace_recorder as _tr
from . import activity as _act
from . import decisions as _dec
from . import ingest, install_key
from .consent import GuardConsentHost
from .local_checker import VERDICT_WORK_ONLY, check_session
from .session_scope import (
    SHARE_STATE_CHECKING,
    SHARE_STATE_NOT_SHARED,
    SHARE_STATE_PRIVATE,
    SHARE_STATE_QUEUED,
    SHARE_STATE_SHARED,
    WORK_SCOPE_FILENAME,
    WorkSessionBinding,
    _session_dir,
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
from .work_scope import WorkScopeStore, handoff_lock

logger = logging.getLogger(__name__)

_MAX_BUFFER_DECISIONS: Final = 1024
_MAX_BUFFER_TASKS: Final = 256
_MAX_BUFFER_REVIEWS: Final = 64
_MAX_BUFFER_TRACES: Final = 64

#: Host-local durable sidecar holding a bound work session's zero-content
#: buffered records across CLI/TUI/desktop process restarts. Wiped cleanly on
#: Finish, Keep private, Pause, Stop, or team/agent detach.
WORK_BUFFER_FILENAME: Final = ".guard-buffer.json"
WORK_BUFFER_VERSION: Final = 1
_MAX_BUFFER_FILE_BYTES: Final = 1_048_576  # 1 MiB safety cap

_TRACE_META_STR_LIMITS: Final[dict[str, int]] = {
    "provider": 64,
    "model_id": 128,
    "effort": 32,
    "team_label": 128,
    "client_version": 32,
}
_TRACE_META_INT_FIELDS: Final[tuple[str, ...]] = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "turn_count",
    "tool_call_count",
    "guardrail_allows",
    "guardrail_asks",
    "guardrail_blocks",
)

_OPEN_REVIEW_STATES: Final = frozenset({"open", "draft"})

# ContextVars binding the active async/thread execution context to ONE session.
_ACTIVE_SESSION: contextvars.ContextVar[tuple[Path, str] | None] = contextvars.ContextVar(
    "guard_active_work_session", default=None
)

# Process-local refcount of sessions currently executing a live turn pipeline (S-9).
_RUNNING_TURNS_LOCK = threading.Lock()
_RUNNING_TURNS: dict[tuple[str, str], int] = {}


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
        else:
            _RUNNING_TURNS[key] = cur - 1


def is_work_turn_running(config_dir: Path | str, session_id: str) -> bool:
    """Return ``True`` while a turn pipeline is actively running for ``session_id``."""

    key = _buffer_key(config_dir, session_id)
    with _RUNNING_TURNS_LOCK:
        return _RUNNING_TURNS.get(key, 0) > 0


@contextlib.contextmanager
def active_work_session(config_dir: Path | str, session_id: str) -> Iterator[None]:
    """Scope guardrail decisions, settled tasks, traces, and review cycles to ``session_id``."""

    token = _ACTIVE_SESSION.set((Path(config_dir), session_id))
    try:
        yield
    finally:
        _ACTIVE_SESSION.reset(token)


# ---------------------------------------------------------------------------
# Active monotonic trace builder (wired to _trace_recorder.py)
# ---------------------------------------------------------------------------


def _sanitize_trace_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract only bounded zero-content structured telemetry fields for ``guard_trace_v2``."""

    if not isinstance(metadata, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key, limit in _TRACE_META_STR_LIMITS.items():
        val = metadata.get(key)
        if isinstance(val, str):
            cleaned = "".join(ch for ch in val if ord(ch) >= 0x20 and ord(ch) != 0x7F).strip()
            if cleaned:
                out[key] = cleaned[:limit]
    for key in _TRACE_META_INT_FIELDS:
        val = metadata.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            out[key] = val
    cost = metadata.get("estimated_usd_cost")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        fval = float(cost)
        if math.isfinite(fval) and fval >= 0.0:
            out["estimated_usd_cost"] = round(fval, 6)
    return out


class ActiveTraceBuilder:
    """Collects real ``time.monotonic_ns()`` spans for one task/turn inside a work session."""

    def __init__(self, *, workflow_class: str = _act.WORKFLOW_GENERAL) -> None:
        self.workflow_class = (
            workflow_class if workflow_class in _act.WORKFLOW_CLASSES else _act.WORKFLOW_OTHER
        )
        self._clock = _tr._LocalMonotonic()
        self._origin_ns = time.monotonic_ns()
        self._spans: list[_tr._MeasuredSpan] = []
        self._corrupted = False
        self._guardrail_allows = 0
        self._guardrail_asks = 0
        self._guardrail_blocks = 0

    def record_decision(self, outcome: str) -> None:
        """Track zero-content guardrail outcome counters for the active trace."""

        if outcome in (_dec.OUTCOME_ALLOW, _dec.OUTCOME_PASS):
            self._guardrail_allows += 1
        elif outcome == _dec.OUTCOME_WARN:
            self._guardrail_asks += 1
        elif outcome == _dec.OUTCOME_BLOCK:
            self._guardrail_blocks += 1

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
        if kind == _tr._SpanKind.APPROVAL_WAIT:
            self._guardrail_asks += 1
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
        if kind == _tr._SpanKind.APPROVAL_WAIT:
            self._guardrail_asks += 1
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
        metadata: Mapping[str, Any] | None = None,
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
            "trace_id": uuid.uuid4().hex,
            "day": day or _dt.datetime.now(_dt.UTC).date().isoformat(),
            "workflow_class": self.workflow_class,
            "outcome": outcome,
            "spans": spans,
        }
        clean_meta = _sanitize_trace_metadata(metadata)
        if clean_meta:
            record.update(clean_meta)
        has_guardrail_activity = (
            self._guardrail_allows > 0 or self._guardrail_asks > 0 or self._guardrail_blocks > 0
        )
        if metadata is not None or has_guardrail_activity:
            record.setdefault("guardrail_allows", self._guardrail_allows)
            record.setdefault("guardrail_asks", self._guardrail_asks)
            record.setdefault("guardrail_blocks", self._guardrail_blocks)
        return record if ingest.validate_trace_record(record) else None


# ---------------------------------------------------------------------------
# Durable per-session work buffer (.guard-buffer.json, NO raw content)
# ---------------------------------------------------------------------------


def _atomic_write_buffer(
    config_dir: Path | str, session_id: str, payload: Mapping[str, Any]
) -> None:
    """Persist ``sessions/<session_id>/.guard-buffer.json`` atomically (mode 0600, mtime kept)."""

    root = Path(config_dir)
    session_dir = _session_dir(root, session_id)
    if session_dir is None or not session_dir.is_dir():
        return
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    with contextlib.ExitStack() as opened:
        opened_root = _temp._open_guard_root(opened, root, session_id, session_dir)
        if nofollow and opened_root is None:
            return
        previous_mtime: float | None = None
        if opened_root is not None:
            dir_fd, chain = opened_root
            with contextlib.suppress(OSError):
                previous_mtime = os.fstat(dir_fd).st_mtime
        else:
            dir_fd, chain = -1, None
            with contextlib.suppress(OSError):
                previous_mtime = session_dir.stat().st_mtime
        encoded = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(encoded) > _MAX_BUFFER_FILE_BYTES:
            return
        fd, tmp_path = tempfile.mkstemp(dir=session_dir, prefix=".guard-buffer-", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_path, 0o600)
            if chain is not None and not _temp._guard_root_still_bound(chain):
                raise OSError(errno.ELOOP, "session directory changed during buffer write")
            os.replace(tmp_path, session_dir / WORK_BUFFER_FILENAME)
            if dir_fd >= 0:
                os.fsync(dir_fd)
            if previous_mtime is not None:
                with contextlib.suppress(OSError):
                    os.utime(session_dir, (previous_mtime, previous_mtime))
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise


def _read_buffer_raw(config_dir: Path | str, session_id: str) -> dict[str, Any] | None:
    """Read ``sessions/<session_id>/.guard-buffer.json`` safely via ``dir_fd`` + ``O_NOFOLLOW``."""

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None:
        return None
    if not os.path.lexists(directory / WORK_BUFFER_FILENAME):
        return None
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    geteuid = getattr(os, "geteuid", None)
    try:
        with contextlib.ExitStack() as opened:
            opened_root = _temp._open_guard_root(opened, root, session_id, directory)
            if opened_root is not None:
                dir_fd, chain = opened_root
                file_fd = os.open(WORK_BUFFER_FILENAME, os.O_RDONLY | nofollow, dir_fd=dir_fd)
                opened.callback(os.close, file_fd)
                info = os.fstat(file_fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BUFFER_FILE_BYTES:
                    return None
                if geteuid is not None and info.st_uid != geteuid():
                    return None
                raw_bytes = os.read(file_fd, _MAX_BUFFER_FILE_BYTES + 1)
                if len(raw_bytes) > _MAX_BUFFER_FILE_BYTES or not _temp._guard_root_still_bound(
                    chain
                ):
                    return None
                data = json.loads(raw_bytes.decode("utf-8", errors="strict"))
            elif nofollow:
                return None
            else:
                path = directory / WORK_BUFFER_FILENAME
                info = os.lstat(path)
                if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BUFFER_FILE_BYTES:
                    return None
                data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _unlink_buffer(config_dir: Path | str, session_id: str) -> bool:
    """Remove ``sessions/<session_id>/.guard-buffer.json`` safely without shifting dir mtime."""

    root = Path(config_dir)
    session_dir = _session_dir(root, session_id)
    if session_dir is None or not session_dir.is_dir():
        return False
    if not os.path.lexists(session_dir / WORK_BUFFER_FILENAME):
        return False
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        with contextlib.ExitStack() as opened:
            opened_root = _temp._open_guard_root(opened, root, session_id, session_dir)
            if nofollow and opened_root is None:
                return False
            previous_mtime: float | None = None
            if opened_root is not None:
                dir_fd, chain = opened_root
                with contextlib.suppress(OSError):
                    previous_mtime = os.fstat(dir_fd).st_mtime
                if not _temp._guard_root_still_bound(chain):
                    return False
                target: str | Path = WORK_BUFFER_FILENAME
                unlink_kwargs: dict[str, Any] = {"dir_fd": dir_fd}
            else:
                with contextlib.suppress(OSError):
                    previous_mtime = session_dir.stat().st_mtime
                target = session_dir / WORK_BUFFER_FILENAME
                unlink_kwargs = {}
            os.unlink(target, **unlink_kwargs)
            if previous_mtime is not None:
                with contextlib.suppress(OSError):
                    os.utime(session_dir, (previous_mtime, previous_mtime))
            return True
    except OSError:
        return False


def _serialize_buffer(buf: WorkSessionBuffer) -> dict[str, Any]:
    return {
        "version": WORK_BUFFER_VERSION,
        "account_id": buf.account_id,
        "install_id": buf.install_id,
        "tenant_id": buf.tenant_id,
        "team_id": buf.team_id,
        "policy_gen": buf.policy_gen,
        "decisions": [
            {
                "record_id": r.record_id,
                "schema": r.schema,
                "day": r.day,
                "outcome": r.outcome,
                "rule_class": r.rule_class,
                "tool_class": r.tool_class,
            }
            for r in buf.decisions[:_MAX_BUFFER_DECISIONS]
        ],
        "task_time": [r.wire() for r in buf.task_time[:_MAX_BUFFER_TASKS]],
        "review_cycles": [r.wire() for r in buf.review_cycles[:_MAX_BUFFER_REVIEWS]],
        "traces": [dict(t) for t in buf.traces[:_MAX_BUFFER_TRACES]],
        "review_salt": buf._review_salt,
        "review_seen": dict(buf._review_seen),
    }


def _deserialize_buffer(
    config_dir: Path,
    session_id: str,
    data: Mapping[str, Any],
    *,
    expected_binding: WorkSessionBinding | None = None,
) -> WorkSessionBuffer | None:
    if data.get("version") != WORK_BUFFER_VERSION:
        return None
    account_id = data.get("account_id")
    install_id = data.get("install_id")
    tenant_id = data.get("tenant_id")
    team_id = data.get("team_id")
    policy_gen = data.get("policy_gen")
    if (
        not isinstance(account_id, str)
        or not isinstance(install_id, str)
        or not isinstance(tenant_id, str)
        or not isinstance(team_id, str)
        or not isinstance(policy_gen, int)
        or isinstance(policy_gen, bool)
        or not account_id
        or not install_id
        or not tenant_id
        or not team_id
    ):
        return None
    if expected_binding is not None:
        if (
            account_id != expected_binding.account_id
            or install_id != expected_binding.install_id
            or tenant_id != expected_binding.tenant_id
            or team_id != expected_binding.scope_key
            or policy_gen != expected_binding.policy_gen
        ):
            return None

    decisions: list[_dec.GuardDecisionRecord] = []
    raw_decisions = data.get("decisions")
    if isinstance(raw_decisions, list):
        for item in raw_decisions[:_MAX_BUFFER_DECISIONS]:
            if not isinstance(item, Mapping):
                continue
            try:
                decisions.append(
                    _dec.GuardDecisionRecord(
                        outcome=str(item.get("outcome") or ""),
                        rule_class=str(item.get("rule_class") or ""),
                        tool_class=str(item.get("tool_class") or ""),
                        day=str(item.get("day") or ""),
                        record_id=str(item.get("record_id") or ""),
                        schema=str(item.get("schema") or _dec.DECISION_SCHEMA),
                    )
                )
            except ValueError:
                continue

    task_time: list[_act.TaskTimeRecord] = []
    raw_tasks = data.get("task_time")
    if isinstance(raw_tasks, list):
        for item in raw_tasks[:_MAX_BUFFER_TASKS]:
            if not isinstance(item, Mapping):
                continue
            raw_band = item.get("active_duration_band")
            try:
                task_time.append(
                    _act.TaskTimeRecord(
                        workflow_class=str(item.get("workflow_class") or ""),
                        terminal_state=str(item.get("terminal_state") or ""),
                        active_duration_band=str(raw_band) if raw_band is not None else None,
                        day=str(item.get("day") or ""),
                        record_id=str(item.get("record_id") or ""),
                        schema=str(item.get("schema") or _act.TASK_SCHEMA),
                    )
                )
            except ValueError:
                continue

    review_cycles: list[_act.ReviewCycleRecord] = []
    raw_reviews = data.get("review_cycles")
    if isinstance(raw_reviews, list):
        for item in raw_reviews[:_MAX_BUFFER_REVIEWS]:
            if not isinstance(item, Mapping):
                continue
            try:
                review_cycles.append(
                    _act.ReviewCycleRecord(
                        terminal_outcome=str(item.get("terminal_outcome") or ""),
                        rounds_band=str(item.get("rounds_band") or ""),
                        day=str(item.get("day") or ""),
                        record_id=str(item.get("record_id") or ""),
                        source=str(item.get("source") or _act.REVIEW_SOURCE_HARNESS),
                        schema=str(item.get("schema") or _act.REVIEW_SCHEMA),
                    )
                )
            except ValueError:
                continue

    traces: list[dict[str, Any]] = []
    raw_traces = data.get("traces")
    if isinstance(raw_traces, list):
        for item in raw_traces[:_MAX_BUFFER_TRACES]:
            if isinstance(item, Mapping) and ingest.validate_trace_record(item):
                traces.append(dict(item))

    review_salt = data.get("review_salt")
    if not isinstance(review_salt, str) or not review_salt:
        review_salt = secrets.token_hex(16)
    raw_seen = data.get("review_seen")
    review_seen: dict[str, str] = {}
    if isinstance(raw_seen, Mapping):
        for k, v in list(raw_seen.items())[:256]:
            if isinstance(k, str) and isinstance(v, str):
                review_seen[k] = v

    return WorkSessionBuffer(
        config_dir=config_dir,
        session_id=session_id,
        account_id=account_id,
        install_id=install_id,
        tenant_id=tenant_id,
        team_id=team_id,
        policy_gen=policy_gen,
        decisions=decisions,
        task_time=task_time,
        review_cycles=review_cycles,
        traces=traces,
        _review_salt=review_salt,
        _review_seen=review_seen,
    )


def _hydrate_buffer_from_disk(
    config_dir: Path,
    session_id: str,
    *,
    expected_binding: WorkSessionBinding | None = None,
) -> WorkSessionBuffer | None:
    raw = _read_buffer_raw(config_dir, session_id)
    if raw is None:
        return None
    buf = _deserialize_buffer(config_dir, session_id, raw, expected_binding=expected_binding)
    if buf is None:
        # Stale/mismatched/corrupt buffer sidecar — retire cleanly.
        _unlink_buffer(config_dir, session_id)
    return buf


@dataclass
class WorkSessionBuffer:
    """Typed zero-content record buffer pinned to ONE bound work session.

    Persisted atomically to ``sessions/<session_id>/.guard-buffer.json`` (mode
    ``0600``) whenever records are appended so multi-process CLI/TUI/desktop
    work sessions survive restarts, and wiped on Finish, Keep private, Pause,
    or Purge.
    """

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
    _review_salt: str = field(default_factory=lambda: secrets.token_hex(16))
    _review_seen: dict[str, str] = field(default_factory=dict)
    _active_trace: ActiveTraceBuilder | None = None

    def _persist(self) -> None:
        try:
            _atomic_write_buffer(self.config_dir, self.session_id, _serialize_buffer(self))
        except OSError:
            pass

    def clear(self) -> None:
        self.decisions.clear()
        self.task_time.clear()
        self.review_cycles.clear()
        self.traces.clear()
        self._review_seen.clear()
        self._active_trace = None

    def add_decision(self, record: _dec.GuardDecisionRecord) -> bool:
        if self._active_trace is not None:
            self._active_trace.record_decision(record.outcome)
        if len(self.decisions) >= _MAX_BUFFER_DECISIONS:
            return False
        self.decisions.append(record)
        self._persist()
        return True

    def add_task_time(self, record: _act.TaskTimeRecord) -> bool:
        if len(self.task_time) >= _MAX_BUFFER_TASKS:
            return False
        self.task_time.append(record)
        self._persist()
        return True

    def add_review_cycle(self, record: _act.ReviewCycleRecord) -> bool:
        if len(self.review_cycles) >= _MAX_BUFFER_REVIEWS:
            return False
        self.review_cycles.append(record)
        self._persist()
        return True

    def add_trace(self, trace: Mapping[str, Any]) -> bool:
        if len(self.traces) >= _MAX_BUFFER_TRACES:
            return False
        if not ingest.validate_trace_record(trace):
            return False
        self.traces.append(dict(trace))
        self._persist()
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
            self._persist()
            return None
        if prior != "tracking" or state not in _act.REVIEW_OUTCOMES:
            return None
        rounds = _act.agent_rounds(entry)
        if not rounds:
            self._review_seen[hashed] = "incomplete"
            self._persist()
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
        self._active_trace = ActiveTraceBuilder(workflow_class=workflow_class)
        return self._active_trace

    def current_trace(self) -> ActiveTraceBuilder | None:
        return self._active_trace

    def end_trace(
        self,
        *,
        outcome: str = _act.TERMINAL_DONE,
        day: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        builder = self._active_trace
        self._active_trace = None
        if builder is None:
            return None
        trace = builder.finalize(outcome=outcome, day=day, metadata=metadata)
        if trace is not None:
            self.add_trace(trace)
        return trace


_BUFFERS_LOCK = threading.RLock()
_BUFFERS: dict[tuple[str, str], WorkSessionBuffer] = {}


def _buffer_key(config_dir: Path | str, session_id: str) -> tuple[str, str]:
    return (str(Path(config_dir).resolve()), session_id)


def _live_buffer_for(config_dir: Path | str, session_id: str) -> WorkSessionBuffer | None:
    """Return (creating or hydrating if bound) an eligible buffer, else discard & return ``None``.

    Rechecks privacy markers (``.guard-private`` and ``temporary.json``),
    sealed state, and live work-scope policy on capture so any veto stops
    buffering immediately and discards prior buffered candidates (in-memory
    and on-disk ``.guard-buffer.json``).
    """

    root = Path(config_dir)
    key = _buffer_key(root, session_id)
    session_dir = root / "sessions" / session_id
    # Fast-path O(1) bailout for non-Team and unshared sessions (MAJOR-7):
    # avoid opening SQLite stores or scanning TeamRegistry when no buffer and
    # no work-scope binding file exist. Uses ``lexists`` so symlink attacks
    # still proceed to the fail-closed verifier below.
    with _BUFFERS_LOCK:
        has_existing_buf = key in _BUFFERS
    if (
        not has_existing_buf
        and not os.path.lexists(session_dir / WORK_SCOPE_FILENAME)
        and not os.path.lexists(session_dir / WORK_BUFFER_FILENAME)
    ):
        return None
    if not session_dir.is_dir():
        discard_session_buffer(root, session_id)
        return None
    if is_session_sealed(root, session_id):
        return None
    if not _temp.guard_privacy_markers_absent(root, session_id, expected_session_dir=session_dir):
        discard_session_buffer(root, session_id)
        return None

    binding = read_work_binding(root, session_id)
    if binding is None:
        discard_session_buffer(root, session_id)
        return None

    store = WorkScopeStore(root)
    eligible, _gen, _name = store.is_scope_key_eligible(
        binding.account_id,
        binding.tenant_id,
        binding.scope_key,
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

    scope_key = binding.scope_key
    with _BUFFERS_LOCK:
        buf = _BUFFERS.get(key)
        if buf is not None:
            if (
                buf.account_id != binding.account_id
                or buf.tenant_id != binding.tenant_id
                or buf.team_id != scope_key
                or buf.policy_gen != binding.policy_gen
                or buf.install_id != binding.install_id
            ):
                buf.clear()
                _BUFFERS.pop(key, None)
                _unlink_buffer(root, session_id)
                buf = None
        if buf is None:
            hydrated = _hydrate_buffer_from_disk(root, session_id, expected_binding=binding)
            if hydrated is not None:
                buf = hydrated
            else:
                buf = WorkSessionBuffer(
                    config_dir=root,
                    session_id=session_id,
                    account_id=binding.account_id,
                    install_id=binding.install_id,
                    tenant_id=binding.tenant_id,
                    team_id=scope_key,
                    policy_gen=binding.policy_gen,
                )
            _BUFFERS[key] = buf
        return buf


def get_session_buffer(config_dir: Path | str, session_id: str) -> WorkSessionBuffer | None:
    """Inspect an existing buffer (in-memory or durable ``.guard-buffer.json``)."""

    root = Path(config_dir)
    key = _buffer_key(root, session_id)
    with _BUFFERS_LOCK:
        buf = _BUFFERS.get(key)
        if buf is not None:
            return buf
    binding = read_work_binding(root, session_id)
    hydrated = _hydrate_buffer_from_disk(root, session_id, expected_binding=binding)
    if hydrated is None:
        return None
    with _BUFFERS_LOCK:
        return _BUFFERS.setdefault(key, hydrated)


def discard_session_buffer(config_dir: Path | str, session_id: str) -> None:
    root = Path(config_dir)
    with _BUFFERS_LOCK:
        buf = _BUFFERS.pop(_buffer_key(root, session_id), None)
        if buf is not None:
            buf.clear()
    _unlink_buffer(root, session_id)


def _iter_session_ids_with_buffer(config_dir: Path) -> list[str]:
    sessions_root = config_dir / "sessions"
    if not sessions_root.is_dir():
        return []
    out: list[str] = []
    try:
        with os.scandir(sessions_root) as it:
            for entry in it:
                if not entry.is_dir(follow_symlinks=False):
                    continue
                if os.path.lexists(os.path.join(entry.path, WORK_BUFFER_FILENAME)):
                    out.append(entry.name)
    except OSError:
        return out
    return out


def discard_buffers_for_org(config_dir: Path | str, account_id: str, tenant_id: str) -> int:
    root = Path(config_dir)
    root_key = str(root.resolve())
    removed = 0
    seen_sids: set[str] = set()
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
            seen_sids.add(k[1])
            removed += 1
    for sid in seen_sids:
        _unlink_buffer(root, sid)
    for sid in _iter_session_ids_with_buffer(root):
        if sid in seen_sids:
            continue
        raw = _read_buffer_raw(root, sid)
        if raw is None:
            continue
        if raw.get("tenant_id") == tenant_id and (
            not account_id or raw.get("account_id") == account_id
        ):
            if _unlink_buffer(root, sid):
                removed += 1
    return removed


def discard_buffers_for_team(
    config_dir: Path | str, account_id: str, tenant_id: str, team_id: str
) -> int:
    root = Path(config_dir)
    root_key = str(root.resolve())
    removed = 0
    seen_sids: set[str] = set()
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
            seen_sids.add(k[1])
            removed += 1
    for sid in seen_sids:
        _unlink_buffer(root, sid)
    for sid in _iter_session_ids_with_buffer(root):
        if sid in seen_sids:
            continue
        raw = _read_buffer_raw(root, sid)
        if raw is None:
            continue
        if (
            raw.get("tenant_id") == tenant_id
            and raw.get("team_id") == team_id
            and (not account_id or raw.get("account_id") == account_id)
        ):
            if _unlink_buffer(root, sid):
                removed += 1
    return removed


def discard_all_buffers(config_dir: Path | str | None = None) -> int:
    root = Path(config_dir) if config_dir is not None else None
    root_key = str(root.resolve()) if root is not None else None
    removed = 0
    seen_sids: set[str] = set()
    with _BUFFERS_LOCK:
        targets = [k for k in _BUFFERS if root_key is None or k[0] == root_key]
        for k in targets:
            buf = _BUFFERS.pop(k)
            buf.clear()
            seen_sids.add(k[1])
            removed += 1
    if root is not None:
        for sid in seen_sids:
            _unlink_buffer(root, sid)
        for sid in _iter_session_ids_with_buffer(root):
            if sid in seen_sids:
                continue
            if _unlink_buffer(root, sid):
                removed += 1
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
) -> ActiveTraceBuilder | None:
    """Start monotonic span capture for the active bound work session, or return ``None``."""

    if config_dir is None or session_id is None:
        active = current_work_session()
        if active is None:
            return None
        config_dir, session_id = active
    buf = _live_buffer_for(config_dir, session_id)
    if buf is None:
        return None
    return buf.begin_trace(workflow_class=workflow_class)


def current_active_trace() -> ActiveTraceBuilder | None:
    """Return the in-flight trace builder for the active bound work session, if any."""

    active = current_work_session()
    if active is None:
        return None
    with _BUFFERS_LOCK:
        buf = _BUFFERS.get(_buffer_key(active[0], active[1]))
    return buf.current_trace() if buf is not None else None


def end_active_trace(
    *,
    outcome: str = _act.TERMINAL_DONE,
    config_dir: Path | str | None = None,
    session_id: str | None = None,
    day: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Finalize monotonic spans for the active bound work session via ``_trace_recorder``."""

    if config_dir is None or session_id is None:
        active = current_work_session()
        if active is None:
            return None
        config_dir, session_id = active
    buf = _live_buffer_for(config_dir, session_id)
    if buf is None:
        return None
    return buf.end_trace(outcome=outcome, day=day, metadata=metadata)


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

        transport = self._resolve_transport()
        if transport is None:
            report.skipped = "signed_out"
            return report
        client, bearer_account = transport
        # Fail closed when live bearer account identity is missing or differs (S-3 / MAJOR-3).
        if not bearer_account or bearer_account != account_id:
            report.skipped = "account_mismatch"
            return report

        today = _dt.datetime.fromtimestamp(self._clock(), _dt.UTC).date()
        min_day = (today - _dt.timedelta(days=V2_TTL_DAYS)).isoformat()

        # 1. Event families batches (`POST /v1/guard/ingest`, guard_batch_v2, NO posture).
        event_ceiling: int | None = None
        event_resigns_left = 1
        any_work_found = False
        for _ in range(16):
            prep = self._prepare_event_chunk(
                host=host,
                queue=queue,
                account_id=account_id,
                tenant_id=tenant_id,
                install_id=install_id,
                min_day=min_day,
                ceiling=event_ceiling,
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
            envelope: dict[str, Any] = prep["envelope"]
            namespace_epoch: int | None = prep["namespace_epoch"]

            # HTTP send runs strictly OUTSIDE handoff_lock (S-5 / MINOR-4).
            res = ingest.send(client, envelope)
            if res.kind == "resign":
                if event_resigns_left > 0:
                    event_resigns_left -= 1
                    continue
                res = ingest.IngestResult("retry", res.code)
            event_resigns_left = 1
            report.results.append(res.kind)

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
            if res.kind in ("revoked", "device_revoked", "paused"):
                return report
            break

        # 2. Trace detail batches (`POST /v1/guard/traces`, guard_trace_v2).
        trace_ceiling: int | None = None
        trace_resigns_left = 1
        for _ in range(16):
            prep = self._prepare_trace_chunk(
                host=host,
                queue=queue,
                account_id=account_id,
                tenant_id=tenant_id,
                install_id=install_id,
                min_day=min_day,
                ceiling=trace_ceiling,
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
            envelope = prep["envelope"]
            namespace_epoch = prep["namespace_epoch"]

            # HTTP send runs strictly OUTSIDE handoff_lock (S-5 / MINOR-4).
            tres = ingest.send_traces(client, envelope)
            if tres.kind == "resign":
                if trace_resigns_left > 0:
                    trace_resigns_left -= 1
                    continue
                tres = ingest.IngestResult("retry", tres.code)
            trace_resigns_left = 1
            report.results.append(tres.kind)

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

            families = {fam: [r.body for r in rows] for fam, rows in chunk.items()}
            all_rows = [r for rows in chunk.values() for r in rows]
            namespace_epoch = consent.get("namespace_epoch")
            payload = ingest.build_payload(
                tenant=tenant_id,
                install_id=install_id,
                collection_rev=int(consent["collection_rev"]),
                revocation_gen=int(consent["revocation_gen"]),
                namespace_epoch=namespace_epoch,
                families=families,
                ts=int(self._clock()),
            )
            envelope = ingest.sign(key, payload)
            return {
                "status": "ready",
                "chunk": chunk,
                "all_rows": all_rows,
                "envelope": envelope,
                "namespace_epoch": namespace_epoch,
            }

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
            if discard_ids:
                queue.delete_rows(discard_ids)
            if not valid_traces:
                return {"status": "empty"}

            namespace_epoch = consent.get("namespace_epoch")
            payload = ingest.build_trace_payload(
                tenant=tenant_id,
                install_id=install_id,
                collection_rev=int(consent["collection_rev"]),
                revocation_gen=int(consent["revocation_gen"]),
                namespace_epoch=namespace_epoch,
                traces=[r.body for r in valid_traces],
                ts=int(self._clock()),
            )
            envelope = ingest.sign_trace(key, payload)
            return {
                "status": "ready",
                "rows": valid_traces,
                "envelope": envelope,
                "namespace_epoch": namespace_epoch,
            }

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
                ok_team, _gen, _name = scope_store.is_scope_key_eligible(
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
                if not ingest.validate_trace_record(row.body):
                    discard.append(row.id)
                    continue
            elif not ingest.validate_record(row.family, row.body):
                discard.append(row.id)
                continue
            ok_session = session_ok_cache.get(row.session_id)
            if ok_session is None:
                sdir = self._config_dir / "sessions" / row.session_id
                ok_privacy = _temp.guard_privacy_markers_absent(
                    self._config_dir, row.session_id, expected_session_dir=sdir
                )
                ok_sealed = is_session_sealed(self._config_dir, row.session_id)
                ok_session = bool(ok_privacy and ok_sealed)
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
        eligible, _gen, _tname = store.is_scope_key_eligible(
            binding.account_id,
            binding.tenant_id,
            binding.scope_key,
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
            # Finalize any still-open trace on Finish.
            if buf.current_trace() is not None:
                buf.end_trace(outcome=_act.TERMINAL_DONE)
            if FAMILY_DECISIONS in live_scopes:
                decisions_payload = [
                    {
                        "record_id": r.record_id,
                        "schema": r.schema,
                        "day": r.day,
                        "outcome": r.outcome,
                        "rule_class": r.rule_class,
                        "tool_class": r.tool_class,
                    }
                    for r in buf.decisions
                ]
            if FAMILY_TASK_TIME in live_scopes:
                tasks_payload = [r.wire() for r in buf.task_time]
            if FAMILY_REVIEW_CYCLES in live_scopes:
                reviews_payload = [r.wire() for r in buf.review_cycles]
            if "trace_detail" in live_scopes:
                traces_payload = [dict(t) for t in buf.traces]
            discard_session_buffer(root, session_id)

        queue = GuardV2Queue(root, clock=clock)
        promoted = queue.promote(
            account_id=binding.account_id,
            tenant_id=binding.tenant_id,
            install_id=binding.install_id,
            team_id=binding.scope_key,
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
    "WORK_BUFFER_FILENAME",
    "ActiveTraceBuilder",
    "V2FlushReport",
    "WorkSessionBuffer",
    "WorkSessionDecisionSink",
    "WorkSessionTaskSink",
    "WorkV2Uploader",
    "active_work_session",
    "begin_active_trace",
    "current_active_trace",
    "current_work_session",
    "discard_all_buffers",
    "discard_buffers_for_org",
    "discard_buffers_for_team",
    "discard_session_buffer",
    "end_active_trace",
    "ensure_work_runtime_sinks",
    "enter_work_turn",
    "exit_work_turn",
    "finish_work_session",
    "get_session_buffer",
    "is_work_turn_running",
    "record_attributed_review_cycle",
    "trace_span",
]
