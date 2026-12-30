"""Durable answer intents: take the operator's answer at once, apply it in the background.

WHY THIS EXISTS. ``POST /v1/desktop/sessions/{id}/answers`` used to apply the answer
inside the HTTP request: it acquired the pool door, attached, and waited up to 17 s
(``DESKTOP_ANSWER_BUDGET_S``) for the owner runtime's acknowledgement. The runtime
serves control ops on the OWNER'S session loop, so a turn in a long synchronous step
starved that hop and the request ran out of budget: durable interaction rows over the
last 24 h showed n=15 with p90 32.5 s and 4 of 15 answers answering 503 after
8.3 / 9.6 / 31.5 / 37.2 s, the answer never applied.

THE SHAPE (the durable-intent pattern desktop settings changes already use,
``server/utils/settings_intents.py``):

* The answer is an INTENT: one record appended to the session's ordered queue in
  ``<config_dir>/answer-intents/<id>.json`` (fsynced before the route answers; a
  directory of its own, NEVER under ``sessions/<id>/`` — an answer can be addressed
  to a deleted or unknown conversation, and creating that directory would make a
  gone session look present to every ``is_dir()`` reader: the orphan-ask arms,
  the session list, deletion detection). The POST
  returns the acceptance at once — 202 ``AnswerReceipt(state="pending", ...)`` — or,
  when the owner answers inside a small grace window (``ANSWER_GRACE_S`` in the
  route), the exact 200 receipt / refusal it always returned, so the fast path and
  every synchronous caller stay byte-for-byte.
* :class:`AnswerApplier` — one per server process, on ``app.state.answer_applier`` —
  drains each session's queue IN ORDER (one worker per session, FIFO by ``seq``;
  a batch is one intent whose items apply in order) through the same route apply
  function the HTTP route used. A retryable failure (``runtime_busy`` ack timeout,
  owner loop busy, an unreachable or retiring runtime, a 5xx) backs off on
  :data:`RETRY_SCHEDULE_S` and retries until the session's deadline
  (:data:`DEFAULT_BUDGET_S` from acceptance), so an owner loop busy for tens of
  seconds still gets the answer.
* IDEMPOTENT. Every intent carries a fingerprint of its whole body: the same POST
  twice (a client retry after a dropped response) returns the existing intent and
  never applies the answer twice. A runtime that already settled the gate under a
  timed-out attempt is read the way the facade reads it (``_settled_gate_receipt``):
  a gate that vanished after a ``runtime_busy`` attempt is recorded applied.
* TERMINAL FAILURES ARE RECORDED. A refusal a retry cannot change (session sealed,
  gate/ask gone, epoch mismatch, operator authority required, unknown session) is
  stored on the intent (``state="failed"``, ``error={code, text}``) and published as
  an ``answer_intent`` feed frame; ``GET /v1/desktop/answer-intents`` is the bounded
  status read. The file is the authority, so a daemon restart resumes the queue
  (``resume()`` in ``lifespan``) the way settings intents do.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Protocol

from local_operator.server.utils.executors import ServerExecutors, run_interactive

logger = logging.getLogger(__name__)

SCHEMA = 1
#: ``<config_dir>/answer-intents/<session_id>.json`` — beside, never inside, the
#: session directories (see the module docstring).
INTENTS_DIRNAME = "answer-intents"
INTENT_SUFFIX = ".json"

#: Session ids the store will name a queue file for. The pool's own door owns the
#: real shape of an id; this only keeps a path traversal out of the store (the
#: settings store narrows to hex ids, but the answers routes have always accepted
#: whatever id the pool accepted, and the tests use short ids like ``s1``).
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def valid_session_key(session_id: str) -> bool:
    """Whether the store can name a queue file for ``session_id`` (route guard)."""
    return bool(_SESSION_ID_RE.fullmatch(session_id))


#: Attempt delays after a retryable failure: immediate, then the settings
#: applier's measured ladder (a busy refusal hints 2 s, a parked switch landed
#: after 31.3 s), then every ``RETRY_TAIL_S``. One attempt of ``answer_gate``
#: already spends up to its own 15 s acknowledgement envelope, so six attempts
#: plus the tail cover an owner loop blocked for minutes.
RETRY_SCHEDULE_S: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 8.0, 15.0)
RETRY_TAIL_S = 30.0
#: Wall budget from ACCEPTANCE: ~3x the worst observed owner silence.
DEFAULT_BUDGET_S = 600.0
#: Test/QA-only override of the budget (seconds).
BUDGET_ENV = "LOP_ANSWER_INTENT_BUDGET_S"

#: How long an idle session worker waits for a wake before it exits (a fresh
#: submit starts a new one): a session with nothing pending holds no task.
IDLE_WAIT_S = 1.0

#: Terminal intents retained per session: the dedupe window for a client retry
#: plus the bounded status read. Pending/applying intents are never pruned.
MAX_RETAINED = 128

ACTIVE_STATES = frozenset({"pending", "applying"})
TERMINAL_STATES = frozenset({"applied", "failed"})

Kind = Literal["answer", "batch"]
Publisher = Callable[[str, dict[str, Any]], None]


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def budget_seconds() -> float:
    raw = os.environ.get(BUDGET_ENV)
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_BUDGET_S


def fingerprint(kind: str, body: Mapping[str, Any]) -> str:
    """The retry identity of an answer: the same body twice is the same intent."""
    canonical = json.dumps({"kind": kind, "body": body}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def target_of(body: Mapping[str, Any]) -> dict[str, Any]:
    """The non-secret correlators a client joins an ``answer_intent`` frame on.

    NEVER the body: an answer body can carry secret values and image bytes.
    """
    target: dict[str, Any] = {}
    for key in ("request_id", "ask_id"):
        value = body.get(key)
        if isinstance(value, str) and value:
            target[key] = value
    request_ids = body.get("request_ids")
    if isinstance(request_ids, list) and request_ids:
        target["request_ids"] = [str(item) for item in request_ids][:100]
    epoch = body.get("epoch")
    if isinstance(epoch, str) and epoch:
        target["epoch"] = epoch
    return target


def public_intent(intent: Mapping[str, Any]) -> dict[str, Any]:
    """The intent as clients see it: no body (secrets/images), no fingerprint."""
    return {
        key: intent.get(key)
        for key in (
            "id",
            "seq",
            "kind",
            "target",
            "state",
            "attempts",
            "created_at",
            "updated_at",
            "error",
            "result",
        )
    }


class AnswerIntentStore:
    """``answer-intents/<id>.json``: the durable ordered answer queue.

    tmp + fsync + ``os.replace`` in the SAME directory (the settings store's
    pattern), so a process killed mid-write leaves either the old file or the
    new one. A file that cannot be parsed reads as empty: an unreadable queue
    costs a lost pending answer, never a broken route.
    """

    def __init__(self, config_dir: Path) -> None:
        self.config_dir = Path(config_dir)
        self.root = self.config_dir / INTENTS_DIRNAME
        # One lock for every session: each operation is a small read-modify-write
        # of one file, and a shared lock cannot deadlock across sessions.
        self._lock = threading.RLock()

    def path(self, session_id: str) -> Path:
        if not valid_session_key(session_id):
            raise ValueError(f"invalid session id {session_id!r}")
        return self.root / f"{session_id}{INTENT_SUFFIX}"

    @staticmethod
    def _normalize(payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
            return {"schema": SCHEMA, "seq": 0, "intents": []}
        intents = payload.get("intents")
        return {
            "schema": SCHEMA,
            "seq": int(payload.get("seq") or 0),
            "intents": (
                [item for item in intents if isinstance(item, dict)]
                if isinstance(intents, list)
                else []
            ),
        }

    def load(self, session_id: str) -> dict[str, Any]:
        target = self.path(session_id)
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"schema": SCHEMA, "seq": 0, "intents": []}
        return self._normalize(payload)

    def save(self, session_id: str, document: Mapping[str, Any], *, durable: bool = True) -> None:
        target = self.path(session_id)
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        data = json.dumps(document, sort_keys=True, indent=1).encode("utf-8")
        fd, tmp = tempfile.mkstemp(prefix=".answer-intent.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                if durable:
                    os.fsync(handle.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, target)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    @staticmethod
    def _prune(doc: dict[str, Any]) -> None:
        terminal = [item for item in doc["intents"] if item.get("state") in TERMINAL_STATES]
        overflow = len(terminal) - MAX_RETAINED
        if overflow > 0:
            dropped = {item.get("id") for item in terminal[:overflow]}
            doc["intents"] = [item for item in doc["intents"] if item.get("id") not in dropped]

    def submit(
        self,
        session_id: str,
        kind: str,
        body: Mapping[str, Any],
        *,
        budget: float | None = None,
        now: float | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Record an answer; returns ``(created, intent)``.

        Dedupe: an existing ACTIVE or APPLIED intent with the SAME fingerprint
        (the identical body a retry re-sends) answers ``(False, existing)`` and
        is never applied again. A different body for the same gate or ask is its
        own intent - the runtime's single-winner settle decides the conflict, as
        it does for two synchronous presses.

        A FAILED intent is NOT a dedupe hit: its refusal was reported to the
        caller, and the same press again is a NEW attempt - a 422
        ``still_pending`` card left open, or a budget spent on a busy owner,
        must stay answerable rather than replay the refusal forever. A failed
        attempt applied nothing, so a new one cannot apply twice.
        """
        stamp = time.time() if now is None else now
        ident = fingerprint(kind, body)
        with self._lock:
            doc = self.load(session_id)
            for existing in doc["intents"]:
                if existing.get("fingerprint") != ident:
                    continue
                if existing.get("state") in ("pending", "applying", "applied"):
                    return False, existing
            doc["seq"] += 1
            intent: dict[str, Any] = {
                "id": uuid.uuid4().hex,
                "seq": doc["seq"],
                "kind": kind,
                "body": dict(body),
                "fingerprint": ident,
                "target": target_of(body),
                "state": "pending",
                "attempts": 0,
                # A prior attempt that ended in a lost acknowledgement may have
                # landed: see ``classify_http_refusal``.
                "may_have_landed": False,
                "progress": [],
                "created_at": _iso(stamp),
                "updated_at": _iso(stamp),
                "deadline_at": stamp + (budget if budget is not None else budget_seconds()),
                "error": None,
                "detail": None,
                "result": None,
            }
            doc["intents"].append(intent)
            self._prune(doc)
            self.save(session_id, doc)
            return True, intent

    def get(self, session_id: str, intent_id: str) -> dict[str, Any] | None:
        for intent in self.load(session_id)["intents"]:
            if intent.get("id") == intent_id:
                return intent
        return None

    def list(self, session_id: str) -> list[dict[str, Any]]:
        return sorted(self.load(session_id)["intents"], key=lambda i: int(i.get("seq") or 0))

    def head(self, session_id: str) -> dict[str, Any] | None:
        """The lowest-``seq`` active intent: answers apply in acceptance order."""
        for intent in self.list(session_id):
            if intent.get("state") in ACTIVE_STATES:
                return intent
        return None

    def mark(
        self, session_id: str, intent_id: str, *, durable: bool = True, **fields: Any
    ) -> dict[str, Any] | None:
        """Update one intent; ``durable=False`` skips the fsync for in-flight bookkeeping.

        The ACCEPTANCE write in :meth:`submit` and every terminal write are
        fsynced. ``applying`` / ``pending`` retry bookkeeping is not: a crash
        between them is recovered by :meth:`recover`, which re-queues ``applying``
        as possibly-landed, so the fsync would buy latency on the grace path for
        no durability.
        """
        with self._lock:
            doc = self.load(session_id)
            updated = None
            for intent in doc["intents"]:
                if intent.get("id") == intent_id:
                    intent.update(fields)
                    intent["updated_at"] = _iso(time.time())
                    updated = intent
                    break
            if updated is None:
                return None
            self._prune(doc)
            self.save(session_id, doc, durable=durable)
            return updated

    def recover(self, session_id: str) -> None:
        """An attempt in flight when the process died may have landed: re-queue it."""
        with self._lock:
            doc = self.load(session_id)
            changed = False
            for intent in doc["intents"]:
                if intent.get("state") == "applying":
                    intent["state"] = "pending"
                    intent["may_have_landed"] = True
                    intent["updated_at"] = _iso(time.time())
                    changed = True
            if changed:
                self.save(session_id, doc)

    def sessions_with_intents(self) -> list[str]:
        found: list[str] = []
        try:
            entries = list(self.root.iterdir())
        except OSError:
            return found
        for entry in entries:
            if not entry.is_file() or not entry.name.endswith(INTENT_SUFFIX):
                continue
            session_id = entry.name[: -len(INTENT_SUFFIX)]
            if _SESSION_ID_RE.fullmatch(session_id):
                found.append(session_id)
        return found

    def active_sessions(self) -> list[str]:
        found: list[str] = []
        for session_id in self.sessions_with_intents():
            try:
                if any(
                    item.get("state") in ACTIVE_STATES for item in self.load(session_id)["intents"]
                ):
                    found.append(session_id)
            except ValueError:
                continue
        return found


@dataclass(frozen=True)
class ApplyOutcome:
    """One background attempt's classified result.

    ``status``:
      * ``applied`` — the owner acknowledged and the answer is in (``result`` is
        the exact payload the synchronous route returned for it).
      * ``retry`` — transient (owner loop busy / ack timeout / unreachable /
        retiring / a 5xx): back off and try again inside the budget.
      * ``terminal`` — refused for a reason a retry cannot change; ``http_status``
        and ``detail`` replay the route's own HTTPException to the caller.
    """

    status: Literal["applied", "retry", "terminal"]
    code: str = ""
    message: str = ""
    result: Any = None
    http_status: int | None = None
    detail: Any = None
    may_have_landed: bool = False
    #: Batch progress carried across a retry: the request ids an earlier attempt
    #: of this intent already had acknowledged. The applier stores it on the
    #: intent so the next attempt skips them instead of re-answering a gate it
    #: already settled.
    progress: list[str] | None = None


class AnswerDriver(Protocol):
    """What the applier needs from the apply side; faked in unit tests."""

    async def apply(self, session_id: str, intent: Mapping[str, Any]) -> ApplyOutcome: ...


@dataclass
class _SessionState:
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None


class AnswerApplier:
    """Applies every session's accepted answers in the background, in order.

    ONE PER PROCESS (``app.state.answer_applier``). Per session a single worker
    drains the queue FIFO: an answer for the same gate/ask, and the items of a
    batch, therefore apply in the order the operator sent them.
    """

    def __init__(
        self,
        config_dir: Path,
        driver: AnswerDriver,
        *,
        executors: ServerExecutors | None = None,
        publish: Publisher | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[Any]] | None = None,
        budget: float | None = None,
        retry_schedule: tuple[float, ...] | None = None,
        retry_tail_s: float | None = None,
        update_stopping: Callable[[], bool] | None = None,
    ) -> None:
        self.store = AnswerIntentStore(config_dir)
        self._executors = executors
        self.driver = driver
        self._publish = publish
        self.clock = clock
        self._sleep = sleep
        self._budget = budget
        self._schedule = tuple(retry_schedule) if retry_schedule is not None else RETRY_SCHEDULE_S
        self._tail = RETRY_TAIL_S if retry_tail_s is None else retry_tail_s
        self._update_stopping = update_stopping
        self._sessions: dict[str, _SessionState] = {}
        self._events: dict[tuple[str, str], asyncio.Event] = {}

    @property
    def budget(self) -> float:
        return self._budget if self._budget is not None else budget_seconds()

    def _stopping(self) -> bool:
        return bool(self._update_stopping and self._update_stopping())

    async def _call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return await run_interactive(self._executors, fn, *args, **kwargs)

    def _state(self, session_id: str) -> _SessionState:
        state = self._sessions.get(session_id)
        if state is None:
            state = self._sessions[session_id] = _SessionState()
        return state

    # -- public API (routes / feed) ------------------------------------------

    async def submit(
        self, session_id: str, kind: str, body: Mapping[str, Any]
    ) -> tuple[bool, dict[str, Any]]:
        """Persist an intent and wake its session's worker; never waits on an owner."""
        created, intent = await self._call(
            self.store.submit, session_id, kind, dict(body), budget=self.budget
        )
        if created:
            self._event(session_id, str(intent["id"]))
            self._ensure_worker(session_id)
        return created, intent

    async def wait_settled(
        self, session_id: str, intent_id: str, timeout: float
    ) -> dict[str, Any] | None:
        """Wait up to ``timeout`` for ``intent_id`` to reach a terminal state."""
        intent = await self._call(self.store.get, session_id, intent_id)
        if intent is None:
            return None
        if intent.get("state") in TERMINAL_STATES:
            return intent
        event = self._event(session_id, intent_id)
        # Re-read AFTER obtaining the event: a worker that settled in between
        # popped (and set) that event, and the first read was before the pop.
        intent = await self._call(self.store.get, session_id, intent_id)
        if intent is not None and intent.get("state") in TERMINAL_STATES:
            return intent
        try:
            await asyncio.wait_for(event.wait(), timeout)
        except (asyncio.TimeoutError, TimeoutError):
            return None
        return await self._call(self.store.get, session_id, intent_id)

    async def snapshot(self, session_id: str | None) -> dict[str, list[dict[str, Any]]]:
        """The public (body-less) intents per session: the bounded status read."""
        if session_id is not None:
            return await self._snapshot_one(session_id)
        out: dict[str, list[dict[str, Any]]] = {}
        for sid in await self._call(self.store.sessions_with_intents):
            rows = await self._snapshot_one(sid)
            out.update(rows)
        return out

    async def _snapshot_one(self, session_id: str) -> dict[str, list[dict[str, Any]]]:
        try:
            intents = await self._call(self.store.list, session_id)
        except ValueError:
            return {}
        if not intents:
            return {}
        return {session_id: [public_intent(item) for item in intents]}

    async def resume(self) -> int:
        """Re-arm every queue left active by a previous process (boot hook)."""
        sessions = await self._call(self.store.active_sessions)
        for session_id in sessions:
            await self._call(self.store.recover, session_id)
            self._ensure_worker(session_id)
        return len(sessions)

    async def close(self) -> None:
        tasks = [state.task for state in self._sessions.values() if state.task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._sessions.clear()
        self._events.clear()

    # -- the worker ----------------------------------------------------------

    def _event(self, session_id: str, intent_id: str) -> asyncio.Event:
        key = (session_id, intent_id)
        event = self._events.get(key)
        if event is None:
            event = self._events[key] = asyncio.Event()
        return event

    def _ensure_worker(self, session_id: str) -> None:
        state = self._state(session_id)
        if state.task is None or state.task.done():
            state.task = asyncio.create_task(
                self._run(session_id), name=f"answer-intent:{session_id}"
            )
        state.wake.set()

    async def _run(self, session_id: str) -> None:
        state = self._state(session_id)
        try:
            while not self._stopping():
                state.wake.clear()
                head = await self._call(self.store.head, session_id)
                if head is None:
                    # IDLE EXIT: a session with nothing to apply does not keep a
                    # task alive for the process lifetime. One short wait catches
                    # a submit that is about to wake us; after it, the queue is
                    # re-read before leaving (a submit that found this task alive
                    # only set the wake, so the read closes that window) and a
                    # fresh submit starts a new worker.
                    with contextlib.suppress(asyncio.TimeoutError, TimeoutError):
                        await asyncio.wait_for(state.wake.wait(), timeout=IDLE_WAIT_S)
                    if state.wake.is_set():
                        continue
                    if await self._call(self.store.head, session_id) is not None:
                        continue
                    return
                await self._apply_one(session_id, head)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — a worker crash must not kill the server loop
            logger.warning("answer-intent worker for %s stopped", session_id, exc_info=True)
        finally:
            state.task = None

    async def _apply_one(self, session_id: str, intent: dict[str, Any]) -> None:
        intent_id = str(intent["id"])
        attempts = int(intent.get("attempts") or 0)
        deadline = float(intent.get("deadline_at") or (time.time() + self.budget))
        while not self._stopping():
            marked = await self._call(
                self.store.mark,
                session_id,
                intent_id,
                durable=False,
                state="applying",
                attempts=attempts + 1,
            )
            if marked is None:
                return
            attempts += 1
            try:
                outcome = await self.driver.apply(session_id, marked)
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 — the driver classifies; safety net
                outcome = ApplyOutcome("retry", "runtime_unreachable", str(error))
            if outcome.status == "applied":
                final = await self._call(
                    self.store.mark,
                    session_id,
                    intent_id,
                    state="applied",
                    result=outcome.result,
                    error=None,
                    detail=None,
                )
                self._finish(session_id, intent_id, final)
                return
            error_row = {
                "code": outcome.code
                or ("refused" if outcome.status == "terminal" else "runtime_unreachable"),
                "text": outcome.message,
                "status": outcome.http_status,
                "retryable": outcome.status == "retry",
            }
            detail_row = (
                {"http_status": outcome.http_status, "detail": outcome.detail}
                if outcome.http_status is not None
                else None
            )
            progress_fields = {"progress": outcome.progress} if outcome.progress is not None else {}
            if outcome.status == "terminal":
                final = await self._call(
                    self.store.mark,
                    session_id,
                    intent_id,
                    state="failed",
                    error=error_row,
                    detail=detail_row,
                    result=None,
                    **progress_fields,
                )
                self._finish(session_id, intent_id, final)
                return
            fields: dict[str, Any] = {"state": "pending", "error": error_row, **progress_fields}
            if outcome.may_have_landed or marked.get("may_have_landed"):
                fields["may_have_landed"] = True
            await self._call(self.store.mark, session_id, intent_id, durable=False, **fields)
            remaining = deadline - time.time()
            if remaining <= 0:
                # Budget spent: surface the last retryable refusal honestly.
                final = await self._call(
                    self.store.mark,
                    session_id,
                    intent_id,
                    state="failed",
                    error={**error_row, "retryable": False},
                    detail=detail_row,
                    **progress_fields,
                )
                self._finish(session_id, intent_id, final)
                return
            pause = min(self._delay(attempts), remaining)
            if pause > 0:
                if self._sleep is not None:
                    await self._sleep(pause)
                else:
                    await asyncio.sleep(pause)

    def _delay(self, attempts: int) -> float:
        """Seconds to wait after the ``attempts``-th failed attempt."""
        if not self._schedule:
            return self._tail
        index = attempts - 1
        if index < len(self._schedule):
            return self._schedule[index]
        return self._tail

    def _finish(self, session_id: str, intent_id: str, final: dict[str, Any] | None) -> None:
        if final is not None and self._publish is not None:
            try:
                self._publish(session_id, public_intent(final))
            except Exception:  # noqa: BLE001 — a feed miss costs staleness, never the answer
                logger.warning("answer-intent publish failed for %s", session_id, exc_info=True)
        event = self._events.pop((session_id, intent_id), None)
        if event is not None:
            event.set()


# -- classification ----------------------------------------------------------


def _detail_code_text(detail: Any) -> tuple[str, str]:
    if isinstance(detail, Mapping):
        code = str(detail.get("code") or "")
        text = str(detail.get("text") or detail.get("message") or detail.get("error") or "")
        return code, text
    return "", str(detail or "")


def _is_gate_intent(intent: Mapping[str, Any]) -> bool:
    body = intent.get("body")
    if intent.get("kind") != "answer" or not isinstance(body, Mapping):
        return False
    request_id = str(body.get("request_id") or "")
    return bool(request_id) and not body.get("ask_id") and not request_id.startswith("prv_")


def _settled_gate_detail(body: Mapping[str, Any]) -> str:
    """The facade's own vocabulary (``_settled_gate_receipt``) for a gate that settled."""
    if body.get("approved") is not None:
        return "approved" if body.get("approved") else "denied"
    return "answered"


def _is_ask_intent(intent: Mapping[str, Any]) -> bool:
    """A QUEUED-ask intent (``ask_id``): answer, decline, revise or dismiss."""
    body = intent.get("body")
    return intent.get("kind") == "answer" and isinstance(body, Mapping) and bool(body.get("ask_id"))


def _ask_intent_kind(body: Mapping[str, Any]) -> str:
    if body.get("dismiss") is True:
        return "dismiss"
    if body.get("decline") is True:
        return "decline"
    if body.get("revise") is True:
        return "revise"
    return "answer"


def _ask_settled_sentences() -> dict[str, frozenset[str]]:
    """The ask's own refusal words per intent kind, DERIVED from ``asks.render``.

    Those sentences are the frozen contract every surface shows, so the matcher
    asks the renderer for them rather than spelling copies here: a wording move
    in ``asks/render.py`` moves this with it.
    """
    from local_operator.asks import render, store

    return {
        # A desktop answer is recorded ``by="desktop"``; an older log may carry
        # no surface, which renders as the unattributed sentence.
        "answer": frozenset(
            {
                render.refusal_copy(
                    {"status": store.STATUS_ANSWERED, "answered_by": {"surface": "desktop"}}
                ),
                render.refusal_copy({"status": store.STATUS_ANSWERED}),
            }
        ),
        "revise": frozenset({render.REVISED_ALREADY_DELIVERED}),
        "decline": frozenset({render.refusal_copy({"status": store.STATUS_DECLINED})}),
        "dismiss": frozenset({render.refusal_copy({"status": store.STATUS_DISMISSED})}),
    }


def _settled_ask_result(kind: str) -> dict[str, Any]:
    """The receipt for an ask whose answer landed on a possibly-landed attempt.

    The route's own vocabulary and consent rule: answer/revise can never claim
    consent from a retry (no proof was presented, fail closed: False); a decline
    or a dismissal is never consent (None).
    """
    detail = {
        "answer": "answered",
        "revise": "revised",
        "decline": "declined",
        "dismiss": "dismissed",
    }[kind]
    return {"detail": detail, "consent_bearing": None if kind in {"decline", "dismiss"} else False}


def classify_http_refusal(exc: Any, intent: Mapping[str, Any]) -> ApplyOutcome:
    """Map the apply route's HTTPException onto retry vs terminal.

    5xx is transient (``runtime_busy`` = owner alive, the acknowledgement timed
    out — the send may have landed; ``runtime_unreachable``, ``daemon_retiring``,
    a store hiccup) and is retried inside the budget. Everything below 500 is a
    refusal a retry cannot change: sealed session, epoch mismatch, gate/ask gone,
    operator authority required, unknown session.

    ONE AMBIGUITY, resolved the way the facade resolves it: a GATE intent whose
    earlier attempt ended in a lost acknowledgement (``may_have_landed``) and
    whose gate is now gone was settled by that attempt (``_settled_gate_receipt``
    in ``session/attached.py``), so it is recorded applied rather than failed.

    THE SAME REASONING FOR A QUEUED ASK (``ask_id``): the ask log's refusal is a
    sentence whose state names who won. An intent whose earlier attempt may have
    landed, refused with the state THAT intent's own answer produces (an answer
    refused "already answered" by this desktop or unattributed; a decline refused
    "you already declined this."; a dismissal refused "you already dismissed
    this."; a revision refused "already delivered") landed its answer and lost
    the acknowledgement — recorded applied. Any other state (expired, withdrawn,
    answered by a different surface, dismissed/declined by someone else) stays
    the honest terminal refusal.
    """
    from local_operator.i18n.keys import wire_errors_desktop as _wd
    from local_operator.server.routes.desktop_sessions import RUNTIME_BUSY

    status = int(exc.status_code)
    code, text = _detail_code_text(exc.detail)
    if status >= 500:
        return ApplyOutcome(
            "retry",
            code or "runtime_unreachable",
            text,
            http_status=status,
            detail=exc.detail,
            may_have_landed=code == RUNTIME_BUSY,
        )
    if (
        status == 409
        and code == _wd.question_no_longer_pending().code
        and bool(intent.get("may_have_landed"))
        and _is_gate_intent(intent)
    ):
        body = intent.get("body") or {}
        # The same receipt shape the gate branch returns (``consent_bearing``
        # rides along as None there too, and the old response model filled it).
        return ApplyOutcome(
            "applied",
            result={"detail": _settled_gate_detail(body), "consent_bearing": None},
        )
    if status == 409 and bool(intent.get("may_have_landed")) and _is_ask_intent(intent):
        kind = _ask_intent_kind(intent.get("body") or {})
        if text.strip() in _ask_settled_sentences()[kind]:
            return ApplyOutcome("applied", result=_settled_ask_result(kind))
    return ApplyOutcome("terminal", code or "refused", text, http_status=status, detail=exc.detail)


def classify_apply_exception(error: BaseException, intent: Mapping[str, Any]) -> ApplyOutcome:
    """Map what escaped the route (anything ``errors()`` did not convert)."""
    del intent
    from local_operator.session.attached import RuntimeUnresponsiveError
    from local_operator.session.errors import RuntimeRetiring

    message = str(error)
    if isinstance(error, RuntimeRetiring):
        return ApplyOutcome("retry", "runtime_retiring", message)
    if isinstance(error, RuntimeUnresponsiveError):
        return ApplyOutcome("retry", "runtime_busy", message, may_have_landed=True)
    if isinstance(error, ConnectionError) and getattr(error, "owner_alive", False):
        return ApplyOutcome("retry", "runtime_busy", message, may_have_landed=True)
    if isinstance(error, (ConnectionError, TimeoutError, OSError)):
        return ApplyOutcome("retry", "runtime_unreachable", message)
    if isinstance(error, ValueError):
        return ApplyOutcome("terminal", "refused", message)
    return ApplyOutcome("retry", "runtime_unreachable", message)


def _shim(app: Any, session_id: str) -> Any:
    """A request-shaped shim for the apply path running off the HTTP request.

    Carries only what the apply function's helpers read: the app (``host()``,
    ``store_root()``, ``errors()``), and the route identity the store-failure
    log line names.
    """
    return SimpleNamespace(
        app=app,
        method="POST",
        url=SimpleNamespace(path=f"/v1/desktop/sessions/{session_id}/answers"),
        path_params={"session_id": session_id},
        headers={},
        state=SimpleNamespace(),
    )


class BridgeAnswerDriver:
    """Applies one intent through the desktop answers route's own logic."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def apply(self, session_id: str, intent: Mapping[str, Any]) -> ApplyOutcome:
        from fastapi import HTTPException

        from local_operator.server.routes import desktop_sessions as ds

        request = _shim(self.app, session_id)
        body = intent.get("body") or {}
        kind = str(intent.get("kind") or "answer")
        progress: list[str] | None = None
        try:
            if kind == "batch":
                batch = ds.AnswerBatch.model_validate(body)
                # A retry resumes from the items an earlier attempt already had
                # acknowledged (stored on the intent): they are not re-answered.
                progress = list(intent.get("progress") or [])
                result = await ds.apply_answer_batch(session_id, batch, request, progress=progress)
            else:
                validated = ds.Answer.model_validate(body)
                result = await ds.apply_answer_anywhere(session_id, validated, request)
        except HTTPException as exc:
            outcome = classify_http_refusal(exc, intent)
            if progress is not None and outcome.status == "retry":
                outcome = ApplyOutcome(
                    "retry",
                    outcome.code,
                    outcome.message,
                    http_status=outcome.http_status,
                    detail=outcome.detail,
                    may_have_landed=outcome.may_have_landed,
                    progress=progress,
                )
            return outcome
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 — classified, never dropped
            return classify_apply_exception(error, intent)
        return ApplyOutcome("applied", result=result)
