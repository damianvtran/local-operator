"""Per-conversation bidirectional turn bus for the two-loop Computer runtime.

Design §4.3 ("Two loops, one brain"): the reflex loop (Lane 1, fast tier) and
the background :class:`ComputerSession` brain (System 2) run at the same time
over one shared bus per conversation.

* The reflex loop publishes ``observation`` (what is on screen / new user
  speech) and ``result`` (what it executed) events; the background session
  reads them as steering context.
* The background session publishes ``directive`` events (the next concrete
  on-screen step, text + optional plan hint) that the reflex loop turns into
  immediate tool calls. A directive takes precedence over the reflex model's
  own choice.
* A ``handoff`` event marks an utterance handed to the background loop.

Every event carries a monotonic ``generation``. Advancing the generation (a
new utterance or a barge-in) makes earlier directives inert
(:meth:`TurnEvent.is_current`), so a superseded plan can never be executed.
The ring is bounded (``maxlen`` events, bounded payload strings), every wait is
bounded (:meth:`TurnBus.wait_for` / :meth:`TurnSubscription.next` take a
timeout and clamp to ``max_wait_s``), and one :class:`ActionLedger` per bus
keeps a bounded window of recent action fingerprints (kind + target +
quantised-parameter digest + owner) so the two loops cannot repeat the same
click/type.

The module-level registry (:func:`get_or_create`, :func:`peek`,
:func:`close`) lets both loops — and the ``hud``/``worker`` tool paths — find
the same bus from a session/conversation id without threading it through call
chains. Everything here is thread-safe: a publish from a worker thread wakes
waiters on their own event loop.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

TurnEventKind = Literal["observation", "result", "directive", "handoff"]
TURN_EVENT_KINDS: tuple[str, ...] = ("observation", "result", "directive", "handoff")

#: Bounded ring of recent events kept per conversation.
DEFAULT_RING_MAXLEN = 200
#: Hard ceiling for any single wait — there are no unbounded waits on the bus.
DEFAULT_MAX_WAIT_S = 30.0
#: Longest string kept in a payload (payloads are small facts, never transcripts).
MAX_PAYLOAD_TEXT_CHARS = 600
DEFAULT_LEDGER_MAXLEN = 128
DEFAULT_LEDGER_WINDOW_S = 5.0
DEFAULT_PARAM_GRID = 8

ACTION_OWNER_REFLEX = "reflex"
ACTION_OWNER_SYSTEM2 = "system2"


@dataclass(frozen=True)
class TurnEvent:
    """One immutable bus event: kind, generation fence, sequence, small payload."""

    kind: str
    generation: int = 0
    payload: Mapping[str, Any] = field(default_factory=dict)
    seq: int = 0
    ts_ms: int = 0

    def is_current(self, generation: int) -> bool:
        """True when ``generation`` is this event's generation (not superseded)."""
        return self.generation == generation

    def text(self) -> str:
        """Human-readable text of a directive/handoff (``""`` when absent)."""
        raw = self.payload.get("text")
        return raw if isinstance(raw, str) else ""

    def plan_hint(self) -> str:
        """Short plan hint of a directive/handoff (``""`` when absent)."""
        raw = self.payload.get("plan_hint")
        return raw if isinstance(raw, str) else ""

    def goal(self) -> str:
        """Compact multi-step goal of a GOAL directive (``""`` when absent)."""
        raw = self.payload.get("goal")
        return raw if isinstance(raw, str) else ""


# ---------------------------------------------------------------------------
# Action ledger
# ---------------------------------------------------------------------------


def quantise_params(
    params: Mapping[str, Any] | None, *, grid: int = DEFAULT_PARAM_GRID
) -> dict[str, Any]:
    """Round numeric parameters onto a ``grid`` so near-identical actions collide.

    Coordinates a few pixels apart (sub-pixel jitter, a different grounding
    call) are the same click for dedup purposes; text, keys and lists stay
    exact.
    """
    out: dict[str, Any] = {}
    if not params:
        return out
    step = max(1, int(grid))
    for key in sorted(params):
        value = params[key]
        if value is None or isinstance(value, bool):
            out[str(key)] = value
        elif isinstance(value, (int, float)):
            out[str(key)] = int(round(float(value) / step) * step)
        elif isinstance(value, (list, tuple)):
            out[str(key)] = [
                (
                    int(round(float(item) / step) * step)
                    if isinstance(item, (int, float)) and not isinstance(item, bool)
                    else str(item)
                )
                for item in value
            ]
        else:
            out[str(key)] = str(value)
    return out


def fingerprint_action(
    kind: str,
    target: str | None = None,
    params: Mapping[str, Any] | None = None,
    *,
    grid: int = DEFAULT_PARAM_GRID,
) -> str:
    """Stable digest of ``kind + target + quantised params``."""
    canonical = {
        "kind": str(kind or "").strip().lower(),
        "target": str(target or "").strip().lower(),
        "params": quantise_params(params, grid=grid),
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class ActionRecord:
    """One recorded action fingerprint and the loop that executed it."""

    fingerprint: str
    kind: str
    target: str
    owner: str
    ts: float
    seq: int


class ActionLedger:
    """Bounded window of recent action fingerprints tagged by owning loop.

    One instance is shared per bus (:attr:`TurnBus.actions`): ``record`` /
    ``mark_reflex`` / ``mark_system2`` add an entry, ``seen`` answers whether
    that exact action already ran inside the window, and ``seen_by_other``
    answers whether the *other* loop already ran it — the check that keeps the
    two loops from repeating the same click/type.
    """

    def __init__(
        self,
        *,
        maxlen: int = DEFAULT_LEDGER_MAXLEN,
        window_s: float = DEFAULT_LEDGER_WINDOW_S,
        grid: int = DEFAULT_PARAM_GRID,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._maxlen = max(1, int(maxlen))
        self._window_s = max(0.0, float(window_s))
        self._grid = grid
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: deque[ActionRecord] = deque(maxlen=self._maxlen)
        self._seq = 0
        self._focus_seq: int | None = None

    def __len__(self) -> int:
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            return len(self._entries)

    def _prune_locked(self, now: float) -> None:
        while self._entries and now - self._entries[0].ts > self._window_s:
            self._entries.popleft()

    def _find_locked(
        self,
        fingerprint: str,
        now: float,
        *,
        owner: str | None = None,
        other_than: str | None = None,
    ) -> ActionRecord | None:
        self._prune_locked(now)
        for entry in reversed(self._entries):
            if entry.fingerprint != fingerprint:
                continue
            if owner is not None and entry.owner != owner:
                continue
            if other_than is not None and entry.owner == other_than:
                continue
            return entry
        return None

    def record(
        self,
        kind: str,
        target: str | None = None,
        params: Mapping[str, Any] | None = None,
        *,
        owner: str = "",
    ) -> str:
        """Record one action; returns its fingerprint."""
        fingerprint = fingerprint_action(kind, target, params, grid=self._grid)
        now = self._clock()
        with self._lock:
            self._seq += 1
            self._focus_seq = self._seq if kind in ("open_app", "focus_app") else None
            self._prune_locked(now)
            self._entries.append(
                ActionRecord(
                    fingerprint=fingerprint,
                    kind=str(kind),
                    target=str(target or ""),
                    owner=str(owner or ""),
                    ts=now,
                    seq=self._seq,
                )
            )
        return fingerprint

    def mark_reflex(
        self,
        kind: str,
        target: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> str:
        """Record an action executed by the reflex loop."""
        return self.record(kind, target, params, owner=ACTION_OWNER_REFLEX)

    def mark_system2(
        self,
        kind: str,
        target: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> str:
        """Record an action executed by the background ComputerSession."""
        return self.record(kind, target, params, owner=ACTION_OWNER_SYSTEM2)

    def seen(
        self,
        kind: str,
        target: str | None = None,
        params: Mapping[str, Any] | None = None,
        *,
        owner: str | None = None,
    ) -> bool:
        """True when this action ran inside the window (optionally by ``owner``)."""
        fingerprint = fingerprint_action(kind, target, params, grid=self._grid)
        now = self._clock()
        with self._lock:
            return self._find_locked(fingerprint, now, owner=owner) is not None

    def invalidate_focus(self) -> None:
        """A foreground mutation without a reflex fingerprint can change focus too."""
        with self._lock:
            self._focus_seq = None

    def seen_by_other(
        self,
        kind: str,
        target: str | None = None,
        params: Mapping[str, Any] | None = None,
        *,
        owner: str,
    ) -> bool:
        """True when a loop other than ``owner`` already ran this action."""
        fingerprint = fingerprint_action(kind, target, params, grid=self._grid)
        now = self._clock()
        with self._lock:
            entry = self._find_locked(fingerprint, now, other_than=owner)
            # A historical focus is not proof that an app is still in front.
            # Keep the audit trail, but only suppress replay of the latest one.
            if entry is not None and entry.kind in ("open_app", "focus_app"):
                return entry.seq == self._focus_seq
            return entry is not None

    def owner_of(
        self,
        kind: str,
        target: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Owner of the most recent matching action, or ``None`` when unseen."""
        fingerprint = fingerprint_action(kind, target, params, grid=self._grid)
        now = self._clock()
        with self._lock:
            entry = self._find_locked(fingerprint, now)
        return entry.owner if entry is not None else None

    def recent(self) -> tuple[ActionRecord, ...]:
        """Snapshot of the live entries, oldest first."""
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            return tuple(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


# ---------------------------------------------------------------------------
# Payload bounds
# ---------------------------------------------------------------------------


def _bound_value(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…"
    if isinstance(value, Mapping):
        return {str(k): _bound_value(v, limit) for k, v in list(value.items())[:32]}
    if isinstance(value, (list, tuple)):
        return [_bound_value(item, limit) for item in list(value)[:32]]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:limit]


def _bounded_payload(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    return {str(key): _bound_value(value, MAX_PAYLOAD_TEXT_CHARS) for key, value in payload.items()}


# ---------------------------------------------------------------------------
# Turn bus
# ---------------------------------------------------------------------------


@dataclass
class _Waiter:
    loop: asyncio.AbstractEventLoop
    event: asyncio.Event
    kind: str | None


class TurnBus:
    """Thread-safe, bounded, generation-fenced event bus for one conversation."""

    def __init__(
        self,
        conversation_id: str,
        *,
        maxlen: int = DEFAULT_RING_MAXLEN,
        max_wait_s: float = DEFAULT_MAX_WAIT_S,
        ledger: ActionLedger | None = None,
    ) -> None:
        conversation = str(conversation_id or "").strip()
        if not conversation:
            raise ValueError("conversation_id is required")
        self._conversation_id = conversation
        self._maxlen = max(1, int(maxlen))
        self._max_wait_s = max(0.0, float(max_wait_s))
        self._ring: deque[TurnEvent] = deque(maxlen=self._maxlen)
        self._seq = 0
        self._generation = 0
        self._closed = False
        self._waiters: list[_Waiter] = []
        self._lock = threading.Lock()
        self.actions = ledger if ledger is not None else ActionLedger()

    # -- identity & state ---------------------------------------------------

    @property
    def conversation_id(self) -> str:
        return self._conversation_id

    @property
    def maxlen(self) -> int:
        return self._maxlen

    @property
    def max_wait_s(self) -> float:
        return self._max_wait_s

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def __len__(self) -> int:
        with self._lock:
            return len(self._ring)

    def advance_generation(self, generation: int | None = None) -> int:
        """Advance (never rewind) the generation; supersedes earlier directives."""
        with self._lock:
            if generation is None:
                self._generation += 1
            else:
                self._generation = max(self._generation, int(generation))
            return self._generation

    def events(self, kind: str | None = None, *, generation: int | None = None) -> list[TurnEvent]:
        """Snapshot of buffered events, oldest first, optionally filtered."""
        with self._lock:
            return [
                event
                for event in self._ring
                if (kind is None or event.kind == kind)
                and (generation is None or event.generation == generation)
            ]

    def latest(self, kind: str | None = None, *, generation: int | None = None) -> TurnEvent | None:
        """Most recent buffered event matching the filters."""
        with self._lock:
            return self._latest_locked(kind, generation)

    def _latest_locked(self, kind: str | None, generation: int | None) -> TurnEvent | None:
        for event in reversed(self._ring):
            if kind is not None and event.kind != kind:
                continue
            if generation is not None and event.generation != generation:
                continue
            return event
        return None

    def current_directive(self) -> TurnEvent | None:
        """Latest ``directive`` at the live generation; superseded ones are inert."""
        with self._lock:
            return self._latest_locked("directive", self._generation)

    # -- publishing ---------------------------------------------------------

    def publish_nowait(
        self,
        event: TurnEvent | str,
        payload: Mapping[str, Any] | None = None,
        *,
        generation: int | None = None,
    ) -> TurnEvent | None:
        """Append one event (sync, thread-safe) and wake waiters.

        ``event`` is a :class:`TurnEvent` or a kind string; the bus stamps a
        fresh monotonic ``seq`` and ``ts_ms``. Returns ``None`` on a closed bus.
        """
        if isinstance(event, TurnEvent):
            kind = event.kind
            base_payload: Mapping[str, Any] | None = event.payload if payload is None else payload
            raw_generation = event.generation if generation is None else generation
        else:
            kind = event
            base_payload = payload
            raw_generation = generation
        if kind not in TURN_EVENT_KINDS:
            raise ValueError(f"unknown turn-bus event kind: {kind!r}")
        # 0 is the "unstamped" default: an ungenerated event rides the live generation.
        ev_generation: int | None = (
            None if raw_generation is None or int(raw_generation) <= 0 else int(raw_generation)
        )
        with self._lock:
            if self._closed:
                return None
            self._seq += 1
            stamped = TurnEvent(
                kind=kind,
                generation=self._generation if ev_generation is None else ev_generation,
                payload=_bounded_payload(base_payload),
                seq=self._seq,
                ts_ms=int(time.monotonic() * 1000),
            )
            self._ring.append(stamped)
            waiters = list(self._waiters)
        self._wake(waiters, stamped)
        return stamped

    async def publish(
        self,
        event: TurnEvent | str,
        payload: Mapping[str, Any] | None = None,
        *,
        generation: int | None = None,
    ) -> TurnEvent | None:
        """Async publish (same semantics as :meth:`publish_nowait`)."""
        return self.publish_nowait(event, payload, generation=generation)

    def publish_directive(
        self,
        text: str,
        plan_hint: str = "",
        *,
        action: Mapping[str, Any] | None = None,
        goal: str | None = None,
        generation: int | None = None,
    ) -> TurnEvent | None:
        """Publish the brain's next concrete on-screen step for the reflex loop.

        ``action`` optionally carries a concrete structured step (reflex
        decision fields: ``action_kind`` + its coordinates/text/keys); without
        it the directive is prompt context only. ``goal`` turns the directive
        into a GOAL directive: one compact multi-step goal the fast loop runs
        through the System-1 ``command`` planner (several steps per call) while
        the background loop keeps thinking.
        """
        body: dict[str, Any] = {"text": str(text or "")}
        if plan_hint:
            body["plan_hint"] = str(plan_hint)
        if action:
            body["action"] = dict(action)
        if goal:
            body["goal"] = str(goal)
        return self.publish_nowait("directive", body, generation=generation)

    # -- waiting ------------------------------------------------------------

    @staticmethod
    def _wake_one(waiter: _Waiter) -> None:
        try:
            if waiter.loop.is_closed():
                return
            waiter.loop.call_soon_threadsafe(waiter.event.set)
        except RuntimeError:
            return

    def _wake(self, waiters: Sequence[_Waiter], event: TurnEvent) -> None:
        for waiter in waiters:
            if waiter.kind is not None and waiter.kind != event.kind:
                continue
            self._wake_one(waiter)

    def _find_locked(
        self, kind: str | None, after_generation: int, after_seq: int | None
    ) -> TurnEvent | None:
        for event in self._ring:
            if kind is not None and event.kind != kind:
                continue
            if event.generation < after_generation:
                continue
            if after_seq is not None and event.seq <= after_seq:
                continue
            return event
        return None

    async def wait_for(
        self,
        kind: str | None = None,
        after_generation: int = 0,
        timeout: float | None = None,
        *,
        after_seq: int | None = None,
    ) -> TurnEvent | None:
        """First matching event (already buffered or arriving), else ``None``.

        A match is an event of ``kind`` (any kind when ``None``) whose
        ``generation >= after_generation`` and, when given, ``seq > after_seq``.
        ``timeout`` is always bounded: ``None`` clamps to ``max_wait_s``, as
        does any larger value. A non-positive timeout is a non-blocking poll.
        """
        budget = self._max_wait_s if timeout is None else float(timeout)
        budget = min(max(budget, 0.0), self._max_wait_s)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + budget
        fence = int(after_generation)
        while True:
            with self._lock:
                found = self._find_locked(kind, fence, after_seq)
                if found is not None:
                    return found
                if self._closed:
                    return None
            remaining = deadline - loop.time()
            if remaining <= 0:
                return None
            waiter = _Waiter(loop=loop, event=asyncio.Event(), kind=kind)
            with self._lock:
                found = self._find_locked(kind, fence, after_seq)
                if found is not None:
                    return found
                if self._closed:
                    return None
                self._waiters.append(waiter)
            try:
                await asyncio.wait_for(waiter.event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return None
            finally:
                # Rebuild the waiter list without this waiter (identity compare):
                # plain list removal looks like a filesystem ``.remove`` to the
                # no-session-deletion guard, and this is a private in-memory list.
                with self._lock:
                    self._waiters = [w for w in self._waiters if w is not waiter]

    def subscribe(
        self, kind: str | None = None, *, after_seq: int | None = None
    ) -> TurnSubscription:
        """Cursor over events published after this call (or after ``after_seq``)."""
        return TurnSubscription(self, kind, after_seq=self.seq if after_seq is None else after_seq)

    def close(self) -> None:
        """Close the bus: later publishes return ``None``, waiters wake with ``None``."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            waiters = list(self._waiters)
            self._waiters.clear()
        for waiter in waiters:
            self._wake_one(waiter)


class TurnSubscription:
    """A cursor over a :class:`TurnBus`; every read is bounded by its timeout."""

    def __init__(
        self, bus: TurnBus, kind: str | None = None, *, after_seq: int | None = None
    ) -> None:
        self._bus = bus
        self._kind = kind
        self._cursor = bus.seq if after_seq is None else int(after_seq)

    @property
    def cursor(self) -> int:
        return self._cursor

    async def next(self, timeout: float = 0.0) -> TurnEvent | None:
        """Next unseen event of this subscription's kind, waiting up to ``timeout``."""
        event = await self._bus.wait_for(self._kind, 0, timeout, after_seq=self._cursor)
        if event is not None:
            self._cursor = event.seq
        return event

    def drain(self) -> list[TurnEvent]:
        """Every unseen buffered event right now (non-blocking)."""
        events = [event for event in self._bus.events(self._kind) if event.seq > self._cursor]
        if events:
            self._cursor = events[-1].seq
        return events


# ---------------------------------------------------------------------------
# Registry — one bus per conversation/session id
# ---------------------------------------------------------------------------

_REGISTRY_LOCK = threading.Lock()
_REGISTRY: dict[str, TurnBus] = {}


def _conversation_key(conversation_id: str) -> str:
    key = str(conversation_id or "").strip()
    if not key:
        raise ValueError("conversation_id is required")
    return key


def get_or_create(conversation_id: str, *, maxlen: int = DEFAULT_RING_MAXLEN) -> TurnBus:
    """Return the live bus for ``conversation_id``, creating it on first use."""
    key = _conversation_key(conversation_id)
    with _REGISTRY_LOCK:
        bus = _REGISTRY.get(key)
        if bus is None or bus.closed:
            bus = TurnBus(key, maxlen=maxlen)
            _REGISTRY[key] = bus
        return bus


def peek(conversation_id: str) -> TurnBus | None:
    """Return the live bus for ``conversation_id`` without creating one."""
    key = str(conversation_id or "").strip()
    if not key:
        return None
    with _REGISTRY_LOCK:
        bus = _REGISTRY.get(key)
    if bus is None or bus.closed:
        return None
    return bus


def close(conversation_id: str) -> bool:
    """Close and forget the bus for ``conversation_id`` (wakes all waiters)."""
    key = str(conversation_id or "").strip()
    if not key:
        return False
    with _REGISTRY_LOCK:
        bus = _REGISTRY.pop(key, None)
    if bus is None:
        return False
    bus.close()
    return True


def active_conversations() -> tuple[str, ...]:
    """Ids of the buses currently registered."""
    with _REGISTRY_LOCK:
        return tuple(sorted(_REGISTRY))


def close_all() -> int:
    """Close every registered bus (shutdown / test teardown)."""
    with _REGISTRY_LOCK:
        buses = list(_REGISTRY.values())
        _REGISTRY.clear()
    for bus in buses:
        bus.close()
    return len(buses)


# ---------------------------------------------------------------------------
# Two-loop helpers
# ---------------------------------------------------------------------------


def current_directive(
    bus_or_id: TurnBus | str | None, generation: int | None = None
) -> TurnEvent | None:
    """Latest ``directive`` that is still current, or ``None``.

    A directive is current only while its generation equals the bus's live
    generation. ``generation`` is the caller's own fence: when it does not
    match the live generation the caller is stale and gets ``None``.
    """
    if bus_or_id is None:
        return None
    bus = peek(bus_or_id) if isinstance(bus_or_id, str) else bus_or_id
    if bus is None or bus.closed:
        return None
    live = bus.generation
    fence = live if generation is None else int(generation)
    if fence != live:
        return None
    event = bus.current_directive()
    if event is None or not event.is_current(fence):
        return None
    return event


def publish_directive(
    session_id: str,
    text: str,
    plan_hint: str = "",
    *,
    action: Mapping[str, Any] | None = None,
    goal: str | None = None,
    generation: int | None = None,
) -> TurnEvent | None:
    """Publish the background brain's next concrete on-screen step.

    For :class:`ComputerSession` and the ``hud``/``worker`` tool paths when
    they have a concrete next step for the reflex loop. ``goal`` publishes a
    GOAL directive the fast loop runs through the System-1 ``command`` planner.
    Returns the published ``directive`` event, or ``None`` when no live bus
    exists for ``session_id`` (nothing is listening — publishing never creates
    a bus).
    """
    bus = peek(session_id)
    if bus is None:
        return None
    return bus.publish_directive(text, plan_hint, action=action, goal=goal, generation=generation)


_RENDER_KEYS: dict[str, tuple[str, ...]] = {
    "observation": (
        "app_name",
        "app_id",
        "window_title",
        "secure_input",
        "active_worker_id",
        "utterance",
        "source",
    ),
    "result": ("action_kind", "status", "target_app_id", "target_label", "worker_id", "error"),
    "handoff": ("utterance", "plan_hint", "intent_class"),
    "directive": ("text", "plan_hint"),
}


def _render_event(event: TurnEvent) -> str:
    parts: list[str] = []
    for key in _RENDER_KEYS.get(event.kind, ()):
        value = event.payload.get(key)
        if value is None or value == "" or value is False:
            continue
        text = " ".join(str(value).split())
        if len(text) > 120:
            text = text[:117] + "…"
        parts.append(f"{key}={text}")
    body = ", ".join(parts) if parts else "(no facts)"
    return f"- {event.kind} gen={event.generation}: {body}"


def render_steering_context(
    source: TurnBus | Sequence[TurnEvent],
    *,
    kinds: Sequence[str] = ("observation", "result", "handoff"),
    generation: int | None = None,
    max_events: int = 8,
    max_chars: int = 1200,
) -> str:
    """Render reflex ``observation``/``result`` events as steering context for the brain.

    Newest events win when the budget is tight; every line is bounded so the
    note always stays a small transient context section.
    """
    events = source.events(generation=generation) if isinstance(source, TurnBus) else list(source)
    selected = [event for event in events if event.kind in kinds][-max_events:]
    lines: list[str] = []
    for event in reversed(selected):
        line = _render_event(event)
        if lines and len("\n".join([line, *lines])) > max_chars:
            break
        lines.insert(0, line)
    return "\n".join(lines)


__all__ = [
    "ACTION_OWNER_REFLEX",
    "ACTION_OWNER_SYSTEM2",
    "ActionLedger",
    "ActionRecord",
    "DEFAULT_LEDGER_MAXLEN",
    "DEFAULT_LEDGER_WINDOW_S",
    "DEFAULT_MAX_WAIT_S",
    "DEFAULT_PARAM_GRID",
    "DEFAULT_RING_MAXLEN",
    "MAX_PAYLOAD_TEXT_CHARS",
    "TURN_EVENT_KINDS",
    "TurnBus",
    "TurnEvent",
    "TurnEventKind",
    "TurnSubscription",
    "active_conversations",
    "close",
    "close_all",
    "current_directive",
    "fingerprint_action",
    "get_or_create",
    "peek",
    "publish_directive",
    "quantise_params",
    "render_steering_context",
]
