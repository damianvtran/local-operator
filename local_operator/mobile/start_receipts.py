"""Durable admission receipts for keyed session creation, not a work queue.

A committed pending row is a permanent uncertainty fence: its SID is authoritative
but it does NOT prove that no child was constructed. Only an exact verified owner
can complete it after a restart. Unlike transfer receipts, these IDs never expire
or evict; forgetting one would turn a lost-response retry into another session.
SQLite supplies portable cross-process claim exclusion and durable transactions;
async tasks merely coalesce callers and shield the existing spawn from disconnects.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import uuid
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any

from local_operator.model.effort import TIER_EFFORTS

RECEIPTS_NAME = "mobile-start-receipts.sqlite3"
RECEIPT_CAPACITY = 4096
#: ``effort`` advertises that ``POST /api/sessions/start`` accepts a birth
#: reasoning level. A client MUST read it before sending the field: an older
#: relay refuses an unknown keyed field (``invalid_start_request``) and silently
#: drops it on the unkeyed path, so sending blind either fails the start or
#: starts at a level the reader did not choose. A boolean inside the existing
#: object, rather than a version bump, so an app that checks ``version == 1``
#: keeps working unchanged.
CAPABILITY = {
    "version": 1,
    "durable_idempotency": True,
    "accept_starting": True,
    "receipt_capacity": RECEIPT_CAPACITY,
    "effort": True,
    # ``agent``/``team`` license BOTH the optional start fields below and
    # ``GET /api/start-targets``. The gate is not ceremony: the UNKEYED start
    # path reads fields with ``body.get`` and silently drops unknown ones, so a
    # phone that sent ``team`` to an older relay would start an UNBOUND chat
    # while showing the team it picked. Absent flag -> no picker, no field.
    "agent": True,
    "team": True,
}

#: The intent fields every receipt carries, and the one it carries only when
#: the caller chose it. ``effort`` is OPTIONAL in the stored shape, not merely
#: on the wire: a request that omits it must canonicalise to the exact bytes
#: it produced before the field existed, or every receipt already on disk would
#: fingerprint differently from its own retry and answer ``create_conflict``.
#:
#: The cost is one-directional: a daemon from BEFORE this field validates its
#: whole receipt store on every keyed start, so rolling the runtime back over a
#: store holding an ``effort`` receipt answers keyed starts with
#: ``create_receipts_unavailable``. The store never expires or evicts a row, so
#: that lasts until ``mobile-start-receipts.sqlite3`` is moved aside by hand
#: (recovery: docs/design/mobile-start-receipts.md, section "Bounded
#: limitations (honest)"). Forward is free.
_INTENT_FIELDS = frozenset({"cwd", "provider", "model_id"})
#: ``temporary`` (``features.temporary_chats``) follows ``effort``'s rule: stored
#: only when chosen (as ``"1"``, since a resolved receipt holds non-empty strings),
#: so a plain start fingerprints to exactly the bytes it did before.
#: ``agent``/``team`` (the new chat's launch target) follow the same rule, and
#: carry the same one-directional rollback cost described above.
_OPTIONAL_INTENT_FIELDS = frozenset({"effort", "temporary", "agent", "team"})

#: Bound on a start target's name, in code points: the desktop create's
#: ``SessionTarget.name`` bound, so a name one surface accepts the other does too.
MAX_TARGET_CHARS = 128

#: Per-field bound on cwd/provider/model_id/effort, in code points.
MAX_FIELD_CHARS = 4096
#: The start route's whole-body byte cap, enforced BEFORE any JSON parsing.
#:
#: The field bounds above limit what a receipt stores, not what the relay must
#: buffer and parse to find out that a body breaks them: an 8 MiB authenticated
#: body was fully read and parsed only to be refused afterwards. The cap is
#: derived from the schema, so it never refuses a compactly or ordinarily
#: formatted UTF-8 body within the field bounds: the worst JSON encoding of one
#: code point is an escaped surrogate pair (12 bytes), so three maximal fields
#: cost 3 x 4096 x 12 bytes; the 4 KiB slack covers the key (at most 36 escaped
#: characters), escaped field names, punctuation and ordinary whitespace. The
#: optional ``effort`` needs no share of the cap: the only values it may take are
#: vocabulary words of at most seven characters, so a body the cap refuses
#: because of a long ``effort`` is one the field check would refuse anyway. Bodies
#: padded past that slack, or sent as UTF-16/32 JSON, can exceed it; no real
#: client sends either. It applies to unkeyed callers too, because the route
#: cannot know whether a body is keyed until it has parsed it; no real legacy
#: body (a path plus two identifiers) comes near it.
#:
#: ``agent``/``team`` add ONE maximal escaped name (128 code points x 12 bytes)
#: plus 64 bytes for its key and punctuation: the two are mutually exclusive, so
#: a valid body carries at most one. A body naming BOTH at full length can
#: therefore draw 413 before the 400 its exclusivity earns -- acceptable, since
#: either answer refuses it before anything is written.
START_BODY_MAX_BYTES = 3 * MAX_FIELD_CHARS * 12 + 4096 + MAX_TARGET_CHARS * 12 + 64


class StartRefusal(Exception):
    """Machine-readable refusal; clients own localized presentation."""

    def __init__(
        self,
        code: str,
        status: int = 409,
        session_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ):
        super().__init__(code)
        self.code = code
        self.status = status
        self.session_id = session_id
        #: Additive machine-readable fields merged into the refusal envelope
        #: (``unknown_start_target`` carries ``unresolved``).
        self.detail = detail or {}


def canonical_request(body: dict[str, Any]) -> tuple[str, str]:
    """Fingerprint intent, not today's defaults or JSON object ordering.

    Unknown fields are refused for keyed callers rather than silently letting an
    unrepresented future selection alias a previously admitted request.
    """
    key = body.get("create_request_id")
    if not isinstance(key, str) or len(key) > 36:
        raise StartRefusal("invalid_create_request_id", 400)
    try:
        key = str(uuid.UUID(key))
    except ValueError as exc:
        raise StartRefusal("invalid_create_request_id", 400) from exc
    # Transport only. A retry that now wants the full handshake must still
    # join exactly the same birth, including receipts from older clients.
    if not isinstance(body.get("accept_starting", False), bool):
        raise StartRefusal("invalid_start_request", 400)
    transport = {"create_request_id", "accept_starting"}
    if set(body) - transport - _INTENT_FIELDS - _OPTIONAL_INTENT_FIELDS:
        raise StartRefusal("invalid_start_request", 400)
    intent: dict[str, str | None] = {}
    for field in ("cwd", "provider", "model_id"):
        value = body.get(field)
        if value is not None and (not isinstance(value, str) or len(value) > MAX_FIELD_CHARS):
            raise StartRefusal("invalid_start_request", 400)
        if not isinstance(value, str):
            intent[field] = None
            continue
        intent[field] = value.strip() or None
    # Validated HERE, before the key is fingerprinted or claimed, so an unknown
    # level is a 400 that writes nothing rather than a receipt that can never
    # spawn. Present only when chosen: see ``_OPTIONAL_INTENT_FIELDS``.
    effort = start_effort(body.get("effort"))
    if effort is not None:
        intent["effort"] = effort
    temporary = body.get("temporary")
    if temporary is not None and not isinstance(temporary, bool):
        raise StartRefusal("invalid_start_request", 400)
    if temporary:
        intent["temporary"] = "1"
    # The REQUESTED spelling is fingerprinted (what the caller said); the
    # canonical name ``validate_target`` returns is frozen under the same key
    # in the resolution. Present only when chosen: see ``_OPTIONAL_INTENT_FIELDS``.
    target = start_target(body)
    if target is not None:
        intent[target[0]] = target[1]
    return key, json.dumps(intent, sort_keys=True, separators=(",", ":"))


def start_target(body: dict[str, Any]) -> tuple[str, str] | None:
    """A Start request's launch target as ``(kind, name)``; ``None`` means "no target".

    Shape only -- whether the name resolves is ``validate_target``'s question,
    asked by the route off the event loop. Absent, ``null`` and blank all mean
    "no choice", so a pre-field request is unchanged. ``agent`` and ``team`` are
    mutually exclusive, exactly like the desktop's ``target={kind,name}``: a
    session runs as ONE identity (a team binding already takes the agent slot
    for its manager), so naming both is a client bug, not a preference order.
    """
    chosen: list[tuple[str, str]] = []
    for kind in ("agent", "team"):
        value = body.get(kind)
        if value is None:
            continue
        if not isinstance(value, str) or len(value) > MAX_TARGET_CHARS:
            raise StartRefusal("invalid_start_target", 400)
        name = value.strip()
        if name:
            chosen.append((kind, name))
    if len(chosen) > 1:
        raise StartRefusal("invalid_start_target", 400)
    return chosen[0] if chosen else None


def start_effort(value: object) -> str | None:
    """A Start request's ``effort``, normalised; ``None`` means "the configured default".

    The vocabulary is :data:`~local_operator.model.effort.TIER_EFFORTS` --
    every :data:`~local_operator.model.effort.EFFORT_ORDER` rung plus the
    ``auto`` sentinel, i.e. the word set every per-model ladder (``/effort``,
    the desktop chip, the TUI's shift+tab, ``GET /api/models`` ``efforts``) is a
    subset of. ``auto`` MUST be in it: the Radient router's ladder leads with
    ``auto`` (``model.configure.ROUTER_EFFORT_LADDERS``; the server resolves it,
    to ``max`` by default), ``/api/models`` publishes that ladder, and the phone
    offers each published rung -- so an ``EFFORT_ORDER``-only check refused the
    one rung the router seeds, failing every phone start at Auto effort with
    ``invalid_start_effort`` before a session existed. On a model whose ladder
    lacks ``auto`` the child's clamp (``resolve_effort_in``) treats it as
    "no rankable level" and lands on the model's own default, the same meaning
    ``auto`` has on a tier mapping or a fallback hop. Deliberately NOT the chosen model's own
    ladder: the child CLAMPS an off-ladder level to the nearest rung it has
    (``LOP_MOBILE_CHILD_EFFORT`` in ``session.runtime.process``), because a
    stored choice can outlive the ladder that offered it, and resolving the
    model's ladder here would put a catalogue read on the request path. A word
    outside the vocabulary is a client bug, not a stale choice, so it is
    refused instead of being clamped to a level nobody asked for.

    Absent, ``null`` and blank all mean "no choice", the pre-field behaviour.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise StartRefusal("invalid_start_effort", 400)
    word = value.strip().lower()
    if not word:
        return None
    if word not in TIER_EFFORTS:
        raise StartRefusal("invalid_start_effort", 400)
    return word


@dataclass
class StartingSession:
    """Local coalescing only. The spool and transcript own crash recovery."""

    cwd: str
    writer: asyncio.Lock = dataclass_field(default_factory=asyncio.Lock)
    queued: set[str] = dataclass_field(default_factory=set)


class StartReceipts:
    def __init__(self, root: Path, capacity: int = RECEIPT_CAPACITY):
        self.path = root / RECEIPTS_NAME
        self.capacity = capacity
        self._tasks: dict[str, tuple[str, asyncio.Task[dict[str, Any]], asyncio.Future[str]]] = {}
        # One local writer: avoid racing database bootstrap and SQLite's
        # exponential lock retries under bursts. SQLite still fences processes.
        self._writer = asyncio.Lock()
        # Routing hint only; normal durable user-session gates still apply.
        self.starting: dict[str, StartingSession] = {}

    def child_spawned(self, key: str, sid: str, chosen: dict[str, str]) -> None:
        """Only the fresh constructor, after binding and successful Popen."""
        current = self._tasks.get(key)
        if current is not None and not current[2].done():
            self.starting[sid] = StartingSession(chosen["cwd"])
            current[2].set_result(sid)

    @contextmanager
    def _database(self):
        """Never repair an existing empty/malformed store into forgotten IDs."""
        connection = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            created = False
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(fd)
                created = True
            connection = sqlite3.connect(self.path, timeout=3)
            connection.execute("PRAGMA synchronous=EXTRA")
            connection.execute("PRAGMA fullfsync=ON")
            if created:
                connection.execute(
                    "CREATE TABLE receipts (request_id TEXT PRIMARY KEY, "
                    "fingerprint TEXT NOT NULL, request TEXT NOT NULL, "
                    "resolved TEXT NOT NULL, session_id TEXT NOT NULL UNIQUE, "
                    "result TEXT)"
                )
                connection.execute("PRAGMA user_version=1")
                connection.commit()
                # SQLite syncs the transaction; the first directory entry must
                # also survive a power loss, not just an orderly process exit.
                if os.name != "nt":
                    fd = os.open(self.path.parent, os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
            if connection.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise StartRefusal("create_receipts_unavailable", 503)
            if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise StartRefusal("create_receipts_unavailable", 503)
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except StartRefusal:
            # A selection/directory refusal is the caller's answer, not a broken
            # store; it must keep its own status and code.
            raise
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as exc:
            raise StartRefusal("create_receipts_unavailable", 503) from exc
        finally:
            if connection is not None:
                connection.close()

    @staticmethod
    def _validate(row: tuple[Any, ...]) -> None:
        key, fingerprint, request, resolved, sid, result = row
        digest = hashlib.sha256(request.encode()).hexdigest()
        if str(uuid.UUID(key)) != key or digest != fingerprint:
            raise ValueError("invalid_receipt")
        intent = json.loads(request)
        chosen = json.loads(resolved)
        if not isinstance(intent, dict) or not (
            _INTENT_FIELDS <= set(intent) <= _INTENT_FIELDS | _OPTIONAL_INTENT_FIELDS
        ):
            raise ValueError("invalid_receipt")
        if not isinstance(chosen, dict) or set(chosen) != set(intent):
            raise ValueError("invalid_receipt")
        if not all(isinstance(value, str) and value for value in chosen.values()):
            raise ValueError("invalid_receipt")
        if (
            not isinstance(sid, str)
            or len(sid) != 12
            or any(c not in "0123456789abcdef" for c in sid)
        ):
            raise ValueError("invalid_receipt")
        if result is not None:
            answer = json.loads(result)
            if (
                not isinstance(answer, dict)
                or answer.get("ok") is not True
                or answer.get("session_id") != sid
                or type(answer.get("pid")) is not int
                or answer["pid"] <= 0
            ):
                raise ValueError("invalid_receipt")

    def _claim(self, key: str, request: str, resolve: Callable[[], dict[str, str]]):
        fingerprint = hashlib.sha256(request.encode()).hexdigest()
        with self._database() as db:
            # The store is deliberately bounded; validate its whole small set so
            # corrupt unrelated receipts cannot coexist with new side effects.
            rows = db.execute(
                "SELECT request_id, fingerprint, request, resolved, session_id, result "
                "FROM receipts"
            ).fetchall()
            for row in rows:
                self._validate(row)
            existing = next((row for row in rows if row[0] == key), None)
            if existing is not None:
                if existing[1] != fingerprint or existing[2] != request:
                    raise StartRefusal("create_conflict")
                answer = json.loads(existing[5]) if existing[5] else None
                return False, json.loads(existing[3]), existing[4], answer
            if len(rows) >= self.capacity:
                raise StartRefusal("create_capacity", 503)
            # Resolve once INSIDE admission. Replays never re-read changed
            # defaults, reinterpret a relative directory, or validate a new one.
            chosen = resolve()
            sid = uuid.uuid4().hex[:12]
            resolved = json.dumps(chosen, sort_keys=True, separators=(",", ":"))
            self._validate((key, fingerprint, request, resolved, sid, None))
            db.execute(
                "INSERT INTO receipts VALUES (?, ?, ?, ?, ?, NULL)",
                (key, fingerprint, request, resolved, sid),
            )
        return True, chosen, sid, None

    def _finish(self, key: str, answer: dict[str, Any]) -> None:
        with self._database() as db:
            row = db.execute(
                "SELECT request_id, fingerprint, request, resolved, session_id, result "
                "FROM receipts WHERE request_id=?",
                (key,),
            ).fetchone()
            if row is None:
                raise StartRefusal("create_receipts_unavailable", 503)
            self._validate((*row[:5], json.dumps(answer)))
            if row[5] is not None and json.loads(row[5]) != answer:
                raise StartRefusal("create_indeterminate", session_id=row[4])
            db.execute("UPDATE receipts SET result=? WHERE request_id=?", (json.dumps(answer), key))

    async def start(
        self,
        body: dict[str, Any],
        resolve: Callable[[], dict[str, str]],
        spawn: Callable[[dict[str, str], str], Awaitable[int]],
        recover: Callable[[str], Awaitable[int | None]],
    ) -> dict[str, Any]:
        """`recover` resolves the CURRENT owner of an exact SID, or ``None``.

        It is deliberately the only pid source for replays: a pid written to a
        completed receipt is history, and the OS may have recycled that number
        to an unrelated process. Commanding it would address a different
        session, so an absent owner is reported as a typed hold carrying the
        authoritative SID, never as the stored pid.
        """
        key, request = canonical_request(body)

        async def response(task: asyncio.Task[dict[str, Any]], started: asyncio.Future[str]):
            if body.get("accept_starting"):
                # asyncio.wait leaves both inputs running on disconnect. Prefer
                # the full result (including any failure) if already known.
                await asyncio.wait((task, started), return_when=asyncio.FIRST_COMPLETED)
                if not task.done():
                    return {"ok": True, "starting": True, "session_id": started.result()}
            return await asyncio.shield(task)

        current = self._tasks.get(key)
        if current is not None:
            if current[0] != request:
                raise StartRefusal("create_conflict")
            return await response(current[1], current[2])

        async def operation():
            async with self._writer:
                fresh, chosen, sid, answer = await asyncio.to_thread(
                    self._claim, key, request, resolve
                )
            if answer is not None:
                # COMPLETED REPLAY: the SID is authoritative, the live pid is
                # not. Reconcile the exact current handle instead of echoing
                # the recorded pid, which PID reuse may have reassigned.
                pid = await recover(sid)
                if pid is None:
                    raise StartRefusal("create_indeterminate", session_id=sid)
                return {"ok": True, "pid": pid, "session_id": sid}
            try:
                pid = await spawn(chosen, sid) if fresh else await recover(sid)
                if pid is None:
                    raise StartRefusal("create_indeterminate", session_id=sid)
            except StartRefusal:
                raise
            except Exception as exc:
                # Failure may follow constructor admission. Keep its permanent
                # fence; neither timeout nor disconnection proves no side effect.
                # A cancelled request is the same uncertainty, and the claim is
                # retained so its retry answers with this exact SID.
                raise StartRefusal("create_indeterminate", session_id=sid) from exc
            answer = {"ok": True, "pid": pid, "session_id": sid}
            async with self._writer:
                await asyncio.to_thread(self._finish, key, answer)
            return answer

        task = asyncio.create_task(operation())
        started: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._tasks[key] = (request, task, started)

        def finished(done):
            if started.done():
                self.starting.pop(started.result(), None)
            if self._tasks.get(key, (None, None))[1] is done:
                self._tasks.pop(key, None)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(finished)
        # Shield the entire receipt lifecycle, not just child construction: an
        # abandoned HTTP request must not cancel the durable completion write.
        return await response(task, started)
