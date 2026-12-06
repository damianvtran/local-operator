"""Saved-first answers: one settlement lock, one winner, one durable hold.

WHY THIS MODULE EXISTS (``docs/design/ask-answer-hold.md``). Answering a queued
ask used to mean reaching the session's OWNER: the desktop route dialled it and
painted "Session owner is unavailable" when the owner was mid-turn, stalled or
gone, with the answer recorded nowhere. An answer is content the operator
already gave, so the press now SAVES it — the existing ``answered`` event, with
a ``submission_id`` — and the owner delivers it whenever its loop next runs.

Three properties make that safe, and each is a function here:

* **One winner, decided under one lock** (:func:`settlement_lock`). The log's
  ``O_APPEND`` line write stops two rows interleaving; it is not a
  compare-and-set. Once an outside process may write ``answered`` beside a live
  owner, "read the fold, then append" must be ONE critical section for every
  ordinary terminal writer (answer, decline, dismiss, withdraw — live or cold),
  or two of them both read ``open`` and both report success.
* **Never ACK before the bytes are synced** (:func:`append_settled`). A held
  answer has no owner in memory to repeat it, so the receipt is only as true as
  the ``fsync`` behind it.
* **A crash is discoverable without a fleet scan** (the empty
  ``asks/.delivery/<sid>`` hint, installed BEFORE the marked append). It carries
  no answer and is never delivery authority; it says "inspect this log".

THE LOCK IS HELD FOR FILE I/O ON ONE SESSION AND NOTHING ELSE: never across an
owner call, a delivery, an image decode, the network or an ``await``. Post-write
effects (wake retirement, the reconcile kick) run after it is released.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from local_operator.asks import render, store
from local_operator.asks.surfaces import UNVERIFIED, by_record
from local_operator.config_writer import ConfigWriteLockError, nonblocking_file_claim

logger = logging.getLogger(__name__)

#: The per-session lock file, beside the log it serializes.
SETTLE_LOCK_NAME = ".ask-settle.lock"

#: The runtime-registry capability a live owner advertises once every terminal
#: write it makes goes through :func:`settlement_lock`. An owner WITHOUT it
#: cannot take part in the comparison, so nothing is ever saved behind it.
SETTLEMENT_CAPABILITY = "ask-settle-lock-v1"

#: The machine codes the desktop route maps to HTTP (design §3, §4).
CODE_HELD = "ask_answer_held"
CODE_DELIVERED = "ask_answer_delivered"
CODE_CONFLICT = "ask_submission_conflict"
CODE_BUSY = "ask_store_busy"


class SettlementBusy(RuntimeError):
    """Another writer holds this session's settlement lock right now.

    Fail closed: the caller reports a retryable refusal. It must never proceed
    unlocked (that is the race this module exists to close) and never read the
    contention as "the owner is unavailable".
    """


class SettlementStorageError(OSError):
    """The log, hint or index could not be written or synced.

    After the append this means UNCONFIRMED, not "not sent": the same
    ``submission_id`` replayed is what repairs it, so the caller reports a
    retryable refusal and never a receipt.
    """


@contextmanager
def settlement_lock(session_directory: Path | str) -> Iterator[None]:
    """Hold ``session_directory``'s settlement lock, or raise :class:`SettlementBusy`.

    A kernel claim on a dedicated file (the ``config_writer`` primitive, so
    POSIX ``flock`` and Windows ``msvcrt`` behave alike and a forked child
    never inherits the lease), NOT the log's own ``_NonBlockingLock``: that one
    deliberately proceeds unlocked on contention, which is right for an atomic
    line append and wrong for a decision.

    The wait is the store's existing bounded retry (``_LOCK_ATTEMPTS`` x
    ``_LOCK_RETRY_S``, ~95 ms) rather than a new number: the critical section
    is one log read and one synced line, and a writer that cannot get in within
    the bound the log itself already uses fails closed instead of spinning.
    """
    path = Path(session_directory) / SETTLE_LOCK_NAME
    attempts = store._LOCK_ATTEMPTS  # noqa: SLF001 — the log's own bound, on purpose
    for attempt in range(attempts):
        try:
            with nonblocking_file_claim(path) as acquired:
                if acquired:
                    yield
                    return
        except ConfigWriteLockError as error:
            raise SettlementStorageError(str(error)) from error
        if attempt < attempts - 1:
            time.sleep(store._LOCK_RETRY_S)  # noqa: SLF001
    raise SettlementBusy(f"ask settlement lock contended in {session_directory}")


def encode_row(event: Mapping[str, Any]) -> bytes:
    """The exact bytes :func:`append_settled` writes for ``event``."""
    return json.dumps(dict(event), separators=(",", ":"), sort_keys=True).encode() + b"\n"


def append_settled(session_directory: Path | str, event: Mapping[str, Any]) -> bool:
    """Append one terminal row, WHOLE and SYNCED. True only when both held.

    ``store.append_event`` returns after a single unchecked ``write`` — fine for
    an owner that still holds the answer in memory, not for a receipt that
    promises "saved". The row goes in ONE ``write``, checked in full: a short
    result is never completed with a second write (another appender could land
    between the halves), it is reported as False, and the fragment this call
    PROVABLY owns is neutralised in place
    (:func:`_neutralise_partial_append`, never truncated). Any failure is
    reported as False and the caller treats the write as unconfirmed.

    Call with :func:`settlement_lock` held.
    """
    directory = Path(session_directory)
    payload = encode_row(event)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd = os.open(store.asks_log_path(directory), store.append_flags(), 0o600)
    except OSError:
        logger.warning("could not open the ask log in %s", directory, exc_info=True)
        return False
    try:
        # The log's OWN flock too, exactly as ``store.append_event`` takes it:
        # the non-terminal writers (enqueue, context, the keyed bridge door) do
        # not take the settlement lock, and the door's decision relies on the
        # other appenders queueing behind this one. Same bounded, fall-through
        # semantics as before — the settlement lock is what decides winners.
        with store._NonBlockingLock(fd):  # noqa: SLF001
            info = os.fstat(fd)
            start = info.st_size
            # ONE WRITE, CHECKED IN FULL. ``O_APPEND`` makes a single ``write``
            # land at the end atomically, so a full return is a whole row at a
            # single offset. A SHORT return is not retried: the remainder would
            # be a SECOND append, and any row another writer appended in
            # between (``store.append_event`` falls through to an unlocked
            # append when its flock times out) would sit between our two halves
            # — both would "succeed" and the log would hold neither row intact.
            # Short is therefore an UNCONFIRMED storage error, never an ACK, and
            # the replay of the same ``submission_id`` repairs it.
            #
            # (The append-only, ``O_APPEND`` assumption holds on POSIX. On
            # Windows ``O_APPEND`` has no atomic-seek guarantee across handles;
            # that is as honest as the rest of this log's writers, and a short
            # result still never acknowledges.)
            #
            # OWNERSHIP PROOF: the file is append-only, so right after OUR write
            # ``size == start + written`` holds only if nothing else was
            # appended since the size was read — no foreign row ahead of the
            # fragment (one that could even share its first bytes). Any other
            # size, or a failed ``fstat``, means ownership of the bytes is not
            # PROVEN and the fragment is never touched.
            written = os.write(fd, payload)
            if written != len(payload):
                try:
                    proven = os.fstat(fd).st_size == start + written
                except OSError:
                    proven = False
                if proven and written > 0:
                    _neutralise_partial_append(
                        directory, (info.st_dev, info.st_ino), start, payload[:written]
                    )
                raise OSError(f"ask-log append was short ({written} of {len(payload)} bytes)")
            os.fsync(fd)
        return True
    except OSError:
        logger.warning("ask-log settled append failed in %s", directory, exc_info=True)
        return False
    finally:
        os.close(fd)


def _read_at(fd: int, offset: int, size: int) -> bytes:
    """``size`` bytes at ``offset`` (``os.pread`` does not exist on Windows)."""
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, size)


def _neutralise_partial_append(
    directory: Path, identity: tuple[int, int], start: int, ours: bytes
) -> None:
    """Turn the unterminated fragment THIS append left into one blank line, in place.

    WHY: a write that lands part of a row and then fails (``ENOSPC``, ``EIO``)
    leaves bytes with no line feed. The strict reader every admission uses
    refuses a log whose last row is unterminated, so without this one disk-full
    moment turns the whole session's saved-first door into a permanent 503, and
    the next ordinary writer would glue its row onto the fragment.

    WHY NOT TRUNCATE. Truncating back to ``start`` looks like the obvious undo,
    and it is unsafe: ``store.append_event`` (enqueue, context, the keyed bridge
    door) deliberately falls through to an UNLOCKED ``O_APPEND`` write when it
    cannot get the log's ``flock`` within its bounded retry, so no lock this
    process holds excludes every appender, and a row landing between any check
    and an ``ftruncate`` would be cut off with the fragment — a silently lost
    row. Nothing here can make that exclusion real without making enqueue fail
    on contention, which is another door's contract.

    WHAT IS SAFE INSTEAD: overwrite the fragment's own bytes, same length, and
    nothing else. The file does not shrink or grow, so a concurrent append is
    untouched wherever it lands (if a row already follows the fragment, the new
    line feed is what stops it gluing onto the fragment's tail). The fragment
    becomes spaces plus a final ``\\n``: a whitespace-only line, which every
    reader already skips (the tolerant ones) or is told to skip
    (``read_complete_events``). Only a REGION PROVEN OURS is touched, and
    anything unproven is left exactly as found, so strict admission keeps
    refusing it — it never learns to ignore arbitrary corruption:

    * the caller PROVED the region is ours: after each of our writes the file
      size was exactly ``start + bytes written so far`` (see ``append_settled``).
      Content alone is NOT identity — a foreign row ahead of ours can share our
      first bytes (every row starts ``{``) — so a size that disagrees, even once,
      leaves the fragment alone;
    * the file reopened here is the very file we appended to (device and inode
      of the reopened descriptor, checked on that descriptor, so a path replaced
      since cannot be written through);
    * belt and braces: the byte before ``start`` ends a line (or ``start`` is
      0), and the bytes at ``[start, start + len(ours))`` equal our prefix.

    Best-effort and fail-closed: any error leaves the fragment, the caller
    already reports the append as unconfirmed.
    """
    path = store.asks_log_path(directory)
    try:
        # NOT the append descriptor: ``O_APPEND`` would send this write to the end.
        fd = os.open(path, os.O_RDWR | store._O_BINARY)  # noqa: SLF001
    except OSError:
        logger.warning("could not reopen the ask log in %s to repair it", directory, exc_info=True)
        return
    try:
        reopened = os.fstat(fd)
        if (reopened.st_dev, reopened.st_ino) != identity:
            logger.warning("ask log in %s is not the file we appended to; not repaired", directory)
            return
        if start > 0 and _read_at(fd, start - 1, 1) != b"\n":
            logger.warning("ask-log fragment in %s does not start a line; not repaired", directory)
            return
        if _read_at(fd, start, len(ours)) != ours:
            logger.warning("ask-log bytes in %s are not our fragment; not repaired", directory)
            return
        blank = b" " * (len(ours) - 1) + b"\n"
        os.lseek(fd, start, os.SEEK_SET)
        if os.write(fd, blank) != len(blank):
            logger.warning("ask-log fragment in %s only partly repaired", directory)
            return
        os.fsync(fd)
    except OSError:
        logger.warning("could not repair a partial ask-log append in %s", directory, exc_info=True)
    finally:
        os.close(fd)


def sync_log(session_directory: Path | str) -> None:
    """``fsync`` the ask log, or raise :class:`SettlementStorageError`.

    A same-id replay finds its row already on the file and used to acknowledge
    on that alone — but the first attempt may have failed exactly at its sync,
    and a line visible in the page cache is not a line on disk. The replay's 2xx
    claims "saved", so it re-establishes the durability itself. Call with
    :func:`settlement_lock` held.
    """
    try:
        fd = os.open(
            store.asks_log_path(session_directory), os.O_WRONLY | os.O_APPEND | store._O_BINARY
        )  # noqa: SLF001
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as error:
        raise SettlementStorageError(str(error)) from error


def busy_refusal() -> dict[str, Any]:
    """The queue-shaped refusal for a contended lock (retry is the remedy)."""
    return {"ok": False, "error": render.STORE_BUSY, "code": CODE_BUSY}


_ANSWERED_STATES = (store.STATUS_ANSWERED, store.STATUS_LATE)


def _already_answered(record: Mapping[str, Any]) -> str:
    return render.refusal_copy({**record, "status": store.STATUS_ANSWERED})


def held_winner_refusal(record: Mapping[str, Any] | None) -> str:
    """Why a SAVED answer blocks another plain settle, or ``""``.

    The legacy ladder accepts a second settle on a ``late`` ask
    (``render.refusal_copy`` answers ``""``), and a ``declined``/``dismissed``
    row written after a late answer would then OUTRANK it in the fold — a held
    answer the operator was told is saved would be superseded. A marked winner
    therefore refuses every later plain settle in the answered sentence; only an
    explicit revision changes its cells (design §1 table, rows 1 and 4).
    """
    if record is None or not store.submission_marker(record):
        return ""
    if record.get("status") not in _ANSWERED_STATES:
        return ""
    return _already_answered(record)


def submission_digest(cells: Mapping[str, Sequence[str]]) -> str:
    """The server's digest of a validated text submission.

    Sorted question keys, each question's selections in the order given.
    Computed HERE and never accepted from a caller: it is what makes "same id,
    different payload" a conflict instead of a silent second answer. Images are
    not part of a held submission in this build (they keep the live path), so
    the image list is the constant empty one — spelled, so a later build that
    adds them changes the digest of image submissions only.
    """
    canonical = json.dumps(
        {
            "answers": {str(key): [str(item) for item in cells[key]] for key in sorted(cells)},
            "images": [],
        },
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _first_answered(events: Sequence[Mapping[str, Any]], ask_id: str) -> Mapping[str, Any] | None:
    for event in events:
        if event.get("kind") == store.EVENT_ANSWERED and str(event.get("ask_id")) == ask_id:
            return event
    return None


#: The ``live_only`` reasons decided before the refusal ladder (see the call site).
_LIVE_ONLY_BEFORE_LADDER = frozenset({"relay", "bridge"})

#: ``find`` for :func:`admit_first_answer`: a FRESH ``(folded record, events)``.
Finder = Callable[[], tuple[Mapping[str, Any] | None, Sequence[Mapping[str, Any]]]]


def admit_first_answer(
    session_directory: Path | str,
    ask_id: str,
    answers: Mapping[str, Sequence[str]],
    *,
    by: Mapping[str, Any],
    now: int,
    find: Finder,
    submission_id: str = "",
    tool_call_id: str = "",
    attachment_refs: Mapping[str, Any] | None = None,
    accept_settled: Callable[[Mapping[str, Any]], bool] | None = None,
    live_only: Callable[[Mapping[str, Any]], str] | None = None,
    before_append: Callable[[], None] | None = None,
    after_append: Callable[[Sequence[Mapping[str, Any]]], None] | None = None,
) -> dict[str, Any]:
    """THE first-answer admission: final fresh read, validate, append — one section.

    Every writer of a first ``answered`` row calls this (the live owner's
    ``AskQueue.respond`` and the saved-first hold), so they agree on the rule and
    on the lock. Returns the queue's own verdict shape:

    * ``{"ok": True, "event": <row>}`` — committed, synced;
    * ``{"ok": True, "replay": True, "delivered": bool}`` — this exact
      submission already won (same id, same payload); nothing appended;
    * ``{"ok": False, "error": <sentence>}`` — the ask's own refusal (unknown,
      settled, expired, partial/unknown cells), with ``code`` for a submission
      conflict or a contended lock;
    * ``{"ok": False, "live_only": <reason>}`` — the caller's ``live_only`` hook
      named a record this door must not hold (a secret, a bridge card); nothing
      was written and the caller keeps its live path.

    ``find`` runs UNDER the lock and must not serve a cached log. The hooks let
    each caller keep its own policy without a second copy of the comparison:
    ``accept_settled`` is the bridge carriage's F5-1 override, ``live_only``
    the hold's eligibility, ``before_append``/``after_append`` the hold's hint
    and index publication (both inside the lock, both file I/O only).

    Raises :class:`SettlementBusy` (contended) and
    :class:`SettlementStorageError` (unwritable/unsynced: UNCONFIRMED after the
    append, repaired by replaying the same ``submission_id``).
    """
    # Function-local: ``asks.queue`` imports this module, and the cell contract
    # must stay the ONE ``_whole_ask_cells`` every answer path shares.
    from local_operator.asks.queue import whole_ask_cells

    directory = Path(session_directory)
    with settlement_lock(directory):
        record, events = find()
        if record is None:
            return {"ok": False, "error": render.refusal_copy(None)}
        winner = _first_answered(events, ask_id)
        if submission_id and store.submission_marker(winner) == submission_id:
            # REPLAY BEFORE THE LADDER: this press already won, so "already
            # answered" would be a lie about the caller's own answer. Compared
            # against the ORIGINAL event — a later revision changes the cells a
            # surface shows, not what this submission was.
            assert winner is not None
            normalised = {str(k): [str(v) for v in (vals or ())] for k, vals in answers.items()}
            if submission_digest(normalised) != str(winner.get("submission_digest") or ""):
                return {"ok": False, "error": render.SUBMISSION_CONFLICT, "code": CODE_CONFLICT}
            # The first attempt may have written its whole line and then failed
            # at the sync (a retryable 503). The line is visible in the page
            # cache, so the replay's 2xx has to establish durability itself.
            sync_log(directory)
            if after_append is not None:
                # The repair half of a replay: a publication lost after the
                # first append is redone before any 2xx is returned.
                after_append(events)
            return {"ok": True, "replay": True, "delivered": bool(record.get("delivered"))}
        if submission_id and winner is not None and record.get("status") in _ANSWERED_STATES:
            # A SAVED answer cannot take over from an ORDINARY first answer that
            # already won (a legacy late answer, or an older client's): the fold
            # reads the FIRST ``answered`` event, so a marked row appended after
            # it would be acknowledged "saved" and then never be the answer, nor
            # be delivered. Replay was settled above; a request with no
            # ``submission_id`` keeps the legacy ladder, and a revision is its
            # own door.
            return {"ok": False, "error": _already_answered(record)}
        held_out = live_only(record) if live_only is not None else ""
        if held_out in _LIVE_ONLY_BEFORE_LADDER:
            # A relay's answer belongs to its ORIGIN's log (never save against
            # the mirror), and a bridge carriage has its own admission rules
            # (F5-1 accepts a first answer over a recorded decline). Both are
            # decided BEFORE the ladder, which would otherwise answer for a
            # door that is not this one's to speak for.
            return {"ok": False, "live_only": held_out}
        refusal = held_winner_refusal(record) or render.refusal_copy(record)
        if refusal and not (accept_settled is not None and accept_settled(record)):
            return {"ok": False, "error": refusal}
        cleaned, map_refusal = whole_ask_cells(record, answers)
        if map_refusal:
            return {"ok": False, "error": map_refusal}
        assert cleaned is not None
        if held_out:
            # AFTER the state and key preflight, so a settled ask or a bad map
            # is refused here in the ask's own words rather than handed to a
            # sensitive live dispatch that would say the same thing later.
            return {"ok": False, "live_only": held_out}
        payload: dict[str, Any] = {
            "v": store.EVENT_SCHEMA,
            "kind": store.EVENT_ANSWERED,
            "ask_id": ask_id,
            "at": now,
            "by": dict(by),
            "answers": cleaned,
        }
        if attachment_refs:
            # REFS ONLY, never base64: the log is one-line rows the fold reads
            # whole on every refresh.
            payload["attachments"] = attachment_refs
        if tool_call_id or record.get("tool_call_id"):
            # The id of the tool call that QUEUED this ask, so a card can link
            # the two; the record's own id is the fallback for an answer given
            # in a later turn.
            payload["tool_call_id"] = str(tool_call_id or record.get("tool_call_id") or "")
        if submission_id:
            payload["submission_id"] = submission_id
            payload["submission_digest"] = submission_digest(cleaned)
        if before_append is not None:
            before_append()
        if not append_settled(directory, payload):
            raise SettlementStorageError("the answer could not be recorded")
        if after_append is not None:
            after_append([*events, payload])
        return {"ok": True, "event": payload}


def settle_terminal(
    session_directory: Path | str,
    decide: Callable[[], tuple[dict[str, Any] | None, dict[str, Any] | None]],
    *,
    not_recorded: str,
) -> dict[str, Any] | None:
    """The same critical section for a NON-answer terminal row.

    ``decide`` runs under the lock on a fresh read and returns ``(payload,
    refusal)``: exactly one is set. Returns the refusal (the queue's verdict
    shape) or ``None`` once the row is appended and synced. Decline, dismiss and
    both withdrawals — live and cold — settle through here, so none of them can
    report success after a saved answer won. ``not_recorded`` is the caller's
    own existing sentence for a failed append.
    """
    directory = Path(session_directory)
    try:
        with settlement_lock(directory):
            payload, refusal = decide()
            if refusal is not None:
                return refusal
            assert payload is not None
            if not append_settled(directory, payload):
                return {"ok": False, "error": not_recorded}
            return None
    except SettlementBusy:
        return busy_refusal()
    except SettlementStorageError:
        return {"ok": False, "error": not_recorded}


# ---------------------------------------------------------------------------
# The delivery hint
# ---------------------------------------------------------------------------


def _sync_directory(directory: Path) -> None:
    """``fsync`` a directory entry where the platform has one (not Windows)."""
    if os.name == "nt":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def install_hint(config_dir: Path | str, session_id: str) -> None:
    """Create and sync the empty hint. Raises :class:`SettlementStorageError`.

    BEFORE the marked append, under the same lock: a crash after it and before
    the append leaves a hint with no hold (harmless — one log read clears it);
    the other order would leave a hold nothing can find without a fleet scan.
    """
    path = store.delivery_hint_path(config_dir, session_id)
    if path is None:
        raise SettlementStorageError("not a session id")
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        _sync_directory(path.parent)
    except OSError as error:
        raise SettlementStorageError(str(error)) from error


def remove_hint(config_dir: Path | str, session_id: str) -> None:
    """Drop the hint. Idempotent; best-effort (a stale hint costs one log read)."""
    path = store.delivery_hint_path(config_dir, session_id)
    if path is None:
        return
    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError:
        logger.debug("ask holds: could not remove %s", path, exc_info=True)


def owed_holds(
    events: Sequence[Mapping[str, Any]], now: int, present_ids: Any = ()
) -> list[dict[str, Any]]:
    """The folded records that are SAVED and not yet consumed (see ``store.is_held``)."""
    return [
        record
        for record in store.fold(events, now, present_ids=present_ids)
        if store.is_held(record)
    ]


def settle_hint(
    config_dir: Path | str,
    session_id: str,
    *,
    present_ids: Callable[[Sequence[Mapping[str, Any]]], Any] | None = None,
) -> bool:
    """Clear the hint when PROOF says nothing is owed. True when it is gone.

    Proof is one of two facts, read under the lock: the log holds no marked
    answer at all (a hint installed for an admission that then refused), or —
    only for a caller that can read the transcript (``present_ids``, the
    owner's ``has_entry``) — every marked answer's ``ask-response-<id>`` row is
    durable. A caller with no transcript can never prove delivery, so it leaves
    a hint with any marked answer in place. Contention or an unreadable log
    leaves the hint: it is cheaper to look again than to forget a hold.
    """
    if not store.has_delivery_hint(config_dir, session_id):
        return True
    directory = store.session_dir(config_dir, session_id)
    if not directory.is_dir():
        # Explicit deletion took the conversation; nothing can be owed to it.
        remove_hint(config_dir, session_id)
        return True
    try:
        with settlement_lock(directory):
            events = store.read_events(directory, strict=True)
            marked = any(
                event.get("kind") == store.EVENT_ANSWERED and store.submission_marker(event)
                for event in events
            )
            if marked:
                if present_ids is None:
                    return False
                if owed_holds(events, store.now_ms(), present_ids(events)):
                    return False
            remove_hint(config_dir, session_id)
            return True
    except (SettlementBusy, OSError):
        return False


# ---------------------------------------------------------------------------
# The index publication
# ---------------------------------------------------------------------------


def publish_ask_row(
    config_dir: Path | str,
    session_id: str,
    events: Sequence[Mapping[str, Any]],
    now: int,
    *,
    folded_size: int | None = None,
) -> None:
    """Publish the committed fold into the index. Lock held by the caller.

    ``folded_size`` is the byte length of the log that ``events`` was folded
    from. The entry is signed only when the log STILL has exactly that size
    (the log is append-only, so equal size is equal bytes, and the signature is
    taken from the same ``stat``): a writer outside the settlement lock
    (enqueue, context) that appended after the read leaves the entry unsigned,
    which every reader treats as dirty and re-folds. Signing a fresh stat of a
    log this fold did not see would vouch for rows it never contained.

    The cold publisher has no transcript, so it must not call
    ``AskQueue(None)._refresh()``, which would compute every sibling's
    ``delivered`` from a transcript it does not have and erase proven delivery.
    It folds the whole committed log through ``store.refold_rows`` instead,
    which keeps a prior ``delivered: true`` and the owner-counted card context,
    and keeps ``cwd``. A missing or unreadable entry is reconstructed from the
    log.

    Raises :class:`SettlementStorageError` when the entry cannot be written —
    before the ACK, so the press is reported unconfirmed and its replay repairs.
    """
    directory = store.session_dir(config_dir, session_id)
    try:
        entry = store._parse_entry_file(store.entry_path(config_dir, session_id))  # noqa: SLF001
        prior = store._entry_asks(entry or {})  # noqa: SLF001
        # THE WHOLE DIRTY FOLD, not this one ask: the entry is stamped below with
        # the log's CURRENT signature, which tells every reader "this snapshot
        # already reflects the whole log". If an earlier hold's index write
        # failed, a sibling still reading ``open`` here would be vouched for
        # wrongly. ``refold_rows`` keeps what only the owner knows (proven
        # ``delivered``, the card-context pair, relay rows); a prior row the
        # fold no longer produces is kept as it was.
        folded = store.refold_rows(events, now, prior)
        by_id = {str(row["ask_id"]): row for row in folded}
        rows = [by_id.pop(str(row.get("ask_id")), dict(row)) for row in prior]
        rows.extend(by_id.values())
        signature = store.log_signature(directory)
        if folded_size is None or signature is None or signature[0] != folded_size:
            signature = None
        store.write_entry(
            config_dir,
            session_id,
            cwd=str((entry or {}).get("cwd") or ""),
            asks=rows,
            log_signature=signature,
        )
        if store._DIR_CACHE is not None:  # noqa: SLF001
            store._DIR_CACHE.invalidate(store.entry_path(config_dir, session_id))  # noqa: SLF001
    except OSError as error:
        raise SettlementStorageError(str(error)) from error


# ---------------------------------------------------------------------------
# The hold: the cold, owner-free door
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Hold:
    """What :func:`hold_first_answer` decided.

    ``outcome`` is ``held`` (saved, owner has not consumed it), ``delivered``
    (a replay whose response row is proven durable), ``refused`` (``error`` is
    the ask's own sentence; ``code`` set for a submission conflict) or
    ``live_only`` (``reason`` says why this ask must keep the live path; nothing
    was written).
    """

    outcome: str
    error: str = ""
    code: str = ""
    reason: str = ""


def hold_ineligible(record: Mapping[str, Any]) -> str:
    """Why this ask must NOT be saved-first, or ``""`` (design §3).

    Classified from the LOG's own record, never from a request body or a cached
    frame. A secret's value has no durable form a successor owner could read
    (the live owner swaps it for a credential key before the queue sees it), so
    a submission touching one is live-only as a whole; a bridge/site card
    (``question_id``) is decided only through its signed door; a consent ask is
    answered through the attested path, and a saved answer is never consent.
    """
    if isinstance(record.get("relay"), Mapping):
        return "relay"
    questions = [q for q in (record.get("questions") or ()) if isinstance(q, Mapping)]
    if any(str(question.get("question_id") or "") for question in questions):
        return "bridge"
    if any(question.get("secret") for question in questions):
        return "secret"
    if isinstance(record.get("consent"), Mapping):
        return "consent"
    return ""


def hold_first_answer(
    config_dir: Path | str,
    session_id: str,
    ask_id: str,
    answers: Mapping[str, Sequence[str]],
    *,
    submission_id: str,
    now_ms: int | None = None,
) -> Hold:
    """SAVE a whole first ordinary answer with no owner involved (design §1–§2).

    Synchronous file I/O on one session; run it off the event loop. Never
    creates a missing session, never follows a name that is not a session id.
    Stamped ``unverified``: a saved answer settles the ask and is never
    delete/move consent, whatever capability the saving process holds.

    Raises :class:`SettlementBusy` and :class:`SettlementStorageError`; both
    are retryable with the SAME ``submission_id``.
    """
    root = Path(config_dir)
    directory = store.session_dir(root, session_id)
    if store.delivery_hint_path(root, session_id) is None:
        return Hold("refused", error=render.refusal_copy(None))
    # ``Path.is_dir`` / ``Path.exists`` read EVERY stat error as "absent" on
    # Python 3.14, which would tell the client its ask is gone on a retryable
    # EIO. Only "not found" is absence; any other error is a storage fault.
    try:
        if not stat.S_ISDIR(os.stat(directory).st_mode):
            return Hold("refused", error=render.refusal_copy(None))
    except (FileNotFoundError, NotADirectoryError):
        return Hold("refused", error=render.refusal_copy(None))
    except OSError as error:
        raise SettlementStorageError(str(error)) from error
    now = now_ms if now_ms is not None else store.now_ms()

    delivered_proof: list[bool] = []
    folded_bytes: list[int] = []  # [event count, byte length] of the last read

    def find() -> tuple[Mapping[str, Any] | None, Sequence[Mapping[str, Any]]]:
        # A read or stat ERROR is the same storage fault as an unreadable log:
        # one retryable 503 at the route, never a 500 (and never an ``open`` ask).
        try:
            return _find()
        except SettlementStorageError:
            raise
        except OSError as error:
            raise SettlementStorageError(str(error)) from error

    def _find() -> tuple[Mapping[str, Any] | None, Sequence[Mapping[str, Any]]]:
        try:
            os.stat(store.asks_log_path(directory))
        except FileNotFoundError:
            folded_bytes[:] = []
            return None, []
        # STRICT: an unreadable or torn log is a storage fault, never an
        # ``open`` ask to save against and never "no such ask".
        log = store.read_complete_log(directory)
        if log is None:
            raise SettlementStorageError("the ask log is not completely readable")
        events, read_bytes = log
        # The byte length of what this fold is built from, so the publication
        # can sign exactly that (see ``publish``).
        folded_bytes[:] = [len(events), read_bytes]
        entry = store.read_entry(root, session_id)
        prior = {
            str(row.get("ask_id")): row for row in store._entry_asks(entry or {})
        }  # noqa: SLF001
        record = next(
            (item for item in store.fold(events, now) if str(item.get("ask_id")) == ask_id),
            None,
        )
        delivered_proof[:] = []
        if record is not None and (prior.get(ask_id) or {}).get("delivered"):
            # The owner's own proof (it writes ``delivered`` from a durable
            # row): what turns a replay's 202 into the 200.
            record = {**record, "delivered": record.get("status") != store.STATUS_OPEN}
            delivered_proof.append(bool(record["delivered"]))
        return record, events

    def publish(events: Sequence[Mapping[str, Any]]) -> None:
        # The bytes ``events`` stand for: what was read, plus our own row when
        # this publication follows our append. Anything else is unidentified.
        size: int | None = None
        if len(folded_bytes) == 2:
            extra = len(events) - folded_bytes[0]
            if extra == 0:
                size = folded_bytes[1]
            elif extra == 1:
                size = folded_bytes[1] + len(encode_row(events[-1]))
        publish_ask_row(root, session_id, events, now, folded_size=size)

    def before_append() -> None:
        install_hint(root, session_id)

    def republish(events: Sequence[Mapping[str, Any]]) -> None:
        # A replay repairs BOTH halves a crash can lose after the append — but
        # not the hint of an answer the owner already proved delivered: that
        # would re-arm delivery (and a cold engage) for nothing owed. A hint a
        # sibling still needs is never touched here either way.
        if not (delivered_proof and delivered_proof[0]) and not store.has_delivery_hint(
            root, session_id
        ):
            install_hint(root, session_id)
        publish(events)

    verdict = admit_first_answer(
        directory,
        ask_id,
        answers,
        by=by_record(UNVERIFIED),
        now=now,
        find=find,
        submission_id=submission_id,
        live_only=hold_ineligible,
        before_append=before_append,
        after_append=republish,
    )
    if verdict.get("ok"):
        if verdict.get("replay") and verdict.get("delivered"):
            return Hold("delivered")
        return Hold("held")
    if verdict.get("live_only"):
        return Hold("live_only", reason=str(verdict["live_only"]))
    return Hold(
        "refused", error=str(verdict.get("error") or ""), code=str(verdict.get("code") or "")
    )


__all__ = [
    "CODE_BUSY",
    "CODE_CONFLICT",
    "CODE_DELIVERED",
    "CODE_HELD",
    "Hold",
    "SETTLEMENT_CAPABILITY",
    "SETTLE_LOCK_NAME",
    "SettlementBusy",
    "SettlementStorageError",
    "admit_first_answer",
    "append_settled",
    "busy_refusal",
    "held_winner_refusal",
    "hold_first_answer",
    "hold_ineligible",
    "install_hint",
    "owed_holds",
    "publish_ask_row",
    "remove_hint",
    "settle_hint",
    "settlement_lock",
    "submission_digest",
]
