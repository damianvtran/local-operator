"""The durable ask log and its derived index.

WHY THIS MODULE EXISTS (design ``docs/design/ask-nonblocking.md`` §2.2). A
queued ask has to survive a runtime death, be answerable from a surface that has
no runtime, and be delivered exactly once by whichever runtime boots next. Three
properties follow, and each one dictates a shape:

* **Truth: ``<config_dir>/sessions/<sid>/asks.jsonl``, append-only.**
  The writers are several processes and not all of them hold the transcript
  lease (a desktop server, the phone daemon, ``lop`` in another terminal), so
  the log is append-only events under ``O_APPEND`` plus a bounded ``LOCK_NB``
  flock — the ``session/runtime/inbox.py`` discipline, for the same reason: on
  macOS/BSD a blocking flock makes ``close()`` block too, and a lock held by an
  unrelated process must never freeze a surface that is painting.
* **Status is a PURE FOLD of ``(events, now)``**, with no ``timed_out`` event.
  A written timeout would race the answer it is deciding against; a fold has
  exactly one answer for every input and no write to lose in a crash.
* **The index is derived and self-healing** (``<config_dir>/asks/<sid>.json``),
  the ``wakes/store.py`` contract exactly: corrupt or unknown-schema ⇒ absent,
  and any writer recomputes it from the log, so last-write-wins is safe.

**Reader tolerance is not optional.** The tick that reads this file runs every
60 s beside a writer, so a torn final line (a crash mid-``write``) must be
skipped rather than fatal — the same rule ``inbox._parse`` applies. And the
index lives OUTSIDE the session directory (a flat ``asks/`` directory, one file
per session with anything to show), so the cross-session view is
O(sessions-with-asks) rather than a scan of every session directory; the price
is that the session directory's own cleanup guards do not cover it, which is why
:func:`read_index` sweeps (see :func:`entry_is_stale`) and
``session/cleanup.py`` deletes the entry beside the directory it reaps.

**This module must stay stdlib-only.** Its readers include the aggregate list
view and the cleanup sweep, both of which run where the harness must not be
loaded. Import nothing from ``local_operator`` here —
``tests/unit/test_import_graph.py`` pins that in a fresh interpreter.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from local_operator.asks.surfaces import weakest_surface

if TYPE_CHECKING:
    from local_operator.stat_cache import StatDirCache

logger = logging.getLogger(__name__)

# Lazily constructed so importing ``asks.store`` keeps its exact module-scope
# import closure pinned by ``tests/unit/test_import_graph.py``.
_DIR_CACHE: "StatDirCache[dict[str, Any]] | None" = None
_DIR_CACHE_LOCK = threading.Lock()


def _dir_cache() -> "StatDirCache[dict[str, Any]]":
    global _DIR_CACHE
    cache = _DIR_CACHE
    if cache is None:
        with _DIR_CACHE_LOCK:
            cache = _DIR_CACHE
            if cache is None:
                from local_operator.stat_cache import StatDirCache

                cache = StatDirCache(maxsize=1024)
                _DIR_CACHE = cache
    return cache


#: The event log inside ``sessions/<id>/``.
ASKS_LOG_NAME = "asks.jsonl"

#: Subdirectory of the config dir holding one ``<session_id>.json`` per session
#: with anything to show. Flat, not nested under ``sessions/``: see the module
#: docstring for why the index deliberately does not live with the transcript.
ASKS_DIRNAME = "asks"

#: The session-directory root, needed by the staleness sweep (an entry whose
#: session directory is gone is an orphan) and by nothing else here.
SESSIONS_DIRNAME = "sessions"

#: Bumped only on an incompatible change to the entry shape. A reader skips an
#: entry whose schema it does not understand (the owning session rewrites it on
#: its next reconcile, so the bump heals like a deleted file).
INDEX_SCHEMA = 1

#: The event schema version, carried on every row.
EVENT_SCHEMA = 1

EVENT_QUEUED = "queued"
EVENT_ANSWERED = "answered"
EVENT_DECLINED = "declined"
EVENT_DISMISSED = "dismissed"
#: THE REVISION EVENT (design §10, #1936). It exists ONLY to SUPERSEDE an
#: already-recorded, not-yet-delivered answer: :func:`fold` keeps status,
#: ``answered_at`` and ``answered_by`` from the FIRST ``answered`` row and takes
#: the effective ``answers`` from the LATEST ``revised`` one — except that
#: ``answered_by.surface`` becomes the WEAKEST across the answer and every
#: revision (``asks.surfaces.weakest_surface``), so a revision can never inherit
#: a more trusted label than its own write had. A revision that
#: arrives before any answer is recorded degrades to a plain ``answered`` and
#: never writes this kind (see ``AskQueue.revise``), so every ``revised`` row has
#: an ``answered`` row to supersede — the fold never honours a revision alone.
EVENT_REVISED = "revised"

#: THE WITHDRAWAL EVENT (design §12). Agent-authored: the asker retracting a
#: question it no longer needs answered. Terminal-on-write like ``dismissed``,
#: with ONE carve-out spelled in :func:`fold`: every user-act terminal row
#: present (``answered``, ``declined``, ``dismissed``) outranks a later
#: ``withdrawn`` — the user's own acts are never overridden by the asker's
#: retraction. Unknown to builds older than this one, deliberately: an old fold
#: skips a kind it does not branch on (the store's "corrupt or unknown ⇒
#: tolerated" contract), so a log carrying these rows stays readable
#: everywhere.
EVENT_WITHDRAWN = "withdrawn"

#: THE RELAY EVENTS (issue #2520). A watcher session W that re-raises another
#: session S's pending ask records a REFERENCE here rather than a copy: ``S``'s
#: log stays the single source of truth and W's row status is DERIVED from it
#: (``AskQueue._apply_relay_derivation``), so one answer settles both by
#: construction.
#:
#: * :data:`EVENT_RELAYED` is appended to the WATCHER's log and names ``(
#:   session_id, ask_id)`` in the ORIGIN's log. Its own ``ask_id`` is the relay's
#:   new id in W.
#: * :data:`EVENT_RELAY_SURFACED` is appended to the ORIGIN's log so S can show
#:   "also raised in W". Its ``ask_id`` is the ORIGIN's ask; ``by`` names the
#:   watcher and the relay row. It never changes S's fold (it is not a status
#:   event), which is why the source of truth stays S's own rows.
#:
#: Both are ADDITIVE under this module's "unknown kind is ignored" contract
#: (stated at :data:`EVENT_WITHDRAWN`): an older fold skips a kind it does not
#: branch on, so a log carrying these rows stays readable everywhere. The relay
#: row itself is only produced by a fold that knows the kind — which is the
#: correct degradation, because an old reader cannot derive a status it has no
#: origin-reader for.
EVENT_RELAYED = "relayed"
EVENT_RELAY_SURFACED = "relay-surfaced"

#: FOLDED CONTEXT (``asks/dedupe.py``): a same-topic ``notify`` update that was
#: NOT posted as its own inbox item because this ask already notifies the
#: operator — its title and body ride the ask instead, so the operator reads
#: them with the question. Not a status event: it never changes the fold's
#: status, so the update settles exactly when the ask settles, and an older
#: fold that does not know the kind ignores it (the additive contract above).
#: Carries ``title``, ``body`` and ``source`` (``notify`` for a suppressed
#: call, ``merged`` for an earlier update folded on ask) plus ``item_id`` for
#: the merged case.
EVENT_CONTEXT = "context"

#: HOST-FILED CONSENT (``hub_org.consent``; agent org-hub pulls). A ``queued``
#: event may carry a ``consent`` mapping that ONLY host code writes
#: (``AskQueue.enqueue(consent=...)`` is keyword-only, the model's ``ask`` path
#: never passes it, and ``_question_shape`` drops unknown question keys), naming
#: the account write an affirmative answer authorises: ``{"op": "hub_pull",
#: "tenant", "kinds", "affirm"}``. The grant is SINGLE USE: the session appends
#: this event when it spends the answer, and the fold publishes
#: ``consent_used`` so a second org_pull, a restart or a re-fold cannot spend the
#: same yes twice. Additive under the unknown-kind contract above: an older fold
#: ignores both the key and the event.
EVENT_CONSENT_USED = "consent-used"

#: Caps on folded context, so a chatty agent cannot grow one ask's row on every
#: surface without bound: the newest entries win, each body truncated to the
#: notify store's own body cap.
CONTEXT_MAX_ENTRIES = 5
CONTEXT_BODY_MAX = 4000

#: Every status a folded ask can hold (design §2.2, §4).
STATUS_OPEN = "open"
STATUS_ANSWERED = "answered"
STATUS_DECLINED = "declined"
STATUS_TIMED_OUT = "timed_out"
STATUS_LATE = "late"
STATUS_DISMISSED = "dismissed"
STATUS_WITHDRAWN = "withdrawn"
STATUS_EXPIRED = "expired"

#: The statuses whose transcript row(s) are still injected; a `dismissed`,
#: `withdrawn` or `expired` ask injects NOTHING and must never attempt a
#: delivery (else ``reconcile`` loops forever on a row it can never write).
INJECTING_STATUSES = frozenset({STATUS_ANSWERED, STATUS_DECLINED, STATUS_TIMED_OUT, STATUS_LATE})

#: THE OUTSTANDING SET — the asks still waiting on the user, and so the asks
#: every surface must agree are live: ``open`` alone (nothing has happened to it
#: yet). An ask SETTLES the moment the AGENT is told something, not only when
#: the user acts (#2388): ``timed_out`` (its deadline fired and the agent got the
#: notice and moved on), ``answered``/``declined``/``late`` (the user responded),
#: ``dismissed`` (the user put a timed-out ask away), ``withdrawn`` (the asker
#: retracted the question — design §12) and ``expired`` (past the 7-day window,
#: injects nothing). A timed-out ask stays SHOWN as a settled receipt and the
#: queue still attributes a late answer (``respond`` → ``late``), but no surface
#: offers one (D10) and none counts it as owed.
#:
#: ONE AUTHORITY, deliberately. Before this constant the same rule was spelled
#: in four places — ``ask_wire``'s tally, ``AskQueue.projection``'s ordering,
#: the TUI's ``_ANSWERABLE`` and the TUI app's ``_open_ask_rows`` — and they
#: drifted apart, which is how the surfaces published a count the bar did not
#: show. Anything that needs "is this ask still outstanding" reads THIS set (or
#: :func:`is_outstanding`); nothing re-lists the statuses.
OUTSTANDING_STATUSES = frozenset({STATUS_OPEN})

#: THE LAPSED SET — asks SETTLED BY THEIR DEADLINE. Still shown and still
#: dismissible, and the queue still takes a late answer (through chat), but no
#: surface offers one (decision D10), and ``asks.lapsed_visible_for`` decides how
#: long such a row stays shown (D6). DISJOINT from :data:`OUTSTANDING_STATUSES`
#: (#2388): a lapsed ask is never in the wire tally ``asks_open``. An index row
#: still written ``open`` past ``expires_at`` is re-derived to ``timed_out`` by
#: the readers before this is asked.
LAPSED_STATUSES = frozenset({STATUS_TIMED_OUT})

#: Row-id prefixes. The transcript row id IS the delivery marker (per
#: ``(ask_id, kind)``), so idempotence is structural rather than a boolean that
#: a crash can lose.
RESPONSE_ROW_PREFIX = "ask-response-"
TIMEOUT_ROW_PREFIX = "ask-timeout-"
#: The one-line note the WATCHER session gets when its relay settles (#2520).
#: Its own prefix so ``has_entry`` can tell the three ask-engine rows apart and
#: so the note can never be mistaken for a response row belonging to the relay
#: id (the relay's model was told nothing; the note is about the ORIGIN).
RELAY_ROW_PREFIX = "ask-relay-"
#: The DISPLAY-ONLY row the asker's own retraction writes
#: (``ask_withdraw``, reason ``moot``). No reconcile owns it and
#: :func:`expected_row_ids` never names it: a withdrawal delivers nothing to the
#: model, so it owes no row. Its own prefix, not ``ask-response-``, because the
#: response prefix is the delivery marker every reader treats as "an answer
#: arrived" — a withdrawn ask that carried one would be read as answered by the
#: dedupe in ``AskQueue`` alone.
WITHDRAWN_ROW_PREFIX = "ask-withdrawn-"

#: How long past its deadline an ask can still be answered and ATTRIBUTED, and
#: how long a timeout notice or response is still worth injecting. Defined HERE
#: (the leaf module) because the FOLD needs it; ``asks/policy.py`` re-exports it
#: so callers have one import for the policy and this module keeps an empty
#: local-import closure (module docstring; pinned by test_import_graph).
LATE_WINDOW_S = 7 * 24 * 3600

#: ``asks.lapsed_visible_for`` (decisions D6/D7): how long a LAPSED ask stays
#: SHOWN once its deadline passes, by choice, in seconds measured from
#: ``expires_at``. DISPLAY ONLY: the fold's late window above and the index's
#: sweep (:func:`entry_is_stale`) stay at 7 d, because they decide what the
#: agent is told and whether a stopped session's row still exists — and a
#: display preference must change neither. Settled rows (answered, declined,
#: late, withdrawn) keep the 7 d horizon whatever this says; an answered ask's
#: ``expires_at`` is its old deadline, so "at expiry" would otherwise delete
#: answer receipts. The registry (``settings_io``) carries the default as a
#: literal and ``tests/unit/test_settings_io.py`` pins it to this constant.
DEFAULT_LAPSED_VISIBLE_FOR = "7d"
LAPSED_VISIBLE_FOR_S: dict[str, int] = {
    "at_expiry": 0,
    "1h": 3600,
    "24h": 24 * 3600,
    # The 7 d choice IS the late window, not a second number that could drift.
    "7d": LATE_WINDOW_S,
}
DEFAULT_LAPSED_VISIBLE_MS = LAPSED_VISIBLE_FOR_S[DEFAULT_LAPSED_VISIBLE_FOR] * 1000

_MILLIS = 1000


def now_ms() -> int:
    return int(time.time() * _MILLIS)


def new_ask_id(existing: Iterable[str] = ()) -> str:
    """A short, session-unique ask handle (``a-3f9c``).

    Session-unique rather than globally unique: the id names an ask within the
    session whose surfaces show it, and the transcript row that carries it lives
    in that session. Four hex characters over at most ``OPEN_ASK_CAP`` live asks
    makes a collision vanishingly unlikely, and the loop makes it impossible.
    """
    taken = {str(x) for x in existing}
    for _ in range(64):
        candidate = f"a-{secrets.token_hex(2)}"
        if candidate not in taken:
            return candidate
    raise RuntimeError("could not allocate a unique ask id")


# ---------------------------------------------------------------------------
# The log
# ---------------------------------------------------------------------------


def session_dir(config_dir: Path | str, session_id: str) -> Path:
    return Path(config_dir) / SESSIONS_DIRNAME / session_id


def asks_log_path(session_directory: Path | str) -> Path:
    return Path(session_directory) / ASKS_LOG_NAME


_O_BINARY = getattr(os, "O_BINARY", 0)

#: Bounded retry when another writer holds the lock. Deliberately small: the
#: append below is ``O_APPEND`` on a line-sized write (atomic on every platform
#: we run on), so a contended writer proceeds unlocked rather than waiting.
_LOCK_ATTEMPTS = 20
_LOCK_RETRY_S = 0.005


class _NonBlockingLock:
    """``LOCK_EX | LOCK_NB`` with a bounded retry, or nothing at all.

    Mirrors ``session/runtime/inbox.py``'s helper deliberately rather than
    importing it: this module must stay stdlib-only (see the module docstring)
    and that one carries a ``local_operator.procstate`` import. The trade is
    the same one it documents — the lock protects the read-then-rewrite in a
    drain, and for a writer it is belt-and-braces over the atomic append.
    """

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self.acquired = False

    def __enter__(self) -> "_NonBlockingLock":
        if os.name == "nt":
            return self
        import fcntl

        for attempt in range(_LOCK_ATTEMPTS):
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.acquired = True
                return self
            except OSError:
                if attempt == _LOCK_ATTEMPTS - 1:
                    break
                time.sleep(_LOCK_RETRY_S)
        logger.debug("ask log lock contended; proceeding on the atomic append")
        # TB-10: this branch is the WRITE path's reading — a single O_APPEND
        # line write is atomic, so proceeding unlocked cannot interleave a
        # line. Callers whose DECISION needs the lock (the keyed bridge door)
        # check ``acquired`` and refuse instead (fail closed).
        return self

    def __exit__(self, *_exc: object) -> None:
        if not self.acquired or os.name == "nt":
            return
        import fcntl

        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        except OSError:
            pass


def append_flags() -> int:
    """The append flags every asks-log WRITER opens with (TB-15, PR #2378).

    Public so the keyed bridge door opens the ONE log the same way
    ``append_event`` does — including ``O_BINARY``, which the reader tolerates
    but the single-writer discipline should not have to.
    """

    return os.O_CREAT | os.O_WRONLY | os.O_APPEND | _O_BINARY


def append_event(session_directory: Path | str, event: Mapping[str, Any]) -> bool:
    """Append one event row. True when it was written.

    ``O_APPEND`` with ONE ``write()`` per row, so concurrent writers interleave
    whole lines rather than overwriting each other at a shared offset.
    """
    directory = Path(session_directory)
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.warning("could not create %s for an ask event", directory, exc_info=True)
        return False
    payload = json.dumps(dict(event), separators=(",", ":"), sort_keys=True).encode() + b"\n"
    try:
        fd = os.open(asks_log_path(directory), append_flags(), 0o600)
    except OSError:
        logger.warning("could not open the ask log in %s", directory, exc_info=True)
        return False
    try:
        with _NonBlockingLock(fd):
            os.write(fd, payload)
        return True
    except OSError:
        logger.warning("ask-log append failed in %s", directory, exc_info=True)
        return False
    finally:
        os.close(fd)


def read_events(session_directory: Path | str, *, strict: bool = False) -> list[dict[str, Any]]:
    """Every readable event, in write order. A torn final line is skipped.

    ``strict`` re-raises an unreadable log (any ``OSError`` but a missing file)
    instead of answering ``[]``: a caller that settles something on "no open
    asks" (the mesh ask forwarder, ``remote_attention.open_ask_notices``) must
    not read a failed read as that answer (PR #3934 review R1-2).
    """
    path = asks_log_path(session_directory)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return []
    except OSError:
        if strict:
            raise
        logger.warning("ask log unreadable at %s", path, exc_info=True)
        return []
    # ONE STRICT STAMP PARSER (mesh-origin-stamp review R3-1): this log carries
    # ``by.mesh_origin`` stamps the fold publishes, so its rows go through the
    # same parser the import downgrade uses; a stamp on a line that parser
    # rejects reads ``verified: false``. Ordinary rows stay tolerant (a torn line
    # is skipped, never fatal: this file is read every minute beside a live
    # writer).
    from local_operator.network.origin import read_jsonl_rows

    events: list[dict[str, Any]] = []
    for payload in read_jsonl_rows(raw):
        if isinstance(payload, dict) and payload.get("ask_id"):
            events.append(payload)
    return events


_ASK_CREATION_KINDS = frozenset({EVENT_QUEUED, EVENT_RELAYED})
_ASK_FOLLOWUP_KINDS = frozenset(
    {
        EVENT_ANSWERED,
        EVENT_DECLINED,
        EVENT_DISMISSED,
        EVENT_REVISED,
        EVENT_WITHDRAWN,
        EVENT_RELAY_SURFACED,
        EVENT_CONTEXT,
        EVENT_CONSENT_USED,
    }
)


def read_complete_events(session_directory: Path | str) -> list[dict[str, Any]] | None:
    """The events of :func:`read_complete_log`, without the byte count."""
    log = read_complete_log(session_directory)
    return None if log is None else log[0]


def read_complete_log(session_directory: Path | str) -> tuple[list[dict[str, Any]], int] | None:
    """Events AND the byte length of the very bytes they were parsed from.

    The length lets a publisher bind an index signature to what it actually
    folded (append-only: a log of that size IS those bytes), instead of
    stamping whatever a later ``stat`` happens to see.

    Evidence for clearing a live queued claim, not the tolerant inbox view.

    Validate and consume the same bytes from one open of the append-only file.
    Writers append a whole LF-terminated row in one write; a complete prefix is
    a point-in-time view, not a promise that another append cannot follow it.
    Never skip a bad row here: older settled rows can otherwise conceal the
    one outstanding ask. Missing/empty is unknown, not a settled queue.
    """
    from local_operator.network.origin import StampLineRejected, parse_stamp_line

    try:
        raw = asks_log_path(session_directory).read_bytes()
    except FileNotFoundError:
        return None
    if not raw.endswith(b"\n"):
        return None

    events: list[dict[str, Any]] = []
    seen: set[str] = set()
    lines = raw.split(b"\n")
    lines.pop()  # The required final LF leaves exactly one empty fragment.
    for line in lines:
        if not line.strip():
            # A whitespace-only line holds no data and so hides nothing; it is
            # what an interrupted saved-first append is repaired into
            # (``admission._neutralise_partial_append``). Any other bad row
            # still refuses the whole log below.
            continue
        try:
            event = parse_stamp_line(line)
        except StampLineRejected:
            return None
        if not isinstance(event, dict):
            return None
        version, at, kind, ask_id = (event.get(key) for key in ("v", "at", "kind", "ask_id"))
        if (
            type(version) is not int
            or version != EVENT_SCHEMA
            or type(at) is not int
            or at <= 0
            or not isinstance(ask_id, str)
            or not ask_id
            or not isinstance(kind, str)
        ):
            return None
        if kind in _ASK_CREATION_KINDS:
            if ask_id in seen:
                return None
            if kind == EVENT_QUEUED:
                # Both queued writers add a positive timeout to the row's
                # creation time (`at`). An impossible deadline is not evidence
                # of expiry, even if the tolerant fold would mark it expired.
                deadline = event.get("expires_at")
                if type(deadline) is not int or deadline <= at:
                    return None
            else:
                origin = event.get("relay")
                if not isinstance(origin, dict) or not all(
                    isinstance(origin.get(key), str) and origin[key]
                    for key in ("session_id", "ask_id")
                ):
                    return None
            seen.add(ask_id)
        elif kind not in _ASK_FOLLOWUP_KINDS or ask_id not in seen:
            return None
        elif kind in {EVENT_ANSWERED, EVENT_REVISED} and not isinstance(event.get("answers"), dict):
            return None
        events.append(event)
    return events, len(raw)


# ---------------------------------------------------------------------------
# The fold
# ---------------------------------------------------------------------------


def response_row_id(ask_id: str) -> str:
    return f"{RESPONSE_ROW_PREFIX}{ask_id}"


def timeout_row_id(ask_id: str) -> str:
    return f"{TIMEOUT_ROW_PREFIX}{ask_id}"


def relay_row_id(ask_id: str) -> str:
    """The watcher's settle note for the relay row ``ask_id`` (#2520).

    The row IS the delivery marker, exactly like the response/timeout rows: a
    relay that settles twice (it cannot, but a crash between hand-off and append
    can re-plan it) is deduped by ``transcript.has_entry`` rather than by a flag
    a crash could lose.
    """
    return f"{RELAY_ROW_PREFIX}{ask_id}"


def withdrawn_row_id(ask_id: str) -> str:
    """The visible row for an ask the AGENT withdrew, or ``""`` for no ask id.

    The same structural marker the other ask rows use, for the same reason: a
    replay of the journal — or a second ``ask_withdraw`` reaching the writer —
    is a constant-time ``transcript.has_entry`` check rather than a duplicate
    line. Unlike those, nothing reconciles this row: the withdrawal is a fact
    the operator reads and the model never sees (``ASK_WITHDRAWN_MESSAGE_TYPE``).
    """
    return f"{WITHDRAWN_ROW_PREFIX}{ask_id}" if ask_id else ""


#: The separator in a MIRROR request id (design §4, "legacy mirror"): the
#: single-slot ``pending_gate``/``pending`` card carries
#: ``"<ask_id>.<qidx>"`` so an old client's per-question answer can be mapped
#: back onto the whole-ask queue. Kept here (the leaf module) because three
#: publishers build it and two answer routes parse it, and a second spelling of
#: the separator is how a mirrored answer would silently stop resolving.
MIRROR_REQUEST_SEPARATOR = "."


def mirror_request_id(ask_id: str, question_index: int = 0) -> str:
    """The legacy single-slot ``request_id`` for one question of a queued ask."""
    return f"{ask_id}{MIRROR_REQUEST_SEPARATOR}{int(question_index)}"


def parse_mirror_request_id(value: str) -> tuple[str, int] | None:
    """``(ask_id, question_index)`` for a mirrored request id, else ``None``.

    ``None`` is the ordinary answer: every request id that is NOT a mirrored
    question id is an approval or a live picker, and the callers fall through to
    the blocking path unchanged. The index is parsed permissively — a malformed
    tail is not a mirrored id rather than an error — because this runs on the
    answer path where the only two outcomes are "route to the queue" and
    "route to the gate".
    """
    raw = str(value or "")
    head, sep, tail = raw.rpartition(MIRROR_REQUEST_SEPARATOR)
    if not sep or not head or not tail:
        return None
    if not tail.isdigit():
        return None
    if not head.startswith("a-"):
        # Ask ids are ``a-<hex>`` (``new_ask_id``). Requiring the prefix keeps a
        # live picker's ``token_hex(8)`` request id — which is also hex digits —
        # from being misread as an ask.
        return None
    return head, int(tail)


#: The operator's reasons for dismissing an ask (design §15): the same two words
#: ``ask_withdraw`` takes, so the vocabulary is one in both directions.
DISMISS_REASONS = ("answered_in_chat", "moot")
DISMISS_REASON_DEFAULT = "moot"


def normalize_dismiss_reason(value: Any) -> str:
    """A recorded reason, or ``moot`` for a missing/unknown one (older clients)."""
    text = str(value or "")
    return text if text in DISMISS_REASONS else DISMISS_REASON_DEFAULT


def expected_row_ids(record: Mapping[str, Any]) -> list[str]:
    """The transcript row ids THIS status requires, in delivery order.

    ``timed_out`` needs the deadline row and nothing else: the notice is what the
    status means, and it is written in its own reconcile (there is no response to
    wait for). A ``late`` ask needs ONE row — the response — because a response row
    for the ask SUPERSEDES its deadline row for good (review round 1, MAJOR 2; the
    per-batch form of the suppression let the contradiction in one reconcile
    later, and §2.3's rule is that the timeout is suppressed for that ask, not
    postponed). That the two rows can both exist is a fact about the LOG, not about
    this status: an ask whose deadline fired while nobody was watching was written
    as ``timed_out`` first, and its answer then arrived as a second reconcile's
    response row — the lead on that response is what tells the model the window had
    closed.

    ``dismissed`` is the ONE settled status that can still require a row, and only
    when the fold says so (``notice_owed``, fork A §14): a dismissal is a view
    action, so an ask put away before its deadline notice was delivered still owes
    that notice. Every other dismissed/withdrawn/expired record needs nothing —
    those are the statuses whose meaning IS "nothing more to deliver".
    """
    ask_id = str(record.get("ask_id") or "")
    status = record.get("status")
    if not ask_id:
        return []
    if status in (STATUS_ANSWERED, STATUS_DECLINED, STATUS_LATE):
        return [response_row_id(ask_id)]
    if status == STATUS_TIMED_OUT:
        return [timeout_row_id(ask_id)]
    if status == STATUS_DISMISSED and record.get("response_owed"):
        # D1 (design §15): a dismissal stamped BEFORE the deadline tells the agent
        # through the same response row a decline uses; the deadline notice is not
        # owed for it (``notice_owed`` needs ``dismissed_at >= expires_at``).
        return [response_row_id(ask_id)]
    if status == STATUS_DISMISSED and record.get("notice_owed"):
        return [timeout_row_id(ask_id)]
    return []


def delivered_hint(
    ask_id: str,
    present_ids: Iterable[str],
    status: str,
    *,
    response_required: bool = False,
) -> bool:
    """Whether the row(s) THIS status requires are DURABLE in the transcript.

    CONSUMPTION, not handoff (design §2.2/§4, amended 2026-10-04): a row is
    present here only once its durable append resolved, and the flag flips at
    that instant — handing a message to a delivery path, scheduling a turn or
    returning from the answering op closes nothing. What is required is
    per-status, straight off the §2.2 delivery table: ``answered``/``declined``/
    ``late`` need the RESPONSE row (for `late` the deadline notice delivers
    nothing — a timed-out ask answered late flips true→false until its row
    lands), ``timed_out`` needs the deadline row, ``dismissed``/``withdrawn``/
    ``expired`` are true when any row was written before, and ``open`` owes
    nothing.

    STICKY by construction otherwise: rows are never deleted from a transcript,
    so once the required row is durable this cannot flip back — the one
    sanctioned exception is the `timed_out`→`late` flip above.
    """
    present = set(present_ids)
    if status == STATUS_DISMISSED and response_required:
        # A PRE-DEADLINE dismissal (D1, design §15) is delivered only by its own
        # response row. Any-row would let a deadline notice that landed first
        # (the timeout-first race) read as "the agent was told".
        return response_row_id(ask_id) in present
    if status in (STATUS_ANSWERED, STATUS_DECLINED, STATUS_LATE):
        # The row that pins what the model was told. A LATE ask's deadline
        # notice is NOT the delivery of its answer; the response is.
        return response_row_id(ask_id) in present
    if status == STATUS_TIMED_OUT:
        return timeout_row_id(ask_id) in present
    if status == STATUS_OPEN:
        return False
    # dismissed / withdrawn / expired (and any status a future fold adds): any
    # row is the delivered fact — this is what keeps an answered ask from
    # flipping back when it folds to `expired` seven days later.
    return response_row_id(ask_id) in present or timeout_row_id(ask_id) in present


def _asks_in_order(events: Sequence[Mapping[str, Any]]) -> list[str]:
    """Ask ids in the order their ``queued`` event was written (log seq)."""
    order: list[str] = []
    seen: set[str] = set()
    for event in events:
        ask_id = str(event.get("ask_id") or "")
        if not ask_id or ask_id in seen:
            continue
        seen.add(ask_id)
        order.append(ask_id)
    return order


def _first(events: Sequence[Mapping[str, Any]], ask_id: str, kind: str) -> dict[str, Any] | None:
    for event in events:
        if event.get("kind") == kind and str(event.get("ask_id")) == ask_id:
            return dict(event)
    return None


def _last(events: Sequence[Mapping[str, Any]], ask_id: str, kind: str) -> dict[str, Any] | None:
    """The LAST event of ``kind`` for ``ask_id`` (log order wins, as it does for
    every other rule here — see the ordering invariant stated at ``fold``).

    Successive revisions are all legal while the delivery window is open, so the
    effective answer is the newest ``revised`` row rather than any of the ones it
    supersedes; a later write cannot be beaten by an earlier reader.
    """
    found: dict[str, Any] | None = None
    for event in events:
        if event.get("kind") == kind and str(event.get("ask_id")) == ask_id:
            found = dict(event)
    return found


class _EventIndex:
    """First and last event per ``(ask_id, kind)``, built in ONE pass.

    WHY. ``fold`` asked :func:`_first`/:func:`_last` up to eight times per ask,
    each a full linear pass over the log, so a fold cost O(asks x events): about
    28 ms per fold on a long-lived session's log (266 asks, 522 events), and the
    fold runs on every queue read and refresh — on the event loop. A watchdog
    sample of that session put 24 of 117 event-loop samples inside those two
    helpers. One pass here makes the fold linear.

    THE SEMANTICS ARE THE HELPERS' EXACTLY, which the parity test pins: the key
    is ``str(event.get("ask_id"))`` (the helpers' coercion — NOT the
    ``or ""`` spelling :func:`_asks_in_order` uses), "first"/"last" mean log
    order, and every lookup returns a fresh ``dict`` copy as the helpers do, so a
    caller mutating its result can never corrupt another lookup.
    """

    __slots__ = ("_first", "_last")

    def __init__(self, events: Sequence[Mapping[str, Any]]) -> None:
        self._first: dict[tuple[str, str], Mapping[str, Any]] = {}
        self._last: dict[tuple[str, str], Mapping[str, Any]] = {}
        for event in events:
            kind = event.get("kind")
            if not isinstance(kind, str):
                # Lookups are always by a string kind, which nothing else can
                # equal; skipping also keeps a hand-edited unhashable ``kind``
                # (a list) from crashing the fold the helpers tolerated.
                continue
            key = (str(event.get("ask_id")), kind)
            self._first.setdefault(key, event)
            self._last[key] = event

    def first(self, ask_id: str, kind: str) -> dict[str, Any] | None:
        event = self._first.get((ask_id, kind))
        return dict(event) if event is not None else None

    def last(self, ask_id: str, kind: str) -> dict[str, Any] | None:
        event = self._last.get((ask_id, kind))
        return dict(event) if event is not None else None


def _attachment_refs(raw: Any) -> dict[str, list[dict[str, Any]]]:
    """The ``attachments`` map of an ``answered`` event, normalised, or ``{}``.

    Reader tolerance, like every reader in this module: a hand-edited or newer
    row whose entries are not the documented shape contributes nothing rather
    than failing the fold -- the fold runs for EVERY ask on every refresh, so one
    malformed cell must not blank the whole surface. A ref without a digest is
    unusable and is dropped; unknown keys on a ref are kept (additive growth).
    """
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for qid, refs in raw.items():
        if not isinstance(refs, (list, tuple)):
            continue
        kept = [
            dict(ref)
            for ref in refs
            if isinstance(ref, Mapping)
            and isinstance(ref.get("attachment"), str)
            and ref["attachment"]
        ]
        if kept:
            out[str(qid)] = kept
    return out


def submission_marker(event: Mapping[str, Any] | None) -> str:
    """The ``submission_id`` a saved-first ``answered`` event carries, or ``""``.

    Tolerant like every reader here: a hand-edited non-string marker is not a
    marker, rather than a fold failure.
    """
    value = event.get("submission_id") if isinstance(event, Mapping) else None
    return value if isinstance(value, str) and value else ""


def is_held(row: Mapping[str, Any]) -> bool:
    """Whether ``row`` is a SAVED answer its owner has not consumed yet.

    The one predicate every retention rule shares (ask-answer-hold §1): a held
    row is never aged out of the index, hidden by a display horizon or cap, or
    reaped with its session — "saved" is a promise that outlives a parked
    owner. Works on a folded record and on a wire/index row alike.
    """
    return (
        bool(submission_marker(row))
        and row.get("status") in (STATUS_ANSWERED, STATUS_LATE)
        and not row.get("delivered")
    )


def fold(
    events: Sequence[Mapping[str, Any]],
    now: int,
    *,
    present_ids: Iterable[str] = (),
    session_id: str = "",
    holds_owed: bool = True,
) -> list[dict[str, Any]]:
    """The ask records a log implies, ordered by log seq (design §2.2).

    ``holds_owed`` is for the ONE reader that can disprove a hold without a
    transcript: a saved late answer stays ``late`` past the window while it is
    owed, and "owed" is normally read from ``present_ids``. A cold reader has
    none, so it would see every saved late answer as owed for ever; the
    cleanup guard instead passes whether the session's delivery hint still
    exists (the hint is cleared only on proof of delivery).

    Total by construction: the precedence table has one answer for every
    ``(events, now)``, so no two readers can disagree about an ask — and the
    answer-vs-deadline race is decided here rather than by which write landed
    first.

    ``withdrawn`` (design §12) is terminal-on-write from the moment it appears,
    with ONE carve-out: every user-act terminal row present (``answered``,
    ``declined``, ``dismissed``) outranks it, in either write order. The asker
    retracts; the user's own acts are never overridden by that retraction — a
    racing withdrawal loses, and only a withdrawn row with no such sibling
    folds to ``withdrawn``. The check sits below every user-act branch (and
    above the deadline branches, which must never judge a retracted ask).
    """
    # ``relay-surfaced`` rows are collected ONCE (one pass) rather than per ask:
    # the fold runs for every ask on every refresh, and an O(n*m) scan here would
    # grow with the number of relays a session has ever seen. Keyed by the
    # ORIGIN ask id, which is the id those rows carry.
    surfaced_by_ask: dict[str, list[dict[str, Any]]] = {}
    context_by_ask: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if event.get("kind") == EVENT_CONTEXT:
            context_by_ask.setdefault(str(event.get("ask_id") or ""), []).append(
                {
                    "title": str(event.get("title") or ""),
                    "body": str(event.get("body") or "")[:CONTEXT_BODY_MAX],
                    "source": str(event.get("source") or "notify"),
                    "at": int(event.get("at") or 0),
                }
            )
            continue
        if event.get("kind") != EVENT_RELAY_SURFACED:
            continue
        by = event.get("by")
        if not isinstance(by, Mapping):
            continue
        surfaced_by_ask.setdefault(str(event.get("ask_id") or ""), []).append(
            {
                "session_id": str(by.get("session_id") or ""),
                "ask_id": str(by.get("ask_id") or ""),
                "at": int(event.get("at") or 0),
            }
        )
    records: list[dict[str, Any]] = []
    index = _EventIndex(events)
    # Materialised once: the held-late rule below asks it per ask, and a caller
    # may hand in a one-shot iterable.
    present_ids = frozenset(present_ids)
    for ask_id in _asks_in_order(events):
        queued = index.first(ask_id, EVENT_QUEUED)
        if queued is None:
            # A relay row has no ``queued`` event by design: the watcher records
            # only the REFERENCE (#2520), because a copy would be a second truth
            # and answering one would never settle the other. Anything else
            # without a ``queued`` row (a truncated log, an answer for an ask
            # whose question is gone) is not reconstructible: skip rather than
            # invent one.
            relayed = index.first(ask_id, EVENT_RELAYED)
            if relayed is None:
                continue
            relay_row = _relay_record(ask_id, relayed, events, session_id=session_id)
            if relay_row is not None:
                records.append(relay_row)
            continue
        answered = index.first(ask_id, EVENT_ANSWERED)
        declined = index.first(ask_id, EVENT_DECLINED)
        dismissed = index.first(ask_id, EVENT_DISMISSED)
        withdrawn = index.first(ask_id, EVENT_WITHDRAWN)
        revised = index.last(ask_id, EVENT_REVISED)
        expires_at = int(queued.get("expires_at") or 0)
        created_at = int(queued.get("at") or 0)
        answered_at = int(answered.get("at") or 0) if answered else 0
        dismissed_at = int(dismissed.get("at") or 0) if dismissed else 0
        window_end = expires_at + LATE_WINDOW_S * _MILLIS

        # A BRIDGE carriage (any question carrying a ``question_id``) is a
        # request whose declined/dismissed rows are same-uid RECORDS, not a
        # human's veto: they carry no answers, and any writer on this account can
        # append one. F6-1: with such a row present, an ``answered`` event that
        # arrived after the window used to fall below the ``declined`` branch and
        # the record read ``declined`` — decline sentence to the model and the
        # surfaces — while its ``answers`` still carried the pick the dispatcher
        # POSTed. The answered event therefore decides the status for a bridge
        # carriage; every ordinary ask keeps the ladder below exactly as it was.
        bridge_carriage = any(
            isinstance(question, Mapping) and str(question.get("question_id") or "")
            for question in (queued.get("questions") or ())
        )
        status: str
        if answered and answered_at <= expires_at:
            # Rule 1 sits ABOVE the view actions on purpose: a dismissal is an
            # action on an ask that already timed out, and it must never swallow
            # an answer that arrived inside the window (design §2.2).
            status = STATUS_ANSWERED
        elif answered is not None and bridge_carriage:
            status = STATUS_LATE if now <= window_end else STATUS_EXPIRED
        elif declined is not None:
            status = STATUS_DECLINED
        elif dismissed is not None:
            status = STATUS_DISMISSED
        elif answered is not None:
            # A HELD LATE ANSWER IS OWED UNTIL CONSUMED (docs/design/
            # ask-answer-hold.md §1, "No delivery TTL"): the operator was told
            # it is saved, so it must not fold to ``expired`` — the one status
            # ``reconcile`` never delivers — merely because its owner stayed
            # parked past the window. Once the response row is durable the
            # ordinary horizon resumes. Unmarked rows keep the ladder exactly.
            owed_hold = bool(
                holds_owed
                and submission_marker(answered)
                and response_row_id(ask_id) not in present_ids
            )
            status = STATUS_LATE if now <= window_end or owed_hold else STATUS_EXPIRED
        elif withdrawn is not None:
            # THE ONE CARVE-OUT IS ABOVE, BY CONSTRUCTION (design §12): every
            # user-act branch (answered in-window, declined, dismissed,
            # answered-late) outranks this one, so a withdrawn row folds to
            # ``withdrawn`` only when the log holds no such row — in either
            # write order. Below it, the deadline branches never run for a
            # retracted ask: ``withdrawn`` is terminal-on-write.
            status = STATUS_WITHDRAWN
        elif expires_at <= now <= window_end:
            status = STATUS_TIMED_OUT
        elif now > window_end:
            status = STATUS_EXPIRED
        else:
            status = STATUS_OPEN

        record: dict[str, Any] = {
            "ask_id": ask_id,
            "session_id": session_id,
            "created_at": created_at,
            "expires_at": expires_at,
            "timeout_s": int(queued.get("timeout_s") or 0),
            "urgent": bool(queued.get("urgent")),
            "tool_call_id": str(queued.get("tool_call_id") or ""),
            "questions": [
                dict(q) for q in (queued.get("questions") or ()) if isinstance(q, Mapping)
            ],
            "status": status,
            "delivered": delivered_hint(
                ask_id,
                present_ids,
                status,
                response_required=bool(dismissed_at and expires_at and dismissed_at < expires_at),
            ),
        }
        if status == STATUS_WITHDRAWN and withdrawn is not None:
            # WHO retired it, when the writer said so: the desktop's approvals
            # batch stamps ``{"surface": "desktop", "via": ...}``, and the card's
            # refusal must name that decision rather than claim the agent
            # withdrew the question (QA Q2). Additive: absent for every other
            # withdrawal, so their records are unchanged.
            withdrawn_by = withdrawn.get("by")
            if isinstance(withdrawn_by, Mapping):
                record["withdrawn_by"] = dict(withdrawn_by)
        if dismissed is not None:
            # A DISMISSAL DOES NOT CANCEL A NOTICE THE MODEL NEVER GOT (fork A,
            # §14). The dismissal is the USER's act on a settled row; the notice is
            # the AGENT's fact ("you have no answer — proceed"), so an ask put away
            # after its deadline, whose deadline row was never written, still owes
            # it. The window is the notice's own: past 7 d the row is as stale as an
            # unanswered deadline's, so a dismissal there owes nothing.
            #
            # ``dismissed_at >= expires_at`` is the rule that makes removing the
            # deadline WAKE row safe (``asks/dismiss.py``): a dismissal is only ever
            # accepted on a lapsed ask, so this can only fail for a hand-written
            # log — and then the dismissal really did arrive before anything was
            # owed, and inventing a notice would be the lie.
            #
            # AND THE FIELD SAYS "A ROW IS STILL OWED", so a notice already durable
            # in the transcript clears it (agent review round 1, MINOR-2): read off
            # the dates alone, ``notice_owed`` stayed True the moment the row landed,
            # while ``expected_row_ids``, the queue's reconcile and every future
            # reader take the field at its word. ``delivered`` is the any-row form
            # (``delivered_hint``): a settled row a dismissal arrived AFTER is the
            # answer the model already has, which the notice's own N8 rule lets
            # stand.
            record["dismissed_at"] = dismissed_at
            # The reason feeds the receipt and the response text; an older client
            # sent none, which reads as ``moot`` (design §15).
            record["dismissed_reason"] = normalize_dismiss_reason(dismissed.get("reason"))
            dismissed_by = dismissed.get("by")
            if isinstance(dismissed_by, Mapping):
                record["dismissed_by"] = dict(dismissed_by)
            # D1: the row a dismissal owes is decided by TIMING, not by reason. One
            # stamped before the deadline owes the response row; at/after it, the
            # §14 notice path below is untouched.
            record["response_owed"] = bool(
                dismissed_at
                and expires_at
                and dismissed_at < expires_at
                and now <= window_end
                and not record["delivered"]
            )
            record["notice_owed"] = bool(
                dismissed_at
                and expires_at
                and dismissed_at >= expires_at
                and now <= window_end
                and not record["delivered"]
            )
        consent = queued.get("consent")
        if isinstance(consent, Mapping):
            # ABSENT, never empty: an ordinary ask keeps its exact record shape.
            record["consent"] = dict(consent)
            record["consent_used"] = index.first(ask_id, EVENT_CONSENT_USED) is not None
        folded = context_by_ask.get(ask_id)
        if folded:
            # ABSENT, never empty (the ``surfaced_in`` rule): an ask with no
            # folded update keeps the exact record shape older builds wrote.
            record["context"] = folded[-CONTEXT_MAX_ENTRIES:]
            # The cap is VISIBLE (review m3): how many older entries it dropped,
            # so a surface can say "+N earlier" instead of losing them silently.
            if len(folded) > CONTEXT_MAX_ENTRIES:
                record["context_dropped"] = len(folded) - CONTEXT_MAX_ENTRIES
        surfaced = surfaced_by_ask.get(ask_id)
        if surfaced:
            # ABSENT, never empty (the ``attachments`` rule below): an ordinary
            # ask's record stays byte-identical, and a reader that has never
            # heard of relays never sees the key.
            record["surfaced_in"] = surfaced
        if answered is not None:
            answers = answered.get("answers")
            record["answers"] = {
                str(k): [str(v) for v in (vals or ())]
                for k, vals in (answers.items() if isinstance(answers, Mapping) else ())
            }
            by = answered.get("by")
            if isinstance(by, Mapping):
                record["answered_by"] = dict(by)
            record["answered_at"] = answered_at
            marker = submission_marker(answered)
            if marker:
                # The saved-first press's id (ask-answer-hold §1). ABSENT for
                # every other answer, so their records stay byte-identical. The
                # digest is deliberately NOT projected: it is the server's
                # replay comparison, not a fact any surface renders.
                record["submission_id"] = marker
            # IMAGE ANSWERS (design: the Other door's attachments). Refs
            # ``{qid: [{"attachment": digest, "mime_type", "bytes"}]}`` into the
            # session's AttachmentStore -- never bytes, because this log is
            # one-line O_APPEND rows that ``fold`` reads whole. Taken from the
            # FIRST ``answered`` event ONLY: a revision (below) replaces the
            # answer TEXT, never the pictures, which are immutable once sent
            # (D5) -- and a ``revised`` event carries no ``attachments`` key at
            # all, so there is nothing to copy from it even by mistake.
            refs = _attachment_refs(answered.get("attachments"))
            if refs:
                record["attachments"] = refs
            if revised is not None:
                # The status and the stamp stay the FIRST answer's (design §10:
                # a revision does not rewrite who answered or when), and so does
                # the attribution save for the weakest-surface rule below; only
                # the ANSWERS move, and only to the newest
                # revision. ``revised_at`` is published beside them so the
                # revision path can name the write it supersedes without a
                # second read of the log.
                record["revised_at"] = int(revised.get("at") or 0)
                replacement = revised.get("answers")
                if isinstance(replacement, Mapping):
                    record["answers"] = {
                        str(k): [str(v) for v in (vals or ())] for k, vals in replacement.items()
                    }
                # ...EXCEPT where the attribution would LAUNDER (agent review
                # round 1, R1-1). Any connection may revise until delivery, so a
                # proved "No, keep it" revised to "Yes" by an unproven dial must
                # not keep the proved label over the unproven words: the guard
                # and the profile classifier read ``answered_by`` as consent.
                # The effective surface is the WEAKEST across the answer and
                # EVERY revision (each row carries the runtime-stamped ``by``),
                # so it is trusted only when every write was. Taking every
                # revision, not just the newest, is deliberately fail-closed.
                # When all writes share one label nothing changes, so design
                # §10 ("a revision does not rewrite who answered") still holds
                # for the honest case.
                if isinstance(by, Mapping):
                    surfaces = [str(by.get("surface") or "")]
                    proofs = {str(by.get("proof") or "")}
                    for event in events:
                        if (
                            event.get("kind") == EVENT_REVISED
                            and str(event.get("ask_id")) == ask_id
                        ):
                            rev_by = event.get("by")
                            rev_map = rev_by if isinstance(rev_by, Mapping) else {}
                            surfaces.append(str(rev_map.get("surface") or ""))
                            proofs.add(str(rev_map.get("proof") or ""))
                    merged = {**dict(by), "surface": weakest_surface(*surfaces)}
                    # ``proof`` (F2, R1-m3) follows the same laundering rule:
                    # it is kept only when EVERY write carried the same one,
                    # so an unproven revision never sits under a signature.
                    if len(proofs) != 1 or "" in proofs:
                        merged.pop("proof", None)
                    record["answered_by"] = merged
                    # THE MESH ORIGIN FOLDS THE SAME WAY (mesh-origin-stamp §2
                    # rule 4, M-8): ``verified`` survives only if EVERY revision
                    # carries a verified stamp from the same device and runtime; a
                    # revision with no stamp at all counts as unverified.
                    first_origin = by.get("mesh_origin")
                    if isinstance(first_origin, Mapping):
                        from local_operator.network.origin import fold_answer_origin

                        revision_origins = [
                            (
                                event.get("by", {}).get("mesh_origin")
                                if isinstance(event.get("by"), Mapping)
                                else None
                            )
                            for event in events
                            if event.get("kind") == EVENT_REVISED
                            and str(event.get("ask_id")) == ask_id
                        ]
                        record["answered_by"]["mesh_origin"] = fold_answer_origin(
                            first_origin, revision_origins
                        )
        records.append(record)
    return records


def _relay_record(
    ask_id: str,
    relayed: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
    *,
    session_id: str,
) -> dict[str, Any] | None:
    """The fold's record for a watcher's relay row (#2520), or ``None``.

    Minimal ON PURPOSE: a relay has no deadline, no questions and no answers of
    its own — those are the ORIGIN's and are filled in by the queue's derivation
    (``AskQueue._apply_relay_derivation``), which is the only reader allowed to
    open another session's log. The base status is ``open`` and the queue
    replaces it from the origin's fold, so an unresolvable reference settles
    rather than lingering as a question nobody can answer.

    THE WATCHER'S OWN SETTLES ARE FOLDED HERE (#2673, R1-2/R1-3), for every
    reader and not just the queue: ``withdrawn`` is the asker retracting its
    relay, ``dismissed`` the user closing a lapsed card. They are LOCAL and are
    the only status this log can state about a relay — ``store.fold`` never
    reads the origin — so without them ``_has_open_asks`` would see a settled
    relay as permanently open and the session directory would never be prunable,
    while ``asks/dismiss.py``'s cold door would disagree with the live one about
    a card the user had already closed. A DISMISSAL OUTRANKS A WITHDRAWAL, the
    same order §12 fixes for an ordinary ask. Both are only the BASE: the
    queue's derivation re-reads the origin on every fold, where a USER ACT
    ORIGIN-side outranks them (``_RELAY_USER_ACT_TERMINALS``).

    A malformed ``relay`` reference contributes no row: the same tolerance the
    module promises every reader, and the honest answer for a hand-edited line.
    """
    ref = relayed.get("relay")
    if not isinstance(ref, Mapping):
        return None
    origin_session = str(ref.get("session_id") or "")
    origin_ask = str(ref.get("ask_id") or "")
    if not origin_session or not origin_ask:
        return None
    record: dict[str, Any] = {
        "ask_id": ask_id,
        "session_id": session_id,
        "created_at": int(relayed.get("at") or 0),
        # No deadline of its own: the ORIGIN owns it (the derivation copies its
        # ``expires_at``), and a relay must never put the watcher's deadline
        # machinery in charge of a question it does not own.
        "expires_at": 0,
        "timeout_s": 0,
        "urgent": False,
        "tool_call_id": "",
        "questions": [],
        "status": STATUS_OPEN,
        "delivered": False,
        "relay": {"session_id": origin_session, "ask_id": origin_ask},
    }
    dismissed = _first(events, ask_id, EVENT_DISMISSED)
    withdrawn = _first(events, ask_id, EVENT_WITHDRAWN)
    if dismissed is not None:
        record["relay_dismissed_at"] = int(dismissed.get("at") or 0)
        record["status"] = STATUS_DISMISSED
    if withdrawn is not None:
        record["relay_withdrawn_at"] = int(withdrawn.get("at") or 0)
        if dismissed is None:
            record["status"] = STATUS_WITHDRAWN
    return record


def is_native_bridge_request(row: Mapping[str, Any]) -> bool:
    """Whether a live or durable row belongs only in the Team Bridge Requests inbox.

    The host-stamped bridge scope distinguishes native requests from browser
    site consent, which also carries a signed question ID. This is only a
    presentation rule: the index, fleet, and decision paths still need the row.
    """
    questions = row.get("questions")
    if not isinstance(questions, (list, tuple)):
        return False
    for question in questions:
        if isinstance(question, Mapping) and question.get("question_id"):
            bridge = question.get("bridge")
            if isinstance(bridge, Mapping) and bridge.get("kind") == "bridge":
                return True
    return False


def is_outstanding(status: Any) -> bool:
    """Whether a folded ask status still wants the user (see
    :data:`OUTSTANDING_STATUSES`).

    Takes the status VALUE rather than a record, because its callers read it off
    a wire row, whose shape is a dict on one surface and a model on another; the
    one thing they share is the status string. A missing/unknown status folds to
    settled — an ask nobody can name is not one a surface may ask the user to
    answer.
    """
    return str(status or "") in OUTSTANDING_STATUSES


def is_lapsed(status: Any) -> bool:
    """Whether a folded ask status is past its deadline with no answer, so
    settled by the deadline alone (see :data:`LAPSED_STATUSES`). Takes the
    status VALUE, for the reason :func:`is_outstanding` gives."""
    return str(status or "") in LAPSED_STATUSES


def lapsed_hidden(
    status: Any, expires_at: int, now: int, lapsed_visible_ms: int = DEFAULT_LAPSED_VISIBLE_MS
) -> bool:
    """Whether a row is past the ``asks.lapsed_visible_for`` window and so is
    no longer SHOWN (decision D6).

    The ONE rule, shared by the index readers (:func:`_shown_rows`) and the
    live projection (``AskQueue.projection``), so the phone's sheet, the
    desktop fleet and a running session's own bar hide a lapsed row at the
    same instant. Strictly past the window, like the 7 d horizon beside it:
    ``now - expires_at > window``. Only a lapsed status qualifies — an open
    ask has not reached its deadline, and a settled one keeps the 7 d horizon.
    """
    if not is_lapsed(status) or not expires_at:
        return False
    return now - int(expires_at) > max(0, int(lapsed_visible_ms))


def dismissed_hidden(
    status: Any,
    dismissed_at: int | None,
    expires_at: int,
    now: int,
    *,
    relay: bool = False,
) -> bool:
    """Whether a DISMISSED row has left every list (decision SA-D8).

    The ONE rule, shared by the index readers (:func:`_shown_rows`) and the live
    projection (``AskQueue.projection``), so the phone's sheet, the desktop
    fleet and a running session's own bar agree about a dismissed row at the
    same instant. TIMING decides, which is what keeps the original
    "put it away" contract beside the new receipt one:

    * **Dismissed BEFORE the deadline** (``dismissed_at < expires_at`` — the
      open-ask dismissal of design §15) is a SETTLED RECEIPT and stays shown for
      the same 7 d horizon an answered row gets, counted from ``expires_at``.
      Strictly past it, like the horizon beside it: ``now - expires_at > 7 d``.
      It deliberately IGNORES ``asks.lapsed_visible_for``: that setting is the
      display window for rows settled by the deadline ALONE, and with
      ``at_expiry`` or an hour it would delete this receipt at (or an hour
      after) the ask's own deadline — shorter than any answered ask's.
    * **Dismissed AT OR AFTER the deadline** keeps leaving every list: that is
      the lapsed row's Dismiss, whose whole effect is to clear the row (design
      §13), and a receipt there would turn it into a relabel.
    * **No ``dismissed_at``** (an index row written by a build before this key)
      is hidden, exactly as today. Absence means the old behaviour: a row that
      cannot prove it was dismissed early has not earned a receipt.
    * **A RELAY row** stays hidden when dismissed. It is a pointer to another
      conversation's ask, and its own card lives where the question was asked —
      a receipt for somebody else's dismissal in this conversation's list is a
      row the reader cannot act on. Passed IN rather than inferred from the
      fields, because ``expires_at`` is 0 on a relay record until a derivation
      copies the origin's and an index row can carry any shape: the rule must
      not depend on which keys happen to be absent.

    Takes the raw field values rather than a record, for the reason
    :func:`lapsed_hidden` gives: its readers hold a dict on one surface and a
    model on another, and the only things they share are the fields.
    """
    if str(status or "") != STATUS_DISMISSED:
        return False
    if relay:
        return True
    # FALSY IS ABSENT, and the two readers must agree on that (review round 1,
    # m3). ``fold`` records ``int(at or 0)``, so a damaged or hand-written event
    # yields 0; the projection read that 0 as an early stamp and SHOWED the row,
    # while ``pending_row`` omits a falsy stamp from the index row and the index
    # reader HID it. One row, two answers — the drift this predicate exists to
    # stop. Absence and zero are the same statement here: "this row cannot prove
    # it was dismissed before the deadline".
    if not dismissed_at:
        return True
    try:
        stamp = int(dismissed_at)
        deadline = int(expires_at or 0)
    except (TypeError, ValueError):
        return True
    if stamp >= deadline:
        return True
    return now - deadline > LATE_WINDOW_S * _MILLIS


def outstanding_asks(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Records still waiting on the user: ``open`` only (a ``timed_out`` ask
    is settled, #2388).

    The row-list half of :func:`is_outstanding`; a surface that draws "asks
    waiting on you" (the TUI's bar/answerable set, a sidebar mark) uses this
    rather than re-listing the statuses.
    """
    return [dict(r) for r in records if is_outstanding(r.get("status"))]


def open_asks(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Records still expecting an answer (``open`` only — a timed-out ask is
    past its deadline and no longer counts against the open cap).

    The CAP's own name: ``OPEN_ASK_CAP`` bounds how many questions the agent may
    have in flight, and a timed-out ask is one the agent has already walked past
    — it must not keep a slot that a fresh question needs. Since #2388 it selects
    the same rows as :func:`outstanding_asks`; it is kept separate because the
    cap's rule is "in flight", not "shown as owed", and the two need not move
    together.
    """
    return [dict(r) for r in records if r.get("status") == STATUS_OPEN]


def ask_ids(events: Sequence[Mapping[str, Any]]) -> list[str]:
    """Ask ids in the order their ``queued`` event was written (log seq).

    Public, and used by the queue to look up exactly two row ids per ask with
    ``transcript.has_entry`` rather than scanning every transcript entry to
    build a membership set (see ``AskQueue.present_row_ids``).
    """
    return _asks_in_order(events)


def pending_row(
    record: Mapping[str, Any],
    draft: Iterable[str] | None = None,
    *,
    user_messages_since: int | None = None,
    last_user_message_at: int | None = None,
) -> dict[str, Any]:
    """One folded record as the wire's ``PendingAsk`` (design §4, frozen).

    Secret answers hold the KEY ONLY (``[<key>]``) because they are stored that
    way in the log — this function copies, it never resolves. ``delivered`` is
    carried rather than derived so a surface reads one field instead of
    re-implementing the sticky rule.

    ``user_messages_since``/``last_user_message_at`` are the ask CARD'S CONTEXT
    pair (SA-D7): how many operator messages were admitted after this ask was
    asked, and when the latest one was. Both are ADDED KEYS, never defaults: a
    row for an ask this runtime cannot count keeps exactly the shape every older
    writer produces, and a surface shows no line rather than a zero it would have
    to disbelieve. `asks/queue.py` is the one caller that supplies them (it holds
    the session's stamp), and the aggregate index and every wire reader take the
    row from there.
    """
    row: dict[str, Any] = {
        "ask_id": str(record.get("ask_id") or ""),
        "created_at": int(record.get("created_at") or 0),
        "expires_at": int(record.get("expires_at") or 0),
        "timeout_s": int(record.get("timeout_s") or 0),
        "urgent": bool(record.get("urgent")),
        "status": str(record.get("status") or STATUS_OPEN),
        "delivered": bool(record.get("delivered")),
        "questions": [dict(q) for q in (record.get("questions") or ())],
    }
    answers = record.get("answers")
    if answers:
        row["answers"] = {str(k): list(v) for k, v in dict(answers).items()}
    refs = record.get("attachments")
    if refs:
        # ABSENT, not empty, for a text-only ask: the row stays byte-identical
        # for every ask that never carried an image, and an older reader that
        # has never heard of the key never sees it. Refs only -- a surface
        # fetches the pixels through the existing digest route.
        row["attachments"] = {
            str(qid): [dict(ref) for ref in group] for qid, group in dict(refs).items()
        }
    relay = record.get("relay")
    if isinstance(relay, Mapping) and relay:
        # The provenance a surface needs to name WHERE the question lives and HOW
        # it settled (#2520). ``origin_status`` is written by the queue's
        # derivation; the fold's own record has only the reference, so this is
        # copied key-by-key rather than exposed by reference.
        row["relay"] = {
            key: relay[key]
            for key in ("session_id", "ask_id", "origin_status", "origin_gone")
            if key in relay
        }
    surfaced = record.get("surfaced_in")
    if surfaced:
        row["surfaced_in"] = [dict(item) for item in surfaced]
    folded = record.get("context")
    if folded:
        # Folded update text (``EVENT_CONTEXT``). Added, never defaulted, so the
        # frozen wire stays byte-identical for every ask without it and older
        # readers (``extra="allow"`` / unknown-key-tolerant) ignore it.
        row["context"] = [dict(item) for item in folded]
        dropped = record.get("context_dropped")
        if dropped:
            row["context_dropped"] = int(dropped)
    by = record.get("answered_by")
    if by:
        row["answered_by"] = dict(by)
    answered_at = record.get("answered_at")
    if answered_at:
        row["answered_at"] = int(answered_at)
    marker = submission_marker(record)
    if marker:
        # ADDED, never defaulted (the ``attachments`` rule): with ``delivered``
        # it is what lets a surface say "saved, waiting for delivery" for the
        # press it made, and what lets a saved id beat a stale open frame.
        row["submission_id"] = marker
    if str(row["status"]) == STATUS_DISMISSED:
        # SA-D8: WHY a dismissal took the ask, so a settled row can say it. The
        # pair is ADDED, never defaulted, and only on a dismissed row — every
        # other status's row stays byte-identical, which is also what makes the
        # keys additive on the wire (the phone's ``PendingAskWire`` and the
        # desktop's ``PendingAskState`` both gained them as optionals).
        # ``dismissed_at`` is what the shared visibility rule reads, so a reader
        # can apply :func:`dismissed_hidden` without the log; ``dismissed_reason``
        # is the operator's own word (``moot`` | ``answered_in_chat``), absent
        # only for a log written before the field existed.
        dismissed_at = record.get("dismissed_at")
        if dismissed_at:
            row["dismissed_at"] = int(dismissed_at)
        dismissed_reason = record.get("dismissed_reason")
        if dismissed_reason:
            row["dismissed_reason"] = str(dismissed_reason)
    drafted = sorted(str(qid) for qid in (draft or ()))
    if user_messages_since is not None:
        row["user_messages_since"] = int(user_messages_since)
    if last_user_message_at is not None:
        row["last_user_message_at"] = int(last_user_message_at)
    if drafted:
        # THE LEGACY DRAFT (design §4, A2 addendum). The old single-slot client
        # answers a queued ask ONE QUESTION AT A TIME, so between its taps the
        # question already answered exists nowhere durable — the log is written
        # atomically, on the last question. It is published BESIDE ``answers``
        # rather than inside it on purpose: ``answers`` states what the log
        # holds, and a client that rendered a draft as a settled answer would be
        # showing an answer a runtime death would erase. Only the mirror needs
        # it, and only to know which question to put on the card next.
        row["draft_question_ids"] = drafted
    return row


# ---------------------------------------------------------------------------
# The index
# ---------------------------------------------------------------------------


def asks_dir(config_dir: Path | str) -> Path:
    return Path(config_dir) / ASKS_DIRNAME


def entry_path(config_dir: Path | str, session_id: str) -> Path:
    return asks_dir(config_dir) / f"{session_id}.json"


#: ``asks/.delivery/<sid>``: one EMPTY file per session that may hold a saved
#: answer its owner has not consumed (ask-answer-hold §2.2). A HINT, never an
#: authority: it says "inspect this log", carries no answer, and exists so that
#: recovery after a crash between the log append and the index publication is
#: a directory listing rather than a scan of every session per press. Dotted,
#: so the index scan (``skip_dotfiles``) never mistakes it for an entry.
DELIVERY_DIRNAME = ".delivery"

#: Session ids as every store names them; a hint is only ever created or read
#: for a name of this shape, so the hint directory cannot be walked out of.
_HINT_NAME_OK = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")


def delivery_hint_path(config_dir: Path | str, session_id: str) -> Path | None:
    """The hint file for ``session_id``, or ``None`` for a name that is not an id."""
    if not session_id or len(session_id) > 128 or not set(session_id) <= _HINT_NAME_OK:
        return None
    return asks_dir(config_dir) / DELIVERY_DIRNAME / session_id


def has_delivery_hint(config_dir: Path | str, session_id: str) -> bool:
    path = delivery_hint_path(config_dir, session_id)
    try:
        return path is not None and path.is_file()
    except OSError:
        # Unprovable is "inspect": the hint only ever costs a log read.
        return True


def session_has_delivery_hint(session_directory: Path | str) -> bool:
    """:func:`has_delivery_hint` for a caller holding only ``sessions/<sid>``."""
    directory = Path(session_directory)
    return has_delivery_hint(directory.parent.parent, directory.name)


def hinted_sessions(config_dir: Path | str) -> list[str]:
    """Every session id with a delivery hint (startup and maintenance recovery)."""
    directory = asks_dir(config_dir) / DELIVERY_DIRNAME
    try:
        names = sorted(os.listdir(directory))
    except FileNotFoundError:
        return []
    except OSError:
        logger.warning("ask holds: cannot list %s", directory, exc_info=True)
        return []
    return [name for name in names if set(name) <= _HINT_NAME_OK]


def log_signature(session_directory: Path | str) -> list[int] | None:
    """``[size, mtime_ns]`` of the ask log, or ``None`` when it cannot be read.

    The index entry's provenance (``write_entry(log_signature=...)``): the log
    is append-only, so an entry computed from a log of another size is a
    snapshot of an earlier log, whoever wrote it.
    """
    try:
        info = os.stat(asks_log_path(session_directory))
    except OSError:
        return None
    return [int(info.st_size), int(info.st_mtime_ns)]


def refold_rows(
    events: Sequence[Mapping[str, Any]],
    now: int,
    prior_rows: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Index rows from a log fold with NO transcript, keeping proven delivery.

    The cold publisher's fold (admission and the dirty-session overlay). It has
    no transcript, so ``delivered`` starts false for every row; a prior entry's
    ``delivered: true`` for the same ask is kept, because that flag was written
    from a durable response row and rows are never deleted (never regress
    proven delivery). The prior row's card-context pair and draft marker are
    kept the same way — they are facts only the owner can count.
    """
    prior = {str(row.get("ask_id")): row for row in prior_rows}
    rows: list[dict[str, Any]] = []
    for record in fold(events, now):
        row = pending_row(record)
        before = prior.get(row["ask_id"])
        if before is not None and row.get("relay"):
            # A relay's status is DERIVED from its origin's log by the live
            # queue alone; this fold cannot, so the owner's last row stands.
            rows.append(dict(before))
            continue
        if before is not None:
            if before.get("delivered") and row["status"] != STATUS_OPEN:
                row["delivered"] = True
            for key in ("user_messages_since", "last_user_message_at"):
                if key in before:
                    row[key] = before[key]
        rows.append(row)
    return rows


def overlay_dirty_entry(
    config_dir: Path | str, session_id: str, entry: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """``entry`` as the LOG says it should read, for a session with a hint.

    The crash-recovery read (ask-answer-hold §2.2): a process killed between
    the saved ``answered`` append and the index publication leaves an entry
    still saying ``open`` (or no entry at all). Without this a surface would
    re-offer a question whose answer is already on disk. Only hinted sessions
    pay for it, and only when the entry's recorded log signature is not the
    log's current one. Read-only: the next writer under the settlement lock
    publishes the repaired entry.
    """
    if not has_delivery_hint(config_dir, session_id):
        return dict(entry) if entry is not None else None
    directory = session_dir(config_dir, session_id)
    signature = log_signature(directory)
    if signature is None:
        return dict(entry) if entry is not None else None
    if entry is not None and entry.get("log_signature") == signature:
        return dict(entry)
    try:
        rows = refold_rows(read_events(directory), now_ms(), _entry_asks(entry or {}))
    except Exception:  # noqa: BLE001 — a repair read must never fail a list
        logger.warning("ask holds: could not refold %s", session_id, exc_info=True)
        return dict(entry) if entry is not None else None
    if not rows:
        return dict(entry) if entry is not None else None
    repaired = dict(entry or {"schema": INDEX_SCHEMA, "cwd": ""})
    repaired["session_id"] = session_id
    repaired["asks"] = rows
    repaired["log_signature"] = signature
    return repaired


def _entry_asks(entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = entry.get("asks")
    return [dict(a) for a in raw if isinstance(a, Mapping)] if isinstance(raw, list) else []


def entry_is_stale(entry: Mapping[str, Any], now: int, *, session_exists: bool) -> bool:
    """Whether the index entry has nothing left to say and should be swept.

    Two ways to be stale, both about an ORPHAN the session-level guards cannot
    reach (the file lives outside the session directory — module docstring):

    * the session directory is gone, so nothing can ever answer the asks; or
    * no ask on the entry is still worth showing — every one is either settled
      or past ``expires_at + 7 d``, i.e. the fold would report it ``expired``.

    An ``open`` ask is kept however old it is: it has not reached its deadline,
    so the user can still answer it whenever they come back, and sweeping it
    would be the queue forgetting a question nobody has seen. A terminal ask is
    kept only while within the same 7-day window the delivery path uses, which
    is what makes the index's contents and the fold's statuses agree.
    """
    asks = _entry_asks(entry)
    if not asks:
        return True
    if not session_exists:
        # Nothing can answer them any more: the session directory is reaped and
        # cannot be reopened, and the log this entry projects lives with it. The
        # note's own unit test is exactly this (delete the session directory by
        # hand, reopen the index → the entry is gone).
        return True
    horizon = LATE_WINDOW_S * _MILLIS
    for ask in asks:
        if ask.get("status") == STATUS_OPEN:
            return False
        if is_held(ask):
            # No delivery TTL: a saved answer is owed until consumed.
            return False
        expires_at = int(ask.get("expires_at") or 0)
        if expires_at and now - expires_at <= horizon:
            return False
    return True


def _parse_entry_file(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("ask index: unreadable entry %s; treating as absent", path, exc_info=True)
        return None
    if not isinstance(data, dict) or data.get("schema") != INDEX_SCHEMA:
        logger.debug("ask index: skipping entry %s with unknown schema", path)
        return None
    return data


def read_entry(config_dir: Path | str, session_id: str) -> dict[str, Any] | None:
    """One session's entry, or ``None`` when absent or unreadable.

    Unreadable is treated exactly like absent — the log is the truth and the
    next reconcile rewrites the file — for the reason ``wakes/store.py`` gives:
    a scan over every session must not die on one bad entry.
    """
    return _dir_cache().get_entry(entry_path(config_dir, session_id), _parse_entry_file)


def read_index(
    config_dir: Path | str, *, now: int | None = None, include_orphans: bool = False
) -> dict[str, dict[str, Any]]:
    """Every readable entry keyed by session id, with the TTL sweep applied.

    A missing directory is an empty index — the ordinary state of a machine
    that has no queued asks. The sweep (see :func:`entry_is_stale`) unlinks a
    stale entry best-effort; a failure to unlink is not reported, because
    the next read sweeps again and the file is derived in any case.

    AN ENTRY WHOSE SESSION DIRECTORY IS MISSING IS SKIPPED, NOT UNLINKED
    (orphan-ask review round 1, Q-U1). Unlinking it here made a deleted
    conversation's ask vanish from the Notifications list on the first read,
    and its detail answer 404, so the row could never carry its "conversation
    deleted" label; and "no directory" is not "deleted" (a hand-off or a move
    to another device also leaves none). Removing it is now the job of the
    bounded orphan sweep (``asks/orphans.sweep``), which acts only on a
    PROVABLY gone session. ``include_orphans`` returns such entries (still
    subject to the age rule) for the one reader that labels them: the
    Notifications inbox (``notifications.items.open_asks``).
    """
    root = Path(config_dir)
    directory = asks_dir(root)
    stamp = now if now is not None else now_ms()
    cache = _dir_cache()
    try:
        scanned = cache.scan_entries(
            directory,
            _parse_entry_file,
            suffix=".json",
            skip_dotfiles=True,
            raise_on_error=True,
        )
    except OSError:
        logger.warning("ask index: cannot list %s", directory, exc_info=True)
        return {}
    index: dict[str, dict[str, Any]] = {}
    for name, entry in scanned:
        session_id = name[: -len(".json")]
        exists = session_dir(root, session_id).is_dir()
        if not exists:
            if include_orphans and not entry_is_stale(entry, stamp, session_exists=True):
                entry["session_id"] = session_id
                index[session_id] = entry
            continue
        if entry_is_stale(entry, stamp, session_exists=exists):
            logger.debug("ask index: sweeping stale entry %s", name)
            stale_path = directory / name
            try:
                stale_path.unlink()
            except OSError:
                pass
            cache.invalidate(stale_path)
            continue
        # The filename is the lookup key; a body whose ``session_id`` disagrees
        # is a copied or hand-edited file, and the filename wins because that is
        # what the owning session will overwrite.
        entry["session_id"] = session_id
        index[session_id] = entry
    # DIRTY HINTS ARE ENUMERATED TOO (ask-answer-hold §2.2): a saved answer
    # whose index publication was lost to a crash — including an entry file
    # that was never written — must still be listed, and must never be listed
    # as ``open``. One ``listdir`` of a directory that is empty on a healthy
    # machine; the refold runs only for a hinted session with a stale entry.
    for session_id in hinted_sessions(root):
        if not session_dir(root, session_id).is_dir():
            continue
        repaired = overlay_dirty_entry(root, session_id, index.get(session_id))
        if repaired is not None:
            index[session_id] = repaired
    return index


def index_asks(
    config_dir: Path | str,
    *,
    now: int | None = None,
    lapsed_visible_ms: int = DEFAULT_LAPSED_VISIBLE_MS,
    include_orphans: bool = False,
) -> list[dict[str, Any]]:
    """Every ask worth showing across sessions, newest-first within each status.

    The AGGREGATE view (design §4: ``GET /api/asks`` on the relay and
    ``GET /v1/desktop/asks`` on the desktop plane) — one read of the derived
    index, no runtime and no session directory walk, which is the whole reason
    the index lives outside the session dir. Each row is the frozen
    ``PendingAsk`` shape plus the two facts a row for ANOTHER session needs:
    ``session_id`` and ``cwd``.

    The same horizon rule as ``AskQueue.projection`` and the index's own
    staleness sweep is applied HERE too, so a reader of this function cannot
    disagree with the writer about whether a week-old settled ask is still worth
    showing: one horizon, three readers.

    ``lapsed_visible_ms`` is the ``asks.lapsed_visible_for`` window, passed IN
    by the caller (``asks/visibility.py`` reads it) so this module stays
    stdlib-only. Applied here at READ time rather than by the index writer, so
    a changed setting moves every reader at once — a stopped session never
    writes again, and a writer-side filter could not bring its rows back.

    ``include_orphans``: see :func:`read_index`.
    """
    stamp = now if now is not None else now_ms()
    #: NO CROSS-SESSION CAP, deliberately (review round 1, NIT 9). The population
    #: is (sessions with ask activity) × (rows the fold already caps at
    #: ``PROJECTION_CAP``), and the reader is an on-demand HTTP route rather than
    #: a per-frame path, so the honest bound today is "however many conversations
    #: have questions waiting" — a number the user can see and act on. It WOULD
    #: need one before it ever feeds a frame: if a surface starts polling this
    #: into a push, add the cap here (newest first, open-first) rather than in
    #: each caller.
    rows: list[dict[str, Any]] = []
    index = read_index(config_dir, now=stamp, include_orphans=include_orphans) or {}
    for session_id, entry in index.items():
        rows.extend(_shown_rows(session_id, entry, stamp, lapsed_visible_ms))
    rows.sort(key=lambda row: (row.get("status") != STATUS_OPEN, -int(row.get("created_at") or 0)))
    return rows


def _shown_rows(
    session_id: str,
    entry: Mapping[str, Any],
    stamp: int,
    lapsed_visible_ms: int = DEFAULT_LAPSED_VISIBLE_MS,
    *,
    conversation_only: bool = False,
) -> list[dict[str, Any]]:
    """One entry's asks worth showing, stamped with the session they belong to.

    The ONE per-entry rule, shared by the aggregate (:func:`index_asks`) and the
    per-session read (:func:`session_asks`), so the phone's sheet and a stopped
    conversation's own screen cannot disagree about which of its asks exist.
    """
    horizon_ms = LATE_WINDOW_S * _MILLIS
    rows: list[dict[str, Any]] = []
    for ask in _entry_asks(entry):
        if conversation_only and is_native_bridge_request(ask):
            continue
        status = str(ask.get("status") or "")
        if status == STATUS_EXPIRED:
            continue
        expires_at = int(ask.get("expires_at") or 0)
        # A HELD row outlives the horizon (``is_held``): hiding it would turn
        # "saved, waiting for delivery" into a silent loss on day eight.
        if expires_at and stamp - expires_at > horizon_ms and not is_held(ask):
            continue
        # SA-D8: a row dismissed BEFORE its deadline is a settled receipt and
        # rides this list for the answered row's own 7 d; one dismissed at or
        # after the deadline still leaves, and an index row from a build before
        # ``dismissed_at`` stayed hidden. The rule lives in
        # :func:`dismissed_hidden` because ``AskQueue.projection`` applies the
        # same one — a second spelling here is the drift ``OUTSTANDING_STATUSES``
        # exists to stop.
        if dismissed_hidden(
            status,
            ask.get("dismissed_at"),
            expires_at,
            stamp,
            relay=bool(ask.get("relay")),
        ):
            continue
        row = dict(ask)
        # THE DEADLINE IS JUDGED HERE, NOT TAKEN FROM THE FILE. The index holds
        # each ask's status as the runtime last WROTE it, and a runtime stopped
        # before the deadline never writes again, so its row keeps saying
        # ``open`` long after ``expires_at``. The queue itself would fold that
        # log to ``timed_out`` (rule 6 of :func:`fold`) and accept a dismiss, so
        # a reader that repeated the stale word showed a lapsed ask as live: the
        # legacy mirror painted it as waiting, every count called it waiting,
        # and the phone withheld the dismiss the queue would take. Re-deriving on
        # the COPY, against the reader's ``now``, makes this agree with the
        # fold; no clock skew is involved, because every reader of this index
        # (the relay, the desktop plane, the TUI) runs on the runtime's own host.
        # ``delivered`` is left as written: it is a fact about the response
        # rows, which a deadline does not change.
        if status == STATUS_OPEN and expires_at and expires_at <= stamp:
            row["status"] = STATUS_TIMED_OUT
        # After the re-derivation, so a stale ``open`` past its deadline is
        # judged as the lapsed row it is.
        if lapsed_hidden(row["status"], expires_at, stamp, lapsed_visible_ms):
            continue
        row["session_id"] = session_id
        row["cwd"] = str(entry.get("cwd") or "")
        rows.append(row)
    return rows


def session_asks(
    config_dir: Path | str,
    session_id: str,
    *,
    now: int | None = None,
    lapsed_visible_ms: int = DEFAULT_LAPSED_VISIBLE_MS,
    conversation_only: bool = False,
) -> list[dict[str, Any]]:
    """One session's asks worth showing, from its index entry, open first.

    Cold conversation views opt into ``conversation_only`` to match the live
    fold before they count or cap rows. The default still includes native Team
    Bridge requests for readers that need all of the session's asks.

    Empty when the session has no entry (never queued, or swept) or nothing on
    it is still worth showing. Reads the entry directly rather than the whole
    index, so it neither scans other sessions nor runs their TTL sweep; the
    staleness rule is not re-applied either, because a caller with a durable
    session in hand has the very directory that rule checks for.
    """
    # Overlaid for a hinted session, exactly as the aggregate is (``read_index``).
    entry = overlay_dirty_entry(config_dir, session_id, read_entry(config_dir, session_id))
    if entry is None:
        return []
    stamp = now if now is not None else now_ms()
    rows = _shown_rows(
        session_id, entry, stamp, lapsed_visible_ms, conversation_only=conversation_only
    )
    rows.sort(key=lambda row: (row.get("status") != STATUS_OPEN, -int(row.get("created_at") or 0)))
    return rows


def write_entry(
    config_dir: Path | str,
    session_id: str,
    *,
    cwd: str,
    asks: Sequence[Mapping[str, Any]],
    log_signature: Sequence[int] | None = None,
) -> Path | None:
    """Write (replace) one session's entry. ``None`` when there is nothing to
    show — so "no file" and "no asks" stay the same statement.

    Staged write + ``os.replace`` so a reader never sees a torn file: the
    aggregate view may scan while a session writes. The temp name starts with
    ``.`` so the directory scan above skips it.
    """
    path = entry_path(config_dir, session_id)
    if not asks:
        remove_entry(config_dir, session_id)
        return None
    entry = {
        "schema": INDEX_SCHEMA,
        "session_id": session_id,
        "cwd": cwd,
        "updated_at": now_ms(),
        "asks": [dict(a) for a in asks],
    }
    if log_signature is not None:
        # WHICH LOG this snapshot was computed from (see :func:`log_signature`).
        # Added, never defaulted: a reader that predates it ignores the key.
        entry["log_signature"] = [int(part) for part in log_signature]
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{session_id}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(entry, handle, separators=(",", ":"), sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def remove_entry(config_dir: Path | str, session_id: str) -> bool:
    """Delete one session's entry. Idempotent: absent is success."""
    path = entry_path(config_dir, session_id)
    try:
        path.unlink()
    except FileNotFoundError:
        if _DIR_CACHE is not None:
            _DIR_CACHE.invalidate(path)
        return False
    except OSError:
        logger.debug("ask index: could not remove %s", path, exc_info=True)
        return False
    if _DIR_CACHE is not None:
        _DIR_CACHE.invalidate(path)
    return True


__all__ = [
    "ASKS_DIRNAME",
    "ASKS_LOG_NAME",
    "EVENT_ANSWERED",
    "EVENT_DECLINED",
    "EVENT_DISMISSED",
    "EVENT_QUEUED",
    "EVENT_RELAYED",
    "EVENT_RELAY_SURFACED",
    "EVENT_WITHDRAWN",
    "INJECTING_STATUSES",
    "DEFAULT_LAPSED_VISIBLE_FOR",
    "DEFAULT_LAPSED_VISIBLE_MS",
    "LAPSED_STATUSES",
    "LAPSED_VISIBLE_FOR_S",
    "LATE_WINDOW_S",
    "OUTSTANDING_STATUSES",
    "STATUS_ANSWERED",
    "STATUS_DECLINED",
    "STATUS_DISMISSED",
    "STATUS_EXPIRED",
    "STATUS_LATE",
    "STATUS_OPEN",
    "STATUS_TIMED_OUT",
    "STATUS_WITHDRAWN",
    "append_event",
    "ask_ids",
    "asks_dir",
    "asks_log_path",
    "delivered_hint",
    "delivery_hint_path",
    "dismissed_hidden",
    "entry_is_stale",
    "entry_path",
    "expected_row_ids",
    "fold",
    "has_delivery_hint",
    "hinted_sessions",
    "is_held",
    "is_lapsed",
    "is_native_bridge_request",
    "is_outstanding",
    "lapsed_hidden",
    "log_signature",
    "new_ask_id",
    "now_ms",
    "open_asks",
    "outstanding_asks",
    "overlay_dirty_entry",
    "pending_row",
    "read_complete_events",
    "read_complete_log",
    "read_entry",
    "read_events",
    "read_index",
    "refold_rows",
    "relay_row_id",
    "remove_entry",
    "response_row_id",
    "session_dir",
    "session_has_delivery_hint",
    "submission_marker",
    "timeout_row_id",
    "withdrawn_row_id",
    "write_entry",
]
