"""The operator's inbox: durable items agents raise with ``notify``.

WHY A STORE OF ITS OWN (``docs/design/notifications-inbox.md`` §1). A push or a
banner is gone the moment it is dismissed, so a priority finding raised by a
watcher at 3 a.m. is buried by the next morning's backlog. This store keeps the
item until the operator reads or dismisses it, and every surface (desktop page,
TUI page, relay, native) reads the same rows.

WHY ``notifications.db`` AND NOT ``attention.db``. ``attention.db`` is the most
contended store on the machine (``session/attention.py`` ``_BUSY_TIMEOUT_MS``:
~25 concurrent sessions publish completions into it). A second write stream
there would widen that contention and pay its schema check on every publish, so
items live in an independent file with the same connection discipline:
``BEGIN IMMEDIATE`` writes, a measured busy window, one retry on contention,
``mode=ro`` readers that can never create or migrate the file.

THIS MODULE MUST STAY STDLIB-ONLY (the ``asks/store.py`` rule). Its readers are
the desktop feed's doorbell, the relay, the TUI sidebar poll and the cleanup
sweep, none of which may load the harness for a count. It imports nothing from
``local_operator`` except the shared contention set, which is itself
stdlib-only; ``tests/unit/test_import_graph.py`` pins that in a fresh
interpreter.

TOKEN-BOUND, NEVER A SWEEP (``docs/ATTENTION.md`` rule R10, applied to items).
A read or dismiss by id acts only when the caller names the ``revision`` it
rendered, so a keyed update published after the render stays unread. A
by-session or all-items write acts only on rows whose ``seq`` is at or below
the ``through_seq`` the caller last saw. Nothing in this module reads an item
on a timer.

THE TWO STORES NEVER ACKNOWLEDGE EACH OTHER. Reading a completion never reads an
item and the reverse: the read marks here are this store's own columns, and
``attention.db`` is not opened from this module.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

# THE CONTENTION SET IS SHARED, NOT RESTATED: ``session/attention.py`` records
# the drift two hand-written lists produced (review round 1, MINOR-1 there).
from local_operator.notification_claims import (
    TEAM_NOT_ATTACHED_KEY_PREFIX,
    TEAM_NOT_ATTACHED_STORAGE_PREFIX,
    TeamNotAttached,
    TeamRestoreSource,
    is_team_restore_session_id,
    team_not_attached,
)
from local_operator.session.store_failures import BUSY_ERRONAMES

logger = logging.getLogger(__name__)

#: The store's file name inside the config dir.
NOTIFICATIONS_DB_NAME = "notifications.db"

#: ``PRAGMA user_version`` of the shipped schema. Migrations are ADDITIVE only
#: (the ``attention.py`` rule): an older build must still read a newer file.
SCHEMA_VERSION = 3

#: Copied from ``session/attention.py`` (``_BUSY_TIMEOUT_MS``,
#: ``_CONNECT_TIMEOUT_S``, ``_CONTENTION_ATTEMPTS``, ``_CONTENTION_BACKOFF_S``)
#: with their measured rationale, not imported: those names are private to that
#: store, and the budgets are sized for the same population of writers (every
#: live session plus the servers). One retry; the measured worst case of two
#: attempts at a 5 s window is ~12 s for a write that meets a held RESERVED
#: lock, which is why a third attempt is not taken.
_BUSY_TIMEOUT_MS = 5000
_CONNECT_TIMEOUT_S = 5.0
_CONTENTION_ATTEMPTS = 2
_CONTENTION_BACKOFF_S = 0.2

#: WAL is adopted opportunistically on the write path (the ``attention.py``
#: ``_adopt_wal`` reasoning: readers stop blocking writers' commits). A short
#: window so an adoption that meets a lock never costs a caller the full budget.
_WAL_BUSY_TIMEOUT_MS = 250

PRIORITIES = ("low", "normal", "high")
_PRIORITY_RANK = {name: rank for rank, name in enumerate(PRIORITIES)}

#: The surfaces whose ``seen`` receipts are accepted. ``native`` is the phone's
#: own door (D11): its edges are touch/press/scroll and its evidence is
#: re-checked here exactly like the desktop's, so a receipt cannot be minted
#: from an assertion the server cannot examine.
SEEN_SURFACES = ("desktop", "tui", "native")

#: How long after the input edge a surface's receipt is admissible. The desktop
#: waits a second so a wheel tick that merely lands on the pane cannot read; the
#: TUI has already required a Key/MouseDown on a rendered card, so its own
#: positive-elapsed check is enough; the phone gets the desktop's second, because
#: a touch that scrolls a list is the same class of accidental edge.
_DWELL_MS = {"desktop": 1000, "tui": 1, "native": 1000}

#: Read provenance. There is no ``watching`` value: a new item is ALWAYS unread.
#: ``in_view`` requires a per-item anchor/revision receipt with a real input
#: edge; ``explicit`` is the operator's own gesture. The old presence evaluator
#: was deleted (N3), rather than left available for a future accidental re-wire.
READ_VIA = ("explicit", "in_view")

#: The provenance of an update folded into a same-topic ask (``asks/dedupe.py``).
#: Deliberately NOT in :data:`READ_VIA`: no surface may mint it as a read, and
#: the row must never claim the operator read something they did not — it
#: left Unread because its text now rides the ask that notifies them. It is a
#: READ mark only; the row is never dismissed by the merge.
MERGED_INTO_ASK_VIA = "merged_into_ask"

#: Wire size caps (contract §1.3). The tool's pydantic schema enforces the same
#: numbers; the store re-applies them so a second writer cannot exceed them.
TITLE_MAX = 120
BODY_MAX = 4000
LINKS_MAX = 5
LINK_LABEL_MAX = 80
LINK_URL_MAX = 500
KEY_MAX = 120
EXCERPT_MAX = 160

#: New rows per session per rolling hour for system/internal writers
#: (``agent_budget=False``). Keyed updates do not count. Over the cap the write
#: is REFUSED (never dropped) so a runaway writer cannot flood the store.
NEW_ITEMS_PER_HOUR = 30
#: Tighter per-session budgets enforced ONLY for agent ``notify`` tool calls
#: (``agent_budget=True``) on brand-new row creation; keyed in-place updates
#: remain unlimited. ``priority="high"`` gets :data:`AGENT_HIGH_PRIORITY_HEADROOM`
#: extra emergency slots above the base unread and hourly caps so an urgent
#: blocker can still break through even when normal slots are full.
AGENT_UNREAD_CAP = 5
AGENT_HIGH_PRIORITY_HEADROOM = 3
AGENT_NEW_ITEMS_PER_HOUR = 5
#: Key prefixes owned by system/internal writers on real sessions (parked
#: gates, remote parks, Team Bridge holds/notices, forwarded remote rows).
#: Excluded from agent ``notify`` tool budgets and refusal key hints so
#: system rows never starve an agent's own ``notify`` quota or get suggested
#: as updatable keys (and reserved in ``execute_notify`` so agents cannot
#: forge them or bypass the budget). Mirrors ``remote_attention.NOT_FORWARDED_PREFIXES``
#: while keeping this module stdlib-only.
SYSTEM_KEY_PREFIXES: tuple[str, ...] = (
    "gate:",
    "remote-gate:",
    "team-bridge-",  # Also reserves TEAM_NOT_ATTACHED_STORAGE_PREFIX on older builds.
    "remote-ask:",
    "remote-notice:",
    "remote-done:",
    "remote:",
    TEAM_NOT_ATTACHED_KEY_PREFIX,
)
_HOUR_MS = 3600 * 1000
_TEAM_RESTORE_REFUSAL = "team-restore-refusal:"
_TEAM_RESTORE_CURRENT_ITEM = "team-restore-current-item:"
_TEAM_RESTORE_CURRENT_CLAIM = "team-restore-current-claim:"
_TEAM_RESTORE_ADMISSION = "team-restore-admission:"
_TEAM_RESTORE_WINDOW = "team-restore-window:"
# Bound writes per authenticated holder across all of its networks. Eight
# matches the existing wire page budget; live pulls can drain a burst over
# successive minutes without dropping still-current episodes.
TEAM_RESTORE_ADMISSIONS_PER_WINDOW = 8
TEAM_RESTORE_WINDOW_MS = 60_000

#: Earlier versions kept per item for the "Earlier updates" trail.
HISTORY_CAP = 20

#: Retention (contract §1.4). Unread rows are never age-pruned: an unread item
#: is exactly the thing the operator has not seen yet.
#: Banner cooldown per item (contract §1.3, D15). A watcher that ticks every few
#: minutes must not raise a banner per tick: inside this window a keyed update
#: still bumps the row, its revision and the badge, and raises nothing. EVERY
#: banner rung honours it through ``claim_delivery``, so the desktop feed, the
#: runtime ladder and the TUI cannot disagree about what already spoke.
BANNER_COOLDOWN_MS = 30 * 60 * 1000

DISMISSED_TTL_MS = 14 * 24 * _HOUR_MS
READ_TTL_MS = 30 * 24 * _HOUR_MS
ROW_CAP = 10_000
PRUNE_INTERVAL_MS = _HOUR_MS

#: How fresh an input edge must be to count as "the operator is here", in ms.
#: The TUI's ``ATTENTION_INPUT_EVIDENCE_S`` (``tui/attention.py``), restated as a
#: literal because importing the TUI from a stdlib-only store is the layering
#: this module exists to keep; ``tests/unit/notifications`` pins the equality.
INPUT_EVIDENCE_MS = 120_000

#: The ref prefix for an open ask's reel-side read mark.
ASK_REF_PREFIX = "ask:"

#: The owner-scoped pseudo-session the credential-repair writer files under
#: (``network/credentials/repair_inbox.py`` re-exports it as ``SESSION_ID``).
#: Defined HERE, in the stdlib-only store, so the route's id grammar and the
#: writer cannot drift apart and the route never imports the network stack.
NETWORK_CREDENTIALS_SESSION_ID = "network-credentials"

#: The owner-scoped pseudo-session the VPN keep-alive supervisor files
#: NeedsPerson and pre-expiry alerts under (``vpn/probes.py::notify_vpn_incident``).
VPN_SESSION_ID = "vpn"

#: Every NON-conversation session id a core writer files inbox rows under. The
#: inbox is keyed by session, and most writers name a real conversation (12 hex,
#: the session store's own id), but a core subsystem with no conversation of its
#: own files under a fixed pseudo-session. The desktop routes used to admit only
#: the 12-hex shape, so every per-session gesture on such a row ("Dismiss all
#: from this conversation", the list's session filter, the scope counts) was a
#: 422 the app showed as "Invalid desktop operation". This is an ALLOWLIST, not a
#: widening to arbitrary strings: a new pseudo-session must be added here (and
#: to the app's ``NOTIFICATION_PSEUDO_SESSION_IDS``) by the writer that mints it.
PSEUDO_SESSION_IDS: tuple[str, ...] = (NETWORK_CREDENTIALS_SESSION_ID, VPN_SESSION_ID)

#: The ONE session-id grammar every notifications route validates with: a real
#: conversation id or one of :data:`PSEUDO_SESSION_IDS`, anchored both ends.
SESSION_ID_PATTERN = (
    r"^(?:[a-f0-9]{12}|" + "|".join(re.escape(sid) for sid in PSEUDO_SESSION_IDS) + r")$"
)

_T = TypeVar("_T")

# Process-local bounded inode memos skipping redundant schema / WAL checks on
# already-verified ``notifications.db`` files. Keyed by
# ``(realpath, st_dev, st_ino)`` and storing the verified
# ``PRAGMA schema_version`` (the ``AttentionStore`` contract):
# - deleted/recreated/quarantined DBs change inode and miss automatically;
# - in-place truncation (``fh.truncate(0)``) flips ``st_size == 0`` and evicts;
# - same-inode schema resets (e.g. ``DROP TABLE items``) change
#   ``PRAGMA schema_version``, causing the single header-page check on hit to
#   evict and re-verify cleanly.
_SCHEMA_MEMO_LOCK = threading.Lock()
_SCHEMA_MEMO_MAX = 32
_VERIFIED_READ_INODES: OrderedDict[tuple[str, int, int], int] = OrderedDict()
_VERIFIED_WRITE_INODES: OrderedDict[tuple[str, int, int], int] = OrderedDict()


def _inode_key(path: Path) -> tuple[tuple[str, int, int] | None, bool]:
    """Return ``((realpath, st_dev, st_ino), st_size > 0)`` or ``(None, False)``."""
    try:
        info = os.stat(path)
    except OSError:
        return None, False
    return (os.path.realpath(path), info.st_dev, info.st_ino), info.st_size > 0


def _memo_get(
    memo: OrderedDict[tuple[str, int, int], int], key: tuple[str, int, int]
) -> int | None:
    with _SCHEMA_MEMO_LOCK:
        version = memo.get(key)
        if version is None:
            return None
        memo.move_to_end(key)
        return version


def _memo_set(
    memo: OrderedDict[tuple[str, int, int], int],
    key: tuple[str, int, int],
    schema_version: int,
) -> None:
    if schema_version <= 0:
        return
    with _SCHEMA_MEMO_LOCK:
        memo[key] = schema_version
        memo.move_to_end(key)
        while len(memo) > _SCHEMA_MEMO_MAX:
            memo.popitem(last=False)


def _memo_discard(key: tuple[str, int, int]) -> None:
    with _SCHEMA_MEMO_LOCK:
        _VERIFIED_READ_INODES.pop(key, None)
        _VERIFIED_WRITE_INODES.pop(key, None)


def _memo_evict_path(path: Path) -> None:
    resolved = os.path.realpath(path)
    with _SCHEMA_MEMO_LOCK:
        for memo in (_VERIFIED_READ_INODES, _VERIFIED_WRITE_INODES):
            stale = [key for key in memo if key[0] == resolved]
            for key in stale:
                memo.pop(key, None)


def store_path(config_dir: Path | str) -> Path:
    """``<config_dir>/notifications.db``."""
    return Path(config_dir) / NOTIFICATIONS_DB_NAME


def now_ms() -> int:
    return int(time.time() * 1000)


def new_item_id() -> str:
    """``n_`` + 16 lowercase base32 chars (80 random bits)."""
    return "n_" + base64.b32encode(secrets.token_bytes(10)).decode("ascii").lower()


def is_item_id(value: str) -> bool:
    return isinstance(value, str) and value.startswith("n_") and len(value) == 18


def ask_ref(session_id: str, ask_id: str) -> str:
    return f"{ASK_REF_PREFIX}{session_id}:{ask_id}"


def parse_ask_ref(value: str) -> tuple[str, str] | None:
    if not isinstance(value, str) or not value.startswith(ASK_REF_PREFIX):
        return None
    session_id, _, ask_id = value[len(ASK_REF_PREFIX) :].partition(":")
    if not session_id or not ask_id:
        return None
    return session_id, ask_id


def excerpt(text: str, limit: int = EXCERPT_MAX) -> str:
    """The first ``limit`` chars of ``text``, whitespace collapsed to one line."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def priority_rank(priority: str) -> int:
    return _PRIORITY_RANK.get(priority, _PRIORITY_RANK["normal"])


def content_hash(title: str, body_md: str, links_json: str, priority: str) -> str:
    joined = "\x1f".join((title, body_md, links_json, priority))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def normalize_links(links: Iterable[Mapping[str, Any]] | None) -> list[dict[str, str]]:
    """``[{label, url}]``, http(s) only, capped. A bad entry is dropped, not fatal.

    The tool's schema refuses a malformed link before it reaches here, so this
    is the second writer's guard rather than the model's feedback path.
    """
    out: list[dict[str, str]] = []
    for raw in links or ():
        if not isinstance(raw, Mapping):
            continue
        url = str(raw.get("url") or "").strip()
        if not url.lower().startswith(("http://", "https://")) or len(url) > LINK_URL_MAX:
            continue
        label = str(raw.get("label") or "").strip()[:LINK_LABEL_MAX] or url[:LINK_LABEL_MAX]
        out.append({"label": label, "url": url})
        if len(out) >= LINKS_MAX:
            break
    return out


class NotificationStoreBusy(sqlite3.OperationalError):
    """A store operation gave up on contention, still classified as contention.

    Subclasses ``sqlite3.OperationalError`` and carries SQLite's certified
    ``sqlite_errorname`` for the reason ``attention.AttentionWriteDeferred``
    does: ``session/store_failures.py`` maps that code to the 503-busy sentence,
    so every surface ladder keeps classifying this as "busy, retry" rather than
    "the store is broken".
    """

    def __init__(self, message: str, *, error: sqlite3.OperationalError | None = None) -> None:
        super().__init__(message)
        code = getattr(error, "sqlite_errorcode", None)
        self.sqlite_errorcode = int(code) if code else sqlite3.SQLITE_BUSY
        name = str(getattr(error, "sqlite_errorname", "") or "")
        self.sqlite_errorname = name or "SQLITE_BUSY"


class NotifyRefused(Exception):
    """The write was refused for a reason the model can act on (the hourly cap)."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


#: The corruption family: a file whose bytes are not a database.
_CORRUPT_ERRONAMES = frozenset({"SQLITE_CORRUPT", "SQLITE_NOTADB"})


def _is_corrupt(error: sqlite3.Error) -> bool:
    """True when SQLite says this file is not (or can no longer be) a database.

    THE ONLY CLASS THE STORE HEALS ITSELF. A damaged file is a condition no
    retry can improve and no reader can work around, and the operator cannot be
    asked to delete a database they never created. Every other failure keeps its
    own answer: contention is retried, and an unopenable store (permissions, a
    full disk) is reported, because moving a healthy file aside would destroy
    the data the operator is looking for. The certified errornames come first;
    the message checks are the fallback for paths that raise a bare
    ``DatabaseError`` (measured on 3.12: opening garbage makes
    ``PRAGMA user_version`` raise ``DatabaseError: file is not a database``
    with no errorname).
    """
    name = str(getattr(error, "sqlite_errorname", "") or "")
    if name:
        return name in _CORRUPT_ERRONAMES
    message = str(error).lower()
    return "file is not a database" in message or "malformed" in message


def _is_contention(error: sqlite3.OperationalError) -> bool:
    name = str(getattr(error, "sqlite_errorname", "") or "")
    if name:
        return name in BUSY_ERRONAMES
    message = str(error).lower()
    return "locked" in message or "busy" in message


def _is_missing_table(error: sqlite3.Error) -> bool:
    """True when SQLite reports a missing table (e.g. in-place truncation or reset)."""
    return "no such table" in str(error).lower()


#: Core tables every read-only open requires (compatible with legacy v1/v2 DBs
#: that predate ``bulk_*`` tables and still open read-only cleanly).
_READ_TABLES: frozenset[str] = frozenset({"items", "ref_state", "meta"})

#: Complete table set ensured by :meth:`NotificationStore._connect_once` so a
#: same-inode schema reset (e.g. ``DROP TABLE items``) recreates every table.
_SCHEMA_TABLES: frozenset[str] = frozenset(
    {"items", "item_history", "ref_state", "meta", "bulk_tokens", "bulk_rows", "bulk_ask_refs"}
)


def _has_tables(conn: sqlite3.Connection, required: frozenset[str]) -> bool:
    present = {
        str(row[0])
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    return required.issubset(present)


@dataclass(frozen=True)
class NotifyOutcome:
    """What one ``notify`` call did to the store.

    ``action`` is one of ``created`` (a new row), ``unchanged`` (keyed, same
    content: no write), ``updated`` (keyed, content changed: new revision, row
    unread again), ``absorbed`` (keyed, the operator had dismissed it: content
    recorded silently, row stays dismissed) and ``revived`` (keyed, dismissed,
    but the priority rose above the stored one: un-dismissed and unread).
    """

    action: str
    item_id: str
    revision: int
    repeat_count: int
    read: bool
    priority: str
    seq: int
    #: Undismissed unread rows (all priorities) open in this session after the write.
    session_unread_count: int = 0


def _visible_for_row(
    entry: Mapping[str, Any], batch_visible: int, input_at_ms: int, updated_at: int
) -> bool:
    """Was THIS item's anchor visible after its last change, before the input?

    CD5/D13: the batch-level field let item B ride item A's visibility — both
    were read although nothing proved B's anchor had been painted since B's
    update. An item that reports its own ``visible_since_ms`` is judged on that
    value alone; one that does not keeps the older batch semantics, so a mixed
    batch is judged per row rather than by its most generous member.
    """
    visible = entry.get("visible_since_ms")
    stamp = int(visible) if visible is not None else int(batch_visible)
    return 0 < stamp <= input_at_ms and stamp >= updated_at


@dataclass
class ApplyResult:
    changed: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)


#: The one-time cleanup of the v0.102.2 remote backfill
#: (:meth:`NotificationStore._cleanup_remote_backfill`): its ``meta`` flag, the
#: ``read_via`` it stamps (so an undo restores exactly its own marks), and the
#: ONLY key namespaces it touches — ``remote_attention.DONE_PREFIX``/
#: ``NOTICE_PREFIX``, spelled here so the store keeps no import edge into that
#: module (a test pins them equal). Never ``gate:``/``remote-gate:`` or an ask.
CLEANUP_META_KEY = "cleanup.remote_backfill_v1"
CLEANUP_VIA = "cleanup:remote-backfill-0.102.2"
CLEANUP_KEY_PREFIXES: tuple[str, ...] = ("remote-done:", "remote-notice:")

#: Columns added to ``items`` AFTER the table shipped. `CREATE TABLE IF NOT
#: EXISTS` does nothing to an existing file, so a store written by an earlier
#: build would answer every read with "no such column: <name>" — a 500 on list,
#: detail, PATCH and the banner claim, with no recovery path for the operator
#: (round-4 R5-1 review, MAJOR). Each entry is applied add-if-missing under the
#: same write transaction that creates the table, so opening an old store
#: upgrades it exactly once, and a NEW store is already complete.
_ADDED_COLUMNS: tuple[tuple[str, str], ...] = (
    ("read_surface", "ALTER TABLE items ADD COLUMN read_surface TEXT"),
    ("delivered_at", "ALTER TABLE items ADD COLUMN delivered_at INTEGER"),
    # Ordinary or pre-upgrade rows (even with the reserved key) have no claim.
    ("team_restore_code", "ALTER TABLE items ADD COLUMN team_restore_code TEXT"),
    ("team_restore_team_id", "ALTER TABLE items ADD COLUMN team_restore_team_id TEXT"),
)

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS items (
      id            TEXT PRIMARY KEY,
      seq           INTEGER NOT NULL UNIQUE,
      session_id    TEXT NOT NULL,
      session_title TEXT NOT NULL DEFAULT '',
      agent_id      TEXT NOT NULL DEFAULT '',
      team_id       TEXT NOT NULL DEFAULT '',
      priority      TEXT NOT NULL CHECK (priority IN ('high','normal','low')),
      title         TEXT NOT NULL,
      body_md       TEXT NOT NULL DEFAULT '',
      links_json    TEXT NOT NULL DEFAULT '[]',
      key           TEXT NOT NULL DEFAULT '',
      content_hash  TEXT NOT NULL,
      revision      INTEGER NOT NULL DEFAULT 1,
      repeat_count  INTEGER NOT NULL DEFAULT 1,
      anchor_id     TEXT NOT NULL DEFAULT '',
      created_at    INTEGER NOT NULL,
      updated_at    INTEGER NOT NULL,
      read_rev      INTEGER NOT NULL DEFAULT 0,
      read_at       INTEGER,
      read_via      TEXT,
      read_surface  TEXT,
      dismissed_at  INTEGER,
      dismissed_via TEXT,
      delivered_rev INTEGER NOT NULL DEFAULT 0,
      delivered_by  TEXT,
      delivered_at  INTEGER,
      team_restore_code TEXT,
      team_restore_team_id TEXT
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS items_key ON items(session_id, key) WHERE key <> ''",
    # LISTED BY CONTENT TIME, NOT BY ``seq``. ``seq`` is re-stamped on every
    # write (read, dismiss, claim) so the doorbell and ``through_seq`` see every
    # change; ordering the reel by it would move a row to the top of "All" the
    # moment the operator read it. ``updated_at`` moves only with content.
    "CREATE INDEX IF NOT EXISTS items_list ON items(dismissed_at, updated_at DESC, id DESC)",
    "CREATE INDEX IF NOT EXISTS items_session ON items(session_id, updated_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS item_history (
      item_id  TEXT NOT NULL,
      revision INTEGER NOT NULL,
      at       INTEGER NOT NULL,
      title    TEXT NOT NULL,
      excerpt  TEXT NOT NULL,
      PRIMARY KEY (item_id, revision)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ref_state (
      ref     TEXT PRIMARY KEY,
      read_at INTEGER,
      seq     INTEGER NOT NULL
    )
    """,
    "CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)",
    # Selection metadata and post-image receipts share the items transaction.
    # Expiry/capacity live in notifications.bulk; no foreign store is mutated.
    """
    CREATE TABLE IF NOT EXISTS bulk_tokens (
      token TEXT PRIMARY KEY,
      scope TEXT NOT NULL,
      expires_at INTEGER NOT NULL,
      filters_json TEXT,
      through_seq INTEGER NOT NULL,
      eligible_count INTEGER NOT NULL,
      skipped_ask_count INTEGER NOT NULL,
      op TEXT,
      result_json TEXT,
      request_json TEXT,
      undo_json TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS bulk_rows (
      token TEXT NOT NULL,
      item_id TEXT NOT NULL,
      revision INTEGER NOT NULL,
      post_seq INTEGER NOT NULL,
      before_json TEXT NOT NULL,
      PRIMARY KEY (token, item_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS bulk_tokens_expiry ON bulk_tokens(expires_at)",
    # Asks originate outside the notification sequence. A frozen acknowledgement
    # therefore needs explicit identities, unlike seq-bounded update selections.
    """
    CREATE TABLE IF NOT EXISTS bulk_ask_refs (
      token TEXT NOT NULL,
      ref TEXT NOT NULL,
      lifecycle TEXT NOT NULL,
      expected_seq INTEGER NOT NULL DEFAULT 0,
      read_at INTEGER,
      post_seq INTEGER,
      PRIMARY KEY (token, ref)
    )
    """,
)

_ITEM_COLUMNS = (
    "id, seq, session_id, session_title, agent_id, team_id, priority, title, body_md, "
    "links_json, key, content_hash, revision, repeat_count, anchor_id, created_at, "
    "updated_at, read_rev, read_at, read_via, read_surface, dismissed_at, dismissed_via, "
    "delivered_rev, delivered_by, delivered_at"
)


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    try:
        links = json.loads(data.get("links_json") or "[]")
    except ValueError:
        links = []
    data["links"] = links if isinstance(links, list) else []
    data["read"] = int(data.get("read_rev") or 0) >= int(data.get("revision") or 1)
    data["dismissed"] = data.get("dismissed_at") is not None
    return data


def _encode_cursor(updated_at: int, item_id: str) -> str:
    return f"{int(updated_at)}.{item_id}"


#: The largest integer SQLite can bind (it stores integers as int64). A cursor
#: stamp above this can only come from a corrupted or hostile client, and
#: handing it to sqlite raises ``OverflowError`` from deep inside a query.
CURSOR_STAMP_MAX = 2**63 - 1


def _decode_cursor(cursor: str | None) -> tuple[int, str] | None:
    """The opaque list cursor. Malformed is "from the top", never an error.

    OUT OF RANGE IS MALFORMED (QA round 2): the wire refuses such a stamp with
    a 422 (``items.cursor_in_range``), and this is the second line of defence
    for every other caller — a value sqlite cannot bind must never reach the
    query, because ``OverflowError`` there is not a store failure and would
    surface as an unclassified 500.
    """
    if not cursor:
        return None
    stamp, _, item_id = str(cursor).partition(".")
    try:
        value = int(stamp)
    except ValueError:
        return None
    if not 0 <= value <= CURSOR_STAMP_MAX:
        return None
    return value, item_id


class NotificationStore:
    """One config root's ``notifications.db``.

    Every method is synchronous and short; callers on an event loop run them in
    a worker thread (``asyncio.to_thread``), the ``AttentionStore`` contract.
    """

    def __init__(self, config_dir: Path | str) -> None:
        self.config_dir = Path(config_dir)
        self.path = store_path(config_dir)

    # -- connections ------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        """A write connection, creating and migrating the schema when needed.

        A file SQLite cannot read at all is QUARANTINED and replaced (CD1): the
        inbox is an optional store, and one damaged file must not turn every
        ``notify`` call on this machine into a permanent refusal with no remedy
        the operator could carry out. Only the write path heals, because only a
        writer may create a file; readers still report the failure so a route can
        say "unknown" instead of silently answering zero (measured: the desktop
        feed, the relay and the tool all reached a corrupt store).
        """
        try:
            return self._connect_once()
        except sqlite3.DatabaseError as error:
            if not _is_corrupt(error):
                raise
            moved = self._quarantine()
            logger.warning(
                "notifications: store was unreadable (%s); %s and a fresh store is being created",
                error,
                f"moved to {moved.name}" if moved is not None else "could not be moved aside",
            )
            return self._connect_once()

    def _quarantine(self) -> Path | None:
        """Move a corrupt store (and its WAL sidecars) aside for diagnosis.

        The sidecars go with the database they belong to: a ``-wal`` left beside
        a fresh file would be applied to it. Best-effort — a file we cannot move
        still gets the recreate attempt, and the caller logs which happened.
        """
        _memo_evict_path(self.path)
        stamp = int(time.time())
        moved: Path | None = None
        for suffix in ("", "-wal", "-shm"):
            source = self.path.with_name(self.path.name + suffix) if suffix else self.path
            if not source.exists():
                continue
            target = self.path.with_name(f"{self.path.name}{suffix}.corrupt-{stamp}")
            try:
                os.replace(source, target)
            except OSError:
                continue
            if suffix == "":
                moved = target
        return moved

    def _connect_once(self, *, busy_timeout_ms: int | None = None) -> sqlite3.Connection:
        """One connection attempt: create, migrate, adopt WAL."""
        connect_s = _CONNECT_TIMEOUT_S if busy_timeout_ms is None else busy_timeout_ms / 1000
        busy_ms = _BUSY_TIMEOUT_MS if busy_timeout_ms is None else busy_timeout_ms
        self.path.parent.mkdir(parents=True, exist_ok=True)
        key, non_empty = _inode_key(self.path)
        if key is None:
            # Private before SQLite writes anything: item bodies are the
            # operator's own findings (metrics, PR names, abuse attempts).
            self.path.touch(mode=0o600)
            key, non_empty = _inode_key(self.path)
        elif not non_empty:
            # In-place truncation (``fh.truncate(0)``) preserves the inode while
            # wiping all pages; drop any stale memo so schema creation runs.
            _memo_discard(key)
        conn = sqlite3.connect(self.path, timeout=connect_s)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout={busy_ms}")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA cache_size=-4000")
            if key is not None and non_empty:
                cached_version = _memo_get(_VERIFIED_WRITE_INODES, key)
                if cached_version is not None:
                    current_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                    if current_version == cached_version and current_version > 0:
                        # Schema, added columns, and WAL mode are verified for
                        # this exact inode & schema_version. Keep the cheap
                        # primary-key meta lookup so an external reset of the
                        # backfill flag still runs.
                        try:
                            has_cleanup = conn.execute(
                                "SELECT 1 FROM meta WHERE k=?", (CLEANUP_META_KEY,)
                            ).fetchone()
                        except sqlite3.OperationalError as error:
                            if not _is_missing_table(error):
                                raise
                            _memo_discard(key)
                        else:
                            if not has_cleanup:
                                self._cleanup_remote_backfill(conn)
                            return conn
                    else:
                        _memo_discard(key)
            if int(
                conn.execute("PRAGMA user_version").fetchone()[0]
            ) < SCHEMA_VERSION or not _has_tables(conn, _SCHEMA_TABLES):
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    # Re-checked under the lock: two processes racing a fresh
                    # or schema-reset file both see version < SCHEMA_VERSION or
                    # missing tables, and only the winner creates.
                    if int(
                        conn.execute("PRAGMA user_version").fetchone()[0]
                    ) < SCHEMA_VERSION or not _has_tables(conn, _SCHEMA_TABLES):
                        for statement in _SCHEMA:
                            conn.execute(statement)
                        conn.execute("INSERT OR IGNORE INTO meta(k, v) VALUES ('next_seq', '1')")
                        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            # ADD-IF-MISSING, and OUTSIDE the version gate on purpose. `CREATE
            # TABLE IF NOT EXISTS` is a no-op on an existing file, and a store
            # written by any build that already declared this SCHEMA_VERSION
            # never re-enters the block above — so gating the ALTERs on the
            # version is exactly the hole that made an older store answer
            # "no such column" on every route (round-4 R5-1 review, MAJOR).
            # The column LIST is the contract; the version is not.
            self._ensure_columns(conn)
            self._cleanup_remote_backfill(conn)
            wal_ok = self._adopt_wal(conn, busy_timeout_ms=busy_ms)
            schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
            verified_key, verified_non_empty = _inode_key(self.path)
            if verified_key is not None and verified_non_empty and schema_version > 0:
                _memo_set(_VERIFIED_READ_INODES, verified_key, schema_version)
                if wal_ok:
                    _memo_set(_VERIFIED_WRITE_INODES, verified_key, schema_version)
            return conn
        except sqlite3.DatabaseError as error:
            if _is_corrupt(error) or _is_missing_table(error):
                _memo_evict_path(self.path)
            conn.close()
            raise
        except BaseException:
            conn.close()
            raise

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection) -> None:
        """Add any `_ADDED_COLUMNS` an existing store predates, then stop.

        A READ of ``table_info`` first, so the common case costs one metadata
        query and takes no write lock; only a store that genuinely predates a
        column enters a transaction. Read from the table rather than from
        ``user_version`` because a half-upgraded or hand-repaired file must
        converge instead of failing on a duplicate column.
        """
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='items'"
        ).fetchone():
            return
        present = {str(row[1]) for row in conn.execute("PRAGMA table_info(items)").fetchall()}
        missing = [(column, alter) for column, alter in _ADDED_COLUMNS if column not in present]
        if not missing:
            return
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            # Re-read under the lock: two processes racing an old store must not
            # both ALTER (the loser would die on "duplicate column name").
            present = {str(row[1]) for row in conn.execute("PRAGMA table_info(items)").fetchall()}
            for column, alter in missing:
                if column not in present:
                    conn.execute(alter)
                    logger.info("notifications: store upgraded with column %s", column)

    @classmethod
    def _cleanup_remote_backfill(cls, conn: sqlite3.Connection) -> None:
        """ONE-TIME: mark READ the forwarded rows the v0.102.2 backfill flooded in.

        WHY (operator rule, 2026-11-13). The first ``lop serve`` poll after
        v0.102.2 installed wrote one unread ``remote-done:`` row per historic
        mesh-node session (127 measured in four seconds) and 34 unread
        ``remote-notice:`` rows for notices months old, all stamped with the
        sync time. The producer is fixed at the source
        (``notifications/remote_attention``); this clears what it already wrote.

        CONSTRAINTS. Runs once per store (``meta`` flag :data:`CLEANUP_META_KEY`,
        re-checked under ``BEGIN IMMEDIATE`` so racing processes mark once).
        Touches ONLY unread rows whose key starts with
        :data:`CLEANUP_KEY_PREFIXES` — never a park (``gate:``/``remote-gate:``),
        an ask, or any other item — and only MARKS THEM READ with ``read_via =``
        :data:`CLEANUP_VIA`; nothing is deleted. Each row's prior read marks are
        recorded under the flag so :meth:`undo_remote_backfill_cleanup` can
        restore exactly those rows. One ``meta`` read per connection otherwise.
        """
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='items'"
        ).fetchone():
            return
        if conn.execute("SELECT 1 FROM meta WHERE k=?", (CLEANUP_META_KEY,)).fetchone():
            return
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM meta WHERE k=?", (CLEANUP_META_KEY,)).fetchone():
                return
            stamp = now_ms()
            prefix_sql = " OR ".join("substr(key, 1, ?) = ?" for _ in CLEANUP_KEY_PREFIXES)
            prefix_params: list[Any] = []
            for prefix in CLEANUP_KEY_PREFIXES:
                prefix_params += [len(prefix), prefix]
            rows = conn.execute(
                "SELECT id, revision, read_rev, read_at, read_via FROM items "
                f"WHERE ({prefix_sql}) AND read_rev < revision ORDER BY seq",
                prefix_params,
            ).fetchall()
            marked: dict[str, list[Any]] = {}
            for row in rows:
                seq = cls._next_seq(conn)
                conn.execute(
                    "UPDATE items SET seq=?, read_rev=revision, read_at=?, read_via=? WHERE id=?",
                    (seq, stamp, CLEANUP_VIA, row["id"]),
                )
                marked[str(row["id"])] = [
                    int(row["revision"]),
                    int(row["read_rev"]),
                    row["read_at"],
                    row["read_via"],
                ]
            conn.execute(
                "INSERT INTO meta(k, v) VALUES (?, ?)",
                (CLEANUP_META_KEY, json.dumps({"at": stamp, "rows": marked}, sort_keys=True)),
            )
        if marked:
            logger.info(
                "notifications: marked %d forwarded remote rows read (%s)", len(marked), CLEANUP_VIA
            )

    def remote_backfill_cleanup_record(self, *, read_only: bool = False) -> dict[str, Any] | None:
        """The one-time cleanup's record (``{"at", "rows", ["undone_at"]}``), or ``None``.

        Opens a WRITE connection by default, on purpose: opening is what runs
        the cleanup, so asking about it on a store that has not been opened
        since the upgrade answers with the record it just wrote rather than
        "none". ``read_only`` (the CLI's ``--dry-run``, QA round 1 Q2) reads
        over ``mode=ro`` instead, so it never triggers the cleanup; ``None``
        then may mean "not run yet" — :meth:`remote_backfill_pending` counts
        what it would mark.
        """

        def body(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute("SELECT v FROM meta WHERE k=?", (CLEANUP_META_KEY,)).fetchone()
            if row is None:
                return None
            data = json.loads(str(row[0]))
            return data if isinstance(data, dict) else None

        if read_only:
            return self._read(body, None, "remote_backfill_cleanup_record")
        return self._write(body, "remote_backfill_cleanup_record")

    def remote_backfill_pending(self) -> int:
        """How many rows the one-time cleanup WOULD mark read, read-only (Q2).

        The same selection as :meth:`_cleanup_remote_backfill` (prefix and
        unread), counted over ``mode=ro`` so a dry run writes nothing. 0 once
        the cleanup has run: it is one-time, so nothing more would be marked.
        """

        def body(conn: sqlite3.Connection) -> int:
            if conn.execute("SELECT 1 FROM meta WHERE k=?", (CLEANUP_META_KEY,)).fetchone():
                return 0
            prefix_sql = " OR ".join("substr(key, 1, ?) = ?" for _ in CLEANUP_KEY_PREFIXES)
            params: list[Any] = []
            for prefix in CLEANUP_KEY_PREFIXES:
                params += [len(prefix), prefix]
            row = conn.execute(
                f"SELECT COUNT(*) FROM items WHERE ({prefix_sql}) AND read_rev < revision",
                params,
            ).fetchone()
            return int(row[0])

        return self._read(body, 0, "remote_backfill_pending")

    def undo_remote_backfill_cleanup(self, *, dry_run: bool = False) -> int:
        """Restore the read marks :meth:`_cleanup_remote_backfill` replaced. Returns rows restored.

        RESTORES EXACTLY THOSE ROWS, and only while they are still the cleanup's:
        a row the operator has since read or dismissed for themselves, or one
        updated to a new revision (unread again by the store's own rule), carries
        a different ``read_via``/``revision`` and is left alone. Idempotent — a
        second undo finds no row still marked :data:`CLEANUP_VIA`. The flag
        stays (with ``undone_at``) so the cleanup never re-runs on the next open.
        ``dry_run`` counts over a read-only connection, so it never writes —
        not even the cleanup a write open would run (QA round 1, Q2).
        ``undone_at`` records the first undo that restored anything (or the
        first undo at all); a repeat that restores nothing leaves it (Q3).
        """

        def body(conn: sqlite3.Connection) -> int:
            row = conn.execute("SELECT v FROM meta WHERE k=?", (CLEANUP_META_KEY,)).fetchone()
            if row is None:
                return 0
            data = json.loads(str(row[0]))
            marked = data.get("rows") if isinstance(data, dict) else None
            if not isinstance(marked, dict):
                return 0
            restored = 0
            for item_id, prior in marked.items():
                if not isinstance(prior, list) or len(prior) != 4:
                    continue
                revision, read_rev, read_at, read_via = prior
                current = conn.execute(
                    "SELECT revision, read_via FROM items WHERE id=?", (item_id,)
                ).fetchone()
                if (
                    current is None
                    or current["read_via"] != CLEANUP_VIA
                    or int(current["revision"]) != int(revision)
                ):
                    continue
                restored += 1
                if dry_run:
                    continue
                conn.execute(
                    "UPDATE items SET seq=?, read_rev=?, read_at=?, read_via=? WHERE id=?",
                    (self._next_seq(conn), int(read_rev), read_at, read_via, item_id),
                )
            if not dry_run and (restored or not data.get("undone_at")):
                data["undone_at"] = now_ms()
                conn.execute(
                    "UPDATE meta SET v=? WHERE k=?",
                    (json.dumps(data, sort_keys=True), CLEANUP_META_KEY),
                )
            return restored

        if dry_run:
            return self._read(body, 0, "undo_remote_backfill_cleanup")
        return self._write(body, "undo_remote_backfill_cleanup")

    @staticmethod
    def _adopt_wal(conn: sqlite3.Connection, *, busy_timeout_ms: int) -> bool:
        """Best-effort WAL; a store that cannot convert keeps working as is."""
        conn.execute(f"PRAGMA busy_timeout={min(_WAL_BUSY_TIMEOUT_MS, busy_timeout_ms)}")
        try:
            row = conn.execute("PRAGMA journal_mode=WAL").fetchone()
            return row is not None and str(row[0]).lower() == "wal"
        except sqlite3.Error as error:
            logger.debug("notifications: WAL conversion deferred: %s", error)
            return False
        finally:
            conn.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")

    def _connect_read_only(
        self, *, busy_timeout_ms: int | None = None, migrate: bool = True
    ) -> sqlite3.Connection | None:
        """A ``mode=ro`` connection, or ``None`` when the store does not exist.

        Readers never create the file: an absent store is the ordinary state of
        a machine where no agent has notified yet, and a reader that created it
        would move the doorbell it is about to be woken by.
        """
        key, non_empty = _inode_key(self.path)
        if key is None:
            return None
        if not non_empty:
            # A 0-byte placeholder or in-place truncated file has no tables;
            # evict any stale memo and answer empty without creating tables.
            _memo_discard(key)
            return None
        timeout_ms = _BUSY_TIMEOUT_MS if busy_timeout_ms is None else max(0, int(busy_timeout_ms))
        connect_timeout_s = (
            _CONNECT_TIMEOUT_S if busy_timeout_ms is None else max(0.05, timeout_ms / 1000.0)
        )
        conn = sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True, timeout=connect_timeout_s)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout={timeout_ms}")
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA cache_size=-4000")
            cached_version = _memo_get(_VERIFIED_READ_INODES, key)
            if cached_version is not None:
                current_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                if current_version == cached_version and current_version > 0:
                    return conn
                _memo_discard(key)
            if int(conn.execute("PRAGMA user_version").fetchone()[0]) < 1:
                # A placeholder a first writer has not populated yet.
                _memo_discard(key)
                conn.close()
                return None
            if not _has_tables(conn, _READ_TABLES):
                # Same-inode schema reset (e.g. ``DROP TABLE items``) leaves a
                # non-empty file without core tables; stay read-only and report empty.
                _memo_discard(key)
                conn.close()
                return None
            # AN OLD STORE IS NOT A READ ERROR (R5-1 review, MAJOR). A reader
            # opens `mode=ro`, which cannot ALTER, so a file written before a
            # column existed would fail every read with "no such column" and the
            # route would answer 500 with no recovery. Upgrading is a WRITE, so
            # hand this open to the migrating path once and read the result;
            # the common case (columns already present) stays read-only and
            # takes no write lock.
            present = {str(row[1]) for row in conn.execute("PRAGMA table_info(items)").fetchall()}
            if any(column not in present for column, _ in _ADDED_COLUMNS):
                conn.close()
                return self._connect_once() if migrate else None
            schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
            if schema_version > 0:
                _memo_set(_VERIFIED_READ_INODES, key, schema_version)
        except sqlite3.DatabaseError as error:
            if _is_corrupt(error) or _is_missing_table(error):
                _memo_evict_path(self.path)
            conn.close()
            raise
        except BaseException:
            conn.close()
            raise
        return conn

    def _retry(self, operation: Callable[[], _T], what: str) -> _T:
        last: sqlite3.OperationalError | None = None
        for attempt in range(_CONTENTION_ATTEMPTS):
            try:
                return operation()
            except sqlite3.OperationalError as error:
                if not _is_contention(error):
                    raise
                last = error
                if attempt + 1 < _CONTENTION_ATTEMPTS:
                    time.sleep(_CONTENTION_BACKOFF_S)
        assert last is not None
        raise NotificationStoreBusy(
            f"notifications store stayed busy through {_CONTENTION_ATTEMPTS} attempts "
            f"({what}): {last}",
            error=last,
        ) from last

    def _write(self, body: Callable[[sqlite3.Connection], _T], what: str) -> _T:
        def run() -> _T:
            for attempt in range(2):
                with closing(self._connect()) as conn:
                    try:
                        with conn:
                            conn.execute("BEGIN IMMEDIATE")
                            return body(conn)
                    except sqlite3.OperationalError as error:
                        if _is_missing_table(error) and attempt == 0:
                            _memo_evict_path(self.path)
                            continue
                        raise
                    except sqlite3.DatabaseError as error:
                        if _is_corrupt(error):
                            _memo_evict_path(self.path)
                        raise
            raise RuntimeError("unreachable")  # pragma: no cover

        return self._retry(run, what)

    def _read(
        self,
        body: Callable[[sqlite3.Connection], _T],
        empty: _T,
        what: str,
        *,
        busy_timeout_ms: int | None = None,
        retry: bool = True,
        migrate: bool = True,
    ) -> _T:
        def run() -> _T:
            for attempt in range(2):
                if not migrate:
                    conn = self._connect_read_only(busy_timeout_ms=busy_timeout_ms, migrate=False)
                elif busy_timeout_ms is None:
                    conn = self._connect_read_only()
                else:
                    conn = self._connect_read_only(busy_timeout_ms=busy_timeout_ms)
                if conn is None:
                    return empty
                with closing(conn):
                    try:
                        return body(conn)
                    except sqlite3.OperationalError as error:
                        if _is_missing_table(error):
                            _memo_evict_path(self.path)
                            if attempt == 0:
                                continue
                            return empty
                        raise
                    except sqlite3.DatabaseError as error:
                        if _is_corrupt(error):
                            _memo_evict_path(self.path)
                        raise
            return empty

        if not retry:
            try:
                return run()
            except sqlite3.OperationalError as error:
                if _is_contention(error):
                    raise NotificationStoreBusy(
                        f"notifications store busy ({what}): {error}", error=error
                    ) from error
                raise
        return self._retry(run, what)

    @staticmethod
    def _next_seq(conn: sqlite3.Connection) -> int:
        """Stamp the next machine-wide sequence inside the caller's transaction."""
        row = conn.execute("SELECT v FROM meta WHERE k='next_seq'").fetchone()
        seq = int(row[0]) if row is not None else 1
        conn.execute(
            "INSERT INTO meta(k, v) VALUES ('next_seq', ?) "
            "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
            (str(seq + 1),),
        )
        return seq

    @staticmethod
    def item_changes(row: Mapping[str, Any], op: str) -> bool:
        """Share state semantics with receipt-backed operations, not two implementations."""
        read = int(row["read_rev"]) >= int(row["revision"])
        dismissed = row["dismissed_at"] is not None
        return {
            "read": not read,
            "unread": read,
            "dismiss": not dismissed,
            "undismiss": dismissed,
        }[op]

    @classmethod
    def write_item(
        cls, conn: sqlite3.Connection, row: Mapping[str, Any], op: str, stamp: int, via: str
    ) -> int:
        """Advance the common sequence inside the caller's transaction.

        Receipt snapshots must commit atomically with this state write. Keeping
        the primitive connection-bound lets both callers preserve that boundary.
        """
        seq = cls._next_seq(conn)
        if op == "read":
            conn.execute(
                "UPDATE items SET seq=?, read_rev=revision, read_at=?, read_via=? WHERE id=?",
                (seq, stamp, via, row["id"]),
            )
        elif op == "unread":
            conn.execute(
                "UPDATE items SET seq=?, read_rev=0, read_at=NULL, read_via=NULL, "
                "read_surface=NULL WHERE id=?",
                (seq, row["id"]),
            )
        elif op == "dismiss":
            conn.execute(
                "UPDATE items SET seq=?, dismissed_at=?, dismissed_via=? WHERE id=?",
                (seq, stamp, via, row["id"]),
            )
        else:
            conn.execute(
                "UPDATE items SET seq=?, dismissed_at=NULL, dismissed_via=NULL WHERE id=?",
                (seq, row["id"]),
            )
        return seq

    # -- the notify write -------------------------------------------------

    @staticmethod
    def _exclude_system_keys_sql() -> tuple[str, list[Any]]:
        """SQL predicate and bind params excluding :data:`SYSTEM_KEY_PREFIXES`."""
        sql = " AND ".join("substr(key, 1, ?) != ?" for _ in SYSTEM_KEY_PREFIXES)
        params: list[Any] = []
        for prefix in SYSTEM_KEY_PREFIXES:
            params.extend((len(prefix), prefix))
        return sql, params

    @classmethod
    def _session_unread_count(cls, conn: sqlite3.Connection, session_id: str) -> int:
        """Undismissed unread agent-owned rows (all priorities) open in ``session_id``.

        Excludes :data:`SYSTEM_KEY_PREFIXES` so system rows (parked gates,
        Team Bridge holds, forwarded notices) never count toward the agent
        unread cap or unread-count tool hint.
        """
        sys_sql, sys_params = cls._exclude_system_keys_sql()
        row = conn.execute(
            "SELECT COUNT(*) FROM items "
            f"WHERE session_id=? AND dismissed_at IS NULL AND read_rev < revision AND {sys_sql}",
            [session_id, *sys_params],
        ).fetchone()
        return int(row[0]) if row is not None else 0

    @classmethod
    def _format_session_unread_keys(cls, conn: sqlite3.Connection, session_id: str) -> str:
        """Up to 5 current unread agent-owned ``(key, title)`` pairs for refusal hints.

        Excludes :data:`SYSTEM_KEY_PREFIXES` so a refusal never suggests a
        reserved system key that ``execute_notify`` forbids the model from writing.
        """
        sys_sql, sys_params = cls._exclude_system_keys_sql()
        rows = conn.execute(
            "SELECT key, title FROM items "
            f"WHERE session_id=? AND dismissed_at IS NULL AND read_rev < revision AND {sys_sql} "
            "ORDER BY updated_at DESC, id DESC LIMIT 5",
            [session_id, *sys_params],
        ).fetchall()
        if not rows:
            return ""
        parts: list[str] = []
        for row in rows:
            row_key = str(row["key"] or "").strip()
            row_title = excerpt(str(row["title"] or ""), 60)
            if row_key:
                parts.append(f"`{row_key}` ({row_title!r})")
            else:
                parts.append(f"(no key: {row_title!r})")
        return f" (existing keys: {', '.join(parts)})"

    @staticmethod
    def _once_receipt_key(key: str) -> str:
        if not key or key != key.strip() or len(key) > KEY_MAX:
            raise ValueError("notify_once requires a canonical item key")
        return "notify_once:" + hashlib.sha256(key.encode("utf-8")).hexdigest()

    @staticmethod
    def _has_once_receipt(conn: sqlite3.Connection, receipt: str) -> bool:
        return conn.execute("SELECT 1 FROM meta WHERE k=?", (receipt,)).fetchone() is not None

    def has_notify_once_receipt(self, key: str) -> bool:
        """Whether this exact effect was recorded, independent of item retention."""
        receipt = self._once_receipt_key(key)
        return self._read(
            lambda conn: self._has_once_receipt(conn, receipt), False, "notify_once_receipt"
        )

    def notify_once(
        self,
        session_id: str,
        *,
        key: str,
        title: str,
        body_md: str,
        priority: Callable[[], str],
        allow_create: bool,
        ordinary_key: str | None = None,
        is_current: Callable[[], bool] | None = None,
    ) -> Literal["created", "standing", "nonstanding", "skipped", "stale"]:
        """Publish a system notice once per inbox, even if its session moves.

        A receipt outlives a pruned/deleted item. An extant pre-upgrade item
        (even dismissed) can prove publication too. Report whether any such
        item is standing, even when the caller is capped and cannot publish.

        ``ordinary_key`` opts out of creating/adopting a receipt: fall back to
        a normal session-keyed write ONLY when no receipt exists. Check and
        write in one transaction so this cannot race a once-only publication.
        ``is_current`` can reject a stale caller after this write lock is acquired.
        """
        receipt = self._once_receipt_key(key)

        def body(
            conn: sqlite3.Connection,
        ) -> Literal["created", "standing", "nonstanding", "skipped", "stale"]:
            if is_current is not None and not is_current():
                return "stale"
            recorded = self._has_once_receipt(conn, receipt)
            if recorded or ordinary_key is None:
                # Prefer a live item; inspect legacy proof before pruning could remove it.
                item = conn.execute(
                    "SELECT dismissed_at FROM items WHERE key<>'' AND key=? "
                    "ORDER BY dismissed_at LIMIT 1",
                    (key,),
                ).fetchone()
                if recorded:
                    return "standing" if item is not None and item[0] is None else "nonstanding"
            else:
                item = None
            if item is None:
                if not allow_create:
                    return "skipped"
                self._prepare_notify(
                    session_id,
                    title=title,
                    body_md=body_md,
                    priority=priority(),
                    key=key if ordinary_key is None else ordinary_key,
                )(conn)
            if ordinary_key is None:
                conn.execute("INSERT INTO meta(k, v) VALUES (?, '1')", (receipt,))
            if item is None:
                return "created"
            return "standing" if item[0] is None else "nonstanding"

        return self._write(body, "notify_once")

    def record_team_restore_refusal(
        self,
        session_id: str,
        *,
        cause: str,
        code: Literal["changed", "unverified"],
        team_id: str,
        title: str,
        body_md: str,
        session_title: str = "",
        after_reattach: bool = False,
    ) -> NotifyOutcome | None:
        """Persist the current refusal and its system-owned inbox item together.

        Reading, dismissal or retention must not re-arm the same episode.
        Only a different observed cause or a successful reattach does. A
        refused write records neither the receipt nor the item.
        """
        receipt = _TEAM_RESTORE_REFUSAL + session_id

        def write(conn: sqlite3.Connection) -> NotifyOutcome | None:
            prior = conn.execute("SELECT v FROM meta WHERE k=?", (receipt,)).fetchone()
            if not after_reattach and prior is not None and prior[0] == cause:
                # A genuine repeat can restore the typed metadata of a V1
                # episode whose item was evicted; do not recreate the item or
                # infer a cause from retained prose.
                if team_not_attached(code, team_id) is not None:
                    conn.execute(
                        "INSERT OR IGNORE INTO meta(k, v) VALUES (?, ?)",
                        (_TEAM_RESTORE_CURRENT_CLAIM + session_id, json.dumps([code, team_id])),
                    )
                return None
            key = TEAM_NOT_ATTACHED_STORAGE_PREFIX + new_item_id()
            if conn.execute(
                "SELECT 1 FROM items WHERE session_id=? AND key=?", (session_id, key)
            ).fetchone():
                # As with an item-id collision, retry on the next opening;
                # never certify an old ordinary writer's colliding row.
                raise NotifyRefused("key_collision", "team restore notice key collision")
            result = self._prepare_notify(
                session_id,
                key=key,
                title=title,
                body_md=body_md,
                session_title=session_title,
            )(conn)
            if team_id:
                conn.execute(
                    "UPDATE items SET team_restore_code=?, team_restore_team_id=? WHERE id=?",
                    (code, team_id, result.item_id),
                )
            # Link the receipt to the one current item without repurposing the
            # cause fingerprint (dedup survives read/dismissal or item retention).
            conn.executemany(
                "INSERT OR REPLACE INTO meta(k, v) VALUES (?, ?)",
                (
                    (receipt, cause),
                    (_TEAM_RESTORE_CURRENT_ITEM + session_id, result.item_id),
                    # Resolution is an attachment transition, not reading or
                    # pruning an owner inbox item before HEAD comes online.
                    (_TEAM_RESTORE_CURRENT_CLAIM + session_id, json.dumps([code, team_id])),
                ),
            )
            return result

        return self._write(write, "team_restore_refusal")

    def clear_team_restore_refusal(self, session_id: str) -> None:
        """Re-arm only after a real attachment; don't create/open a writer for a miss."""
        receipt = _TEAM_RESTORE_REFUSAL + session_id
        if self._read(
            lambda conn: self._has_once_receipt(conn, receipt), False, "team_restore_refusal"
        ):
            self._write(
                lambda conn: conn.execute(
                    "DELETE FROM meta WHERE k IN (?, ?, ?)",
                    (
                        receipt,
                        _TEAM_RESTORE_CURRENT_ITEM + session_id,
                        _TEAM_RESTORE_CURRENT_CLAIM + session_id,
                    ),
                ),
                "team_restore_reattached",
            )

    def mirror_team_restore_notice(
        self,
        session_id: str,
        *,
        source: TeamRestoreSource,
        claim: TeamNotAttached,
        title: str,
        body_md: str,
        is_current: Callable[[], bool],
    ) -> NotifyOutcome | Literal["unchanged"] | None:
        """Return None for a retryable refusal; charge only an actual admission.

        Cause receipts outlive items and moves. The canonical session id, code
        and stable team id do not depend on any issuer clock, revision or key.
        The rolling quota keeps at most eight local admission times per device,
        also across restart. A failed custody check rolls the whole write back.
        """
        if (
            not is_team_restore_session_id(session_id)
            or team_not_attached(claim.code, claim.team_id) is None
        ):
            return None
        canonical_cause = json.dumps([session_id, claim.code, claim.team_id]).encode()
        cause = hashlib.sha256(canonical_cause).hexdigest()
        receipt = _TEAM_RESTORE_ADMISSION + cause
        window_key = _TEAM_RESTORE_WINDOW + source.device_id
        # Keep the existing remote Open action (it addresses device + session
        # from this key), but never let the owning peer choose the item key.
        item_tag = f"{TEAM_NOT_ATTACHED_KEY_PREFIX}{cause[:32]}"
        key = f"remote-notice:{source.device_id}:{session_id}:{item_tag}"

        def write(conn: sqlite3.Connection) -> NotifyOutcome | Literal["unchanged"] | None:
            if self._has_once_receipt(conn, receipt):
                return "unchanged"
            stamp = now_ms()
            prior = conn.execute("SELECT v FROM meta WHERE k=?", (window_key,)).fetchone()
            recent = [
                at
                for at in (json.loads(prior[0]) if prior else ())
                if at > stamp - TEAM_RESTORE_WINDOW_MS
            ]
            if len(recent) >= TEAM_RESTORE_ADMISSIONS_PER_WINDOW:
                return None
            if conn.execute(
                "SELECT 1 FROM items WHERE session_id=? AND key=?", (session_id, key)
            ).fetchone():
                return "unchanged"  # Do not take over an unexpected colliding row.
            result = self._prepare_notify(
                session_id, key=key, title=title, body_md=body_md, now=stamp
            )(conn)
            conn.executemany(
                "INSERT OR REPLACE INTO meta(k, v) VALUES (?, ?)",
                ((receipt, "1"), (window_key, json.dumps([*recent, stamp]))),
            )
            # Re-read after SQLite acquired the write lock and as the final
            # admission decision. The catalogue and its cache are not authority.
            if not is_current():
                raise NotifyRefused("team_restore_source_stale", "team restore source is stale")
            return result

        try:
            return self._write(write, "mirror_team_restore_notice")
        except NotifyRefused as refusal:
            if refusal.reason != "team_restore_source_stale":
                raise
            return None

    def notify(
        self,
        session_id: str,
        *,
        title: str,
        body_md: str = "",
        priority: str = "normal",
        key: str = "",
        links: Iterable[Mapping[str, Any]] | None = None,
        anchor_id: str = "",
        session_title: str = "",
        agent_id: str = "",
        team_id: str = "",
        now: int | None = None,
        episode: str = "",
        suppress_banner: bool = False,
        agent_budget: bool = False,
    ) -> NotifyOutcome:
        """Create or update one item (collapse table: contract §1.3).

        ``episode`` is a WRITER-OWNED identity folded into the collapse digest,
        for a writer whose same key and same words can describe two different
        events. The remote-attention forwarder (``notifications/
        remote_attention``) is the one user: two turns that finish on a peer
        read "Finished on <device>" both times, and without this the second
        completion would collapse into the first as ``unchanged`` and never
        reach the operator. Passing the completion token here makes a NEW
        completion an update (unread again) while a REPEAT of the same token —
        a restarted watcher, or the TUI and ``lop serve`` both forwarding —
        stays ``unchanged``. Empty (every other caller) leaves the digest
        byte-identical to before, so no existing row's collapse changes.

        ``suppress_banner`` keeps the delivery watermark in step with the new
        revision (``delivered_rev = revision``) inside the same transaction so
        an update raised inside a producer's banner cooldown (e.g. a flapping
        credential reopened with ``rearm_banner=False``) stays live and unread
        in the inbox without leaking into :meth:`undelivered` or firing a
        delayed banner after the cooldown expires.

        ``agent_budget`` applies the tighter per-session unread and hourly
        new-row caps enforced ONLY on agent-callable ``notify`` tool writes
        (keyed in-place updates remain unlimited; ``high`` receives emergency
        headroom). System writers (gates, repair, VPN, remote parks, holds)
        keep ``agent_budget=False`` under :data:`NEW_ITEMS_PER_HOUR`.

        Every changed revision starts unread: session presence cannot prove
        the new callout rendered. Only a subsequent per-item receipt or an
        explicit operator read gesture may acknowledge it.
        Raises :class:`NotifyRefused` over the unread or hourly new-item cap,
        and :class:`NotificationStoreBusy` when contention outlasts the budget.
        """
        body = self._prepare_notify(
            session_id,
            title=title,
            body_md=body_md,
            priority=priority,
            key=key,
            links=links,
            anchor_id=anchor_id,
            session_title=session_title,
            agent_id=agent_id,
            team_id=team_id,
            now=now,
            episode=episode,
            suppress_banner=suppress_banner,
            agent_budget=agent_budget,
        )
        return self._write(body, "notify")

    def _prepare_notify(
        self,
        session_id: str,
        *,
        title: str,
        body_md: str = "",
        priority: str = "normal",
        key: str = "",
        links: Iterable[Mapping[str, Any]] | None = None,
        anchor_id: str = "",
        session_title: str = "",
        agent_id: str = "",
        team_id: str = "",
        now: int | None = None,
        episode: str = "",
        suppress_banner: bool = False,
        agent_budget: bool = False,
    ) -> Callable[[sqlite3.Connection], NotifyOutcome]:
        if priority not in _PRIORITY_RANK:
            raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
        title = " ".join(str(title or "").split())[:TITLE_MAX]
        if not title:
            raise ValueError("title must not be empty")
        body_md = str(body_md or "")[:BODY_MAX]
        key = str(key or "").strip()[:KEY_MAX]
        links_json = json.dumps(normalize_links(links), separators=(",", ":"), ensure_ascii=False)
        digest = content_hash(
            title, body_md, links_json + (f"\x1e{episode}" if episode else ""), priority
        )
        stamp = now if now is not None else now_ms()

        def body(conn: sqlite3.Connection) -> NotifyOutcome:
            self._maybe_prune(conn, stamp)
            existing = None
            if key:
                existing = conn.execute(
                    f"SELECT {_ITEM_COLUMNS} FROM items WHERE session_id=? AND key=?",
                    (session_id, key),
                ).fetchone()
            if existing is None:
                if agent_budget:
                    headroom = AGENT_HIGH_PRIORITY_HEADROOM if priority == "high" else 0
                    unread_cap = AGENT_UNREAD_CAP + headroom
                    active_unread = self._session_unread_count(conn, session_id)
                    if active_unread >= unread_cap:
                        existing_hint = self._format_session_unread_keys(conn, session_id)
                        raise NotifyRefused(
                            "unread_cap",
                            f"refused: this session already has {active_unread} unread inbox "
                            f"items{existing_hint}. Update an existing key in place (do not "
                            "embed SHAs/timestamps/run IDs), wait for the operator to clear "
                            "them, or keep routine updates in chat.",
                        )
                    hourly_cap = AGENT_NEW_ITEMS_PER_HOUR + headroom
                    sys_sql, sys_params = self._exclude_system_keys_sql()
                    recent = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM items "
                            f"WHERE session_id=? AND created_at>? AND {sys_sql}",
                            [session_id, stamp - _HOUR_MS, *sys_params],
                        ).fetchone()[0]
                    )
                    if recent >= hourly_cap:
                        existing_hint = self._format_session_unread_keys(conn, session_id)
                        raise NotifyRefused(
                            "rate_limited",
                            f"refused: this session already raised {recent} new inbox items "
                            f"in the last hour{existing_hint}. Update an existing key in place "
                            "(do not embed SHAs/timestamps/run IDs), wait for the hourly window "
                            "to roll over, or keep routine updates in chat.",
                        )
                else:
                    recent = conn.execute(
                        "SELECT COUNT(*) FROM items WHERE session_id=? AND created_at>?",
                        (session_id, stamp - _HOUR_MS),
                    ).fetchone()[0]
                    if int(recent) >= NEW_ITEMS_PER_HOUR:
                        raise NotifyRefused(
                            "rate_limited",
                            f"refused: this conversation already raised {NEW_ITEMS_PER_HOUR} new "
                            "items in the last hour. Pass a `key` so repeats update one item "
                            "instead of adding another.",
                        )
                item_id = new_item_id()
                seq = self._next_seq(conn)
                read = False
                conn.execute(
                    "INSERT INTO items (id, seq, session_id, session_title, agent_id, team_id, "
                    "priority, title, body_md, links_json, key, content_hash, revision, "
                    "repeat_count, anchor_id, created_at, updated_at, read_rev, read_at, "
                    "read_via, delivered_rev, delivered_by, delivered_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        item_id,
                        seq,
                        session_id,
                        session_title,
                        agent_id,
                        team_id,
                        priority,
                        title,
                        body_md,
                        links_json,
                        key,
                        digest,
                        anchor_id,
                        stamp,
                        stamp,
                        1 if read else 0,
                        stamp if read else None,
                        None,
                        1 if suppress_banner else 0,
                        "cooldown" if suppress_banner else None,
                        stamp if suppress_banner else None,
                    ),
                )
                session_unread = self._session_unread_count(conn, session_id)
                return NotifyOutcome("created", item_id, 1, 1, read, priority, seq, session_unread)

            current = _row_dict(existing)
            item_id = str(current["id"])
            dismissed = current["dismissed"]
            if current["content_hash"] == digest:
                session_unread = self._session_unread_count(conn, session_id)
                return NotifyOutcome(
                    "absorbed" if dismissed else "unchanged",
                    item_id,
                    int(current["revision"]),
                    int(current["repeat_count"]),
                    bool(current["read"]),
                    str(current["priority"]),
                    int(current["seq"]),
                    session_unread,
                )
            revision = int(current["revision"]) + 1
            repeat = int(current["repeat_count"]) + 1
            escalated = priority_rank(priority) > priority_rank(str(current["priority"]))
            revive = dismissed and escalated
            stays_dismissed = dismissed and not revive
            conn.execute(
                "INSERT OR REPLACE INTO item_history (item_id, revision, at, title, excerpt) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    item_id,
                    int(current["revision"]),
                    int(current["updated_at"]),
                    str(current["title"]),
                    excerpt(str(current["body_md"])),
                ),
            )
            conn.execute(
                "DELETE FROM item_history WHERE item_id=? AND revision NOT IN ("
                "SELECT revision FROM item_history WHERE item_id=? ORDER BY revision DESC LIMIT ?)",
                (item_id, item_id, HISTORY_CAP),
            )
            seq = self._next_seq(conn)
            read = False
            delivered_rev = revision if suppress_banner else int(current["delivered_rev"])
            delivered_by = (
                (str(current["delivered_by"] or "") or "cooldown")
                if suppress_banner
                else current["delivered_by"]
            )
            delivered_at = (
                (current["delivered_at"] if current["delivered_at"] is not None else stamp)
                if suppress_banner
                else current["delivered_at"]
            )
            conn.execute(
                "UPDATE items SET seq=?, priority=?, title=?, body_md=?, links_json=?, "
                "content_hash=?, revision=?, repeat_count=?, anchor_id=?, updated_at=?, "
                "read_rev=?, read_at=?, read_via=?, dismissed_at=?, dismissed_via=?, "
                "delivered_rev=?, delivered_by=?, delivered_at=? WHERE id=?",
                (
                    seq,
                    priority,
                    title,
                    body_md,
                    links_json,
                    digest,
                    revision,
                    repeat,
                    anchor_id or str(current["anchor_id"]),
                    stamp,
                    revision if read else int(current["read_rev"]),
                    stamp if read else current["read_at"],
                    current["read_via"],
                    current["dismissed_at"] if stays_dismissed else None,
                    current["dismissed_via"] if stays_dismissed else None,
                    delivered_rev,
                    delivered_by,
                    delivered_at,
                    item_id,
                ),
            )
            action = "absorbed" if stays_dismissed else ("revived" if revive else "updated")
            session_unread = self._session_unread_count(conn, session_id)
            return NotifyOutcome(
                action, item_id, revision, repeat, read, priority, seq, session_unread
            )

        return body

    # -- reads --------------------------------------------------------------

    def current_team_restore_claims(self, session_ids: Sequence[str]) -> dict[str, TeamNotAttached]:
        """Read only current unresolved episodes, in one snapshot for a catalogue page."""
        if not session_ids:
            return {}

        def read(conn: sqlite3.Connection) -> dict[str, TeamNotAttached]:
            out = {}
            # The item join is only a fallback for pre-V2 owner receipts. In
            # either format the live refusal receipt, not an unread item, is decisive.
            for row in conn.execute(
                "SELECT w.value, c.v, i.team_restore_code, i.team_restore_team_id "
                "FROM json_each(?) AS w JOIN meta r ON r.k=? || w.value "
                "LEFT JOIN meta c ON c.k=? || w.value "
                "LEFT JOIN meta p ON p.k=? || w.value "
                "LEFT JOIN items i ON i.id=p.v AND i.session_id=w.value AND i.revision=1 "
                "AND substr(i.key, 1, ?)=?",
                (
                    json.dumps(session_ids),
                    _TEAM_RESTORE_REFUSAL,
                    _TEAM_RESTORE_CURRENT_CLAIM,
                    _TEAM_RESTORE_CURRENT_ITEM,
                    len(TEAM_NOT_ATTACHED_STORAGE_PREFIX),
                    TEAM_NOT_ATTACHED_STORAGE_PREFIX,
                ),
            ):
                session_id, stored, code, team_id = row
                if stored is not None:
                    try:
                        code, team_id = json.loads(stored)
                    except (TypeError, ValueError):
                        continue
                claim = team_not_attached(code, team_id)
                if claim is not None:
                    out[session_id] = claim
            return out

        # A VIEW must not initialize or migrate an inbox, even on an old store.
        return self._read(read, {}, "current_team_restore_claims", migrate=False)

    def remote_notice_candidates(self, session_id: str, limit: int) -> list[dict[str, Any]]:
        """The ordinary notice page; the typed source has a separate read."""

        def read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            # Local history and a pre-existing ordinary row in the reserved
            # wire namespace must not take any slots in the ordinary scan.
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT id, key, revision, priority, title, updated_at FROM items "
                    "WHERE session_id=? AND dismissed_at IS NULL AND read_rev < revision "
                    "AND substr(key, 1, ?) != ? AND substr(key, 1, ?) != ? "
                    "ORDER BY updated_at DESC, id DESC LIMIT ?",
                    (
                        session_id,
                        len(TEAM_NOT_ATTACHED_KEY_PREFIX),
                        TEAM_NOT_ATTACHED_KEY_PREFIX,
                        len(TEAM_NOT_ATTACHED_STORAGE_PREFIX),
                        TEAM_NOT_ATTACHED_STORAGE_PREFIX,
                        limit,
                    ),
                )
            ]

        return self._read(read, [], "remote_notice_candidates")

    def list_items(
        self,
        *,
        state: str = "unread",
        priority: str | None = None,
        session_id: str | None = None,
        cursor: str | None = None,
        limit: int = 50,
        through_seq: int | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """One page of items, newest content first, and the next page's cursor.

        ``state``: ``unread`` (not dismissed, not read), ``all`` (not dismissed)
        or ``dismissed``.
        """
        if state not in ("unread", "all", "dismissed"):
            raise ValueError("state must be unread, all or dismissed")
        limit = max(1, min(int(limit), 100))
        clauses = ["dismissed_at IS NOT NULL" if state == "dismissed" else "dismissed_at IS NULL"]
        params: list[Any] = []
        if through_seq is not None:
            clauses.append("seq <= ?")
            params.append(through_seq)
        if state == "unread":
            clauses.append("read_rev < revision")
        if priority:
            clauses.append("priority = ?")
            params.append(priority)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        decoded = _decode_cursor(cursor)
        if decoded is not None:
            clauses.append("(updated_at < ? OR (updated_at = ? AND id < ?))")
            params.extend([decoded[0], decoded[0], decoded[1]])
        sql = (
            f"SELECT {_ITEM_COLUMNS} FROM items WHERE {' AND '.join(clauses)} "
            "ORDER BY updated_at DESC, id DESC LIMIT ?"
        )
        params.append(limit + 1)

        def body(conn: sqlite3.Connection) -> tuple[list[dict[str, Any]], str | None]:
            rows = [_row_dict(row) for row in conn.execute(sql, params)]
            next_cursor = None
            if len(rows) > limit:
                rows = rows[:limit]
                last = rows[-1]
                next_cursor = _encode_cursor(int(last["updated_at"]), str(last["id"]))
            return rows, next_cursor

        return self._read(body, ([], None), "list")

    def session_ids(self, ids: Sequence[str]) -> dict[str, str]:
        """One read for a batch of ids: ``{id: session_id}`` (CD6).

        A bulk gesture echoes up to 500 observed tokens, and asking the store
        one row at a time opened up to 500 read-only connections per "dismiss
        all from this conversation" — on the same store the feed stats every
        100 ms. One ``WHERE id IN (…)`` statement answers the one question the
        caller has (which session owns this id), and an id absent from the
        answer is a row this store does not own.
        """
        wanted = [str(one) for one in ids if one]
        if not wanted:
            return {}
        placeholders = ",".join("?" for _ in wanted)

        def body(conn: sqlite3.Connection) -> dict[str, str]:
            return {
                str(row["id"]): str(row["session_id"])
                for row in conn.execute(
                    f"SELECT id, session_id FROM items WHERE id IN ({placeholders})", wanted
                )
            }

        return self._read(body, {}, "session_ids")

    def get(self, item_id: str) -> dict[str, Any] | None:
        def body(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                f"SELECT {_ITEM_COLUMNS} FROM items WHERE id=?", (item_id,)
            ).fetchone()
            return _row_dict(row) if row is not None else None

        return self._read(body, None, "get")

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        """Read one item by id without creating the store (push-worker seam)."""
        return self.get(item_id)

    def high_water(self) -> int:
        """Latest stamped ``seq`` in the store, or ``0`` when absent/empty."""

        def body(conn: sqlite3.Connection) -> int:
            row = conn.execute("SELECT v FROM meta WHERE k='next_seq'").fetchone()
            return max(0, int(row[0]) - 1) if row is not None else 0

        return self._read(body, 0, "high_water")

    def high_priority_since_with_high_water(
        self, after_seq: int, *, limit: int = 64
    ) -> tuple[list[dict[str, Any]], int]:
        """Unread, undismissed ``priority='high'`` items past ``after_seq`` plus ``high_water``.

        Read-only (never creates ``notifications.db``), bounded by ``limit`` and
        executed inside one explicit read transaction so ``items`` and
        ``meta.next_seq`` observe the same WAL snapshot. When ``len(rows) < limit``
        the push worker can safely advance its cursor across trailing non-high
        or already-read rows up to ``high_water`` without missing concurrent writes.
        """
        cap = max(1, int(limit))

        def body(conn: sqlite3.Connection) -> tuple[list[dict[str, Any]], int]:
            conn.execute("BEGIN")
            try:
                rows = conn.execute(
                    f"SELECT {_ITEM_COLUMNS} FROM items "
                    "WHERE seq > ? AND priority = 'high' "
                    "AND dismissed_at IS NULL AND read_rev < revision "
                    "ORDER BY seq ASC LIMIT ?",
                    (int(after_seq), cap),
                ).fetchall()
                hw_row = conn.execute("SELECT v FROM meta WHERE k='next_seq'").fetchone()
                high_water = max(0, int(hw_row[0]) - 1) if hw_row is not None else 0
                return [_row_dict(row) for row in rows], high_water
            finally:
                conn.rollback()

        return self._read(body, ([], 0), "high_priority_since_with_high_water")

    def high_priority_since(self, after_seq: int, *, limit: int = 64) -> list[dict[str, Any]]:
        """Unread, undismissed ``priority='high'`` items with ``seq > after_seq``, oldest first.

        Read-only (never creates ``notifications.db``), bounded by ``limit`` and
        backed by ``items.seq``'s unique index so the mobile push worker can
        drain urgent rows incrementally without scanning the whole inbox.
        """
        rows, _high_water = self.high_priority_since_with_high_water(after_seq, limit=limit)
        return rows

    def changes_since_with_high_water(
        self, after_seq: int, *, limit: int = 256
    ) -> tuple[list[dict[str, Any]], int]:
        """Items in ANY priority/read/dismiss state with ``seq > after_seq``, plus ``high_water``.

        Read-only (never creates ``notifications.db``), bounded by ``limit`` and
        executed inside one explicit read transaction so ``items`` and
        ``meta.next_seq`` observe the same WAL snapshot. Unlike
        :meth:`high_priority_since_with_high_water`, this applies no read,
        dismiss or priority filter: the push worker's inbox read-sync cursor
        watches it to catch ``read``/``dismiss`` writes (which re-stamp ``seq``)
        on items of every priority, including already-read rows re-dismissing.
        """
        cap = max(1, int(limit))

        def body(conn: sqlite3.Connection) -> tuple[list[dict[str, Any]], int]:
            conn.execute("BEGIN")
            try:
                rows = conn.execute(
                    "SELECT id, session_id, seq, priority, revision, read_rev, dismissed_at "
                    "FROM items WHERE seq > ? ORDER BY seq ASC LIMIT ?",
                    (int(after_seq), cap),
                ).fetchall()
                hw_row = conn.execute("SELECT v FROM meta WHERE k='next_seq'").fetchone()
                high_water = max(0, int(hw_row[0]) - 1) if hw_row is not None else 0
                return [dict(row) for row in rows], high_water
            finally:
                conn.rollback()

        return self._read(body, ([], 0), "changes_since_with_high_water")

    def read_state_marks_with_high_water(
        self, *, limit: int = 16384
    ) -> tuple[dict[str, tuple[bool, bool]], int]:
        """Snapshot ``{item_id: (is_read, is_dismissed)}`` plus ``high_water``, ONE read snapshot.

        Read-only (never creates ``notifications.db``). Pairing the marks map
        with ``meta.next_seq`` inside a single read transaction lets the push
        worker seed its baseline and its cursor without a gap: a write stamped
        after that snapshot is guaranteed to be both ``seq > high_water`` and
        (for a pre-existing row) different from the marks recorded here.
        Bounded to the newest ``limit`` rows by ``seq`` if the table exceeds it.
        """
        cap = max(1, int(limit))

        def body(conn: sqlite3.Connection) -> tuple[dict[str, tuple[bool, bool]], int]:
            conn.execute("BEGIN")
            try:
                rows = conn.execute(
                    "SELECT id, read_rev, revision, dismissed_at FROM items "
                    "ORDER BY seq DESC LIMIT ?",
                    (cap,),
                ).fetchall()
                hw_row = conn.execute("SELECT v FROM meta WHERE k='next_seq'").fetchone()
                high_water = max(0, int(hw_row[0]) - 1) if hw_row is not None else 0
                marks = {
                    str(row["id"]): (
                        int(row["read_rev"]) >= int(row["revision"]),
                        row["dismissed_at"] is not None,
                    )
                    for row in rows
                }
                return marks, high_water
            finally:
                conn.rollback()

        return self._read(body, ({}, 0), "read_state_marks_with_high_water")

    def get_by_key(self, session_id: str, key: str) -> dict[str, Any] | None:
        """The item a session holds under ``key``, or ``None``.

        The read side of :meth:`notify`'s collapse key (one row per
        ``(session_id, key)``). Read-only: an absent store answers ``None`` and is
        never created, so a caller that only wants to know whether an alert it
        raised earlier is still standing does not move the doorbell.
        """
        if not key:
            return None

        def body(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                f"SELECT {_ITEM_COLUMNS} FROM items WHERE session_id=? AND key=?",
                (session_id, key),
            ).fetchone()
            return _row_dict(row) if row is not None else None

        return self._read(body, None, "get_by_key")

    def unread_with_key_prefix(self, prefix: str, *, limit: int = 200) -> list[dict[str, Any]]:
        """Unread, undismissed items whose ``key`` starts with ``prefix``, oldest first.

        For a writer that owns a key NAMESPACE and must reconcile its unread
        rows against an outside fact on every read rather than against process
        memory: the remote-attention forwarder marks a ``remote-done:`` row read
        once the owner's listing no longer claims that completion (QA round 1,
        Q1 — a receipt that landed while no watcher ran left the row unread for
        good, because the in-memory map that used to drive the settle started
        empty after a restart). One indexed query per poll instead of one
        lookup per listed session. Read-only, like :meth:`get_by_key`. ``%``
        and ``_`` in ``prefix`` are escaped, so the prefix is matched literally.
        """
        if not prefix:
            return []
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        params = (f"{escaped}%", max(1, int(limit)))

        def body(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            return [
                _row_dict(row)
                for row in conn.execute(
                    f"SELECT {_ITEM_COLUMNS} FROM items WHERE key LIKE ? ESCAPE '\\' "
                    "AND dismissed_at IS NULL AND read_rev < revision "
                    "ORDER BY created_at, id LIMIT ?",
                    params,
                )
            ]

        return self._read(body, [], "unread_with_key_prefix")

    def undismissed_with_key_prefix(
        self, prefix: str, *, containing: str = "", limit: int = 200
    ) -> list[dict[str, Any]]:
        """Undismissed items whose ``key`` starts with ``prefix``, read or not, oldest first.

        :meth:`unread_with_key_prefix` without the unread filter, for a namespace
        whose rows must be RETIRED by an outside fact even after the person read
        them: a forwarded ask row the operator opened is still "asking" until it
        is dismissed, so once the node no longer lists the ask the settle must
        reach it too (PR #4082 review round 1, R1-1 — a read row was never
        retired, and a later relay re-raised an answered card as live).
        ``containing`` narrows the match to keys that also hold that substring
        after the prefix, so read rows of OTHER kinds in the same namespace
        (forwarded notices, which stay undismissed for good) cannot crowd the
        wanted rows out of ``limit``. Both are matched literally. Read-only.
        """
        if not prefix:
            return []

        def _escape(text: str) -> str:
            return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

        pattern = (
            f"{_escape(prefix)}%{_escape(containing)}%" if containing else f"{_escape(prefix)}%"
        )
        params = (pattern, max(1, int(limit)))

        def body(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            return [
                _row_dict(row)
                for row in conn.execute(
                    f"SELECT {_ITEM_COLUMNS} FROM items WHERE key LIKE ? ESCAPE '\\' "
                    "AND dismissed_at IS NULL ORDER BY created_at, id LIMIT ?",
                    params,
                )
            ]

        return self._read(body, [], "undismissed_with_key_prefix")

    def find_by_key(self, key: str) -> list[dict[str, Any]]:
        """Every item holding ``key``, across all sessions (dismissed ones included).

        The cross-session counterpart of :meth:`get_by_key`, for a caller that
        raised a keyed item in a session it no longer knows (a restart after the
        designated session moved). Same read-only path: an absent store answers
        ``[]`` and is never created.
        """
        if not key:
            return []

        def body(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = conn.execute(
                f"SELECT {_ITEM_COLUMNS} FROM items WHERE key=? ORDER BY session_id",
                (key,),
            ).fetchall()
            return [_row_dict(row) for row in rows]

        return self._read(body, [], "find_by_key")

    def history(self, item_id: str) -> list[dict[str, Any]]:
        """Earlier versions of one item, newest first (at most :data:`HISTORY_CAP`)."""

        def body(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT revision, at, title, excerpt FROM item_history WHERE item_id=? "
                    "ORDER BY revision DESC",
                    (item_id,),
                )
            ]

        return self._read(body, [], "history")

    def recent_session_titles(
        self,
        session_id: str,
        *,
        since_ms: int,
        limit: int = 3,
        busy_timeout_ms: int = 250,
    ) -> list[str]:
        """Titles of recent undismissed items raised by ``session_id``.

        Uses ``items_session(session_id, updated_at DESC)`` over a read-only
        connection with a short bounded busy window and no retry so a peer
        message provenance hint can never stall delivery on lock contention.
        Returns ``[]`` without creating anything when the store does not exist.
        """
        if not session_id or limit <= 0:
            return []

        def body(conn: sqlite3.Connection) -> list[str]:
            rows = conn.execute(
                "SELECT title FROM items "
                "WHERE session_id=? AND dismissed_at IS NULL AND updated_at>? "
                "ORDER BY updated_at DESC, id DESC LIMIT ?",
                (session_id, int(since_ms), int(limit)),
            ).fetchall()
            return [str(row[0]) for row in rows if row[0]]

        return self._read(
            body, [], "recent_session_titles", busy_timeout_ms=busy_timeout_ms, retry=False
        )

    def counts(self) -> tuple[int, int]:
        """``(unread_count, high_water)`` from two indexed reads.

        ``priority='low'`` rows are badge-silent and excluded from
        ``unread_count``; use :meth:`counts_with_low` to read both the badge
        count and the silent ``low_unread_count`` in one snapshot.

        ``high_water`` is the last ``seq`` stamped (rows and ref marks share the
        counter), so it moves on every write including reads and dismisses —
        which is what a client bounding "mark all read" by it needs.
        """
        unread, _low_unread, high_water = self.counts_with_low()
        return unread, high_water

    def counts_with_low(self) -> tuple[int, int, int]:
        """``(unread_count, low_unread_count, high_water)`` in one snapshot.

        ``unread_count`` counts badge-visible unread rows (``priority != 'low'``);
        ``low_unread_count`` counts badge-silent ``priority = 'low'`` unread rows.
        """

        def body(conn: sqlite3.Connection) -> tuple[int, int, int]:
            row = conn.execute(
                "SELECT "
                "COALESCE(SUM(CASE WHEN priority != 'low' THEN 1 ELSE 0 END), 0), "
                "COALESCE(SUM(CASE WHEN priority = 'low' THEN 1 ELSE 0 END), 0) "
                "FROM items WHERE dismissed_at IS NULL AND read_rev < revision"
            ).fetchone()
            meta = conn.execute("SELECT v FROM meta WHERE k='next_seq'").fetchone()
            return (
                int(row[0]) if row is not None else 0,
                int(row[1]) if row is not None else 0,
                (int(meta[0]) - 1 if meta is not None else 0),
            )

        return self._read(body, (0, 0, 0), "counts")

    def counts_and_ref_states(
        self, refs: Sequence[str]
    ) -> tuple[int, int, dict[str, dict[str, Any]]]:
        """Read ``(unread_count, high_water, ref_states)`` in ONE read-only SQLite snapshot.

        ``priority='low'`` rows are badge-silent and excluded from
        ``unread_count``. Returns ``(0, 0, {})`` without creating anything when
        the database file does not exist.
        """
        unread, _low_unread, high_water, out = self.counts_with_low_and_ref_states(refs)
        return unread, high_water, out

    def counts_with_low_and_ref_states(
        self, refs: Sequence[str]
    ) -> tuple[int, int, int, dict[str, dict[str, Any]]]:
        """Read ``(unread_count, low_unread_count, high_water, ref_states)`` in ONE snapshot.

        Combines :meth:`counts_with_low` and :meth:`ref_states` into a single
        explicit read transaction on one connection so ``/notifications/count``
        never opens ``notifications.db`` twice and both halves observe one
        consistent WAL snapshot. Returns ``(0, 0, 0, {})`` without creating
        anything when the database file does not exist.
        """
        wanted = [ref for ref in refs if isinstance(ref, str)]

        def body(conn: sqlite3.Connection) -> tuple[int, int, int, dict[str, dict[str, Any]]]:
            conn.execute("BEGIN")
            try:
                counts_row = conn.execute(
                    "SELECT "
                    "COALESCE(SUM(CASE WHEN priority != 'low' THEN 1 ELSE 0 END), 0), "
                    "COALESCE(SUM(CASE WHEN priority = 'low' THEN 1 ELSE 0 END), 0) "
                    "FROM items WHERE dismissed_at IS NULL AND read_rev < revision"
                ).fetchone()
                unread = int(counts_row[0]) if counts_row is not None else 0
                low_unread = int(counts_row[1]) if counts_row is not None else 0
                row = conn.execute("SELECT v FROM meta WHERE k='next_seq'").fetchone()
                high_water = int(row[0]) - 1 if row is not None else 0
                out: dict[str, dict[str, Any]] = {}
                # Chunked under SQLite's default variable limit.
                for start in range(0, len(wanted), 500):
                    chunk = wanted[start : start + 500]
                    marks = ",".join("?" * len(chunk))
                    for ref_row in conn.execute(
                        f"SELECT ref, read_at, seq FROM ref_state WHERE ref IN ({marks})", chunk
                    ):
                        out[str(ref_row["ref"])] = dict(ref_row)
                return unread, low_unread, high_water, out
            finally:
                conn.rollback()

        return self._read(body, (0, 0, 0, {}), "counts_and_ref_states")

    def session_counts(self, *, through_seq: int | None = None) -> dict[str, dict[str, int]]:
        return self.session_facts(through_seq=through_seq)[0]

    def session_attention_facts(
        self, *, through_seq: int | None = None
    ) -> tuple[dict[str, dict[str, int]], dict[str, int], dict[str, int]]:
        """Per session: undismissed counts, badge-visible unread time, and urgent time, ONE query.

        WHY: the app's "Dismiss all from this conversation" header and confirm
        need, per conversation, the number of rows that gesture would clear. It
        used to page the WHOLE store 100 rows at a time to count them (6-9 s on
        a ~1k-row inbox). This is the same rule in one grouped read over the
        ``items_session`` index: every undismissed row, regardless of the
        page's state/priority filters, bounded by ``through_seq`` so the figure
        is taken at the same snapshot as the list response's ``high_water``
        (rows re-stamped after it are outside what the response authorizes).
        ``undismissed`` counts all undismissed rows (including ``low``) so
        dismiss-all totals stay accurate; ``unread`` counts only badge-visible
        unread rows (``priority != 'low'``).

        ``agent_unread`` records the latest unread ``updated_at`` across
        badge-visible explicit agent ``notify`` items (``priority != 'low'``,
        i.e. ``normal`` and ``high`` so older clients that only read
        ``agent_unread_at_ms`` never lose urgent items, while badge-silent
        ``low`` rows no longer lift conversations into Unread).
        ``agent_urgent`` narrows that to ``priority = 'high'`` so every surface
        can elevate urgent escalations into ``Needs you`` without a second
        SQLite query. A session appears only when it has at least one
        undismissed row. Open asks are not rows here and are never counted: the
        reel never dismisses one (§2.3).
        """
        # Explicit human callouts only (same ownership rules as the tool budget,
        # plus forwarded notify rows, never forwarded asks or parked gates).
        agent_sql, agent_params = self._exclude_system_keys_sql()
        callout_sql = (
            f"(({agent_sql}) OR "
            "(key GLOB 'remote-notice:*:*:*' AND key NOT GLOB 'remote-notice:*:*:remote-ask:*'))"
        )
        params: list[Any] = [*agent_params, *agent_params]
        sql = (
            "SELECT session_id, COUNT(*), "
            "COALESCE(SUM(CASE WHEN read_rev < revision AND priority != 'low' "
            "THEN 1 ELSE 0 END), 0), "
            f"MAX(CASE WHEN read_rev < revision AND priority != 'low' AND {callout_sql} "
            "THEN updated_at END), "
            f"MAX(CASE WHEN read_rev < revision AND priority = 'high' AND {callout_sql} "
            "THEN updated_at END) "
            "FROM items WHERE dismissed_at IS NULL"
        )
        if through_seq is not None:
            sql += " AND seq <= ?"
            params.append(through_seq)
        sql += " GROUP BY session_id"

        def body(
            conn: sqlite3.Connection,
        ) -> tuple[dict[str, dict[str, int]], dict[str, int], dict[str, int]]:
            counts: dict[str, dict[str, int]] = {}
            agent_unread: dict[str, int] = {}
            agent_urgent: dict[str, int] = {}
            for sid, total, unread, latest_unread, latest_urgent in conn.execute(sql, params):
                key = str(sid)
                counts[key] = {"undismissed": int(total), "unread": int(unread)}
                if latest_unread is not None:
                    agent_unread[key] = int(latest_unread)
                if latest_urgent is not None:
                    agent_urgent[key] = int(latest_urgent)
            return counts, agent_unread, agent_urgent

        return self._read(body, ({}, {}, {}), "session_counts")

    def session_facts(
        self, *, through_seq: int | None = None
    ) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
        """Backwards-compatible 2-tuple view of :meth:`session_attention_facts`."""
        counts, agent_unread, _agent_urgent = self.session_attention_facts(through_seq=through_seq)
        return counts, agent_unread

    def ref_states(self, refs: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Reel-side read marks for refs this store does not own (open asks)."""
        wanted = [ref for ref in refs if isinstance(ref, str)]
        if not wanted:
            return {}

        def body(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
            out: dict[str, dict[str, Any]] = {}
            # Chunked under SQLite's default variable limit.
            for start in range(0, len(wanted), 500):
                chunk = wanted[start : start + 500]
                marks = ",".join("?" * len(chunk))
                for row in conn.execute(
                    f"SELECT ref, read_at, seq FROM ref_state WHERE ref IN ({marks})", chunk
                ):
                    out[str(row["ref"])] = dict(row)
            return out

        return self._read(body, {}, "ref_states")

    # -- operator writes ---------------------------------------------------

    def apply(
        self,
        op: str,
        *,
        ids: Sequence[tuple[str, int]] | None = None,
        session_id: str | None = None,
        through_seq: int | None = None,
        all_items: bool = False,
        via: str = "explicit",
        now: int | None = None,
    ) -> ApplyResult:
        """Read / unread / dismiss / undismiss notify items. Token-bound (R10).

        Exactly one target: ``ids`` (each with the ``revision`` the caller
        rendered), or ``session_id`` + ``through_seq``, or ``all_items`` +
        ``through_seq``. Ask refs are NOT handled here: the route resolves them
        (an open ask is never dismissed through the reel) and calls
        :meth:`mark_refs` for their read marks.
        """
        if op not in ("read", "unread", "dismiss", "undismiss"):
            raise ValueError("op must be read, unread, dismiss or undismiss")
        targets = sum((ids is not None, session_id is not None, bool(all_items)))
        if targets != 1:
            raise ValueError("name exactly one target: ids, session_id or all")
        if ids is None and through_seq is None:
            raise ValueError("a by-session or all-items write needs through_seq")
        stamp = now if now is not None else now_ms()
        result = ApplyResult()

        def changes(row: Mapping[str, Any]) -> bool:
            return self.item_changes(row, op)

        def write(conn: sqlite3.Connection, row: Mapping[str, Any]) -> None:
            self.write_item(conn, row, op, stamp, via)
            result.changed.append(str(row["id"]))

        def body(conn: sqlite3.Connection) -> ApplyResult:
            if ids is not None:
                for item_id, revision in ids:
                    row = conn.execute(
                        "SELECT id, revision, seq, read_rev, dismissed_at FROM items WHERE id=?",
                        (item_id,),
                    ).fetchone()
                    if row is None:
                        result.skipped.append({"id": item_id, "reason": "unknown"})
                    elif int(row["revision"]) != int(revision):
                        result.skipped.append({"id": item_id, "reason": "stale_revision"})
                    elif through_seq is not None and int(row["seq"]) > through_seq:
                        result.skipped.append({"id": item_id, "reason": "stale_revision"})
                    elif not changes(row):
                        result.skipped.append({"id": item_id, "reason": "already"})
                    else:
                        write(conn, row)
                return result
            clauses = ["seq <= ?"]
            params: list[Any] = [int(through_seq or 0)]
            if session_id is not None:
                clauses.append("session_id = ?")
                params.append(session_id)
            for row in conn.execute(
                "SELECT id, revision, read_rev, dismissed_at FROM items WHERE "
                + " AND ".join(clauses)
                + " ORDER BY seq",
                params,
            ).fetchall():
                if changes(row):
                    write(conn, row)
            return result

        return self._write(body, f"apply:{op}")

    @classmethod
    def write_ref(cls, conn: sqlite3.Connection, ref: str, read_at: int | None) -> int:
        """Share the read-mark primitive with atomic bulk receipts, never ask logs."""
        seq = cls._next_seq(conn)
        conn.execute(
            "INSERT INTO ref_state(ref, read_at, seq) VALUES (?, ?, ?) "
            "ON CONFLICT(ref) DO UPDATE SET read_at=excluded.read_at, seq=excluded.seq",
            (ref, read_at, seq),
        )
        return seq

    def merge_into_ask(
        self, ids: Sequence[tuple[str, int]], *, now: int | None = None
    ) -> list[str]:
        """Mark READ (never dismiss) updates whose text was folded into an ask.

        Token-bound like :meth:`apply` (R10): each id names the revision the
        caller matched, so a keyed update written after the match keeps its new
        revision unread. READ so it leaves Unread (the ask now carries it), but
        NOT dismissed: it stays in All, so a surface that does not render an
        ask's folded context (the phone's answer sheet, the TUI's narrow
        layout) can still reach the text (design review D1, #3094).
        """
        stamp = now if now is not None else now_ms()

        def body(conn: sqlite3.Connection) -> list[str]:
            changed: list[str] = []
            for item_id, revision in ids:
                row = conn.execute(
                    "SELECT id FROM items WHERE id=? AND revision=? AND dismissed_at IS NULL "
                    "AND read_rev < revision",
                    (item_id, int(revision)),
                ).fetchone()
                if row is None:
                    continue
                conn.execute(
                    "UPDATE items SET seq=?, read_rev=revision, read_at=?, read_via=? WHERE id=?",
                    (self._next_seq(conn), stamp, MERGED_INTO_ASK_VIA, item_id),
                )
                changed.append(item_id)
            return changed

        return self._write(body, "merge_into_ask")

    def mark_refs(self, refs: Sequence[str], *, read: bool, now: int | None = None) -> list[str]:
        """Set or clear the reel-side read mark of refs (open asks). Never touches the ask."""
        stamp = now if now is not None else now_ms()

        def body(conn: sqlite3.Connection) -> list[str]:
            changed: list[str] = []
            for ref in refs:
                row = conn.execute("SELECT read_at FROM ref_state WHERE ref=?", (ref,)).fetchone()
                is_read = row is not None and row["read_at"] is not None
                if is_read == read:
                    continue
                self.write_ref(conn, ref, stamp if read else None)
                changed.append(ref)
            return changed

        return self._write(body, "mark_refs")

    def seen(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        session_id: str,
        input_at_ms: int,
        visible_since_ms: int = 0,
        surface: str = "",
        now: int | None = None,
    ) -> ApplyResult:
        """In-view auto-read: per item, token-bound, evidence re-checked here.

        Each item must belong to ``session_id``, name its CURRENT revision and
        its anchor, and the input edge must be no older than
        :data:`INPUT_EVIDENCE_MS` and no earlier than the item's last content
        change. Anything else lands in ``skipped`` with its reason. This is the
        per-result rule ``docs/ATTENTION.md`` already states for completions,
        applied to items; it is never a sweep.
        """
        stamp = now if now is not None else now_ms()
        result = ApplyResult()
        # THE EDGE is batch-level: a trusted input kind on a known surface, an
        # input time in the past but fresh, and the dwell the surface needs
        # (the desktop waits one second while the anchor stays visible).
        dwell_ms = _DWELL_MS.get(surface, 0)
        edge_fresh = (
            surface in SEEN_SURFACES
            and dwell_ms
            and 0 < input_at_ms <= stamp
            and dwell_ms <= stamp - input_at_ms <= INPUT_EVIDENCE_MS
        )

        def body(conn: sqlite3.Connection) -> ApplyResult:
            for entry in items:
                item_id = str(entry.get("id") or "")
                row = conn.execute(
                    "SELECT id, session_id, revision, read_rev, anchor_id, updated_at, "
                    "dismissed_at FROM items WHERE id=?",
                    (item_id,),
                ).fetchone()
                if row is None or str(row["session_id"]) != session_id:
                    result.skipped.append({"id": item_id, "reason": "unknown"})
                elif int(row["revision"]) != int(entry.get("revision") or 0):
                    result.skipped.append({"id": item_id, "reason": "stale_revision"})
                elif (
                    str(entry.get("anchor_id") or "") != str(row["anchor_id"] or "")
                    or not row["anchor_id"]
                ):
                    result.skipped.append({"id": item_id, "reason": "anchor_mismatch"})
                elif not edge_fresh or not _visible_for_row(
                    entry, visible_since_ms, input_at_ms, int(row["updated_at"])
                ):
                    result.skipped.append({"id": item_id, "reason": "stale_evidence"})
                elif int(row["read_rev"]) >= int(row["revision"]):
                    result.skipped.append({"id": item_id, "reason": "already"})
                else:
                    seq = self._next_seq(conn)
                    conn.execute(
                        "UPDATE items SET seq=?, read_rev=revision, read_at=?, read_via='in_view', "
                        "read_surface=? "
                        "WHERE id=?",
                        (seq, stamp, surface, item_id),
                    )
                    result.changed.append(item_id)
            return result

        return self._write(body, "seen")

    def undelivered(
        self,
        *,
        priority: str | None = None,
        limit: int = 4,
        exclude_prefixes: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Items a banner leg may still raise: unread, undismissed, unclaimed.

        THE FILTER IS SQL, not a post-read pass: a caller that fetched N unread
        rows and filtered `delivered_rev` afterwards could starve the oldest
        item for ever once the newest N had been claimed, which is the one
        failure a drain-by-ticks design has to avoid. ``exclude_prefixes`` is
        part of the query for that same reason — a ladder leg that dropped park
        rows after the LIMIT left live parks occupying the window and starved
        every other item behind them.

        ``exclude_prefixes`` is how a banner leg declines a family of rows the
        PARK's own path announces (``notifications/delivery.py::
        announced_by_its_park``). It is an ARGUMENT rather than a built-in rule
        because the store cannot know which of its callers speak for a park;
        the ladder's own module owns that decision.
        """
        clauses = ["dismissed_at IS NULL", "read_rev < revision", "delivered_rev < revision"]
        params: list[Any] = []
        if priority is not None:
            clauses.append("priority = ?")
            params.append(str(priority))
        for prefix in exclude_prefixes:
            # ``NOT LIKE`` keeps every unkeyed row (``key`` is NOT NULL DEFAULT
            # ''), which is the overwhelming majority of the reel.
            clauses.append("key NOT LIKE ?")
            params.append(f"{prefix}%")
        params.append(max(1, int(limit)))

        def body(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            return [
                _row_dict(row)
                for row in conn.execute(
                    f"SELECT {_ITEM_COLUMNS} FROM items WHERE {' AND '.join(clauses)} "
                    "ORDER BY created_at, id LIMIT ?",
                    params,
                )
            ]

        return self._read(body, [], "undelivered")

    def claim_delivery(
        self, item_id: str, by: str, *, now: int | None = None, per_revision: bool = False
    ) -> bool:
        """Claim the banner for an item's current revision, once, machine-wide.

        ``delivered_rev`` is the watermark a banner leg (desktop feed, TUI, the
        runtime's own OS banner, and a future phone push) claims before raising,
        so one revision raises at most one banner. Separate from the read mark
        on purpose: notifying is not reading (``attention.py``'s two-watermark
        rule).

        THE READ STATE IS PART OF THE CLAIM. A receipt that lands before the
        raise (the feed claims on its next tick) means the surface already
        showed the operator this content, so a banner would be redundant — the
        one suppression the grace allows. It suppresses nothing permanently: a
        later content change bumps ``revision``, which makes the row unread and
        claimable again (``notifications/delivery.py`` states the rule).

        ``per_revision=True`` skips the per-row banner cooldown and keeps every
        other arm (watermark, read, dismissed). It is for a writer whose every
        revision is a DISTINCT EVENT rather than a watcher re-describing one
        topic: the remote-done claimant (``notifications/remote_attention``),
        where each revision is one finished turn on a peer. A local completion
        banners once per completion token with no time window
        (``AttentionStore.claim_delivery``), and a remote one must match it
        (review round 2, R2-M1 / QA Q4: two turns 5 minutes apart bannered once
        remotely, twice locally). The watermark still makes it one banner per
        revision across the TUI and ``lop serve``. Every other caller keeps the
        cooldown (D15).
        """

        stamp = now if now is not None else now_ms()

        def body(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT revision, delivered_rev, read_rev, dismissed_at, delivered_at "
                "FROM items WHERE id=?",
                (item_id,),
            ).fetchone()
            if row is None or int(row["delivered_rev"]) >= int(row["revision"]):
                return False
            # THE COOLDOWN (contract §1.3, D15), checked before any other arm so
            # it covers every rung: a high-priority watcher updating every five
            # minutes used to banner twelve times an hour for one item. The row
            # stays unread and badged; the SECOND update inside the window is
            # simply not news a banner can carry.
            last = row["delivered_at"]
            if not per_revision and last is not None and stamp - int(last) < BANNER_COOLDOWN_MS:
                return False
            if int(row["read_rev"]) >= int(row["revision"]):
                return False
            # DISMISSED IS NOT CLAIMABLE (round-1 R1): a keyed update to a
            # dismissed row is absorbed "silently … no banner" (contract §1.3);
            # `undelivered` already filters it, and the claim must agree with
            # it, or a direct caller re-banners what the operator dismissed.
            if row["dismissed_at"] is not None:
                return False
            # NO ``seq`` ADVANCE (D14). A claim changes nothing a list renders:
            # it is a delivery watermark. Moving ``seq`` made an UNCHANGED high
            # item "stale" to an in-flight bulk confirm, so "mark all read"
            # skipped exactly the item that had just bannered.
            conn.execute(
                "UPDATE items SET delivered_rev=revision, delivered_by=?, delivered_at=? "
                "WHERE id=?",
                (by, stamp, item_id),
            )
            return True

        return self._write(body, "claim")

    def release_delivery(self, item_id: str, revision: int, by: str) -> bool:
        """Give back a claim whose raise never happened (a spawn that reported nothing).

        Scoped to the exact revision AND claimant: a stale release must not
        wipe a newer revision's claim, and nothing may undo another surface's
        banner. True when a claim was actually released.
        """

        def body(conn: sqlite3.Connection) -> bool:
            # NO ``seq`` ADVANCE (D14), the claim's own rule.
            #
            # ``delivered_at`` IS ROLLED BACK (R5-1). The cooldown is a rule about
            # what the operator was SHOWN, and a released claim shown nothing must
            # not silence the item for thirty minutes: a transient spawn failure
            # (a notifier still starting, a refused spawn under load) would
            # otherwise cost the banner entirely. What bounds the retry instead is
            # the CALLER's own backoff — the TUI's doubling interval and the
            # desktop feed's per-item retry gate — so rolling back cannot become
            # the per-second claim/release storm T4 measured.
            released = conn.execute(
                "UPDATE items SET delivered_rev=0, delivered_by='', delivered_at=NULL "
                "WHERE id=? AND delivered_rev=? AND delivered_by=?",
                (item_id, int(revision), by),
            )
            return bool(released.rowcount)

        return self._write(body, "release")

    def reopen(
        self,
        item_id: str,
        revision: int,
        *,
        expect_via: str,
        rearm_banner: bool = True,
    ) -> bool:
        """Bring a dismissed row back as a NEW EPISODE: live, unread, and optionally unbannered.

        For a producer that closed a keyed row itself (e.g. the credential repair
        inbox's ``mesh_repair`` or team bridge's ``team_bridge_hold_cleared``) and
        later finds the same condition open again under the same key — the collapse
        rule answers ``absorbed`` for an unchanged text, so the producer has to
        revive the row by hand.

        ONE TRANSACTION (#3522 follow-up, review m1 = QA Q4). It used to be an
        ``undismiss`` then an ``unread``, two commits; a reader between them saw
        a live row in a state no producer intended.

        THE DELIVERY WATERMARK IS RELEASED ONLY WHEN ``rearm_banner`` IS TRUE.
        When ``rearm_banner=True`` (default), ``delivered_rev``, ``delivered_by``,
        and ``delivered_at`` are cleared so the reopened episode banners once
        through ``claim_delivery``. When ``rearm_banner=False`` (e.g. a flapping
        credential re-breaking inside ``BANNER_COOLDOWN_MS``), ``delivered_rev``
        is pinned to ``revision``, ``delivered_by`` keeps its claimant (or
        ``'cooldown'`` when previously unclaimed), and ``delivered_at`` is pinned
        to at least ``dismissed_at`` so the reopened row never leaks into
        :meth:`undelivered` or fires a delayed banner after the cooldown expires.

        Token-bound on ``(id, revision)`` like :meth:`apply`; True when it wrote.
        A live row is left alone (``False``): reopening is for a settled row, and
        resetting a live row's watermark would re-banner it.

        ``expect_via`` IS CHECKED IN THE SAME TRANSACTION (#3534 review n1): only a
        row dismissed for exactly that reason is reopened — the producer's own
        close. A row the operator dismissed is refused even if a caller's earlier
        read said otherwise, so this primitive can never re-banner (and lift the
        cooldown of) something a person put away.
        """

        def body(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT revision, dismissed_at, dismissed_via, delivered_by, delivered_at "
                "FROM items WHERE id=?",
                (item_id,),
            ).fetchone()
            if row is None or int(row["revision"]) != int(revision):
                return False
            if row["dismissed_at"] is None or str(row["dismissed_via"] or "") != expect_via:
                return False
            if rearm_banner:
                conn.execute(
                    "UPDATE items SET seq=?, read_rev=0, read_at=NULL, read_via=NULL, "
                    "read_surface=NULL, dismissed_at=NULL, dismissed_via=NULL, delivered_rev=0, "
                    "delivered_by='', delivered_at=NULL WHERE id=?",
                    (self._next_seq(conn), item_id),
                )
            else:
                dismissed_at = int(row["dismissed_at"])
                prev_delivered = int(row["delivered_at"]) if row["delivered_at"] is not None else 0
                cooldown_anchor = max(prev_delivered, dismissed_at)
                delivered_by = str(row["delivered_by"] or "") or "cooldown"
                conn.execute(
                    "UPDATE items SET seq=?, read_rev=0, read_at=NULL, read_via=NULL, "
                    "read_surface=NULL, dismissed_at=NULL, dismissed_via=NULL, "
                    "delivered_rev=revision, delivered_by=?, delivered_at=? WHERE id=?",
                    (self._next_seq(conn), delivered_by, cooldown_anchor, item_id),
                )
            return True

        return self._write(body, "reopen")

    def refile_dismissal(
        self, item_id: str, revision: int, via: str, *, now: int | None = None
    ) -> bool:
        """Change WHY a dismissed row is dismissed, without it ever being live.

        ``apply("dismiss")`` refuses a row that is already dismissed, so the
        repair inbox re-filed an operator's dismissal as ``mesh_repair`` with an
        ``undismiss`` and a ``dismiss`` — two commits about 2 ms apart, and QA
        polled the row live and unread once in 216 reads (#3522 follow-up,
        review m1 = QA Q4). A row whose first revision was never claimed is
        claimable in that window, so a feed tick could banner a login that had
        just been repaired. One transaction leaves no such window.

        ``dismissed_at`` is restamped, as the old dismiss did: the row was closed
        for its new reason now. Token-bound on ``(id, revision)``; True when it
        wrote, False for a live row, a stale token, or a row already filed so.
        """
        stamp = now if now is not None else now_ms()

        def body(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT revision, dismissed_at, dismissed_via FROM items WHERE id=?",
                (item_id,),
            ).fetchone()
            if row is None or int(row["revision"]) != int(revision):
                return False
            if row["dismissed_at"] is None or str(row["dismissed_via"] or "") == via:
                return False
            conn.execute(
                "UPDATE items SET seq=?, dismissed_at=?, dismissed_via=? WHERE id=?",
                (self._next_seq(conn), stamp, via, item_id),
            )
            return True

        return self._write(body, "refile")

    # -- retention ------------------------------------------------------------

    def delete_session(self, session_id: str) -> int:
        """Drop a deleted conversation's items (``session/cleanup.py``)."""
        if not self.path.exists():
            return 0

        def body(conn: sqlite3.Connection) -> int:
            ids = [
                str(row[0])
                for row in conn.execute("SELECT id FROM items WHERE session_id=?", (session_id,))
            ]
            for item_id in ids:
                conn.execute("DELETE FROM item_history WHERE item_id=?", (item_id,))
            conn.execute("DELETE FROM items WHERE session_id=?", (session_id,))
            conn.execute(
                "DELETE FROM ref_state WHERE ref LIKE ?", (f"{ASK_REF_PREFIX}{session_id}:%",)
            )
            if ids:
                self._next_seq(conn)
            return len(ids)

        return self._write(body, "delete_session")

    def _maybe_prune(self, conn: sqlite3.Connection, stamp: int) -> None:
        """At most once an hour (machine-wide, ``meta.last_prune_at``), in the write's txn."""
        row = conn.execute("SELECT v FROM meta WHERE k='last_prune_at'").fetchone()
        try:
            last = int(row[0]) if row is not None else 0
        except (TypeError, ValueError):
            last = 0
        if stamp - last < PRUNE_INTERVAL_MS:
            return
        conn.execute(
            "INSERT INTO meta(k, v) VALUES ('last_prune_at', ?) "
            "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
            (str(stamp),),
        )
        self.prune(conn, stamp)

    @staticmethod
    def prune(conn: sqlite3.Connection, stamp: int) -> int:
        """Age out dismissed (14 d) and read (30 d) rows, then enforce the row cap.

        Over the cap, the oldest READ rows go first, low before normal before
        high; unread rows are never deleted by age or by the cap.
        """
        before = conn.total_changes
        # CD7: a DISMISSED row is aged out by its LAST activity, not by the
        # dismiss alone. A watcher the operator dismissed keeps ticking (the
        # fraud/campaign case): every absorbed update moves ``updated_at``, so
        # pruning on ``dismissed_at`` alone eventually dropped the tombstone and
        # the next tick re-created the item as new and unread — undoing exactly
        # the rule that keeps a 5-minute wake out of the reel.
        conn.execute(
            "DELETE FROM items WHERE dismissed_at IS NOT NULL "
            "AND max(dismissed_at, updated_at) < ?",
            (stamp - DISMISSED_TTL_MS,),
        )
        conn.execute(
            "DELETE FROM items WHERE dismissed_at IS NULL AND read_rev >= revision "
            "AND COALESCE(read_at, updated_at) < ?",
            (stamp - READ_TTL_MS,),
        )
        total = int(conn.execute("SELECT COUNT(*) FROM items").fetchone()[0])
        excess = total - ROW_CAP
        if excess > 0:
            conn.execute(
                "DELETE FROM items WHERE id IN (SELECT id FROM items "
                "WHERE dismissed_at IS NOT NULL OR read_rev >= revision "
                "ORDER BY CASE priority WHEN 'low' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END, "
                "updated_at LIMIT ?)",
                (excess,),
            )
        conn.execute("DELETE FROM item_history WHERE item_id NOT IN (SELECT id FROM items)")
        return conn.total_changes - before
