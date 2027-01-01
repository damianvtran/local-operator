"""The machine-wide desktop event feed: one authenticated stream per BACKEND.

WHY THIS EXISTS. Every notification channel before this one was PER SESSION. A
``notification`` frame rides the SSE stream of a session's bridge, and a bridge
exists only while a route holds one — so a completion in session B, while the
desktop app is displaying session A, produced no composed frame, no banner and
nothing at all. The only remaining announcer was a running TUI's 1 s tick, and
with no TUI running a finished turn was announced by nobody.

This module is the missing channel: ONE stream for the whole process, owned by
``app.state.desktop_feed``, that composes and publishes ``notification`` frames
for sessions that have no bridge.

WHAT MAKES IT SAFE, and the property most likely to be broken by a later edit:

* **It acquires no bridge and spawns no runtime.** Its two dependencies —
  ``AttentionStore.state_many``/``revision`` and ``compose()`` over
  ``sessions/<id>/`` — are both bridge-independent. The tempting "reuse the
  bridge's composer" refactor would make watching a 200-row catalogue build 200
  cold facades and 200 SQLite poll loops, and would take the ``BRIDGE_COUNT``
  ceiling with it. ``tests/unit/server/test_desktop_feed.py`` asserts the
  absence directly (``DesktopSessions.bridges`` stays empty across a feed
  cycle).
* **It mints no second semantics.** The payload is built by the SAME function
  the bridge uses (``notifications.notification_payload``), so
  ``dedupe_key`` is byte-identical and the desktop's local claim map collapses
  the pair into one banner. The one field the feed derives differently is
  ``focus_policy`` — a ROUTING field, not content; see ``_focus_policy_for``.
* **It never replays.** ``notification`` and ``attention`` frames are live-only
  and the connection's first read is a BASELINE: it records the store's current
  revision and announces nothing that predates the connection. A reconnect
  therefore does not flood, which is the same rule the bridge's ``if previous:``
  guard and the store's no-flood bootstrap already apply.

COST. One poller per process, started with the first subscriber and stopped with
the last. Each tick is EIGHT ``os.stat`` calls — the store, the two journal
sidecars it commits through, ``notifications.db`` and the same two sidecars (the
inbox doorbell, ``docs/design/notifications-inbox.md`` §5.3, through the one
shared ``_db_fingerprint``), ``run/mobile``, where the discovery records are
written (the status channel's doorbell) — both doorbells borrowed from
``config_watch.py``'s treatment of ``config.yml`` — and that same ``config.yml``
itself, whose movement publishes the ``config`` frame: the settings doorbell,
where every write origin (the TUI page, the desktop route, the agent's
``setting`` tool, a hand edit) is the same file write, and the language a write
changes is one key in it — with SQL only when one of
them actually moved, plus one bounded authoritative read every
``AUTHORITATIVE_RECOVERY_INTERVAL_S`` and one ``STATUS_PROBE_INTERVAL_S`` status
read. That is what makes detection p50 ~60 ms where the per-session poll's floor
was 1 s.

COST, CONTINUED — the SIX 1 s invalidation probes are NOT in that eight-stat figure:
the voice slot's (one ``os.stat`` of ``voice/active.json``, a read only when it
moved), the approvals one (two directory stats; record reads only on movement/expiry,
with failures backing off on the same clock), the catalogue's, the authoring one
(O(profiles)), the code-request one (one ``readdir`` of the derived code-request
index plus one ``os.stat`` per session WITH rows — usually
zero, since most sessions never touch a pull request, and one small file read per
CHANGED index), and the inbox's asks-index one (one ``readdir`` of ``asks/`` plus one
``os.stat`` per session with asks, the same shape). The catalogue probe is a readdir and
three stats. The authoring probe cannot be, because the rows it watches are FILES whose
CONTENT is what changes: its price is one ``readdir`` of each registry plus one
``os.stat`` per row (a few dozen stats on a machine with a few dozen profiles), and a
row's file is READ only when that stat moved — an unchanged row costs a stat and no read
at all. Both run on
``CATALOGUE_PROBE_INTERVAL_S``, one second, NOT on the 100 ms tick, so a quiet
tick still pays exactly the eight stats above. The budget is deliberate and
measured (34 ``agent.yml`` read + filter + ``crc32`` = 1.16 ms against 56.95 ms
for a ``yaml.safe_load`` + re-dump of the same rows, both measured on this fleet;
a probe whose stat memory is warm costs 0.31 ms and ZERO file reads — 36
``stat``/``scandir`` calls for those 34 rows and the two readdirs); deleting the
per-file term to "restore" the four-stat profile would re-open the defect this
channel closes, so the count is stated here, in ``docs/DESKTOP_API.md`` and in the
budget test beside it.

THE CODE-REQUEST CHANNEL. ``code_requests`` frames carry ``{revision}`` and a
``session_id``, and say that ONE conversation's list of pull requests moved: a subagent
opened one, a background scan finished, the operator's own terminal ran ``gh pr create``
in the same session. The frame is the authoring channel's shape with a session attached,
because the client's answer is a refetch of that session's rows rather than of a list it
already holds. It watches the derived INDEX and not the scan cache beside it: the writer's
order is cache first, index second, and a frame published on the cache would announce a
change before there was an answer to fetch.

THE AUTHORING CHANNEL. ``authoring`` frames say that the PROFILE and TEAM
registries moved — a role an agent just authored from inside a session, a team
created from the app. Nothing in this feed used to mention either: a session could
create a team and the sidebar's Teams/Agents lists kept showing yesterday's rows
until a refresh or a tab switch re-mounted the hook. The frame is the
``catalogue`` one's shape (a monotone ``revision``, no ``session_id``, at most one
frame per tick) and ``open`` carries ``authoring_revision`` beside
``catalogue_revision``. The ``authoring`` section of
``tests/unit/server/test_desktop_feed.py`` holds the two NEGATIVE pins that make it
worth trusting: a turn's in-place ``agent.yml`` rewrite and an identical
``system_prompt.md`` save must publish NOTHING.

THE PER-SESSION STATUS CHANNEL. ``session_status`` frames carry the DERIVED
``{code, label}`` for one session (the list's own precedence, via
``catalog.status_of``) plus a per-session monotone ``revision``, published only
when that pair actually changes. The row's status used to be refreshable only by
re-reading the whole list — up to 30 s, or a window focus — so an answered gate
and a completed turn arrived late on every row the user was not looking at.
Two clocks feed it, and neither is a re-read of the store: the 10 Hz doorbell
above sees every record write, and one 1 s authoritative probe covers the
transitions NO file write announces (``live -> wedged`` is an age crossing, and
``scheduled``/``dormant`` live in the wake index, outside ``run/mobile``). The
comparison is on the DERIVED PAIR, never on a file's mtime, which is what keeps
a 15 s heartbeat rewrite — and any other no-op republish — completely silent.
The comparison is on the pair with its CLOCK removed (``catalog.
status_dedupe_key``), because one label carries a live age and would otherwise
tick once a second on its own.

AND IT IS A READER, INCLUDING WHEN NOTHING HAS EVER RUN. The run directory is
resolved as a plain path, neither status read calls ``registry.run_dir``, and
the probe and the connection baseline decline to scan when the directory is
absent — so THE FEED creates nothing under ``run/``. Since #1666's review round 1
(R1-1) that promise no longer depends on this module's guards at all:
``registry.scan`` resolves without creating and returns ``[]`` for an absent
directory, so ``load_catalog`` → ``decorate_rows`` → ``registry.scan`` — the
sibling LIST read this paragraph used to name as the counter-example — creates
nothing either, and neither does the first ``GET /v1/desktop/sessions`` that
reaches it. The guards below remain as defence in depth, not as the mechanism.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import sqlite3
import time
import zlib
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, cast

import yaml
from anyio import CancelScope

from local_operator.config import CONFIG_FILE_NAME
from local_operator.i18n.boot import follow_language
from local_operator.i18n.frames import config_frame_payload
from local_operator.i18n.resolve import resolve_language
from local_operator.monitors.store import read_index as read_monitor_index
from local_operator.notifications import notification_payload
from local_operator.notifications.compose import NotificationKind
from local_operator.notifications.store import NotificationStore
from local_operator.resume import SessionRow
from local_operator.server.utils.desktop_presence import DesktopDeliveryPublisher
from local_operator.server.utils.desktop_sessions import (
    BRIDGE_NOTIFIABLE_KINDS,
    REPLAY_BYTES,
    REPLAY_COUNT,
    SUBSCRIBER_COUNT,
    WATCH_TTL,
    PreEncodedFrame,
)
from local_operator.server.utils.executors import run_background, run_interactive
from local_operator.session import catalog
from local_operator.session.attention import AttentionStore
from local_operator.session.list_signal import session_list_epoch_path
from local_operator.session.model_selection import session_uses_test_hosting
from local_operator.session.runtime import registry
from local_operator.session.runtime.presence import DesktopPresence, desktop_presence
from local_operator.session.runtime.types import RUN_DIRNAME, SessionRecord
from local_operator.tui.sidebar_pins import PINS_FILE
from local_operator.voice import slot as voice_slot
from local_operator.wakes.store import read_index
from local_operator.yaml_io import yaml_safe_load

logger = logging.getLogger(__name__)

#: THE DOORBELL. FOUR ``os.stat`` calls per tick (the attention store, its two
#: journal sidecars, and ``run/mobile``) and no SQL, so the cost of looking is
#: separated from the cost of finding: the store is only opened when its own
#: ``(st_ino, st_size, st_mtime_ns)`` or its journal's moved, and the record
#: directory only moves the tick into reading a record whose OWN file moved.
#: 100 ms is the composure of a 1 s tick with the detection floor of a 10 Hz
#: one; the measured alternative — a 250 ms doorbell — costs 60 ms of p50
#: latency for a quarter of the stat load, which the profile in
#: ``TUI_BACKGROUND_RESPONSIVENESS`` gives no reason to want.
DOORBELL_INTERVAL_S = 0.10
#: Relaxed doorbell interval when the feed has seen consecutive quiet ticks
#: (or zero active subscribers), avoiding a 10 Hz stat storm on idle hosts.
IDLE_DOORBELL_INTERVAL_S = 0.50
_IDLE_BACKOFF_QUIET_TICKS = 5


def _record_status_identity(record: Any, state: str) -> tuple[Any, ...]:
    """Fields of a live ``SessionRecord`` that can change sidebar status or identity.

    Excludes heartbeat timestamps (``heartbeat_at``, CPU/lag counters) so pure
    15 s liveness heartbeats update the cached record without triggering
    ``_publish_status_changes`` churn.
    """
    return (
        state,
        getattr(record, "pid", None),
        getattr(record, "kind", None),
        getattr(record, "busy", None),
        getattr(record, "pending", None),
        getattr(record, "pending_queued", None),
        getattr(record, "waiting_on", None),
        getattr(record, "conversation_name", None),
        getattr(record, "model_label", None),
        getattr(record, "cwd", None),
        getattr(record, "detached", None),
        getattr(record, "jobs_running", None),
        getattr(record, "subagents_running", None),
        getattr(record, "subagents_queued", None),
        getattr(record, "started", None),
        getattr(record, "started_at", None),
        getattr(record, "source_ref", None),
        getattr(record, "leaving", None),
        getattr(record, "updating", None),
        getattr(record, "updated", None),
        getattr(record, "update_failed", None),
        getattr(record, "watching", None),
    )


#: Silence after which the stream emits a ``heartbeat`` frame. The client's
#: watchdog is ``heartbeat_seconds`` x 3, so a half-open socket after a
#: sleep/wake is detected by the client rather than reading as a live, quiet
#: stream — which is what the session stream's 15 s heartbeat is for too.
HEARTBEAT_INTERVAL_S = 15.0

#: How often the CATALOGUE revision is recomputed, deliberately slower than the
#: doorbell.
#:
#: The revision is a cheap invalidation token for the sidebar's row set, and it
#: is not free: it is a ``readdir`` of the sessions directory plus one stat, so
#: running it at 10 Hz would spend the doorbell's whole budget on a signal whose
#: consumer shows a page of rows. One second is 5x better than the 5 s
#: ``sessions.list`` poll this replaces and keeps the feed's own I/O profile
#: where the design bounds it (four stats per tick).
CATALOGUE_PROBE_INTERVAL_S = 1.0
#: Relaxed cadence for non-urgent probes (authoring, avatar, code_requests,
#: voice) when desktop presence explicitly reports active claims and none of
#: them has a focused window. Falls back to :data:`CATALOGUE_PROBE_INTERVAL_S`
#: whenever any window is focused or when no presence claims have been reported.
UNFOCUSED_PROBE_INTERVAL_S = 5.0

_UNSET: Any = object()
_PROBE_FAILED: Any = object()

#: The derived code-request index's directory name, under the config root
#: (``code_requests/ledger.py``'s ``INDEX_DIRNAME``, spelled here because this module
#: deliberately constructs no product object). The probe watches this directory only —
#: not the scan cache beside it under ``cache/``: the cache is the probe's own input and
#: the index is the answer, and the writer's order is cache first, index second, so a
#: frame published on the cache would announce a change before the answer existed.
CODE_REQUESTS_DIRNAME = "code_requests"

#: The ask queue's derived index directory (``asks/store.py``'s
#: ``ASKS_DIRNAME``), spelled here for the code-requests reason: this module
#: must not import the store just for a directory name on its hot path.
ASKS_DIRNAME = "asks"

#: The two AUTHORING registries under the config dir, and the file each row's
#: metadata lives in. Spelled here rather than imported: ``AgentRegistry`` and
#: ``TeamRegistry`` own these paths for their OWN writes, and importing either
#: module would pull ``dill`` and the rest of the agent-tool stack into the feed's
#: import graph to obtain two string constants.
AGENTS_DIRNAME = "agents"
TEAMS_DIRNAME = "teams"

#: The ``agent.yml`` keys an ordinary TURN rewrites — dropped from the authoring
#: probe's content projection, and the single most load-bearing line in this
#: channel.
#:
#: ``AgentRegistry.update_agent_state`` is the per-turn persistence path
#: (``server/utils/operator.py`` calls it after every turn): it funnels into
#: ``update_agent``, whose ``open("w")`` rewrites ``agent.yml`` IN PLACE — same
#: size or not, a new ``mtime_ns`` every time. What moved in that rewrite is
#: ``last_message``, ``last_message_datetime`` (``update_agent`` stamps it whenever
#: a message is passed) and ``current_working_directory`` (handed through by
#: ``update_agent_state``). Digesting the file WHOLE would therefore fire the
#: ``authoring`` frame on every turn of every chat and refetch the sidebar's
#: profiles and teams 1x per turn — precisely the defect shape this channel exists
#: to remove. Verified against the writers rather than inferred: ``save_agent`` and
#: ``create_agent`` write the whole row, ``update_agent`` the same, and this is the
#: only writer that moves anything without an authored change.
_AGENT_VOLATILE_KEYS = frozenset(
    {"last_message", "last_message_datetime", "current_working_directory"}
)

#: The same projection for ``team.yml`` — EMPTY on purpose rather than absent.
#: Every key that file carries (id, name, created_date, description, manager,
#: members) is authored, and ``save_team`` re-dumps the whole row for a no-op save.
#: Keeping the projection uniform is what lets a future volatile key be added in
#: one place instead of a second digest implementation.
_TEAM_VOLATILE_KEYS: frozenset[str] = frozenset()

#: A top-level YAML key line: ``<key>:`` at column 0, which is what both writers
#: emit for every field. Continuation lines — a block scalar's body, a block
#: sequence's ``- `` items, blank lines — never match it, so "which key is this line
#: under" is answered without a YAML parse.
_YAML_KEY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):")

#: THE AUTHORITATIVE STATUS CLOCK. Deliberately slower than the doorbell and
#: equal to ``CATALOGUE_PROBE_INTERVAL_S``: what it exists for is the transitions
#: NO FILE WRITE ANNOUNCES — ``live -> wedged`` is an age crossing
#: (``HEARTBEAT_TIMEOUT_S``), and ``scheduled``/``dormant`` live in the wake
#: index, not in ``run/mobile``. One second bounds both to a value a person
#: cannot distinguish from live, at one record read + one wake-index listdir per
#: second, the same class as the catalogue probe that already runs at this
#: cadence.
#:
#: IT DOES NOT REAP, which is why it is a read the list's own scan cannot be:
#: ``registry.scan(..., reap=False)`` returns the same verdicts while moving
#: nothing, so the feed never becomes the process that destroys another
#: runtime's record. The knob if the record population ever makes this matter is
#: THIS constant — a 5 s value still beats every bound the status channel is
#: designed to (the 30 s safety poll and the 5 s legacy poll) — rather than a
#: second mechanism.
STATUS_PROBE_INTERVAL_S = 1.0

#: THE BOUNDED AUTHORITATIVE RECOVERY PATH (review round 1, R1).
#:
#: The doorbell is an OPTIMISATION over a stat tuple, and R1's whole point is
#: that a stat tuple can be wrong: an ``mtime_ns`` the filesystem reuses, an
#: inode recycled by a rename-over, a sidecar replaced within one timestamp
#: granule.
#: Watching the sidecars closes the WAL case that finding names, but it cannot
#: make a "nothing moved" answer PROOF, and every consumer downstream treats a
#: quiet tick as "there is nothing to publish". So the revision — the value the
#: doorbell exists to avoid having to read — is read on its own slow clock as
#: well, and a tick that finds it moved publishes exactly as a doorbell tick
#: would.
#:
#: 30 s is chosen as a BOUND rather than as a latency: the fix that makes this a
#: safety net rather than a path is the sidecar staleness above, so what this
#: interval buys is the guarantee that no missed change can outlive it. Its cost
#: is one ``SELECT`` on a quiet store every 300 ticks, which is why it can be
#: this slow — a `revision()` over the ledger is the per-row work the doorbell's
#: own comment says must not run at 10 Hz.
AUTHORITATIVE_RECOVERY_INTERVAL_S = 30.0

#: How often a PERSISTENT tick failure is reported at WARNING. ``_poll_loop``
#: keeps the poller alive through a bad tick, which is right, but at DEBUG the
#: one failure mode this channel has — a status channel that has gone silently
#: dead — looked exactly like a quiet machine (QA Q3). The first failure is
#: reported at WARNING immediately, and then at most once per this interval while
#: it persists, so a persistent failure is visible without a traceback per tick.
TICK_FAILURE_WARNING_INTERVAL_S = 60.0

#: How often an unreadable inbox store may be reported. The condition repeats on
#: every poll tick until a writer quarantines the file, and one line per minute
#: is what makes it diagnosable without burying the log in it.
INBOX_WARNING_INTERVAL_S = 60.0

#: The shortest gap between two DOORBELL-fallback probes (review NIT 1). The
#: fallback exists for a session's FIRST record, which has no cached file to
#: compare against; a stream of ticks where the directory moved and no cached
#: record did (a staged write caught mid-rename, a new pid per tick) would
#: otherwise spend a full scan per tick, up to 10 Hz. One per
#: ``STATUS_PROBE_INTERVAL_S`` is the tightest limit that loses nothing: the
#: probe's own clock is stamped by whichever probe ran, so a suppressed fallback
#: is always covered within one interval by the regular one — the fallback can
#: never make a first record slower than the probe's own promise.
UNATTRIBUTED_PROBE_MIN_INTERVAL_S = STATUS_PROBE_INTERVAL_S

#: THE BURST CEILING — at most this many individual banners per doorbell tick.
#:
#: Several user sessions can finish within a second (a fleet of subagent-owning
#: sessions, a machine that was asleep and woke), and an uncapped feed turns
#: that into a stack of banners: the worst possible notification-centre
#: experience and the one thing a user will disable the feature over. The
#: remainder is still claimed-complete — the frames below speak for it — and is
#: reported as ONE digest frame naming the count, so nothing is silently
#: dropped.
#:
#: Kept EQUAL to the TUI's ``_BACKGROUND_NOTIFY_MAX_PER_TICK`` by a test rather
#: than by convention: the two are the same promise on two transports, and two
#: hand-maintained 3s are one edit away from disagreeing about it.
BURST_LIMIT = 3

#: Items one item-leg pass may claim. Generous on purpose (round-1 R4/Q2): the
#: digest must stand for the WHOLE remainder of a burst, so the pass claims
#: everything owed up to this bound and raises at most the window's remaining
#: singles plus ONE digest. The bound only keeps a pathological backlog from
#: becoming one unbounded transaction; a larger backlog drains as further
#: digests, one per window.
ITEM_CLAIM_BOUND = 200

#: The item leg's burst WINDOW (round-1 R4/Q2). The cap is per window, not per
#: 100 ms tick: a per-tick cap re-armed every tick, so ten items became ten
#: banners in a third of a second. The design names a cap (3) and "one digest"
#: but no window; 10 s is long enough that a burst written by one agent turn
#: (or several sessions' wakes firing together) lands inside it, and short
#: enough that an unrelated item a minute later is a fresh single, not a "more".
ITEM_BURST_WINDOW_S = 10.0

#: How long the item leg leaves a row alone after a raise produced NOTHING (R5-1).
#: `release_delivery` rolls the cooldown stamp back so a transient spawn failure
#: does not silence the item for thirty minutes — which leaves the feed as the
#: only thing standing between that rollback and a claim/release pair every
#: 100 ms tick on a host with no notifier backend (the M2 shape). One retry per
#: this window is the bound; it is shorter than the burst window on purpose,
#: because a released row is owed NOW and should not wait for the next burst.
ITEM_RETRY_BACKOFF_S = 30.0


def _authoring_projection(text: str, volatile: frozenset[str]) -> str:
    """The AUTHORED lines of one registry row, with the volatile ones dropped.

    A LINE FILTER rather than a parse, because it runs on the feed's one-second
    clock: read + filter + ``crc32`` over 34 ``agent.yml`` measures 1.16 ms, where
    ``yaml.safe_load`` + re-dump of the same rows measures 56.95 ms (both measured
    on this fleet). The parse is not affordable at 1 Hz for the amount it buys here:
    the projection only has to answer "did anything the user AUTHORED move", and
    the keys that answer it are exactly the lines.

    WHAT IT CANNOT SEE, stated because a projection is only as good as its
    filter: a key this module does not know is volatile, and that a future writer
    starts stamping per turn, would fire a frame per turn again. The projection is
    therefore pinned by a test (``test_the_authoring_projection_drops_the_turn_keys``)
    and by the two negative pins above it, rather than trusted to stay true.
    """
    kept: list[str] = []
    keeping = True
    for line in text.splitlines():
        match = _YAML_KEY_RE.match(line)
        if match is not None:
            keeping = match.group(1) not in volatile
        if keeping:
            kept.append(line)
    return "\n".join(kept)


def _authoring_digest(path: Path, volatile: frozenset[str]) -> int | None:
    """``crc32`` of one row file's projected content, or ``None`` when it is absent.

    A STABLE digest rather than ``hash()``, for the catalogue token's own reason:
    Python salts string hashing per process, so a ``hash()`` here would report a
    change to every client that reconnects to a restarted backend. Absent is a
    TERM rather than an error (``None``) — the create of a row's file moves the
    token, and the delete of one moves it back.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        # A row mid-rewrite, or one this process cannot read: both are "no content
        # to compare yet" rather than a reason to take the poller down. The next
        # probe reads the finished file.
        return None
    return zlib.crc32(_authoring_projection(text, volatile).encode()) & 0x7FFFFFFF


_PROBE_DIR_RECHECK_S = 15.0
_SECOND_NS = 1_000_000_000
_DIR_QUIET_FINE_NS = 100_000_000
_DIR_QUIET_COARSE_NS = 2 * _SECOND_NS


def _dir_is_quiet(info: os.stat_result, scan_started_ns: int) -> bool:
    """Whether ``info``'s directory mtime is old enough that a later write must move it."""
    window_ns = _DIR_QUIET_COARSE_NS if info.st_mtime_ns % _SECOND_NS == 0 else _DIR_QUIET_FINE_NS
    return info.st_mtime_ns < scan_started_ns - window_ns


def _fingerprint(path: Path) -> tuple[int, int, int] | None:
    """``(st_ino, st_size, st_mtime_ns)``, or ``None`` when it is not there.

    The comparison this feeds is borrowed wholesale from ``config_watch``, which
    does exactly this for ``config.yml``: three cheap fields that together move
    on any write worth reacting to, and no SQLite connection to open when they
    have not.
    """
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _proposals_dir_fingerprint(directory: Path) -> tuple[int, int] | None:
    """``profile-proposals`` doorbell: dir mtime_ns + pp_*.json count (stat-free names).

    ``_durable_json`` writes via temp-file + ``os.replace``, which bumps the
    directory's ``st_mtime_ns`` on every state change; counting names via
    ``scandir`` (no per-entry ``stat``) also catches an in-place replace that
    landed inside the filesystem's timestamp granularity.
    """
    try:
        st = directory.stat()
    except OSError:
        return None
    count = 0
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.startswith("pp_") and entry.name.endswith(".json"):
                    count += 1
    except OSError:
        return None
    return (st.st_mtime_ns, count)


#: The sidecars SQLite commits into, which the doorbell must watch as well.
#:
#: WHY THE MAIN FILE ALONE IS NOT THE DOORBELL (review round 1, R1). A writer's
#: ``_connect`` touches ``attention.db`` BEFORE its transaction commits, and in
#: WAL mode the commit itself lands in ``-wal`` while the main file may not move
#: again until a checkpoint. A tick landing in that window caches the new
#: main-file fingerprint against the OLD database contents, and every later
#: quiet tick then returns early — the completion stays unannounced until some
#: unrelated write happens to move the main file. Journal mode is a property of
#: whoever opened the database (another process may enable WAL under us), so
#: both sidecars are watched unconditionally rather than probed for.
_DB_SIDECAR_SUFFIXES = ("-wal", "-journal")


def _read_config_values(path: Path) -> dict[str, Any] | None:
    """The settings ``config.yml`` currently sets, flattened to ``{key: value}``.

    RAW YAML, deliberately: a ``ConfigManager`` constructor can MOVE a malformed
    file aside, and a change WATCHER must never be what renames a user's config
    (``config_watch``'s rule; ``settings_io.config_value``'s docstring carries
    the same reasoning). Sub-mapping entries flatten to dotted keys, top-level
    dotted keys (the ``display.*`` family) join as themselves; an ABSENT file is
    a first run and reads as ``{}``, while any unparseable/unreadable file reads
    as ``None`` — distinct states, because a broken file must announce NOTHING
    and keep the last good snapshot, never look like "every key was deleted".
    """
    try:
        data = yaml_safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(data, dict):
        return None
    flat: dict[str, Any] = {}
    values = data.get("values")
    if isinstance(values, dict):
        for key, value in values.items():
            flat[str(key)] = value
    for key, value in data.items():
        if isinstance(key, str) and "." in key:
            flat[key] = value
    return flat


def _db_fingerprint(path: Path) -> tuple[tuple[int, int, int] | None, ...]:
    """The database's fingerprint TOGETHER WITH its journal sidecars.

    Still pure stats and still no SQLite connection, so the doorbell's cost
    stays in the same class the design bounds it to; it is three stats on a WAL
    database instead of one. A sidecar that does not exist contributes ``None``,
    which is itself a term: a checkpoint that deletes ``-wal`` is a change, and
    reading its absence as "nothing happened" is the same hole in the other
    direction.
    """
    return (_fingerprint(path), *(_fingerprint(Path(f"{path}{s}")) for s in _DB_SIDECAR_SUFFIXES))


class _CloseSentinel:
    """Dedicated queue marker for clean server shutdown (distinct from ``None`` overflow)."""


_CLOSE = _CloseSentinel()


@dataclass(eq=False)
class FeedSubscription:
    """One live SSE client of the feed.

    ``baseline_completion_sequence`` is this connection's own floor: a frame that describes
    a completion published BEFORE this client connected is not news to it, and
    the desktop's rule (Q5) is that a completion missed while the app was away
    is recovered by the durable unseen mark rather than by a late banner. The
    filter is per subscription rather than per poller because a second window
    that connects later must not inherit the first one's longer history.

    THE FLOOR IS IN THE DURABLE COMPLETION DOMAIN, NOT THE ENVELOPE'S (review
    round 1, R3, corroborated by QA Q1). It used to be ``self.sequence`` — the
    count of SSE frames this process had emitted — and was then compared against
    ``completions.sequence``, a SQLite AUTOINCREMENT. Those two counters are not
    related: one publish produces several frames, so the envelope counter runs
    ahead by a widening margin. The comparison therefore failed in BOTH
    directions, which is why a reconnecting client lost a genuinely new
    completion (the envelope floor had run past the new row's durable sequence)
    and could equally be handed a pre-connect one (the durable counter had run
    ahead of a quiet envelope). Comparing a durable number to a durable number
    is the whole fix; the baseline is read from ``MAX(completions.sequence)``.
    """

    id: str
    baseline_completion_sequence: int
    queue: asyncio.Queue[dict[str, Any] | _CloseSentinel | None] = field(
        default_factory=asyncio.Queue
    )
    #: Serialized size of each queued entry, in step with ``queue`` because the
    #: two are only ever appended to and popped from together. Kept here rather
    #: than recomputed on read so the backlog bound costs one ``json.dumps`` per
    #: frame per subscriber instead of two.
    queued_sizes: deque[int] = field(default_factory=deque)
    queued_bytes: int = 0
    overflow: bool = False


def scheduled_wake_rows(schedules: Any) -> list[Any]:
    """The SCHEDULED rows of an index entry — hidden patience waits removed.

    A count that included them would show "1 wake" for a session with nothing
    the user can see or manage (design §8.2.2 item 5). Delegates to the one
    shared filter beside the index readers
    (:func:`local_operator.wakes.store.scheduled_rows`), so this feed, the
    sidebar's count, the desktop listing and the CLI cannot drift; every OTHER
    reader of the index (the supervisor, the session) stays unfiltered.
    """
    from local_operator.wakes.store import scheduled_rows

    return list(scheduled_rows(schedules))


class DesktopFeed:
    """The process singleton behind ``GET /v1/desktop/events``.

    One instance per HTTP server, created lazily by the route beside the
    ``DesktopSessions`` pool. Not a bridge user: nothing here acquires a
    session, and the only ``DesktopSessions`` contact is the read-only
    ``bridged`` callback, which asks which sessions already have a stream and
    therefore must not be duplicated. ITS KEYS ARE ``session/<id>``, the same
    domain as the rows it is compared against (review round 1, R10) — the route
    used to pass bare session ids here, which made the whole exclusion dead
    code rather than merely wrong.
    """

    def __init__(
        self,
        root: Path,
        *,
        bridged: Callable[[], Any] | None = None,
        presence: DesktopDeliveryPublisher | None = None,
        executors: Any = None,
    ) -> None:
        self.root = root
        self._executors = executors
        self.sessions_dir = root / "sessions"
        #: The sidebar's own pin index, watched by the catalogue probe so a pin
        #: written by EITHER surface moves the invalidation token. Taken from the
        #: store rather than spelled here, so the file the TUI writes and the file
        #: this probe stats cannot drift apart.
        self.pins_path = root / PINS_FILE
        #: The settings doorbell (wave 4 slice A): the one config file every
        #: write origin touches, watched so a language change reaches the
        #: desktop app even when the write happened in another process.
        self.config_path = root / CONFIG_FILE_NAME
        #: A fresh epoch per PROCESS start. Frames carry it so a client can tell
        #: "the backend restarted" from "the stream stuttered", exactly as the
        #: session stream's epoch does.
        self.epoch = secrets.token_hex(8)
        self.sequence = 0
        self.subscribers: dict[str, FeedSubscription] = {}
        self._closed = False
        self.store = AttentionStore(root / "attention.db")
        #: The delivery lease this process publishes for its own subscribers.
        #: Owned here rather than by the route so its lifetime is the feed's: a
        #: claim is only ever believed while the socket that made it is alive.
        self.presence = presence or DesktopDeliveryPublisher(root)
        self._bridged = bridged or (lambda: frozenset())
        self._task: asyncio.Task[None] | None = None
        #: The first subscriber's open snapshot must follow its asynchronous
        #: no-replay baseline. Otherwise a write between the two reads can be
        #: absent from ``open`` and then adopted by the baseline without a frame.
        self._baseline_ready: asyncio.Future[None] | None = None
        self._revision: tuple[int, int, int] | None = None
        self._published_sequence = 0
        self._acknowledgements: dict[str, int] = {}
        #: Widened with the doorbell itself (R1): the fingerprint is now the
        #: database PLUS its journal sidecars, so it is a tuple of tuples rather
        #: than one ``(ino, size, mtime_ns)``.
        self._fingerprint: tuple[tuple[int, int, int] | None, ...] | None = None
        #: The settings doorbell's cursor set (wave 4 slice A): the config
        #: file's fingerprint, the last GOOD flattened values, and the primed
        #: flag. Primed at baseline so a language already set when the client
        #: connected is not replayed, and compared every tick so any origin's
        #: write — including a hand edit — publishes exactly one ``config``
        #: frame per real change. ``_config_values is None`` after priming means
        #: "no readable snapshot yet" (a broken file at baseline); ``{}`` is a
        #: legit state: a readable file that sets nothing.
        self._config_primed = False
        self._config_fingerprint: tuple[int, int, int] | None = None
        self._config_values: dict[str, Any] | None = None
        #: Proposal review doorbell (like ``_config_fingerprint``): primed at
        #: baseline so existing proposals never burst on subscribe.
        self.proposals_dir = root / "profile-proposals"
        self._proposals_primed = False
        self._proposals_fingerprint: tuple[int, int] | None = None
        #: Set when a tick read its delta but could not finish processing it
        #: (R5). The cursors committed in ``_emit_delta`` are left untouched in
        #: that case, so the work is still owed — and this flag is what tells
        #: the next tick to retry it even though the doorbell has since gone
        #: quiet. Without it the retry would have to wait for an unrelated write.
        #:
        #: INITIALISED HERE, and that is not bookkeeping: ``_tick`` reads it in an
        #: ``or`` beside the fingerprint comparison, so ``or`` SHORT-CIRCUITS and
        #: the attribute is only reached on a tick where the fingerprint did NOT
        #: move — a genuinely quiet feed. Leaving it implicit would therefore have
        #: passed every test whose ticks follow a write (all of them) and crashed
        #: on the first idle tick in production.
        self._delta_pending = False
        #: The durable completion sequence this client's view already covers.
        #: See ``FeedSubscription`` for why it is not the envelope counter.
        self._supersede_cursor = 0
        #: When the bounded authoritative revision read last ran (R1).
        #: Monotonic, and initialised to 0 so the FIRST tick pays for it.
        self._revision_probed_at = 0.0
        self._catalogue_probed_at = 0.0
        #: THE CATALOGUE REVISION A CLIENT SEES, and it is a monotone COUNTER
        #: rather than the membership token it started as (finding 8). The row
        #: SET can be invalidated by two causes — a session entering or leaving
        #: the catalogue, and a row's derived ORDER KEY changing, which moves it
        #: between "Active chats" and "Previous chats" or to another slot inside
        #: one — and the client's refetch
        #: effect re-runs only on a value it has never seen. A token that is a
        #: hash of the directory can repeat, and cannot express the second cause
        #: at all; a counter that only ever rises cannot do either. The ``open``
        #: snapshot reports this same value, so a connecting client's view is
        #: expressed in the currency the frames use.
        self._catalogue_revision = 0
        self._catalogue_names: tuple[str, ...] = ()
        #: The membership TOKEN the counter's last comparison was made against
        #: (the probe's ``(inode, mtime, dirname set)`` answer). Kept beside the
        #: counter rather than inside it: the token answers "did the set move",
        #: the counter answers "has the client seen this state".
        self._catalogue_token: int | None = None
        #: Set when something OTHER than a membership move invalidates the row
        #: set — an ORDER-KEY transition (finding 8) — and cleared when the frame
        #: carrying it is published.
        self._catalogue_invalidated = False
        #: The tick the counter last published in, so a burst of simultaneous
        #: transitions costs ONE refetch rather than N: the second and later
        #: causes in a tick leave the flag up and the next tick (~100 ms) carries
        #: them.
        self._catalogue_emitted_tick = -1
        self._tick_index = 0
        self._tick_had_change = False

        # -- the authoring channel (profiles and teams) -------------------------
        #: The two registries a session can AUTHOR into: ``agents/<id>/agent.yml``
        #: (the profile/role rows the ``agent`` tool writes) and
        #: ``teams/<id>/team.yml`` (the rows ``POST /v1/desktop/teams`` writes).
        #: Paths only — nothing here constructs a registry, because a registry
        #: mkdirs on construction and this feed must never be the process that
        #: creates a directory (see the module docstring's reader rule).
        self.agents_dir = root / AGENTS_DIRNAME
        self.teams_dir = root / TEAMS_DIRNAME
        #: When the authoring token was last recomputed. Its own clock rather than
        #: the catalogue's, so each probe can be gated independently in a test —
        #: the two measure different claims — while both run on
        #: ``CATALOGUE_PROBE_INTERVAL_S``. No second interval constant: the cadence
        #: is the invalidation cadence, and a second number here would be a second
        #: clock to keep in step for no reason.
        self._authoring_probed_at = 0.0
        #: ``{agent_id: sha256 | None}`` as of the last avatar probe, and its clock.
        #: ``None`` until the connection baseline sets it (no replay on connect).
        self._avatar_shas: dict[str, str | None] | None = None
        self._avatar_probed_at = 0.0
        #: The monotone counter clients compare against, for the catalogue
        #: counter's own reason (a repeatable hash token cannot tell a client "this
        #: is new"). ``open`` reports this value, so a connecting client's view is
        #: expressed in the currency the frames use.
        self._authoring_revision = 0
        #: The last token the counter was compared against — ``None`` until the
        #: connection baseline sets it, which is what keeps a reconnecting client
        #: from being told about a change that predates its connection.
        self._authoring_token: int | None = None
        #: Set when the token moved and cleared when the frame carrying it is
        #: published.
        self._authoring_invalidated = False
        #: The tick the counter last published in, so a burst of authored rows — a
        #: plan that creates four profiles — costs ONE refetch rather than four.
        self._authoring_emitted_tick = -1
        #: Per-row stat memory for the content projection: ``path -> (stat
        #: fingerprint, projected digest)``. This is what makes the probe O(stats)
        #: rather than O(reads) — a row whose stat did not move is never re-read,
        #: and an idle probe reads nothing at all (pinned by
        #: ``test_the_authoring_probe_reads_nothing_when_nothing_moved``). Rebuilt
        #: per probe from the rows that probe actually saw, so a deleted row cannot
        #: leave an entry behind.
        self._authoring_files: dict[Path, tuple[tuple[int, int, int] | None, int | None]] = {}

        # -- the code-request channel (per session) -----------------------------
        #: The derived code-request index's directory, watched by its own probe. The
        #: reader rule applies here as everywhere in this module: an absent directory
        #: is an empty row set, and nothing on this path creates one.
        self.code_requests_dir = root / CODE_REQUESTS_DIRNAME
        #: PER-SESSION fingerprints, keyed by session id, because this channel's frames
        #: name WHICH conversation moved: ``{session_id, revision}``. A single token
        #: would say "some conversation has a new code request" and leave the client to
        #: refetch every session it knows about.
        self._code_requests_tokens: dict[str, tuple[int, int]] = {}
        #: Per-session revisions (the index's own ``updated_at`` in ms) and the last tick
        #: each published in. Bounded exactly as the tokens are: pruned to the sessions
        #: that still have an index, so a backend up for weeks does not accumulate one
        #: entry per session ever seen.
        self._code_requests_revisions: dict[str, int] = {}
        self._code_requests_emitted: dict[str, int] = {}
        #: When the probe last ran. Its own clock, like the authoring probe's, so the two
        #: can be gated independently in a test while both run at the same cadence.
        self._code_requests_probed_at = 0.0
        #: ``name -> (stat fingerprint, row count, revision)`` for the per-session index
        #: read. A file whose stat did not move is never re-read, so an idle probe reads
        #: nothing.
        self._code_requests_counts: dict[str, tuple[Any, int, int]] = {}
        #: Cached ``(dir_stamp, empty)`` so an unchanged absent/empty
        #: ``code_requests`` directory skips ``os.scandir`` entirely.
        self._code_requests_dir_empty_stamp: tuple[int, int, int] | None = None
        #: Cached ``(dir_stamp, monotonic_ts, snapshot)`` for quiet non-empty
        #: ``code_requests`` directories, avoiding 1,100+ per-file stats every
        #: second with a 15 s authoritative re-stat recovery.
        self._code_requests_dir_cache: (
            tuple[tuple[int, int, int], float, dict[str, tuple[int, int]]] | None
        ) = None
        #: Cached ``name -> (fingerprint, crc_token, revision)`` to avoid
        #: recomputing ``crc32(repr(fingerprint) + ...)`` for unchanged files.
        self._code_requests_token_cache: dict[str, tuple[tuple[int, int, int], int, int]] = {}
        #: Sessions whose token moved and whose frame has not been published yet.
        self._code_requests_invalidated: set[str] = set()

        # -- the inbox channel (docs/design/notifications-inbox.md §5.3) -------
        #: The operator's inbox store. Three more stats per tick on the doorbell
        #: (the file, ``-wal`` and ``-journal`` through the shared
        #: ``_db_fingerprint``), the attention store's treatment: a writer's
        #: commit lands in ``-wal`` before the main file moves.
        self.notifications = NotificationStore(root)
        #: The asks index directory. The badge counts OPEN asks too, and nothing
        #: else watches this directory, so it joins the 1 s probe as a readdir
        #: plus one stat per entry (the ``_code_requests_probe`` shape).
        self.asks_dir = root / ASKS_DIRNAME
        self._notifications_fingerprint: tuple[tuple[int, int, int] | None, ...] | None = None
        self._asks_token: int | None = None
        self._asks_probed_at = 0.0
        #: The last ``(revision, unread_count, low_unread_count, waiting_count,
        #: waiting_unread_count)`` published, so a doorbell that moved without
        #: changing the counts or the high-water mark (a WAL checkpoint, a no-op
        #: connect) publishes nothing.
        self._notifications_seen: tuple[int, int, int, int, int] | None = None
        # Approval records are atomically replaced in two flat directories.
        # Their directory stats are the cheap cross-process doorbell; expiry
        # also owes a read even when no file moves. No network/peer is dialled.
        self._approvals_token: tuple[Any, ...] | None = None
        self._approvals_pending: bool | None = None
        self._approvals_expiry = 0.0
        # The live ``pair_phone`` approval id the ticker last PUBLISHED, and the one the
        # last snapshot read (subscriber snapshots must not commit the published edge).
        self._approvals_pair_request: str | None = None
        self._approvals_pair_request_seen: str | None = None
        #: The oldest open MESH PAIRING card's id (``<side>:<invite_id>``), read in the
        #: same probe as the approvals store and kept BESIDE it rather than folded into
        #: ``_approvals_pending``: that field is also the cache ``approval_snapshot``
        #: compares, and it must keep meaning "the approvals store has rows".
        self._approvals_pairing_seen: str | None = None
        self._approvals_pairing: str | None = None
        self._approvals_probed_at = float("-inf")
        #: Metadata-only Team Bridge Crossing refresh hint written by the
        #: connector on ``crossing_request_changed`` / ``crossing_approval_changed``
        #: (polled on the existing 1 s ``_maybe_emit_approvals`` clock so quiet
        #: 100 ms ticks keep their 8-stat budget).
        self._crossing_hint_path = root / "team_bridge" / "crossing_hint.json"
        self._crossing_hint_token: tuple[int, int, int] | None = None
        self._crossing_hint_primed = False
        self._crossing_revision = 0
        #: When the inbox read last warned, so a corrupt store reports once a
        #: minute instead of once per 100 ms tick.
        self._inbox_warned_at = 0.0
        self._asks_pending = False
        #: This tick's presence reading, shared by the completion and item
        #: banner legs. The read is a mkdir + chmod + readdir + one read per
        #: record, so a tick takes ONE (review round 2, R14) and both legs ask
        #: the same answer -- a second ask in one tick is the multiplier that
        #: review removed.
        self._presence_this_tick: DesktopPresence | None = None
        #: Whether the inbox doorbell moved in this tick (set by the badge pass).
        self._notifications_moved = False
        self._notifications_pending = False
        #: The item banner leg's OWED bit (round-1 R3/Q3). Set at construction
        #: so the first tick with an advertising subscriber examines rows owed
        #: from before this process started (a feed that died between the
        #: runtime's handoff and its own tick); set again whenever the set of
        #: subscriptions advertising ``update`` changes; set while a row is held
        #: in its grace. Cleared only by a pass that ran the candidate query.
        self._items_owed = True
        self._update_subscribers: frozenset[str] = frozenset()
        #: The current burst window: when it opened and how many singles it has
        #: spent. A digest closes it for the rest of its span (R4/Q2).
        self._item_window_started = 0.0
        self._item_window_singles = 0
        self._item_window_digested = False
        #: ``id -> monotonic deadline`` for rows whose raise produced nothing
        #: (R5-1). The cooldown stamp is rolled back on release, so this is what
        #: keeps a failing producer to one attempt per ITEM_RETRY_BACKOFF_S
        #: instead of one per tick.
        self._item_retry_after: dict[str, float] = {}
        # -- the voice channel (machine-wide, docs/design/qwen-voice.md) --------
        #: The voice slot file's stat token. One ``os.stat`` per probe, on the
        #: list-invalidation cadence: the slot is written by whichever server
        #: process handled the toggle, so a frame from THIS feed is the only way
        #: another window learns that voice moved.
        self._voice_token: tuple[int, int, int] | None = None
        self._voice_probed_at = 0.0

        # -- the per-session status channel ------------------------------------
        #: The discovery-record directory (``run/mobile``). Resolved HERE as a
        #: plain path, and since #1666's review round 1 (R1-1)
        #: ``registry.scan`` resolves without creating too — so BOTH halves of the
        #: promise hold: the resolution creates nothing, and the two reads below
        #: additionally decline to SCAN while the directory is absent (review round
        #: 1, MAJOR 1 / QA Q2 — ``_probe_status`` and ``_prime_status``). Absent
        #: therefore stays absent: ``_fingerprint`` answers ``None``, the doorbell
        #: is silent, and the directory is created by the runtime that publishes the
        #: first record — through ``registry.publish``, i.e. by a WRITER, never by
        #: this reader.
        self._registry_dir = root / RUN_DIRNAME
        #: ``(st_ino, st_size, st_mtime_ns)`` of that directory. EVERY record
        #: write is a staged write + rename IN it (``registry._staged_write``),
        #: so this one stat sees every status edge and every 15 s heartbeat.
        self._registry_fingerprint: tuple[int, int, int] | None = None
        #: ``session_id -> (record, verdict)``: the last thing each record said.
        #: Keyed by SESSION rather than by path because every consumer here asks
        #: by session (the frame carries one), and because it copies the list's
        #: own rule: ``decorate_rows`` folds its scan into ``live[session_id]``
        #: too, so a session with two records — a resumed conversation under a
        #: new pid, briefly — resolves the same way on both surfaces.
        self._records: dict[str, tuple[Any, str]] = {}
        #: ``session_id -> Path``, so the doorbell can re-stat one record without
        #: a ``readdir`` of the run directory.
        self._record_paths: dict[str, Path] = {}
        #: ``session_id -> the fingerprint its record was read AT``. THIS is what
        #: makes a quiet tick cost exactly one stat: a record is re-read only
        #: when its own file moved, never because a neighbour did.
        self._record_fingerprints: dict[str, tuple[int, int, int] | None] = {}
        #: ``session_id -> attention state``, kept between the delta and the
        #: probe: the published pair is derived from it, and the store is asked
        #: only for ids it has never answered for.
        self._attention: dict[str, dict[str, Any]] = {}
        #: ``session_id -> wake-index entry``, refreshed by the 1 s probe. Only
        #: ``wakes``/``wakes_dormant`` are read out of it, and it MUST live on
        #: this clock: the index is outside ``run/mobile``, so no record write
        #: announces an armed or dormant wake.
        self._wake_index: dict[str, dict[str, Any]] = {}
        #: ``session_id -> monitor-index entry``, the ``_wake_index`` twin on
        #: the same clock and for the same reason: the monitor index lives
        #: outside ``run/mobile`` too (a monitor can be armed for a session
        #: with no record at all), and besides ``monitors``/``monitors_dormant``
        #: it feeds the ORDER KEY — an arm or a park moves a cold row's band
        #: even when nothing else about it does.
        self._monitor_index: dict[str, dict[str, Any]] = {}
        #: ``session_id -> (code, label)`` as last PUBLISHED. The whole dedupe:
        #: a heartbeat rewrite moves ``heartbeat_at`` and nothing the pair is
        #: derived from, so it publishes nothing.
        #:
        #: The key stored here is ``catalog.status_dedupe_key`` — the same pair
        #: with the CLOCK term removed — so the one label that carries a live age
        #: (the ``wedged`` sentence) cannot turn the clock itself into an edge
        #: (review round 1, MINOR 2).
        self._status_seen: dict[str, catalog.StatusKey] = {}
        #: ``session_id -> rank tuple``, the derived ORDER KEY
        #: (``catalog.order_key_of``) as of the last edge published for that row.
        #: A change here is a change the row's own frame cannot express —
        #: placement travels on a LIST read — so it invalidates the catalogue
        #: (finding 8).
        #:
        #: The KEY, not the SECTION, because a row can move WITHIN its section and
        #: that move is just as invisible to the client: a session that is already
        #: Active and finishes goes tier 4 -> 1 with ``active`` True -> True, so a
        #: section comparison publishes nothing for it — measured on the real
        #: backend as ZERO catalogue frames across ~100 accelerated ticks while the
        #: client's next list read led with the completed row. Comparing the key
        #: fires iff ``rank_entries``' sort key moved and it subsumes the section
        #: rule, since a section move always changes the key's first term.
        #:
        #: COMPARED FOR EVERY CANDIDATE, NOT ONLY THE PAIR-CHANGED ONES (review
        #: round 1, M1). The dedupe pair is NOT a superset of this key, which is why
        #: the comparison cannot sit behind the pair gate: a reachable collision
        #: spans ``('scheduled', 'Scheduled (N wakes)')`` at rank ``(6, 0, …)`` (a
        #: cold row with an armed wake, ``active`` False) and rank ``(5, 2, …)``
        #: (that row live and detached with the same wake still armed, ``active``
        #: True) — a SECTION move whose pair is byte-identical, reproduced through
        #: the real writers with the comparison gated and ZERO frames published. So
        #: the key is derived for every candidate the tick sees, before the gate: one
        #: ``entry_for`` build per candidate per tick (measured ``order_key_of``
        #: 1.0 µs per candidate = +0.50 ms per tick over 485 candidates, against
        #: the 3.50 ms 1 Hz membership probe this tick already pays on the same
        #: store), never per row per frame, and
        #: the once-per-tick coalescing below is unchanged.
        #:
        #: THE DIAL, if a flapping wake index ever makes this too eager: compare
        #: ``key[0]`` (the category) only. For Active rows that is exactly
        #: equivalent — Active's ``wake_rank`` is the constant — and it removes the
        #: one new churn vector, at the price of leaving an intra-Previous wake
        #: reorder to the client's own 30 s safety poll. That churn is REAL, not
        #: theoretical (qa round 1, Q1): a genuine ``PermissionError`` on the wake
        #: index makes ``read_index`` return ``{}``, a COLD armed row's band flips
        #: armed -> plain and back, and each flip costs one invalidation (measured
        #: 1 + 1 frames against the base's 0 + 0), self-healing in one probe. It is
        #: accepted rather than dialled down because in that same degraded state the
        #: row's scheduled GLYPH already flaps, so the position agreeing with the
        #: glyph is consistent rather than a new class of lie.
        self._position_seen: dict[str, tuple[int, int, float, str]] = {}
        #: ``session_id -> monotone counter``, bumped only when a frame is
        #: actually published and travelled to the list route (``status_stamps``)
        #: so a client can discard a list that was computed before the frame it
        #: has already applied.
        self._status_revision: dict[str, int] = {}
        #: When the authoritative status probe last ran. Monotonic, and
        #: initialised to 0 so the FIRST tick pays for it.
        self._status_probed_at = 0.0
        #: ``session_id -> (st_mtime_ns, st_size) | None`` for ``title.json`` of the
        #: live-record sessions only. ``title.json`` is atomically replaced in
        #: place and ``write_session_title`` preserves directory mtimes, so none
        #: of ``_catalogue_probe``'s terms (sessions/ mtime, name set, session/
        #: dir mtime) moves when a title lands. Statting ONLY live record ids on
        #: the status clock keeps the read O(live records) rather than walking
        #: thousands of cold session directories every second.
        self._title_stamps: dict[str, tuple[int, int] | None] = {}
        #: False until ``_probe_status`` has baselined ``_title_stamps`` once: the
        #: first pass must only baseline (no connect/restart stampede), whereas
        #: later passes treat a newly appearing already-titled id as a change.
        self._title_stamps_primed: bool = False
        #: When the unattributed-move FALLBACK last probed, on its own clock
        #: rather than the probe's (review NIT 1). See
        #: ``_maybe_probe_unattributed``: the fallback is what carries a
        #: session's first record on the 10 Hz doorbell, so it cannot be gated by
        #: a stamp the connection baseline set a moment ago — but a stream of
        #: unattributed moves must not cost a scan per tick either.
        self._unattributed_probed_at = 0.0
        #: Set when a tick found a record had moved but could not finish
        #: publishing it, mirroring ``_delta_pending`` and for the same reason:
        #: the reads that DID succeed have already advanced
        #: ``_record_fingerprints``, so the retry gate has to be this flag rather
        #: than the stat comparison.
        self._record_pending = False
        #: ``session_id -> is_user_session``. The 1 s probe asks this per record
        #: and per wake-index id, and the underlying read is a per-directory
        #: marker read — affordable once per connection (``_snapshot``) and not
        #: once per session per second. Primed in a worker thread by the
        #: catalogue probe, which already lists the name set at 1 Hz, so the
        #: usual miss here is a directory created inside the last second.
        self._user_cache: dict[str, bool] = {}
        #: ``(name set, joined form)`` as ONE attribute, read and compared
        #: whole: ``_catalogue_probe`` runs on the default executor, so two
        #: connection opens can overlap, and a torn pair — the set of one call
        #: with the joined form of another — would feed the wrong digest input
        #: to the token build. A single tuple cannot tear. ``None`` until the
        #: first probe; separate from ``_catalogue_names``, which tracks the
        #: set the last PUBLISHED token was compared against.
        self._probe_state: tuple[tuple[str, ...], str] | None = None
        #: Cached 3-stat fast-path state ``((sessions_fp, pins_fp, epoch_fp),
        #: monotonic_ts, token, names_tuple)`` for quiet ``sessions/`` dirs,
        #: with a 15 s authoritative ``listdir`` recovery.
        self._catalogue_fast_state: (
            tuple[
                tuple[
                    tuple[int, int, int] | None,
                    tuple[int, int, int] | None,
                    tuple[int, int, int] | None,
                ],
                float,
                int,
                tuple[str, ...],
            ]
            | None
        ) = None

    # -- subscribers -------------------------------------------------------

    def subscribe(self, *, baseline_completion_sequence: int | None = None) -> FeedSubscription:
        """Register a subscriber and start the poller if it is not running.

        Raising when the table is full is deliberate and matches the session
        stream: a client that cannot be served must be told, not quietly given a
        stream that will never carry anything.

        ``baseline_completion_sequence`` is the CONNECT FLOOR (see the ordering
        note below). A caller on the event loop must pass one it read in a
        worker -- ``AttentionStore.revision`` can spend the store's whole
        contention budget and ``GET /v1/desktop/events`` is what a client
        connects on; :meth:`subscribe_off_loop` is that caller. The fallback
        exists for SYNC callers (tests, scripts), where there is no loop to
        block.
        """
        if len(self.subscribers) >= SUBSCRIBER_COUNT:
            raise RuntimeError("too many desktop feed subscribers")
        # THE FLOOR IS READ BEFORE THE SUBSCRIPTION IS PUBLISHED, deliberately
        # (R3). ``self.subscribers`` is what the fan-out iterates, so a
        # completion that lands between the two statements below must be treated
        # as POST-connect: it happened after this client asked to be told about
        # things. Reading the floor afterwards would instead swallow exactly that
        # completion, which is the suppression QA Q1 reproduced. The leftover
        # window is the harmless direction — a completion landing mid-handshake
        # is both announced and present in the ``open`` snapshot, and the
        # desktop's own claim map collapses the pair into one banner.
        if baseline_completion_sequence is None:
            baseline_completion_sequence = self.store.revision()[0]
        subscription = FeedSubscription(
            id=secrets.token_hex(8),
            baseline_completion_sequence=baseline_completion_sequence,
        )
        self.subscribers[subscription.id] = subscription
        if not self._closed:
            self._ensure_poller()
        return subscription

    async def subscribe_off_loop(self) -> FeedSubscription:
        """``subscribe`` for an event-loop caller: the floor read in a worker.

        ``AttentionStore.revision`` waits out the store's bounded contention
        budget (up to ~10.8 s on this store's constants) before it gives up, and
        this subscription is what a connecting client waits on -- so the read is
        hoisted off the loop and handed to :meth:`subscribe` as a VALUE, which
        keeps the floor-read-before-publish ordering identical to the sync path.
        """
        baseline = await run_interactive(self._executors, self.store.revision)
        return self.subscribe(baseline_completion_sequence=baseline[0])

    def unsubscribe(self, subscription: FeedSubscription) -> None:
        """Drop a subscriber, its presence claim, and the poller if it was last."""
        self.subscribers.pop(subscription.id, None)
        self.presence.drop(subscription.id)

    async def unsubscribe_off_loop(self, subscription: FeedSubscription) -> None:
        """Async variant of :meth:`unsubscribe` that keeps presence I/O off the loop.

        Starlette runs SSE generator ``finally`` teardown inside an already-cancelled
        ``anyio.CancelScope`` on client disconnect. Mutating ``subscribers`` and
        revoking the in-memory claim synchronously first, then shielding the
        off-loop ``_write`` from both ``anyio`` cancel scopes and raw
        ``asyncio.CancelledError``, guarantees the delivery lease file is unlinked
        immediately instead of lingering until TTL expiry.
        """
        self.subscribers.pop(subscription.id, None)
        changed, gen = self.presence.drop_claim_only(subscription.id)
        if not changed:
            return
        write_task = asyncio.ensure_future(
            run_interactive(self._executors, self.presence._write, expected_gen=gen, prune=False)
        )
        with CancelScope(shield=True):
            try:
                await asyncio.shield(write_task)
            except asyncio.CancelledError:
                write_task.add_done_callback(
                    lambda done: None if done.cancelled() else done.exception()
                )
                raise

    async def _unsubscribe_off_loop(self, subscription: FeedSubscription) -> None:
        """Backward-compatible alias for :meth:`unsubscribe_off_loop`."""
        await self.unsubscribe_off_loop(subscription)

    async def events(self, subscription: FeedSubscription) -> AsyncIterator[dict[str, Any]]:
        """Yield ``open`` then every subsequent frame, with heartbeats.

        ``open`` is produced HERE rather than fanned out, because its payload is
        this connection's snapshot (attention state and the catalogue revision)
        and there is nothing to share: two clients that connect a second apart
        must take two snapshots, or the second one's baseline is a lie.
        """
        try:
            if self._closed:
                return
            open_frame = await self._open_frame(subscription)
            if self._closed:
                return
            yield open_frame
            while not self._closed:
                try:
                    frame = await asyncio.wait_for(
                        subscription.queue.get(), timeout=HEARTBEAT_INTERVAL_S
                    )
                except TimeoutError:
                    if self._closed:
                        return
                    yield self._frame("heartbeat", {"ts": time.time()})
                    continue
                if isinstance(frame, _CloseSentinel) or self._closed:
                    return
                if frame is None:
                    # The backlog bound tripped. Say so and close: the client
                    # reconnects and takes a fresh snapshot, which is the only
                    # honest recovery from a gap it will never see the middle of.
                    yield self._frame(
                        "gap", {"reason": "overflow", "subscription_id": subscription.id}
                    )
                    return
                if subscription.queued_sizes:
                    subscription.queued_bytes -= subscription.queued_sizes.popleft()
                yield frame
        finally:
            await self.unsubscribe_off_loop(subscription)

    def begin_shutdown(self) -> None:
        """Mark the feed closed and wake all open ``events()`` streams synchronously.

        Called at the start of ``uvicorn.Server.shutdown()`` BEFORE uvicorn
        waits for active connections to drop, and again from :meth:`close`.
        Clearing ``self.subscribers`` without enqueuing ``_CLOSE`` previously
        left every open ``GET /v1/desktop/events`` generator parked in
        ``subscription.queue.get()`` across shutdown. Uses a dedicated sentinel
        distinct from ``None`` (which signals backlog overflow ``gap``).
        """
        self._closed = True
        task = self._task
        if task is not None and not task.done():
            task.cancel()
        # Unblock any subscriber still waiting on the first-connection baseline
        # handshake inside ``_open_frame`` before the cancelled poller exits.
        baseline_ready = self._baseline_ready
        if baseline_ready is not None and not baseline_ready.done():
            baseline_ready.set_result(None)
        for subscription in list(self.subscribers.values()):
            while True:
                try:
                    subscription.queue.put_nowait(_CLOSE)
                    break
                except asyncio.QueueFull:
                    try:
                        subscription.queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if subscription.queued_sizes:
                        subscription.queued_bytes = max(
                            0, subscription.queued_bytes - subscription.queued_sizes.popleft()
                        )
        self.subscribers.clear()

    async def close(self) -> None:
        """Stop the poller and withdraw the lease. Idempotent."""
        self.begin_shutdown()
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001 — teardown
                pass
        # Cancel the asyncio beat task on the event loop before off-loop unlink.
        self.presence.cancel_beat()
        await asyncio.to_thread(self.presence.close)

    # -- frame construction ------------------------------------------------

    def _frame(
        self, frame_type: str, payload: dict[str, Any], *, session_id: str | None = None
    ) -> dict[str, Any]:
        """Advance the receipt cursor and stamp one frame.

        The envelope's SHAPE is the session stream's (``session_id``, ``epoch``,
        ``seq``, ``type``, ``payload``) so the desktop's existing relay needs no
        new parser. ``session_id`` rides only the types that concern one
        session: the feed is not a session, and a fabricated id on ``open``
        would make the client's ``observe(sessionId, frame)`` API look like it
        had a session to attribute a catalogue event to.
        """
        self.sequence += 1
        frame: dict[str, Any] = {"epoch": self.epoch, "seq": self.sequence, "type": frame_type}
        if session_id is not None:
            frame["session_id"] = session_id
        frame["payload"] = payload
        return frame

    def _publish(
        self,
        frame_type: str,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
        since_sequence: int | None = None,
        only: frozenset[str] | None = None,
    ) -> None:
        """Fan a frame out to every subscriber that should see it.

        ``since_sequence`` is the per-subscriber baseline filter, applied only
        to frames that describe a completion: ``attention`` is a level (a stale
        one is corrected by the next, and the merge is revision-guarded) while
        ``notification`` is an edge whose whole value is timeliness. Both sides
        of the comparison are the durable completion sequence (R3).
        """
        frame = PreEncodedFrame(self._frame(frame_type, payload, session_id=session_id))
        self._tick_had_change = True
        size = frame.byte_len
        for subscription in list(self.subscribers.values()):
            # ``only`` scopes a frame to the subscriptions that advertised the
            # capability it needs (contract §5.3: an ``update`` frame goes ONLY
            # to a subscription whose presence advertised ``update``).
            if only is not None and subscription.id not in only:
                continue
            if (
                since_sequence is not None
                and subscription.baseline_completion_sequence >= since_sequence
            ):
                continue
            if subscription.overflow:
                continue
            if (
                subscription.queued_bytes + size > REPLAY_BYTES
                or subscription.queue.qsize() >= REPLAY_COUNT
            ):
                subscription.overflow = True
                subscription.queue.put_nowait(None)
                subscription.queued_sizes.append(0)
                continue
            subscription.queued_bytes += size
            subscription.queued_sizes.append(size)
            subscription.queue.put_nowait(frame)

    # -- the poller --------------------------------------------------------

    def _ensure_poller(self) -> None:
        if self._task is not None and not self._task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._baseline_ready = loop.create_future()
        self._task = loop.create_task(self._poll_loop())

    async def _poll_loop(self) -> None:
        """Tick while anybody is listening; stop when nobody is.

        Registered with the first subscriber and torn down with the last
        (``_expire_watches``' shape): an idle backend must not hold a 10 Hz
        timer for a stream nobody is reading.
        """
        baseline_ready = self._baseline_ready
        try:
            try:
                await run_background(self._executors, self._take_baseline)
            except Exception as error:  # noqa: BLE001 — fail the connection, not hang it
                if baseline_ready is not None and not baseline_ready.done():
                    baseline_ready.set_exception(error)
                raise
            else:
                # ``open`` waits on this handshake before taking its snapshot:
                # the baseline remains the connection boundary, and intervening
                # authoring writes can no longer be hidden by a later token read.
                if baseline_ready is not None and not baseline_ready.done():
                    baseline_ready.set_result(None)
            failures = 0
            # ``-inf`` rather than 0.0: the comment below says the FIRST failure
            # is reported immediately, and with 0.0 that was only true on a host
            # whose monotonic clock had already passed the interval (review round
            # 2, NIT 1).
            warned_at = float("-inf")
            quiet_ticks = 0
            while True:
                interval = (
                    IDLE_DOORBELL_INTERVAL_S
                    if (not self.subscribers or quiet_ticks >= _IDLE_BACKOFF_QUIET_TICKS)
                    else DOORBELL_INTERVAL_S
                )
                await asyncio.sleep(interval)
                if not self.subscribers:
                    return
                try:
                    self._tick_had_change = False
                    await self._tick()
                    quiet_ticks = (
                        0
                        if self._tick_had_change
                        else min(quiet_ticks + 1, _IDLE_BACKOFF_QUIET_TICKS)
                    )
                except Exception:  # noqa: BLE001 — one bad tick is not the feature
                    quiet_ticks = 0
                    failures += 1
                    # ONE BAD TICK IS NOT THE FEATURE, but a bad tick EVERY tick
                    # is the feature going silently dead — and at DEBUG it looked
                    # exactly like a quiet machine (QA Q3). The first failure is
                    # reported at WARNING at once; while it persists the report is
                    # rate-limited, so a dead channel is visible without a
                    # traceback per tick.
                    logger.debug("desktop feed tick failed", exc_info=True)
                    now = time.monotonic()
                    if now - warned_at >= TICK_FAILURE_WARNING_INTERVAL_S:
                        warned_at = now
                        logger.warning(
                            "desktop feed tick failed %d time(s): the status and "
                            "attention channels are publishing nothing",
                            failures,
                            exc_info=True,
                        )
                else:
                    if failures:
                        logger.warning("desktop feed recovered after %d failed tick(s)", failures)
                        failures = 0
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.debug("desktop feed poller stopped", exc_info=True)

    def _take_baseline(self) -> None:
        """Record the store's state as of the connection, and announce none of it.

        A completion published before the first subscriber arrived is HISTORY.
        Announcing it on connect is the flood the desktop's own Q5 decision
        refuses: what recovers a completion missed while the app was away is the
        durable ``unseen`` mark in the snapshot, not a banner about last night.
        """
        revision = self.store.revision()
        self._revision = revision
        self._published_sequence = revision[0]
        self._acknowledgements = self.store.acknowledgement_map()
        # The heal cursor baselines the same way and for the same reason (R4): a
        # heal that predates the connection is not news, and the ``open``
        # snapshot this client is about to receive already carries the corrected
        # state. Replaying it would republish a correction nobody is stale for.
        healed = self.store.superseded_since(0)
        self._supersede_cursor = int(healed[-1]["sequence"]) if healed else 0
        # THE SETTINGS BASELINE, same no-replay rule (wave 4 slice A): the
        # language already configured when the client connected is what the
        # client's own capabilities read shows, and announcing it would be a
        # frame about last week. Only a change AFTER connect publishes.
        self._config_primed = True
        self._config_fingerprint = _fingerprint(self.config_path)
        self._config_values = _read_config_values(self.config_path)
        self._proposals_primed = True
        self._proposals_fingerprint = _proposals_dir_fingerprint(self.proposals_dir)
        # THE STATUS BASELINE, on the same rule: a status that predates this
        # connection is history. Primed here WITHOUT publishing — the ``open``
        # snapshot's list read is what the client sees the current pair on, and
        # announcing it would be a frame per live session per connect.
        self._prime_status()

    def _prime_status(self) -> None:
        """Prime the status caches from one authoritative read, publishing none of it.

        Runs inside ``_take_baseline``, in the same worker thread, so the whole
        connection's cold reads stay off the event loop. The scan is the list's
        own (``check_zombie=None``, so the verdicts behind every later frame are
        the ones ``decorate_rows`` shows) and never reaps; the fingerprints taken
        here are what make the first doorbell tick after a connection cost
        exactly one stat.

        ``_status_seen`` is filled, not just the caches: that is the NO-REPLAY
        rule for this channel. A session whose status was already ``approval``
        when the client connected produces no frame until the pair CHANGES,
        which is the same rule ``_take_baseline`` applies to the attention
        revision and the attention baseline. Its ORDER KEY is primed beside it for
        the same reason (finding 8): a position change is a catalogue invalidation,
        and a baseline that did not record where each row already was would fire
        one on the first edge for every row.

        A MACHINE THAT HAS NEVER RUN A SESSION IS NOT ONE THIS CREATES THE RUN
        DIRECTORY FOR (review round 1, MAJOR 1), and since #1666's review round 1
        (R1-1) that holds at the SOURCE as well: ``registry.scan`` creates nothing
        and returns ``[]`` for an absent directory, so the ``is_dir`` guard below is
        defence in depth rather than the mechanism. The rest of the prime still
        runs either way, because a session with no record has a status
        (``recent``) whether or not the directory exists, and a status the client's
        list already shows must not be announced as news when the first record does
        appear.

        PRIMED OVER EVERY USER SESSION, not only over the candidates an event
        could name. A session with no record, no wake and no attention has a
        status (``recent``) that the client's list already shows, and priming
        the pair as "unknown" would make the FIRST record write for that session
        -- even a proven-dead one, which is not a record at all for status
        purposes -- announce a pair nothing changed. The read is one
        ``state_many`` over the same name set ``_snapshot`` asks about, paid once
        per connection rather than per tick, which is the budget the feed's own
        docstring sets for connection-time work.
        """
        self._records, self._record_paths, self._record_fingerprints = self._display_records()
        self._registry_fingerprint = _fingerprint(self._registry_dir)
        # Strictly read-only in DesktopFeed: skip per-entry ``clone_json`` copies.
        self._wake_index = read_index(self.root, clone=False)
        self._monitor_index = read_monitor_index(self.root, clone=False)
        # The user-session cache is primed by ``_catalogue_probe`` itself, which
        # is why this asks for no names of its own: the marker read is the one
        # per-directory cost ``_snapshot`` already calls affordable once per
        # connection, and the two now share it instead of paying it twice.
        _token, names = self._catalogue_probe()
        # The TOKEN is recorded as part of the baseline, not merely consulted: the
        # first tick compares against the row set the client was told about, so a
        # set that has not moved since the connection is not an invalidation —
        # the same no-replay rule the attention baseline applies to the revision.
        self._catalogue_token = _token
        # The AUTHORING baseline, on the same rule and for the same reason: a
        # profile or a team that predates this connection is not news to it (its
        # sidebar is loading both lists right now), and priming the token rather
        # than the clock means the first tick re-probes and still publishes
        # nothing — so a change landing in that first second is still caught.
        self._authoring_token = self._authoring_probe()
        # The AVATAR baseline, on the same no-replay rule: pictures that predate
        # this connection are already in the rows the client is loading.
        self._avatar_shas = self._avatar_probe()
        # The CODE-REQUEST baseline, per session and on the same rule: priming the tokens
        # (not the clock) means the first tick re-probes and still publishes nothing for a
        # list the client is already loading, while a change landing inside that first
        # second is still caught.
        self._code_requests_tokens = self._code_requests_probe()
        # The INBOX baseline, on the same no-replay rule: the counts as they
        # stand at connect are what the client's own first list read shows.
        self._notifications_fingerprint = _db_fingerprint(self.notifications.path)
        self._asks_token = self._asks_probe()
        # An unreadable store leaves this ``None`` (unknown), which is what
        # stops a failed read being announced as "0 unread" on connect.
        self._notifications_seen = self._notifications_state_or_none()
        # The ticker owns this first-connection baseline, just like the inbox.
        # Priming it suppresses a fabricated None -> False edge on a quiet
        # start; subscriber open snapshots must never commit this shared state.
        self._approvals_probed_at = time.monotonic()
        try:
            (
                self._approvals_token,
                self._approvals_pending,
                self._approvals_expiry,
            ) = self._approval_snapshot()
            self._approvals_pair_request = self._approvals_pair_request_seen
            self._approvals_pairing = self._approvals_pairing_seen
        except Exception:  # noqa: BLE001 — an optional store remains unknown
            self._approvals_token = None
            self._approvals_pending = None
            self._approvals_expiry = 0.0
            self._approvals_pair_request = None
        # The VOICE baseline, same no-replay rule: the slot as it stood at
        # connect is what the client's own `GET /v1/desktop/voice` returns.
        self._voice_token = voice_slot.slot_token(self.root)
        # Filter candidate IDs to visible user sessions before querying SQLite:
        # ``_catalogue_probe`` already populated ``self._user_cache`` for every
        # directory in ``names``, and ``_row_for`` immediately discards hidden
        # subagent dirs anyway — avoiding passing ~14,000 subagent IDs to
        # ``AttentionStore.state_many``.
        live_candidates = [
            session_id
            for session_id in dict.fromkeys(
                (*self._records, *self._wake_index, *self._monitor_index)
            )
            if self._user_session(session_id)
        ]
        user_names = [name for name in names if self._user_cache.get(name) is True]
        candidates = list(dict.fromkeys((*live_candidates, *user_names)))
        states = (
            self.store.state_many([f"session/{session_id}" for session_id in candidates])
            if candidates
            else {}
        )
        for identity, state in states.items():
            self._attention[self._session_id(identity)] = state
        for session_id in candidates:
            row = self._row_for(session_id)
            if row is not None:
                attention = self._attention.get(session_id)
                # ONE entry build serves BOTH keys: the dedupe pair and the
                # order key are two readings of the same CatalogEntry, and
                # asking each helper separately built it twice per candidate
                # (measured: 16,394 entry_for calls for 8,197 rows on a
                # 15,441-directory store, plus each build's own counted-
                # delegation recompute).
                dedupe, position = catalog.status_and_order_keys(row, attention)
                self._status_seen[session_id] = dedupe
                # The ORDER KEY is primed BESIDE the pair rather than left absent:
                # an absent entry reads as "changed" on the row's first edge, which
                # would cost a connecting client one invalidation per row.
                self._position_seen[session_id] = position

    def _non_urgent_probe_interval_s(self) -> float:
        """Cadence for non-urgent probes (authoring, avatar, code_requests, voice).

        Backs off to :data:`UNFOCUSED_PROBE_INTERVAL_S` only when desktop
        presence has active claims and none of them has a focused window. Keeps
        full :data:`CATALOGUE_PROBE_INTERVAL_S` cadence whenever any window is
        focused or when no presence claims have been reported yet.
        """
        claims = self.presence.claims_snapshot()
        if not claims:
            return CATALOGUE_PROBE_INTERVAL_S
        if any(claim.focused for _sub_id, claim in claims):
            return CATALOGUE_PROBE_INTERVAL_S
        return UNFOCUSED_PROBE_INTERVAL_S

    def _run_periodic_probes(
        self,
        due: frozenset[str],
    ) -> tuple[dict[str, Any], dict[str, BaseException]]:
        """Execute all due periodic read probes in ONE worker hop with isolation.

        Each probe runs inside its own ``try/except`` so one transient failure
        cannot prevent unrelated channels in the same tick from updating, while
        collapsing up to a dozen thread-pool hops per second into one.
        """
        results: dict[str, Any] = {}
        errors: dict[str, BaseException] = {}
        if "catalogue" in due:
            try:
                results["catalogue"] = self._catalogue_probe()
            except Exception as exc:  # noqa: BLE001
                errors["catalogue"] = exc
        if "status" in due:
            try:
                results["status"] = self._probe_status_bundle()
            except Exception as exc:  # noqa: BLE001
                errors["status"] = exc
        if "authoring" in due:
            try:
                results["authoring"] = self._authoring_probe()
            except Exception as exc:  # noqa: BLE001
                errors["authoring"] = exc
        if "avatar" in due:
            try:
                results["avatar"] = self._avatar_probe()
            except Exception as exc:  # noqa: BLE001
                errors["avatar"] = exc
        if "code_requests" in due:
            try:
                results["code_requests"] = self._code_requests_probe()
            except Exception as exc:  # noqa: BLE001
                errors["code_requests"] = exc
        if "asks" in due:
            try:
                results["asks"] = self._asks_probe()
            except Exception as exc:  # noqa: BLE001
                errors["asks"] = exc
        if "approvals" in due:
            try:
                token, pending, expiry = self._approval_snapshot()
                pair_request = self._approvals_pair_request_seen
                pairing = self._approvals_pairing_seen
                try:
                    crossing: tuple[tuple[int, int, int] | None, list[str]] | None = (
                        self._crossing_hint_snapshot()
                    )
                except Exception:  # noqa: BLE001 — optional hint never fails the feed
                    crossing = None
                results["approvals"] = (token, pending, expiry, pair_request, pairing, crossing)
            except Exception as exc:  # noqa: BLE001
                errors["approvals"] = exc
        if "voice" in due:
            try:
                token = voice_slot.slot_token(self.root)
                slot = voice_slot.read_slot(self.root) if token != self._voice_token else None
                results["voice"] = (token, slot)
            except Exception as exc:  # noqa: BLE001
                errors["voice"] = exc
        return results, errors

    def _poll_doorbells(
        self,
    ) -> tuple[
        tuple[tuple[int, int, int] | None, ...],
        tuple[int, int, int] | None,
        tuple[int, int, int] | None,
        tuple[tuple[int, int, int] | None, ...],
        tuple[int, int] | None,
    ]:
        """Sample all five quiet-tick stat doorbells in ONE worker call (no extra hop)."""
        return (
            _db_fingerprint(self.store.path),
            _fingerprint(self._registry_dir),
            _fingerprint(self.config_path),
            _db_fingerprint(self.notifications.path),
            _proposals_dir_fingerprint(self.proposals_dir),
        )

    async def _tick(self) -> None:
        # A fresh presence answer per tick: both banner legs share this one
        # (``_tick_presence``), and a stale one from the previous pass would
        # decide a banner about a window that has already moved.
        self._presence_this_tick = None
        self._notifications_moved = False
        # The tick's own number, so a frame that may only be published once per
        # tick can say which tick it is in (the catalogue invalidation, finding 8).
        self._tick_index += 1
        # 1. THE BATCHED DOORBELLS. Eight stats across four paths in ONE
        # ``executors.background`` worker hop (attention.db + sidecars,
        # run/mobile, config.yml, notifications.db + sidecars) — no SQL, no
        # connection, and 4x fewer thread-pool round-trips per quiet tick.
        (
            fingerprint,
            registry_fingerprint,
            config_fingerprint,
            notifications_fingerprint,
            proposals_fingerprint,
        ) = await run_background(self._executors, self._poll_doorbells)
        # THE BOUNDED AUTHORITATIVE RECOVERY (R1). A "nothing moved" answer is not
        # proof, so the revision is ALSO read on its own slow clock and a move
        # found there publishes exactly as a doorbell move would. Without this the
        # only recovery from a doorbell that cannot see a change is another,
        # unrelated change — which is what the finding says must not be the cure.
        now = time.monotonic()
        recovered = now - self._revision_probed_at >= AUTHORITATIVE_RECOVERY_INTERVAL_S
        # A tick that could not finish its delta left the cursors where they
        # were, so the work is still owed even though nothing has moved since:
        # the retry gate is the pending flag, NOT the stat comparison. Gating the
        # retry on the doorbell is exactly the hole R5 reports — the fingerprint
        # had already been committed against an event that was then dropped.
        if fingerprint != self._fingerprint or self._delta_pending or recovered:
            self._revision_probed_at = now
            # 2. THE REVISION GATE IS THE AUTHORITY, and the delta below is only
            # an optimisation. A heal moves neither `MAX(sequence)` nor
            # `SUM(acknowledged)` — it moves the `supersedes` counter — so a tick
            # that trusted the delta alone would miss it entirely.
            revision = await run_background(self._executors, self.store.revision)
            if revision != self._revision:
                # Deliberately NOT wrapped in a try/except here: the exception has
                # to reach `_poll_loop`, which keeps the poller alive and logs it.
                # What matters is the ORDER — the pending flag goes up and the
                # cursors stay uncommitted until the emission has actually
                # happened, so a transient read failure costs a retry rather than
                # the event.
                try:
                    await self._emit_delta()
                    self._tick_had_change = True
                except Exception:
                    self._delta_pending = True
                    # Retried on the next tick, which is ``DOORBELL_INTERVAL_S``
                    # away, so a persistently unreadable store costs one failing
                    # read per tick — the same rate a continuously-written store
                    # already pays for its revision.
                    raise
                self._revision = revision
            self._delta_pending = False
            self._fingerprint = fingerprint
        # 1b. THE RECORD DOORBELL — the status channel's edge clock. ONE stat on
        # ``run/mobile``: a staged write + rename in that directory moves its
        # mtime, so every status edge (a gate armed, a turn started, a routine
        # leaving) AND every 15 s heartbeat rings here. The tick is FIVE stats
        # now, still no SQL on a quiet tick, and the read below happens only for
        # a record whose OWN fingerprint moved — or, when NOTHING cached moved but
        # the directory did, once through the probe below (a session's first
        # record has no cached file to compare, and that is the case that
        # fallback exists for).
        if registry_fingerprint != self._registry_fingerprint or self._record_pending:
            # Deliberately NOT wrapped: the exception has to reach ``_poll_loop``,
            # which keeps the poller alive. The ORDER is what matters — the
            # pending flag goes up and the cached fingerprints stay uncommitted
            # for the records that were not read, so a transient read failure
            # costs a retry rather than the event.
            try:
                moved, needs_probe = await run_background(
                    self._executors, self._reread_moved_records
                )
                if moved:
                    seq_before = self.sequence
                    inv_before = self._catalogue_invalidated
                    await self._publish_status_changes(moved)
                    if self.sequence != seq_before or self._catalogue_invalidated != inv_before:
                        self._tick_had_change = True
                if needs_probe:
                    # A first publication or a lost representative cannot be
                    # resolved from one PID file. Reuse the rate-limited probe
                    # even if other known sessions changed on this same tick.
                    # Only wake doorbell cadence if an actual frame or catalogue
                    # invalidation occurred (ignore heartbeat-only dir touches).
                    seq_before = self.sequence
                    inv_before = self._catalogue_invalidated
                    await self._maybe_probe_unattributed()
                    if self.sequence != seq_before or self._catalogue_invalidated != inv_before:
                        self._tick_had_change = True
            except Exception:
                self._record_pending = True
                raise
            self._record_pending = False
            self._registry_fingerprint = registry_fingerprint
        # 1c. THE SETTINGS DOORBELL (wave 4 slice A). ONE stat on ``config.yml``
        # — the file every settings-write origin touches (the TUI page, the
        # desktop route, the agent's ``setting`` tool, a hand edit) — so a
        # language change publishes ONE ``config`` frame regardless of which
        # process wrote it. The values compare costs a raw YAML read only when
        # the stat moved, and names the keys that actually changed, so a
        # metadata-only touch publishes nothing.
        #
        # A BROKEN FILE ANNOUNCES NOTHING: an unreadable config publishes no
        # frame (there is nothing truthful to name), the last good snapshot is
        # kept, and the REPAIR is what publishes — diffed against that snapshot
        # so it names exactly what moved across the broken window. And note the
        # first write on a config carrying no defaults materializes the
        # manager's in-memory defaults along with the written key, so THAT one
        # frame names every materialized key beside the semantic one; a config
        # already carrying its defaults frames exactly the keys a caller moved.
        if not self._config_primed or config_fingerprint != self._config_fingerprint:
            values = await run_background(self._executors, _read_config_values, self.config_path)
            if not self._config_primed:
                # Defensive pre-baseline prime (tests drive ``_tick`` directly):
                # nothing to compare against, so nothing is news.
                self._config_primed = True
                self._config_fingerprint = config_fingerprint
                self._config_values = values
            else:
                self._config_fingerprint = config_fingerprint
                if values is not None:
                    previous = self._config_values or {}
                    changed = sorted(
                        key
                        for key in set(values) | set(previous)
                        if values.get(key) != previous.get(key)
                    )
                    self._config_values = values
                    if changed:
                        # The language comes from the SNAPSHOT just parsed —
                        # ``resolve_language(config=...)`` takes the raw value
                        # (an absent/`auto` one exercises the chain) — so the
                        # frame agrees with ``GET /v1/capabilities`` without the
                        # feed ever constructing a ConfigManager: that path can
                        # rename a malformed file aside, and a watcher must
                        # never be the thing that does.
                        raw = values.get("language")
                        language = await run_background(
                            self._executors,
                            resolve_language,
                            raw if isinstance(raw, str) else "auto",
                        )
                        # The same doorbell is the server's only view of a
                        # language written by ANOTHER process (CLI/TUI/hand
                        # edit): move the process's active locale with it so
                        # the settings registry copy and wire resolvers stop
                        # painting the boot language (``follow_language``).
                        # Idempotent, so the PATCH route's own move is a no-op
                        # here. ``language`` is already the resolved locale.
                        follow_language(language)
                        # The payload comes from the SHARED builder so this
                        # surface and the relay daemon's /api/config/events
                        # cannot drift (see i18n/frames.py).
                        self._publish(
                            "config",
                            config_frame_payload(changed, language),
                        )
        # 1d. THE PROPOSAL DOORBELL: one cached-dir fingerprint (no profile
        # snapshot), primed at baseline. Proposals are account-wide, so the
        # frame is machine-wide and live-only — clients re-read the list route
        # on receipt, and ``_tick_had_change`` resets ``quiet_ticks`` naturally.
        if not self._proposals_primed:
            self._proposals_primed = True
            self._proposals_fingerprint = proposals_fingerprint
        elif proposals_fingerprint != self._proposals_fingerprint:
            self._proposals_fingerprint = proposals_fingerprint
            self._tick_had_change = True
            self.publish_profile_proposals_changed()
        # 3–10. BATCHED PERIODIC READ PROBES.
        # Determine which periodic read probes are due on this tick and execute
        # ALL of them in ONE ``run_background`` worker hop (with per-probe
        # ``try/except`` isolation), then apply state updates and publish frames
        # on the event loop in the exact original order below.
        probe_now = time.monotonic()
        non_urgent_interval = self._non_urgent_probe_interval_s()
        due: set[str] = set()
        if probe_now - self._catalogue_probed_at >= CATALOGUE_PROBE_INTERVAL_S:
            due.add("catalogue")
            self._catalogue_probed_at = probe_now
        if probe_now - self._status_probed_at >= STATUS_PROBE_INTERVAL_S:
            due.add("status")
            self._status_probed_at = probe_now
        if probe_now - self._authoring_probed_at >= non_urgent_interval:
            due.add("authoring")
            self._authoring_probed_at = probe_now
        if probe_now - self._avatar_probed_at >= non_urgent_interval:
            due.add("avatar")
            self._avatar_probed_at = probe_now
        if probe_now - self._code_requests_probed_at >= non_urgent_interval:
            due.add("code_requests")
            self._code_requests_probed_at = probe_now
        if probe_now - self._asks_probed_at >= CATALOGUE_PROBE_INTERVAL_S:
            due.add("asks")
            self._asks_probed_at = probe_now
        if probe_now - self._approvals_probed_at >= CATALOGUE_PROBE_INTERVAL_S:
            due.add("approvals")
            self._approvals_probed_at = probe_now
        if probe_now - self._voice_probed_at >= non_urgent_interval:
            due.add("voice")
            self._voice_probed_at = probe_now

        probe_results: dict[str, Any] = {}
        probe_errors: dict[str, BaseException] = {}
        if due:
            probe_results, probe_errors = await run_background(
                self._executors, self._run_periodic_probes, frozenset(due)
            )
            for name, exc in probe_errors.items():
                if name != "approvals":
                    logger.debug(
                        "desktop feed periodic probe %s failed",
                        name,
                        exc_info=exc,
                    )

        def _prefetched(name: str) -> Any:
            if name in probe_results:
                return probe_results[name]
            if name in probe_errors:
                return _PROBE_FAILED
            return _UNSET

        # 3. THE CATALOGUE HAS ITS OWN SCHEDULE (R2).
        await self._maybe_emit_catalogue(prefetched=_prefetched("catalogue"))
        # 4. THE STATUS CLOCK (``STATUS_PROBE_INTERVAL_S``).
        await self._maybe_probe_status(prefetched=_prefetched("status"))
        # 5. THE INVALIDATION THE STATUS CHANNEL OWES (finding 8).
        # Flush-only: step 3 already ran the due catalogue probe in the batch,
        # so do not re-probe if the batched worker hop took >= 1.0 s.
        await self._maybe_emit_catalogue(allow_probe=False)
        # 6. THE AUTHORING INVALIDATION.
        await self._maybe_emit_authoring(prefetched=_prefetched("authoring"))
        # 6b. THE AVATAR CHANGE SIGNAL (``agent.avatar.changed``).
        await self._maybe_emit_avatar_changes(prefetched=_prefetched("avatar"))
        # 7. THE CODE-REQUEST INVALIDATION, per session.
        await self._maybe_emit_code_requests(prefetched=_prefetched("code_requests"))
        # 8. THE INBOX INVALIDATION (docs/design/notifications-inbox.md §5.3):
        await self._maybe_emit_notifications(
            fingerprint=notifications_fingerprint,
            prefetched_asks=_prefetched("asks"),
        )
        await self._maybe_emit_approvals(prefetched=_prefetched("approvals"))
        # 9. THE ITEM BANNER LEG (docs/design/notifications-inbox.md §5.3/rung 2):
        # only while a live desktop lease advertises the `update` kind, and only
        # for revisions nothing has claimed yet.
        await self._emit_item_notifications()
        # 10. THE VOICE SLOT.
        await self._maybe_emit_voice(prefetched=_prefetched("voice"))

    # -- the item banner leg (contract §3.5, rung 2) -------------------------

    def _item_banner_payload(self, row: dict[str, Any]) -> dict[str, Any]:
        """One ``notification`` frame body for an item revision (kind ``update``).

        The type stays ``notification`` and ``notification_contract`` stays 1:
        ``kind`` is the additive half, and the contract already promises that an
        unknown kind renders as text (``ui:desktop-session-contract.ts``), so an
        older renderer shows the words instead of a banner it cannot focus.

        PRIVACY (round-1 R2): ``title``/``body`` pass through the same
        ``delivery.banner_text`` the runtime rung uses, so with
        ``display.notification_session_name`` off the frame carries only the
        brand and the house sentence — never ``body_md``.

        ``focus_policy`` is ``always`` (round-1 N1): a member of the UI's wire
        union (``"when_unfocused" | "always"``). An item is raised because the
        operator is away from it; a focused app is no reason to drop it.
        """
        from local_operator.notifications.delivery import banner_text

        session_id = str(row.get("session_id") or "")
        title, body = banner_text(str(row.get("title") or ""), str(row.get("body_md") or ""))
        return {
            "kind": "update",
            "notification_id": str(row.get("id") or ""),
            "item_revision": int(row.get("revision") or 0),
            "priority": str(row.get("priority") or ""),
            "title": title,
            "body": body,
            "session_id": session_id,
            "focus_policy": "always",
            "dedupe_key": f"item:{row.get('id')}:{row.get('revision')}",
        }

    def _tick_presence(self) -> DesktopPresence:
        """This tick's presence answer, read once and shared across both legs.

        Completions and inbox items decide from the same machine state, and the
        reading is a directory walk, so one pass takes it and both ask the same
        object. UNCACHED, because a banner must not be decided by a lease that
        moved inside the 2 s cache window; ``_tick`` clears it at the start of
        every pass so a tick cannot inherit the previous one's answer.
        """
        if self._presence_this_tick is None:
            self._presence_this_tick = desktop_presence(self.root, cached=False)
        return self._presence_this_tick

    def _update_subscriptions(self) -> frozenset[str]:
        """THIS feed's live subscriptions whose presence advertised ``update``.

        Round-1 R3: the gate and the target are per subscription, never the
        machine-wide aggregate. Another serve process's lease advertising
        ``update`` says nothing about whether THIS process's subscribers can
        raise a frame it publishes, so this feed claims only for its own.
        """
        return frozenset(
            subscription_id
            for subscription_id, claim in self.presence.claims_snapshot()
            if claim.can_notify and "update" in claim.kinds and subscription_id in self.subscribers
        )

    async def _emit_item_notifications(self) -> None:
        """RUNG 2: raise unread ``high`` items to the subscriptions that advertise ``update``.

        The desktop half of the banner ladder. Round-1 remediation:
        - GATES (R2/Q1): the completion leg's two refusals apply before any
          claim — the operator's switch and the rig guard. A gated row is NOT
          claimed, so it stays owed for a process allowed to raise it.
        - TARGET (R3): frames go ONLY to this feed's advertising subscriptions,
          and this feed claims only while it has one.
        - OWED (R3/Q3): examined at the first advertising tick after start,
          whenever the advertising set changes, while a row is held in its
          grace, and on every store doorbell — not only on the doorbell, which
          a restarted feed baselines past.
        - GRACE (N2/Q4): a revision younger than ``BANNER_GRACE_MS`` is not
          claimed yet, so an in-view receipt can cancel it.
        - BURST (R4/Q2): per WINDOW, not per tick: at most ``BURST_LIMIT``
          singles per ``ITEM_BURST_WINDOW_S``, then ONE digest that claims the
          whole remainder in that pass.
        - STRAND-FREE (R5): a claim that raises mid-pass releases every row
          this pass already claimed and did not publish.
        """
        from local_operator.notifications.delivery import (
            BANNER_GRACE_MS,
            PARK_ITEM_PREFIXES,
            gates_refuse,
            grace_remaining_ms,
        )
        from local_operator.notifications.store import NotificationStore

        advertising = self._update_subscriptions()
        if advertising != self._update_subscribers:
            self._update_subscribers = advertising
            self._items_owed = True
        # A quiet tick stays SQL-free: nothing moved, nothing newly owed.
        if not (self._notifications_moved or self._items_owed):
            return
        if not advertising:
            return  # owed stays set: the first advertising tick examines it
        if gates_refuse():
            return
        store = NotificationStore(self.root)
        try:
            pending = await run_background(
                self._executors,
                lambda: [
                    dict(row)
                    for row in store.undelivered(
                        priority="high",
                        limit=ITEM_CLAIM_BOUND,
                        # A PARK announces itself (a local gate through
                        # ``_announce_pending``, a peer park through the TUI's
                        # park notice): the ladder must not put a second card on
                        # one event (``delivery.PARK_ITEM_PREFIXES``).
                        exclude_prefixes=PARK_ITEM_PREFIXES,
                    )
                ],
            )
        except Exception:  # noqa: BLE001 - a banner never breaks the feed
            return
        held = [row for row in pending if grace_remaining_ms(row) > 0]
        now_retry = time.monotonic()
        cooling = [
            row
            for row in pending
            if self._item_retry_after.get(str(row.get("id")), 0.0) > now_retry
        ]
        ready = [
            row
            for row in pending
            if grace_remaining_ms(row) <= 0
            and self._item_retry_after.get(str(row.get("id")), 0.0) <= now_retry
        ]
        # Re-examine next tick while anything is held (or a bounded read was
        # full); otherwise this pass covered everything owed.
        self._items_owed = bool(held) or bool(cooling) or len(pending) >= ITEM_CLAIM_BOUND
        if not ready:
            return
        now = time.monotonic()
        if now - self._item_window_started >= ITEM_BURST_WINDOW_S:
            self._item_window_started = now
            self._item_window_singles = 0
            self._item_window_digested = False
        if self._item_window_digested:
            # The window already told them "N more"; anything later waits for
            # the next window rather than re-arming the interruption.
            self._items_owed = True
            return
        room = max(0, BURST_LIMIT - self._item_window_singles)
        single_rows, rest = ready[:room], ready[room:]
        # ONE DIGEST FOR THE WHOLE BURST: a burst written over a few hundred
        # milliseconds matures over the same span, so a digest issued while
        # its tail is still held would leave that tail to become fresh singles
        # in the next window. Wait for the held rows — bounded by one grace
        # past the window's start, so a steady stream cannot postpone it.
        settle_s = BANNER_GRACE_MS / 1000
        digest_now = bool(rest) and (not held or now - self._item_window_started >= settle_s)
        if rest and not digest_now:
            self._items_owed = True
        singles = await self._claim_item_rows(store, single_rows)
        if singles is None:
            return
        overflow: list[dict[str, Any]] = []
        if digest_now:
            claimed_rest = await self._claim_item_rows(store, rest, already=singles)
            if claimed_rest is None:
                return
            overflow = claimed_rest
        for row in singles:
            self._publish("notification", self._item_banner_payload(row), only=advertising)
        self._item_window_singles += len(singles)
        if overflow:
            self._publish("notification", self._item_banner_digest(overflow), only=advertising)
            self._item_window_digested = True

    async def _claim_item_rows(
        self,
        store: Any,
        rows: list[dict[str, Any]],
        *,
        already: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]] | None:
        """Claim ``rows`` for this feed; ``None`` when a claim raised (R5).

        On a raise, every claim this pass holds and has not published —
        ``already`` plus what this call won — is released before returning,
        so a store hiccup mid-pass strands nothing: the rows stay owed and the
        next tick retries them.
        """
        won: list[dict[str, Any]] = []
        for row in rows:
            try:
                got = await run_background(
                    self._executors, store.claim_delivery, str(row["id"]), "feed"
                )
            except Exception:  # noqa: BLE001 - released below, retried next tick
                await self._release_item_claims(store, list(already or []) + won)
                self._items_owed = True
                return None
            if got:
                won.append(row)
        return won

    async def _release_item_claims(self, store: Any, rows: list[dict[str, Any]]) -> None:
        """Give back this pass's unpublished claims (round-1 R5), best-effort.

        Each released row also gets a retry deadline (R5-1): the release rolls the
        cooldown stamp back, so without this the next 100 ms tick would claim and
        release it again, forever.
        """
        for row in rows:
            self._item_retry_after[str(row.get("id"))] = time.monotonic() + ITEM_RETRY_BACKOFF_S
            try:
                await run_background(
                    self._executors,
                    store.release_delivery,
                    str(row["id"]),
                    int(row["revision"]),
                    "feed",
                )
            except Exception:  # noqa: BLE001 - an unreleased claim is logged, not raised
                logger.warning("feed: could not release item claim %s", row.get("id"))

    def _item_banner_digest(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """One frame standing in for the rest of a burst window (R4/Q2).

        Deliberately copy-free: it names no sentence, only the count and the
        ids, so the surface that advertises ``update`` words it (that renderer
        owns the copy, and a second English string here would be a second thing
        to translate).
        """
        return {
            "kind": "update",
            "overflow": True,
            "count": len(rows),
            "notification_ids": [str(row.get("id") or "") for row in rows],
            "priority": "high",
            "dedupe_key": "item:digest:" + ";".join(str(row.get("id") or "") for row in rows),
        }

    async def _maybe_emit_voice(self, *, prefetched: Any = _UNSET) -> None:
        """Publish ``type: "voice"`` with ``{active}`` when the slot moved.

        A LEVEL, not an edge: the payload is the slot as it now is, so a burst of
        switches that lands inside one probe is one frame carrying the latest
        holder. That is all a renderer needs, since it shows only who holds the
        slot now. Uses :meth:`_non_urgent_probe_interval_s`.
        """
        if prefetched is _PROBE_FAILED:
            return
        if prefetched is _UNSET:
            now = time.monotonic()
            if now - self._voice_probed_at < self._non_urgent_probe_interval_s():
                return
            self._voice_probed_at = now
            token = await run_background(self._executors, voice_slot.slot_token, self.root)
            if token == self._voice_token:
                return
            self._voice_token = token
            slot = await run_background(self._executors, voice_slot.read_slot, self.root)
        else:
            token, slot = prefetched
            if token == self._voice_token:
                return
            self._voice_token = token
        self._publish("voice", {"active": slot.public() if slot is not None else None})

    async def _maybe_probe_unattributed(self) -> None:
        """The doorbell's unattributed-move fallback, RATE-LIMITED (NIT 1).

        A first publication has no cached file. A lost representative can
        reveal a previously hidden file. Either can benefit from an early
        probe, but a write caught mid-stage or a new PID per tick can fire
        this path at the doorbell's own rate. Each firing is a full scan
        that also stamps the probe's clock.

        #: The limit is the FALLBACK's own clock rather than the probe's: the
        #: probe's stamp is set by the connection baseline moments before the
        #: first record of a session is written, so gating on that one would
        #: suppress exactly the case the fallback exists for. A suppressed
        #: fallback is covered within one interval by the regular probe, because
        #: the clock that gates THAT one was stamped by the last probe of either
        #: kind — so the worst case for a first record is the probe's own promise
        #: (1 s) and not worse, while a stream of unattributed moves costs one
        #: scan per second instead of ten.
        """
        now = time.monotonic()
        if now - self._unattributed_probed_at < UNATTRIBUTED_PROBE_MIN_INTERVAL_S:
            return
        self._unattributed_probed_at = now
        await self._probe_status()

    async def _emit_delta(self) -> None:
        """Publish one ``attention`` frame per changed session, then banners.

        COMMIT-AFTER-PROCESSING, deliberately (R5). Every read this needs is
        gathered first and every cursor is committed LAST: ``_published_sequence``
        and ``_acknowledgements`` used to advance while the loop that consumed
        them was still running, so a ``state_many`` that raised on a locked
        database had already consumed the row — the poll loop stayed alive, the
        next tick saw an unchanged fingerprint and returned early, and that
        completion was then silent on every surface forever. Nothing here may
        write a cursor before the emission it describes has happened.
        """
        published, acknowledgements, superseded = await asyncio.gather(
            run_background(self._executors, self.store.published_since, self._published_sequence),
            run_background(self._executors, self.store.acknowledgement_map),
            run_background(self._executors, self.store.superseded_since, self._supersede_cursor),
        )
        changed: list[str] = []
        fresh: list[dict[str, Any]] = []
        #: The cursors this tick would commit IF it finishes; held here rather
        #: than written to ``self`` until the publishes below have happened.
        published_sequence = self._published_sequence
        supersede_cursor = self._supersede_cursor
        for row in published:
            published_sequence = max(published_sequence, int(row["sequence"]))
            changed.append(str(row["conversation"]))
            if row["kind"] in BRIDGE_NOTIFIABLE_KINDS:
                fresh.append(row)
        for conversation, acknowledged in acknowledgements.items():
            if self._acknowledgements.get(conversation) != acknowledged:
                changed.append(conversation)
        # R4: the identities the ``supersedes`` term moved, which appear in
        # NEITHER of the two deltas above because a heal updates its row in
        # place. They join ``changed`` and so get a corrected ``attention`` frame
        # — and deliberately NOT ``fresh``, which is what keeps a heal from
        # producing a second banner: the healed row's own sequence is untouched,
        # so its ``unseen`` mark is unchanged and the read watermark still
        # governs it.
        for row in superseded:
            supersede_cursor = max(supersede_cursor, int(row["sequence"]))
            changed.append(str(row["conversation"]))

        identities = [
            item for item in dict.fromkeys(changed) if self._user_session(self._session_id(item))
        ]
        states: dict[str, dict[str, Any]] = {}
        if identities:
            states = await run_background(self._executors, self.store.state_many, identities)
            for identity in identities:
                state = states.get(identity)
                if state is not None:
                    # No `supported` key here, deliberately: only a live runtime
                    # can answer it and the feed has none. The renderer's merge
                    # preserves the value it already holds rather than clearing
                    # it, which is what keeps the read receipt working for the
                    # session on screen.
                    self._publish("attention", state, session_id=self._session_id(identity))
            # THE SAME TICK'S ATTENTION FACTS ARE ALSO A STATUS EDGE. The derived
            # pair changes here more often than anywhere else — ``complete``,
            # ``error`` and ``interrupted`` are read off the completion the frame
            # above is about — and the states are already in hand, so this costs
            # no second read and no second derivation. It sits BEFORE the commit
            # point below, so a failure here retries the whole tick rather than
            # publishing half an edge.
            await self._publish_status_changes(identities, states)
        if fresh:
            await self._emit_notifications(fresh, states)

        # THE COMMIT POINT. Reached only if every read and every publish above
        # succeeded; an exception before this line leaves the previous cursors in
        # place and ``_tick`` raises the pending flag for the retry.
        self._published_sequence = published_sequence
        self._acknowledgements = acknowledgements
        self._supersede_cursor = supersede_cursor

    async def _emit_notifications(
        self, fresh: list[dict[str, Any]], states: dict[str, dict[str, Any]]
    ) -> None:
        """Compose a banner for each newly published, unseen, unbridged session.

        ``self._bridged()`` must answer in ``session/<id>`` keys, and must list a
        session only when its bridge has a LIVE subscriber that can notify:
        a bridge retained in the pool with nobody attached announces nothing, so
        excluding it here would leave the completion unannounced everywhere.

        TWO GATES KEEP THE TEST HOSTING OFF THE WIRE, and they are different
        questions rather than belt-and-braces. The process switch is "am I
        allowed to notify at all" — a backend started by a rig or a test has
        it on, and a backend the OPERATOR is running does not. The per-session
        read is "was this conversation ever run on the mock", which is the one
        the operator's own backend needs: it polls a store a rig may have left
        mock sessions in, from a process that never touched the mock itself.
        Without it, that store's conversations banner the operator with "Hello
        from the mock provider!" on the machine-wide channel.

        AND A THIRD, WHICH IS NOT ABOUT THE MOCK: the identity test
        (``desktop_belongs_to_this_process``) refuses the OFFER from a backend
        that is not the user's own run. The banner this composes is raised by
        another process — the desktop app attached here — under ITS bundle
        identity, so withholding the frame is the only place this repository can
        decline it, and a backend under a redirected ``HOME`` is a rig or a
        sandbox by the same reasoning the TUI's own OS legs use.

        A FOURTH FILTER IS §14, and it is not a test-hosting gate: the session
        computed one ``notify`` value per completion and the delta read carries
        it PER ROW (``row["notify"]``), so a quiet wake/monitor completion is
        filtered here without the feed re-deriving anything from the row's kind
        or origin. The gate reads the ROW, never the conversation's latest
        state — slice-3 review round 1's F1: one tick can carry two completions
        of one session, and a state-based gate inverted §14 in both orders
        (quiet-then-loud announced the quiet one; loud-then-quiet swallowed the
        loud one). ``.get``'s default True keeps rows from older builds exactly
        as loud as they were.
        """
        from local_operator.tui.notify import (
            desktop_belongs_to_this_process,
            notifications_enabled,
        )

        if not notifications_enabled():
            return
        if not desktop_belongs_to_this_process():
            return
        bridged = set(self._bridged())
        candidates: list[tuple[str, str, str, str, int]] = []
        # See below: filled on first use, then reused for every remaining row.
        presence: DesktopPresence | None = None
        for row in fresh:
            identity = str(row["conversation"])
            if identity in bridged:
                # THE STEADY-STATE GUARD against two banners for one completion.
                # A session with a live bridge has its own composer and its own
                # `focus_policy`; the feed yields to it rather than racing it.
                continue
            state = states.get(identity)
            if state is None or not state.get("unseen"):
                continue
            if not row.get("notify", True):
                # §14: quiet — read off THIS row, never the conversation's
                # LATEST state (review round 1, F1): a tick can carry several
                # completions of one session, and the latest row's value must
                # not decide an older row's fate. ``published_since`` already
                # carries each row's own value; ``state`` is for ``unseen``
                # and presence only.
                continue
            # ONE presence read per candidate SET (review round 2, R14), taken
            # lazily so a tick whose rows are all bridged still pays none: the
            # answer is identical for every row in this tick, and the read is a
            # mkdir + chmod + readdir + one read per record on disk, so doing it
            # per candidate made a fleet burst — the scenario this channel
            # exists for — pay N of them inside one tick against 1 before.
            if presence is None:
                presence = await run_background(self._executors, self._tick_presence)
            # ADR 0009: the ROW's routing facts (this row's own kind/origin,
            # F1's rule), over the conversation's unseen state.
            route = {
                **state,
                **{
                    key: row[key]
                    for key in ("kind", "origin", "needs_user", "notify")
                    if key in row
                },
            }
            if route.get("origin") == "mobile":
                # Only a mobile-origin row reads the device registry; off the
                # loop like the test-hosting read below.
                policy = await run_background(
                    self._executors,
                    self._focus_policy_for,
                    self._session_id(identity),
                    presence,
                    route,
                )
            else:
                policy = self._focus_policy_for(self._session_id(identity), presence, route)
            if policy is None:
                continue
            if await run_background(
                self._executors,
                session_uses_test_hosting,
                self.sessions_dir / self._session_id(identity),
            ):
                # A mock conversation in this store, whoever ran it. Asked LAST
                # of the candidate filters, because it is the only one that
                # reads a file: a store with a hundred finished real sessions
                # pays nothing for them (they stop at the cheap checks above),
                # and one banner's worth of work for the row this saves.
                #
                # OFF THE LOOP, because that read is not cheap: it is a backward
                # walk to the newest v2 row, measured at 57-745 ms on this
                # operator's three largest journals, and this line runs for every
                # candidate row. `session_uses_test_hosting` memoises its verdict
                # on the journal's `(mtime_ns, size)`, so the steady tick is a
                # `stat`; the thread hop is for the misses, which is the whole
                # reason a serve backend must not do this inline.
                continue
            candidates.append(
                (identity, str(row["token"]), str(row["kind"]), policy, int(row["sequence"]))
            )
        if not candidates:
            return
        candidates.sort(key=lambda item: item[4])
        for identity, token, kind, policy, sequence in candidates[:BURST_LIMIT]:
            try:
                payload = await run_background(
                    self._executors,
                    notification_payload,
                    cast(NotificationKind, kind),
                    session_dir=self.sessions_dir / self._session_id(identity),
                    token=token,
                    session_id=self._session_id(identity),
                    focus_policy=policy,
                )
            except Exception:  # noqa: BLE001 — chrome must not stop the channel
                # ONE UNREADABLE SESSION COSTS ONE BANNER, NEVER THE FEED. This
                # loop is driven by the poller task, so an exception escaping
                # here would end the tick that keeps every subscriber's attention
                # frames flowing — a background completion would then be silent
                # on every surface, which is the defect this module exists to
                # close. The same rule the bridge applies at `_maybe_publish_
                # notification` (T-B13), applied to the machine-wide channel.
                logger.debug("feed compose failed for %s", identity, exc_info=True)
                continue
            self._publish(
                "notification",
                payload,
                session_id=self._session_id(identity),
                since_sequence=sequence,
            )
        overflow = candidates[BURST_LIMIT:]
        if overflow:
            self._publish(
                "notification",
                self._digest_payload(overflow),
                session_id=self._session_id(overflow[-1][0]),
                since_sequence=overflow[-1][4],
            )

    def _digest_payload(self, overflow: list[tuple[str, str, str, str, int]]) -> dict[str, Any]:
        """One banner standing in for the completions the ceiling held back.

        Composed from the TUI's own digest vocabulary
        (``background_digest_title`` / ``BODY_BACKGROUND_DIGEST`` /
        ``digest_subtitle``) rather than minted here: the two transports make
        the same promise, and a second wording for "several sessions finished"
        is a second thing to keep in step. The count is the whole remainder —
        an absolute number, not one relative to the ceiling.
        """
        from local_operator.tui.notify import (
            BODY_BACKGROUND_DIGEST,
            background_digest_title,
            digest_subtitle,
        )

        kinds = [kind for _identity, _token, kind, _policy, _sequence in overflow]
        # The ids ride along so the client can land the click on the catalogue
        # rather than on an arbitrary member of the set — which is the one
        # decision a digest banner cannot make for the user.
        return {
            "contract": 1,
            "kind": "complete",
            "title": background_digest_title(len(overflow)),
            "status": digest_subtitle(kinds),
            "body": BODY_BACKGROUND_DIGEST,
            "body_is_snippet": False,
            "body_is_failure": False,
            "title_is_session_name": False,
            # No single completion owns this frame, so its dedupe key is keyed
            # on the SET. It must not collide with any member's own key: a
            # digest is not a duplicate of a per-session banner, it is the
            # announcement that several happened.
            "dedupe_key": "burst:" + ",".join(sorted(token for _i, token, _k, _p, _s in overflow)),
            "completion_token": None,
            "session_name": None,
            "focus_policy": "always",
            "burst_count": len(overflow),
            "session_ids": [self._session_id(identity) for identity, *_rest in overflow],
            # THE MEMBERS' OWN TOKENS (review round 1, R8), which is what makes a
            # digest arbitrable at all. The digest itself has no single
            # completion to claim — ``completion_token`` is deliberately None, so
            # the desktop's claim step skips it — and it used to carry only
            # member IDS. Nothing then marked those members delivered: the real
            # feed's own reproduction showed all three overflow members still
            # claimable after the digest had been emitted, so any later individual
            # frame for one of them (from another feed instance, from the TUI, or
            # from a re-delivery) was free to raise a SECOND banner for a
            # completion this digest had already announced, and the per-burst cap
            # did not bound OS banners at all.
            #
            # The contract is the SAME one a single frame uses, one level down:
            # a member is claimed through ``sessions.notified``, atomically, at
            # the moment the digest is about to be delivered — never when the
            # frame is merely queued, which is the preclaim the review forbids and
            # which would burn a completion for a banner the client then
            # suppressed by its own focus rule. A member another surface already
            # won simply is not this digest's to announce; the count stays the
            # backend's statement of what happened, and its click still lands on
            # the catalogue, where all of them are listed.
            "member_tokens": [
                {"session_id": self._session_id(identity), "completion_token": token}
                for identity, token, _kind, _policy, _sequence in overflow
            ],
        }

    def _focus_policy_for(
        self,
        session_id: str,
        presence: DesktopPresence,
        route: Mapping[str, Any] | None = None,
    ) -> str | None:
        """``focus_policy`` for this completion, or ``None`` for "raise nothing".

        WHY THIS IS DERIVED AND NOT COPIED. ``focus_policy`` is a ROUTING field,
        not content. The per-session frame hard-codes ``when_unfocused``, and
        the desktop suppresses exactly that value while any window is focused —
        so shipping the bridge's payload verbatim meant the commonest state of
        all (user in the app on session A while B finishes) announced nothing,
        on any surface, at all: rung 2 had already silenced the runtime and the
        TUI. That is the operator's original symptom, made permanent by the
        presence mechanism that was supposed to fix it.

        So: a completion for a session the app is NOT displaying is ``always`` —
        the window's focus says nothing about whether the user wants to hear
        that a DIFFERENT conversation finished. A completion for the session the
        app IS attendedly displaying is rung 1: the card is in band on its own
        stream, no banner is raised, and ``None`` says so.

        READ UNCACHED, deliberately (review round 1, R1's presence half; QA round
        1's ``presence-unfocused``/``presence-hidden`` rows). This decision is
        TERMINAL — a suppressed completion is not re-decided later, the frame is
        simply never published — so it must not be made on up to
        ``PRESENCE_CACHE_TTL_S`` of focus the user has already left. Reading the
        cache here suppressed a completion that landed just after the user switched
        away from the window, and the runtime's own rung 4 defers whenever a desktop is
        reachable, so no surface raised it at all.

        THE READ IS THE CALLER'S, and it arrives as ``presence`` (review round
        2, R14). It used to be taken here, which made it one uncached read per
        CANDIDATE; the ticks that decide more than one banner therefore paid
        N filesystem reads where one serves the set. The terminal-decision
        argument is untouched by the move: the caller still reads on the tick
        that decides, so the answer is never the cache's.
        """
        # ``DesktopPresence.attending`` is shared with the mobile push worker's
        # presence gate, so the phone suppresses exactly what this suppresses.
        if presence.attending(session_id):
            return None
        # ADR 0009 §2 footnote 1: a MOBILE-origin completion or error raises no
        # desktop banner while the phone would be told (``phone_would_emit``,
        # the predicate the push worker asks, never a re-derivation). The row
        # still lands unread in the sidebar, inbox and badge. When the phone
        # would not emit, the desktop banners as before, so the item is never
        # silent on every surface. A registry read, so the caller runs this off
        # the event loop.
        if route is not None:
            from local_operator.notifications.routing import desktop_defers_to_phone

            if desktop_defers_to_phone(route, self.root):
                return None
        return "always"

    # -- catalogue ---------------------------------------------------------

    async def _maybe_emit_catalogue(
        self, *, prefetched: Any = _UNSET, allow_probe: bool = True
    ) -> None:
        """The catalogue invalidation: the row SET moved, or a row's ORDER KEY did.

        TWO CAUSES, ONE COUNTER (finding 8). The membership token says the row
        set moved (one readdir, one second). The second cause is what the token
        cannot express at all: a row whose derived ORDER KEY
        (``catalog.order_key_of``) changed needs a LIST read to change PLACE —
        which SECTION it is filed in, or its slot inside one — and with "Previous
        chats" collapsed by default the user sees nothing at all until one
        happens, while a client only re-runs its refetch effect on a revision it
        has never seen. So the value published is a monotone counter, bumped once
        per invalidation whatever caused it, and the ``open`` snapshot reports that
        same counter.

        AT MOST ONE FRAME PER TICK: a burst of simultaneous transitions — a
        fleet starting, a batch finishing — costs one refetch, not N. The flag
        stays up and the next tick carries it, i.e. ~100 ms later.
        """
        if prefetched is not _PROBE_FAILED:
            if prefetched is _UNSET:
                if allow_probe:
                    now = time.monotonic()
                    if now - self._catalogue_probed_at >= CATALOGUE_PROBE_INTERVAL_S:
                        self._catalogue_probed_at = now
                        token, names = await run_background(self._executors, self._catalogue_probe)
                        if token != self._catalogue_token:
                            self._catalogue_token = token
                            self._catalogue_names = names
                            self._catalogue_invalidated = True
            else:
                token, names = prefetched
                if token != self._catalogue_token:
                    self._catalogue_token = token
                    self._catalogue_names = names
                    self._catalogue_invalidated = True
        if not self._catalogue_invalidated:
            return
        if self._catalogue_emitted_tick == self._tick_index:
            return
        self._catalogue_invalidated = False
        self._catalogue_emitted_tick = self._tick_index
        self._catalogue_revision += 1
        self._publish("catalogue", {"revision": self._catalogue_revision})

    def _catalogue_probe(self) -> tuple[int, tuple[str, ...]]:
        """A cheap invalidation token for the sidebar's ROW SET.

        The sessions directory's own ``(inode, mtime_ns)`` moves when a session
        is created or removed, and the NAME SET catches a create/delete that a
        same-nanosecond mtime would hide. Both come from one ``readdir``, with
        no per-directory stat: walking the store to notice that a transcript
        grew would be the per-row scan the 5 s ``sessions.list`` poll was
        retired for, and it would grow with the store exactly as that one did.

        What this therefore does NOT do, stated because it is a real limit: an
        in-place append to an existing transcript (a preview or a title that
        changed under a stable row set) does not move either term. The sidebar's
        30 s safety poll and its refetch on window focus are what cover that,
        and the row content a waiting user actually needs — the unseen mark —
        rides its own ``attention`` frame, which is not gated on this at all.

        ONE TERM IS NOT ABOUT THE ROW SET AT ALL, and it is here because the
        desktop plane's refetch on this token is the only mechanism that can
        deliver a PIN change made on another surface: the pin index is shared
        with the TUI, and its file is therefore read by this probe too. See the
        key below.

        WHAT IT COSTS ONCE RUNNING, after the skip below: the readdir, the
        sort and a tuple compare; the join, the digest input and the user-cache
        work run only when the name set actually moved (measured interleaved
        warm on a 15,441-name store: base 12.4-14.3 ms -> 9.6-9.8 ms per probe,
        of which ~8 ms is the readdir itself — the change detector that has to
        stay). The COLD first probe additionally reads one marker per
        directory — ~6-8 s on that store — which is a price paid once per
        backend process, not once per connection or per probe. The obvious
        cheat, an ``os.stat`` that skips the read when the marker is absent,
        measured SLOWER warm (835 ms vs 610 ms over 2,500 directories: 84% of
        directories carry a marker, and for those the stat is pure added cost)
        and is deliberately not used.
        """
        scan_started_ns = time.time_ns()
        now_mono = time.monotonic()
        try:
            sessions_st: os.stat_result | None = self.sessions_dir.stat()
        except OSError:
            sessions_st = None
        sessions_fp = (
            (sessions_st.st_ino, sessions_st.st_size, sessions_st.st_mtime_ns)
            if sessions_st is not None
            else None
        )
        pins_fp = _fingerprint(self.pins_path)
        epoch_fp = _fingerprint(session_list_epoch_path(Path(self.sessions_dir).parent))
        fast_key = (sessions_fp, pins_fp, epoch_fp)
        cached_fast = self._catalogue_fast_state
        if (
            cached_fast is not None
            and cached_fast[0] == fast_key
            and (now_mono - cached_fast[1]) < _PROBE_DIR_RECHECK_S
        ):
            return cached_fast[2], cached_fast[3]

        try:
            # ``os.listdir`` over ``os.scandir``: this probe never needs a
            # ``DirEntry`` — it only ever keeps the name — and the bare string
            # list skips one wrapper object per directory (measured 8.1 ms
            # against 9.7 ms over 15,442 entries here, with the readdir itself
            # the floor both variants share).
            names = os.listdir(self.sessions_dir)
        except OSError:
            names = []
        names.sort()
        # THE JOIN, THE DIGEST INPUT AND THE CACHE WORK ARE SKIPPED WHEN THE SET
        # DID NOT MOVE, which is the steady state of a 1 Hz probe: a quiet store
        # then pays the readdir, the sort and one tuple compare instead of
        # re-joining ~200 KB of names, handing it to crc32 and rebuilding the
        # whole ``_user_cache`` map — measured interleaved warm on a
        # 15,441-name store: base 12.4-14.3 ms -> 9.6-9.8 ms per probe. The
        # tuple compared is the same list the token would be built from, so an
        # unchanged tuple cannot change the token's name term, and the cached
        # join is byte-identical to what the join would return for it.
        names_tuple = tuple(names)
        # Both halves ride in ONE attribute (see ``_probe_state``), read whole:
        # an overlapping probe must never pair this call's set with another
        # call's join.
        cached = self._probe_state
        if cached is not None and cached[0] == names_tuple:
            joined = cached[1]
        else:
            # PRIME THE USER-SESSION CACHE HERE, in the worker thread the caller
            # already put this on, and only for names it has never judged. The
            # marker read is the per-directory cost ``_snapshot`` calls affordable
            # once per connection; the status channel asks the same question per
            # record and per wake-index id EVERY second, so this is what turns that
            # from a per-session-per-second read into one read per NEW directory.
            #
            # REBUILT, not appended to: what this cache may hold is bounded by the
            # store AS IT IS, so a backend that stays up for weeks does not accumulate
            # one entry per directory the machine has ever created. The cost is a dict
            # rebuild per probe whose name set moved, and a name that leaves the
            # store simply costs one marker read if it ever comes back.
            joined = ",".join(names)
            previous = self._user_cache
            self._user_cache = {name: previous[name] for name in names if name in previous}
            missing = [name for name in names if name not in self._user_cache]
            if missing:
                seeded = self._seed_user_cache_from_origin_cache(missing)
                if seeded:
                    self._user_cache.update(seeded)
                for name in missing:
                    if name not in self._user_cache:
                        self._user_cache[name] = self._is_user_session(name)
            self._probe_state = (names_tuple, joined)
        # A STABLE digest, not `hash()`: the token is opaque to the client but it
        # is compared across reconnects, and Python's string hashing is salted
        # per process — so a `hash()` here would report a change to every client
        # that reconnects to a restarted backend, for no reason at all.
        key = (
            joined
            + "|"
            + repr(sessions_fp)
            # THE CROSS-SURFACE PIN STORE, and this term is a CORRECTNESS
            # requirement rather than an optimisation. The pins file is shared by
            # two front ends, so a pin made in the TUI has to reach the desktop
            # app with no manual refresh — and this token is the only thing that
            # can tell the feed to publish the `catalogue` frame the app's
            # sidebar already refetches on. Without it the pins move under a
            # token that did not change, the doorbell never rings, and the app
            # falls back to its 30 s safety poll: bounded, but not the "I just
            # pinned this in my terminal" feel this exists for.
            #
            # Cost: ONE extra `os.stat` per probe, and the probe runs once a
            # second (CATALOGUE_PROBE_INTERVAL_S), not once a tick. The store
            # writes by `os.replace`, so a pin (or unpin) always moves the
            # fingerprint and always publishes exactly one frame.
            + "|"
            + repr(pins_fp)
            # THE CROSS-PROCESS LIST DOORBELL: ``write_session_title``,
            # ``write_session_attachment`` (team/agent) and first ``created_at``
            # publish all restore session dir mtimes and leave ``sessions/``
            # name set and mtime alone, so they touch
            # ``<root>/run/session_list_epoch`` atomically. Living outside
            # ``sessions/`` it cannot perturb the name/mtime terms above; one
            # extra ``os.stat`` per 1 s probe catches cold and live list changes
            # from other processes without walking the store.
            + "|"
            + repr(epoch_fp)
        )
        token = zlib.crc32(key.encode()) & 0x7FFFFFFF
        if sessions_st is None or _dir_is_quiet(sessions_st, scan_started_ns):
            self._catalogue_fast_state = (fast_key, now_mono, token, names_tuple)
        else:
            self._catalogue_fast_state = None
        return token, names_tuple

    def _seed_user_cache_from_origin_cache(self, missing: list[str]) -> dict[str, bool]:
        """Seed ``_user_cache`` from ``cache/origin-verdicts.json`` without opening ``origin.json``.

        Only directories absent from the origin cache or whose ``origin.json``
        stat key (or directory inode) moved fall through to
        :meth:`_is_user_session`. Strictly read-only: creates nothing when the
        cache file is absent.
        """
        from local_operator import resume

        entries, _ = resume._load_origin_cache(resume.origin_cache_path(self.root))
        if not entries:
            return {}
        if not any(name in entries for name in missing):
            return {}
        dir_inos: dict[str, int] = {}
        try:
            with os.scandir(self.sessions_dir) as scan:
                for entry in scan:
                    try:
                        dir_inos[entry.name] = entry.inode()
                    except OSError:
                        pass
        except OSError:
            dir_inos = {}
        sessions_root = os.fspath(self.sessions_dir)
        origin_name = resume.ORIGIN_NAME
        resolved: dict[str, bool] = {}
        for name in missing:
            cached_entry = entries.get(name)
            if not isinstance(cached_entry, dict):
                continue
            origin = cached_entry.get("origin")
            if not isinstance(origin, str):
                continue
            cached_ino = cached_entry.get("ino")
            dir_ino = dir_inos.get(name)
            if cached_ino is not None and dir_ino is not None and cached_ino != dir_ino:
                continue
            key = cached_entry.get("key")
            if isinstance(key, list) and len(key) == 2:
                try:
                    marker_stat = os.stat(os.path.join(sessions_root, name, origin_name))
                except OSError:
                    continue
                if [marker_stat.st_mtime, marker_stat.st_size] != key:
                    continue
            elif cached_ino is None or dir_ino is None:
                continue
            resolved[name] = resume.is_user_session_origin(origin)
        return resolved

    # -- authoring (profiles and teams) --------------------------------------

    async def _maybe_emit_authoring(self, *, prefetched: Any = _UNSET) -> None:
        """The authoring invalidation: a profile or a team was authored, or removed.

        THE THIRD COPY OF THE ``catalogue`` SHAPE, deliberately rather than a
        shared abstraction: the two channels differ in their probe (a readdir
        against a readdir plus an O(rows) content projection), in what a changed
        row means, and in nothing else — and the shape they do share is four
        lines of counter arithmetic whose only invariant is "monotone, at most
        one per tick". A helper taking a probe callable would hide the one thing
        a reader has to see here: WHICH probe can move without a write, and why.

        THE FRAME CARRIES ONLY THE REVISION. A burst collapses to at most one
        frame per tick, so a per-name diff — "these three profiles appeared" — is
        not expressible: the frame says "your profile and team lists are stale",
        and the lists the client already knows how to fetch are the answer. A
        second read per frame to build a diff would put back exactly the cost
        this channel removed.

        Uses :meth:`_non_urgent_probe_interval_s` (1 s when focused or claims
        unreported; relaxed when all desktop presence claims are unfocused).
        """
        if prefetched is not _PROBE_FAILED:
            if prefetched is _UNSET:
                now = time.monotonic()
                if now - self._authoring_probed_at >= self._non_urgent_probe_interval_s():
                    self._authoring_probed_at = now
                    token = await run_background(self._executors, self._authoring_probe)
                    if token != self._authoring_token:
                        self._authoring_token = token
                        self._authoring_invalidated = True
            else:
                token = prefetched
                if token != self._authoring_token:
                    self._authoring_token = token
                    self._authoring_invalidated = True
        if not self._authoring_invalidated:
            return
        if self._authoring_emitted_tick == self._tick_index:
            return
        self._authoring_invalidated = False
        self._authoring_emitted_tick = self._tick_index
        self._authoring_revision += 1
        self._publish("authoring", {"revision": self._authoring_revision})

    def publish_settings_intent(
        self, session_id: str, kind: str, intent: dict[str, Any] | None
    ) -> None:
        """Announce one settings-intent slot change (``settings_intent`` frame).

        Pushed by the background applier (``server/utils/settings_intents.py``)
        rather than polled: the applier is the only writer of the intent file, so
        it knows the exact moment a slot moves and no tick has to diff it.

        LIVE-ONLY, like ``notification``: there is no replay of missed frames.
        ``GET /v1/desktop/settings-intents`` is the baseline every client reads
        at boot and on every feed reconnect, so a missed frame costs staleness
        until the next reconnect, never a wrong final state. ``intent: null``
        means the slot was pruned (applied and aged out, superseded, dismissed).

        On the MACHINE-WIDE feed, not a session stream, so every window and every
        sidebar row sees an apply land without holding a bridge to that session —
        the whole point is that the user has already moved on to another
        conversation.
        """
        self._publish(
            "settings_intent",
            # The session rides the envelope's top-level ``session_id`` like
            # every other per-session feed frame; the payload is only the slot.
            {"kind": kind, "intent": intent},
            session_id=session_id,
        )

    def publish_answer_intent(self, session_id: str, intent: dict[str, Any]) -> None:
        """Announce one durable answer intent reaching a terminal state.

        Pushed by the background applier (``server/utils/answer_intents.py``)
        when an answer accepted with 202 has been APPLIED or has terminally
        FAILED, so a UI that already painted the answer as sent can reconcile
        without polling. LIVE-ONLY, like ``settings_intent``: the missed-frame
        baseline is ``GET /v1/desktop/answer-intents``. ``intent`` is already
        the public (body-less) projection — it never carries an answer body,
        which may hold secret values or image bytes.
        """
        self._publish("answer_intent", {"intent": intent}, session_id=session_id)

    def publish_team_bridge_authorize(self, payload: dict[str, Any]) -> None:
        """Announce a batch approvals confirmation (``team_bridge_authorize``).

        WHY (PR #4099 security round 2, S-6): any bearer holder can call
        ``…/requests/decide/authorize``, so the daemon publishes, on the
        MACHINE-WIDE feed every desktop window holds, what each confirmation is
        for — ``{authorize_id, client_ref, state, items}`` with the senders and
        excerpts it resolved from the local asks — whoever started it. The
        desktop renders it and labels a ``client_ref`` it did not generate as
        "not started by you".

        NO CALLER PUBLISHES IT SINCE decision a-856f. That route is now a
        non-prompting compatibility shim, and a lone ``signed`` frame renders
        nothing in the shipped desktop (its model only closes a notice that a
        ``prompting`` frame opened), so publishing one would claim a detection
        signal that does not exist (PR #4208 security round 1, S-2). The method
        and frame type stay so an older desktop's subscription keeps its shape;
        a decide-side frame would be a new, rendered contract. LIVE-ONLY, like ``settings_intent``:
        a missed frame has nothing to replay into. The payload never carries a
        message body, a screening rationale or a body hash.
        """
        self._publish("team_bridge_authorize", dict(payload))

    def publish_team_bridge_crossing(self, event_types: list[str] | tuple[str, ...]) -> None:
        """Announce live Team Bridge Crossing refresh hints on the SSE feed.

        Emits one LIVE-ONLY frame per allowed Crossing event type using the
        canonical event name directly as ``frame_type``
        (``"crossing_request_changed"`` / ``"crossing_approval_changed"``),
        carrying ONLY a monotone revision (never bodies, emails, or PII) so
        Electron main and renderer listeners refresh sidebar badges, the
        Approvals panel, and Dock/Tray attention live.
        """

        allowed = {"crossing_request_changed", "crossing_approval_changed"}
        events = sorted({str(item) for item in event_types if str(item) in allowed})
        if not events:
            return
        for event_type in events:
            self._crossing_revision += 1
            self._publish(event_type, {"revision": self._crossing_revision})

    def publish_profile_proposals_changed(self) -> None:
        """Announce that profile proposals changed (machine-wide, live-only).

        ``GET /v1/desktop/profile-proposals`` is the baseline; missed frames
        cost staleness until the next reconnect/tick, never wrong final state.
        No ``session_id`` on the envelope: proposals belong to the account.
        """
        self._publish("profile_proposals", {"changed": True})

    def _crossing_hint_snapshot(self) -> tuple[tuple[int, int, int] | None, list[str]]:
        try:
            st = os.stat(self._crossing_hint_path)
        except OSError:
            return None, []
        token = (st.st_ino, st.st_size, st.st_mtime_ns)
        if token == self._crossing_hint_token:
            return token, []
        try:
            raw = json.loads(self._crossing_hint_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return token, []
        events = raw.get("events") if isinstance(raw, dict) else None
        if not isinstance(events, list):
            return token, []
        return token, [str(e) for e in events if isinstance(e, str)]

    def _avatar_probe(self) -> dict[str, str | None]:
        """``{agent_id: avatar sha256 | None}`` from the shared, stat-memoised index.

        A probe of ``agent.yml`` rather than a subscription to the in-process
        ``agent_avatar.subscribe`` hook, because the CLI (``lop agents picture``)
        and an agent's bash call write from ANOTHER process, which no in-process
        hook can hear -- the contract's "consumers reconcile on agent.yml". One
        mechanism therefore covers both origins. ``agent_index`` re-parses only
        when an ``agent.yml`` stat moved, so a quiet store costs a readdir and a
        stat per agent per second, the authoring probe's own cost class.
        """
        from local_operator.agent_avatar import agent_index

        return {
            identity.agent_id: identity.avatar_sha256
            for identity in agent_index(self.root).values()
        }

    async def _maybe_emit_avatar_changes(self, *, prefetched: Any = _UNSET) -> None:
        """Publish ``agent.avatar.changed {agent_id, sha256|null}`` per changed agent.

        One frame per agent whose sha moved (set, replaced or removed) -- unlike
        ``authoring``'s bare revision, the payload names the agent so a client
        swaps exactly one ``<img>`` URL and refetches nothing else. A deleted
        agent is not announced: its rows disappear through the catalogue channel.
        """
        if prefetched is _PROBE_FAILED:
            return
        if prefetched is _UNSET:
            now = time.monotonic()
            if now - self._avatar_probed_at < self._non_urgent_probe_interval_s():
                return
            self._avatar_probed_at = now
            shas = await run_background(self._executors, self._avatar_probe)
        else:
            shas = prefetched
        previous = self._avatar_shas
        self._avatar_shas = shas
        if previous is None:
            return
        for agent_id, sha in sorted(shas.items()):
            if agent_id in previous and previous[agent_id] == sha:
                continue
            if agent_id not in previous and sha is None:
                continue
            self._publish("agent.avatar.changed", {"agent_id": agent_id, "sha256": sha})

    async def _maybe_emit_code_requests(self, *, prefetched: Any = _UNSET) -> None:
        """The per-session code-request invalidation: a conversation's PR list moved.

        WHY A FRAME AT ALL, when the list is local and small. The list changes WITHOUT the
        client doing anything: a subagent opens a pull request in the background, a scan
        finishes after the pane's own read, the operator's terminal runs ``gh pr create``
        in the same session. Before this channel the rail's count and the pane's rows moved
        only on a focus, a remount or a 30 s safety poll, so the feature's most valuable
        moment — "the PR you asked for now exists" — arrived late on exactly the surface
        the operator was looking at.

        The frame carries ``{session_id, revision}``: the SESSION is what makes a targeted
        refetch possible instead of "invalidate everything". A burst is at most one frame
        per session per probe, and the once-per-tick guard applies to the channel as a
        whole, so a scan that writes several sessions at once costs one refetch each.

        Uses :meth:`_non_urgent_probe_interval_s`.
        """
        tokens: dict[str, tuple[int, int]] | None = None
        if prefetched is _PROBE_FAILED:
            tokens = None
        elif prefetched is _UNSET:
            now = time.monotonic()
            if now - self._code_requests_probed_at >= self._non_urgent_probe_interval_s():
                self._code_requests_probed_at = now
                tokens = await run_background(self._executors, self._code_requests_probe)
        else:
            tokens = prefetched
        if tokens is not None:
            for session_id, token in tokens.items():
                if self._code_requests_tokens.get(session_id) != token:
                    self._code_requests_invalidated.add(session_id)
                    # The frame carries the revision the ROUTE also reports for this
                    # session — the index's own ``updated_at`` in milliseconds — rather
                    # than a counter local to this process, so a client comparing the two
                    # is comparing one number in one currency. A counter here would mean
                    # the same field name carried two scales, which is exactly how two
                    # surfaces come to disagree about one value.
                    self._code_requests_revisions[session_id] = token[1]
            # A session whose index DISAPPEARED (rows removed, or the session deleted) is
            # an invalidation too — the client must drop the row it is drawing.
            for session_id in set(self._code_requests_tokens) - set(tokens):
                self._code_requests_invalidated.add(session_id)
            self._code_requests_tokens = tokens
        if not self._code_requests_invalidated:
            return
        for session_id in sorted(self._code_requests_invalidated):
            if self._code_requests_emitted.get(session_id) == self._tick_index:
                continue
            self._code_requests_emitted[session_id] = self._tick_index
            revision = self._code_requests_revisions.get(session_id, 0)
            self._publish(
                "code_requests",
                {"revision": revision},
                session_id=session_id,
            )
        self._code_requests_invalidated.clear()

    async def _maybe_emit_notifications(
        self,
        *,
        fingerprint: tuple[tuple[int, int, int] | None, ...] | None = None,
        prefetched_asks: Any = _UNSET,
    ) -> None:
        """The inbox invalidation: the item list or the open-ask set moved.

        TWO DOORBELLS, ONE FRAME (``docs/design/notifications-inbox.md`` §5.3).
        ``notifications.db`` (+ ``-wal``) is stat'd every 100 ms tick, so an
        item write reaches the client within one tick; the asks index directory
        rides the 1 s probe, because the badge also counts open asks and no
        other channel watches that directory. Either moving re-reads the counts
        (two indexed SQL reads and one index walk), and a frame is published
        when counts/revision changed OR the asks-index identity token moved.
        Same-count replacement is not deduplicated away.

        INVALIDATION ONLY: the payload carries the counts a badge draws and the
        ``revision`` (the store's ``high_water``) a list compares against, never
        items — the client refetches ``GET /v1/desktop/notifications``. At most
        one frame per tick, because this runs once per tick.
        """
        if fingerprint is None:
            fingerprint = await run_background(
                self._executors, _db_fingerprint, self.notifications.path
            )
        moved = fingerprint != self._notifications_fingerprint or self._notifications_pending
        # Ask identity/content can change without changing either count. Keep
        # its dirty bit through a failed read; clearing it would lose the only
        # invalidation for a same-cardinality replacement.
        asks_moved = getattr(self, "_asks_pending", False)
        if prefetched_asks is _PROBE_FAILED:
            pass
        elif prefetched_asks is _UNSET:
            now = time.monotonic()
            if now - self._asks_probed_at >= CATALOGUE_PROBE_INTERVAL_S:
                self._asks_probed_at = now
                token = await run_background(self._executors, self._asks_probe)
                if token != self._asks_token:
                    self._asks_token = token
                    self._asks_pending = asks_moved = True
                    moved = True
        else:
            token = prefetched_asks
            if token != self._asks_token:
                self._asks_token = token
                self._asks_pending = asks_moved = True
                moved = True
        # The badge pass publishes this so the BANNER leg can decide without a
        # second fingerprint: a quiet tick must stay stat-free and SQL-free,
        # and every write, claim and release moves this store's fingerprint.
        self._notifications_moved = moved
        if not moved:
            return
        state = await run_background(self._executors, self._notifications_state_or_none)
        if state is None:
            # A contended or damaged store is retried on the next tick rather
            # than dropped: the fingerprint is not advanced, and the tick
            # RETURNS instead of raising — a raise here would end the poll loop
            # and take every other frame family down with it (CD1).
            self._notifications_pending = True
            return
        self._notifications_pending = False
        self._notifications_fingerprint = fingerprint
        if state == self._notifications_seen and not asks_moved:
            return
        self._asks_pending = False
        self._notifications_seen = state
        revision, unread, low_unread, waiting, waiting_unread = state
        self._publish(
            "notifications",
            {
                "revision": revision,
                "unread_count": unread,
                "low_unread_count": low_unread,
                "waiting_count": waiting,
                "waiting_unread_count": waiting_unread,
            },
        )

    def _approval_snapshot(self) -> tuple[tuple[Any, ...], bool, float]:
        """The existing store's requested predicate, without presentation data.

        The body lives in ``network.approvals.approval_snapshot`` (pairing design v2
        §2.3) so the TUI's dock shares ONE fingerprint and ONE "which pairing is live"
        answer with this feed. The live ``pair_phone`` id rides the same read and is
        kept beside the 3-tuple this method has always returned.
        """
        from local_operator.network.approvals import approval_snapshot

        cached = None
        if self._approvals_pending is not None:
            cached = (
                self._approvals_token,
                self._approvals_pending,
                self._approvals_expiry,
                self._approvals_pair_request,
            )
        token, pending, expiry, pair_request = approval_snapshot(self.root, cached=cached)
        self._approvals_pair_request_seen = pair_request
        self._approvals_pairing_seen = self._open_pairing_id()
        return token, pending, expiry

    def _open_pairing_id(self) -> str | None:
        """The oldest open mesh pairing card (files only, no relay call), or ``None``.

        WHY IN THE FEED. A pairing parked for the inviter's person used to be visible
        only on the Mesh approvals tray's 15 s poll, so the badge could stay dark for
        most of a short window. Read on the existing 1 s approvals probe, it lights
        the badge at feed latency. A read failure is "no card", never a feed failure.
        """
        try:
            from local_operator.server.utils.desktop_mesh_pairings import (
                first_open_pairing_id,
            )

            return first_open_pairing_id(self.root)
        except Exception:  # noqa: BLE001 — optional: a card read never kills the feed
            return None

    async def _maybe_emit_approvals(self, *, prefetched: Any = _UNSET) -> None:
        # Optional authority reads and failures share the existing 1 s probe
        # budget. Quiet 100 ms ticks retain their existing nine-stat contract.
        if prefetched is _PROBE_FAILED:
            return
        if prefetched is _UNSET:
            now = time.monotonic()
            if now - self._approvals_probed_at < CATALOGUE_PROBE_INTERVAL_S:
                return
            self._approvals_probed_at = now
            try:
                token, pending, expiry = await run_background(
                    self._executors, self._approval_snapshot
                )
            except Exception:  # noqa: BLE001 — optional authority failure is unknown, not empty
                return
            pair_request = self._approvals_pair_request_seen
            pairing = self._approvals_pairing_seen
            crossing: tuple[tuple[int, int, int] | None, list[str]] | None = None
            has_crossing = False
        else:
            token, pending, expiry, pair_request, pairing, crossing = prefetched
            has_crossing = True
        # ``pair_request`` (design v2 §2.3): the one live phone pairing's approval id, so a
        # renderer can raise the pairing card on ANY route within one probe tick. Same
        # frame, same 1 s probe, no new poller; an old UI ignores the extra key.
        # ``pairing_id``: the same idea for a MESH pairing card; ``pending`` is OR'd with
        # it so the badge lights for an open pairing as for any other approval.
        if (
            pending != self._approvals_pending
            or pair_request != self._approvals_pair_request
            or pairing != self._approvals_pairing
        ):
            self._publish(
                "approvals",
                {
                    "pending": bool(pending) or pairing is not None,
                    "pair_request": pair_request,
                    "pairing_id": pairing,
                },
            )
        self._approvals_token = token
        self._approvals_pending = pending
        self._approvals_expiry = expiry
        self._approvals_pair_request = pair_request
        self._approvals_pairing = pairing
        # Piggyback Crossing refresh doorbell on the same 1 s approvals clock.
        if not has_crossing:
            try:
                crossing = await run_background(self._executors, self._crossing_hint_snapshot)
            except Exception:  # noqa: BLE001 — optional hint never fails the feed
                return
        if crossing is None:
            return
        crossing_token, crossing_events = crossing
        if not self._crossing_hint_primed:
            self._crossing_hint_primed = True
            self._crossing_hint_token = crossing_token
        elif crossing_token is not None and crossing_token != self._crossing_hint_token:
            self._crossing_hint_token = crossing_token
            if crossing_events:
                self.publish_team_bridge_crossing(crossing_events)

    def _notifications_state_or_none(self) -> tuple[int, int, int, int, int] | None:
        """The inbox counts, or ``None`` when the store cannot be read (CD1).

        AN OPTIONAL STORE MUST NOT KILL THE FEED. ``_take_baseline`` runs inside
        the poll loop, and an exception there fails ``baseline_ready`` for every
        subscriber: attention, completion, catalogue and status frames would all
        die because ``notifications.db`` is a damaged file. Measured: one garbage
        byte sequence in that store turned ``GET /v1/desktop/events`` into an
        empty 200 with ``DatabaseError: file is not a database`` in the log.

        ``None`` means UNKNOWN, not zero: the caller keeps the previous state and
        publishes nothing, so a badge never drops to 0 because a read failed. The
        warning is rate-limited because the condition repeats every tick until a
        writer quarantines the file (``NotificationStore._connect`` does).
        """
        try:
            return self._notifications_state()
        except (sqlite3.DatabaseError, sqlite3.OperationalError, OSError) as error:
            now = time.monotonic()
            if now - self._inbox_warned_at >= INBOX_WARNING_INTERVAL_S:
                self._inbox_warned_at = now
                logger.warning(
                    "desktop feed: notifications store could not be read (%s); "
                    "inbox state is unknown until a write repairs or replaces it",
                    error,
                )
            return None

    def _notifications_state(self) -> tuple[int, int, int, int, int]:
        """Total pending and unread pending asks stay distinct on the wire."""
        from local_operator.notifications.items import counts

        state = counts(self.root, self.notifications)
        return (
            state["high_water"],
            state["unread_count"],
            state["low_unread_count"],
            state["waiting_count"],
            state["waiting_unread_count"],
        )

    def _asks_probe(self) -> int:
        """One token over the asks index: a readdir plus one stat per entry.

        The index is one small file per session with anything to show, so the
        cost is O(sessions with asks), and nothing is READ unless the token
        moved (``_notifications_state`` then walks it once).
        """
        parts: list[str] = []
        try:
            with os.scandir(self.asks_dir) as entries:
                for entry in entries:
                    if not entry.name.endswith(".json") or entry.name.startswith("."):
                        continue
                    stat = entry.stat()
                    parts.append(f"{entry.name}:{stat.st_mtime_ns}:{stat.st_size}")
        except OSError:
            return 0
        return zlib.crc32("|".join(sorted(parts)).encode()) & 0x7FFFFFFF

    def _code_requests_probe(self) -> dict[str, tuple[int, int]]:
        """``{session_id: (fingerprint, revision)}`` for sessions with an index.

        The fingerprint is the row COUNT plus the file's ``(ino, size, mtime_ns)``: the
        count is what the client's badge shows, and the stat triple is what catches an edit
        in place — a rescan that rewrote the same rows with a new timestamp or an answer
        that changed without changing the count. One ``readdir`` plus one ``os.stat`` per
        session WITH rows (rare: most sessions never touch a pull request), and nothing at
        all when no session has any.

        A READER in the strong sense, like every other probe here: an absent directory is an
        empty mapping, an unreadable one is the same answer, and nothing on this path
        creates, repairs or touches anything.
        """
        out: dict[str, tuple[int, int]] = {}
        scan_started_ns = time.time_ns()
        now_mono = time.monotonic()
        try:
            dir_st = self.code_requests_dir.stat()
        except OSError:
            self._code_requests_dir_empty_stamp = None
            self._code_requests_dir_cache = None
            self._code_requests_revisions = {}
            self._code_requests_emitted = {}
            self._code_requests_counts = {}
            self._code_requests_token_cache = {}
            return out
        dir_stamp = (dir_st.st_ino, dir_st.st_size, dir_st.st_mtime_ns)
        if self._code_requests_dir_empty_stamp == dir_stamp:
            return out
        cached_dir = self._code_requests_dir_cache
        if (
            cached_dir is not None
            and cached_dir[0] == dir_stamp
            and (now_mono - cached_dir[1]) < _PROBE_DIR_RECHECK_S
        ):
            return dict(cached_dir[2])
        live_names: set[str] = set()
        token_cache = self._code_requests_token_cache
        try:
            with os.scandir(self.code_requests_dir) as entries:
                for entry in entries:
                    name = entry.name
                    if name.startswith(".") or not name.endswith(".json"):
                        continue
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    fingerprint = (st.st_ino, st.st_size, st.st_mtime_ns)
                    live_names.add(name)
                    session_id = name[: -len(".json")]
                    cached_tok = token_cache.get(name)
                    if cached_tok is not None and cached_tok[0] == fingerprint:
                        out[session_id] = (cached_tok[1], cached_tok[2])
                        continue
                    count, revision = self._code_requests_meta(name, fingerprint)
                    crc = zlib.crc32((repr(fingerprint) + "|" + str(count)).encode())
                    token_cache[name] = (fingerprint, crc, revision)
                    out[session_id] = (crc, revision)
        except OSError:
            return out
        self._code_requests_dir_empty_stamp = dir_stamp if not out else None
        if out and _dir_is_quiet(dir_st, scan_started_ns):
            self._code_requests_dir_cache = (dir_stamp, now_mono, dict(out))
        else:
            self._code_requests_dir_cache = None
        # The revision memories are pruned to the sessions that still HAVE an index, for
        # the catalogue probe's own reason: what they may hold is bounded by the store as
        # it is, not by every session the machine has ever run.
        live = set(out)
        self._code_requests_revisions = {
            key: value for key, value in self._code_requests_revisions.items() if key in live
        }
        self._code_requests_emitted = {
            key: value for key, value in self._code_requests_emitted.items() if key in live
        }
        if len(self._code_requests_counts) != len(live_names):
            self._code_requests_counts = {
                key: value for key, value in self._code_requests_counts.items() if key in live_names
            }
        if len(token_cache) != len(live_names):
            self._code_requests_token_cache = {
                key: value for key, value in token_cache.items() if key in live_names
            }
        return out

    def _code_requests_meta(self, name: str, fingerprint: Any) -> tuple[int, int]:
        """``(row count, revision)`` for one index file, read only when its stat moved.

        Reading every index every second would make this probe O(sessions) in file READS,
        which is exactly the cost the authoring probe's stat memory exists to avoid. The
        memory here is keyed by file NAME and holds the fingerprint it was read under: an
        unchanged file is never re-read, and an idle probe reads nothing at all. Both
        values come from the ONE read — the count rides in the token so a rewrite that
        changes what is listed still publishes, and the revision is the index's own
        ``updated_at`` in milliseconds, which is the value the ROUTE reports for the same
        session (one number, one currency, so a client can compare the two).
        """
        path = self.code_requests_dir / name
        cached = self._code_requests_counts.get(name)
        if cached is not None and cached[0] == fingerprint:
            return cached[1], cached[2]
        count = 0
        revision = 0
        try:
            raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw, dict):
                rows = raw.get("rows")
                count = len(rows) if isinstance(rows, list) else 0
                updated = raw.get("updated_at")
                if isinstance(updated, (int, float)) and not isinstance(updated, bool):
                    revision = int(float(updated) * 1000)
        except (OSError, ValueError):
            count, revision = 0, 0
        self._code_requests_counts[name] = (fingerprint, count, revision)
        return count, revision

    def _authoring_probe(self) -> int:
        """A cheap invalidation token for the PROFILES and TEAMS registries.

        THREE TERMS: the row NAME SET of each registry (one ``readdir`` each) and
        the CONTENT PROJECTION DIGEST of each row's metadata file. The file term is
        what the name set cannot express — an edit that changes what a row SAYS —
        and it is a projection over the AUTHORED lines rather than a digest over the
        bytes, because the ordinary per-turn persistence path rewrites
        ``agent.yml`` in place on every turn (see ``_AGENT_VOLATILE_KEYS``):
        digesting the bytes would fire this frame on every turn of every chat.

        WHY NO ``_fingerprint()`` OF THE TWO DIRECTORIES, which is the one place
        this probe departs from the signed-off design — recorded here rather than
        quietly omitted, because a reader will ask why the catalogue's token has a
        directory stat and this one does not. A ``teams/`` mtime is not merely a
        redundant term beside the name set: ``save_team`` publishes EVERY save
        through ``tempfile.mkdtemp`` plus two ``os.replace`` calls INSIDE
        ``teams/`` (``_swap_row_directory_locked``), so its ``mtime_ns`` moves on a
        save that changed nothing at all — measured HERE, at implementation time,
        as a no-op ``save_team`` moving ``teams/``'s ``mtime_ns`` — and the frame
        would then fire once per team save, which is the class of spurious
        refetch this channel exists to remove. ``agents/``'s stat is the same term
        (``save_agent`` also stages new rows through dot-prefixed temp directories
        inside ``agents/``), so it is left out for the reason the name set is the
        whole story for create and delete in BOTH registries: a row's directory
        cannot appear or vanish without its NAME moving, and the name set is the
        readdir we already pay for.

        WHAT IT CANNOT SEE, the honest limit, stated because the client's backstop
        is what covers it: the per-row term is guarded by a STAT comparison, so an
        in-place edit that leaves ``(ino, size, mtime_ns)`` unchanged — a
        coarse-resolution filesystem, a hand-edited file restored with its own
        timestamp — is missed. The catalogue probe carries the same class of miss
        (its own comment says so), and the desktop app's refetch on window focus
        and on mount is the backstop for both. A profile's ``system_prompt.md``
        (which is where the ``agent`` tool stores INSTRUCTIONS, not ``agent.yml``)
        is deliberately NOT a term: it is not what either list renders, and adding
        it would put a second file per profile on the probe.

        A READER IN THE STRONG SENSE, like every other probe here: an absent
        directory is an empty row set and an absent row file is a ``None`` term.
        Nothing on this path mkdirs, touches, or repairs anything — a feed that
        created ``agents/`` would be creating registry state, which is what
        ``tests/unit/server/test_desktop_feed.py`` pins for this probe too.
        """
        parts: list[str] = []
        cache: dict[Path, tuple[tuple[int, int, int] | None, int | None]] = {}
        for directory, filename, volatile in (
            (self.agents_dir, "agent.yml", _AGENT_VOLATILE_KEYS),
            (self.teams_dir, "team.yml", _TEAM_VOLATILE_KEYS),
        ):
            names = self._authoring_row_names(directory)
            parts.append(",".join(names))
            for name in names:
                path = directory / name / filename
                fingerprint = _fingerprint(path)
                previous = self._authoring_files.get(path)
                if previous is not None and previous[0] == fingerprint:
                    digest = previous[1]
                else:
                    digest = _authoring_digest(path, volatile)
                cache[path] = (fingerprint, digest)
                parts.append(f"{name}={digest}")
        # The stat memory is REBUILT from the rows this probe saw, never appended
        # to, for the catalogue's own reason: what it may hold is bounded by the
        # registry as it is, so a backend up for weeks does not accumulate one
        # entry per row the machine has ever had.
        self._authoring_files = cache
        return zlib.crc32("|".join(parts).encode()) & 0x7FFFFFFF

    @staticmethod
    def _authoring_row_names(directory: Path) -> tuple[str, ...]:
        """The row names directly under one registry directory, sorted — one readdir.

        DOT-PREFIXED ENTRIES ARE NOT ROWS, which is ``TeamRegistry._load``'s and
        ``AgentRegistry._scan_agents_metadata``'s own rule and load-bearing here
        rather than defensive: ``save_team`` stages and swaps through
        ``.<id>.<rand>`` and ``.<id>.backup.<rand>`` inside ``teams/``, and
        ``save_agent`` stages new rows through ``.<id>.<rand>`` inside ``agents/``,
        so counting them would make the probe report a moved token during a save
        that changed nothing or before a new row is complete. A team id is
        validated to ``[A-Za-z0-9._-]`` and an agent id is a uuid4, so no authored
        row can be hidden.
        """
        try:
            with os.scandir(directory) as entries:
                return tuple(
                    sorted(entry.name for entry in entries if not entry.name.startswith("."))
                )
        except OSError:
            # Absent, or unreadable: no rows, and no attempt to create it.
            return ()

    # -- the per-session status channel -------------------------------------

    def status_stamps(self) -> tuple[str, dict[str, int]]:
        """``(epoch, {session_id: revision})`` — what the list route stamps rows with.

        THE ONE NEW PUBLIC METHOD, and it exists because the list is a SECOND
        writer of the same fact: ``sessions.list`` ships ``status`` on every row,
        and a response computed before a frame this client has already applied
        would otherwise clobber it (the in-app marker effect fires a list on
        exactly the transition these frames speed up, so that race is the normal
        path, not a hypothetical). The epoch says which process produced the
        counter and the revision says how far it had got; the client keeps the
        frame's value when its epoch matches and its revision is higher.

        Returned as a COPY. The route holds it while ``rows()`` walks the store in
        a worker thread, and a later tick bumping a counter under it must not move
        a number that was already handed out as "the state when this list was
        computed".
        """
        return self.epoch, dict(self._status_revision)

    def invalidate_user_cache(self, session_id: str) -> None:
        """Evict one cached ``_is_user_session`` verdict after an origin migration."""
        self._user_cache.pop(session_id, None)

    def _user_session(self, session_id: str) -> bool:
        """``_is_user_session``, with the answer remembered per session.

        Both the 10 Hz delta and the 1 s probe ask this for every candidate, and
        the underlying read opens a file in the session directory — so both go
        through here, including ``_emit_delta``'s identity filter, which is the
        one place on the 10 Hz path that used to ask the uncached predicate
        directly (review round 1, MINOR 4). The two are interchangeable for a
        bare id (the predicate accepts either spelling). The cache is primed by
        ``_catalogue_probe`` in a worker thread; a miss here is therefore a
        directory created inside the last second (or a record for a session the
        catalogue's name set has not listed yet).
        """
        cached = self._user_cache.get(session_id)
        if cached is None:
            cached = self._is_user_session(session_id)
            self._user_cache[session_id] = cached
        # Only origin is immutable. A nested fork has the ordinary fork
        # origin (including in a primed origin cache), but is not a standalone
        # feed member until its marker moves. Recheck candidates, not every
        # directory on every catalogue probe, so promotion takes effect live.
        from local_operator.session.side_conversations import is_side

        return cached and not is_side(self.sessions_dir / session_id)

    def _row_for(self, session_id: str) -> SessionRow | None:
        """The row the LIST builds for one session, from this feed's own caches.

        A transcription of ``decorate_rows``' live-state mapping, field for
        field, because the two must agree about the row the pair is derived from
        — the parity test is what holds them together. What is NOT transcribed is
        the precedence itself: that comes from ``catalog.status_of``, which builds
        the same ``CatalogEntry`` the list builds.

        ``None`` for anything that is not a user session, which is the
        subagent/origin filter the rest of the feed already applies.

        ``mtime``/``name``/``created_at`` are left at their defaults: the status
        properties read none of them (they rank rows, which this does not do).
        """
        if not self._user_session(session_id):
            return None
        cached = self._records.get(session_id)
        live_state = ""
        pending: str | None = None
        leaving = ""
        kind = ""
        age: float | None = None
        # The two subagent counts are a hand transcription of
        # ``decorate_rows``' live mapping, exactly like ``live_state``/``leaving``
        # above and for the same reason: the pair this feed publishes on
        # ``session_status`` must be the pair the LIST derives for the same
        # on-disk state, and a row that is ``delegating`` in the list while the
        # feed's copy reads ``idle`` is precisely the divergence the parity test
        # exists to catch. ``None`` when there is no record — never ``0``, which
        # would be a count nobody reported (see ``SessionRow.delegating``).
        waiting_on = 0
        jobs_running: int | None = None
        subagents_running: int | None = None
        subagents_queued: int | None = None
        if cached is not None and cached[1] != "stale":
            # Match the list: a vanished pid is cold, not the live-but-silent
            # wedged diagnostic. This reader never performs the sweep itself.
            record, state = cached
            if state == "wedged":
                live_state = "wedged"
            elif record.busy:
                live_state = "busy"
            elif not record.detached:
                live_state = "attached"
            else:
                live_state = "idle"
            pending = (record.pending or None) if state == "live" else None
            kind = str(record.kind or "")
            leaving = str(record.leaving or "")
            waiting_on = getattr(record, "waiting_on", 0)
            jobs_running = getattr(record, "jobs_running", None)
            subagents_running = getattr(record, "subagents_running", None)
            subagents_queued = getattr(record, "subagents_queued", None)
            # The worker already classified this record. Do not repeat even
            # kill(pid, 0) here: this status loop runs on the event loop.
            age = registry.heartbeat_age_s(record, for_display=True)
        entry = self._wake_index.get(session_id) or {}
        schedules = entry.get("schedules") or () if isinstance(entry, dict) else ()
        # The monitors PAIR, read from this feed's own index cache — the
        # ``decorate_rows`` transcription this method promises extends to it,
        # and the ORDER KEY an arm or a park moves is derived from these fields,
        # so the frame this feed publishes and the list the client refetches
        # agree about the row's band.
        monitor_entry = self._monitor_index.get(session_id) or {}
        monitors = (monitor_entry.get("monitors") or ()) if isinstance(monitor_entry, dict) else ()
        return SessionRow(
            session_id,
            0.0,
            "",
            live_state=live_state,
            pending=pending,
            leaving=leaving,
            waiting_on=waiting_on,
            jobs_running=jobs_running,
            subagents_running=subagents_running,
            subagents_queued=subagents_queued,
            wakes=len(scheduled_wake_rows(schedules)),
            wakes_dormant=bool(
                isinstance(entry, dict) and (entry.get("stopped_at") or entry.get("held_at"))
            ),
            monitors=len(monitors),
            monitors_dormant=bool(
                isinstance(monitor_entry, dict) and monitor_entry.get("stopped_at")
            ),
            kind=kind,
            heartbeat_age_s=age,
        )

    def _reread_moved_records(self) -> tuple[list[str], bool]:
        """Return changed status ids and whether the directory needs a probe.

        The cache tracks one representative per session. If it vanishes,
        changes session, or no longer has a fresh beat, another record may
        take its place. Publishing "recent" or "wedged" from just the former
        winner would contradict the list. Leave that decision to the batched
        scan, which also checks process identity for quiet records. An ordinary
        heartbeat still costs only a stat per cached path and a read of the
        changed file, without an extra process sample or directory walk.

        FINGERPRINT BEFORE READ is the safe order: a write landing in between
        leaves a stale cached fingerprint, and the next tick re-reads. The
        reverse order would cache a value the file had already moved past.
        """
        moved: list[str] = []
        saw_file_move = needs_probe = False
        for session_id in list(self._records):
            path = self._record_paths.get(session_id)
            if path is None:
                continue
            fingerprint = _fingerprint(path)
            if fingerprint == self._record_fingerprints.get(session_id):
                continue
            saw_file_move = True
            if fingerprint is None:
                needs_probe = True
                continue
            try:
                record = SessionRecord.from_json(
                    registry.read_record_payload(path, for_display=True)
                )
            except (OSError, ValueError, TypeError):
                logger.debug("desktop feed could not read record %s", path, exc_info=True)
                needs_probe = True
                continue
            prev_pair = self._records.get(session_id)
            if (
                record.session_id != session_id
                or prev_pair is None
                or record.pid != prev_pair[0].pid
            ):
                needs_probe = True
                continue
            # A corrupt or far-future beat can look freshly written after
            # clamping. Let the bounded scan check identity and competitors
            # before replacing a cached verdict or announcing new activity.
            verdict = registry.classify(record, check_zombie=False, for_display=True)
            if verdict.state != "live":
                needs_probe = True
                continue
            self._records[session_id] = (record, verdict.state)
            self._record_fingerprints[session_id] = fingerprint
            if _record_status_identity(prev_pair[0], prev_pair[1]) == _record_status_identity(
                record, verdict.state
            ):
                # Heartbeat-only timestamp touch: keep the fresh record cached
                # without triggering downstream _publish_status_changes churn.
                continue
            moved.append(session_id)
        # Directory motion without a changed cached path includes the first
        # publication from a new owner. Heartbeat-only rewrites do not.
        return moved, needs_probe or not saw_file_move

    async def _maybe_probe_status(self, *, prefetched: Any = _UNSET) -> None:
        """The one-second gate in front of :meth:`_probe_status`."""
        if prefetched is _PROBE_FAILED:
            return
        if prefetched is _UNSET:
            now = time.monotonic()
            if now - self._status_probed_at < STATUS_PROBE_INTERVAL_S:
                return
            await self._probe_status()
            return
        await self._probe_status(prefetched=prefetched)

    def _display_records(
        self,
    ) -> tuple[
        dict[str, tuple[Any, str]],
        dict[str, Path],
        dict[str, tuple[int, int, int] | None],
    ]:
        """Bind each displayed owner to its own doorbell on connect and rescan."""
        records: dict[str, tuple[Any, str]] = {}
        paths: dict[str, Path] = {}
        fingerprints: dict[str, tuple[int, int, int] | None] = {}
        if self._registry_dir.is_dir():
            scanned = registry.scan(self.root, check_zombie=None, reap=False, for_display=True)
            for record, state in registry.display_records(scanned):
                session_id = record.session_id
                path = self._registry_dir / f"{record.pid}.json"
                records[session_id] = (record, state)
                paths[session_id] = path
                fingerprints[session_id] = _fingerprint(path)
        return records, paths, fingerprints

    def _scan_registry_off_loop(
        self,
    ) -> tuple[
        dict[str, tuple[Any, str]],
        dict[str, Path],
        dict[str, tuple[int, int, int] | None],
        dict[str, tuple[int, int] | None],
    ]:
        """Run ``is_dir()``, ``registry.scan``, and per-record stats in one worker hop.

        Also stats ``title.json`` for the live record ids ONLY (never a walk of
        ``sessions/``): the loop side compares and commits the returned stamps.
        """
        records, paths, fingerprints = self._display_records()
        title_stamps: dict[str, tuple[int, int] | None] = {}
        for session_id in records:
            try:
                info = os.stat(self.sessions_dir / session_id / "title.json")
            except OSError:
                title_stamps[session_id] = None
            else:
                title_stamps[session_id] = (info.st_mtime_ns, info.st_size)
        return records, paths, fingerprints, title_stamps

    def invalidate_catalogue(self) -> None:
        """Mark the sidebar catalogue stale so the next tick emits one invalidation.

        Coalesced with every other cause by ``_maybe_emit_catalogue``'s
        once-per-tick guard; used by writers (e.g. a manual rename) that may
        not touch a live ``run/mobile`` record's status pair.
        """
        self._catalogue_invalidated = True

    def _probe_status_bundle(
        self,
    ) -> tuple[
        dict[str, tuple[Any, str]],
        dict[str, Path],
        dict[str, tuple[int, int, int] | None],
        dict[str, tuple[int, int] | None],
        dict[str, dict[str, Any]],
        dict[str, dict[str, Any]],
        str | None,
    ]:
        """Run all authoritative status-probe reads in ONE worker hop."""
        records, paths, fingerprints, title_stamps = self._scan_registry_off_loop()
        # ``DesktopFeed`` treats ``_wake_index`` and ``_monitor_index`` strictly
        # read-only (only ``.get()`` lookups and key iteration); ``clone=False``
        # eliminates 1 Hz ``clone_json`` deep-copy GC pressure on cache hits.
        wake_index = read_index(self.root, clone=False)
        monitor_index = read_monitor_index(self.root, clone=False)
        has_candidates = bool(
            records
            or wake_index
            or monitor_index
            or self._records
            or self._wake_index
            or self._monitor_index
        )
        batch_locale = catalog._label_locale() if has_candidates else None
        return records, paths, fingerprints, title_stamps, wake_index, monitor_index, batch_locale

    async def _probe_status(self, *, prefetched: Any = _UNSET) -> None:
        """The authoritative status read: the transitions no write announces.

        ``registry.scan(..., reap=False)`` is the very call ``decorate_rows``
        makes — same read, same classify, ``check_zombie=None`` so the verdicts
        behind every frame are the ones the list shows — minus the sweep, because
        a 1 Hz reaper on the feed's own poller would unlink other processes'
        evidence. The wake index is outside ``run/mobile`` entirely (that is why
        it needs this clock at all), and ``live -> wedged`` is an AGE crossing
        with no file write anywhere.

        The candidate set is a UNION of six populations rather than a diff:
        every record the scan returned, every record that VANISHED since the last
        probe (an exit whose directory move the doorbell happened to miss), every
        session the wake index names — a wake can be armed for a session with no
        record at all, which is the cold-row case the sidebar shows — every
        session that LEFT the wake index since the last probe, and the monitor
        index's two, read on the same clock for the same reason (its entry also
        rides the row's ORDER KEY, so an arm or a park must publish even where
        the wake pair does not move).

        THAT LAST TERM IS NOT OPTIONAL, and it is the one place this differs from
        the obvious reading of "every session in the wake index": a session whose
        wake is DISARMED (fired, or stopped) is no longer in the index, so a
        candidate set built from the current index can only ever announce
        ``scheduled``/``dormant`` and never the way back — which would leave the
        row showing a wake that is not coming until the client's 30 s poll. The
        previous index is already in memory, so the term is a set difference and
        costs no I/O.

        Runs in one worker hop (or consumes the batched periodic probe result).
        The clock is stamped HERE rather than by the caller so the doorbell's
        unattributed-move fallback consumes the same one-second slot: an early
        probe is a probe.

        A MACHINE THAT HAS NEVER RUN A SESSION KEEPS IT THAT WAY (review round
        1, MAJOR 1 / QA Q2). ``registry.scan`` resolves without creating and
        answers ``[]`` when the directory is absent, so this reader cannot create
        ``run/mobile`` 0700 by any route; the ``is_dir`` guard below is therefore
        defence in depth (and the arm that keeps the two reads
        symmetric). On a machine with no runtime there is nothing in it to read.
        The wake index is read either way: it lives OUTSIDE ``run/mobile``, and a
        wake armed for a session with no record at all is exactly the cold-row
        case this clock exists for.
        """
        if prefetched is _UNSET:
            self._status_probed_at = time.monotonic()
            (
                records,
                paths,
                fingerprints,
                title_stamps,
                wake_index,
                monitor_index,
                batch_locale,
            ) = await run_background(self._executors, self._probe_status_bundle)
        else:
            (
                records,
                paths,
                fingerprints,
                title_stamps,
                wake_index,
                monitor_index,
                batch_locale,
            ) = prefetched
        vanished = [session_id for session_id in self._records if session_id not in records]
        disarmed = [session_id for session_id in self._wake_index if session_id not in wake_index]
        disarmed_monitors = [
            session_id for session_id in self._monitor_index if session_id not in monitor_index
        ]
        self._records = records
        self._record_paths = paths
        self._record_fingerprints = fingerprints
        self._wake_index = wake_index
        self._monitor_index = monitor_index
        candidates = [
            *records,
            *vanished,
            *wake_index,
            *disarmed,
            *monitor_index,
            *disarmed_monitors,
        ]
        if candidates:
            await self._publish_status_changes(candidates, batch_locale=batch_locale)
        # COMMIT LAST, stamps and flag together. Only the very FIRST pass is a
        # pure baseline (no connect/restart stampede). Once primed, a title
        # stamp change on a known id — OR a newly appearing live id that
        # already carries a title (e.g. an external rename + record publish
        # between probes) — invalidates. A new id with ``stamp is None`` only
        # records "no title yet" and stays silent until a title lands; vanished
        # ids are pruned from ``_title_stamps`` so a later recreate is compared
        # as a fresh sighting. ``_tick`` calls ``_maybe_emit_catalogue`` right
        # after this probe, so the invalidation rides THIS tick (or the next,
        # if already emitted).
        titles_moved = False
        if self._title_stamps_primed:
            for session_id, stamp in title_stamps.items():
                if session_id in self._title_stamps:
                    if self._title_stamps[session_id] != stamp:
                        titles_moved = True
                        break
                elif stamp is not None:
                    titles_moved = True
                    break
        self._title_stamps = title_stamps
        self._title_stamps_primed = True
        if titles_moved:
            self._catalogue_invalidated = True

    async def _publish_status_changes(
        self,
        session_ids: list[str],
        states: dict[str, dict[str, Any]] | None = None,
        *,
        batch_locale: str | None = None,
    ) -> None:
        """Publish one ``session_status`` frame per session whose PAIR changed.

        THE WHOLE EMISSION RULE, in one place:

        * a session that is not a user session is never published (the same
          filter the attention delta and the banners use);
        * the pair is ``catalog.status_of``'s — the list's own derivation, not a
          second copy of the precedence;
        * a pair equal to the last one PUBLISHED for that session publishes
          nothing, which is what makes a 15 s heartbeat rewrite (and every other
          no-op republish: a title change, ``started``, a de-duped
          ``set_busy``) completely silent. The comparison is on the derived pair
          with its CLOCK term removed (``catalog.status_dedupe_key``) and never on
          a file's mtime, which is what lets "status changed" mean exactly that
          rather than "a wedged row's age ticked"; the frame still carries the
          pair, age and all;
        * a change to the row's ORDER KEY publishes a catalogue invalidation, in the
          same tick, so the client's list read re-files it instead of leaving it in
          the wrong slot until the 30 s safety poll (finding 8). This comparison is
          NOT inside the pair gate above: the pair is not a superset of the key
          (see the ``_position_seen`` field comment for the collision and the cost),
          so it is made for every candidate this tick derived. A SECTION move is the
          subsumed case: the reported symptom is a row that reorders INSIDE "Active
          chats" — a session that is already Active and finishes is tier 4 -> 1 with
          ``active`` True -> True — which a section comparison cannot see at all;
        * COMMIT LAST: ``_status_seen`` and the revisions advance only after every
          frame has been fanned out, so a failure mid-way costs a retry of the
          whole set rather than a half-published edge — the same rule
          ``_emit_delta`` states for its own cursors.

        ``states`` is the attention map a caller has ALREADY read (``_emit_delta``
        has it in hand), keyed by store identity; ids missing from both it and the
        cache are filled in ONE ``state_many`` read, which is this path's only
        SQL. It is also why a record edge and an attention edge in the same tick
        cost one derivation and no extra query.
        """
        ids = [self._session_id(item) for item in dict.fromkeys(session_ids)]
        ids = [session_id for session_id in ids if session_id]
        if not ids:
            return
        if states:
            for identity, state in states.items():
                self._attention[self._session_id(identity)] = state
        missing = [session_id for session_id in ids if session_id not in self._attention]
        uncached_users = [session_id for session_id in ids if session_id not in self._user_cache]

        if missing or uncached_users or batch_locale is None:

            def _preload_status_inputs() -> tuple[dict[str, Any], str, dict[str, bool]]:
                fetched_states = (
                    self.store.state_many([f"session/{session_id}" for session_id in missing])
                    if missing
                    else {}
                )
                locale = batch_locale if batch_locale is not None else catalog._label_locale()
                loaded = {sid: self._is_user_session(sid) for sid in uncached_users}
                return fetched_states, locale, loaded

            fetched, resolved_locale, preloaded_users = await run_background(
                self._executors, _preload_status_inputs
            )
            for session_id in missing:
                state = fetched.get(f"session/{session_id}")
                if state is not None:
                    self._attention[session_id] = state
            if preloaded_users:
                self._user_cache.update(preloaded_users)
        else:
            resolved_locale = batch_locale
        pending: list[tuple[str, tuple[str, str], int, SessionRow]] = []
        published_keys: dict[str, catalog.StatusKey] = {}
        moved_positions: dict[str, tuple[int, int, float, str]] = {}
        revisions = dict(self._status_revision)
        with catalog.batch_label_locale(resolved_locale):
            for session_id in ids:
                row = self._row_for(session_id)
                if row is None:
                    continue
                attention = self._attention.get(session_id)
                key, position = catalog.status_and_order_keys(row, attention)
                if self._position_seen.get(session_id) != position:
                    moved_positions[session_id] = position
                if self._status_seen.get(session_id) == key:
                    continue
                pair = catalog.status_of(row, attention)
                revision = revisions.get(session_id, 0) + 1
                revisions[session_id] = revision
                pending.append((session_id, pair, revision, row))
                published_keys[session_id] = key
        for session_id, pair, revision, row in pending:
            running, queued, jobs, waits = row.background_counts
            self._publish(
                "session_status",
                {
                    "code": pair[0],
                    "label": pair[1],
                    "revision": revision,
                    # THE BACKGROUND-WORK FACT TRAVELS IN THE SAME FRAME as the
                    # pair, never in a frame of its own: the dedupe key now
                    # includes these counts (``catalog.status_dedupe_key``), so a
                    # child finishing on a ``complete``/``attached`` row publishes
                    # here, and the last child's 1 -> 0 lands as ONE frame whose
                    # counts, flag and code change together — a client applying
                    # it has no intermediate state in which the row could leave
                    # Running and come back. Field names match the list row's.
                    "subagents_running": running,
                    "subagents_queued": queued,
                    "jobs_running": jobs,
                    "waiting_on": waits,
                    "background_work": row.background_work,
                },
                session_id=session_id,
            )
        # COMMIT LAST (see the docstring), and it applies to the POSITION map too
        # (review round 2, MINOR 2): advancing ``_position_seen`` up in the build
        # loop meant a raising ``_publish`` lost the move for good — the next tick
        # re-derives the same pair, finds the position already recorded, leaves the
        # invalidation unset, and the row sits in the wrong slot until the 30 s
        # poll, which is the symptom this mechanism exists to remove. Committing it
        # beside ``_status_seen`` gives the retry the status side already had: a
        # failure costs the whole set a retry rather than a half-committed edge.
        for session_id, key in published_keys.items():
            self._status_seen[session_id] = key
        for session_id, position in moved_positions.items():
            self._position_seen[session_id] = position
        self._status_revision = revisions
        if moved_positions:
            self._catalogue_invalidated = True

    # -- identity helpers --------------------------------------------------

    def _is_user_session(self, identity: str) -> bool:
        """Whether this store key is a conversation a person started.

        A subagent child is a machine's delegated run, not a conversation to
        banner about, and children live as siblings under ``sessions/`` — the
        one filter keeps them off the feed entirely. The ``session/`` prefix is
        checked too because an agent transcript's key is ``agent/<name>``, which
        is NOT unique across parents and must never be mistaken for a session
        id.

        Accepts either a store key (``session/<id>``) or a bare directory name,
        because both callers have a different one in hand.
        """
        from local_operator.resume import is_user_session

        session_id = self._session_id(identity)
        if identity != session_id and not identity.startswith("session/"):
            return False
        try:
            return is_user_session(self.sessions_dir / session_id)
        except Exception:  # noqa: BLE001 — an unreadable marker is not a session
            return False

    @staticmethod
    def _session_id(identity: str) -> str:
        """The 12-hex session id a store key names."""
        return identity.split("/", 1)[1] if "/" in identity else identity

    # -- the open frame ----------------------------------------------------

    async def _open_frame(self, subscription: FeedSubscription) -> dict[str, Any]:
        """The connection's snapshot: attention state and the two invalidation counters.

        The poller's no-replay baseline must finish first. If the snapshot ran
        before it, an authoring write between those reads could be adopted by
        ``_take_baseline`` without appearing in either the snapshot or a frame.
        """
        baseline_ready = self._baseline_ready
        if baseline_ready is not None:
            # A disconnect cancels this waiter, not the feed-wide handshake that
            # other subscribers still need to build their own open snapshots.
            await asyncio.shield(baseline_ready)
        elif self._authoring_token is None:
            # A synchronous subscriber has no poller task, but still needs the
            # same first-connection boundary before its open snapshot.
            await run_interactive(self._executors, self._take_baseline)
        # Reserve the envelope BEFORE snapshot reads yield. Level edges queued
        # during these reads must compare newer than this open, not be dropped
        # because the open was stamped after an older snapshot finished.
        frame = self._frame("open", {})
        snapshot = await run_interactive(self._executors, self._badge_open_snapshot)
        attention, catalogue_revision, authoring_revision, attention_status, notifications = (
            snapshot
        )

        def read_approvals() -> tuple[bool, str | None, str | None]:
            pending = self._approval_snapshot()[1]
            # The live pairing id the SAME read just produced (round-1 Q5): a window
            # opened or reconnected mid-request must raise the pairing card from the
            # open frame, because no change frame follows for a level it never saw.
            # Read in the same thread call as the snapshot; a ticker read racing it
            # writes the same attribute from an equally fresh store read.
            pairing = self._approvals_pairing_seen
            return bool(pending) or pairing is not None, self._approvals_pair_request_seen, pairing

        approvals_pairing: str | None = None
        try:
            approvals_pending, approvals_pair_request, approvals_pairing = await run_interactive(
                self._executors, read_approvals
            )
            # A subscriber snapshot is local; only the ticker commits the
            # shared edge baseline, or subscriber B can consume A's next edge.
        except Exception:  # noqa: BLE001 — retain explicit unknown on an optional read
            approvals_pending = None
            approvals_pair_request = None
        frame["payload"] = {
            "subscription_id": subscription.id,
            "heartbeat_seconds": HEARTBEAT_INTERVAL_S,
            "lease_seconds": WATCH_TTL,
            "watch_ttl_seconds": WATCH_TTL,
            "catalogue_revision": catalogue_revision,
            "authoring_revision": authoring_revision,
            "attention": attention,
            "attention_status": attention_status,
            "notifications": notifications,
            "approvals_pending": approvals_pending,
            "approvals_pair_request": approvals_pair_request,
            "approvals_pairing_id": approvals_pairing,
        }
        return frame

    def _badge_open_snapshot(
        self,
    ) -> tuple[
        dict[str, dict[str, Any]], int, int, dict[str, dict[str, Any]], dict[str, Any] | None
    ]:
        """Expose the existing baseline's levels without another catalogue scan.

        A native badge has no mounted sidebar to supply the terminal-status
        predicate. Attention alone would count a read watermark whose running
        or gated session no longer displays an ackable completion. The primed
        status pair is already that same backend-derived precedence; shipping
        its code is a second caller, not a second derivation. Inbox failure
        remains null (unknown), never an invented empty aggregate.
        """
        attention, catalogue_revision, authoring_revision = self._snapshot()
        statuses = dict(self._status_seen)
        revisions = dict(self._status_revision)
        attention_status = {
            identity: {
                "code": statuses[session_id][0],
                "revision": revisions.get(session_id, 0),
            }
            for identity in attention
            if (session_id := self._session_id(identity)) in statuses
        }
        inbox = self._notifications_seen
        notifications = (
            {
                "revision": inbox[0],
                "unread_count": inbox[1],
                "low_unread_count": inbox[2],
                "waiting_count": inbox[3],
                "waiting_unread_count": inbox[4],
            }
            if inbox is not None
            else None
        )
        return attention, catalogue_revision, authoring_revision, attention_status, notifications

    def _snapshot(self) -> tuple[dict[str, dict[str, Any]], int, int]:
        """Every user session's attention state, plus both invalidation counters.

        Deliberately NOT the catalogue's rows: those carry a preview read per
        row, and putting that on the feed would move the sidebar's cost rather
        than remove it. The client already has its rows; what it cannot know
        without this is which of them are unread.

        Runs once per connection, so the per-directory marker read behind
        ``is_user_session`` is affordable here in a way it is not on the
        doorbell — this is one ``sessions.list``-shaped scan minus the previews,
        paid by a client that is opening a stream rather than by a 10 Hz timer.
        THAT READ IS SHARED with the status baseline (``_prime_status`` primes
        ``_user_cache`` through ``_catalogue_probe``), so the marker is read once
        per session per connection rather than once per caller.

        The probe's TOKEN is recorded and the COUNTER is reported (finding 8):
        the token is what the feed compares against next tick, while the counter
        is the value a client compares against, so a snapshot that reported the
        token would hand a connecting client a number no ``catalogue`` frame has
        ever published — and the next real invalidation could then repeat it.
        """
        token, names = self._catalogue_probe()
        self._catalogue_token = token
        self._catalogue_names = names
        self._catalogue_probed_at = time.monotonic()
        identities = [f"session/{name}" for name in names if self._user_session(name)]
        states = self.store.state_many(identities) if identities else {}
        # The AUTHORING counter is reported WITHOUT re-probing the registries, which
        # is the one place the two invalidation channels' snapshots differ. The
        # catalogue probe above is already being paid here (its names are what the
        # attention baseline is built from), so priming ITS token is free; the
        # authoring probe is an O(rows) stats walk with no other caller on this
        # path, and paying it per connection to set a token whose only job is to
        # suppress the next tick's frame would be buying one refetch's silence with
        # a scan. The no-replay rule is instead owned by the connection BASELINE
        # (`_prime_status`, which every poller start runs): a profile or a team that
        # predates the connection is already in the lists the client is loading.
        return states, self._catalogue_revision, self._authoring_revision
