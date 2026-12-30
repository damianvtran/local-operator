"""SQLite-backed, parallel-safe store for token-consumption analytics.

Shape of the data. Every provider call across every ``lop`` session appends
one row to ``calls``. That table is the raw ledger; it is bounded by a rolling
retention window (old rows are pruned) so a machine that runs for months does
not accumulate an unbounded database. A per-call row is small — a dozen
integers and two short strings — so even a busy week is a few megabytes.

Why one shared database and not per-session files. Several sessions run at
once (one per cmux workspace), and the whole point of the feature is a
*universal* view. WAL mode plus a busy timeout makes concurrent writes from
different processes atomic and serialised by SQLite itself — the same
discipline ``providers/usage_cache.py`` and ``auth.db`` already rely on — so
"parallel safe" is a property of the engine, not something this module has to
reinvent with file locks.

Why aggregation is a query, not a running counter. Keeping live totals would
mean a read-modify-write on every call and a lock contended by every session.
Instead each call is an append (no contention beyond the WAL) and the
``/analytics`` screen reads a GROUP BY when it opens. That GROUP BY is over the
maintained ``session_daily`` rollup rather than the raw ledger, because the
ledger stopped being bounded in practice. THE NUMBERS BELOW ARE THE RECORDED
ONES — ``bench/analytics-rollup-before.json`` / ``-after.json``, produced by
``scripts/bench_panel_latency.py`` against a copy of that ledger, p50 — and they
are the only set any comment or document should quote; a second sample of the
same code is not a second opinion, it is a second measurement. That pair left the
tree with the rest of ``bench/`` (AGENTS.md, "Evidence goes on the PR, never into
the repository") and is quoted from ``ba225070``, the ``main`` this sweep branched
from, where the whole store is still present:
``git show ba225070:bench/analytics-rollup-after.json``.
On the operator's 342.8 MB, 1 155 845 call ledger the panel's 30-day window costs
4 868 ms wall / 3 179 ms CPU on the raw ledger (2 764 ms / 2 134 ms CPU for the
first read of a fresh copy), while the rollup answers the same window in 187 ms
wall / 166 ms CPU. Both arms were measured in ONE session at load ~215-280 on a
shared 14-core host under a RAM hold, and that matters more than it looks: CPU is
MORE portable than wall but not immune to this box's memory pressure (the same
fast path measured 121 ms of CPU at load 38 and 166 ms at load 237), so a
recorded pair is only meaningful read as a pair, with its load. The ratio — 19x
of CPU, 26x of wall — is the durable part. The raw-ledger query is still there,
unchanged, behind a fail-closed gate that answers whenever the rollup cannot prove
the same numbers (``aggregate()``'s docstring has the account).

Failures never interrupt a session: a store that cannot open is a no-op
recorder. Aggregate reads retain their empty fallback; the current-session
diagnostic additionally distinguishes an unavailable ledger from zero usage.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Sequence

from local_operator.analytics.model import (
    COMPONENT_KEYS,
    EXCLUDED_FAULTS,
    ORIGIN_MODEL,
    CallSnapshot,
    ChannelBreakdownRow,
    ChannelPeriodRow,
    ModelRateRow,
    SessionReport,
    SessionRequest,
    TimingSummary,
    ToolCallStats,
    UsageAggregate,
    UsagePeriod,
    apportion_components,
    price_snapshot,
)
from local_operator.paths import config_dir

logger = logging.getLogger("local_operator.analytics.store")

#: Default retention: keep 30 days of per-call rows. Covers the 7d/30d
#: detailed windows while keeping raw-ledger disk footprint bounded; long-term
#: history lives in ``usage_daily`` (365 days) and ``usage_monthly`` (120
#: months). Pruning runs on the elected hourly maintenance sweep.
DEFAULT_RETENTION_DAYS = 30

#: Retention for the calendar ROLLUP tables, independent of the raw ledger's
#: 30-day window. The rollups exist precisely so history survives the ledger's
#: prune: a daily bar can look back a full year and a monthly bar much further,
#: without keeping a year of per-call rows on disk. Daily is capped at the most
#: recent 365 DISTINCT days (many more physical rows, since each day holds one
#: row per model used); monthly is effectively unbounded with a 120-month
#: (10-year) safety cap so a decade-old machine cannot grow it without limit.
DAILY_ROLLUP_RETENTION_DAYS = 365
MONTHLY_ROLLUP_RETENTION_MONTHS = 120

#: Space reclamation bounds enforced by :meth:`AnalyticsStore.prune`:
#:
#: * ``_INCREMENTAL_VACUUM_PAGES`` caps each steady-state incremental pass at
#:   16 MiB (4096 × 4 KiB pages) so freeing pages never stalls the writer.
#: * One-shot ``VACUUM`` runs only when the database is not yet in
#:   ``auto_vacuum=INCREMENTAL`` (mode 2) or when dead freelist pages exceed
#:   both 64 MiB and 25% of the file, and ONLY when free disk headroom covers
#:   at least ``max(2 * estimated_compacted_bytes, 1 GiB)``.
_INCREMENTAL_VACUUM_PAGES = 4096
_FULL_VACUUM_MIN_FREELIST_BYTES = 64 * 1024 * 1024
_FULL_VACUUM_MIN_FREELIST_RATIO = 0.25
_FULL_VACUUM_MIN_FREE_DISK_BYTES = 1024 * 1024 * 1024
#: Truncate a lingering ``-wal`` file even when ``freelist_count == 0`` (e.g.
#: an already-vacuumed database whose prior ``VACUUM`` wrote gigabytes into WAL).
_WAL_TRUNCATE_THRESHOLD_BYTES = 16 * 1024 * 1024

#: Bounded retry for a write that loses the lock race past ``busy_timeout``.
#: Runs on the background writer thread, so waiting a moment is free to the
#: session and buys accuracy under many-parallel-session contention.
_WRITE_RETRIES = 4
_WRITE_RETRY_BACKOFF_S = 0.05

#: Bounded retry for the DELETE->WAL journal-mode transition, which is NOT
#: covered by ``busy_timeout`` and so needs its own loop (see ``_set_wal``).
#: Same shape and budget as the write retry above: a few short backoffs on the
#: background thread, then give up and run in whatever mode the file is in.
_WAL_RETRIES = 6
_WAL_RETRY_BACKOFF_S = 0.05

#: How long a lock wait on this store's connections may last, in milliseconds,
#: as a PRAGMA. Named because TWO places now depend on the value agreeing: the
#: connection setup, and ``bound_wal``'s truncate, which turns the handler OFF
#: for one statement and has to restore exactly what it found. The 5000 here is
#: the same patience ``_WRITE_RETRIES`` exists to work within, and it is what a
#: blocked ``wal_checkpoint`` waits out (measured: 5.183 s) — see
#: ``bound_wal``, whose whole shape is about never paying that on the writer
#: thread.
_BUSY_TIMEOUT_MS = 5000

#: Worst-case in-process time, in seconds, for ONE write call on this store
#: (``record_batch`` and its siblings) to settle — either commit or give up
#: and return its drop — while another connection holds the write lock.
#: Derived from the constants above rather than measured, so it moves when
#: they do:
#:
#: * the write phase: ``_WRITE_RETRIES`` attempts, each allowed a full
#:   ``busy_timeout`` inside SQLite, plus the backoffs slept between them
#:   (multipliers 1..``_WRITE_RETRIES - 1``);
#: * the open phase that precedes it: the same retry count calling
#:   ``_connect``, each attempt allowed the same busy wait (plus the WAL
#:   transition's own backoff loop, whose statement fails fast rather than
#:   waiting out the busy handler — see ``_set_wal``) and the same backoffs
#:   between attempts.
#:
#: This exists because a TEST barrier once waited only 5 s for such a write:
#: a probe with the lock held elsewhere watched ``unfinished_tasks`` frozen
#: at 1 (item already dequeued, writer blocked INSIDE the write) for the
#: whole 5 s, after which the barrier reported a healthy write as failed —
#: and the write then completed the moment the lock released. Any barrier
#: whose patience is shorter than this ceiling manufactures that failure,
#: so consumers (``recorder.flush_for_test``) derive their default from
#: here instead of naming a number of their own. It deliberately excludes
#: statement execution itself and thread scheduling; callers add a small
#: margin for those rather than widening this.
_WRITE_RETRY_BACKOFF_TOTAL_S = _WRITE_RETRY_BACKOFF_S * _WRITE_RETRIES * (_WRITE_RETRIES - 1) / 2
_WAL_RETRY_BACKOFF_TOTAL_S = _WAL_RETRY_BACKOFF_S * _WAL_RETRIES * (_WAL_RETRIES - 1) / 2
WRITE_SETTLE_CEILING_S = (
    # Write phase: retried attempts, each waiting out one busy timeout.
    _WRITE_RETRIES * (_BUSY_TIMEOUT_MS / 1000.0)
    + _WRITE_RETRY_BACKOFF_TOTAL_S
    # Open phase: retried connects, each with the same busy wait, the WAL
    # loop's backoffs, and the backoffs between open attempts.
    + _WRITE_RETRIES * ((_BUSY_TIMEOUT_MS / 1000.0) + _WAL_RETRY_BACKOFF_TOTAL_S)
    + _WRITE_RETRY_BACKOFF_TOTAL_S
)

#: HOW BIG A WAL FILE MAY BE LEFT ON DISK. 16 MiB, and the reasoning is a
#: measurement rather than a round number.
#:
#: WHAT IT BOUNDS, AND WHAT IT DOES NOT -- BOTH HALVES MATTER, because the
#: obvious reading of this pragma is wrong. ``journal_size_limit`` is applied at
#: a WAL RESTART: "each time a transaction is committed or a WAL file resets,
#: SQLite compares the size of the ... WAL file left in the file-system to the
#: size limit ... and if [it] is larger it is truncated to the limit" (SQLite
#: pragma docs). Two consequences, both measured on sqlite 3.50.4 in
#: ``.perf/bench/lane2``:
#:
#: * It does NOT shrink a WAL that is already large. A 24,781,832 byte file
#:   stayed at 24,781,832 with this limit, with a 4 MiB limit and with the
#:   default -1; a checkpoint that backfilled every frame left it at 24,781,832
#:   too (a PASSIVE/FULL checkpoint reclaims space INSIDE the file, not the file
#:   itself). Only a TRUNCATE checkpoint, or a restart AFTER a complete
#:   checkpoint, takes the bytes back. So this pragma is not the fix for the
#:   528 MB WAL measured below, and nothing here should claim it is:
#:   :meth:`bound_wal` is the reclaim, and this is the bound on what grows back.
#: * It DOES bound what a restart leaves behind. When the same oversized WAL was
#:   restarted by a connection carrying the limit, the file became exactly
#:   16,777,216 bytes with this value, 4,194,304 with a 4 MiB one, and 4,152
#:   (one frame) with 0. The default -1 leaves the high-water mark forever, which
#:   is precisely the live failure: 528,204,632 bytes -- 128,956 pages, 129x
#:   SQLite's 1000-page auto-checkpoint threshold -- against a 659 MB database,
#:   unchanged across two samples 20 s apart. A file that big is not a working
#:   set; it is space nothing will ever give back.
#:
#: WHY 16 MiB. Three constraints, in order: it must be comfortably ABOVE the
#: 1000-page auto-checkpoint threshold (4 MiB at the 4 KiB page size this
#: database uses), because a limit below the working set turns every restart into
#: a truncate-then-regrow cycle -- the limit=0 shape; it must be SMALL against
#: the ledger it belongs to, so the retained file is a rounding error rather than
#: a second copy of the data (16 MiB is 2.4% of the 659 MB database above); and
#: it must hold several checkpoint cycles' frames, so a restart leaves a file the
#: next writes REUSE instead of one they must extend. 16 MiB is 4 auto-checkpoint
#: cycles, and the two bounds it sits between are 4 MiB and 659 MB.
#:
#: WHY NOT 0. Zero is the "always truncate to the minimum" setting: measured, the
#: same 24.8 MB restart left 4,152 bytes instead of 4,194,304. It gives up the
#: whole reuse window to save at most the 16 MiB this constant already caps --
#: 2.4% of this ledger -- and pays for it on the write path, where each restart
#: re-extends the file under the write lock instead of writing into space that is
#: already there. That write-path cost was NOT measurable here (40 forced restart
#: cycles, 156 MB written: 1.003 s of CPU at limit 0, 0.959 s at 16 MiB, 0.962 s
#: at -1, with identical 3.96 MB peak WALs -- inside run-to-run noise), which is
#: why the tie goes to the bound that keeps the reuse window: the headroom is
#: free, and the space it costs is bounded by the constant itself. What is being
#: bought is 528 MB of never-reclaimed file becoming at most 16 MB.
#:
#: PER CONNECTION, WHICH IS WHY IT IS SET IN TWO PLACES. The limit belongs to the
#: connection that PERFORMS the restart, not to the database file: measured, a
#: limit set on connection A did not truncate a WAL restarted by connection B
#: (24,790,072 stayed 24,790,072), while the same 4 MiB limit truncated when A
#: set it and A restarted. ``_connect`` therefore sets it on every connection
#: this module opens -- every analytics process, whether or not it ever wins the
#: maintenance election -- and ``bound_wal`` re-asserts it on the writer's
#: connection at the sweep, immediately before the truncate that reclaims.
_WAL_SIZE_LIMIT_BYTES = 16 * 1024 * 1024

#: Precedence of a name written to ``session_names``, mirroring the rules
#: ``session/naming.py`` documents for the live ``ConversationName`` holder.
#: Higher wins; equal replaces (a re-title must be able to replace the title it
#: supersedes). The gate lives in the SQL of ``upsert_session_name`` rather than
#: in each caller, because the callers run on three different threads and in two
#: different processes — several ``lop`` sessions share this file — so a
#: read-then-write check in Python would be a race by construction.
#:
#: ``PROVISIONAL`` is the opener-derived stand-in the TUI already paints on the
#: status band the instant a message is submitted. It is deliberately BELOW a
#: real title: it quotes the question rather than answering it, and it exists so
#: that a session whose naming call never lands still reads as something a human
#: recognises instead of a bare 12-hex id.
#:
#: ``BACKFILL`` sits at the same level as ``PROVISIONAL`` and not higher,
#: despite often recovering a genuine journalled title: the sweep cannot tell
#: from disk whether what it found was user-set, so ranking it above a live
#: title would let a startup sweep overwrite a rename that had not yet been
#: journalled. Filling an empty slot is all it is for.
SESSION_NAME_RANK_PROVISIONAL = 10
SESSION_NAME_RANK_BACKFILL = 10
SESSION_NAME_RANK_TITLE = 20


def _is_lock_error(exc: BaseException) -> bool:
    """Whether an OperationalError is contention (retryable) or a real fault.

    SQLite reports both SQLITE_BUSY and SQLITE_LOCKED through
    ``OperationalError`` with only the message to tell them apart from a
    genuine fault such as a corrupt file or a read-only directory. That
    distinction decides whether a failure may be retried or must disable the
    store, so it lives in ONE predicate used by both the connect path and the
    write path rather than being sniffed for separately in each.
    """
    text = str(exc).lower()
    return "lock" in text or "busy" in text


#: One component column per COMPONENT_KEYS entry, holding the ESTIMATED token
#: attribution for that call. Storing the apportioned tokens (not just chars)
#: means the aggregate query is a plain SUM with no per-row arithmetic, and the
#: estimate a report shows is exactly the one recorded — reproducible after the
#: fact. Adding a component is a migration: bump the schema and backfill 0.
_COMPONENT_COLUMNS = ",\n  ".join(f"c_{key} INTEGER NOT NULL DEFAULT 0" for key in COMPONENT_KEYS)

#: The decode-rate measures, in one place because five writers and readers have
#: to agree on the spelling and the order: the ``calls`` ledger, the
#: ``session_daily`` rollup, its read projection, the ledger aggregate and the
#: row-to-result translation.
#:
#: ``decode_us`` is the summed first-to-last-output-delta window in
#: MICROSECONDS; ``decode_tokens`` is ``output_tokens`` over ONLY the calls that
#: contributed a window (never ``SUM(output_tokens)`` — that divides one
#: population by another); ``decode_calls`` counts those calls, which is what
#: turns "unknown" into an honest coverage figure rather than a fabricated
#: ``0 tok/s``.
#:
#: Integer, never REAL: every reader coerces with ``int()``, the rollup upserts
#: accumulate with ``x = x + excluded.x``, and the finest-grouping merge in
#: ``session_report`` is exact only over additive integers. Microseconds rather
#: than milliseconds because a fast model's whole window can be under a
#: millisecond.
_DECODE_MEASURE_COLUMNS: tuple[str, ...] = ("decode_us", "decode_tokens", "decode_calls")

#: The same three as schema fragments, for the tables' ``CREATE`` statements. A
#: pre-release database gets them from ``_MIGRATION_COLUMNS`` (``calls``) and
#: ``_SESSION_DAILY_MIGRATION_COLUMNS`` (the rollup) instead.
_DECODE_COLUMNS = ",\n  ".join(
    f"{name} INTEGER NOT NULL DEFAULT 0" for name in _DECODE_MEASURE_COLUMNS
)

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts_ms INTEGER NOT NULL,
  session_id TEXT NOT NULL,
  provider TEXT NOT NULL,
  model_id TEXT NOT NULL,
  ok INTEGER NOT NULL DEFAULT 1,
  input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0,
  cache_read_tokens INTEGER NOT NULL DEFAULT 0,
  cache_write_tokens INTEGER NOT NULL DEFAULT 0,
  reasoning_tokens INTEGER NOT NULL DEFAULT 0,
  context_tokens INTEGER NOT NULL DEFAULT 0,
  -- Dollar cost of the call in MICRO-USD (USD × 1e6) and whether it was
  -- priceable. Integer so the aggregate SUM is exact; see CallSnapshot.
  cost_micro INTEGER NOT NULL DEFAULT 0,
  cost_known INTEGER NOT NULL DEFAULT 0,
  {_COMPONENT_COLUMNS},
  -- The slice of cache_write_tokens written with the 1-hour TTL (Anthropic
  -- ``cache_creation.ephemeral_1h_input_tokens``); the 5m slice is the
  -- remainder. Priced at 2x base rather than 1.25x, so the two must be
  -- separable to judge whether the large-context 1h TTL pays for itself.
  -- SCOPE: a RAW-LEDGER diagnostic, deliberately NOT in the usage_daily /
  -- usage_monthly rollups or the report projection — the rollup tables have
  -- no ALTER migration path (CREATE TABLE IF NOT EXISTS cannot add a column
  -- to an existing one, unlike calls' _MIGRATION_COLUMNS), so threading it
  -- there is a schema change of its own (follow-up tracked on the feature
  -- PR). Answers the trade question within the 90-day ledger window
  -- (DEFAULT_RETENTION_DAYS); beyond that, price the split when it ships.
  cache_write_1h_tokens INTEGER NOT NULL DEFAULT 0,
  openai_long_context INTEGER NOT NULL DEFAULT 0,
  -- Null is legacy/unrelated; never infer the original billed tier later.
  openai_service_tier TEXT,
  request_id TEXT NOT NULL DEFAULT '',
  parent_session_id TEXT NOT NULL DEFAULT '',
  purpose TEXT NOT NULL DEFAULT 'unknown',
  duration_ms REAL NOT NULL DEFAULT -1,
  ttft_ms REAL NOT NULL DEFAULT -1,
  preparation_ms REAL NOT NULL DEFAULT -1,
  outcome TEXT NOT NULL DEFAULT 'unknown',
  usage_reported INTEGER NOT NULL DEFAULT 1,
  -- What the provider actually SERVED (its own vendor slug, '' when no chunk
  -- named one), how many messages the composed request carried, and a one-way
  -- digest of that request's context. See ``CallSnapshot.served_model`` /
  -- ``message_count`` / ``prompt_hash`` for what each covers and, just as
  -- importantly, what it must never be used for (``prompt_hash`` is a
  -- COMPARISON digest, never a prompt-body log). Present here AND in
  -- ``_MIGRATION_COLUMNS``: a fresh database gets them at creation, an existing
  -- one gains them through the idempotent ALTER.
  served_model TEXT NOT NULL DEFAULT '',
  message_count INTEGER NOT NULL DEFAULT 0,
  prompt_hash TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_calls_ts ON calls(ts_ms);
CREATE INDEX IF NOT EXISTS idx_calls_session ON calls(session_id);
CREATE INDEX IF NOT EXISTS idx_calls_provider ON calls(provider);

-- Human-readable session names, so the per-session table can show a title
-- rather than a 12-hex id. Upserted opportunistically; absence just means the
-- report falls back to the id, never an error.
--
-- ``rank`` carries the PRECEDENCE of the name in the row, mirroring the rules
-- ``session/naming.py`` documents for the live holder. Several sources now
-- mirror a label here and they do not arrive in quality order: the instant
-- opener-derived stand-in is written at submit, seconds before the model's
-- real title, and a startup backfill can reconstruct either from disk long
-- after both. Without a rank the last writer would win and a session that HAS
-- a real title could be relabelled with a quote of its own opening question.
-- The upsert is therefore rank-gated (see ``upsert_session_name``): a name may
-- only be replaced by one of equal or higher rank. See ``SESSION_NAME_RANK_*``.
CREATE TABLE IF NOT EXISTS session_names (
  session_id TEXT PRIMARY KEY,
  name TEXT NOT NULL DEFAULT '',
  updated_at_ms INTEGER NOT NULL,
  rank INTEGER NOT NULL DEFAULT {SESSION_NAME_RANK_TITLE}
);

-- Calendar ROLLUP tables. These are NOT a second source of truth: every row is
-- maintained by the same ``record_batch`` write that appends to ``calls`` (in
-- the SAME transaction), so a call is counted exactly once and there is no
-- separate recording hook to double-count against. They exist because the raw
-- ledger is pruned at 90 days while the operator wants a daily view back a year
-- and a monthly view further still, and because a per-(day, model) /
-- (month, model) grain answers "which model did my spend go to over time" — a
-- question a flat GROUP BY over a pruned ledger cannot, once the rows are gone.
--
-- ``day`` is the LOCAL calendar date (YYYY-MM-DD) the call's ts_ms falls on and
-- ``month`` the local YYYY-MM; local rather than UTC because this is a
-- single-machine tool and "today's spend" means the user's wall-clock day (a
-- turn spanning midnight records under its end day, which is acceptable and
-- documented). Both are TEXT so they sort lexically and read correctly in a
-- range query. ``cost_micro`` accumulates micro-USD (exact SUM); ``cost_known``
-- counts the priced calls so a bucket that used an unpriceable model renders as
-- a lower bound rather than a confident understatement. The composite PK is the
-- ON CONFLICT target the accumulate upsert needs and indexes every range scan.
--
-- FORWARD-FILL, not backfill (review C1): on upgrade these tables are created
-- empty and populated only by calls recorded from that point on. The up-to-90
-- days of pre-existing ``calls`` history is deliberately NOT rolled up. Two
-- reasons: (1) re-bucketing stored ``ts_ms`` would need a strftime that exactly
-- reproduces the LOCAL bucketing ``_local_day_month`` does, and a UTC/local
-- mismatch there would silently misattribute a day's spend — the one thing this
-- store must never do; (2) the ledger prune bounds any backfill to 90 days
-- anyway. So the historical view starts near-empty on the release that ships it
-- and fills in over the following days/weeks. A user-visible, intentional
-- trade; see the design doc's "forward-fill" note.
CREATE TABLE IF NOT EXISTS usage_daily (
  day TEXT NOT NULL,
  model TEXT NOT NULL,
  input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0,
  cache_read_tokens INTEGER NOT NULL DEFAULT 0,
  cache_write_tokens INTEGER NOT NULL DEFAULT 0,
  reasoning_tokens INTEGER NOT NULL DEFAULT 0,
  context_tokens INTEGER NOT NULL DEFAULT 0,
  cost_micro INTEGER NOT NULL DEFAULT 0,
  cost_known INTEGER NOT NULL DEFAULT 0,
  calls INTEGER NOT NULL DEFAULT 0,
  updated_at_ms INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, model)
);

CREATE TABLE IF NOT EXISTS usage_monthly (
  month TEXT NOT NULL,
  model TEXT NOT NULL,
  input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0,
  cache_read_tokens INTEGER NOT NULL DEFAULT 0,
  cache_write_tokens INTEGER NOT NULL DEFAULT 0,
  reasoning_tokens INTEGER NOT NULL DEFAULT 0,
  context_tokens INTEGER NOT NULL DEFAULT 0,
  cost_micro INTEGER NOT NULL DEFAULT 0,
  cost_known INTEGER NOT NULL DEFAULT 0,
  calls INTEGER NOT NULL DEFAULT 0,
  updated_at_ms INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (month, model)
);

-- One row per TOOL CALL the harness dispatched or rejected. Separate from
-- ``calls`` rather than a pair of counters on it, because the provider row is
-- written in ``_record_stream``'s ``finally`` BEFORE the tools run and the
-- ledger is append-only — there is no row to increment and no request id
-- reaching the harness to increment it by. A table also gets the per-tool-name
-- breakdown a counter never could. Measured cost: 96 bytes/row, ~18 MB
-- steady-state at the observed tool-call rate.
CREATE TABLE IF NOT EXISTS tool_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts_ms INTEGER NOT NULL,
  session_id TEXT NOT NULL,
  tool_name TEXT NOT NULL DEFAULT '',
  -- 'model' = the model emitted a tool_use block; 'nested' = eval's
  -- dispatch_tool bridge. Separable because a nested call is the model's CODE
  -- calling a tool, not the model emitting a call, and conflating them would
  -- let one scripted retry loop dominate the accuracy figure.
  origin TEXT NOT NULL DEFAULT 'model',
  -- '' = the call ran and returned without error. Model faults:
  -- unknown_tool | invalid_arguments | duplicate_id. Not the model's fault:
  -- execution | denied | aborted | skipped | gate_failed. The value is set at
  -- the SOURCE via ToolResult.details['__fault'] where the reason is known,
  -- never text-matched out of a result string afterwards.
  fault TEXT NOT NULL DEFAULT '',
  duration_ms REAL NOT NULL DEFAULT -1
);

-- Maintained DAY-GRAIN, PER-SESSION rollup: what ``aggregate()`` reads instead
-- of scanning the ledger. Same mechanism as ``usage_daily`` one comment above
-- (accumulate-upsert in the ledger's own transaction) at the one grain that
-- serves all three of ``aggregate()``'s outputs:
--
--   headline      SUM(...) over a day range, no GROUP BY
--   by_provider   GROUP BY provider
--   by_session    GROUP BY session_id, with MAX(parent_session_id)
--
-- WHY THIS EXISTS. ``aggregate()`` used to be three full scans of ``calls`` with
-- a non-covering index range scan, so every one of the ledger's 1.16 M rows cost
-- a random table lookup: the recorded measurement is 4 868 ms wall / 3 179 ms CPU
-- for the desktop panel's 30-day window on the operator's 342.8 MB ledger, and
-- 2 764 ms / 2 134 ms CPU for the FIRST touch of a fresh copy, which is what a
-- cold start feels like. The rollup answers the same window in 187 ms wall /
-- 166 ms CPU, reads 1.1 MB instead of the ledger's hundreds, and its cost stops
-- tracking ledger growth. Every number here comes from the ONE recorded pair —
-- ``bench/analytics-rollup-before.json`` / ``-after.json``, both arms in one
-- session at load ~215-280 — and no other sample belongs in a comment.
--
-- ``day`` is the LOCAL calendar date (YYYY-MM-DD), from the same
-- ``_local_day_month`` the write path already uses for ``usage_daily``, so there
-- is ONE spelling of "which day is this". It is TEXT so a day range sorts
-- lexically. ``model_id`` is deliberately NOT in the key: nothing in
-- ``aggregate()`` groups by model (the per-model view is ``usage_daily``'s job),
-- and a key dimension no read consumes cannot be removed later without a table
-- rebuild.
--
-- ``parent_session_id`` holds ``_PARENT_EDGE_SQL`` FOR THIS BUCKET — the shared
-- parent rule, never a second spelling of it. NULL means "no edge in this
-- bucket"; the read combines buckets with the NULL-ignoring aggregate MAX, and
-- the upsert combines them with the NULL-safe COALESCE form, so the whole-window
-- edge is the same string as the ledger's. (SQLite's multi-argument ``MAX()``
-- returns NULL if ANY argument is NULL, unlike the aggregate — that trap is why
-- the combine is spelled out; see ``_SESSION_DAILY_UPSERT_SQL``.)
--
-- ``max_ts_ms`` is the newest call ts in the bucket and is what the read's
-- in-sync gate compares against the ledger's ``MAX(ts_ms)``.
--
-- NO FORWARD-FILL HERE, unlike ``usage_daily``: the rollup starts empty and is
-- filled by the backfill sweep (``analytics/backfill.py``), because a rollup
-- missing days the ledger still holds would serve a SMALLER number than the
-- audit trail. Until the sweep covers a day, reads of windows touching it fall
-- back to the ledger (see ``_session_daily_window``) — slower, never wrong.
--
-- Appended at the very END of this script on purpose: ``executescript`` runs it
-- as ONE unit, so a statement that raises silently drops every statement AFTER
-- it. Worst case here is losing this table, and nothing that already shipped
-- (see ``_OPTIONAL_INDEXES`` for the full account of that failure mode).
CREATE TABLE IF NOT EXISTS session_daily (
  day               TEXT    NOT NULL,
  session_id        TEXT    NOT NULL,
  provider          TEXT    NOT NULL,
  parent_session_id TEXT,
  ok                INTEGER NOT NULL DEFAULT 0,
  input_tokens      INTEGER NOT NULL DEFAULT 0,
  output_tokens     INTEGER NOT NULL DEFAULT 0,
  cache_read_tokens INTEGER NOT NULL DEFAULT 0,
  cache_write_tokens INTEGER NOT NULL DEFAULT 0,
  reasoning_tokens  INTEGER NOT NULL DEFAULT 0,
  context_tokens    INTEGER NOT NULL DEFAULT 0,
  cost_micro        INTEGER NOT NULL DEFAULT 0,
  cost_known        INTEGER NOT NULL DEFAULT 0,
  calls             INTEGER NOT NULL DEFAULT 0,
  {_COMPONENT_COLUMNS},
  {_DECODE_COLUMNS},
  max_ts_ms         INTEGER NOT NULL DEFAULT 0,
  updated_at_ms     INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, session_id, provider)
);
CREATE INDEX IF NOT EXISTS idx_session_daily_session ON session_daily(session_id);
CREATE INDEX IF NOT EXISTS idx_session_daily_provider ON session_daily(provider);

-- One row per key for state the rollup cannot derive from itself. Three keys:
--
-- ``covered_from_day``   every day at or after this is COMPLETE in
--                        ``session_daily``. Absent means "no day is proven
--                        complete yet", which is the honest state of a ledger
--                        whose rollup has not been swept (an upgrade). Only the
--                        backfill lowers it, and only downwards through days it
--                        derived contiguously; the writer never sets it, because
--                        a writer's first batch contributes only the calls it
--                        saw, not the ones the earlier binary already wrote.
-- ``ledger_whole_from_day``   every day at or after this is WHOLE in ``calls`` —
--                        i.e. the retention prune has not cut inside it. Absent
--                        means no prune has ever removed a row, so the ledger's
--                        oldest day is whole by construction. The prune raises
--                        it (never lowers): a window that includes the day the
--                        prune cut is served from the ledger, not the rollup.
-- ``zone``              the local zone name the buckets were labelled in. A
--                        window whose zone differs would misattribute rows near
--                        each day boundary, so the gate refuses and the ledger
--                        path (today's behaviour, never a wrong number) runs.
--                        The mismatch is RECOVERABLE, not a latch: the backfill
--                        sees it, re-labels every day the ledger can still
--                        answer (``rebucket``), and publishes this key only when
--                        that whole span is done — so a run under ``TZ=`` costs
--                        one sweep, not the feature (review R2).
-- ``last_sweep_day``    the newest day the last COMPLETED sweep pass went
--                        through. The next pass re-derives from here forward,
--                        which is exactly the range a pre-rollup writer can have
--                        added rows to (it stamps ``ts_ms`` when it records), so
--                        a hole it left is healed instead of assumed complete
--                        (review R3).
--
-- The read path also requires this table's SHAPE, not just its presence: see
-- ``_migrate`` — a ``session_daily`` missing a measure column is treated as no
-- rollup at all, because rollup tables have no ``ALTER`` path and a batch that
-- cannot write its buckets must not lose the ledger row with it (review R1).
CREATE TABLE IF NOT EXISTS session_daily_meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

-- One row per CHANNEL money event: the non-token half of the ledger
-- (image / tts / stt / search / read / classification / other), mirrored from
-- the session journals where it is the durable source of truth. Keyed by
-- ``record_id`` (globally unique, "<channel>:<provider correlation id|uuid4>",
-- or "legacy:<entry id>" for a backfilled row), because a replayed journal, a
-- re-run backfill or a forked copy must not double count. ``rev`` supersedes:
-- a higher rev with the same record_id REPLACES the row and the rollups take a
-- DELTA (see ``record_channel_batch``), so a quote-to-settled upgrade never
-- counts twice.
CREATE TABLE IF NOT EXISTS channel_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  record_id TEXT NOT NULL UNIQUE,
  rev INTEGER NOT NULL DEFAULT 0,
  ts_ms INTEGER NOT NULL,
  session_id TEXT NOT NULL,
  parent_session_id TEXT NOT NULL DEFAULT '',
  channel TEXT NOT NULL,
  provider TEXT NOT NULL DEFAULT '',
  model_id TEXT NOT NULL DEFAULT '',
  units REAL NOT NULL DEFAULT 0,
  unit TEXT NOT NULL DEFAULT '',
  -- NULL = unknown, NEVER 0: a call we could not size and a free call are
  -- different facts (the fold's own rule, restated here because a 0 here
  -- would silently make the unknown look like a charge of nothing).
  amount_micro INTEGER,
  billing_basis TEXT NOT NULL DEFAULT 'not_tracked',
  cost_source TEXT NOT NULL DEFAULT 'none',
  price_version TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'ok',
  request_id TEXT NOT NULL DEFAULT '',
  updated_at_ms INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS channel_calls_ts ON channel_calls(ts_ms);
CREATE INDEX IF NOT EXISTS channel_calls_session ON channel_calls(session_id);
CREATE INDEX IF NOT EXISTS channel_calls_channel ON channel_calls(channel, provider);

-- Day/month rollups of ``channel_calls``, incrementally maintained in the
-- SAME transaction as the ledger upsert (a rev upgrade applies new-minus-old).
-- ``amount_micro`` sums only KNOWN amounts; ``known_calls`` counts them, so a
-- reader can always separate "spent nothing" from "could not be sized".
CREATE TABLE IF NOT EXISTS channel_daily (
  day TEXT NOT NULL,
  channel TEXT NOT NULL,
  provider TEXT NOT NULL DEFAULT '',
  model TEXT NOT NULL DEFAULT '',
  billing_basis TEXT NOT NULL DEFAULT '',
  units REAL NOT NULL DEFAULT 0,
  amount_micro INTEGER NOT NULL DEFAULT 0,
  calls INTEGER NOT NULL DEFAULT 0,
  known_calls INTEGER NOT NULL DEFAULT 0,
  updated_at_ms INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, channel, provider, model, billing_basis)
);
CREATE TABLE IF NOT EXISTS channel_monthly (
  month TEXT NOT NULL,
  channel TEXT NOT NULL,
  provider TEXT NOT NULL DEFAULT '',
  model TEXT NOT NULL DEFAULT '',
  billing_basis TEXT NOT NULL DEFAULT '',
  units REAL NOT NULL DEFAULT 0,
  amount_micro INTEGER NOT NULL DEFAULT 0,
  calls INTEGER NOT NULL DEFAULT 0,
  known_calls INTEGER NOT NULL DEFAULT 0,
  updated_at_ms INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (month, channel, provider, model, billing_basis)
);

-- Append-only watermark hourly rollup of metered spend in ``calls``, populated
-- ONLY by the bounded maintenance sweeper (:meth:`AnalyticsStore.sweep_metered_spend_hourly`),
-- NEVER inside ``record_call`` / ``record_batch`` so mixed-fleet processes on
-- older binaries can continue appending to ``calls`` without creating holes.
CREATE TABLE IF NOT EXISTS metered_spend_hourly (
  provider TEXT NOT NULL,
  billing_basis TEXT NOT NULL,
  account_ref TEXT NOT NULL DEFAULT '',
  hour_ms INTEGER NOT NULL,
  cost_micro INTEGER NOT NULL DEFAULT 0,
  priced_calls INTEGER NOT NULL DEFAULT 0,
  unpriced_calls INTEGER NOT NULL DEFAULT 0,
  min_ts_ms INTEGER NOT NULL,
  max_ts_ms INTEGER NOT NULL,
  PRIMARY KEY (provider, billing_basis, account_ref, hour_ms)
);
CREATE INDEX IF NOT EXISTS idx_metered_spend_hourly_prov_hour
  ON metered_spend_hourly(provider, hour_ms);
CREATE TABLE IF NOT EXISTS metered_spend_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
"""

_METERED_SPEND_HOUR_MS = 3_600_000
_METERED_META_WATERMARK_ID = "watermark_id"
_METERED_META_PRUNED_THROUGH_HOUR_MS = "pruned_through_hour_ms"
_METERED_META_SCHEMA_V = "schema_v"
_METERED_SPEND_SCHEMA_V = "1"
_METERED_SPEND_HOURLY_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "provider",
        "billing_basis",
        "account_ref",
        "hour_ms",
        "cost_micro",
        "priced_calls",
        "unpriced_calls",
        "min_ts_ms",
        "max_ts_ms",
    }
)
_METERED_SPEND_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS metered_spend_hourly (
      provider TEXT NOT NULL,
      billing_basis TEXT NOT NULL,
      account_ref TEXT NOT NULL DEFAULT '',
      hour_ms INTEGER NOT NULL,
      cost_micro INTEGER NOT NULL DEFAULT 0,
      priced_calls INTEGER NOT NULL DEFAULT 0,
      unpriced_calls INTEGER NOT NULL DEFAULT 0,
      min_ts_ms INTEGER NOT NULL,
      max_ts_ms INTEGER NOT NULL,
      PRIMARY KEY (provider, billing_basis, account_ref, hour_ms)
    )
    """,
    (
        "CREATE INDEX IF NOT EXISTS idx_metered_spend_hourly_prov_hour "
        "ON metered_spend_hourly(provider, hour_ms)"
    ),
    """
    CREATE TABLE IF NOT EXISTS metered_spend_meta (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    )
    """,
)

_CALL_COLUMNS = (
    "ts_ms",
    "session_id",
    "provider",
    "model_id",
    "ok",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "context_tokens",
    "cost_micro",
    "cost_known",
    *(f"c_{key}" for key in COMPONENT_KEYS),
    "cache_write_1h_tokens",
    "openai_long_context",
    "openai_service_tier",
    "request_id",
    "parent_session_id",
    "purpose",
    "duration_ms",
    "ttft_ms",
    "first_reasoning_ms",
    "preparation_ms",
    "outcome",
    "usage_reported",
    *_DECODE_MEASURE_COLUMNS,
    "billing_basis",
    "cost_source",
    "cache_miss_type",
    "cache_missed_tokens",
    "account_ref",
    "served_model",
    "message_count",
    "prompt_hash",
)

#: Columns added AFTER the first shipped schema. A database created by an older
#: release is missing these, and ``CREATE TABLE IF NOT EXISTS`` will not add a
#: column to an existing table — so ``_connect`` runs an idempotent
#: ``ALTER TABLE ADD COLUMN`` for each on open. ``(name, definition)``; the
#: definition carries the default so old rows read as 0 rather than NULL.
#:
#: This is the SINGLE registry of optional columns (review C2, Option A): the
#: first release had cost absent, and now ``c_images`` (the 9th component) is
#: absent on any DB written before it. Rather than a bespoke ``_NO_COST`` insert
#: variant per absent column — which multiplies combinatorially with the next
#: component added — ``_migrate`` records which of THESE are actually present and
#: the insert/aggregate paths are driven by that set. A column that is in this
#: tuple but missing from the table is simply dropped from the insert and read
#: as 0 in the aggregate, giving every optional column the same "analytics must
#: never break a turn" guarantee the cost columns already had.
_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("cost_micro", "INTEGER NOT NULL DEFAULT 0"),
    ("cost_known", "INTEGER NOT NULL DEFAULT 0"),
    # Old rows keep their image tokens baked into the conversation/tool_results
    # estimates they were recorded with (forward-fill, same philosophy as the
    # rollup tables). After this ALTER they read ``c_images=0`` rather than
    # being re-apportioned — we cannot honestly unbake a historical estimate.
    ("c_images", "INTEGER NOT NULL DEFAULT 0"),
    # Rows recorded before the Anthropic 1h TTL shipped were all 5m writes, so
    # 0 here is the truth for them, not a placeholder.
    ("cache_write_1h_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("openai_long_context", "INTEGER NOT NULL DEFAULT 0"),
    ("openai_service_tier", "TEXT"),
    ("request_id", "TEXT NOT NULL DEFAULT ''"),
    ("parent_session_id", "TEXT NOT NULL DEFAULT ''"),
    ("purpose", "TEXT NOT NULL DEFAULT 'unknown'"),
    ("duration_ms", "REAL NOT NULL DEFAULT -1"),
    ("ttft_ms", "REAL NOT NULL DEFAULT -1"),
    # How long after the stream started the model's FIRST reasoning fragment
    # arrived, or -1 when the turn never reasoned at all. Its own column rather
    # than a refinement of ``ttft_ms``: the two measure different waits on the
    # same call (first thing the model said vs first thing the user could see),
    # and 86.5% of deepseek-flash turns reason, so this is the wait the operator
    # actually sits through on the first visible motion of a reasoning model.
    # ``ttft_ms`` keeps its name and meaning untouched so historical comparisons
    # survive. A turn that never reasoned reads -1 — the same "no sample"
    # sentinel as its neighbours, never a fabricated 0 ms.
    ("first_reasoning_ms", "REAL NOT NULL DEFAULT -1"),
    ("preparation_ms", "REAL NOT NULL DEFAULT -1"),
    ("outcome", "TEXT NOT NULL DEFAULT 'unknown'"),
    ("usage_reported", "INTEGER NOT NULL DEFAULT 1"),
    # The decode-rate measures. 0 is "no window", not "-1": the timing columns
    # above are never summed, while these three are, so a -1 would be folded
    # into the total and corrupt it. The count is what disambiguates unknown
    # from a measured zero, exactly as ``cost_known_calls`` does for
    # ``cost_micro``.
    #
    # FORWARD-FILL, said out loud as every schema addition here says it: every
    # row recorded before this release reads 0/0/0, which is UNKNOWN rather than
    # a measured zero, and no history can be recovered — the window was never
    # observed, and deriving one as ``duration_ms - ttft_ms`` is measurably
    # broken (it misses the reasoning phase and collapses on one-frame
    # responses). The wall rate covers the existing ledger instead.
    ("decode_us", "INTEGER NOT NULL DEFAULT 0"),
    ("decode_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("decode_calls", "INTEGER NOT NULL DEFAULT 0"),
    # The inference billing labels (PR-3, design §3.4). Old rows read the
    # DEFAULTS — ``not_tracked``/``none`` — which is the truth about them: no
    # basis was ever recorded, and a historic row must not be retro-labelled
    # from a mapping that did not exist when it was written.
    ("billing_basis", "TEXT NOT NULL DEFAULT 'not_tracked'"),
    ("cost_source", "TEXT NOT NULL DEFAULT 'none'"),
    # Anthropic cache diagnostics: WHY a call's prompt prefix diverged from the
    # conversation's previous request (``system_changed``, ``tools_changed``,
    # ``messages_changed``, ...), plus the API's estimate of the input tokens
    # that divergence cost, or the non-break states ``baseline`` / ``unchanged``
    # / ``pending``. '' = not diagnosed, which is the truth for every row
    # recorded before this column and for every non-Anthropic call. Raw-ledger
    # only (same scope as ``cache_write_1h_tokens``): it explains individual
    # cache writes, and summing a reason across days answers nothing a GROUP BY
    # over the 90-day ledger cannot.
    ("cache_miss_type", "TEXT NOT NULL DEFAULT ''"),
    ("cache_missed_tokens", "INTEGER NOT NULL DEFAULT 0"),
    # Opaque id of the ACCOUNT that served the call (``Usage.account_ref``).
    # NULL, not '': unknown is a different fact from "an account whose id is
    # empty", and every row recorded before this column, every env-credential
    # call and every unstamped stream is unknown. Raw-ledger only, like the
    # cache diagnostics: the rollups have no ALTER-free way to take a new
    # dimension, and per-account questions are GROUP BYs over this window.
    ("account_ref", "TEXT"),
    # What the provider actually served, and what it was given. Both were
    # unanswerable after the fact before these columns: ``model_id`` is the
    # REQUESTED route (an aggregator's ``auto`` can be answered by any family),
    # and no byte-exact assembled prompt survived anywhere, so "which family
    # answered?" and "was this the right context?" had no evidence at all.
    #
    # FORWARD-FILL, said out loud as every addition here says it: every row
    # recorded before this release reads '' / 0 / '' -- NOT RECORDED, never a
    # claim that the wire named no model or that the request was empty (no real
    # call composes zero messages). Nothing can be recovered for them; the
    # stream that carried the slug is long gone.
    #
    # ``prompt_hash`` is a one-way sha256 over the composed request (see
    # ``analytics.model.request_fingerprint``): a COMPARISON key, not a body.
    # It must never be turned into a prompt log -- the digest is what makes
    # storing a request fingerprint safe at all.
    ("served_model", "TEXT NOT NULL DEFAULT ''"),
    ("message_count", "INTEGER NOT NULL DEFAULT 0"),
    ("prompt_hash", "TEXT NOT NULL DEFAULT ''"),
)

#: Columns added to the ``session_daily`` ROLLUP after it first shipped, in the
#: same ``(name, definition)`` shape as ``_MIGRATION_COLUMNS`` and for the same
#: reason: ``CREATE TABLE IF NOT EXISTS`` cannot add a column to a table that
#: already exists, so an existing ledger keeps the older shape until an explicit
#: ``ALTER`` runs. Until this release the rollup tables had NO ALTER path at all
#: and the shape guard was written to fail closed instead (see the guard in
#: ``_migrate``); the decode measures are the first columns that need one.
#:
#: WHY A FAILED ALTER IS SAFE. ``_migrate_session_daily`` swallows a failure and
#: logs it, exactly as the ``calls`` ALTERs do. The table then still lacks the
#: columns, and the shape guard's superset test turns that into
#: ``_has_session_daily = False`` — the rollup write path switches off, the
#: ledger keeps recording, and every read takes the slower ledger path. Slow,
#: never wrong, and ``last_aggregate_refusal`` names the reason.
_SESSION_DAILY_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("decode_us", "INTEGER NOT NULL DEFAULT 0"),
    ("decode_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("decode_calls", "INTEGER NOT NULL DEFAULT 0"),
)

#: Indexes over OPTIONAL columns, created after ``_migrate`` rather than in
#: ``_SCHEMA``. They cannot live in the schema script: ``executescript`` runs it
#: as one unit BEFORE the ALTERs, so on a ledger written by a release that
#: predates the column, ``CREATE INDEX ... ON calls(parent_session_id)`` raises
#: "no such column" and aborts the REST of the script — losing the rollup tables
#: and latching ``_broken`` for the process. Verified against a pre-column DB.
#:
#: ``idx_calls_parent`` is load-bearing for the subagent rollup: without it a
#: recursive subtree walk is a full scan (measured 154 ms on a 475k-row ledger
#: vs 1.03 ms with it), which is the difference between a viable ``/session``
#: tree total and an unviable one. It is NOT free: building it over an existing
#: 475k-row ledger costs a ONE-TIME ~677 ms stall on the first open after
#: upgrade and ~4.9 MB of file growth (82.2 -> 87.1 MB). That stall lands on
#: the recorder's background thread in the normal path, and buys every later
#: report a two-orders-of-magnitude faster walk, so it is paid once and
#: deliberately.
_OPTIONAL_INDEXES: tuple[tuple[str, str], ...] = (
    (
        "parent_session_id",
        "CREATE INDEX IF NOT EXISTS idx_calls_parent ON calls(parent_session_id)",
    ),
)

#: Indexes on tables OTHER than ``calls``, created next to ``_OPTIONAL_INDEXES``
#: and for the same reason: keeping them out of ``_SCHEMA`` means a failure here
#: costs the index alone, where a raising statement inside ``executescript``
#: aborts the REST of that script — losing the rollup tables and latching
#: ``_broken`` for the process. They are unconditional (the table is created in
#: ``_SCHEMA`` immediately above), so unlike ``_OPTIONAL_INDEXES`` there is no
#: column to gate on. ``session`` serves the per-session report rollup;
#: ``ts_ms`` serves ``prune``'s retention delete.
_TABLE_INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_tool_calls_session ON tool_calls(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_tool_calls_ts ON tool_calls(ts_ms)",
)

#: THE parent-edge rule, as one SQL expression, used by every surface that
#: derives session parentage. It exists as a single constant because the two
#: surfaces previously encoded DIFFERENT rules and could therefore disagree
#: about the same session — which is the exact defect this whole rollup was
#: written to eliminate, so letting it back in through two spellings of
#: "who is the parent" would be self-defeating (review F1).
#:
#: Read it inside-out. ``NULLIF(parent_session_id, '')`` discards the "no
#: parent" sentinel (the column is ``NOT NULL DEFAULT ''``); the outer
#: ``NULLIF(..., session_id)`` discards a SELF edge, of which the ledger holds
#: 224 real rows from a degenerate empty id. Both must be discarded BEFORE the
#: ``MAX``, not after it: a plain ``MAX(parent_session_id)`` over a session that
#: has both a real parent and a self row returns whichever id sorts larger, so a
#: real edge is lost whenever the session's own id happens to sort above its
#: parent's. That is a lexical coin-flip, not a rule.
#:
#: ``MAX`` still picks one parent when a session genuinely carries rows under
#: two different parents. That is a deliberate, DOCUMENTED tie-break rather than
#: an oversight: the per-session table must keep summing to the headline total
#: printed above it, and a child credited to two parents is counted twice. The
#: ledger has zero such sessions today (verified), and both surfaces now resolve
#: the tie identically, which is the property that matters — they agree.
#:
#: Measured on the 475k-row ledger: this expression costs 201 ms against 191 ms
#: for the bare ``MAX`` in ``aggregate``'s existing GROUP BY (~10 ms, on a
#: worker thread), and yields the identical 467 edges on today's data.
_PARENT_EDGE_SQL = "MAX(NULLIF(NULLIF(parent_session_id, ''), session_id))"

#: The names in ``_MIGRATION_COLUMNS`` as a set, for the "is this column optional
#: (i.e. possibly absent on an old DB)?" test. A column NOT in here — the base
#: token columns and the original eight ``c_*`` components — is present on every
#: DB that has ever existed and is never dropped from a query.
_OPTIONAL_COLUMN_NAMES: frozenset[str] = frozenset(name for name, _ in _MIGRATION_COLUMNS)

#: The all-columns insert, used when the DB has every optional column (a fresh DB
#: always does). ``_migrate`` narrows this to the present columns per DB.
_INSERT_SQL = (
    f"INSERT INTO calls ({', '.join(_CALL_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _CALL_COLUMNS)})"
)

#: Columns of one channel-call row, in the order the writer passes them.
#: ``updated_at_ms`` is stamped by the store, so the tuple the recorder carries
#: ends one short of this list — primitives only, because the producer is the
#: session (through the recorder queue), which has no analytics import.
_CHANNEL_COLUMNS = (
    "record_id",
    "rev",
    "ts_ms",
    "session_id",
    "parent_session_id",
    "channel",
    "provider",
    "model_id",
    "units",
    "unit",
    "amount_micro",
    "billing_basis",
    "cost_source",
    "price_version",
    "status",
    "request_id",
    "updated_at_ms",
)
_CHANNEL_INSERT_SQL = (
    f"INSERT INTO channel_calls ({', '.join(_CHANNEL_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _CHANNEL_COLUMNS)})"
)
_CHANNEL_UPDATE_SQL = (
    "UPDATE channel_calls SET rev = ?, ts_ms = ?, session_id = ?, "
    "parent_session_id = ?, channel = ?, provider = ?, model_id = ?, "
    "units = ?, unit = ?, amount_micro = ?, billing_basis = ?, "
    "cost_source = ?, price_version = ?, status = ?, request_id = ?, "
    "updated_at_ms = ? WHERE record_id = ?"
)
#: The accumulate-upsert both channel rollups share. Every measure is summed on
#: conflict (``x = x + excluded.x``), so a rev upgrade applies a DELTA by
#: passing new-minus-old as the values — the one correctness-sensitive SQL path
#: in this feature (design §3.4, risk 5).
_CHANNEL_ROLLUP_UPSERT = (
    "INSERT INTO {table} ({key_col}, channel, provider, model, billing_basis, "
    "units, amount_micro, calls, known_calls, updated_at_ms) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT({key_col}, channel, provider, model, billing_basis) DO UPDATE SET "
    "units = units + excluded.units, "
    "amount_micro = amount_micro + excluded.amount_micro, "
    "calls = calls + excluded.calls, "
    "known_calls = known_calls + excluded.known_calls, "
    "updated_at_ms = excluded.updated_at_ms"
)


#: The cross-channel reporting view: ``calls`` mapped to
#: ``channel='inference'`` UNION ALL ``channel_calls``, one column shape so a
#: reader can query "all spend" without knowing which table a row lives in.
#: Inference ``billing_basis``/``cost_source`` come from the calls ledger's OWN
#: two columns (this slice); a row written before them — or a database migrated
#: forward — reads the ALTER defaults ``not_tracked``/``none``, which is the
#: truth about it rather than a retro-label. Because a VIEW has no ALTER path,
#: this definition is re-created WHENEVER the stored one differs
#: (``_view_sql_is_current`` — not on every open, which cost a write lock per
#: launch and grew pinned WALs before round 2, M-2), so the
#: updated shape is picked up without a migration.
#: ``amount_micro`` is NULL when ``cost_known = 0``: the calls ledger's ``0``
#: for an unpriced call is exactly the fabricated zero the channel side
#: refuses, and the view must not launder it into a real-looking amount.
def _view_sql_is_current(stored: str) -> bool:
    """Whether ``sqlite_master``'s stored view text is today's definition.

    Whitespace-insensitive by necessity: SQLite stores the statement with its
    own leading/trailing line breaks trimmed, so a byte comparison would see a
    difference on the very first open and re-create the view — the write this
    guard exists to avoid.
    """
    return re.sub(r"\s+", " ", stored).strip() == re.sub(r"\s+", " ", _SPEND_ALL_VIEW_SQL).strip()


_SPEND_ALL_VIEW_SQL = """
CREATE VIEW spend_all AS
SELECT
  'inference:' || id AS record_id,
  0 AS rev,
  ts_ms,
  session_id,
  parent_session_id,
  'inference' AS channel,
  provider,
  model_id,
  1 AS units,
  'calls' AS unit,
  CASE WHEN cost_known = 1 THEN cost_micro ELSE NULL END AS amount_micro,
  billing_basis,
  cost_source,
  '' AS price_version,
  CASE WHEN ok = 1 THEN 'ok' ELSE 'failed' END AS status,
  request_id
FROM calls
UNION ALL
SELECT record_id, rev, ts_ms, session_id, parent_session_id, channel, provider,
       model_id, units, unit, amount_micro, billing_basis, cost_source,
       price_version, status, request_id
FROM channel_calls
"""

#: The measure columns a rollup row accumulates. Every one is summed on
#: conflict, so an upsert is a pure ``x = x + excluded.x`` accumulate and N
#: processes incrementing the same (day, model) never lose an update — the
#: multi-``lop`` reality this store is built for. ``calls`` and ``cost_known``
#: are counts (1 per row here); the token/cost fields carry the call's amounts.
_ROLLUP_MEASURE_COLUMNS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "context_tokens",
    "cost_micro",
    "cost_known",
    "calls",
)


def _rollup_upsert_sql(table: str, key: str) -> str:
    """The accumulate-upsert for one rollup table, keyed on ``(key, model)``.

    ``INSERT ... ON CONFLICT DO UPDATE SET x = x + excluded.x`` so concurrent
    writers merge losslessly without application locking (WAL + busy_timeout
    serialise the physical write; the accumulate makes the logical result
    order-independent). ``updated_at_ms`` takes the newest writer's clock so a
    reader can tell a live bucket from a stale one. Built from
    ``_ROLLUP_MEASURE_COLUMNS`` so the daily and monthly statements cannot
    drift apart.
    """
    cols = (key, "model", *_ROLLUP_MEASURE_COLUMNS, "updated_at_ms")
    placeholders = ", ".join("?" for _ in cols)
    accumulate = ", ".join(f"{c} = {c} + excluded.{c}" for c in _ROLLUP_MEASURE_COLUMNS)
    return (
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT({key}, model) DO UPDATE SET {accumulate}, "
        "updated_at_ms = excluded.updated_at_ms"
    )


class SessionDailyPlan(NamedTuple):
    """What one backfill pass should derive, and in which mode.

    ``days`` is newest-first and already capped by ``max_days``. ``mode`` is
    ``"rebucket"`` when the rollup's buckets were labelled in a zone the process
    is no longer in, which is a different job: every day the ledger can still
    answer is re-labelled, and the pass may only publish the new zone once the
    WHOLE span is re-derived (a partial re-label would leave one table holding
    buckets from two zones while the meta named one). ``recent_count`` is how
    many leading days exist to heal a stale writer's hole, so a pass that did not
    get through them must not record the frontier as covered.
    """

    days: list[str]
    mode: str
    recent_count: int


_DAILY_UPSERT_SQL = _rollup_upsert_sql("usage_daily", "day")
_MONTHLY_UPSERT_SQL = _rollup_upsert_sql("usage_monthly", "month")

#: The measure columns ``session_daily`` accumulates. ``ok`` and ``calls`` are
#: counts (1 per row), the token/cost fields carry the call's amounts, the nine
#: ``c_*`` sums are the estimated component split, and the three decode measures
#: close the tuple. Kept as one tuple so the upsert, the re-derive and the read
#: projection cannot drift apart.
_SESSION_DAILY_MEASURE_COLUMNS: tuple[str, ...] = (
    "ok",
    *_ROLLUP_MEASURE_COLUMNS,
    *(f"c_{key}" for key in COMPONENT_KEYS),
    # APPENDED, after the component block, and that position is a contract
    # rather than an aesthetic: ``_session_daily_rows`` writes these by literal
    # index and ``_aggregate_from_row`` reads them by literal index, so an
    # insert anywhere above would silently shift a component's estimate into a
    # rate total. Appending is also what keeps this projection, the ledger's
    # (``_ledger_aggregate``/``session_report``) and the test oracle agreeing,
    # because all of them feed that one row-to-result translation.
    #
    # This ONE tuple drives ``_SESSION_DAILY_UPSERT_SQL`` and
    # ``_SESSION_DAILY_REDERIVE_SQL``, so a re-derived day (the rebucket repair)
    # sums these from ``calls`` exactly as an accumulated day folded them — a
    # zone change cannot make a rate disagree with itself.
    *_DECODE_MEASURE_COLUMNS,
)

_SESSION_DAILY_INSERT_COLUMNS: tuple[str, ...] = (
    "day",
    "session_id",
    "provider",
    "parent_session_id",
    *_SESSION_DAILY_MEASURE_COLUMNS,
    "max_ts_ms",
    "updated_at_ms",
)

#: The accumulate-upsert for ``session_daily``, in the ledger's own transaction.
#:
#: Two columns are NOT plain accumulates, and both are load-bearing:
#:
#: ``parent_session_id`` — SQLite's multi-argument ``MAX()`` returns NULL when
#: ANY argument is NULL, unlike the aggregate, which ignores NULLs. So a plain
#: ``MAX(old, excluded)`` DROPS a real edge the moment either side is NULL: the
#: sequence ``MAX(NULL, 'aa')`` then ``MAX('aa', NULL)`` leaves NULL. That would
#: re-create the F1 defect ``_PARENT_EDGE_SQL`` exists to prevent (two surfaces
#: disagreeing about who a session's parent is). The COALESCE form below is the
#: NULL-safe combine: both NULL -> NULL, one set -> that one, both set -> the
#: lexical max, which is exactly what the aggregate ``MAX`` over all rows gives.
#:
#: ``max_ts_ms`` — a scalar MAX over two NOT NULL integers, which is safe and is
#: what the read's in-sync gate compares against ``MAX(calls.ts_ms)``.
_SESSION_DAILY_UPSERT_SQL = (
    f"INSERT INTO session_daily ({', '.join(_SESSION_DAILY_INSERT_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _SESSION_DAILY_INSERT_COLUMNS)}) "
    "ON CONFLICT(day, session_id, provider) DO UPDATE SET "
    + ", ".join(f"{col} = {col} + excluded.{col}" for col in _SESSION_DAILY_MEASURE_COLUMNS)
    + ", max_ts_ms = MAX(max_ts_ms, excluded.max_ts_ms)"
    + ", parent_session_id = MAX("
    "COALESCE(session_daily.parent_session_id, excluded.parent_session_id), "
    "COALESCE(excluded.parent_session_id, session_daily.parent_session_id))"
    + ", updated_at_ms = excluded.updated_at_ms"
)

#: Meta keys for ``session_daily_meta``. Named constants because the writer, the
#: backfill, the prune and the read gate all have to agree on the spelling.
_SESSION_DAILY_META_COVERED = "covered_from_day"
_SESSION_DAILY_META_LEDGER_WHOLE = "ledger_whole_from_day"
_SESSION_DAILY_META_ZONE = "zone"
#: The newest day the last completed pass looked at. The next pass re-derives
#: everything from here forward, which is the whole range a stale (pre-rollup)
#: writer can have added rows to — see ``session_daily_worklist``.
_SESSION_DAILY_META_LAST_SWEEP = "last_sweep_day"

#: Monotone (downwards) coverage write, used by the backfill after each committed
#: day. ``MIN`` is what makes a pass resumable and a re-run harmless: a pass that
#: re-derives an already-covered day cannot raise the watermark, and a pass that
#: derives a day one older than the frontier lowers it by exactly one day.
_SESSION_DAILY_COVERAGE_SQL = (
    "INSERT INTO session_daily_meta(key, value) VALUES(?, ?) "
    "ON CONFLICT(key) DO UPDATE SET value = MIN(value, excluded.value)"
)

#: First-writer-wins meta write, used for the zone (and by the prune, which only
#: ever RAISES the ledger-whole watermark, via ``_SESSION_DAILY_RAISE_SQL``).
_SESSION_DAILY_INSERT_META_SQL = (
    "INSERT INTO session_daily_meta(key, value) VALUES(?, ?) " "ON CONFLICT(key) DO NOTHING"
)

#: Monotone (upwards) watermark write: the prune uses it for
#: ``ledger_whole_from_day``, which may only ever move forward as the ledger's
#: bottom moves forward.
_SESSION_DAILY_RAISE_SQL = (
    "INSERT INTO session_daily_meta(key, value) VALUES(?, ?) "
    "ON CONFLICT(key) DO UPDATE SET value = MAX(value, excluded.value)"
)

#: Unconditional meta write, for the state a caller has just recomputed and must
#: be able to move in EITHER direction: the zone re-label publishes both the new
#: zone name and the new coverage floor in one transaction.
_SESSION_DAILY_SET_META_SQL = (
    "INSERT INTO session_daily_meta(key, value) VALUES(?, ?) "
    "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
)


#: The upper bound for an unbounded window's ledger count: an index range the
#: SQLite planner treats as "everything", without making the comparison
#: asymmetric (both sides must cover the same rows for the check to mean
#: anything).
_UNBOUNDED_MS = 2**63 - 1


def _days_descending(floor: str, top: str, *, only: Sequence[str] | None = None) -> list[str]:
    """Local days from ``top`` down to ``floor`` inclusive, newest first.

    An empty list when the range is inverted (a clock that moved backwards leaves
    a recorded frontier newer than today), and ``only`` filters to a given set
    while keeping this function's order, which is what lets the worklist build
    "the recent window, then the walk below it" and still hand back one sorted
    list.
    """
    wanted = None if only is None else set(only)
    out: list[str] = []
    day = top
    while day >= floor:
        if wanted is None or day in wanted:
            out.append(day)
        day = _day_shift(day, -1)
    return out


def _session_daily_rederive_sql() -> str:
    """The whole-day rebuild of ``session_daily`` from the ledger.

    One statement per day, in the backfill's ``BEGIN IMMEDIATE`` transaction:
    the day's buckets are dropped and recomputed from ``calls``. Buckets, not
    rows: the SELECT groups at the table's own grain, and the parent edge comes
    from ``_PARENT_EDGE_SQL`` — the shared rule — so a re-derived day and an
    accumulated day are the same value, not merely a similar one.

    Placeholders, in order: the day sting, ``updated_at_ms``, and the day's
    ``[start_ms, end_ms)`` bounds.
    """
    measures = ", ".join(
        # ``calls`` is a COUNT on this side: the ledger has one ROW per call where
        # the bucket has a accumulated count column, and the ledger table is
        # itself called ``calls``, so a bare ``SUM(calls)`` would be a no-such-
        # column error rather than a mistake anyone could read.
        "COUNT(*)" if col == "calls" else f"SUM({col})"
        for col in _SESSION_DAILY_MEASURE_COLUMNS
    )
    columns = ", ".join(_SESSION_DAILY_INSERT_COLUMNS)
    return (
        f"INSERT INTO session_daily ({columns}) "
        f"SELECT ?, session_id, provider, {_PARENT_EDGE_SQL}, {measures}, "
        "MAX(ts_ms), ? FROM calls WHERE ts_ms >= ? AND ts_ms < ? "
        "GROUP BY session_id, provider"
    )


_SESSION_DAILY_REDERIVE_SQL = _session_daily_rederive_sql()

#: The measure sums ``session_daily``'s READ projects. Positionally identical to
#: ``_aggregate_from_row``'s contract: ``calls`` first (it takes COUNT(*)'s
#: place), then ok, the six token sums, the two cost sums, then the components,
#: then the three decode sums — the same order
#: ``_SESSION_DAILY_MEASURE_COLUMNS`` appends them in, which is why it is stated
#: here as well as there.
_SESSION_DAILY_READ_SUMS = (
    "SUM(calls)",
    "SUM(ok)",
    "SUM(input_tokens)",
    "SUM(output_tokens)",
    "SUM(cache_read_tokens)",
    "SUM(cache_write_tokens)",
    "SUM(reasoning_tokens)",
    "SUM(context_tokens)",
    "SUM(cost_micro)",
    "SUM(cost_known)",
    *(f"SUM(c_{key})" for key in COMPONENT_KEYS),
    *(f"SUM({name})" for name in _DECODE_MEASURE_COLUMNS),
)
_SESSION_DAILY_READ_COLUMNS_SQL = ", ".join(_SESSION_DAILY_READ_SUMS)

#: The rollup measure columns selected/summed by the read API, in the order
#: :class:`UsagePeriod` consumes them. One list so the SELECT projection and the
#: dataclass construction cannot fall out of step.
_ROLLUP_READ_COLUMNS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "context_tokens",
    "cost_micro",
    "cost_known",
    "calls",
)


def default_db_path() -> Path:
    """The shared analytics database, next to the other per-user stores."""
    return config_dir() / "analytics.db"


def _component_split(snapshot: CallSnapshot) -> dict[str, int]:
    """The ESTIMATED component split for one call, computed once per snapshot.

    Computed in the writer, against the authoritative ``context_tokens`` — never
    on the event loop. Split out of ``_row_values`` so the ledger row and the
    ``session_daily`` buckets are fed the SAME apportionment rather than each
    recomputing it (and, more importantly, so they cannot disagree).
    """
    return apportion_components(snapshot.component_chars, snapshot.context_tokens)


def _row_values(
    snapshot: CallSnapshot,
    cost_micro: int,
    cost_known: bool,
    components: dict[str, int],
) -> tuple[Any, ...]:
    """A snapshot as the positional tuple ``_INSERT_SQL`` expects.

    ``components`` is passed in already apportioned (see ``_component_split``)
    so the ledger row and the rollup buckets share one split. A call the
    provider gave no context total for stores 0s for every component, which
    reads as "unknown" rather than a fabricated breakdown.

    ``cost_micro``/``cost_known`` are passed in already priced (once per
    snapshot in ``record_batch``) rather than priced here, so the same figure
    feeds this ledger row AND the rollup rows without calling the potentially
    cold ``resolve_model_info`` twice for one call.
    """
    return (
        snapshot.ts_ms,
        snapshot.session_id,
        snapshot.provider,
        snapshot.model_id,
        1 if snapshot.ok else 0,
        snapshot.input_tokens,
        snapshot.output_tokens,
        snapshot.cache_read_tokens,
        snapshot.cache_write_tokens,
        snapshot.reasoning_tokens,
        snapshot.context_tokens,
        int(cost_micro),
        1 if cost_known else 0,
        *(components[key] for key in COMPONENT_KEYS),
        snapshot.cache_write_1h_tokens,
        int(snapshot.openai_long_context),
        snapshot.openai_service_tier,
        snapshot.request_id,
        snapshot.parent_session_id,
        snapshot.purpose,
        snapshot.duration_ms,
        snapshot.ttft_ms,
        snapshot.first_reasoning_ms,
        snapshot.preparation_ms,
        snapshot.outcome,
        int(snapshot.usage_reported),
        snapshot.decode_us,
        snapshot.decode_tokens,
        snapshot.decode_calls,
        snapshot.billing_basis,
        snapshot.cost_source,
        snapshot.cache_miss_type,
        int(snapshot.cache_missed_tokens),
        snapshot.account_ref,
        snapshot.served_model,
        int(snapshot.message_count),
        snapshot.prompt_hash,
    )


def _rollup_model_key(snapshot: CallSnapshot) -> str:
    """The (day/month, model) dimension for a snapshot's rollup rows.

    The FINEST model identity the snapshot carries — ``provider/model_id`` —
    because cost depends entirely on it, a session can switch models mid-life,
    and subagents routinely run on a different model from the parent, so
    collapsing to the provider would throw away exactly the per-model
    attribution the time-series view exists to show. Falls back to the bare
    provider when a model id is absent (never expected on a real call, but a
    rollup key must not be empty), matching the ``calls`` ledger which stores
    both fields separately.
    """
    provider = (snapshot.provider or "").strip()
    model_id = (snapshot.model_id or "").strip()
    if provider and model_id:
        return f"{provider}/{model_id}"
    return model_id or provider


def _local_day_month(ts_ms: int) -> tuple[str, str]:
    """``(local YYYY-MM-DD, local YYYY-MM)`` for an epoch-ms timestamp.

    LOCAL time, not UTC: a single-machine tool's "today" is the user's
    wall-clock day (see the schema comment). ``datetime.fromtimestamp`` with no
    tz argument converts using the system local zone, which is the same clock
    ``ts_ms`` was stamped from.
    """
    moment = datetime.fromtimestamp(ts_ms / 1000.0)
    return moment.strftime("%Y-%m-%d"), moment.strftime("%Y-%m")


def _local_zone_key() -> str:
    """A STABLE name for the zone this process buckets days in.

    The rollup's ``zone`` meta value exists so a read can refuse when the
    machine's zone has changed since the buckets were labelled (travel, or a
    laptop whose offset rule differs) — see ``AnalyticsStore._session_daily_window``.
    The comparison is only useful if the name does not change on its own, so
    this deliberately does NOT use ``tzname()``: that returns the DST-specific
    ABBREVIATION (``EDT`` in July, ``EST`` in January), and a zone that flips
    abbreviation twice a year would refuse the fast path for half of it.

    Order: ``TZ`` when the user set it (it is what ``localtime`` resolves
    through), then the IANA key behind ``/etc/localtime`` (``America/Toronto``
    from ``/var/db/timezone/zoneinfo/America/Toronto`` on macOS,
    ``/usr/share/zoneinfo/Europe/London`` on Linux), then the abbreviation as a
    last resort. The fallback is the DST-sensitive one and that is accepted:
    a name that changes costs the fast path (slow), never a wrong number.

    **Windows takes the registry rather than falling through to that
    fallback.** There is no ``/etc/localtime`` to read, and ``os.path.realpath``
    does not raise for a missing path — it returns it unchanged — so the probe
    below silently finds nothing and Windows would ALWAYS land on the
    DST-sensitive abbreviation, losing the fast path for half of every year.
    ``TimeZoneKeyName`` is the stable name Windows keeps for exactly this
    purpose (``Eastern Standard Time`` all year, unlike ``tzname()``). A
    registry read that fails — an unreadable or absent key, a stripped-down
    image — falls through to the same accepted fallback, so this cannot make
    the key worse than it is today.
    """
    env_zone = os.environ.get("TZ", "").strip()
    if env_zone:
        return env_zone
    if os.name == "nt":
        windows_zone = _windows_zone_key()
        if windows_zone:
            return windows_zone
    try:
        target = os.path.realpath("/etc/localtime")
        marker = "zoneinfo/"
        index = target.find(marker)
        if index >= 0:
            name = target[index + len(marker) :]
            if name:
                return name
    except OSError:
        pass
    try:
        return datetime.now().astimezone().tzname() or ""
    except Exception:  # noqa: BLE001 — an unresolvable zone is an empty key
        return ""


def _windows_zone_key() -> str | None:
    """Windows' stable zone name from the registry, or ``None`` if it is unreadable.

    ``TimeZoneKeyName`` is the name Windows keeps for exactly this purpose
    (``Eastern Standard Time`` all year, unlike the DST-sensitive
    ``tzname()``). Split out from :func:`_local_zone_key` so it can be
    exercised off Windows at all: the branch is one registry read and nothing
    else, so injecting a stand-in ``winreg`` exercises the real call shape
    rather than a re-implementation of it.

    Every failure is ``None`` rather than an exception — an absent or
    unreadable key on a stripped-down image must fall through to the caller's
    documented fallback, never turn a day bucket into a crash. ``ImportError``
    is caught with ``OSError`` for the same reason the broader guard exists
    elsewhere in this tree: off Windows there is no ``winreg`` to import, and
    this function is reachable in a test that does not share the platform.
    """
    try:
        import winreg

        # ``# type: ignore`` on the attribute accesses, matching
        # ``helpers.py``'s Windows registry block: ``winreg`` has no stubs the
        # checker resolves off Windows, and the guarded import is the reason
        # this is safe rather than the reason to skip the check.
        with winreg.OpenKey(  # type: ignore
            winreg.HKEY_LOCAL_MACHINE,  # type: ignore
            r"SYSTEM\CurrentControlSet\Control\TimeZoneInformation",
        ) as key:
            name = winreg.QueryValueEx(key, "TimeZoneKeyName")[0]  # type: ignore
    except (ImportError, OSError):
        return None
    return name if isinstance(name, str) and name else None


def _local_day_bounds_ms(day: str) -> tuple[int, int]:
    """``[start_ms, end_ms)`` of a local ``YYYY-MM-DD`` day, DST-correct.

    The inverse of :func:`_local_day_month`, and it has to be computed per day
    rather than from a fixed day length: a DST transition makes a local day 23
    or 25 hours, so the ledger rows belonging to one bucket are not a
    ``86_400_000``-wide slice of ``ts_ms``. A naive local ``datetime``'s
    ``.timestamp()`` resolves through the same zone rules ``fromtimestamp``
    uses, so the two directions agree on which day an instant is in.
    """
    start = datetime.strptime(day, "%Y-%m-%d")
    end = start + timedelta(days=1)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


def _day_shift(day: str, days: int) -> str:
    """``day`` moved by ``days`` local calendar days (negative moves back).

    Calendar arithmetic on the date, not the timestamp, so it never lands at
    23:00 of the wrong day across a DST transition.
    """
    return (datetime.strptime(day, "%Y-%m-%d") + timedelta(days=days)).strftime("%Y-%m-%d")


def _is_day_boundary(ts_ms: int) -> bool:
    """Whether ``ts_ms`` is the first instant of a LOCAL day.

    Written as "is this instant the first in its day" rather than "is the clock
    at 0000h", which makes it zone- and DST-agnostic: true for an ordinary
    local midnight, for a DST-shifted midnight, and for the first valid instant
    of a day whose 0000h does not exist — false for everything else. The day
    grain depends on exactly this property, so the read gate is built on it
    instead of on a string comparison that would silently accept 00:00:01.
    """
    return _local_day_month(int(ts_ms))[0] != _local_day_month(int(ts_ms) - 1)[0]


def _parent_edge_for(session_id: str, parent_session_id: str) -> str | None:
    """``_PARENT_EDGE_SQL`` for ONE row, as a Python value (``None`` = no edge).

    The writer accumulates a bucket in Python before the upsert, so it needs
    the rule's per-row half here; the SQL half is applied verbatim by the
    re-derive (``_SESSION_DAILY_REDERIVE_SQL``) so the two entry points cannot
    disagree about which edges count.
    """
    if not parent_session_id or parent_session_id == session_id:
        return None
    return parent_session_id


def _combine_parent_edges(left: str | None, right: str | None) -> str | None:
    """The NULL-safe combine two partial maxima merge with (SQL's MAX(a, b) is not).

    Mirrors the COALESCE form in ``_SESSION_DAILY_UPSERT_SQL`` exactly: both
    empty -> empty, one set -> that one, both set -> the lexical max. The
    property test in ``tests/unit/analytics/test_session_daily_rollup.py`` pins
    that this matches the aggregate ``MAX`` over the union of the two row sets.
    """
    if left is None:
        return right
    if right is None:
        return left
    return left if left >= right else right


def _session_daily_rows(
    snapshots: Sequence[CallSnapshot],
    priced: Sequence[tuple[int, bool]],
    splits: Sequence[dict[str, int]],
    now_ms: int,
) -> list[tuple[Any, ...]]:
    """The ``session_daily`` upsert rows for one batch, one per bucket.

    Accumulated in Python rather than with ``INSERT ... SELECT ... GROUP BY``
    because the write path already holds every value: a batch is a handful of
    snapshots, and grouping here keeps the upsert's measured cost (~tens of
    microseconds over the same transaction's commit) instead of adding a second
    read of the ledger to the highest-volume write path in the repo.

    Buckets are keyed by ``(local day, session_id, provider)``. The parent edge
    is combined as the batch accumulates so a session carrying two distinct
    parents inside one batch still resolves to the same string the aggregate
    ``MAX`` over those rows would give.
    """
    buckets: dict[tuple[str, str, str], dict[str, Any]] = {}
    for snap, (cost_micro, cost_known), components in zip(snapshots, priced, splits):
        day, _ = _local_day_month(int(snap.ts_ms))
        key = (day, snap.session_id, snap.provider)
        bucket = buckets.get(key)
        if bucket is None:
            bucket = {
                "measures": [0] * len(_SESSION_DAILY_MEASURE_COLUMNS),
                "max_ts_ms": 0,
                "parent": None,
            }
            buckets[key] = bucket
        measures = bucket["measures"]
        measures[0] += 1 if snap.ok else 0
        measures[1] += snap.input_tokens
        measures[2] += snap.output_tokens
        measures[3] += snap.cache_read_tokens
        measures[4] += snap.cache_write_tokens
        measures[5] += snap.reasoning_tokens
        measures[6] += snap.context_tokens
        measures[7] += int(cost_micro)
        measures[8] += 1 if cost_known else 0
        measures[9] += 1
        for offset, component in enumerate(COMPONENT_KEYS):
            measures[10 + offset] += components[component]
        # The decode measures, at the indices ``_SESSION_DAILY_MEASURE_COLUMNS``
        # appends them to (after the component block). They are already the
        # ELIGIBILITY-FILTERED values: a call with no measured window carries
        # 0/0/0 on the snapshot, so a bucket's rate can never divide one
        # population's tokens by another population's time.
        decode_base = 10 + len(COMPONENT_KEYS)
        measures[decode_base] += snap.decode_us
        measures[decode_base + 1] += snap.decode_tokens
        measures[decode_base + 2] += snap.decode_calls
        bucket["max_ts_ms"] = max(bucket["max_ts_ms"], int(snap.ts_ms))
        bucket["parent"] = _combine_parent_edges(
            bucket["parent"], _parent_edge_for(snap.session_id, snap.parent_session_id)
        )
    return [
        (
            day,
            session_id,
            provider,
            bucket["parent"],
            *bucket["measures"],
            bucket["max_ts_ms"],
            now_ms,
        )
        for (day, session_id, provider), bucket in buckets.items()
    ]


def _rollup_row_values(
    snapshot: CallSnapshot, bucket: str, cost_micro: int, cost_known: bool
) -> tuple[Any, ...]:
    """A snapshot as the positional tuple a rollup upsert expects.

    ``bucket`` is the day or month string. The tuple order matches
    ``_rollup_upsert_sql``'s column list (bucket, model, then the measures,
    then ``updated_at_ms``). Uses the SAME ``cost_micro``/``cost_known`` the
    ledger row got so the rollup and the raw ledger can never disagree on a
    call's cost; ``cost_known`` is 1/0 so its SUM is the count of priceable
    calls in the bucket.
    """
    return (
        bucket,
        _rollup_model_key(snapshot),
        snapshot.input_tokens,
        snapshot.output_tokens,
        snapshot.cache_read_tokens,
        snapshot.cache_write_tokens,
        snapshot.reasoning_tokens,
        snapshot.context_tokens,
        int(cost_micro),
        1 if cost_known else 0,
        1,
        int(snapshot.ts_ms),
    )


class AnalyticsStore:
    """Append-only ledger of provider calls; every method is exception-safe."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        retention_days: int = DEFAULT_RETENTION_DAYS,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else default_db_path()
        self._retention_ms = max(1, int(retention_days)) * 24 * 60 * 60 * 1000
        #: One connection PER THREAD. SQLite connections are thread-bound, and
        #: this store is touched from two threads by design: the recorder's
        #: writer thread appends rows, and the event loop's thread reads the
        #: aggregate when ``/analytics`` opens. WAL lets those coexist across
        #: separate connections to the same file, so each thread gets its own
        #: rather than sharing one (which raises ``ProgrammingError``) or
        #: serialising every access behind a lock.
        self._local = threading.local()
        #: Set once opening fails, so a broken store stops retrying every call
        #: (a read-only home directory should cost one log line, not one per
        #: provider round trip for the life of the process). Shared across
        #: threads: if the file cannot be opened at all, no thread should keep
        #: trying.
        self._broken = False
        #: Guards the one-time schema creation so two threads opening their
        #: first connections at once do not race on ``executescript``.
        self._init_lock = threading.Lock()
        self._initialized = False
        #: Whether the cost columns exist on THIS database, scoped EXPLICITLY to
        #: ``cost_micro``/``cost_known`` (not "all optional columns present"):
        #: once ``c_images`` joined ``_MIGRATION_COLUMNS`` a blanket check would
        #: conflate "cost present" with "images present" and mislabel a
        #: cost-capable DB. The report reads this to choose ``$—`` vs a real sum.
        self._has_cost = True
        #: Whether ``session_daily`` exists on THIS database, for the same
        #: never-break-a-turn reason the optional columns get: a ledger whose
        #: schema script aborted before reaching the rollup's CREATE TABLE (see
        #: ``_OPTIONAL_INDEXES`` for how that happens) must keep recording calls
        #: rather than failing every batch on a missing table. Absent means the
        #: write path omits the rollup upsert and every read takes the ledger
        #: path, which is today's behaviour exactly.
        self._has_session_daily = True
        #: Whether the CHANNEL tables (``channel_calls``/``channel_daily``/
        #: ``channel_monthly``) actually exist on this database, for the same
        #: never-break-a-turn reason: a schema script that aborted before their
        #: CREATE would otherwise fail every channel batch. Absent means the
        #: write path is skipped (the session journal remains the source of
        #: truth and nothing user-visible breaks).
        self._has_channel_tables = True
        #: Whether the append-only watermark hourly spend rollup tables
        #: (``metered_spend_hourly`` and ``metered_spend_meta``) exist with the
        #: required schema on this database. Never written on the hot call-insert
        #: path; only maintained by ``sweep_metered_spend_hourly`` and ``prune``.
        self._has_metered_spend_hourly = True
        #: Which path the LAST ``aggregate()`` on this instance took: ``"rollup"``
        #: or ``"ledger"`` (``""`` before the first call). A diagnostic seam and
        #: a test seam in one: the gate's refusals are only trustworthy if a
        #: test can see WHICH path ran without timing anything (AGENTS.md
        #: §Timing — assert the structure, not a latency). The refusal itself is
        #: also logged at ``debug`` with its reason, so a permanent fallback on a
        #: real machine is diagnosable rather than invisible.
        self._last_aggregate_source = ""
        #: WHY the last ``aggregate()`` left the fast path, empty when it did not.
        #: Paired with ``_last_aggregate_source`` because "the ledger ran" is not
        #: diagnosable on its own: a permanent refusal and a cold backfill look
        #: identical from the outside, and only the reason says which to fix.
        self._last_aggregate_refusal = ""
        #: Which OPTIONAL columns (``_MIGRATION_COLUMNS``) actually exist on this
        #: DB. A fresh DB has all of them (the ``CREATE TABLE`` includes them); an
        #: old one gets them from ``_migrate``. If a migration ALTER genuinely
        #: fails (a locked/corrupt DB), the absent column is dropped from every
        #: insert and read as 0 in the aggregate rather than being referenced and
        #: failing EVERY write — the generalised C2 "never break a turn" path.
        #: Defaults to all-present; ``_migrate`` narrows it to the truth per DB.
        self._present_optional: frozenset[str] = _OPTIONAL_COLUMN_NAMES
        #: The insert column list + SQL for THIS DB, derived from
        #: ``_present_optional`` in ``_migrate``. ``_insert_indices`` selects the
        #: matching values out of ``_row_values``' full (``_CALL_COLUMNS``-order)
        #: tuple so a missing column is dropped from both the SQL and the row.
        self._insert_indices: tuple[int, ...] = tuple(range(len(_CALL_COLUMNS)))
        self._insert_sql: str = _INSERT_SQL

    @property
    def db_path(self) -> Path:
        """The database file this store resolved to, created or not.

        Public because the RECORDER needs it: the host-wide maintenance
        election is keyed on the store's own root so that a store pointed
        somewhere else (a test's ``tmp_path``, an explicit ``db_path``) elects
        there instead of in the operator's config root. Default resolution is
        ``config_dir() / "analytics.db"``, so for a process's real store the
        parent of this path IS the resolved config root.
        """
        return self._db_path

    # -- connection ----------------------------------------------------------
    @staticmethod
    def _set_wal(conn: sqlite3.Connection) -> None:
        """Switch the journal to WAL, retrying the contended DELETE->WAL step.

        ``busy_timeout`` does NOT cover this statement. Changing the journal
        mode needs an exclusive lock on the database, and SQLite fails that
        acquisition with SQLITE_BUSY immediately instead of invoking the busy
        handler, so the 5s timeout set just above buys nothing here. Measured on
        a fresh database opened simultaneously by 16 processes: 25/320 opens
        raised ``database is locked`` at this statement, and setting
        ``busy_timeout`` first only brought that to 15/320 — reordering alone is
        not a fix. With this bounded retry the same probe reports 0/320.

        Only the FIRST process to reach a fresh file pays anything: once the
        file is in WAL the pragma is a no-op that cannot fail (0/320 failures
        against an already-WAL database), so this loop costs established
        installations nothing.

        A database that stays un-WAL after every attempt is still usable —
        rollback-journal mode serialises writers rather than losing them — so
        this returns quietly rather than raising and disabling the store.
        """
        for attempt in range(_WAL_RETRIES):
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as exc:
                if not _is_lock_error(exc) or attempt == _WAL_RETRIES - 1:
                    logger.debug("analytics: could not enable WAL", exc_info=True)
                    return
                time.sleep(_WAL_RETRY_BACKOFF_S * (attempt + 1))

    def _connect(self) -> sqlite3.Connection | None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        if self._broken:
            return None
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            # 0600 BEFORE sqlite opens it (same rule as auth.db / usage_cache):
            # per-call rows carry session ids and model identifiers, and the
            # connect-then-chmod pattern leaves a world-readable window.
            is_new_db = not self._db_path.exists()
            if is_new_db:
                fd = os.open(self._db_path, os.O_CREAT | os.O_WRONLY, 0o600)
                os.close(fd)
            else:
                try:
                    is_new_db = self._db_path.stat().st_size == 0
                except OSError:
                    is_new_db = False
            conn = sqlite3.connect(str(self._db_path), timeout=5.0)
            # busy_timeout FIRST: it arms SQLite's busy handler for everything
            # that follows, including the schema script below. It is set before
            # the journal-mode switch rather than after it because the switch is
            # the single most lock-contended statement here (see ``_set_wal``).
            conn.execute("PRAGMA busy_timeout=%d" % _BUSY_TIMEOUT_MS)
            if is_new_db:
                # Set INCREMENTAL auto_vacuum BEFORE page 1 / tables are written
                # so brand-new databases can reclaim deleted rows without a
                # full-file VACUUM. Existing databases convert once during
                # ``prune()`` under the disk-headroom guard.
                try:
                    conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
                except sqlite3.OperationalError:
                    logger.debug("analytics: could not set auto_vacuum=INCREMENTAL", exc_info=True)
            self._set_wal(conn)
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA cache_size=-16000")
            conn.execute("PRAGMA temp_store=MEMORY")
            # The retained-WAL bound, on EVERY connection rather than only on the
            # one that wins the hourly maintenance election, because SQLite
            # applies it on whichever connection performs the WAL restart and
            # this file is written by every session on the host (28 processes
            # held it open when the live WAL was measured). Set here it costs one
            # statement per connection -- connections are per-thread and reused,
            # so this is not on any hot path -- and it only ever acts when the
            # file is already larger than the bound. _WAL_SIZE_LIMIT_BYTES has
            # the measurement, and `bound_wal` has the reclaim.
            conn.execute("PRAGMA journal_size_limit=%d" % _WAL_SIZE_LIMIT_BYTES)
            # Schema creation is idempotent (IF NOT EXISTS) but should run once,
            # under a lock, so two threads opening their first connections
            # simultaneously do not both executescript into the same file.
            with self._init_lock:
                conn.executescript(_SCHEMA)
                self._migrate(conn)
                conn.commit()
                if not self._initialized:
                    for path in (
                        self._db_path,
                        self._db_path.with_suffix(self._db_path.suffix + "-wal"),
                        self._db_path.with_suffix(self._db_path.suffix + "-shm"),
                    ):
                        try:
                            os.chmod(path, 0o600)
                        except OSError:
                            pass
                    self._initialized = True
            self._local.conn = conn
            return conn
        except sqlite3.OperationalError as exc:
            # A LOCK failure here is TRANSIENT — another process is opening the
            # same fresh database this instant — so it must NOT latch _broken.
            # Latching it silently zeroed a whole process's analytics for its
            # entire lifetime on a momentary race (#391: one of four parallel
            # writers contributing exactly zero rows). Leaving _broken clear
            # means the next write simply opens again and succeeds.
            if _is_lock_error(exc):
                logger.debug("analytics: %s busy while opening", self._db_path, exc_info=True)
                return None
            logger.debug("analytics: cannot open %s", self._db_path, exc_info=True)
            self._broken = True
            return None
        except Exception:  # noqa: BLE001 — store unavailable = analytics off
            # Anything that is not a lock (a read-only home, a corrupt file, a
            # bad path) IS permanent, and latching stops one log line per
            # provider round trip for the life of the process.
            logger.debug("analytics: cannot open %s", self._db_path, exc_info=True)
            self._broken = True
            return None

    def close(self) -> None:
        """Close THIS thread's connection.

        Per-thread by design (see ``_connect``): a thread closes only its own
        handle. The writer thread's connection is closed when the recorder
        shuts down and calls this from that thread; a reader's connection is
        left to be reclaimed when its thread ends. SQLite forbids closing a
        connection from another thread, so a cross-thread close would raise —
        which is why this only touches the calling thread's handle.
        """
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._local.conn = None

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """Add columns that a database from an older release is missing.

        ``CREATE TABLE IF NOT EXISTS`` never alters an existing table, so a
        ledger written by the token-only release has no ``cost_*`` columns. Add
        each via ``ALTER TABLE ADD COLUMN`` (idempotent: skip the ones already
        present). Old rows take the column default — cost 0, unknown — so a
        pre-cost call reads as "unpriced", never as a confident $0. Called under
        ``_init_lock`` on open; a failure here degrades to the pre-migration
        shape rather than raising, because analytics is never a hard dependency.

        Records which OPTIONAL columns are ACTUALLY present afterward
        (``self._present_optional``) and rebuilds the per-DB insert plan from it:
        if an ALTER failed, that column is dropped from the insert AND read as 0
        in the aggregate, so a missing column cannot fail every write and blank
        the screen (review C2, generalised to every optional column via Option A).
        ``self._has_cost`` is scoped EXPLICITLY to the two cost columns so adding
        ``c_images`` to ``_MIGRATION_COLUMNS`` does not conflate "cost present"
        with "images present".
        """
        try:
            existing = {str(row[1]) for row in conn.execute("PRAGMA table_info(calls)").fetchall()}
        except Exception:  # noqa: BLE001 — an unreadable schema is a no-op migration
            self._has_cost = False
            self._present_optional = frozenset()
            self._has_session_daily = False
            self._rebuild_insert_plan()
            return
        for name, definition in _MIGRATION_COLUMNS:
            if name in existing:
                continue
            try:
                conn.execute(f"ALTER TABLE calls ADD COLUMN {name} {definition}")
                existing.add(name)
            except Exception:  # noqa: BLE001 — a failed add leaves the older shape
                logger.debug("analytics: could not add column %s", name, exc_info=True)
        # ``session_names.rank`` reaches an existing ledger the same way: the
        # CREATE TABLE in _SCHEMA never alters a table that already exists, so a
        # database from any earlier release has the name table without it. The
        # DEFAULT is TITLE, which is the truth for every row written before this
        # column existed — the only writer then was ``set_conversation_name``,
        # i.e. a real generated or user-set title. Defaulting to PROVISIONAL
        # instead would let the new backfill sweep overwrite genuine titles.
        try:
            name_columns = {
                str(row[1]) for row in conn.execute("PRAGMA table_info(session_names)").fetchall()
            }
            if name_columns and "rank" not in name_columns:
                conn.execute(
                    "ALTER TABLE session_names ADD COLUMN rank INTEGER NOT NULL "
                    f"DEFAULT {SESSION_NAME_RANK_TITLE}"
                )
        except Exception:  # noqa: BLE001 — an un-migratable name table is not fatal
            logger.debug("analytics: could not add session_names.rank", exc_info=True)
        # Scope cost to the cost columns only (NOT "all optional present"): with
        # c_images now in _MIGRATION_COLUMNS an all-present check would flip cost
        # off on a cost-capable DB that merely lacks images.
        self._has_cost = all(n in existing for n in ("cost_micro", "cost_known"))
        self._present_optional = frozenset(
            name for name, _ in _MIGRATION_COLUMNS if name in existing
        )
        # The rollup's own ALTER pass, BEFORE the shape check below reads the
        # table: the check is a superset test, so it can only see columns that
        # already exist. Keeping the migration and the check adjacent is
        # deliberate — a later column added to one and not the other would make
        # the guard approve a shape the upsert cannot write.
        self._migrate_session_daily(conn)
        # Whether the per-session day rollup table is there AND has the shape
        # this code inserts into. Existence alone is not enough, and assuming it
        # is was a real defect (review R1): rollup tables have NO ``ALTER`` path
        # (``CREATE TABLE IF NOT EXISTS`` cannot add a column), while
        # ``_SESSION_DAILY_UPSERT_SQL`` names every measure column
        # unconditionally — so a future release that adds a ``COMPONENT_KEY`` or
        # any other measure column (AGENTS.md's documented process routes the new
        # column to ``calls`` via ``_MIGRATION_COLUMNS``) leaves an existing
        # ledger with a table the code cannot insert into. The whole batch then
        # fails its transaction and is DROPPED, ledger row included, silently
        # zeroing analytics recording for the life of that binary. Requiring the
        # full column set here is the same discipline ``_present_optional``
        # applies to ``calls``: a shape this code cannot write to reads as "no
        # rollup", so the ledger keeps recording and every read takes the ledger
        # path — slower, never a hole.
        #
        # A SUPERSET check, and it now covers the case review R15 named and left
        # open: a ``session_daily`` carrying an extra column that is ``NOT NULL``
        # and has no default. That shape passes a bare superset test and then
        # makes the upsert raise — the very outcome this guard exists to
        # prevent. It was "unreachable while rollup tables have no ALTER path",
        # and THIS RELEASE IS THAT PATH (``_SESSION_DAILY_MIGRATION_COLUMNS``),
        # so the check grows the ``notnull``/``dflt_value`` columns of
        # ``PRAGMA table_info`` with it: every column this code does NOT insert
        # into must be nullable or carry a default, or the rollup reads as "no
        # rollup". A future release's column without a default therefore fails
        # CLOSED — slower reads, never a dropped ledger batch.
        try:
            info = list(conn.execute("PRAGMA table_info(session_daily)"))
            present = {str(row[1]) for row in info}
            meta_present = (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'session_daily_meta'"
                ).fetchone()
                is not None
            )
            # ``row`` is (cid, name, type, notnull, dflt_value, pk). The columns
            # we insert into are our own literals, so they need no default; any
            # OTHER column is one a later release added and this code cannot
            # write, which is only safe while SQLite can fill it in itself.
            unwritable = sorted(
                str(row[1])
                for row in info
                if str(row[1]) not in _SESSION_DAILY_INSERT_COLUMNS
                and int(row[3]) == 1
                and row[4] is None
            )
            self._has_session_daily = (
                meta_present and set(_SESSION_DAILY_INSERT_COLUMNS) <= present and not unwritable
            )
            if present and not self._has_session_daily:
                missing = sorted(set(_SESSION_DAILY_INSERT_COLUMNS) - present)
                logger.debug(
                    "analytics: session_daily is missing %s, so the rollup write path is off",
                    missing or (f"a default for {unwritable}" if unwritable else "its meta table"),
                )
        except Exception:  # noqa: BLE001 — no rollup table means no fast path
            logger.debug("analytics: could not inspect for session_daily", exc_info=True)
            self._has_session_daily = False
        # The CHANNEL tables arrive with their own release, so a database from
        # any earlier binary simply lacks them: confirm they are really there
        # before the writer commits to them, and set the flag the write path
        # reads (see ``_has_channel_tables``).
        try:
            present_channel_tables = {
                str(row[0])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name IN ('channel_calls', 'channel_daily', 'channel_monthly')"
                )
            }
            self._has_channel_tables = present_channel_tables == {
                "channel_calls",
                "channel_daily",
                "channel_monthly",
            }
            if not self._has_channel_tables:
                logger.debug(
                    "analytics: channel tables missing %s, so channel recording is off",
                    sorted(
                        {"channel_calls", "channel_daily", "channel_monthly"}
                        - present_channel_tables
                    ),
                )
        except Exception:  # noqa: BLE001 — no tables means no channel write path
            logger.debug("analytics: could not inspect for channel tables", exc_info=True)
            self._has_channel_tables = False
        if self._has_channel_tables:
            self._recreate_spend_all_view(conn)
        # Idempotent migration + shape verification for ``metered_spend_hourly``
        # and ``metered_spend_meta`` (same fail-closed discipline as
        # ``session_daily``: a failure degrades to slower reads, never breaks
        # ledger writes).
        try:
            for ddl in _METERED_SPEND_DDL_STATEMENTS:
                conn.execute(ddl)
            ms_cols = {
                str(row[1]) for row in conn.execute("PRAGMA table_info(metered_spend_hourly)")
            }
            ms_meta_present = (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'metered_spend_meta'"
                ).fetchone()
                is not None
            )
            self._has_metered_spend_hourly = (
                ms_meta_present and _METERED_SPEND_HOURLY_REQUIRED_COLUMNS <= ms_cols
            )
        except Exception:  # noqa: BLE001 — missing rollup degrades cleanly to ledger path
            logger.debug("analytics: could not inspect/migrate metered_spend_hourly", exc_info=True)
            self._has_metered_spend_hourly = False
        self._rebuild_insert_plan()
        self._create_optional_indexes(conn, existing)

    @staticmethod
    def _recreate_spend_all_view(conn: sqlite3.Connection) -> None:
        """(Re)create the inference+channel UNION view, but ONLY when it changed.

        A VIEW has no ``ALTER`` path, so the definition is compared against
        ``sqlite_master``: a later release that adds a column to
        ``channel_calls`` (or to ``calls``) updates
        :data:`_SPEND_ALL_VIEW_SQL` and every existing database picks the new
        shape up on the next launch.

        The comparison is load-bearing, not a micro-optimisation. DROP+CREATE
        on EVERY open is a WRITE: it takes the write lock at every launch and
        every thread-local connect, and it grows the WAL of a database that
        otherwise has nothing to write — measured (review round 2, M-2) as a
        second connection's open growing a pinned WAL 329,632 -> 346,112 bytes,
        which defeats the byte-for-byte guarantee the maintenance code gives a
        pinned snapshot and turns this convenience into writer contention.
        Best-effort throughout — a view that cannot be created is a missing
        reporting convenience, never a store that refuses to open (analytics is
        not a hard dependency).
        """
        try:
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'view' AND name = 'spend_all'"
            ).fetchone()
            if row is not None and _view_sql_is_current(str(row[0] or "")):
                return
            conn.execute("DROP VIEW IF EXISTS spend_all")
            conn.execute(_SPEND_ALL_VIEW_SQL)
        except Exception:  # noqa: BLE001 — see the docstring
            logger.debug("analytics: could not create the spend_all view", exc_info=True)

    @staticmethod
    def _migrate_session_daily(conn: sqlite3.Connection) -> None:
        """Add the rollup's post-first-release columns, idempotently.

        The ``calls`` equivalent is the ``_MIGRATION_COLUMNS`` loop above; this
        is the same operation for the one ROLLUP table that gained columns, and
        it exists because ``CREATE TABLE IF NOT EXISTS`` cannot alter a table
        that already exists — a ledger written by an earlier release keeps the
        older shape forever without this pass.

        Skips entirely when the table is absent (a fresh database creates it in
        ``_SCHEMA`` WITH the columns, so there is nothing to do), and swallows a
        failed ``ALTER`` with a log for the same reason the ``calls`` ALTERs do:
        analytics must degrade to the slower read path, never refuse to open.
        A failure is not silent — the shape guard in ``_migrate`` then reads the
        table as "no rollup" and ``last_aggregate_refusal`` names it.

        ``ALTER TABLE ... ADD COLUMN`` with a CONSTANT default is a schema-only
        change in SQLite: it rewrites the table's ``sqlite_master`` row rather
        than the table, so this is O(1) in row count. It is emphatically NOT the
        ``idx_calls_parent`` operation, whose ~677 ms is an index build that
        reads and writes every row.
        """
        try:
            present = {str(row[1]) for row in conn.execute("PRAGMA table_info(session_daily)")}
        except Exception:  # noqa: BLE001 — no table means nothing to migrate
            logger.debug("analytics: could not inspect session_daily to migrate", exc_info=True)
            return
        if not present:
            return
        for name, definition in _SESSION_DAILY_MIGRATION_COLUMNS:
            if name in present:
                continue
            try:
                conn.execute(f"ALTER TABLE session_daily ADD COLUMN {name} {definition}")
            except Exception:  # noqa: BLE001 — a failed add leaves the older shape
                logger.debug("analytics: could not add session_daily.%s", name, exc_info=True)

    @staticmethod
    def _create_optional_indexes(conn: sqlite3.Connection, existing: set[str]) -> None:
        """Index the optional columns that this DB actually has.

        Runs AFTER the ALTERs so the column is guaranteed present; see
        ``_OPTIONAL_INDEXES`` for why this cannot be part of ``_SCHEMA``. Each
        statement is guarded on its own so one failure (a read-only file, a
        disk-full during the ~677 ms build) costs its index and nothing else —
        analytics degrades to the slower scan rather than failing to open.
        """
        for column, statement in _OPTIONAL_INDEXES:
            if column not in existing:
                continue
            try:
                conn.execute(statement)
            except Exception:  # noqa: BLE001 — a missing index is slow, not broken
                logger.debug("analytics: could not create index on %s", column, exc_info=True)
        for statement in _TABLE_INDEXES:
            try:
                conn.execute(statement)
            except Exception:  # noqa: BLE001 — a missing index is slow, not broken
                logger.debug("analytics: could not create a table index", exc_info=True)

    def _rebuild_insert_plan(self) -> None:
        """Recompute the insert SQL + value selector from ``_present_optional``.

        The insert columns are ``_CALL_COLUMNS`` minus any optional column absent
        on this DB, in the SAME order; ``_insert_indices`` picks the matching
        values out of ``_row_values``' full tuple so the row and the column list
        stay aligned. One selector drives the general degraded path — no bespoke
        ``_NO_COST``/``_NO_IMAGES`` variant per column, which is the whole point
        of Option A.
        """

        # A column is KEPT when it is not optional (always present) or it is an
        # optional column that this DB actually has.
        def _keep(col: str) -> bool:
            return col not in _OPTIONAL_COLUMN_NAMES or col in self._present_optional

        self._insert_indices = tuple(i for i, c in enumerate(_CALL_COLUMNS) if _keep(c))
        columns = [_CALL_COLUMNS[i] for i in self._insert_indices]
        self._insert_sql = (
            f"INSERT INTO calls ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})"
        )

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    # -- writes --------------------------------------------------------------
    def record_batch(self, snapshots: Sequence[CallSnapshot]) -> int:
        """Insert a batch of calls in one transaction. Returns rows written.

        Batched because the writer thread drains the queue in bursts: N
        concurrent calls become one transaction and one fsync, not N.

        Retried on ``SQLITE_BUSY``. This runs on the recorder's BACKGROUND
        thread, never on a session's event loop, so a few hundred milliseconds
        spent waiting out another process's write lock costs a session nothing
        — and it is what makes the ledger accurate under the load this feature
        is built for: several parallel ``lop`` sessions ending turns at once,
        all writing to one file. ``busy_timeout`` already blocks inside SQLite
        for up to 5s per attempt; the bounded retry on top covers the rare case
        where a lock hand-off still surfaces as BUSY. Only a genuinely wedged
        database (every attempt exhausted) drops the batch — best-effort to the
        end, but accuracy first while the write stays cheap, exactly as asked.
        """
        if not snapshots:
            return 0
        # Open is retried independently of the insert retry below: a lock on
        # the DELETE->WAL transition used to return None here (and, before
        # #391, latch ``_broken``), which dropped the WHOLE batch — one
        # process contributing zero rows. A genuinely broken store still
        # returns 0 on the first attempt (``_broken`` is sticky for those).
        conn: sqlite3.Connection | None = None
        for attempt in range(_WRITE_RETRIES):
            conn = self._connect()
            if conn is not None or self._broken:
                break
            time.sleep(_WRITE_RETRY_BACKOFF_S * (attempt + 1))
        if conn is None:
            return 0
        # Price each snapshot ONCE here (writer thread), then feed that figure
        # to both the ledger row and the two rollup rows. Pricing on the event
        # loop is forbidden (a cold ``resolve_model_info`` blocks for seconds,
        # review C1); doing it once rather than per-row also keeps a batch cheap.
        priced = [price_snapshot(s) for s in snapshots]
        # The component split is apportioned ONCE per call here and handed to
        # both the ledger row and the ``session_daily`` buckets, so the two can
        # never disagree about a call's estimate.
        splits = [_component_split(s) for s in snapshots]
        rows = [
            _row_values(s, cm, ck, components)
            for s, (cm, ck), components in zip(snapshots, priced, splits)
        ]
        # Rollup rows for the SAME calls, keyed by the LOCAL day/month of each
        # call's ts_ms. Written in the same transaction as the ledger insert
        # (below) so a call lands in the ledger and both rollups together or not
        # at all — a turn is never half-recorded. This is why there is no
        # double-count: the rollups are fed by the ledger's ONE write path, not
        # by a separate app-level hook that could also observe the same spend.
        daily_rows: list[tuple[Any, ...]] = []
        monthly_rows: list[tuple[Any, ...]] = []
        for snap, (cm, ck) in zip(snapshots, priced):
            day, month = _local_day_month(int(snap.ts_ms))
            daily_rows.append(_rollup_row_values(snap, day, cm, ck))
            monthly_rows.append(_rollup_row_values(snap, month, cm, ck))
        # The per-session day rollup the panel actually reads. Same transaction,
        # same write path, same accumulate discipline as the two calendar
        # rollups above — which is what makes it impossible to double-count a
        # call or to record a turn in the ledger without it.
        session_rows = (
            _session_daily_rows(snapshots, priced, splits, self._now_ms())
            if self._has_session_daily
            else []
        )
        # Option A: the insert SQL and the value selector were computed once in
        # ``_migrate`` from the columns this DB actually has. Select exactly the
        # present columns' values out of each full row tuple, so an absent
        # optional column (failed cost or images migration) is dropped from both
        # the SQL and the row rather than referenced and failing every write.
        insert_sql = self._insert_sql
        if len(self._insert_indices) != len(_CALL_COLUMNS):
            rows = [tuple(row[i] for i in self._insert_indices) for row in rows]
        for attempt in range(_WRITE_RETRIES):
            try:
                conn.executemany(insert_sql, rows)
                # The rollups accumulate in the same transaction. A failure to
                # write them must not lose the ledger row, but SQLite gives us
                # atomicity for free here: both executemany calls commit
                # together, so either all three tables advance or the whole
                # attempt rolls back and retries. The rollup tables always carry
                # the cost columns (they are created with them and never shed
                # them the way the ledger's C2 path does), so no cost-less
                # variant is needed.
                conn.executemany(_DAILY_UPSERT_SQL, daily_rows)
                conn.executemany(_MONTHLY_UPSERT_SQL, monthly_rows)
                if session_rows:
                    # Guarded as a GROUP, not per statement: like the two
                    # calendar rollups this is one transaction, so a failed
                    # upsert rolls the whole attempt back and retries rather
                    # than committing a ledger row the rollup never saw.
                    conn.executemany(_SESSION_DAILY_UPSERT_SQL, session_rows)
                    conn.execute(
                        _SESSION_DAILY_INSERT_META_SQL,
                        (_SESSION_DAILY_META_ZONE, _local_zone_key()),
                    )
                conn.commit()
                return len(snapshots)
            except sqlite3.OperationalError as exc:
                # "database is locked" / "database is busy": another writer holds
                # the lock past our busy_timeout. Roll back and retry with a
                # short backoff rather than dropping rows a slightly longer wait
                # would have saved.
                try:
                    conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
                if not _is_lock_error(exc):
                    logger.debug("analytics: batch insert failed", exc_info=True)
                    return 0
                if attempt == _WRITE_RETRIES - 1:
                    logger.debug("analytics: batch dropped after %d busy retries", _WRITE_RETRIES)
                    return 0
                time.sleep(_WRITE_RETRY_BACKOFF_S * (attempt + 1))
            except Exception:  # noqa: BLE001 — a lost batch must not kill the writer
                logger.debug("analytics: batch insert failed", exc_info=True)
                try:
                    conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
                return 0
        return 0

    def record_tool_calls(self, rows: Sequence[tuple[int, str, str, str, str, float]]) -> int:
        """Insert tool-call samples in one transaction. Returns rows written.

        ``rows`` are ``(ts_ms, session_id, tool_name, origin, fault, duration_ms)``
        — a plain tuple rather than a dataclass because the producer is the
        harness, which deliberately has no analytics import, so the shape has to
        survive a ``LoopConfig`` callback signature.

        Batched, retried on ``SQLITE_BUSY`` and best-effort exactly like
        :meth:`record_batch`, and on the SAME writer thread and connection.
        Never raises: a lost tool sample is a slightly-wrong accuracy figure,
        and a raise here would be a broken turn.

        Deliberately its OWN transaction rather than joined to the ledger write:
        tool calls are produced during a turn while the ledger row is written at
        the end of the provider stream, so the two never arrive in the same
        batch and pairing them would only delay one of them.
        """
        if not rows:
            return 0
        conn: sqlite3.Connection | None = None
        for attempt in range(_WRITE_RETRIES):
            conn = self._connect()
            if conn is not None or self._broken:
                break
            time.sleep(_WRITE_RETRY_BACKOFF_S * (attempt + 1))
        if conn is None:
            return 0
        sql = (
            "INSERT INTO tool_calls "
            "(ts_ms, session_id, tool_name, origin, fault, duration_ms) "
            "VALUES (?, ?, ?, ?, ?, ?)"
        )
        for attempt in range(_WRITE_RETRIES):
            try:
                conn.executemany(sql, rows)
                conn.commit()
                return len(rows)
            except sqlite3.OperationalError as exc:
                try:
                    conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
                if not _is_lock_error(exc):
                    logger.debug("analytics: tool-call insert failed", exc_info=True)
                    return 0
                if attempt == _WRITE_RETRIES - 1:
                    logger.debug("analytics: tool-call batch dropped after busy retries")
                    return 0
                time.sleep(_WRITE_RETRY_BACKOFF_S * (attempt + 1))
            except Exception:  # noqa: BLE001 — a lost batch must not kill the writer
                logger.debug("analytics: tool-call insert failed", exc_info=True)
                try:
                    conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
                return 0
        return 0

    def record_channel_batch(self, rows: Sequence[tuple[Any, ...]]) -> int:
        """Upsert channel-call rows with rev-upgrade rollup deltas, atomically.

        ``rows`` are :data:`_CHANNEL_COLUMNS` minus ``updated_at_ms`` (the
        store stamps that): ``(record_id, rev, ts_ms, session_id,
        parent_session_id, channel, provider, model_id, units, unit,
        amount_micro, billing_basis, cost_source, price_version, status,
        request_id)``. Plain tuples because the producer is the session through
        the recorder queue, which must not import this module.

        THE CORRECTNESS-SENSITIVE PATH of the feature (design §3.4, risk 5):

        * a ``record_id`` we have never seen INSERTS the row and adds its full
          contribution to the day and month rollups;
        * a row whose ``rev`` does not beat the stored one changes NOTHING —
          not even a no-op UPDATE — which is what makes a replayed journal or a
          re-run backfill idempotent;
        * an accepted upgrade UPDATEs the row and applies new-minus-old to the
          rollups IN THE SAME TRANSACTION, reversing the old contribution under
          its own key first (a quote→settled upgrade usually moves the basis,
          so old and new keys differ) — the settled figure therefore counts
          once, and only once, whichever keys it moved between.

        Batched, retried on ``SQLITE_BUSY`` and best-effort exactly like
        :meth:`record_batch`; returns the number of rows PROCESSED (``len(rows)``
        once the transaction commits — a row that lost the rev race was still
        processed deliberately, which its idempotence contract requires), and 0
        when the whole batch was dropped. Never raises.
        """
        if not rows or not self._has_channel_tables:
            return 0
        conn: sqlite3.Connection | None = None
        for attempt in range(_WRITE_RETRIES):
            conn = self._connect()
            if conn is not None or self._broken:
                break
            time.sleep(_WRITE_RETRY_BACKOFF_S * (attempt + 1))
        if conn is None:
            return 0
        for attempt in range(_WRITE_RETRIES):
            try:
                for row in rows:
                    self._apply_channel_row(conn, row)
                conn.commit()
                return len(rows)
            except sqlite3.OperationalError as exc:
                try:
                    conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
                if not _is_lock_error(exc):
                    logger.debug("analytics: channel batch failed", exc_info=True)
                    return 0
                if attempt == _WRITE_RETRIES - 1:
                    logger.debug("analytics: channel batch dropped after busy retries")
                    return 0
                time.sleep(_WRITE_RETRY_BACKOFF_S * (attempt + 1))
            except Exception:  # noqa: BLE001 — a lost batch must not kill the writer
                logger.debug("analytics: channel batch failed", exc_info=True)
                try:
                    conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
                return 0
        return 0

    def _apply_channel_row(self, conn: sqlite3.Connection, row: tuple[Any, ...]) -> bool:
        """Insert or upgrade ONE channel row. Returns True when it was applied."""
        (
            record_id,
            rev,
            ts_ms,
            session_id,
            parent_session_id,
            channel,
            provider,
            model_id,
            units,
            unit,
            amount_micro,
            billing_basis,
            cost_source,
            price_version,
            status,
            request_id,
        ) = row
        existing = conn.execute(
            "SELECT rev, ts_ms, channel, provider, model_id, billing_basis, units, "
            "amount_micro FROM channel_calls WHERE record_id = ?",
            (record_id,),
        ).fetchone()
        now = self._now_ms()
        if existing is None:
            conn.execute(_CHANNEL_INSERT_SQL, (*row, now))
            self._channel_rollup_delta(
                conn,
                ts_ms=int(ts_ms),
                channel=str(channel),
                provider=str(provider or ""),
                model=str(model_id or ""),
                basis=str(billing_basis or ""),
                units=float(units or 0.0),
                amount=amount_micro,
                calls=1,
                known=1 if amount_micro is not None else 0,
            )
            return True
        old_rev = int(existing[0] or 0)
        if int(rev or 0) <= old_rev:
            return False
        conn.execute(
            _CHANNEL_UPDATE_SQL,
            (
                int(rev or 0),
                int(ts_ms),
                session_id,
                parent_session_id,
                channel,
                provider,
                model_id,
                units,
                unit,
                amount_micro,
                billing_basis,
                cost_source,
                price_version,
                status,
                request_id,
                now,
                record_id,
            ),
        )
        # Reverse the OLD contribution under the key it was booked beneath,
        # then book the new one. When the key is unchanged the two calls net
        # out to the plain delta; when the upgrade moved the basis (the usual
        # quote→settled shape) each bucket moves by exactly its own share.
        self._channel_rollup_delta(
            conn,
            ts_ms=int(existing[1]),
            channel=str(existing[2]),
            provider=str(existing[3] or ""),
            model=str(existing[4] or ""),
            basis=str(existing[5] or ""),
            units=-float(existing[6] or 0.0),
            amount=None if existing[7] is None else -int(existing[7]),
            calls=-1,
            known=-1 if existing[7] is not None else 0,
        )
        self._channel_rollup_delta(
            conn,
            ts_ms=int(ts_ms),
            channel=str(channel),
            provider=str(provider or ""),
            model=str(model_id or ""),
            basis=str(billing_basis or ""),
            units=float(units or 0.0),
            amount=amount_micro,
            calls=1,
            known=1 if amount_micro is not None else 0,
        )
        return True

    def _channel_rollup_delta(
        self,
        conn: sqlite3.Connection,
        *,
        ts_ms: int,
        channel: str,
        provider: str,
        model: str,
        basis: str,
        units: float,
        amount: Any,
        calls: int,
        known: int,
    ) -> None:
        """Apply one contribution to the day AND month rollups.

        Both rollups advance in this transaction or neither does: a batch that
        rolls back must not leave a day bucket describing a ledger row the
        database never saw.
        """
        day, month = _local_day_month(int(ts_ms))
        now = self._now_ms()
        for table, key_col, key_value in (
            ("channel_daily", "day", day),
            ("channel_monthly", "month", month),
        ):
            conn.execute(
                _CHANNEL_ROLLUP_UPSERT.format(table=table, key_col=key_col),
                (
                    key_value,
                    channel,
                    provider,
                    model,
                    basis,
                    float(units),
                    int(amount or 0),
                    int(calls),
                    int(known),
                    now,
                ),
            )
            # A quote→settled upgrade REVERSES the old bucket, which can leave it
            # at all-zero (the settled amount and the call count moved to the new
            # basis). Drop such a row rather than leaving a "$0.00, 0 calls"
            # bucket a reader would have to special-case: the predicate demands
            # every measure be zero, so it cannot race a concurrent writer's
            # positive delta (SQLite serialises writers anyway).
            conn.execute(
                f"DELETE FROM {table} WHERE {key_col} = ? AND channel = ? AND provider = ? "
                "AND model = ? AND billing_basis = ? AND units = 0 AND amount_micro = 0 "
                "AND calls = 0 AND known_calls = 0",
                (key_value, channel, provider, model, basis),
            )

    def upsert_session_name(
        self, session_id: str, name: str, *, rank: int = SESSION_NAME_RANK_TITLE
    ) -> bool:
        """Record (or update) a session's human name for the per-session table.

        Returns True when the statement ran and committed, False when the write
        was DROPPED: no connection, an empty id or name, or SQLite refusing the
        statement past its ``busy_timeout``. True does NOT mean the row now
        holds ``name`` — the rank gate below may legitimately keep a better
        incumbent, and that is a SUCCESS, not a drop.

        Why a return value and not a raise: this call never raises by design (a
        lost name costs a slightly-wrong ledger, while a raise here would be a
        broken turn — see the guards at the bottom), so without a signal a
        caller cannot tell a name the database committed from one it never saw.
        ``record_batch``/``record_tool_calls`` answer the same question by
        returning the number of rows they wrote; this returns a flag because a
        rank-gated no-op writes zero rows while being a success, which a count
        could not distinguish.

        RANK-GATED, which is the whole reason this is not a plain upsert. The
        ledger is now mirrored from several sources that do not arrive in
        quality order — the provisional stand-in lands at submit, the model's
        title a second or two later, a resume restores whichever was journalled,
        and a startup backfill reconstructs one from disk at any time. Letting
        the last writer win would have a provisional excerpt displace a real
        title, which is precisely the precedence ``session/naming.py`` protects
        on the live holder. The ``WHERE excluded.rank >= session_names.rank``
        clause makes the same rule true of the ledger: a same-or-better source
        may correct the row, a weaker one may only fill an empty slot — and an
        EMPTY incumbent name counts as an empty slot at any rank (see the
        ``session_names.name = ''`` arm of the gate below).

        Equal rank still overwrites, deliberately: a re-title is the same rank
        as the title it replaces and MUST be able to replace it.

        An empty ``name`` is rejected outright rather than written. Storing one
        creates a row that is simultaneously PRESENT (so it pins a rank) and
        MISSING (``sessions_missing_names`` selects on ``name = ''``), which the
        startup backfill would re-derive and re-attempt on every launch forever
        while the rank gate rejected it — unbounded work that can never
        converge. The recorder already guards this; the store is the shared
        surface, so the guard belongs here too.
        """
        if not session_id or not name:
            return False
        conn = self._connect()
        if conn is None:
            return False
        try:
            conn.execute(
                "INSERT INTO session_names (session_id, name, updated_at_ms, rank) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(session_id) DO UPDATE SET "
                "name=excluded.name, updated_at_ms=excluded.updated_at_ms, "
                "rank=excluded.rank WHERE excluded.rank >= session_names.rank "
                "OR session_names.name = ''",
                (session_id, name, self._now_ms(), int(rank)),
            )
            conn.commit()
        except Exception:  # noqa: BLE001
            logger.debug("analytics: session name upsert failed", exc_info=True)
            return False
        return True

    def session_names_present(self) -> set[str]:
        """Every session id that already carries a ledger name.

        Read by the startup backfill so it can skip the sessions that need no
        work without opening a transcript for each — the sweep walks the whole
        session store and a per-directory read would be the expensive half.
        """
        conn = self._read_connection()
        if conn is None:
            return set()
        try:
            rows = conn.execute("SELECT session_id FROM session_names WHERE name <> ''").fetchall()
            return {str(row[0]) for row in rows}
        except Exception:  # noqa: BLE001 — a failed read means "backfill nothing"
            logger.debug("analytics: session name read failed", exc_info=True)
            return set()
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def count_purpose_calls(self, session_id: str, purpose: str, since_ms: int) -> int | None:
        """Ledger rows for ``session_id`` with ``purpose`` at or after ``since_ms``.

        ``None`` when the ledger cannot be read, which is NOT zero: the cache
        keep-alive's daily cap reads this and must refuse rather than assume an
        empty day (``compaction/keepalive.py``). One indexed lookup
        (``idx_calls_session``) over at most a day of one session's calls.
        """
        conn = self._read_connection()
        if conn is None:
            return None
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM calls WHERE session_id = ? AND purpose = ? AND ts_ms >= ?",
                (session_id, purpose, int(since_ms)),
            ).fetchone()
            return int(row[0]) if row is not None else 0
        except Exception:  # noqa: BLE001 — unreadable answers None, never a guess
            logger.debug("analytics: purpose count read failed", exc_info=True)
            return None
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def session_names_map(self) -> dict[str, str]:
        """Every known ledger name, keyed by session id.

        Read by the backfill so a delegated session can be labelled with its
        PARENT's title without one query per row.
        """
        conn = self._read_connection()
        if conn is None:
            return {}
        try:
            rows = conn.execute("SELECT session_id, name FROM session_names WHERE name <> ''")
            return {str(sid): str(name) for sid, name in rows.fetchall()}
        except Exception:  # noqa: BLE001
            logger.debug("analytics: session name map read failed", exc_info=True)
            return {}
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def session_parents(self) -> dict[str, str]:
        """child session id -> parent session id, from the recorded call rows.

        The self-parent edge is EXCLUDED. 224 rows on the operator's real ledger
        carry ``parent_session_id == session_id`` (all of them the degenerate
        empty-id case), which is a genuine cycle edge in the data; a consumer
        that walked this map without the guard would loop. Filtering it here
        means every caller inherits the guard rather than having to remember it.
        """
        conn = self._read_connection()
        if conn is None:
            return {}
        try:
            rows = conn.execute(
                "SELECT DISTINCT session_id, parent_session_id FROM calls "
                "WHERE parent_session_id <> '' AND session_id <> '' "
                "AND session_id <> parent_session_id"
            ).fetchall()
            return {str(child): str(parent) for child, parent in rows}
        except Exception:  # noqa: BLE001
            logger.debug("analytics: session parent read failed", exc_info=True)
            return {}
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def sessions_missing_names(self) -> set[str]:
        """Session ids that HAVE ledger rows but no name — the backfill's worklist.

        Scoped to ids the ledger actually knows about so the sweep never mints a
        name for a session that cost nothing, and so its work is bounded by the
        ledger rather than by the session store.
        """
        conn = self._read_connection()
        if conn is None:
            return set()
        try:
            rows = conn.execute(
                "SELECT DISTINCT c.session_id FROM calls c "
                "LEFT JOIN session_names n ON n.session_id = c.session_id "
                "WHERE c.session_id <> '' AND (n.name IS NULL OR n.name = '')"
            ).fetchall()
            return {str(row[0]) for row in rows}
        except Exception:  # noqa: BLE001 — a failed read means "backfill nothing"
            logger.debug("analytics: missing-name read failed", exc_info=True)
            return set()
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def prune(self, *, now_ms: int | None = None) -> int:
        """Delete rows past their retention window. Returns raw-ledger rows removed.

        Three independent windows are enforced in one call, none affecting the
        others:

        - The raw ``calls`` ledger keeps ``retention_days`` (default 90) by
          ``ts_ms`` — unchanged; its row count is the return value, preserving
          the original contract.
        - ``tool_calls`` keeps the SAME ``retention_days`` window by ``ts_ms``.
          It is a raw per-event ledger like ``calls`` and grows with tool-call
          volume rather than request volume, so it needs the bound more than
          ``calls`` does. Its rows are NOT added to the return value, which
          contractually counts raw-ledger requests.
        - ``usage_daily`` keeps the most recent 365 DISTINCT ``day`` values
          (not 365 rows — each day holds one row per model), so the daily bar
          can look back a year regardless of how many models ran. The subquery
          finds the 365th-newest distinct day and deletes everything older.
        - ``session_daily`` keeps the SAME ``retention_days`` window as the raw
          ledger, by the stored ``day`` STRING (so a machine idle for weeks does
          not drop a recent bucket). It is not read by ``daily_series``; it is
          what ``aggregate()`` reads. WHY NOT LONGER, unlike ``usage_daily``:
          the read gate clamps every window's low end up to the ledger's oldest
          surviving day and refuses outright when the prune cut inside that day
          (``ledger_whole_from_day``), because a rollup day is whole while a
          pruned ledger day is only a remainder — so a day the ledger has
          dropped can never be SERVED, and keeping more of them would be storage
          no read can reach. The reach of this table is therefore the ledger's
          reach, and this constant tracks it on purpose (review R6; the
          follow-up that would serve all-time from the rollup is what would
          raise it, together with the label that change needs).
        - ``usage_monthly`` keeps the most recent 120 DISTINCT months — a
          10-year safety cap on an effectively-unbounded table (12 rows/year ×
          models is negligible), so the monthly arc survives far beyond the
          daily window without growing without limit.

        The rollup prunes are keyed on the stored ``day``/``month`` STRINGS, not
        on ``now_ms``: they keep the newest N buckets that exist rather than a
        window relative to the wall clock, so a machine idle for a week does not
        silently drop a still-recent bucket. ``now_ms`` is still injected for
        the ledger cutoff (and for tests). Each statement is guarded on its own
        so a missing rollup table (a very old DB mid-migration) degrades to
        pruning what it can rather than raising.
        """
        conn = self._connect()
        if conn is None:
            return 0
        cutoff = (now_ms if now_ms is not None else self._now_ms()) - self._retention_ms
        removed = 0
        watermark = ""
        try:
            cur = conn.execute("DELETE FROM calls WHERE ts_ms < ?", (cutoff,))
            removed = cur.rowcount or 0
            if removed:
                # WHERE THE LEDGER'S BOTTOM MOVED TO, computed and written in
                # the SAME transaction as the delete. Deleting by ``ts_ms`` cuts
                # INSIDE the oldest surviving local day: the ledger then holds
                # only that day's remainder while the rollup holds the day whole,
                # so a window reaching it would over-count. Recording the first
                # day the ledger is whole again is what lets the read gate refuse
                # those windows instead of serving them; doing it here rather
                # than after the commit is what keeps the ledger from ever being
                # seen pruned with no record of where its bottom went.
                try:
                    row = conn.execute("SELECT MIN(ts_ms) FROM calls").fetchone()
                    oldest_raw = None if row is None else row[0]
                    if oldest_raw is not None:
                        oldest_ms = int(oldest_raw)
                        watermark = _local_day_month(oldest_ms)[0]
                        if not _is_day_boundary(oldest_ms):
                            watermark = _day_shift(watermark, 1)
                        conn.execute(
                            _SESSION_DAILY_RAISE_SQL,
                            (_SESSION_DAILY_META_LEDGER_WHOLE, watermark),
                        )
                except (
                    Exception
                ):  # noqa: BLE001 — an unrecorded bottom is a refusal, not a wrong read
                    logger.debug(
                        "analytics: could not record the pruned ledger bottom", exc_info=True
                    )
                    watermark = ""
                else:
                    logger.debug(
                        "analytics: ledger pruned below %s, so the rollup will not serve below it",
                        watermark,
                    )
                if self._has_metered_spend_hourly:
                    # Keep ``metered_spend_hourly`` strictly aligned with the
                    # ledger delete in the SAME transaction: rows strictly below
                    # ``pruned_through_hour_ms`` are dropped, and persisting
                    # ``MAX(existing, new)`` forces readers to fall back to
                    # ``calls`` for any hour <= ``pruned_through_hour_ms`` so a
                    # mid-hour prune can never overcount surviving rows.
                    pruned_through_hour_ms = (
                        cutoff // _METERED_SPEND_HOUR_MS
                    ) * _METERED_SPEND_HOUR_MS
                    try:
                        conn.execute(
                            "DELETE FROM metered_spend_hourly WHERE hour_ms < ?",
                            (pruned_through_hour_ms,),
                        )
                        conn.execute(
                            "INSERT INTO metered_spend_meta (key, value) VALUES (?, ?) "
                            "ON CONFLICT(key) DO UPDATE SET value = CAST("
                            "  CASE "
                            "    WHEN CAST(excluded.value AS INTEGER) "
                            "      > CAST(metered_spend_meta.value AS INTEGER) "
                            "    THEN CAST(excluded.value AS INTEGER) "
                            "    ELSE CAST(metered_spend_meta.value AS INTEGER) "
                            "  END AS TEXT"
                            ")",
                            (_METERED_META_PRUNED_THROUGH_HOUR_MS, str(pruned_through_hour_ms)),
                        )
                    except Exception:  # noqa: BLE001 — must not abort ledger prune
                        logger.debug(
                            "analytics: could not update metered_spend_hourly prune boundary",
                            exc_info=True,
                        )
            conn.commit()
        except Exception:  # noqa: BLE001
            logger.debug("analytics: prune failed", exc_info=True)
        # Guarded on its own, like the rollups: a DB whose ``tool_calls`` table
        # predates this feature (or failed to create) must still prune what it
        # can rather than losing the ledger delete above.
        try:
            conn.execute("DELETE FROM tool_calls WHERE ts_ms < ?", (cutoff,))
            conn.commit()
        except Exception:  # noqa: BLE001 — a tool-call prune failure is non-fatal
            logger.debug("analytics: tool-call prune failed", exc_info=True)
        # ``channel_calls`` keeps the SAME raw window as the ledger it mirrors
        # (``retention_days``): it is a per-event raw table and grows with
        # image/search/voice volume rather than request volume, so it needs the
        # bound for the same reason ``tool_calls`` does. Its rows are NOT added
        # to ``removed``, which contractually counts raw-ledger request rows.
        try:
            conn.execute("DELETE FROM channel_calls WHERE ts_ms < ?", (cutoff,))
            conn.commit()
        except Exception:  # noqa: BLE001 — a channel prune failure is non-fatal
            logger.debug("analytics: channel-call prune failed", exc_info=True)
        # Rollup prunes are best-effort and independent of the ledger prune
        # above: a failure here must not undo the ledger delete or raise. The
        # ledger's own window in DAYS is derived here from the SAME retention
        # the delete above used, so the rollup's reach cannot drift away from
        # the ledger's — see the ``session_daily`` block below for why that
        # equality is load-bearing rather than cosmetic.
        retention_days = max(1, self._retention_ms // 86_400_000)
        try:
            conn.execute(
                "DELETE FROM usage_daily WHERE day < ("
                "  SELECT MIN(day) FROM ("
                "    SELECT DISTINCT day FROM usage_daily ORDER BY day DESC LIMIT ?"
                "  )"
                ")",
                (DAILY_ROLLUP_RETENTION_DAYS,),
            )
            conn.execute(
                "DELETE FROM usage_monthly WHERE month < ("
                "  SELECT MIN(month) FROM ("
                "    SELECT DISTINCT month FROM usage_monthly ORDER BY month DESC LIMIT ?"
                "  )"
                ")",
                (MONTHLY_ROLLUP_RETENTION_MONTHS,),
            )
            # The channel rollups follow the SAME two reaches as their
            # inference twins (daily by distinct days, monthly by distinct
            # months), so "the rollup outlives the raw ledger" holds for
            # channels exactly as it does for calls.
            conn.execute(
                "DELETE FROM channel_daily WHERE day < ("
                "  SELECT MIN(day) FROM ("
                "    SELECT DISTINCT day FROM channel_daily ORDER BY day DESC LIMIT ?"
                "  )"
                ")",
                (DAILY_ROLLUP_RETENTION_DAYS,),
            )
            conn.execute(
                "DELETE FROM channel_monthly WHERE month < ("
                "  SELECT MIN(month) FROM ("
                "    SELECT DISTINCT month FROM channel_monthly ORDER BY month DESC LIMIT ?"
                "  )"
                ")",
                (MONTHLY_ROLLUP_RETENTION_MONTHS,),
            )
            # The per-session day rollup keeps the SAME reach as the raw ledger
            # (``retention_days``, the same constant the ``calls`` delete above
            # uses), and that equality is load-bearing rather than incidental:
            # the rollup holds exactly the days the ledger holds, so the ledger's
            # whole 90-day reach stays servable from a 1 MB table, and the two
            # windows can never disagree about which days exist. It is a rollup,
            # so it is not a copy of the ledger's rows — but it does not
            # outlive them, and it must not: the read gate clamps every window up
            # to the ledger's oldest surviving day and refuses when the prune cut
            # inside that day, so a day the ledger has dropped is unservable, and
            # a longer reach would be storage no read can reach (review R6).
            # Raising this is part of the deferred change that would serve
            # all-time from the rollup — it needs that clamp relaxed and the
            # panel's window labelled, both of which are user-visible.
            #
            # A rollup prune failure must not roll back the ledger delete, so it
            # rides the ledger's own commit and is guarded above.
            conn.execute(
                "DELETE FROM session_daily WHERE day < ("
                "  SELECT MIN(day) FROM ("
                "    SELECT DISTINCT day FROM session_daily ORDER BY day DESC LIMIT ?"
                "  )"
                ")",
                (retention_days,),
            )
            if self._has_metered_spend_hourly:
                pruned_through_hour_ms = (cutoff // _METERED_SPEND_HOUR_MS) * _METERED_SPEND_HOUR_MS
                conn.execute(
                    "DELETE FROM metered_spend_hourly WHERE hour_ms < ?",
                    (pruned_through_hour_ms,),
                )
            conn.commit()
        except Exception:  # noqa: BLE001 — a rollup prune failure is non-fatal
            logger.debug("analytics: rollup prune failed", exc_info=True)
        self._reclaim_freelist(conn)
        return removed

    def sweep_metered_spend_hourly(
        self,
        batch_rows: int = 50_000,
        max_batches: int = 10,
    ) -> int:
        """Incrementally fold ``calls`` into ``metered_spend_hourly`` in bounded batches.

        Append-only watermark design: ``record_call`` / ``record_batch`` NEVER
        touch ``metered_spend_hourly``, so mixed-fleet sessions running older
        binaries can append into ``calls`` without creating rollup holes. This
        sweeper folds strictly by ``calls.id`` watermark inside ``BEGIN IMMEDIATE``
        transactions and advances ``watermark_id`` atomically with the upsert.

        Returns the total number of ``calls`` rows scanned across committed
        batches (``0`` when already caught up, schema unavailable, or skipped
        under write lock contention). Never raises.
        """
        batch_size = max(1, int(batch_rows))
        batch_limit = max(1, int(max_batches))
        conn = self._connect()
        if conn is None:
            return 0
        if (
            not self._has_metered_spend_hourly
            or not self._has_cost
            or "billing_basis" not in self._present_optional
            or "account_ref" not in self._present_optional
        ):
            return 0

        # Cheap read-only pre-check before taking a write lock so steady-state
        # sweeps with no new calls create zero write contention.
        try:
            wm_row = conn.execute(
                "SELECT value FROM metered_spend_meta WHERE key = ?",
                (_METERED_META_WATERMARK_ID,),
            ).fetchone()
            pre_watermark = int(wm_row[0]) if wm_row is not None else 0
            max_row = conn.execute("SELECT MAX(id) FROM calls").fetchone()
            pre_max_id = int(max_row[0]) if (max_row is not None and max_row[0] is not None) else 0
            if pre_max_id <= pre_watermark:
                return 0
        except Exception:  # noqa: BLE001
            logger.debug("analytics: metered_spend_hourly pre-check failed", exc_info=True)
            return 0

        # Lazy import keeps ``analytics.store`` decoupled from the provider
        # registry at CLI startup while staying synced with the canonical set.
        from local_operator.providers.registry import LOCAL_BILLING_PROVIDER_IDS

        local_ids = sorted(LOCAL_BILLING_PROVIDER_IDS)
        local_placeholders = ", ".join("?" for _ in local_ids)
        upsert_sql = (
            "INSERT INTO metered_spend_hourly ("
            "  provider, billing_basis, account_ref, hour_ms, "
            "  cost_micro, priced_calls, unpriced_calls, min_ts_ms, max_ts_ms"
            ") "
            "SELECT "
            "  LOWER(TRIM(provider)) AS prov, "
            "  billing_basis, "
            "  COALESCE(NULLIF(TRIM(account_ref), ''), '') AS acct_ref, "
            f"  (ts_ms / {_METERED_SPEND_HOUR_MS}) * {_METERED_SPEND_HOUR_MS} AS hr_ms, "
            "  SUM(CASE "
            "    WHEN billing_basis = 'billed' "
            "      AND cost_known = 1 "
            "      AND typeof(cost_micro) = 'integer' "
            "      AND cost_micro >= 0 "
            "    THEN cost_micro ELSE 0 END), "
            "  SUM(CASE "
            "    WHEN billing_basis = 'billed' "
            "      AND cost_known = 1 "
            "      AND typeof(cost_micro) = 'integer' "
            "      AND cost_micro >= 0 "
            "    THEN 1 ELSE 0 END), "
            "  SUM(CASE "
            "    WHEN billing_basis = 'billed' "
            "      AND cost_known = 1 "
            "      AND typeof(cost_micro) = 'integer' "
            "      AND cost_micro >= 0 "
            "    THEN 0 ELSE 1 END), "
            "  MIN(ts_ms), "
            "  MAX(ts_ms) "
            "FROM calls "
            "WHERE id > ? AND id <= ? "
            "  AND typeof(ts_ms) = 'integer' AND ts_ms >= 0 "
            "  AND billing_basis IN ('billed', 'subscription_api_equivalent') "
            "  AND provider IS NOT NULL "
            "  AND LOWER(TRIM(provider)) != '' "
            f"  AND LOWER(TRIM(provider)) NOT IN ({local_placeholders}) "
            "GROUP BY prov, billing_basis, acct_ref, hr_ms "
            "ON CONFLICT(provider, billing_basis, account_ref, hour_ms) DO UPDATE SET "
            "  cost_micro = metered_spend_hourly.cost_micro + excluded.cost_micro, "
            "  priced_calls = metered_spend_hourly.priced_calls + excluded.priced_calls, "
            "  unpriced_calls = metered_spend_hourly.unpriced_calls + excluded.unpriced_calls, "
            "  min_ts_ms = MIN(metered_spend_hourly.min_ts_ms, excluded.min_ts_ms), "
            "  max_ts_ms = MAX(metered_spend_hourly.max_ts_ms, excluded.max_ts_ms)"
        )
        meta_upsert_sql = (
            "INSERT INTO metered_spend_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
        )

        total_swept = 0
        for _ in range(batch_limit):
            try:
                if conn.in_transaction:
                    conn.commit()
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError:
                logger.debug(
                    "analytics: metered_spend_hourly sweep skipped (database busy/locked)",
                    exc_info=True,
                )
                break
            except Exception:  # noqa: BLE001
                logger.debug("analytics: metered_spend_hourly sweep begin failed", exc_info=True)
                break

            try:
                schema_row = conn.execute(
                    "SELECT value FROM metered_spend_meta WHERE key = ?",
                    (_METERED_META_SCHEMA_V,),
                ).fetchone()
                if schema_row is not None and str(schema_row[0]) != _METERED_SPEND_SCHEMA_V:
                    conn.rollback()
                    break

                wm_row = conn.execute(
                    "SELECT value FROM metered_spend_meta WHERE key = ?",
                    (_METERED_META_WATERMARK_ID,),
                ).fetchone()
                watermark = int(wm_row[0]) if wm_row is not None else 0

                # Separate single-aggregate queries so SQLite resolves each via
                # one O(log N) B-tree seek instead of scanning every row > watermark.
                min_row = conn.execute(
                    "SELECT MIN(id) FROM calls WHERE id > ?",
                    (watermark,),
                ).fetchone()
                max_row = conn.execute("SELECT MAX(id) FROM calls").fetchone()
                if min_row is None or min_row[0] is None or max_row is None or max_row[0] is None:
                    conn.rollback()
                    break

                first_id = int(min_row[0])
                max_id = int(max_row[0])
                if max_id < first_id:
                    conn.rollback()
                    break
                batch_end = min(max_id, first_id + batch_size - 1)

                conn.execute(upsert_sql, (watermark, batch_end, *local_ids))
                count_row = conn.execute(
                    "SELECT COUNT(*) FROM calls WHERE id > ? AND id <= ?",
                    (watermark, batch_end),
                ).fetchone()
                batch_count = int(count_row[0]) if count_row is not None else 0

                conn.execute(meta_upsert_sql, (_METERED_META_WATERMARK_ID, str(batch_end)))
                conn.execute(meta_upsert_sql, (_METERED_META_SCHEMA_V, _METERED_SPEND_SCHEMA_V))
                conn.commit()
                total_swept += batch_count
                if batch_end >= max_id:
                    break
            except sqlite3.OperationalError:
                try:
                    if conn.in_transaction:
                        conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
                logger.debug(
                    "analytics: metered_spend_hourly sweep batch locked/aborted",
                    exc_info=True,
                )
                break
            except Exception:  # noqa: BLE001
                try:
                    if conn.in_transaction:
                        conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
                logger.debug("analytics: metered_spend_hourly sweep batch failed", exc_info=True)
                break

        return total_swept

    @staticmethod
    def _truncate_wal(conn: sqlite3.Connection) -> bool:
        """Non-blocking ``PASSIVE`` then ``busy_timeout=0`` ``TRUNCATE`` WAL checkpoint.

        ``VACUUM`` in WAL mode writes the rebuilt database into the WAL without
        shrinking the ``-wal`` file back to zero; following ``VACUUM`` and
        ``incremental_vacuum`` (and reclaiming any lingering oversized WAL)
        returns those gigabytes to the OS immediately. Mirrors :meth:`bound_wal`'s
        two-step protocol so a concurrent reader pinning an old snapshot never
        stalls ``prune()`` for ``_BUSY_TIMEOUT_MS``. Returns ``True`` only when
        a WAL checkpoint completed and truncated (never on non-WAL ``(0, -1, -1)``
        or partial checkpoints).
        """
        try:
            row = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        except sqlite3.Error:
            logger.debug("analytics: WAL passive checkpoint failed", exc_info=True)
            return False
        if row is None or row[0] != 0 or row[1] < 0 or row[1] != row[2]:
            return False
        try:
            conn.execute("PRAGMA busy_timeout=0")
            try:
                row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            finally:
                conn.execute("PRAGMA busy_timeout=%d" % _BUSY_TIMEOUT_MS)
        except sqlite3.Error:
            logger.debug("analytics: wal_checkpoint(TRUNCATE) skipped/failed", exc_info=True)
            return False
        return row is not None and row[0] == 0 and row[1] >= 0 and row[1] == row[2]

    def _reclaim_freelist(self, conn: sqlite3.Connection) -> str:
        """Return freed SQLite pages to the OS after a prune, safely.

        A brand-new database runs in ``auto_vacuum=INCREMENTAL`` (mode 2) and
        reclaims up to :data:`_INCREMENTAL_VACUUM_PAGES` per sweep without
        copying the whole file. A legacy database (mode != 2) or one whose
        freelist grew past both :data:`_FULL_VACUUM_MIN_FREELIST_BYTES` and
        :data:`_FULL_VACUUM_MIN_FREELIST_RATIO` converts/compacts once via
        ``PRAGMA auto_vacuum=INCREMENTAL; VACUUM`` — ONLY when the filesystem
        has at least ``max(2 * estimated_compacted_bytes, 1 GiB)`` free.
        Always follows with a non-fatal ``PRAGMA wal_checkpoint(TRUNCATE)``, and
        also checkpoints any lingering ``-wal`` file larger than
        :data:`_WAL_TRUNCATE_THRESHOLD_BYTES` even when no vacuum was needed.
        """
        try:
            av_row = conn.execute("PRAGMA auto_vacuum").fetchone()
            pc_row = conn.execute("PRAGMA page_count").fetchone()
            fl_row = conn.execute("PRAGMA freelist_count").fetchone()
            ps_row = conn.execute("PRAGMA page_size").fetchone()
        except Exception:  # noqa: BLE001 — space reclaim is best-effort
            logger.debug("analytics: could not inspect freelist pragmas", exc_info=True)
            return "error"
        if av_row is None or pc_row is None or fl_row is None or ps_row is None:
            return "noop"
        auto_vacuum = int(av_row[0])
        page_count = int(pc_row[0])
        freelist_count = int(fl_row[0])
        page_size = int(ps_row[0])
        if page_count <= 0 or page_size <= 0:
            return "noop"

        freelist_bytes = freelist_count * page_size
        freelist_ratio = freelist_count / page_count
        needs_full_vacuum = (auto_vacuum != 2) or (
            freelist_bytes > _FULL_VACUUM_MIN_FREELIST_BYTES
            and freelist_ratio > _FULL_VACUUM_MIN_FREELIST_RATIO
        )
        if needs_full_vacuum:
            estimated_compacted = max(0, (page_count - freelist_count) * page_size)
            required_free = max(2 * estimated_compacted, _FULL_VACUUM_MIN_FREE_DISK_BYTES)
            try:
                free_bytes = shutil.disk_usage(self._db_path.parent).free
            except OSError:
                free_bytes = 0
            if free_bytes >= required_free:
                try:
                    conn.commit()
                    conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
                    conn.execute("VACUUM")
                    self._truncate_wal(conn)
                    return "vacuum"
                except Exception:  # noqa: BLE001 — busy or I/O error; retry next sweep
                    logger.debug("analytics: full VACUUM skipped/failed", exc_info=True)
                    return "error"
            logger.debug(
                "analytics: skipping VACUUM due to low free disk (%d < %d bytes)",
                free_bytes,
                required_free,
            )

        if auto_vacuum == 2 and freelist_count > 0:
            try:
                # SQLite's ``PRAGMA incremental_vacuum(N)`` yields one row per
                # reclaimed page; without ``fetchall()`` it steps only 1 page!
                conn.execute(f"PRAGMA incremental_vacuum({_INCREMENTAL_VACUUM_PAGES})").fetchall()
                conn.commit()
                self._truncate_wal(conn)
                return "incremental_vacuum"
            except Exception:  # noqa: BLE001 — non-fatal; retry next sweep
                logger.debug("analytics: incremental_vacuum failed", exc_info=True)
                return "error"

        wal_path = Path(f"{self._db_path}-wal")
        try:
            wal_size = wal_path.stat().st_size
        except OSError:
            wal_size = 0
        if wal_size > _WAL_TRUNCATE_THRESHOLD_BYTES and self._truncate_wal(conn):
            return "wal_checkpoint"
        return "noop"

    def bound_wal(self) -> bool:
        """Fold the WAL back into the database, then bound the file. Owned sweeps only.

        Called by the recorder after an owned maintenance sweep (see
        ``recorder._run_owned_maintenance``), on the writer thread's connection.
        Returns True when the file was truncated.

        WHY PASSIVE FIRST, AND WHY THE TRUNCATE IS GATED ON IT. A checkpoint
        that has to wait for a reader is a stall on the analytics writer thread,
        and the wait is the connection's ``busy_timeout``: measured in
        ``.perf/bench/lane2``, a ``wal_checkpoint(TRUNCATE)`` behind a reader
        pinning an old snapshot took **5.183 s** (the 5000 ms the connection
        carries) and then gave up with ``(busy=1, log=3011, checkpointed=2)``;
        with ``busy_timeout=0`` the same call was refused in **0.000 s** with the
        same row. So the busy handler DOES apply to ``wal_checkpoint``, and the
        worst case is a full busy timeout per attempt. This method therefore
        never asks for a checkpoint that can wait:

        * ``PASSIVE`` never blocks on readers — it checkpoints what it can and
          returns. Measured behind the same pinning reader: ``(0, 3011, 2)`` in
          **0.000 s**, i.e. it backfilled 2 of 3011 frames and reported it
          without waiting. Its row is ``(busy, log, checkpointed)``, and the
          important part is that a HALF-done checkpoint still reports
          ``busy=0``: ``log == checkpointed`` is the completeness test, not the
          busy flag alone.
        * ``TRUNCATE`` runs ONLY when that passive pass was complete, and with
          the busy handler off for the duration, so it can be refused but can
          never wait. Measured on a WAL nothing was pinning: ``(0, 0, 0)`` in
          0.001 s and the file went to 0 bytes.

        A checkpoint that cannot make progress is SKIPPED rather than waited on.
        Nothing is lost: the sweep is hourly and idempotent, the next owned
        sweep retries, and ``journal_size_limit`` (see
        ``_WAL_SIZE_LIMIT_BYTES``) still truncates the file at the WAL restart
        that the completed passive pass has just made possible — so a WAL that
        grew to the size of the database shrinks to the limit even in an hour
        where the gated truncate could not run.

        WHAT THIS DOES NOT DO. ``journal_size_limit`` alone does NOT shrink an
        already-large WAL: measured, a 24,781,832 byte file stayed at
        24,781,832 with the limit set to 4 MiB or 16 MiB, and only a truncate (or
        a restart AFTER a complete checkpoint) took it down. The limit bounds
        FUTURE growth; this method is what reclaims what is already there. Do not
        read the pragma as the fix for a 528 MB WAL.
        """
        conn = self._connect()
        if conn is None:
            return False
        try:
            conn.execute("PRAGMA journal_size_limit=%d" % _WAL_SIZE_LIMIT_BYTES)
            row = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        except Exception:  # noqa: BLE001 — a checkpoint failure is non-fatal
            logger.debug("analytics: WAL passive checkpoint failed", exc_info=True)
            return False
        if row is None or row[0] != 0 or row[1] != row[2]:
            # Partial (a reader is pinning an old snapshot) or busy: leave it.
            # Waiting for the reader is exactly the measured 5 s stall.
            logger.debug("analytics: WAL checkpoint incomplete, left for the next sweep: %r", row)
            return False
        try:
            # The busy handler is disabled for the truncate ONLY, and restored in
            # the `finally` so the ordinary writes on this connection keep their
            # 5 s of patience. With it off, a reader that arrives between the two
            # calls costs a refusal instead of a wait.
            conn.execute("PRAGMA busy_timeout=0")
            try:
                row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            finally:
                conn.execute("PRAGMA busy_timeout=%d" % _BUSY_TIMEOUT_MS)
        except Exception:  # noqa: BLE001 — a checkpoint failure is non-fatal
            logger.debug("analytics: WAL truncate failed", exc_info=True)
            return False
        return row is not None and row[0] == 0

    def session_daily_state(self) -> dict[str, str]:
        """The rollup's meta map, or ``{}`` when it cannot be read.

        The backfill reads it to find its frontier; a store that has no rollup
        table yet (or an unreadable one) reads as empty, which the sweep treats
        as "start from the top" rather than as an error.
        """
        conn = self._read_connection()
        if conn is None:
            return {}
        try:
            return {
                str(row[0]): str(row[1])
                for row in conn.execute("SELECT key, value FROM session_daily_meta")
            }
        except Exception:  # noqa: BLE001 — no meta is "nothing covered"
            return {}
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def ledger_day_span(self) -> tuple[str, str] | None:
        """``(oldest local day, newest local day)`` the ledger holds, or ``None``.

        Both bounds come from indexed aggregates (``MIN``/``MAX`` on
        ``idx_calls_ts``), so this is cheap enough for the read gate AND for the
        backfill's per-pass worklist. The earliest day is the FLOOR of the
        sweep: deriving a day the ledger no longer holds would delete history
        the rollup exists to keep, so the sweep never walks below it.
        """
        conn = self._read_connection()
        if conn is None:
            return None
        try:
            row = conn.execute("SELECT MIN(ts_ms), MAX(ts_ms) FROM calls").fetchone()
            if row is None or row[0] is None or row[1] is None:
                return None
            return _local_day_month(int(row[0]))[0], _local_day_month(int(row[1]))[0]
        except Exception:  # noqa: BLE001 — an unreadable ledger has no worklist
            logger.debug("analytics: could not read the ledger day span", exc_info=True)
            return None
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def session_daily_worklist(self, *, max_days: int) -> SessionDailyPlan:
        """The local days one backfill pass should re-derive, newest first.

        Two modes, because there are two different jobs:

        - a normal pass heals a HOLE and fills the FRONTIER. The hole is every
          day since the previous pass recorded its own top
          (``last_sweep_day``), because that is exactly the range a ``lop`` still
          running the pre-rollup binary can have written into: it stamps
          ``ts_ms`` at record time, so it can only ever add rows to days from the
          last launch onward. Pinning that range is what makes the healing cover
          it — before this, only the newest three days were re-derived, so a
          stale row one launch older than that was served as exact forever
          (review R3). The frontier is the walk below ``covered_from_day`` down
          to the oldest day the ledger still holds, so a read that only needs the
          last few days becomes fast after a few transactions rather than after
          the whole sweep.
        - ``rebucket`` re-labels every day when the machine's zone has changed
          (travel, a ``TZ=``-prefixed one-off run). It is the recovery for the
          zone latch (review R2): the alternative was refusing the fast path
          forever, which loses the feature silently for a cause the user cannot
          see or undo.

        Bounded by the LEDGER, not by a constant: the walk stops at the oldest
        day the ledger still holds, because going below it would delete rollup
        history the ledger can no longer confirm. ``max_days`` only caps how much
        of that bounded work ONE pass takes on.
        """
        span = self.ledger_day_span()
        if span is None:
            return SessionDailyPlan([], "pass", 0)
        oldest_day, newest_day = span
        today = _local_day_month(self._now_ms())[0]
        top = max(today, newest_day)
        state = self.session_daily_state()
        if max_days <= 0:
            return SessionDailyPlan([], "pass", 0)
        if state.get(_SESSION_DAILY_META_ZONE, "") not in ("", _local_zone_key()):
            # A re-label is ONE indivisible job and deliberately ignores the
            # per-pass budget (review R11). A truncated re-label cannot publish —
            # publishing a partially re-labelled table would name a zone that
            # half the days do not belong to — so a capped plan would re-derive
            # the same newest days on every launch, forever, and the latch R2 set
            # out to remove would survive with a per-launch cost on top. Its work
            # is bounded by the LEDGER's day span instead, which is the ledger's
            # AGE: post-prune that is one label per retention day (91 at the
            # default 90, ~0.23 s at the measured ~2.5 ms per label), but before
            # the first prune it is however long the ledger has been recording —
            # 200 labels on a 200-day unpruned ledger at ``retention_days=90``,
            # measured. Still a one-off repair rather than a recurring pass, and
            # each day is its own transaction so no lock is held across it. A
            # normal ``pass`` keeps its budget, because that one IS resumable: it
            # records how far it got.
            return SessionDailyPlan(_days_descending(oldest_day, top), "rebucket", 0)
        covered = state.get(_SESSION_DAILY_META_COVERED, "")
        last_sweep = state.get(_SESSION_DAILY_META_LAST_SWEEP, "")
        # Newest-first, and the hole range is pinned to the previous pass: with
        # no recorded pass (a ledger meeting this table for the first time) the
        # newest three days are the bootstrap window, which is what the upgrade
        # needs for today's half-recorded bucket.
        recent_floor = min(top, last_sweep) if last_sweep else _day_shift(top, -2)
        recent = _days_descending(recent_floor, top)
        days = recent[:max_days]
        frontier = min(recent) if not covered else min(min(recent), covered)
        day = _day_shift(frontier, -1)
        while day >= oldest_day and len(days) < max_days:
            days.append(day)
            day = _day_shift(day, -1)
        ordered = _days_descending(oldest_day, top, only=days)
        return SessionDailyPlan(ordered, "pass", min(len(recent), len(ordered)))

    def mark_session_daily_swept(self, day: str) -> None:
        """Record the newest day this pass has been through, for the NEXT pass.

        This is the frontier that keeps a stale writer's hole bounded: the next
        pass re-derives everything from here forward, so a hole it left is healed
        rather than assumed complete. Written only by a pass that actually got
        through its whole recent window — a truncated pass must leave the old
        value, or the days it skipped would never be looked at again.
        """
        conn = self._connect()
        if conn is None:
            return
        try:
            conn.execute(_SESSION_DAILY_INSERT_META_SQL, (_SESSION_DAILY_META_LAST_SWEEP, day))
            conn.commit()
        except Exception:  # noqa: BLE001 — a missing frontier costs a re-derive
            logger.debug("analytics: could not record the swept day", exc_info=True)

    def commit_session_daily_rebucket(self, *, oldest_day: str, top_day: str) -> bool:
        """Publish a completed zone re-label, in ONE transaction.

        THE POINT OF THE SEPARATE COMMIT: while the sweep is re-labelling, the
        recorded zone is still the OLD one, so the gate's zone check refuses —
        which keeps reads off a half-re-labelled table for as long as the
        mismatch stands, and the mismatch cannot clear except by finishing. This
        flips the table to the new zone only after every day the ledger can
        answer has been re-derived, so after it commits the fast path works again
        and before it commits nothing is served — fail-closed in both directions.

        WHAT IT DOES NOT GUARANTEE, stated because the comments used to overclaim
        it (review R12): a re-label interrupted mid-span leaves days labelled by
        the new rule beside days labelled by the old one, and if the process then
        returns to the OLD zone the zone precondition passes and those days are
        servable. That is harmless for THIS reader, for a reason worth writing
        down: ``aggregate()`` serves window-level facts only, and a call
        misassigned between two days *inside* the window changes no window total,
        while the count check pins the window's total to the ledger's. What the
        gate guarantees is "the served window's total is the ledger's", not "the
        labels belong to the recorded zone".

        IRRELEVANT TODAY, LOAD-BEARING TOMORROW: any future PER-DAY consumer of
        this table — the deferred all-time-from-rollup change, or moving the daily
        chart onto it — inherits the weaker property as it stands and would be
        served misassigned days. Such a read needs its own per-day check; the
        verify pass cannot repair a mixing that preserves each day's call COUNT,
        because both the gate and the verify compare counts.

        Everything outside ``[oldest_day, top_day]`` is DELETED, on both ends.
        Below, because a day the ledger can no longer answer is labelled with the
        old rule and nothing can confirm it; above, because moving west (say) can
        push every local day label one date EARLIER, which strands the buckets the
        old labels produced for the newest date above the new span — a day that
        survives the delete-below and then makes the window count disagree with
        the ledger, i.e. a permanent ``count-mismatch`` out of a repaired table.
        """
        conn = self._connect()
        if conn is None:
            return False
        try:
            conn.execute(
                "DELETE FROM session_daily WHERE day < ? OR day > ?", (oldest_day, top_day)
            )
            # SET, not INSERT-OR-DO-NOTHING: the recorded zone is the OLD one
            # throughout the re-label (that is what keeps reads refusing while
            # it runs), so publishing the new one is exactly what DO NOTHING
            # would refuse to do — and the fast path would stay refused forever.
            conn.execute(_SESSION_DAILY_SET_META_SQL, (_SESSION_DAILY_META_ZONE, _local_zone_key()))
            conn.execute(_SESSION_DAILY_SET_META_SQL, (_SESSION_DAILY_META_COVERED, oldest_day))
            conn.execute(_SESSION_DAILY_SET_META_SQL, (_SESSION_DAILY_META_LAST_SWEEP, oldest_day))
            conn.commit()
            return True
        except Exception:  # noqa: BLE001 — an unpublished rebucket stays refused
            logger.debug("analytics: could not publish the rebucket", exc_info=True)
            try:
                conn.rollback()
            except Exception:  # noqa: BLE001
                pass
            return False

    def session_daily_mismatched_days(self, *, max_days: int) -> list[str]:
        """Days whose bucket total disagrees with the ledger's own row count.

        THE VERIFY HALF of the sweep, and the reason a hole is not permanent.
        A ``lop`` running the pre-rollup binary writes ``calls`` rows without
        maintaining the rollup, and it stamps ``ts_ms`` when it records, so the
        rows it adds can land on any day from the day it started — including a
        day this table was already swept for. The tail check cannot see those
        (it pins only the newest row) and a fixed "newest three days" window
        never reaches them, so they were served as exact for the life of the
        table. Comparing per day finds them wherever they are, and re-deriving
        the day is what removes them.

        Cost: two index-only queries per day, measured at ~2.5 ms per label —
        66.5 ms for the operator's 27-label ledger, ~0.23 s at a full 91-label
        reach, once per process, on the maintenance thread. Cheaper than one of
        the reads it protects, and it does not run at all when the ledger holds
        no rows, so a fresh install and an idle machine pay nothing.

        Bounded twice on purpose: bounded by ``max_days`` so one pass stays one
        pass, and bounded below by ``ledger_whole_from_day`` so a day the prune
        has left partial is never "corrected" down to its remainder — the gate
        refuses windows reaching it, and truncating the bucket would throw away
        the whole-day history the rollup keeps for exactly those windows.
        """
        span = self.ledger_day_span()
        if span is None:
            return []
        oldest_day, newest_day = span
        whole_from = self.session_daily_state().get(_SESSION_DAILY_META_LEDGER_WHOLE, "")
        if whole_from:
            oldest_day = max(oldest_day, whole_from)
        today = _local_day_month(self._now_ms())[0]
        top = max(today, newest_day)
        conn = self._connect()
        if conn is None or max_days <= 0:
            return []
        mismatched: list[str] = []
        try:
            for day in _days_descending(oldest_day, top):
                if len(mismatched) >= max_days:
                    break
                start_ms = _local_day_bounds_ms(day)[0]
                end_ms = _local_day_bounds_ms(day)[1]
                ledger = conn.execute(
                    "SELECT COUNT(*) FROM calls WHERE ts_ms >= ? AND ts_ms < ?",
                    (start_ms, end_ms),
                ).fetchone()
                rolled = conn.execute(
                    "SELECT COALESCE(SUM(calls), 0) FROM session_daily WHERE day = ?", (day,)
                ).fetchone()
                if int(ledger[0] or 0) != int(rolled[0] or 0):
                    mismatched.append(day)
        except Exception:  # noqa: BLE001 — a verify pass that cannot run heals nothing
            logger.debug("analytics: could not verify session_daily days", exc_info=True)
        return mismatched

    def rederive_session_daily_day(self, day: str, *, rebucket: bool = False) -> int | None:
        """Rebuild one local day's buckets from the ledger. ``None`` = not committed.

        Returns the number of buckets written (0 is a legitimate answer: a day
        with no calls is COMPLETE and empty, not missing), or ``None`` when the
        transaction did not commit — which is what stops the coverage watermark
        from advancing past a day that is not actually there.

        ``BEGIN IMMEDIATE``, not a bare transaction: without it the SELECT runs
        outside the write transaction and a call committed between the DELETE
        and the INSERT is silently dropped from the rollup until the next sweep.
        Holding the write lock also means no writer can interleave, and under WAL
        no reader can observe the uncommitted DELETE — so a report never sees a
        half-rebuilt day (it sees the old whole day or the new whole day).

        Runs on the store-maintenance thread (``asyncio.to_thread``), through the
        store's own per-thread connection, which is the same discipline the
        session-name backfill already follows: it is never the FIRST connection
        to a fresh file (the pass runs after the recorder exists) and it inherits
        ``busy_timeout`` and the bounded write retry.
        """
        if not self._has_session_daily:
            return None
        conn = self._connect()
        if conn is None:
            return None
        start_ms, end_ms = _local_day_bounds_ms(day)
        try:
            if conn.in_transaction:
                conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            recorded = conn.execute(
                "SELECT value FROM session_daily_meta WHERE key = ?",
                (_SESSION_DAILY_META_ZONE,),
            ).fetchone()
            current_zone = _local_zone_key()
            if recorded is not None and str(recorded[0]) != current_zone and not rebucket:
                # A normal pass must not re-label under a new zone: days derived
                # by the old rule would sit beside days derived by the new one
                # while the meta still named a single zone. Recovery is
                # ``rebucket=True``, which the worklist selects for the whole
                # span and which withholds the new zone until the span is done —
                # so the gate refuses (stale zone) for the entire re-label and
                # nothing can observe a mixed table.
                conn.rollback()
                logger.debug(
                    "analytics: not re-deriving %s: buckets are in zone %s, process is in %s",
                    day,
                    recorded[0],
                    current_zone,
                )
                return None
            conn.execute(_SESSION_DAILY_INSERT_META_SQL, (_SESSION_DAILY_META_ZONE, current_zone))
            conn.execute("DELETE FROM session_daily WHERE day = ?", (day,))
            cursor = conn.execute(
                _SESSION_DAILY_REDERIVE_SQL, (day, self._now_ms(), start_ms, end_ms)
            )
            written = int(cursor.rowcount or 0)
            conn.execute(_SESSION_DAILY_COVERAGE_SQL, (_SESSION_DAILY_META_COVERED, day))
            conn.commit()
            return written
        except Exception:  # noqa: BLE001 — a failed chunk leaves a consistent table
            logger.debug("analytics: could not re-derive %s", day, exc_info=True)
            try:
                conn.rollback()
            except Exception:  # noqa: BLE001
                pass
            return None

    def _read_connection(self) -> sqlite3.Connection | None:
        """A FRESH, short-lived connection for a read, or None when unavailable.

        Reads deliberately do not reuse the cached per-thread connection the
        writes use. This store is written from a background thread and read
        from the event-loop thread, and in WAL a long-lived reader connection
        can hold a snapshot that predates the writer's latest commit — the
        reader would then show stale (or empty) totals until it happened to
        start a new read transaction. A fresh connection per ``aggregate`` call
        always sees the newest committed state, and the read is infrequent (a
        report opening, not a hot path), so the connect cost is irrelevant.

        The file already exists by read time in every real path (a read only
        matters once something has been written), but ``_connect`` is called
        first so a first-ever read still creates the schema rather than raising
        on a missing table.
        """
        if self._connect() is None:
            return None
        try:
            conn = sqlite3.connect(str(self._db_path), timeout=5.0)
            conn.execute("PRAGMA busy_timeout=%d" % _BUSY_TIMEOUT_MS)
            conn.execute("PRAGMA cache_size=-16000")
            conn.execute("PRAGMA temp_store=MEMORY")
            return conn
        except Exception:  # noqa: BLE001 — a read that cannot open is empty
            logger.debug("analytics: cannot open read connection", exc_info=True)
            return None

    # -- reads ---------------------------------------------------------------
    def _session_names(self, conn: sqlite3.Connection) -> dict[str, str]:
        try:
            rows = conn.execute("SELECT session_id, name FROM session_names").fetchall()
        except Exception:  # noqa: BLE001
            return {}
        return {str(sid): str(name) for sid, name in rows if name}

    def aggregate(
        self,
        *,
        since_ms: int | None = None,
        until_ms: int | None = None,
        session_id: str | None = None,
    ) -> UsageAggregate:
        """Sum the ledger into one :class:`UsageAggregate`.

        Optionally scoped to a time window and/or a single session. The result
        carries flat totals, a per-provider breakdown, and a per-session
        breakdown (each a one-level :class:`UsageAggregate`) so the report can
        render every table it needs from a single call. An unopenable or empty
        store returns a zeroed aggregate, which the screen renders as "no data
        yet" rather than an error.

        TWO PATHS, ONE ANSWER. The same three grouped reads exist twice: over
        ``session_daily`` (the maintained day-grain rollup, cheap, and what the
        panel opens with) and over ``calls`` (the raw ledger, the original shape
        and now the FALLBACK). Which one runs is decided by
        :meth:`_session_daily_window`, which returns a refusal reason instead of
        a window whenever any precondition does not hold. FAIL CLOSED is the
        whole point: a wrong fast-path number is far worse than a slow one, so
        every precondition is checked and the ledger path — today's behaviour,
        bit for bit — runs otherwise.

        The two paths assemble their rows through :meth:`_assemble_aggregate`,
        so `dataclasses.asdict` equality between them is structural rather than
        a thing two code blocks are separately trusted to maintain.

        ONE SNAPSHOT FOR THE WHOLE ANSWER (review R13). Every statement here —
        the gate's five checks, its count verification, and all three grouped
        reads — runs inside ONE ``BEGIN DEFERRED``. Without it each statement is
        autocommit and therefore a different WAL snapshot: the gate could approve
        a window on rows the read then no longer sees, which is precisely the
        hole the count check exists to close, and the ledger path's three scans
        could likewise disagree with each other about totals that are supposed
        to sum to the headline. A read transaction cannot block a writer under
        WAL, so the cost is a slightly longer-lived read snapshot and nothing
        else.
        """
        conn = self._read_connection()
        if conn is None:
            return UsageAggregate()
        try:
            if not conn.in_transaction:
                try:
                    conn.execute("BEGIN DEFERRED")
                except sqlite3.OperationalError:
                    # Losing the pin degrades to the pre-R13 behaviour (each
                    # statement its own snapshot), never to a wrong number, so
                    # it is logged rather than fatal.
                    logger.debug("analytics: could not pin a read snapshot", exc_info=True)
            window, refusal = self._session_daily_window(conn, since_ms, until_ms)
            if window is not None:
                try:
                    self._last_aggregate_source = "rollup"
                    self._last_aggregate_refusal = ""
                    return self._session_daily_aggregate(conn, window, session_id)
                except Exception:  # noqa: BLE001 — a fast path that fails is a slow path
                    logger.debug(
                        "analytics: session_daily read failed, using the ledger", exc_info=True
                    )
                    refusal = "rollup-read-failed"
            self._last_aggregate_source = "ledger"
            self._last_aggregate_refusal = refusal
            # Named, not silent: a refusal that never expires is a feature that
            # silently stopped working, and the only way to see that on a real
            # machine is to say which precondition failed.
            logger.debug("analytics: aggregate on the ledger (%s)", refusal)
            return self._ledger_aggregate(
                conn, since_ms=since_ms, until_ms=until_ms, session_id=session_id
            )
        finally:
            try:
                # End the R13 read transaction before closing: a read snapshot
                # left open holds the WAL back from checkpointing for as long as
                # the connection lives, and rolling back is what makes the next
                # caller start from a fresh snapshot rather than a stale one.
                if conn.in_transaction:
                    conn.rollback()
            except Exception:  # noqa: BLE001 — closing is what matters
                pass
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    @property
    def last_aggregate_source(self) -> str:
        """WHICH path the last :meth:`aggregate` took: ``rollup``, ``ledger`` or ``""``.

        The gate is only trustworthy if its refusals are observable, and a
        timing assertion is the wrong instrument for that (it is a bet on
        machine load — AGENTS.md §Timing). This is the structural fact instead:
        a test asserts the path, never a duration.
        """
        return self._last_aggregate_source

    @property
    def last_aggregate_refusal(self) -> str:
        """WHY the last :meth:`aggregate` left the fast path, or ``""`` if it did not.

        The companion to :attr:`last_aggregate_source`, and the reason it exists:
        on a real machine "the panel is slow" is the same symptom whether the
        sweep has not finished (``no-coverage``, self-clearing) or the zone was
        poisoned (``zone-changed``, cleared by the next rebucket) or the table is
        the wrong shape (``no-rollup-table``, a bug). Only the reason separates
        them, and a refusal nobody can name is a refusal nobody can debug.
        """
        return self._last_aggregate_refusal

    def _ledger_aggregate(
        self,
        conn: sqlite3.Connection,
        *,
        since_ms: int | None,
        until_ms: int | None,
        session_id: str | None,
    ) -> UsageAggregate:
        """The original read: three grouped scans of the raw ``calls`` ledger.

        Unchanged apart from taking its connection from the caller and sharing
        the row-set assembly with the rollup path, so the fallback really is
        today's behaviour rather than a re-derivation of it.
        """
        where: list[str] = []
        params: list[Any] = []
        if since_ms is not None:
            where.append("ts_ms >= ?")
            params.append(int(since_ms))
        if until_ms is not None:
            where.append("ts_ms < ?")
            params.append(int(until_ms))
        if session_id is not None:
            where.append("session_id = ?")
            params.append(session_id)
        clause = (" WHERE " + " AND ".join(where)) if where else ""

        # Substitute a constant 0 for any optional component column this DB lacks
        # (a failed/old-DB migration, review C2 generalised): an absent ``c_*``
        # reads as 0 rather than failing the whole query on a missing column. The
        # base ``c_*`` columns (the original eight) are not optional and always
        # summed. Positions stay a contract with ``_aggregate_from_row``.
        def _component_expr(key: str) -> str:
            col = f"c_{key}"
            present = col not in _OPTIONAL_COLUMN_NAMES or col in self._present_optional
            return f"SUM({col})" if present else "0"

        component_sum = ", ".join(_component_expr(key) for key in COMPONENT_KEYS)
        # Order is a contract with ``_aggregate_from_row``, which indexes this
        # tuple positionally: cost_micro and cost_known_calls come after the
        # token sums and before the component sums. When the cost columns are
        # absent (a failed migration, review C2), substitute constant 0 sums so
        # the positions still line up and the report shows $— instead of the
        # query failing on a missing column.
        cost_cols = "SUM(cost_micro), SUM(cost_known)" if self._has_cost else "0, 0"
        # The decode measures, appended AFTER the component block so every
        # position above keeps its meaning for ``_aggregate_from_row``. These
        # three are in ``_MIGRATION_COLUMNS``, hence in
        # ``_OPTIONAL_COLUMN_NAMES``, so a ledger that predates them (or whose
        # ALTER failed) substitutes constant 0 sums and reads as UNKNOWN —
        # ``decode_calls = 0`` — rather than failing the query or claiming a
        # measured zero. That is the same treatment ``cost_cols`` and
        # ``component_sum`` already get, and it is what keeps the ledger path
        # answering on an un-migrated copy.
        decode_cols = ", ".join(
            f"SUM({name})" if name in self._present_optional else "0"
            for name in _DECODE_MEASURE_COLUMNS
        )
        base_cols = (
            "COUNT(*), SUM(ok), SUM(input_tokens), SUM(output_tokens), "
            "SUM(cache_read_tokens), SUM(cache_write_tokens), "
            f"SUM(reasoning_tokens), SUM(context_tokens), {cost_cols}"
        )
        select_cols = f"{base_cols}, {component_sum}, {decode_cols}"
        try:
            top = conn.execute(f"SELECT {select_cols} FROM calls{clause}", params).fetchone()
            per_provider = conn.execute(
                f"SELECT provider, {select_cols} FROM calls{clause} "
                "GROUP BY provider ORDER BY provider",
                params,
            ).fetchall()
            # The edge rides the GROUP BY the query already computes rather than
            # costing a second pass. ``_PARENT_EDGE_SQL`` is THE rule, shared
            # verbatim with the ``/session`` subtree walk
            # (``_canonical_parents``) so the two surfaces cannot drift into
            # disagreeing about who a session's parent is (review F1). Measured
            # +6 ms on 475k rows, against +58 ms for a global recursive CTE and
            # 610 ms (vs 290) for widening the GROUP BY to two columns, which
            # forces a temp B-tree for identical output.
            parent_col = _PARENT_EDGE_SQL if self._has_parent_column() else "''"
            per_session = conn.execute(
                f"SELECT session_id, {parent_col}, {select_cols} FROM calls{clause} "
                "GROUP BY session_id ORDER BY session_id",
                params,
            ).fetchall()
            names = self._session_names(conn)
        except Exception:  # noqa: BLE001 — a report must never raise
            logger.debug("analytics: aggregate query failed", exc_info=True)
            return UsageAggregate()

        return self._assemble_aggregate(top, per_provider, per_session, names)

    def _session_daily_window(
        self, conn: sqlite3.Connection, since_ms: int | None, until_ms: int | None
    ) -> tuple[tuple[str, str | None] | None, str]:
        """THE GATE. Returns ``((day_lo, day_hi), "")`` to serve the rollup.

        Any other outcome is ``(None, reason)`` and the caller runs the ledger
        query unchanged. There is deliberately no third option: this answers
        "may the rollup be trusted for this window", never "is the rollup close
        enough". A window it cannot prove is a window it refuses, because the
        cost of a wrong number on this screen is not comparable to the cost of
        being slow (the operator's rule: wrong beats slow).

        The five preconditions, and why each one can fail on a real machine:

        ``no-rollup-table``  the schema script aborted before the CREATE TABLE,
            or this is a ledger old enough that it never ran it.
        ``empty-ledger``     nothing to serve; the ledger path is trivially fast.
        ``no-parent-column``  a ledger predating ``parent_session_id``. The
            rollup's buckets are derived from the SAME snapshots, so their
            edges would be visible where the ledger's ``_PARENT_EDGE_SQL``
            substitutes ``''`` — the two surfaces would disagree about the tree.
            Kept as DEFENCE IN DEPTH, and the honest scope of that: through
            ``aggregate()`` the rollup read is never reached in this state,
            because this refusal fires first. The read also substitutes ``''``
            when the predicate is false (round 1 Q2), which is what makes it
            safe if the guard is ever bypassed — but the guarded shape itself is
            NOT closed, and the count check cannot see an edge divergence by
            construction. See the note above the substitution in
            :meth:`_session_daily_aggregate` for the measured difference.
            ``_migrate`` normally makes the state unreachable anyway, so this is
            named rather than silently absent.
        ``not-day-aligned``  ``aggregate()`` accepts arbitrary millisecond
            bounds; the rollup is day-grain. A bound that is not the first
            instant of a local day cannot be expressed as a day range, so the
            ledger answers it. This is the assumption the whole design rests on
            (both real callers are day-aligned or unbounded) and therefore the
            first thing the gate refuses.
        ``zone-changed``     the buckets were labelled in a different local zone
            (travel, a laptop moved across a zone, a re-run under ``TZ=``).
            Historic buckets are then labelled by the old rule while the read
            derives local midnights by the new one, which misattributes rows
            near every day boundary by up to the offset delta. This is a
            refusal the sweep is expected to CLEAR, not one it lives with: the
            worklist sees the mismatch and re-labels every day the ledger can
            still answer in ONE pass (its work is bounded by the ledger's own
            day span, not by any per-pass budget), publishing the new zone only
            once the whole span is done (``commit_session_daily_rebucket``).
            Until that commits, the recorded zone is the old one and reads keep
            refusing — so the state is fail-closed while it is being repaired,
            which is why this reason must never be treated as a permanent
            condition (review R2, R11).
        ``no-coverage``      the backfill has not swept far enough down yet: days
            at or after ``covered_from_day`` are complete, anything older is a
            hole. This is also the state of every existing ledger on the upgrade
            launch, and of a rollup whose tables exist but hold nothing — a
            missing ``covered_from_day`` with no zone recorded (review round 1
            Q1: the two states are distinguishable and this is the label for the
            one with nothing to mislabel).
        ``empty-window``     the day range is empty (``until_ms`` is not after
            ``since_ms`` once both are day-aligned). Not an error, but the
            ledger answers it exactly, so there is nothing to gain here.
        ``unreadable: <T>``  a rollup or meta read raised — a schema script that
            lost its tail, a file that went read-only mid-open. Nothing can be
            proven about the table, so nothing is served from it.
        ``ledger-bottom-partial``  the retention prune cut INSIDE the ledger's
            oldest surviving day. The rollup holds that day whole while the
            ledger holds only its remainder, so a window including it would
            over-count. The prune records where the cut landed
            (``ledger_whole_from_day``); this refuses windows reaching below it.
        ``tail-unsynced``    the ledger's newest row is newer than the rollup's.
            The two advance in one transaction, so this means something wrote
            ``calls`` WITHOUT maintaining the rollup — a ``lop`` still running
            the pre-rollup binary. Cheap to check (both sides are an indexed
            MAX) and it is the difference between "the rollup is current" and
            "the rollup is current as of whenever it was last written". A rollup
            that was emptied while its meta kept a matching zone arrives here
            too (``0 != the ledger's newest``), which is why there is no separate
            empty-rollup branch (review R7) — but the empty-with-empty-meta state
            is refused earlier, as ``no-coverage`` (round 1 Q1).

        ``count-mismatch``   the window's own row count is not the ledger's. The
            other checks each pin a boundary — the tail pins the newest row,
            coverage the oldest day, the zone the labelling rule — so a hole in
            the MIDDLE of a window is invisible to all of them, and a pre-rollup
            writer leaves exactly that as soon as a maintained process writes a
            newer row. Compared directly (21.8-26.7 ms on a 1.2 M-call ledger;
            see the precondition's comment for what share of the fast path that
            is — quoting this check without its pair is how it came to be
            described as ~5 ms twice) rather
            than inferred, because this is the one that decides whether a total
            is right. It is also the check that makes a hole SELF-CLEARING
            rather than permanent: the sweep verifies day by day and re-derives
            the days that disagree (``session_daily_mismatched_days``), so the
            refusal lasts until the next launch instead of for the life of the
            table (review R3).

        ``rollup-read-failed`` is the one post-hoc reason, not returned here: it
        is set by :meth:`aggregate` when the gate said yes and the rollup query
        then raised. A fast path that cannot answer is a slow path, so that is a
        fallback rather than an error — but it is logged, because a fast path
        that always throws is a bug dressed as correctness.

        The window is returned as a half-open ``day`` string range for
        ``day >= lo AND day < hi``, built from ``_local_day_month`` — the same
        function the writer buckets with, so there is one spelling of "which day
        is this". ``day_lo`` is additionally clamped up to the ledger's oldest
        day: post-prune the rollup can hold days the ledger has dropped, and
        serving them from an unbounded window would return rows the ledger path
        cannot.
        """
        if not self._has_session_daily:
            return None, "no-rollup-table"
        if since_ms is not None and not _is_day_boundary(int(since_ms)):
            return None, "not-day-aligned"
        if until_ms is not None and not _is_day_boundary(int(until_ms)):
            return None, "not-day-aligned"
        if not self._has_parent_column():
            return None, "no-parent-column"
        try:
            span = conn.execute("SELECT MIN(ts_ms), MAX(ts_ms) FROM calls").fetchone()
            oldest_raw = None if span is None else span[0]
            newest_raw = None if span is None else span[1]
            if oldest_raw is None or newest_raw is None:
                return None, "empty-ledger"
            rollup_span = conn.execute(
                "SELECT MIN(day), MAX(max_ts_ms) FROM session_daily"
            ).fetchone()
            meta = {
                str(row[0]): str(row[1])
                for row in conn.execute("SELECT key, value FROM session_daily_meta")
            }
        except Exception as exc:  # noqa: BLE001 — an unreadable rollup has no fast path
            logger.debug("analytics: session_daily gate could not read state", exc_info=True)
            return None, f"unreadable: {type(exc).__name__}"
        # The zone refusal only applies when a zone was actually RECORDED. The
        # writer latches it in the same transaction as the first bucket, so a
        # missing zone means there are no buckets to have mislabelled: an empty
        # ``session_daily`` *and* an empty meta is the state of every existing
        # ledger on the upgrade launch, and the honest reason there is
        # ``no-coverage`` (the sweep has not run yet), not a zone problem that
        # does not exist. Both states are distinguished deliberately, because a
        # diagnostic that names the wrong cause costs the next reader an hour
        # (review round 1 Q1).
        recorded_zone = meta.get(_SESSION_DAILY_META_ZONE, "")
        if recorded_zone and recorded_zone != _local_zone_key():
            return None, "zone-changed"
        covered = meta.get(_SESSION_DAILY_META_COVERED, "")
        if not covered:
            return None, "no-coverage"
        # The newest row on each side is the in-sync check. The ledger side is an
        # indexed MAX (``idx_calls_ts``); the rollup side scans its own 9 060
        # buckets (1.1 MB, ~1-2 ms) because the PRIMARY KEY is the day/session/
        # provider grain rather than ``max_ts_ms`` — an index for it would cost
        # every write to save a low single-digit millisecond on a read that is
        # already two orders of magnitude inside its budget.
        if int(rollup_span[1] or 0) != int(newest_raw):
            return None, "tail-unsynced"
        ledger_day = _local_day_month(int(oldest_raw))[0]
        day_lo = (
            ledger_day if since_ms is None else max(_local_day_month(int(since_ms))[0], ledger_day)
        )
        day_hi = None if until_ms is None else _local_day_month(int(until_ms))[0]
        if day_hi is not None and day_hi <= day_lo:
            # An empty half-open range is not an error, but it is also not worth
            # a rollup query: the ledger answers it exactly and instantly.
            return None, "empty-window"
        if covered > day_lo:
            return None, "no-coverage"
        whole_from = meta.get(_SESSION_DAILY_META_LEDGER_WHOLE)
        if whole_from and day_lo < whole_from:
            return None, "ledger-bottom-partial"
        # THE LAST PRECONDITION, and the only one that checks the CONTENT rather
        # than the bookkeeping: the served window's row count must be the
        # ledger's row count. Both sides are index-only (``COUNT(*)`` rides
        # ``idx_calls_ts``, the rollup side is 9k rows), but the cost is a
        # function of the WINDOW rather than of the table: measured 21.8 ms for a
        # 30-day window and 26.7 ms unbounded on a 1.2 M-call ledger (QA's own
        # run of the same SQL: 22.6 / 24.1 ms), because on a ledger that is all
        # recent history a 30-day window IS the whole file. It converges toward
        # ~5 ms as the file fills out, a 30-day window over 90 days of history
        # scanning a third of the rows.
        #
        # SAYING WHAT THAT IS A SHARE OF, because the last version of this
        # comment mixed two sessions: against the recorded shipping pair —
        # 187 ms wall / 166 ms CPU, both arms at load ~215-280 — it is roughly
        # an EIGHTH (21.8 / 187 = 12 % of wall, 13 % of CPU; 15-17 % on QA's
        # slightly slower clock for the same SQL). The ~20 % figure that used to
        # sit here was 26.7 ms over the SUPERSEDED 123 ms arm, which is the
        # error this PR was already corrected for once. Either way it pays for
        # itself on every read rather than only in the sweep, because a wrong
        # total is not a diagnostic.
        #
        # WHY IT IS WORTH THAT: every other check pins a boundary. The tail
        # check pins the NEWEST row, coverage pins the OLDEST day, the zone pins
        # the labelling rule — so a hole in the MIDDLE of the window is invisible
        # to all of them, and a ``lop`` on the pre-rollup binary writes exactly
        # that whenever a maintained process then writes a newer row. A count
        # mismatch is that hole: rows the ledger has and the buckets do not.
        # Refusing costs latency; serving costs a total the ledger disagrees with.
        try:
            start_ms = _local_day_bounds_ms(day_lo)[0]
            end_ms = None if day_hi is None else _local_day_bounds_ms(day_hi)[0]
            counts = conn.execute(
                "SELECT (SELECT COUNT(*) FROM calls WHERE ts_ms >= ? AND ts_ms < ?), "
                "(SELECT COALESCE(SUM(calls), 0) FROM session_daily "
                " WHERE day >= ? AND day < ?)",
                (
                    start_ms,
                    _UNBOUNDED_MS if end_ms is None else end_ms,
                    day_lo,
                    "9999-99-99" if day_hi is None else day_hi,
                ),
            ).fetchone()
            if counts is None or int(counts[0] or 0) != int(counts[1] or 0):
                logger.debug(
                    "analytics: session_daily window count %s != ledger %s",
                    None if counts is None else counts[1],
                    None if counts is None else counts[0],
                )
                return None, "count-mismatch"
        except Exception as exc:  # noqa: BLE001 — an unverifiable window is not servable
            logger.debug("analytics: session_daily count check failed", exc_info=True)
            return None, f"unreadable: {type(exc).__name__}"
        return (day_lo, day_hi), ""

    def _session_daily_aggregate(
        self,
        conn: sqlite3.Connection,
        window: tuple[str, str | None],
        session_id: str | None,
    ) -> UsageAggregate:
        """The three grouped reads, over ``session_daily`` instead of ``calls``.

        Deliberately the same shape as ``_ledger_aggregate``: one flat sum, one
        ``GROUP BY provider``, one ``GROUP BY session_id`` — the same columns in
        the same order, so ``_aggregate_from_row`` reads either without knowing.
        The only difference beyond the table is the edge: ``MAX(parent_session_id)``
        over the buckets, which is the same string as ``_PARENT_EDGE_SQL`` over
        the rows (NULL-ignoring MAX over per-bucket NULL-ignoring MAXs), and the
        per-session row set is identical because the grain carries every session
        the ledger holds — including the empty id the real ledger has 224 rows
        for, which ``by_session`` keys today.

        ``ORDER BY`` on both groupings, and the same in ``_ledger_aggregate``:
        the route serialises these maps in dict order, so "the payload is
        byte-identical between the two paths" needs the row order pinned rather
        than left to whichever plan SQLite picks. It costs nothing — both
        groupings are already sorted by a B-tree to compute the GROUP BY.
        """
        day_lo, day_hi = window
        where = ["day >= ?"]
        params: list[Any] = [day_lo]
        if day_hi is not None:
            where.append("day < ?")
            params.append(day_hi)
        if session_id is not None:
            where.append("session_id = ?")
            params.append(session_id)
        clause = " WHERE " + " AND ".join(where)
        sums = _SESSION_DAILY_READ_COLUMNS_SQL
        # THE EDGE DEGRADES WITH THE LEDGER'S SCHEMA, exactly as the ledger path
        # degrades (review round 1 Q2). A ledger missing ``calls.parent_session_id``
        # cannot express an edge, so ``_ledger_aggregate`` substitutes ``''`` —
        # and if this read kept serving ``MAX(parent_session_id)`` from its own
        # buckets, the two paths would disagree on the whole ``session_parents``
        # side map while every call COUNT still matched, which is a divergence the
        # count check is blind to by construction. That state is unreachable in
        # practice (``_migrate`` adds the column, and nothing drops it), which is
        # why the gate also refuses it outright with ``no-parent-column``.
        #
        # WHAT THIS DOES AND DOES NOT CLOSE (review F1, QA Q4 — the earlier text
        # here claimed more than the code does): the substitution is keyed on
        # ``_has_parent_column()``, the SAME predicate the guard uses, so through
        # ``aggregate()`` it is unreachable — a false predicate refuses
        # ``no-parent-column`` and the rollup read never runs. What it closes is
        # the flag-false shape, where both paths then report no edges instead of
        # one reporting the rollup's. The shape round 1 measured — the column
        # renamed away on a ledger whose ``session_daily`` still holds edges — is
        # NOT closed: ``_migrate`` re-adds the column, so the flag is true, the
        # substitution does not apply, and the two maps still disagree (6 533 vs
        # 0 at live scale) while every call count matches. That state needs an
        # out-of-band edit no product path performs, and the guard is therefore
        # defence in depth rather than an enforced agreement — with the count
        # check blind to a side-map divergence by construction, a future read
        # that keys on these edges should verify them itself.
        edge = "MAX(parent_session_id)" if self._has_parent_column() else "''"
        top = conn.execute(f"SELECT {sums} FROM session_daily{clause}", params).fetchone()
        per_provider = conn.execute(
            f"SELECT provider, {sums} FROM session_daily{clause} "
            "GROUP BY provider ORDER BY provider",
            params,
        ).fetchall()
        per_session = conn.execute(
            f"SELECT session_id, {edge}, {sums} FROM session_daily{clause} "
            "GROUP BY session_id ORDER BY session_id",
            params,
        ).fetchall()
        names = self._session_names(conn)
        return self._assemble_aggregate(top, per_provider, per_session, names)

    def _assemble_aggregate(
        self,
        top: Iterable[Any] | None,
        per_provider: Sequence[Any],
        per_session: Sequence[Any],
        names: dict[str, str],
    ) -> UsageAggregate:
        """Build the :class:`UsageAggregate` from the three grouped row sets.

        SHARED BY BOTH PATHS ON PURPOSE. The equivalence the gate promises is
        "``dataclasses.asdict`` is identical", and the cheapest way to keep that
        true is for exactly one block of code to turn rows into the result: the
        two paths then differ only in which table the rows came from and in
        whether the parent edge column is ``_PARENT_EDGE_SQL`` or a
        ``MAX(parent_session_id)`` over buckets of it. Two assemblers would be
        two places to drift.

        Row shapes, both satisfying this function: ``top`` is the flat sum row;
        ``per_provider`` rows are ``(provider, <sums>)``; ``per_session`` rows
        are ``(session_id, parent_edge, <sums>)``.
        """
        result = _aggregate_from_row(top)
        result.by_provider = {
            str(row[0]): _aggregate_from_row(row[1:]) for row in per_provider if row[0]
        }
        parents: dict[str, str] = {}
        for row in per_session:
            sid = str(row[0])
            parent = str(row[1] or "")
            agg = _aggregate_from_row(row[2:])
            # Stash the human name (when known) on the id key's aggregate via a
            # side map the caller reads; kept on the object would widen the
            # dataclass for one table, so the report reads names from here.
            result.by_session[sid] = agg
            # ``_PARENT_EDGE_SQL`` already discarded the empty and self edges in
            # SQL, before the MAX. The ``parent != sid`` test is kept as a cheap
            # belt-and-braces for the ``''`` fallback branch above (an old ledger
            # with no parent column), NOT as the self-edge rule — doing it here
            # rather than in SQL is precisely what lost a real edge to a lexical
            # tie-break before review F1.
            if parent and parent != sid:
                parents[sid] = parent
        # Attach names as an attribute the report layer reads without widening
        # the dataclass contract used elsewhere.
        result_session_names: dict[str, str] = {
            sid: names.get(sid, "") for sid in result.by_session
        }
        setattr(result, "session_names", result_session_names)
        # The parent edges the /analytics table re-partitions itself with. Same
        # side-map convention as ``session_names`` and for the same reason: one
        # table's structure is not worth widening a dataclass three other
        # consumers (including the desktop HTTP route) also read.
        #
        # DESKTOP ROUTE, DELIBERATELY FLAT (review F4): because this is a side
        # attribute, ``dataclasses.asdict`` drops it, so ``/v1/desktop/analytics``
        # keeps serving OWN per-session figures while the TUI shows tree totals.
        # That is the intended split, not an oversight — the HTTP route is a raw
        # per-session data feed whose consumers do their own grouping, and the
        # rollup is a presentation choice made by the screen that can also draw
        # the indented children explaining it. Rolling up in the payload would
        # give clients a column that no longer sums to the total they are also
        # served, with nothing on the wire to say why. A client wanting the tree
        # should be given the edges explicitly (a new, versioned field), not a
        # silently re-scoped existing one.
        #
        # WINDOW RULE: ``since_ms``/``until_ms`` filter CALLS, then the rollup
        # runs over whatever survived. A child's calls can fall outside a window
        # containing its parent's; any other rule makes the per-session column
        # stop summing to the headline total, which is the invariant this whole
        # re-partition exists to protect.
        setattr(result, "session_parents", parents)
        return result

    def _has_parent_column(self) -> bool:
        """Whether this DB carries ``parent_session_id`` (absent on old ledgers).

        Reads the migration's own record rather than re-inspecting the schema:
        an absent column must degrade to "no edges, every session is a root",
        which renders exactly today's flat table.
        """
        return "parent_session_id" in self._present_optional

    def session_report(
        self, session_id: str, *, recent_limit: int = 12, channels: bool = False
    ) -> SessionReport:
        """Read one exact session ID without creating, migrating or pricing data.

        A single explicit read transaction pins all queries to the same WAL
        snapshot, even if the recorder commits between totals and recent rows.
        ``channels=True`` opts into the channel ledger's rows for this session
        (``channel_calls``, grouped like :meth:`channel_breakdown`) read on the
        SAME connection inside the same transaction, so a caller that shows
        both never renders a channel row beside inference totals from a
        different committed state — the property the desktop report route's
        docstring promises. The flag is OFF by default because the TUI's own
        ``sessions.report`` caller does not render the section, and an unasked
        read should not pay for it.
        Inspect columns on THIS connection rather than writer migration flags:
        diagnostics must also work against a read-only, older ledger. Missing
        optional fields remain unknown, not invented successes or zero timings.

        SCAN ECONOMY. The report's fields come from three statements, not the ~9
        it used to walk: one flat totals scan (which also carries the
        missing/unknown/first/last figures, because they read the same rows), ONE
        combined ``GROUP BY purpose, outcome, provider, model_id, billing_basis`` that the three
        breakdowns are re-derived from, and the recent-rows tail. The merge is
        safe because every measure is an additive integer: summing the finest
        grouping's counts per (provider, model_id) or per purpose gives exactly
        what the separate GROUP BYs returned, and the key sets are identical by
        construction. On the operator's busiest real session (27,974 calls) that
        is what takes the read from ~1.7 s to well under the one-second target;
        the equivalence is pinned by
        ``tests/unit/analytics/test_session_report_equivalence.py``, which
        compares this against a frozen copy of the pre-change statements over the
        same database.
        """
        conn: sqlite3.Connection | None = None
        try:
            if not self._db_path.exists():
                return SessionReport(session_id=session_id)
            conn = sqlite3.connect(
                self._db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5
            )
            conn.execute("PRAGMA cache_size=-16000")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("BEGIN")
            columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(calls)")}
            if not {"session_id", "provider", "model_id", "ts_ms", "id"} <= columns:
                return SessionReport(session_id=session_id, available=False)

            def col(name: str, default: str = "0") -> str:
                # Names are code-owned constants, never user input. Only the ID
                # is caller supplied, and every query binds it as a parameter.
                return name if name in columns else default

            sums = ["COUNT(*)", f"SUM({col('ok')})"]
            sums += [
                f"SUM({col(name)})"
                for name in (
                    "input_tokens",
                    "output_tokens",
                    "cache_read_tokens",
                    "cache_write_tokens",
                    "reasoning_tokens",
                    "context_tokens",
                    "cost_micro",
                    "cost_known",
                    *(f"c_{key}" for key in COMPONENT_KEYS),
                    # The decode measures, last for the same reason the
                    # ``session_daily`` projection appends them: the tuple is
                    # positional and ``_aggregate_from_row`` indexes it. An
                    # absent column (a ledger that predates them, or whose ALTER
                    # failed) substitutes 0 via ``col``, which reads as UNKNOWN
                    # through ``decode_calls`` rather than as a measured zero.
                    # ``SessionReport.by_model`` inherits all three from this
                    # same grouped scan, so the per-model table costs no
                    # additional read.
                    *_DECODE_MEASURE_COLUMNS,
                )
            ]
            measures = ", ".join(sums)
            scope = " FROM calls WHERE session_id = ?"
            params = (session_id,)
            usage = col("usage_reported", "NULL")
            # The three timing summaries ride this scan too. They need
            # conditional aggregates rather than a WHERE clause so that each
            # column is judged independently — the old statements each re-scanned
            # the session to drop rows whose OWN column was the "no sample"
            # ``-1`` sentinel, and a shared ``AND x >= 0`` would silently start
            # requiring all three samples at once. ``first_reasoning_ms`` is
            # deliberately NOT one of them: it is a recorded column with its own
            # reader's job to come, and widening this tuple would shift the
            # positional ``fields`` projection below (the oracle in
            # ``test_session_report_equivalence`` pins the equivalence of the
            # whole report key for key). An absent column (a
            # pre-timing ledger) still reads count 0 with NULL mean/min/max
            # rather than a fabricated 0 ms.
            timing_columns = [
                (name, col(name, "NULL")) for name in ("duration_ms", "ttft_ms", "preparation_ms")
            ]
            timing_select = ", ".join(
                f"COUNT(CASE WHEN {expression} >= 0 THEN {expression} END), "
                f"AVG(CASE WHEN {expression} >= 0 THEN {expression} END), "
                f"MIN(CASE WHEN {expression} >= 0 THEN {expression} END), "
                f"MAX(CASE WHEN {expression} >= 0 THEN {expression} END)"
                for _, expression in timing_columns
            )
            # ONE scan for the headline figures. ``SUM(x = 0)`` counts rows where
            # the comparison is true and ignores the NULL rows, which is what the
            # separate statement did and why an absent column still reads 0.
            top = conn.execute(
                f"SELECT {measures}, SUM({usage} = 0), SUM({usage} IS NULL), "
                f"MIN(ts_ms), MAX(ts_ms), " + timing_select + scope,
                params,
            ).fetchone()
            aggregate = _aggregate_from_row(top[: len(sums)])
            missing, unknown, first, last = top[len(sums) : len(sums) + 4]
            timings: dict[str, TimingSummary] = {}
            for index, (name, _) in enumerate(timing_columns):
                offset = len(sums) + 4 + index * 4
                timings[name] = TimingSummary(
                    int(top[offset]),
                    top[offset + 1],
                    top[offset + 2],
                    top[offset + 3],
                )
            purpose = col("purpose", "'unknown'")
            outcome = col("outcome", "'unknown'")
            billing_basis = col("billing_basis", "'not_tracked'")
            # ONE scan for all three breakdowns. Each of the separate GROUP BYs
            # this replaces walked the session's rows again with the same WHERE
            # clause — measured as the single largest cost of the read — and each
            # aggregates the SAME additive measures, so the finest grouping can
            # produce all three by summing in Python. That is exact: every value
            # is an integer COUNT/SUM, and the keys are rebuilt in the order the
            # old queries returned them, so the route's serialised lists are
            # unchanged as well as their contents.
            grouped = conn.execute(
                f"SELECT {purpose}, {outcome}, provider, model_id, {billing_basis}, {measures}"
                + scope
                + " GROUP BY 1, 2, 3, 4, 5",
                params,
            ).fetchall()
            model_sums: dict[tuple[str, str], list[int]] = {}
            basis_sums: dict[tuple[str, str, str], list[int]] = {}
            purpose_sums: dict[str, list[int]] = {}
            groups: dict[tuple[str, str], int] = {}

            def accumulate(bucket: dict[Any, list[int]], key: Any, values: list[int]) -> None:
                """Add one fine-grained group's measures into a coarser bucket.

                Integer addition is what makes the merge exact: every measure is
                a COUNT or a SUM over the same rows, so summing the finest
                grouping per key reproduces the coarser GROUP BY's row exactly.
                """
                accumulated = bucket.get(key)
                if accumulated is None:
                    bucket[key] = list(values)
                else:
                    for index, value in enumerate(values):
                        accumulated[index] += value

            for row in grouped:
                # ``measures`` opens with COUNT(*), so the same tuple both feeds
                # the accumulated measures and answers ``by_purpose_outcome``.
                values = [int(value or 0) for value in row[5:]]
                pair = (str(row[0]), str(row[1]))
                groups[pair] = groups.get(pair, 0) + values[0]
                accumulate(model_sums, (str(row[2]), str(row[3])), values)
                accumulate(basis_sums, (str(row[2]), str(row[3]), str(row[4])), values)
                accumulate(purpose_sums, str(row[0]), values)
            by_model = {
                key: _aggregate_from_row(value) for key, value in sorted(model_sums.items())
            }
            # Consumption per purpose, on the SAME ``measures`` contract as
            # ``by_model`` — one extra grouping on columns that already exist
            # beside the token and cost sums, so no schema change and no second
            # aggregation vocabulary. ``col`` folds an older ledger without the
            # column into a single ``unknown`` row, which is honest: we know the
            # tokens, we do not know what they were spent on.
            by_purpose = {
                key: _aggregate_from_row(value) for key, value in sorted(purpose_sums.items())
            }
            groups = dict(sorted(groups.items()))
            fields = [
                col("request_id", "''"),
                "ts_ms",
                "provider",
                "model_id",
                purpose,
                outcome,
                usage,
                col("context_tokens"),
                col("output_tokens"),
                *(f"NULLIF({col(name, '-1')}, -1)" for name in timings),
                # ``NULL``, NOT the usual ``"0"`` default. ``col``'s zero
                # fallback would report every request on a column-less ledger as
                # FAILED, which is precisely the false alarm this field was added
                # to remove. ``NULL`` yields ``ok=None`` = unknown, and the
                # renderer draws unknown clean.
                col("ok", "NULL"),
            ]
            recent = tuple(
                SessionRequest(
                    request_id=row[0],
                    ts_ms=row[1],
                    provider=row[2],
                    model_id=row[3],
                    purpose=row[4],
                    outcome=row[5],
                    usage_reported=None if row[6] is None else bool(row[6]),
                    context_tokens=row[7],
                    output_tokens=row[8],
                    duration_ms=row[9],
                    ttft_ms=row[10],
                    preparation_ms=row[11],
                    ok=None if row[12] is None else bool(row[12]),
                )
                for row in conn.execute(
                    "SELECT " + ", ".join(fields) + scope + " ORDER BY ts_ms DESC, id DESC LIMIT ?",
                    (*params, max(0, min(int(recent_limit), 50))),
                )
            )
            descendants, descendant_ids = self._descendant_usage(
                conn, session_id, columns, measures
            )
            # Reuse the canonical descendant ids and pinned transaction. This
            # split qualifies the same child amount as descendants_aggregate;
            # it must not walk a different tree or observe a newer WAL state.
            descendants_by_basis = {}
            if descendant_ids and "billing_basis" in columns:
                placeholders = ", ".join("?" for _ in descendant_ids)
                descendants_by_basis = {
                    str(row[0]): _aggregate_from_row(row[1:])
                    for row in conn.execute(
                        f"SELECT billing_basis, {measures} FROM calls "
                        f"WHERE session_id IN ({placeholders}) GROUP BY billing_basis",
                        descendant_ids,
                    )
                }
            tool_calls = self._tool_call_stats(conn, session_id)
            channel_rows = self._session_channel_rows(conn, session_id) if channels else ()
            return SessionReport(
                session_id=session_id,
                aggregate=aggregate,
                descendants_aggregate=descendants,
                descendants_by_basis=descendants_by_basis,
                descendant_ids=descendant_ids,
                by_model=by_model,
                by_model_basis={
                    key: _aggregate_from_row(value) for key, value in sorted(basis_sums.items())
                },
                by_purpose=by_purpose,
                by_purpose_outcome=groups,
                missing_usage_calls=int(missing or 0),
                unknown_usage_calls=int(unknown or 0),
                timings=timings,
                recent=recent,
                first_ts_ms=first,
                last_ts_ms=last,
                tool_calls=tool_calls,
                channels=channel_rows,
            )
        except Exception:  # noqa: BLE001 — diagnostics must not interrupt a turn
            logger.debug("analytics: session report unavailable", exc_info=True)
            return SessionReport(session_id=session_id, available=False)
        finally:
            if conn is not None:
                conn.close()

    @staticmethod
    def _session_channel_rows(
        conn: sqlite3.Connection, session_id: str
    ) -> tuple[ChannelBreakdownRow, ...]:
        """This session's channel rows, from the CALLER's connection.

        Deliberately a staticmethod over an OPEN connection rather than a
        method that opens its own: the whole reason the read exists beside
        ``session_report``'s totals is the single-snapshot property its
        docstring promises, and a read on a fresh connection would defeat it.

        The channel tables are OPTIONAL on a ledger (see
        ``_has_channel_tables``): this inspects ``sqlite_master`` on the same
        connection, so a read-only pre-feature database answers an empty tuple
        rather than failing the report. Never raises: any failure here degrades
        to ``()`` — the channels section is additive and must not take the
        inference report down with it.
        """
        try:
            names = {
                str(row[0])
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            if "channel_calls" not in names:
                return ()
            rows = conn.execute(
                "SELECT channel, provider, billing_basis, cost_source, "
                "SUM(units), COALESCE(SUM(amount_micro), 0), COUNT(*), "
                "COUNT(amount_micro) FROM channel_calls WHERE session_id = ? "
                "GROUP BY channel, provider, billing_basis, cost_source "
                "ORDER BY channel ASC, provider ASC, billing_basis ASC, cost_source ASC",
                (session_id,),
            ).fetchall()
        except Exception:  # noqa: BLE001 — the channels section is additive
            logger.debug("analytics: session channel rows unavailable", exc_info=True)
            return ()
        return tuple(
            ChannelBreakdownRow(
                channel=str(row[0]),
                provider=str(row[1]),
                billing_basis=str(row[2]),
                cost_source=str(row[3]),
                units=float(row[4] or 0.0),
                amount_micro=int(row[5] or 0),
                calls=int(row[6] or 0),
                known_calls=int(row[7] or 0),
            )
            for row in rows
        )

    #: How deep a session tree is walked before the walk stops. The ledger's
    #: tree is one level today (33 parents, 467 children, zero sessions that are
    #: both), but depth is a property of USAGE, not of schema: a subagent that
    #: launches its own subagent is stamped with the middle session as parent by
    #: ``SessionStreamFn.fork``, and ``AsyncJobManager`` already carries the
    #: ``child_jobs``/``descendant_usage`` machinery for it. So the walk is
    #: recursive, and this is the backstop that keeps a malformed or cyclic
    #: ledger from turning a report into a hang. 32 is far past any real nesting.
    #:
    #: ANCHOR (review F2): this cap counts levels from the QUERIED session, while
    #: ``model.MAX_SESSION_TREE_DEPTH`` counts them from the forest ROOT. The two
    #: therefore truncate different chains on a tree deeper than the cap, and a
    #: mid-tree row can legitimately read differently on the two screens there.
    #: This is not reconcilable without one of the surfaces walking a tree it has
    #: no reason to build (``/session`` does not know its own root; ``/analytics``
    #: does not know which session you are asking about), and it is unreachable
    #: on real data — the ledger's maximum observed depth is 1, and zero sessions
    #: are both a parent and a child. Recorded rather than fixed, so the next
    #: reader does not mistake it for a rollup bug.
    _MAX_TREE_DEPTH = 32

    def _canonical_parents(
        self, conn: sqlite3.Connection, session_ids: Sequence[str]
    ) -> dict[str, str]:
        """The canonical parent of each given session, by the ONE shared rule.

        Resolves ``_PARENT_EDGE_SQL`` — the same expression ``aggregate`` puts in
        its per-session GROUP BY — for a bounded set of ids, so the ``/session``
        subtree walk and the ``/analytics`` table answer "who is this session's
        parent" identically. Before review F1 the walk filtered per ROW ("any row
        claims this edge") while the aggregate took a lexical ``MAX``, and the
        two disagreed on any session carrying more than one distinct parent
        value.

        Chunked at 500 ids: SQLite's default host-parameter limit is 999, and a
        subtree level can be arbitrarily wide (the widest real fan-out is 46).
        """
        parents: dict[str, str] = {}
        ids = [sid for sid in session_ids if sid]
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            placeholders = ", ".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT session_id, {_PARENT_EDGE_SQL} FROM calls "
                f"WHERE session_id IN ({placeholders}) GROUP BY session_id",
                chunk,
            ).fetchall()
            for sid, parent in rows:
                if parent:
                    parents[str(sid)] = str(parent)
        return parents

    @staticmethod
    def _tool_call_stats(conn: sqlite3.Connection, session_id: str) -> ToolCallStats | None:
        """Tool-call outcomes for one session, or ``None`` meaning UNKNOWN.

        ``None`` is returned when the ``tool_calls`` table does not exist (a
        ledger written before this feature) **or** when it holds no rows for this
        session. The second case is the important one: every session recorded
        before this shipped has requests but no tool rows, and rendering that as
        ``0 calls / 0% invalid`` would be a fabricated measurement on the exact
        screen whose standing invariant is that an absent measurement is never
        drawn as a measured zero.

        The cost of that rule is a session which genuinely made zero tool calls,
        which is INDISTINGUISHABLE from an unrecorded one in a bare ``COUNT(*)``
        and therefore also reads ``unknown``. That is the safe error in both
        directions — a wrong ``unknown`` withholds a fact, a wrong ``0%`` states
        one — and it self-corrects the moment the session makes a tool call.

        **``origin`` is in the GROUP BY because the read side must honour the
        partition the schema records.** ``ToolCallStats``' counts are
        model-origin only; nested (``eval``-bridge) rows are tallied apart and
        never reach a rate. Dropping ``origin`` from this projection is not a
        cosmetic simplification — it silently re-pools the two populations and
        lets one scripted loop set the headline accuracy figure. See the origin
        partition on ``ToolCallStats`` and the schema comment on ``tool_calls``.
        """
        try:
            rows = list(
                conn.execute(
                    "SELECT origin, fault, tool_name, COUNT(*) FROM tool_calls "
                    "WHERE session_id = ? GROUP BY origin, fault, tool_name",
                    (session_id,),
                )
            )
        except sqlite3.Error:
            # No such table: an older ledger. Unknown, not zero, and not an
            # error — diagnostics must open against any ledger version.
            logger.debug("analytics: tool_calls unavailable", exc_info=True)
            return None
        if not rows:
            return None
        total = 0
        ok = 0
        faults: dict[str, int] = {}
        faults_by_tool: dict[str, int] = {}
        nested_total = 0
        nested_ok = 0
        nested_excluded = 0
        for origin, fault, tool_name, count in rows:
            count = int(count)
            if str(origin) != ORIGIN_MODEL:
                # Anything that is not model-emitted is nested by definition, and
                # an UNRECOGNISED origin lands here too rather than in the rates:
                # if a future writer adds a third origin, the safe default is to
                # keep it out of the benchmarking number until someone decides
                # where it belongs.
                nested_total += count
                if not fault:
                    nested_ok += count
                elif fault in EXCLUDED_FAULTS:
                    nested_excluded += count
                continue
            total += count
            if not fault:
                ok += count
                continue
            faults[str(fault)] = faults.get(str(fault), 0) + count
            name = str(tool_name)
            faults_by_tool[name] = faults_by_tool.get(name, 0) + count
        return ToolCallStats(
            total=total,
            ok=ok,
            faults=faults,
            faults_by_tool=faults_by_tool,
            nested_total=nested_total,
            nested_ok=nested_ok,
            nested_excluded=nested_excluded,
        )

    def _descendant_usage(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        columns: set[str],
        measures: str,
    ) -> tuple[UsageAggregate | None, tuple[str, ...]]:
        """Sum every DESCENDANT session's usage, own scope excluded.

        Returns ``(None, ())`` when the walk cannot run — an older ledger with
        no ``parent_session_id`` column — which the report renders as "unknown"
        rather than as "$0.00 of subagent spend". Runs on the caller's pinned
        read transaction so the subtree and the own scope describe the same WAL
        snapshot.

        A level-by-level descent on the caller's pinned transaction, NOT the
        recursive CTE this originally used. The CTE could only apply the shared
        edge rule as a correlated scalar subquery re-evaluated per candidate row,
        which measured 620 ms on the widest real fan-out (46 children) against
        6.7 ms for this descent — and expressing the rule as an ``edges``
        CTE instead costs a full 196 ms scan of ``calls``. Each level is two
        indexed statements on the SAME pinned transaction, so the single-snapshot
        property the CTE was chosen for is preserved. Measured end to end on the
        475k-row ledger: 0.87 ms for the reported session, 6.7 ms worst case.
        Without ``idx_calls_parent`` each level is a full scan — see
        ``_OPTIONAL_INDEXES``.

        Three guards, because the ledger contains a real cycle edge (224 rows
        carry ``parent_session_id == session_id``, all from a degenerate empty
        id):

        1. A candidate is kept only when its CANONICAL parent (the one shared
           rule, ``_canonical_parents``) is the node currently being expanded.
           This is what makes the walk agree with ``/analytics`` by construction
           rather than by coincidence: a session whose rows merely mention this
           node, but whose canonical parent is some other session, is not a child
           here — and the aggregate would not have drawn that edge
           either (review F1). It also subsumes the old self-edge predicate,
           since the rule discards a self parent in SQL, before the MAX.
        2. ``visited`` means a cycle that re-reaches an already-counted session
           stops there, so no session contributes its calls twice.
        3. ``depth < _MAX_TREE_DEPTH`` bounds the walk whatever the data does.
           See that constant for why its anchor differs from the forest's.

        Note on retention: ``prune`` deletes by ``ts_ms``, so a root whose
        children aged out first reports a smaller subtree than it really spent.
        Parent and child age out together in practice; a shrinking figure here
        is retention, not a rollup bug.
        """
        if "parent_session_id" not in columns or not session_id:
            return None, ()
        try:
            found: list[str] = []
            visited: set[str] = {session_id}
            frontier: set[str] = {session_id}
            depth = 0
            while frontier and depth < self._MAX_TREE_DEPTH:
                placeholders = ", ".join("?" for _ in frontier)
                # Every session carrying a row that POINTS AT this level: an
                # index seek on idx_calls_parent. Which of those mentions is
                # actually an edge is decided by the canonical rule below.
                candidates = {
                    str(row[0])
                    for row in conn.execute(
                        "SELECT DISTINCT session_id FROM calls "
                        f"WHERE parent_session_id IN ({placeholders})",
                        sorted(frontier),
                    )
                    if row[0]
                } - visited
                if not candidates:
                    break
                edges = self._canonical_parents(conn, sorted(candidates))
                nxt = {sid for sid in candidates if edges.get(sid) in frontier}
                if not nxt:
                    break
                visited |= nxt
                found.extend(sorted(nxt))
                frontier = nxt
                depth += 1
        except Exception:  # noqa: BLE001 — a failed walk is unknown, not zero
            logger.debug("analytics: descendant walk failed", exc_info=True)
            return None, ()
        ids = tuple(found)
        if not ids:
            return UsageAggregate(), ()
        # Bind the ids rather than interpolating: they are ledger-sourced, and a
        # bounded IN list keeps this one statement on the same snapshot.
        placeholders = ", ".join("?" for _ in ids)
        try:
            row = conn.execute(
                f"SELECT {measures} FROM calls WHERE session_id IN ({placeholders})", ids
            ).fetchone()
        except Exception:  # noqa: BLE001
            logger.debug("analytics: descendant aggregate failed", exc_info=True)
            return None, ()
        return _aggregate_from_row(row), ids

    # -- rollup reads (calendar time series) ---------------------------------
    def _series(self, table: str, key: str, buckets: int, *, by_model: bool) -> list[UsagePeriod]:
        """The most recent ``buckets`` calendar buckets from a rollup table.

        Shared by :meth:`daily_series` and :meth:`monthly_series` — the only
        difference is the table and its key column. Two shapes:

        - ``by_model=False``: one :class:`UsagePeriod` per bucket, SUMMED across
          models in SQL (``GROUP BY key``), ``model=""``. This is the primary
          series the bar chart draws.
        - ``by_model=True``: one row per ``(bucket, model)``, so the view can
          break a period down by which model spent it.

        Returned oldest-LAST (``key`` ascending) so the caller can render newest
        at the bottom to match the transcript's reading order, or reverse it
        cheaply. The window is "the newest N DISTINCT buckets that exist", found
        with a subquery, not a wall-clock cutoff — a gap of idle days does not
        cost a bar. Never raises: a degraded or empty store returns ``[]``.
        """
        conn = self._read_connection()
        if conn is None:
            return []
        limit = max(1, int(buckets))
        measures = ", ".join(f"SUM({c})" for c in _ROLLUP_READ_COLUMNS)
        # The N newest distinct buckets, oldest-first for rendering. An inner
        # DESC LIMIT picks the window; the outer ASC orders it for the reader.
        window = f"SELECT DISTINCT {key} AS b FROM {table} ORDER BY {key} DESC LIMIT {limit}"
        try:
            if by_model:
                sql = (
                    f"SELECT {key}, model, {measures} FROM {table} "
                    f"WHERE {key} IN ({window}) "
                    f"GROUP BY {key}, model ORDER BY {key} ASC, model ASC"
                )
                rows = conn.execute(sql).fetchall()
                return [_period_from_row(str(r[0]), str(r[1]), r[2:]) for r in rows]
            sql = (
                f"SELECT {key}, {measures} FROM {table} "
                f"WHERE {key} IN ({window}) "
                f"GROUP BY {key} ORDER BY {key} ASC"
            )
            rows = conn.execute(sql).fetchall()
            return [_period_from_row(str(r[0]), "", r[1:]) for r in rows]
        except Exception:  # noqa: BLE001 — a report read must never raise
            logger.debug("analytics: %s series query failed", table, exc_info=True)
            return []
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def daily_series(self, days: int = 30, *, by_model: bool = False) -> list[UsagePeriod]:
        """The most recent ``days`` distinct days of usage, oldest-first."""
        return self._series("usage_daily", "day", days, by_model=by_model)

    def monthly_series(self, months: int = 12, *, by_model: bool = False) -> list[UsagePeriod]:
        """The most recent ``months`` distinct months of usage, oldest-first."""
        return self._series("usage_monthly", "month", months, by_model=by_model)

    def series_totals(self, *, daily_days: int = 30) -> UsagePeriod:
        """Grand totals over the most recent ``daily_days`` daily buckets.

        A single summed :class:`UsagePeriod` (``period=""``, ``model=""``) over
        the same window the daily chart draws, so the header figure and the bars
        describe the same span. Reads the daily rollup rather than the raw
        ledger so it survives the ledger's 90-day prune, and sums the same
        ``by_model=False`` series the chart uses so the two cannot disagree.
        """
        rows = self.daily_series(daily_days, by_model=False)
        if not rows:
            return UsagePeriod(period="", model="")
        return UsagePeriod(
            period="",
            model="",
            input_tokens=sum(r.input_tokens for r in rows),
            output_tokens=sum(r.output_tokens for r in rows),
            cache_read_tokens=sum(r.cache_read_tokens for r in rows),
            cache_write_tokens=sum(r.cache_write_tokens for r in rows),
            reasoning_tokens=sum(r.reasoning_tokens for r in rows),
            context_tokens=sum(r.context_tokens for r in rows),
            cost_micro=sum(r.cost_micro for r in rows),
            cost_known_calls=sum(r.cost_known_calls for r in rows),
            calls=sum(r.calls for r in rows),
        )

    def model_rates(
        self,
        *,
        since_ms: int | None = None,
        until_ms: int | None = None,
        session_id: str | None = None,
        limit: int = 200,
    ) -> list[ModelRateRow]:
        """Per-model throughput from ONE grouped scan of the raw ledger.

        WHY THE LEDGER AND NOT A ROLLUP. ``usage_daily`` is keyed ``(day,
        model)`` and would be nearly free, but it is FORWARD-FILL: it covers
        only days since that rollup shipped, so it would answer with an empty or
        partial table beside a headline no older than itself. ``session_daily``
        has no model dimension at all (its schema says so deliberately, because
        nothing read one). This read therefore covers the operator's whole
        retained window immediately, which is what makes the WALL rate useful on
        the day the feature ships — and it is honest about its cost: one grouped
        scan, seconds on a multi-million-row ledger, which is why it is its own
        endpoint and its own table rather than a field on ``aggregate()``.

        TWO RATES PER ROW, and they are different measurements:

        - ``decode_tps`` — over calls that produced a measured window, summed
          from the ``decode_*`` columns. Forward-fill: 0/0 on rows recorded
          before this shipped, hence ``None`` rather than a fabricated 0.
        - ``wall_tps`` — over calls with a positive ``duration_ms`` and output
          tokens, from columns that have always existed, so it covers all
          history. It INCLUDES queueing and TTFT, so it is a wall rate and must
          never be labelled decode speed.

        The window is the same ``ts_ms`` half-open range ``aggregate()`` uses, so
        a reader can hold a row's ``output_tokens`` against the headline's. It
        does NOT claim to partition the headline: the headline comes from the
        rollup, this comes from the ledger, and the two have different sources
        by design (the section that renders this says so on screen).

        Never raises: an unopenable or empty store returns ``[]``, and any
        optional column this ledger lacks (an un-migrated copy) substitutes a
        constant 0 so those rows read as UNKNOWN instead of failing the query.
        """
        conn = self._read_connection()
        if conn is None:
            return []
        where: list[str] = []
        params: list[Any] = []
        if since_ms is not None:
            where.append("ts_ms >= ?")
            params.append(int(since_ms))
        if until_ms is not None:
            where.append("ts_ms < ?")
            params.append(int(until_ms))
        if session_id is not None:
            where.append("session_id = ?")
            params.append(session_id)
        clause = (" WHERE " + " AND ".join(where)) if where else ""

        # Absent optional column -> constant 0, the same treatment
        # ``_ledger_aggregate`` gives the cost and component sums. ``duration_ms``
        # is read through the same door because it is ALSO a post-first-release
        # column: a ledger old enough to lack it has no wall sample at all, and
        # 0 is exactly that fact.
        def _present(name: str) -> bool:
            return name not in _OPTIONAL_COLUMN_NAMES or name in self._present_optional

        decode_select = ", ".join(
            f"SUM({name})" if _present(name) else "0" for name in _DECODE_MEASURE_COLUMNS
        )
        duration = "duration_ms" if _present("duration_ms") else "0"
        # ``ROUND`` before ``CAST`` because SQLite's CAST truncates: a 1 234.6 ms
        # call would otherwise contribute 1 234 000 us and lose 600 of them, and
        # the wall rate is a summed ratio where every sample is weight.
        wall_window = f"{duration} > 0 AND output_tokens > 0"
        wall_select = (
            f"SUM(CASE WHEN {wall_window} THEN CAST(ROUND({duration} * 1000) AS INTEGER) "
            "ELSE 0 END), "
            f"SUM(CASE WHEN {wall_window} THEN output_tokens ELSE 0 END), "
            f"SUM(CASE WHEN {wall_window} THEN 1 ELSE 0 END)"
        )
        sql = (
            "SELECT provider, model_id, COUNT(*), SUM(output_tokens), "
            f"{decode_select}, {wall_select} "
            f"FROM calls{clause} GROUP BY provider, model_id "
            "ORDER BY SUM(output_tokens) DESC, provider, model_id LIMIT ?"
        )
        try:
            rows = conn.execute(sql, (*params, max(1, min(int(limit), 1000)))).fetchall()
        except Exception:  # noqa: BLE001 — a report read must never raise
            logger.debug("analytics: model_rates query failed", exc_info=True)
            return []
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

        def _n(value: Any) -> int:
            try:
                return int(value or 0)
            except (TypeError, ValueError):
                return 0

        return [
            ModelRateRow(
                provider=str(row[0]),
                model_id=str(row[1]),
                calls=_n(row[2]),
                output_tokens=_n(row[3]),
                decode_us=_n(row[4]),
                decode_tokens=_n(row[5]),
                decode_calls=_n(row[6]),
                wall_us=_n(row[7]),
                wall_tokens=_n(row[8]),
                wall_calls=_n(row[9]),
            )
            for row in rows
        ]

    def channel_breakdown(
        self,
        *,
        since_ms: int | None = None,
        until_ms: int | None = None,
        session_id: str | None = None,
    ) -> list[ChannelBreakdownRow]:
        """Known and unknown spend by (channel, provider, basis, source).

        THE RAW LEDGER, for the reasons ``model_rates`` documents at length:
        it answers over the window the caller actually names (mid-day bounds
        included), while the channel rollups are day-granular and would have to
        be coarsened to a calendar day the caller did not ask for. The price is
        the same one that read pays: the ``channel_calls`` table obeys the raw
        retention (90 days), so a chart spanning longer uses the rollup series
        (:meth:`channel_daily_series` / :meth:`channel_monthly_series`) — the
        two sources are deliberately separate and the payload says which is
        which.

        ``amount_micro`` sums the KNOWN amounts only and ``known_calls`` counts
        how many rows stated one (``COUNT(amount_micro)`` skips NULL), so a row
        of zeros with ``known_calls=0`` reads as "could not be sized", never as
        "free". Never raises: an absent channel-table set (a pre-feature or
        read-only ledger) or an unopenable store returns ``[]``.
        """
        if not self._has_channel_tables:
            return []
        conn = self._read_connection()
        if conn is None:
            return []
        where: list[str] = []
        params: list[Any] = []
        if since_ms is not None:
            where.append("ts_ms >= ?")
            params.append(int(since_ms))
        if until_ms is not None:
            where.append("ts_ms < ?")
            params.append(int(until_ms))
        if session_id is not None:
            where.append("session_id = ?")
            params.append(session_id)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        try:
            rows = conn.execute(
                "SELECT channel, provider, billing_basis, cost_source, "
                "SUM(units), COALESCE(SUM(amount_micro), 0), COUNT(*), "
                "COUNT(amount_micro) FROM channel_calls"
                + clause
                + " GROUP BY channel, provider, billing_basis, cost_source"
                " ORDER BY channel ASC, provider ASC, billing_basis ASC, cost_source ASC",
                params,
            ).fetchall()
        except Exception:  # noqa: BLE001 — a report read must never raise
            logger.debug("analytics: channel breakdown query failed", exc_info=True)
            return []
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        return [
            ChannelBreakdownRow(
                channel=str(row[0]),
                provider=str(row[1]),
                billing_basis=str(row[2]),
                cost_source=str(row[3]),
                units=float(row[4] or 0.0),
                amount_micro=int(row[5] or 0),
                calls=int(row[6] or 0),
                known_calls=int(row[7] or 0),
            )
            for row in rows
        ]

    def _channel_series(
        self, table: str, key: str, buckets: int, *, by_provider: bool
    ) -> list[ChannelPeriodRow]:
        """The most recent ``buckets`` calendar buckets from a channel rollup.

        The channel-half twin of :meth:`_series`, with the same two shapes: by
        default one row per ``(bucket, channel, basis)`` summed across provider
        and model in SQL (the chartable series); ``by_provider=True`` keeps
        ``provider`` as its own grouping dimension so a client can colour by
        serving identity. The window is "the newest N DISTINCT buckets that
        exist", not a wall-clock cutoff, for the same idle-day reason. Never
        raises: a degraded or absent channel-table set returns ``[]``.
        """
        if not self._has_channel_tables:
            return []
        conn = self._read_connection()
        if conn is None:
            return []
        limit = max(1, int(buckets))
        measures = "SUM(units), SUM(amount_micro), SUM(calls), SUM(known_calls)"
        window = f"SELECT DISTINCT {key} AS b FROM {table} ORDER BY {key} DESC LIMIT {limit}"
        try:
            if by_provider:
                sql = (
                    f"SELECT {key}, channel, provider, billing_basis, {measures} "
                    f"FROM {table} WHERE {key} IN ({window}) "
                    f"GROUP BY {key}, channel, provider, billing_basis "
                    f"ORDER BY {key} ASC, channel ASC, provider ASC, billing_basis ASC"
                )
            else:
                sql = (
                    f"SELECT {key}, channel, '', billing_basis, {measures} "
                    f"FROM {table} WHERE {key} IN ({window}) "
                    f"GROUP BY {key}, channel, billing_basis "
                    f"ORDER BY {key} ASC, channel ASC, billing_basis ASC"
                )
            rows = conn.execute(sql).fetchall()
        except Exception:  # noqa: BLE001 — a report read must never raise
            logger.debug("analytics: %s channel series query failed", table, exc_info=True)
            return []
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        return [
            ChannelPeriodRow(
                period=str(row[0]),
                channel=str(row[1]),
                provider=str(row[2]),
                billing_basis=str(row[3]),
                units=float(row[4] or 0.0),
                amount_micro=int(row[5] or 0),
                calls=int(row[6] or 0),
                known_calls=int(row[7] or 0),
            )
            for row in rows
        ]

    def channel_daily_series(
        self, days: int = 30, *, by_provider: bool = False
    ) -> list[ChannelPeriodRow]:
        """The most recent ``days`` distinct days of channel spend, oldest-first."""
        return self._channel_series("channel_daily", "day", days, by_provider=by_provider)

    def channel_monthly_series(
        self, months: int = 12, *, by_provider: bool = False
    ) -> list[ChannelPeriodRow]:
        """The most recent ``months`` distinct months of channel spend, oldest-first."""
        return self._channel_series("channel_monthly", "month", months, by_provider=by_provider)


def _period_from_row(period: str, model: str, measures: Iterable[Any]) -> UsagePeriod:
    """Build a :class:`UsagePeriod` from a SUM row's measure columns.

    ``measures`` is the projection of ``_ROLLUP_READ_COLUMNS`` in order; a NULL
    (an empty SUM) reads as 0 so an all-empty bucket is a zeroed period rather
    than a crash.
    """
    values = list(measures)

    def _n(idx: int) -> int:
        try:
            return int(values[idx] or 0)
        except (TypeError, ValueError, IndexError):
            return 0

    return UsagePeriod(
        period=period,
        model=model,
        input_tokens=_n(0),
        output_tokens=_n(1),
        cache_read_tokens=_n(2),
        cache_write_tokens=_n(3),
        reasoning_tokens=_n(4),
        context_tokens=_n(5),
        cost_micro=_n(6),
        cost_known_calls=_n(7),
        calls=_n(8),
    )


def _aggregate_from_row(row: Iterable[Any] | None) -> UsageAggregate:
    """Build a UsageAggregate from a SUM row (base columns, components, rates).

    THE ONE row-to-result translation: every producer feeds it and they must
    agree positionally — ``_ledger_aggregate``'s projection,
    ``_session_daily_aggregate``'s ``_SESSION_DAILY_READ_SUMS``,
    ``session_report``'s ``sums``, and the frozen oracle in
    ``tests/unit/analytics/test_session_report_equivalence.py``. The decode
    measures are APPENDED after the component block, so indices ``0..9`` and
    ``10 + i`` keep exactly the meanings they had.
    """
    if row is None:
        return UsageAggregate()
    values = list(row)
    if not values or values[0] in (None, 0) and all(v in (None, 0) for v in values):
        # COUNT(*) is values[0]; an all-NULL/zero row is an empty scope.
        return UsageAggregate()

    def _n(idx: int) -> int:
        try:
            return int(values[idx] or 0)
        except (TypeError, ValueError, IndexError):
            return 0

    agg = UsageAggregate(
        calls=_n(0),
        ok_calls=_n(1),
        input_tokens=_n(2),
        output_tokens=_n(3),
        cache_read_tokens=_n(4),
        cache_write_tokens=_n(5),
        reasoning_tokens=_n(6),
        context_tokens=_n(7),
        cost_micro=_n(8),
        cost_known_calls=_n(9),
    )
    # Components follow the two cost sums (see ``base_cols``).
    agg.components = {key: _n(10 + i) for i, key in enumerate(COMPONENT_KEYS)}
    # The decode measures follow the component block. ``_n``'s out-of-range
    # guard matters here rather than being defensive noise: a producer that
    # predates these columns (a frozen oracle, a hand-written test tuple) yields
    # 0/0/0 = UNKNOWN rather than an IndexError, which is the same
    # absent-columns-read-as-unknown treatment the substitutions upstream give.
    decode_base = 10 + len(COMPONENT_KEYS)
    agg.decode_us = _n(decode_base)
    agg.decode_tokens = _n(decode_base + 1)
    agg.decode_calls = _n(decode_base + 2)
    return agg
