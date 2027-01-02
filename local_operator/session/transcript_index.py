"""The session transcript index: checkpoint manifest and message docs, derived on
the backend from the raw transcript journal.

WHY THIS EXISTS. Two desktop features need per-session structure the journal does
not carry explicitly: the checkpoint rail (a tick per user message and per
completed agent turn, with an outcome) and in-thread find (a per-message search
document). Both need it for rows the reader has never LOADED — the whole point on
long conversations — so it is derived on the backend, once per session, and cached
beside the other derived stores under ``cache/transcript_index/``.

WHAT IT DERIVES, and from what:

- **User checkpoints** — one per ``message`` row whose ``role`` is ``user`` and
  which is the operator's own words: not a harness injection
  (``payload.kind == "custom"`` with a ``custom_type`` — the
  ``_journal_injection_ids`` rule), and not harness chrome (the
  ``provider_payload.harness_injected`` stamp, or a text the shared recognisers
  claim — ``_is_harness_user_row``, the folds' own decision). Steers count;
  they are user messages.
- **Completion checkpoints** — one per turn whose span (its opening user row to
  just before the next user checkpoint) contains at least one message row that is
  not the opening user row. The checkpoint's ``id`` is the span's closing ANSWER
  row — its last assistant message row with non-empty content, the collapse
  branch's ``closingAnswerId`` semantics — falling back to the span's last
  message row only when the turn has no answer at all (QA round 1's Q1 ruling;
  the last-message-row rule it replaces put 43 of 67 completion targets on
  tool/inject rows and made ``[model switch]`` notices the hover text).
- **Outcomes**, from ``completion_attention`` markers bound to their runs by
  token through ``attention_started`` (rules below).
- **Message docs** — one per user/assistant message row and per injected row, in
  journal order (the find slice consumes these; injected rows stay searchable and
  are marked so ranking can demote them). Tool rows are never indexed: they are
  machine output, and indexing them makes every path-like query match everything
  (``session_search``'s rule). Harness chrome rows are skipped whole, for the
  user-checkpoint bullet's reason plus find's own: a hit's reveal jump must land
  on a row a surface paints, and the find wire carries no injected flag to
  demote one by.

THE S3 REFINEMENTS, stated where they live (spike S3, 31 real journals at
origin/main 2026-09-28, approved before implementation):

1. **Markers are per-RUN, and a run is not a turn.** ``attention_started`` lands
   BEFORE its user row (the admission pair is ``[start][user]``), and steer user
   rows land mid-run — one run can contain several user rows. A marker therefore
   resolves the turn of the LAST user checkpoint with ordinal in
   ``[start, marker]``; other markers are hub/wake runs with no user row (441 of
   462 markers in the operator's 272 MB session are ``wake_prompt``/
   ``peer_message`` runs) and correctly resolve no turn.
2. **Tail settlement is an ordering fact, not a bracket test.** The tail turn is
   settled iff a marker resolves it, OR the newest marker is newer than every
   start and sits at/after the tail user row. The bracket form
   (``start <= user <= marker``) fails on steer tails and hub tails, both of
   which the store carries in quantity.
3. **Older sessions predate the mechanism** (the 272 MB journal has no attention
   rows in its first ~17k rows): unattached turns get ``outcome`` omitted and are
   still emitted.
4. **``eligible: false`` markers settle their run with no kind** — the checkpoint
   exists, the outcome is omitted (common: 71 of 83 markers in one sampled
   session).

THE CACHE FILE. ``config_dir()/cache/transcript_index/<session_id>.json``, one
file per session — outside the session directory on purpose (``search_index``'s
reason: a sidecar write moves the session directory mtime, and a listing that
ranks by directory recency would treat an index rebuild as user activity).

Schema (``TRANSCRIPT_INDEX_VERSION`` guards it; a version mismatch discards the
scan sections and preserves ``naming`` when its ``prompt_version`` matches)::

    {
      "version": 1,
      "sig": {"size": <covered bytes>, "mtime": <.9f>, "inode": N, "last_id": "<entry-id>"},
      "coverage": {"first_id", "last_id", "complete"},
      "checkpoints": [{"id","kind","turn","ts","seq","text","outcome"?}],
      "messages":    [{"id","ts","role","text","injected","seq"}],
      "naming": {"prompt_version": 1, "items": {}},
      "scan": {"rows": N, "offset": B, "window": {"offset": B2, "rows": N2}}
    }

FIELDS THAT RIDE BEYOND THE DESIGN DOC'S SKETCH, and the frozen invalidation rule
("size grew and last_id still parses at the recorded tail -> incremental append of
the new tail") is why: an append must re-derive only what can still change, and
that needs resume state the sketch did not enumerate. ``scan`` is the resume
point (rows scanned, byte offset covered, and the "window" row the next append
re-derives from); ``seq`` on message docs is the same ordinal the checkpoints
carry, so the cache can be split at the window without re-reading the prefix.
``sig`` also carries the journal's ``inode``: ``compact_file`` REPLACES the
journal (tmp + ``os.replace``), so a rewrite can keep the recorded size — or
net-grow past it — while no byte-level check at the tail can see it, and an
append never changes the inode. All of it stays inside the version gate: a bump
discards the scan sections.

WHY THE WINDOW IS WHERE IT IS. Everything appended can change only the TAIL
turn's completion checkpoint (its span keeps growing until the next user
checkpoint lands) and the outcomes of runs still open at the old tail. A run's
start row precedes its user row, so re-derivation must begin at or before the
last run start that precedes the last user checkpoint — and the region must
carry that start ROW itself, not just begin before it: ``_scan_incremental``
registers starts only from inside the region, and a marker whose
``attention_started`` sat one row outside it was treated as an orphan, silently
dropping the first re-derived turn's outcome on every append (review round 1,
BLOCKER-1). The window is therefore the first re-derived user's run start when
one exists, else that user row (itself the last user checkpoint at or before the
last start that precedes the last user checkpoint, falling back user -> start ->
marker -> 0). Rows before the window are frozen; ``seq < window.rows``
partitions both arrays.

Text bounds: message ``text`` in full up to :data:`DOC_TEXT_CAP` per doc (rare
prose exceeds it; a match beyond the cap is a stated miss, not a silent one);
checkpoint ``text`` flattened to :data:`CHECKPOINT_TEXT_CAP` (the hover card's
own bound, ~8 lines).

CONSUMERS. The desktop route builds its manifest through :func:`checkpoints_view`.
The naming slice (BE-2) owns ``naming`` generation and writes through
:func:`patch_naming`; the find slice (BE-3) reads :class:`MessageDoc`s. Writes
are atomic (pid-suffixed temp + replace, ``search_index``'s convention) and
best-effort: an unwritable cache costs the speed of the next read, never the
read.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import gzip
import json
import logging
import os
import re
import stat
import sys
import threading
import time
import zlib
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from copy import copy as _shallow_copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator
from uuid import uuid4

from local_operator.harness.intent import INTENT_FIELD, sanitize_intent
from local_operator.session import batched_json, open_io, open_trace
from local_operator.session.condensed_projection import (
    MAX_CONDENSED_SINGLE_RUN_ROWS,
    CondensedRunSummary,
    CondenseRecord,
    RawRunRow,
    condensed_run_bytes,
    durable_record_from_entry,
    extend_uncollapsed_mega_run,
    find_preceding_job_result_raw_index,
    is_image_gen_tool,
    is_invocation_start_candidate,
    is_invocation_user_clear,
    is_quiet_turn_close,
    is_statement_row,
    is_terminal_marker,
    paints_something,
    project_run,
    tool_op,
)
from local_operator.session.row_table import (
    CODE_COMPACTION,
    CODE_PRUNE,
    FLAG_GLOBAL_UNKNOWN,
    FLAG_OPAQUE_CAUSAL,
    FactsById,
    FactTable,
    JournalRanges,
    RowTable,
)
from local_operator.session.runtime.engagement import TRANSCRIPT_FILENAME

if TYPE_CHECKING:
    from local_operator.session.index_read_model import FrameSelection, Result
    from local_operator.session.transcript import TranscriptPage

try:  # PEP 784 — Python 3.14+ stdlib zstd; <3.14 keeps zlib-1 for writing.
    from compression import zstd as _zstd  # pyright: ignore[reportAttributeAccessIssue]
except ImportError:
    _zstd = None

_zstd_decoder: Any
if _zstd is not None:
    _zstd_decoder = _zstd
else:
    try:
        from backports import (
            zstd as _zstd_backport,  # pyright: ignore[reportMissingImports]
        )
    except ImportError:
        _zstd_decoder = None
    else:
        _zstd_decoder = _zstd_backport

#: Disk byte cap for ``<config_dir>/cache/transcript_index/`` (including
#: ``read-models/``). Evicts oldest idle sessions' snapshots and read-models
#: while skipping any session holding an active ``.build.lock`` or
#: ``.publish.lock``.
TRANSCRIPT_INDEX_MAX_BYTES = 512 * 1024 * 1024

logger = logging.getLogger(__name__)

#: Bumped when the cache's SHAPE changes. An older file is discarded (scan
#: sections) rather than migrated — it is derived and rebuildable, and a
#: migration path for a cache is code that exists to be wrong.
#:
#: 2: ``MessageDoc`` carries ``custom_type`` (the find filter's discriminator).
#: The bump IS the correctness: a version-1 file would load its peer docs with
#: ``custom_type=None`` — the key is simply absent — and slip them past
#: ``transcript_find``'s hidden-cross-session gate, a silent leak rather than
#: the stale-cache miss a version mismatch is allowed to be.
#:
#: How often the row reader yields the GIL while scanning (see the note there).
_SCAN_YIELD_ROWS = 512

#: The byte marker that says a row is a ``send`` result, for the one case where
#: the name cannot be read from a parsed payload: a row so large its body was
#: dropped (see ``_carries_send_marker``).
_SEND_MARKER = b'"tool_name":"send"'

#: The tool name whose rows the desktop's cross-session filter hides
#: (``cross-session-visibility.ts::visibleRecords``: ``kind === "tool" &&
#: toolName === "send"``, gated on ``display.hide_cross_session``). One spelling
#: here because the per-run split has to agree with that filter exactly.
#: NOTE FOR THE NEXT CONSUMER (review round 2, F12): a hidden ``send`` row's
#: FAILURE stays inside ``failed_count`` — there is no cross-session split of
#: failures, because the client's own filter does not split them either. A surface
#: that wants a hidden-failure count has to ask for one.
CROSS_SESSION_TOOL_NAME = "send"

#: 3: role-user rows that are harness chrome are skipped whole (no checkpoint,
#: no doc — F1 of local-operator-ui#670). The bump IS the correctness again:
#: the frozen prefix re-derives only on a full rescan, so without it every
#: version-2 file would keep serving the rows its scan already minted.
#:
#: 4: the ``runs`` section (the open frame's per-run facts). The bump is the
#: same correctness in a different direction: a version-3 file has no ``runs``
#: key at all, and serving it to the open frame would read as "this session has
#: no runs" — the absence the wire uses for "no facts available" — while the
#: rows to derive them from are all still there. Only a rescan can mint them.
#: 5: all-row journal ordinals and their equality domain. Earlier caches only
#: cover the search/rail subsets; they cannot prove a visible custom row's
#: position. Rebuilding on version mismatch is preferable to fabricating it.
#: 8: binding notice rows no longer contribute display/search documents.
#: Version-7 caches may already hold those now-invisible hits in their frozen
#: prefix. Even an unchanged journal or an incremental append must rederive
#: them under the new visibility rule, not offer jumps to hidden notices.
#: 9: adds ``condensed_runs`` (precomputed per-run desktop condensed summaries)
#: and ``tail_facts`` (witnessed byte-range pointers for frontend checkpoint,
#: spend, usage, and model-selection evidence). Preserves ``naming`` via
#: ``preserved_naming`` when v8 caches are discarded.
#: 10: populates bounded, deduplicated tool ``intents`` (and cross-session
#: split) on each ``CondensedSegmentSummary`` inside ``condensed_runs``.
#: Discards v9 caches on rebuild while preserving ``naming`` via
#: ``preserved_naming``.
#: 11: reprojects ``condensed_runs`` under the unified single-tier rules
#: (paintable between-call prose stays visible and splits segments in
#: ``by-turn`` mode; failed/stopped/not-run tools, mid-turn compaction,
#: image-bearing ``read`` calls, and non-error ``hub_message`` receipts roll
#: into their enclosing tool group). Discards v10 caches on rebuild while
#: preserving ``naming`` via ``preserved_naming``.
#: 12: populates ``receipt_sender`` on single-receipt collapsed
#: ``CondensedSegmentSummary`` entries (``peer``, ``hub_message``, and
#: ``team_bridge_message``) so collapsed single-receipt bars display
#: ``Message from <sender>`` directly from persisted condensed history.
#: Discards v11 caches on rebuild while preserving ``naming`` via
#: ``preserved_naming``.
#: 13: keeps ``ask_response`` and ``ask_timeout`` visible outside collapsed
#: tool groups via ``stays_visible_while_collapsed`` (matching Desktop
#: ``turn-collapse-model.ts``). Discards v12 caches on rebuild while preserving
#: ``naming`` via ``preserved_naming``.
#: 14: pins queued local and relayed ``tool(name="ask")`` calls outside
#: collapsed tool groups so inline ask cards split long tool runs at the ask
#: site. Discards v13 caches on rebuild while preserving ``naming`` via
#: ``preserved_naming``.
#: 15: stamps sparse ``invocation_start`` boundaries from ``attention_started``
#: (including the ``opener == "job_result"`` preceding-entry rule) and splits
#: consecutive wake/scheduled-task invocations inside ``condensed_projection``.
#: Discards v14 caches on rebuild while preserving ``naming`` via
#: ``preserved_naming``.
#: 16: groups time-proximate sequential invocations (<= 5m gap / <= 15m span),
#: fixes pinned-boundary quiet-group detection (e.g. ``session_mcp_unavailable``),
#: and persists sparse ``invocation_start`` on split collapsed segments.
#: Discards v15 caches on rebuild while preserving ``naming`` via
#: ``preserved_naming``.
#: 17: derives counts and condensed history without internal MCP availability
#: notices. A frozen v16 prefix can otherwise keep offering stale notice rows.
#: 18: hides model-switch context and routine team re-derivation records, so
#: v17 counts and condensed rows cannot keep surfacing those internal notices.
#: 19: retain reviewable desktop background proposals. Rebuild older frozen
#: run summaries that may contain only a thumbnail with no review action.
TRANSCRIPT_INDEX_VERSION = 19

#: Per-doc cap on stored message text. A match beyond the cap is a stated miss.
DOC_TEXT_CAP = 32 * 1024

#: Per-checkpoint cap on the display text (the hover card's own bound).
CHECKPOINT_TEXT_CAP = 600

#: Version of the ``naming`` section's prompt/schema; the naming slice owns the
#: values, this module owns the gate (a section written under another version is
#: not served).
NAMING_PROMPT_VERSION = 1

KIND_USER = "user"
KIND_COMPLETION = "completion"

OUTCOME_COMPLETE = "complete"
OUTCOME_ERROR = "error"
OUTCOME_INTERRUPTED = "interrupted"
OUTCOME_OPEN = "open"

#: The marker kinds the desktop paints as a COMPLETED turn
#: (``durableRecord``'s four arms; ``closed``/``retired`` are the neutral-closure
#: and retire-for-build receipts, both of which still say ``complete: true``).
_TERMINAL_MARKER_KINDS = frozenset({"closed", "retired", "error", "interrupted"})

#: The error-level custom the renderer paints from a row of kind ``custom``: the
#: second arm of its terminal vocabulary (``boundaryKindOf``).
_SESSION_INCIDENT = "session_incident"

_INDEX_DIRNAME = "transcript_index"
_ATTENTION_STARTED = "attention_started"
_COMPLETION_ATTENTION = "completion_attention"

#: Read chunk for the scanner.
_CHUNK_BYTES = 1 << 20

#: Bytes of a row's head kept for id/ts/type classification. The journal row
#: format leads with ``{"id":...``, then ``ts``, then ``type``, then the payload
#: head, so this covers every discriminator the scanner needs (``role``,
#: ``kind``, ``custom_type``); a row whose discriminators fall outside it is
#: kept fully rather than guessed at.
_ROW_HEAD_BYTES = 512

#: A skip-eligible row larger than this stops being materialised: its bytes are
#: read and dropped, only the head is kept. A 30 MB tool result costs one pass
#: and no resident copy; rows we must parse are never dropped.
_MAX_KEPT_LINE_BYTES = 2 << 20

#: Backward scan bound for the append verification (the last scanned row must
#: still end at the recorded tail). Rows larger than this fall back to a full
#: rescan — correct, just slower, and the giant-tail case is rare.
_TAIL_VERIFY_LIMIT = 8 << 20

#: How many parsed sessions stay resident in-process. The manifest is re-read
#: once per poll while a rail is open, and re-parsing a tens-of-MB cache on the
#: event loop is the one cost worth avoiding; four is the design's own bound
#: (the find slice's planning note) and is enforced here for both consumers.
_RESIDENT_SESSIONS = 4

#: How long a failed refresh suppresses further attempts (each poll would
#: otherwise retry a broken journal every 1.5 s and log each time).
_FAILURE_COOLDOWN_S = 60.0

#: First-paint budget (design D3: the loading state must appear within 200 ms).
_FIRST_PAINT_WAIT_S = 0.2

#: What that budget is allowed to spend itself on: a journal scan rate the wait
#: is planned against, so a build that cannot POSSIBLY finish inside the budget
#: does not block a COLD open at all. Measured on this host with
#: ``refresh_index`` over a 20,014-entry / 24,902,439-byte journal: 943.5 ms, so
#: ~26 MB/s while the fleet was loaded — the constant is that measurement, not a
#: fraction of it, and the 200 ms budget therefore covers ~4.8 MB.
#:
#: WHY NOT A CONSERVATIVE FRACTION (agent review round 1, MAJOR-1). The two
#: ways this constant can be wrong are not symmetric. Set too high, the wait is
#: spent on a build that misses the budget: the caller pays 200 ms and gets the
#: same ``building`` it would have got without waiting — which is exactly the
#: pre-0.89 behaviour, so nothing regresses. Set too low, a build that WOULD
#: have settled inside the budget is refused, and a ``building`` answer is not
#: re-read by the current consumer (the rail's poll is armed only while naming
#: ids are pending), so the rail keeps the previous tick set for the whole
#: visit. A first revision used 8 MB/s — a third of the measurement — and QA
#: caught that regression on a 1.9 MB append (round 1, Q1).
#:
#: WHY THIS EXISTS (an UPPER-BOUND measurement, 2026-10-24): a cold open of a
#: 20k-entry conversation spent 819.8 ms in ``GET .../checkpoints`` on a host at
#: ~92% swap, answering ``building`` with an empty manifest. In-process, with
#: the same journal and nothing else running, that path measured 204.0 ms and
#: 213.8 ms on two runs — ~200 ms of it this budget, paid on an open whose
#: answer could never have been ``ready`` (the same journal scans in 943.5 ms).
#: The spread is this host, not the code. The wait is only worth paying when the
#: scan can land inside it.
_FIRST_PAINT_SCAN_BYTES_PER_S = 24 << 20

#: How fast a cold ``refresh_index`` DECODES the index document (one
#: ``json.loads`` plus typing), as opposed to scanning journal rows. The paint
#: hold converts hydration bytes to scan-rate-equivalent bytes with this before
#: summing them under the one :func:`scan_payable_in_budget` budget
#: (:func:`_paint_refresh_cost`).
#:
#: MEASURED, THE FAST END ON PURPOSE (first-paint S1, 2026-11-24). Observed
#: decode rates of real indexes: 58.5 MB/s (90 MB in 1,539 ms, installed
#: v0.112.9, architect spike), ~63 MB/s (19 MB, 302 ms loop stall, same spike)
#: and 50.5 MB/s (19.13 MB in 379 ms on a loaded host, #3111). The asymmetry
#: argued at :data:`_FIRST_PAINT_SCAN_BYTES_PER_S` applies here too: set too
#: high, a decode that misses the wait is not deferred and the open pays it
#: exactly as before this rate existed; set too LOW, a fallback whose decode
#: would have landed inside the wait is deferred and its ``ready`` frame becomes
#: ``building`` -- the "stranded fallback" #3111 forbade
#: (``test_disk_fallback_keeps_original_admission_and_derives_all_facts``).
#: Pricing hydration at the 24 MB/s SCAN rate did exactly that to 6 MB indexes,
#: so this is the fastest observed figure, rounded up: with nothing to rederive
#: an index defers only above ~12.8 MB, a size whose decode (>= ~200 ms at every
#: measured rate) cannot fit the first-paint wait.
_HYDRATION_DECODE_BYTES_PER_S = 64 << 20


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


# ``slots`` on the per-row records: see ``condensed_projection.CondenseRecord``.
@dataclass(frozen=True, slots=True)
class MessageDoc:
    """One searchable message row (user/assistant/injected)."""

    id: str
    ts: float
    role: str
    text: str
    injected: bool
    seq: int
    #: The injecting custom row's ``custom_type`` (``"peer_message"``,
    #: ``"hub_message"``, ...); ``None`` on genuine user/assistant rows.
    #: Carried so ``transcript_find`` can drop hidden cross-session docs
    #: (``display.hide_cross_session``) without re-reading the journal. The
    #: scanner already reads this discriminator for its injection rule, so
    #: this is a field copy, not new scanning (design §5.3).
    custom_type: str | None = None

    def to_payload(self) -> dict[str, Any]:
        payload = {
            "id": self.id,
            "ts": self.ts,
            "role": self.role,
            "text": self.text,
            "injected": self.injected,
            "seq": self.seq,
        }
        # Omitted when None, like ``Checkpoint.outcome``: genuine rows pay no
        # bytes for a discriminator they do not carry.
        if self.custom_type is not None:
            payload["custom_type"] = self.custom_type
        return payload

    @staticmethod
    def from_payload(raw: Any) -> "MessageDoc | None":
        if not isinstance(raw, dict):
            return None
        try:
            custom_type = raw.get("custom_type")
            return MessageDoc(
                id=str(raw["id"]),
                ts=float(raw["ts"]),
                role=str(raw["role"]),
                text=str(raw["text"]),
                injected=bool(raw["injected"]),
                seq=int(raw["seq"]),
                custom_type=str(custom_type) if custom_type is not None else None,
            )
        except (KeyError, TypeError, ValueError):
            return None


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """One rail checkpoint: the user's row, or a turn's closing row."""

    id: str
    kind: str
    turn: int
    ts: float
    seq: int
    text: str
    outcome: str | None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "turn": self.turn,
            "ts": self.ts,
            "seq": self.seq,
            "text": self.text,
        }
        if self.outcome is not None:
            payload["outcome"] = self.outcome
        return payload

    @staticmethod
    def from_payload(raw: Any) -> "Checkpoint | None":
        if not isinstance(raw, dict):
            return None
        try:
            outcome = raw.get("outcome")
            return Checkpoint(
                id=str(raw["id"]),
                kind=str(raw["kind"]),
                turn=int(raw["turn"]),
                ts=float(raw["ts"]),
                seq=int(raw["seq"]),
                text=str(raw["text"]),
                outcome=str(outcome) if outcome is not None else None,
            )
        except (KeyError, TypeError, ValueError):
            return None


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One RUN of a conversation: the rows between one opening and the next.

    THE UNIT EVERY SURFACE RE-DERIVES AND NONE OF THEM AGREES ON. The desktop
    partitions its loaded rows (``transcript-rows.ts::walkTurns``), the native
    app runs its own condenser over a different window, the relay web folds a
    third, and the TUI keeps a fourth reading — so a bar's action count and its
    "worked for" are computed from whatever rows happen to be loaded, which is
    why a turn heard the operator report ``30 actions`` at open and ``423
    actions`` after thirteen pages. This record is the ONE derivation, from the
    whole journal, on the backend.

    THE PARTITION RULE IS THE DESKTOP'S, deliberately (``walkTurns``), because
    the facts are consumed by a bar built from that partition: a user row opens
    a run when no run is open, when the open run's last painting row is a
    settled assistant row, when a TERMINAL marker has been seen since the run
    opened (a completion the client paints as ``complete``, or a
    ``session_incident``), or when the open run is an empty preamble that has
    done no work. Otherwise the user row is a STEER and stays inside the run —
    the client's own rule, and the reason a steered run's count is its whole
    count rather than its last turn's.

    ``attention_started`` rows do NOT delimit runs here even though they do in
    the store: the desktop never renders one (``durableRecord`` drops every
    ``custom`` that is not ``completion_attention``), so a partition built from
    them would disagree with the client about which rows belong to which run.

    COUNTS ARE EXACT, and the one case that could make them a lower bound says
    so: ``complete`` is False only when the scanner dropped a row body inside
    the run (a row past :data:`_MAX_KEPT_LINE_BYTES`), where a failure or a
    duration may be unknowable. Measured on this machine: 0 of 65,755 tool rows
    across the twelve largest journals exceed that limit.
    """

    #: The run's opening USER row, or ``""`` for a run whose head is cut off
    #: (a wake/hub run with no user row, or pre-mechanism history).
    opening_user_id: str
    #: The row the client elects as this run's closing answer (the completion
    #: checkpoint's own rule), or ``""`` when the run has no answer.
    closing_answer_id: str
    #: The run's last row, whatever it is.
    last_id: str
    first_seq: int
    last_seq: int
    start_ts: float
    end_ts: float
    action_count: int
    failed_count: int
    worked_seconds: float
    #: True when the run is finished — the facts of a live tail would be
    #: corrected by the next row, and the wire refuses to state them (see
    #: ``open_frame``).
    settled: bool
    outcome: str | None
    complete: bool
    #: INTERNAL BOOKKEEPING, carried in the cache so an incremental scan can
    #: resume a run that straddles its window (see ``_scan_incremental``). The
    #: wire never sees these: ``open_frame.publish_runs`` builds its payloads
    #: field by field, which is also what keeps a future internal addition from
    #: silently becoming a client contract.
    last_painter: str | None = None
    saw_terminal: bool = False
    saw_work: bool = False
    opened_with_user_row: bool = True
    #: The ordinal of the run's last WORK row (an assistant or tool row). The
    #: tail run's settlement test needs it (F4): a marker older than the last work
    #: row has been overtaken by work the run is still accumulating.
    last_work_seq: int = -1
    #: THE CLIENT'S OWN KEY for this run's closing record, in the vocabulary
    #: ``walkTurns`` keys records with (``transcript-reducer.ts``: a tool result is
    #: ``tool:<call_id>``, a completion-marker notice is ``prov-<token>``, anything
    #: else is its entry id). It is what a client matches a fact against, so the
    #: wire's ``run_key`` is this and not an entry id: a head-cut INTERRUPTED run
    #: keyed by its marker's entry id never matched, and the bar showed the
    #: placeholder (measured: "50+" for a 150-action run).
    key_id: str = ""
    #: Whether ANY row of the run reported a duration. The client states ``null``
    #: rather than ``0s`` for a run that reported none (``workedSeconds`` in
    #: ``trace-fold-model.ts``), so the wire must too.
    worked_any: bool = False
    #: The subset of this run's counted calls the desktop HIDES when
    #: ``display.hide_cross_session`` is on: ``send`` tool rows, the arm of its own
    #: filter (``cross-session-visibility.ts::visibleRecords``: ``kind === "tool"
    #: && toolName === "send"``). Additive: a client that hides them subtracts
    #: these from the counts so its bar matches its own fold.
    cross_actions: int = 0
    cross_worked: float = 0.0
    #: The answer THIS REGION saw for the run (the index's per-turn rule). Kept
    #: beside ``closing_answer_id`` rather than replacing it: the record's own
    #: field is what other readers see, and this is what the emit pass consults
    #: first, because a carried run must not keep the answer it had before the
    #: append that completed it.
    answer_id: str = ""

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "opening_user_id": self.opening_user_id,
            "closing_answer_id": self.closing_answer_id,
            "last_id": self.last_id,
            "first_seq": self.first_seq,
            "last_seq": self.last_seq,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "action_count": self.action_count,
            "failed_count": self.failed_count,
            "worked_seconds": self.worked_seconds,
            "settled": self.settled,
            "complete": self.complete,
            "answer_id": self.answer_id,
            "key_id": self.key_id,
            "worked_any": self.worked_any,
            "cross_actions": self.cross_actions,
            "cross_worked": self.cross_worked,
            "last_work_seq": self.last_work_seq,
            "last_painter": self.last_painter,
            "saw_terminal": self.saw_terminal,
            "saw_work": self.saw_work,
            "opened_with_user_row": self.opened_with_user_row,
        }
        if self.outcome is not None:
            payload["outcome"] = self.outcome
        return payload

    @staticmethod
    def from_payload(raw: Any) -> "RunRecord | None":
        if not isinstance(raw, dict):
            return None
        try:
            outcome = raw.get("outcome")
            return RunRecord(
                opening_user_id=str(raw["opening_user_id"]),
                closing_answer_id=str(raw["closing_answer_id"]),
                last_id=str(raw["last_id"]),
                first_seq=int(raw["first_seq"]),
                last_seq=int(raw["last_seq"]),
                start_ts=float(raw["start_ts"]),
                end_ts=float(raw["end_ts"]),
                action_count=int(raw["action_count"]),
                failed_count=int(raw["failed_count"]),
                worked_seconds=float(raw["worked_seconds"]),
                settled=bool(raw["settled"]),
                complete=bool(raw["complete"]),
                outcome=str(outcome) if outcome is not None else None,
                answer_id=str(raw.get("answer_id", "")),
                key_id=str(raw.get("key_id", "")),
                worked_any=bool(raw.get("worked_any", False)),
                cross_actions=int(raw.get("cross_actions", 0)),
                cross_worked=float(raw.get("cross_worked", 0.0)),
                last_work_seq=int(raw.get("last_work_seq", -1)),
                last_painter=(
                    str(raw["last_painter"]) if raw.get("last_painter") is not None else None
                ),
                saw_terminal=bool(raw.get("saw_terminal", False)),
                saw_work=bool(raw.get("saw_work", False)),
                opened_with_user_row=bool(raw.get("opened_with_user_row", True)),
            )
        except (KeyError, TypeError, ValueError):
            return None


#: Minimum rows inside a single trailing run before recording an advanced
#: ``scan.window`` continuation watermark (keeps small far-window journals on
#: their original rewind anchor while avoiding 15 MB re-scans on long runs).
_LONG_RUN_WINDOW_ROWS = 256

#: Cold hydration threshold above which ``checkpoints_view`` refuses to run a
#: synchronous ``probe_index()`` while a paint hold is active.
_PROBE_HYDRATION_HOLD_BYTES = 4 << 20


@dataclass(frozen=True)
class ScanState:
    """Resume point for the incremental-append path (see the module docstring)."""

    rows: int
    offset: int
    window_offset: int
    window_rows: int
    watermark_offset: int | None = None
    watermark_rows: int | None = None

    def to_payload(self) -> dict[str, Any]:
        window: dict[str, Any] = {"offset": self.window_offset, "rows": self.window_rows}
        if self.watermark_offset is not None and self.watermark_rows is not None:
            window["watermark_offset"] = self.watermark_offset
            window["watermark_rows"] = self.watermark_rows
        return {
            "rows": self.rows,
            "offset": self.offset,
            "window": window,
        }

    @staticmethod
    def from_payload(raw: Any) -> "ScanState | None":
        if not isinstance(raw, dict):
            return None
        window = raw.get("window")
        if not isinstance(window, dict):
            return None
        try:
            wm_off = window.get("watermark_offset")
            wm_rows = window.get("watermark_rows")
            watermark_offset = int(wm_off) if wm_off is not None else None
            watermark_rows = int(wm_rows) if wm_rows is not None else None
            return ScanState(
                rows=int(raw["rows"]),
                offset=int(raw["offset"]),
                window_offset=int(window["offset"]),
                window_rows=int(window["rows"]),
                watermark_offset=watermark_offset,
                watermark_rows=watermark_rows,
            )
        except (KeyError, TypeError, ValueError):
            return None


class SourceProjectionViews:
    """Body-free inverse views, built ONCE with this index, never per read.

    Sits on the index's :class:`RowTable`: ``by_id`` maps an id to its last
    ordinal and builds the fact dict on demand, and ``owners`` / ``results`` are
    derived from the table's sparse call maps the first time a reader asks for
    them. The old fields stored one dict per row (the whole facts table) plus two
    dict-of-lists built for every append even when no reader needed them; this
    keeps only the ordinals and the few prune/compaction facts.
    """

    def __init__(self, rows: Any = None) -> None:
        if rows is None:
            rows = RowTable.empty()
        self._rows = rows
        self._ordinals: dict[str, int] = {}
        self.by_id = FactsById(rows, self._ordinals)
        self.duplicates: set[str] = set()
        self.prunes: dict[str, list[dict[str, Any]]] = {}
        self.prune_seqs: dict[str, list[int]] = {}
        self.compactions: list[dict[str, Any]] = []
        self.compaction_seqs: list[int] = []
        # Stored as GC-untracked sorted tuples of strings (not frozensets) so
        # retained transcript indexes do not add set_traverse entries.
        self.preserved_sets: dict[int, tuple[str, ...]] = {}
        self.opaque_causal_seqs: list[int] = []
        self.global_unknown_seqs: list[int] = []
        self.unknown_identity_seqs: list[int] = []
        self.origins_complete = False
        self._owners: dict[str, list[str]] | None = None
        self._results: dict[str, list[str]] | None = None

    @classmethod
    def build(cls, facts: Any) -> "SourceProjectionViews":
        rows = facts.rows if isinstance(facts, FactTable) else facts
        out = cls(rows)
        out._fill_from(0)
        return out

    def _fill_from(self, start: int) -> None:
        """Fold every row from ``start`` into the inverse maps (columns first)."""
        rows = self._rows
        ordinals = self._ordinals
        extra = rows.extra
        for seq in range(start, rows.n):
            if seq in extra:
                self._add_fact(rows.fact(seq), None)
                continue
            id_ = rows.ids[seq]
            if id_ in ordinals:
                self.duplicates.add(id_)
            ordinals[id_] = seq
            if not id_:
                self.unknown_identity_seqs.append(seq)
            mask = rows.flags[seq]
            if mask & FLAG_GLOBAL_UNKNOWN:
                self.global_unknown_seqs.append(seq)
            if mask & FLAG_OPAQUE_CAUSAL:
                self.opaque_causal_seqs.append(seq)
            target = rows.prunes.get(seq)
            # Same rule as ``_add_fact``: a prune_target counts only on a row the
            # validator classifies as ``prune``. A validator-accepted document may
            # carry the key on another class; cold build and incremental append
            # must agree on it.
            if target is not None and rows.classes[seq] == CODE_PRUNE:
                self.prunes.setdefault(target, []).append(rows.fact(seq))
                self.prune_seqs.setdefault(target, []).append(seq)
            if rows.classes[seq] == CODE_COMPACTION:
                fact = rows.fact(seq)
                self.compactions.append(fact)
                self.compaction_seqs.append(seq)
                self.preserved_sets[seq] = tuple(
                    sorted(set(fact.get("preserved_candidate_ids", ())))
                )

    def _add_fact(self, fact: dict[str, Any], cow_lists: set[tuple[str, str]] | None) -> None:
        id_, seq = fact["id"], fact["seq"]
        if id_ in self._ordinals:
            self.duplicates.add(id_)
        self._ordinals[id_] = seq
        if not id_:
            self.unknown_identity_seqs.append(seq)
        flags = fact.get("flags", [])
        if "global_unknown" in flags:
            self.global_unknown_seqs.append(seq)
        if "opaque_causal" in flags:
            self.opaque_causal_seqs.append(seq)
        if fact["source_class"] == "prune" and fact.get("prune_target"):
            target = fact["prune_target"]
            if (
                cow_lists is not None
                and ("prunes", target) not in cow_lists
                and target in self.prunes
            ):
                self.prunes[target] = list(self.prunes[target])
                self.prune_seqs[target] = list(self.prune_seqs[target])
                cow_lists.add(("prunes", target))
            self.prunes.setdefault(target, []).append(fact)
            self.prune_seqs.setdefault(target, []).append(seq)
        if fact["source_class"] == "compaction":
            self.compactions.append(fact)
            self.compaction_seqs.append(seq)
            self.preserved_sets[seq] = tuple(sorted(set(fact.get("preserved_candidate_ids", ()))))

    @property
    def owners(self) -> dict[str, list[str]]:
        """``call_id -> owning row ids``; derived from the table on first use."""
        if self._owners is None:
            rows = self._rows
            out: dict[str, list[str]] = {}
            if rows.extra:
                for seq in range(rows.n):
                    fact = rows.fact(seq)
                    for call in fact.get("call_ids", []):
                        out.setdefault(call, []).append(fact["id"])
            else:
                for seq, calls in rows.call_ids.items():
                    row_id = rows.ids[seq]
                    for call in calls:
                        out.setdefault(call, []).append(row_id)
            self._owners = out
        return self._owners

    @property
    def results(self) -> dict[str, list[str]]:
        """``call_id -> result row ids``; derived from the table on first use."""
        if self._results is None:
            rows = self._rows
            out: dict[str, list[str]] = {}
            if rows.extra:
                for seq in range(rows.n):
                    fact = rows.fact(seq)
                    call = fact.get("result_call_id")
                    if call:
                        out.setdefault(call, []).append(fact["id"])
            else:
                for seq, call in rows.results.items():
                    out.setdefault(call, []).append(rows.ids[seq])
            self._results = out
        return self._results

    def extend_append_only(
        self, new_table: Any, *, origins_complete: bool
    ) -> "SourceProjectionViews":
        """Copy-on-write O(len(new rows)) extension over an append-only suffix.

        Avoids re-walking the whole table during incremental refreshes while
        keeping ``self`` untouched for concurrent readers. Only the appended rows
        are folded in (through :meth:`_add_fact`, one fact per new row), and the
        lazy call maps are dropped so the next reader derives them from the new
        table.
        """
        old_n = self._rows.n
        out = SourceProjectionViews.__new__(SourceProjectionViews)
        out._rows = new_table
        out._ordinals = dict(self._ordinals)
        out.by_id = FactsById(new_table, out._ordinals)
        out.duplicates = set(self.duplicates)
        out.prunes = dict(self.prunes)
        out.prune_seqs = dict(self.prune_seqs)
        out.compactions = list(self.compactions)
        out.compaction_seqs = list(self.compaction_seqs)
        out.preserved_sets = dict(self.preserved_sets)
        out.opaque_causal_seqs = list(self.opaque_causal_seqs)
        out.global_unknown_seqs = list(self.global_unknown_seqs)
        out.unknown_identity_seqs = list(self.unknown_identity_seqs)
        out.origins_complete = origins_complete
        out._owners = None
        out._results = None
        cow_lists: set[tuple[str, str]] = set()
        for seq in range(old_n, new_table.n):
            out._add_fact(new_table.fact(seq), cow_lists)
        return out

    def _share_ordinals(self, journal_rows: dict[str, int]) -> None:
        """Share ``journal_rows`` instead of retaining a duplicate 100k+ dict.

        Safe only when ``origins_complete`` holds and there are no unknown
        (empty-string) identities, in which case ``self._ordinals`` and
        ``journal_rows`` carry the exact same ``id -> seq`` mapping.
        """
        if (
            self.origins_complete
            and not self.unknown_identity_seqs
            and self._ordinals is not journal_rows
            and len(self._ordinals) == len(journal_rows)
        ):
            self._ordinals = journal_rows
            self.by_id = FactsById(self._rows, journal_rows)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SourceProjectionViews):
            return NotImplemented
        return (
            self._rows == other._rows
            and self._ordinals == other._ordinals
            and self.duplicates == other.duplicates
            and self.prunes == other.prunes
            and self.prune_seqs == other.prune_seqs
            and self.compactions == other.compactions
            and self.compaction_seqs == other.compaction_seqs
            and self.preserved_sets == other.preserved_sets
            and self.opaque_causal_seqs == other.opaque_causal_seqs
            and self.global_unknown_seqs == other.global_unknown_seqs
            and self.unknown_identity_seqs == other.unknown_identity_seqs
            and self.origins_complete == other.origins_complete
        )

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result


def _views_after_append(
    previous: "TranscriptIndex", new_table: Any, cut: int
) -> SourceProjectionViews | None:
    """``previous``'s views extended to ``new_table``, or ``None`` when it is no append.

    ``new_table`` keeps ``previous``'s first ``cut`` rows and holds freshly derived
    ones after that. An incremental refresh always RE-READS its open window, so
    ``cut`` is normally short of the old table's end while every re-read fact is
    equal to the one it replaces. Rebuilding the views for that walked every row of
    the session in Python on every append (~65 ms of GIL per 90k rows, in the
    server and in each session's runtime). Comparing the window costs the window.
    """
    old = previous.source_projection_facts
    if not previous._origins_complete or not isinstance(old, FactTable):
        return None
    old_rows = old.rows
    if not 0 <= cut <= old_rows.n or new_table.n < old_rows.n:
        return None
    if not old_rows.facts_equal_range(new_table, cut, old_rows.n):
        return None
    return previous.source_views.extend_append_only(new_table, origins_complete=True)


def source_projection_fact(entry: Any, seq: int) -> dict[str, Any]:
    """Extract IDs/flags before rail classification drops semantic information.

    This receives the scanner's ALREADY parsed JSON. No reparse, arguments,
    prose, prune notices or preserved bodies are retained. Incomplete semantic
    shape fails closed; opaque tool bodies have causal rather than global scope.
    """
    from local_operator.harness.rows import (
        is_ask_gate_divert_row,
        is_hidden_tool_name,
        is_hidden_wake_delivery,
        is_settle_only_ask,
    )

    fact: dict[str, Any] = {
        "id": "",
        "seq": seq,
        "source_class": "invalid",
        "flags": ["global_unknown"],
    }
    if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
        return fact
    fact["id"] = entry["id"]
    payload = entry.get("payload")
    if not isinstance(payload, dict):
        return fact
    etype = entry.get("type")
    fact["flags"] = []
    if etype == "custom":
        fact["source_class"] = "bookkeeping"
    elif etype == "prune":
        fact["source_class"] = "prune"
        target = payload.get("target")
        if isinstance(target, str) and 1 <= len(target) <= 128:
            fact["prune_target"] = target
        else:
            fact["flags"] = ["global_unknown"]
    elif etype == "compaction":
        fact["source_class"] = "compaction"
        kept = payload.get("first_kept_entry_id")
        if kept is not None and (not isinstance(kept, str) or not 1 <= len(kept) <= 128):
            fact["flags"].append("incomplete")
        else:
            fact["first_kept_entry_id"] = kept
        preserved = payload.get("preserved_user_turns", [])
        if (
            not isinstance(preserved, list)
            or len(preserved) > 512
            or any(
                not isinstance(turn, dict)
                or not isinstance(turn.get("id"), str)
                or not 1 <= len(turn["id"]) <= 128
                for turn in preserved
            )
        ):
            fact["flags"].append("incomplete")
        else:
            fact["preserved_candidate_ids"] = [turn["id"] for turn in preserved]
    elif etype == "message":
        kind = payload.get("kind", "message")
        if kind not in ("message", "custom"):
            fact["flags"] = ["global_unknown"]
            return fact
        fact["source_class"] = "custom_message" if kind == "custom" else "plain_message"
        if kind == "custom":
            if payload.get("custom_type"):
                fact["flags"].append("injection")
            else:
                fact["flags"].append("incomplete")
        else:
            role = payload.get("role")
            if role not in ("user", "assistant", "tool"):
                fact["flags"].append("incomplete")
            calls = payload.get("tool_calls", [])
            if (
                not isinstance(calls, list)
                or len(calls) > 512
                or any(
                    not isinstance(call, dict)
                    or not isinstance(call.get("id"), str)
                    or not 1 <= len(call["id"]) <= 128
                    for call in calls
                )
            ):
                fact["flags"].append("opaque_causal")
            elif calls and role != "assistant":
                fact["flags"].append("opaque_causal")
            elif calls:
                fact["call_ids"] = [call["id"] for call in calls]
                if any(is_settle_only_ask(call.get("name"), queued_engine=True) for call in calls):
                    fact["flags"].append("ask")
                if any(is_hidden_tool_name(call.get("name")) for call in calls):
                    fact["flags"].append("hidden")
            if role == "tool":
                call = payload.get("tool_call_id")
                if isinstance(call, str) and 1 <= len(call) <= 128:
                    fact["result_call_id"] = call
                else:
                    fact["flags"].append("opaque_causal")
                if is_settle_only_ask(payload.get("tool_name"), queued_engine=True):
                    fact["flags"].append("ask")
        if (
            _row_is_invisible(entry)
            or is_ask_gate_divert_row(entry)
            or is_hidden_wake_delivery(payload)
        ):
            fact["flags"].append("hidden")
    else:
        fact["flags"] = ["global_unknown"]
    fact["flags"] = sorted(set(fact["flags"]))
    return fact


#: ``source_projection_fact`` vocabularies, hoisted out of the hydration
#: validator so a cold index decode builds them once, not once per call.
_FACT_KEYS = frozenset(
    (
        "id",
        "seq",
        "source_class",
        "flags",
        "call_ids",
        "result_call_id",
        "prune_target",
        "first_kept_entry_id",
        "preserved_candidate_ids",
    )
)
_FACT_CLASSES = frozenset(
    (
        "plain_message",
        "custom_message",
        "prune",
        "compaction",
        "bookkeeping",
        "opaque",
        "invalid",
    )
)
_FACT_FLAGS = frozenset(
    ("injection", "hidden", "ask", "incomplete", "opaque_causal", "global_unknown")
)
_OPAQUE_FLAG_SETS = (frozenset(("opaque_causal",)), frozenset(("global_unknown",)))
_FACT_CALL_ID_KEYS = ("call_ids", "preserved_candidate_ids")
_FACT_ID_KEYS = ("result_call_id", "prune_target", "first_kept_entry_id")
_NO_FACT_FLAGS: frozenset[str] = frozenset()
_FACT_MISSING = object()


def valid_source_projection_facts(
    facts: Any, scan: ScanState, rows: dict[str, Any], *, first_seq: int = 0
) -> bool:
    """Cache structure/origins are validated, not silently repaired/truncated.

    ``first_seq`` judges a SUFFIX of the table by the same rules: ``facts`` then
    starts at that ordinal and ``rows`` holds only the ids it introduces.
    """
    # ``ScanState.rows`` is NOT cross-checked against ``len(facts)``: documents
    # written before the total was recorded on the incremental path hold a
    # suffix-only count, and rejecting them would force a rescan of every such
    # cache. Contiguous fact ordinals plus last-ID origins validate the complete
    # table without mistaking a valid append for corruption.
    #
    # ONE TIGHT PASS: this runs over every journal row on cold hydration (296k
    # rows on the largest live session, seconds under cProfile), so the
    # vocabularies are module constants, the key-set check is the C-level dict
    # view comparison, and each fact's flags are validated and folded to a set
    # ONCE. Every rule and its rejection boundary is unchanged.
    if not isinstance(facts, list) or not 0 <= scan.window_rows <= first_seq + len(facts):
        return False
    last: dict[str, int] = {}
    for offset, fact in enumerate(facts):
        seq = offset + first_seq
        if not isinstance(fact, dict) or not fact.keys() <= _FACT_KEYS:
            return False
        if type(fact.get("seq")) is not int or fact["seq"] != seq:
            return False
        row_id = fact.get("id")
        if type(row_id) is not str and not isinstance(row_id, str):
            return False
        source_class = fact.get("source_class")
        if type(source_class) is not str:
            if not isinstance(source_class, str):
                return False
        if source_class not in _FACT_CLASSES:
            return False
        flags = fact.get("flags")
        if type(flags) is not list:
            if not isinstance(flags, list):
                return False
        flags_set: Any
        if not flags:
            flags_set = _NO_FACT_FLAGS
        else:
            for flag in flags:
                if type(flag) is not str:
                    if not isinstance(flag, str):
                        return False
                if flag not in _FACT_FLAGS:
                    return False
            flags_set = set(flags)
        for key in _FACT_CALL_ID_KEYS:
            values = fact.get(key, _FACT_MISSING)
            if values is _FACT_MISSING:
                continue
            if not isinstance(values, list) or len(values) > 512:
                return False
            for value in values:
                if not isinstance(value, str) or not 1 <= len(value) <= 128:
                    return False
        for key in _FACT_ID_KEYS:
            value = fact.get(key)
            if value is not None and (not isinstance(value, str) or not 1 <= len(value) <= 128):
                return False
        if source_class == "invalid":
            if "global_unknown" not in flags_set:
                return False
        elif source_class == "opaque":
            if flags_set not in _OPAQUE_FLAG_SETS:
                return False
        elif source_class == "prune":
            if not fact.get("prune_target") and "global_unknown" not in flags_set:
                return False
        elif source_class == "compaction":
            if "incomplete" not in flags_set and (
                "first_kept_entry_id" not in fact or "preserved_candidate_ids" not in fact
            ):
                return False
        if row_id:
            last[row_id] = seq
    return last == rows


def default_tail_facts() -> dict[str, Any]:
    """Empty tail-fact byte-range pointers proven across a scanned journal."""
    return {
        "frontend_checkpoint": None,
        "frontend_checkpoint_seq": None,
        "spend": None,
        "spend_seq": None,
        "usage": None,
        "selection_ranges": [],
        "selection_complete": True,
        "last_shrink_offset": None,
    }


def _valid_byte_range(value: Any, size: int) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and type(value[0]) is int
        and type(value[1]) is int
        and 0 <= value[0] < value[1] <= size
    )


def _valid_tail_facts(raw: Any, size: int) -> dict[str, Any] | None:
    """Validate persisted ``tail_facts`` against the scanned journal size."""
    if not isinstance(raw, dict):
        return None
    out = default_tail_facts()
    for key in ("frontend_checkpoint", "spend", "usage"):
        val = raw.get(key)
        if val is None:
            out[key] = None
        elif _valid_byte_range(val, size):
            out[key] = [int(val[0]), int(val[1])]
        else:
            return None
    for seq_key in ("frontend_checkpoint_seq", "spend_seq"):
        sval = raw.get(seq_key)
        if sval is None:
            out[seq_key] = None
        elif type(sval) is int and sval >= 0:
            out[seq_key] = sval
        else:
            return None
    raw_sel = raw.get("selection_ranges")
    if not isinstance(raw_sel, list):
        return None
    sel_out: list[list[int]] = []
    for item in raw_sel:
        if not _valid_byte_range(item, size):
            return None
        sel_out.append([int(item[0]), int(item[1])])
    out["selection_ranges"] = sel_out
    sel_complete = raw.get("selection_complete")
    out["selection_complete"] = sel_complete if isinstance(sel_complete, bool) else False
    shrink_off = raw.get("last_shrink_offset")
    if shrink_off is None:
        out["last_shrink_offset"] = None
    elif type(shrink_off) is int and 0 <= shrink_off <= size:
        out["last_shrink_offset"] = shrink_off
    else:
        return None
    return out


@dataclass
class TranscriptIndex:
    """The parsed cache: checkpoints, message docs, and the scan's own facts."""

    checkpoints: list[Checkpoint]
    messages: list[MessageDoc]
    sig: dict[str, Any]
    coverage: dict[str, Any]
    naming: dict[str, Any]
    scan: ScanState
    #: The run partition and its per-run facts (the open frame's source).
    #: Defaulted so a caller that only wants the rail can build an index
    #: without one — and so the field's arrival is not a second constructor
    #: arity every existing call site has to learn.
    runs: list[RunRecord] = field(default_factory=list)
    #: Compact per-run condensed projection summaries (v9+), persisted in the
    #: SQLite read-model ``condensed_runs`` table for O(1) condensed page reads.
    condensed_runs: list[CondensedRunSummary] = field(default_factory=list)
    #: Witnessed byte-range pointers for ``frontend_state_checkpoint_v1``,
    #: ``session_spend.v1``, newest post-shrink ``usage``, and ``selected_model``
    #: rows (v9+). Eliminates whole-file absence scans on cold opens.
    tail_facts: dict[str, Any] = field(default_factory=default_tail_facts)
    #: Opaque scan lineage: append preserves it, rebuild/cache loss remints it.
    #: Equality only; response freshness belongs to the caller's request fence.
    journal_generation: str = ""
    #: ALL complete rows by entry id, not just search/rail rows. Derived during
    #: the scan already paid for those views; page readers do indexed lookups.
    journal_rows: dict[str, int] = field(default_factory=dict)
    # PROTOTYPE: offsets come from the same scanner/witness as ordinals. They
    # retain no payload and do not certify settled replay projection semantics.
    journal_ranges: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    source_projection_facts: FactTable | list[dict[str, Any]] = field(default_factory=list)
    source_views: SourceProjectionViews = field(
        default_factory=SourceProjectionViews, init=False, repr=False, compare=False
    )
    _precomputed_views: (
        tuple[FactTable | list[dict[str, Any]], dict[str, int], SourceProjectionViews] | None
    ) = field(default=None, repr=False, compare=False)
    _origins_complete_hint: tuple[FactTable | list[dict[str, Any]], dict[str, int], bool] | None = (
        field(default=None, repr=False, compare=False)
    )
    _tail_state: Any = field(default=None, repr=False, compare=False)
    _incremental_base: tuple[tuple[int, int, int] | None, dict[str, int]] | None = field(
        default=None, repr=False, compare=False
    )
    #: Process-only calibrated weight from :func:`_estimate_index_bytes`; never
    #: serialized. ``init=False`` keeps constructors/replace unchanged, and
    #: ``_detached()``'s ``copy`` carries it to the memo's view.
    _retained_bytes: int | None = field(default=None, repr=False, compare=False, init=False)
    version: int = TRANSCRIPT_INDEX_VERSION
    # Process-only identity of the JSON FD that supplied naming+source facts.
    # Never serialized; delayed migration must not overwrite a newer naming write.
    publication_identity: tuple[int, int, int] | None = field(
        default=None, repr=False, compare=False
    )
    # Only the exact-source scan supplies this. Persisted v9 facts and an
    # incremental index's last row are not witnesses for a redaction decision.
    exact_source_stamp: tuple[int, int, int, int, int] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def _row_table(self) -> RowTable:
        """The packed table behind ``source_projection_facts`` (FactTable after init)."""
        facts = self.source_projection_facts
        if isinstance(facts, FactTable):
            return facts.rows
        return RowTable.from_facts(facts, {}, self.journal_rows)

    def __post_init__(self) -> None:
        # Packed row storage is the one home for row facts and byte spans: builders
        # may hand over a RowTable, a FactTable, or the old list/dict pair (tests and
        # ``dataclasses.replace``), and every one lands in a RowTable-backed view so
        # no path keeps the old per-row dicts alive.
        facts = self.source_projection_facts
        ranges = self.journal_ranges
        if isinstance(facts, FactTable):
            table = facts.rows
        elif isinstance(facts, RowTable):
            table = facts
            self.source_projection_facts = FactTable(table)
        else:
            table = RowTable.from_facts(
                list(facts) if facts is not None else [],
                ranges if isinstance(ranges, Mapping) else {},
                self.journal_rows,
            )
            self.source_projection_facts = FactTable(table)
        if not isinstance(ranges, JournalRanges) or ranges.rows is not table:
            self.journal_ranges = JournalRanges(table, self.journal_rows)
        # Match by container identity so ``dataclasses.replace(idx, source_projection_facts=...)``
        # always recomputes views and ``origins_complete`` cleanly rather than inheriting stale
        # hints from the pre-replace instance.
        pre = self._precomputed_views
        if (
            pre is not None
            and pre[0] is self.source_projection_facts
            and pre[1] is self.journal_rows
        ):
            self.source_views = pre[2]
            self.source_views._share_ordinals(self.journal_rows)
            return
        views = SourceProjectionViews.build(self.source_projection_facts)
        hint = self._origins_complete_hint
        if (
            hint is not None
            and hint[0] is self.source_projection_facts
            and hint[1] is self.journal_rows
        ):
            views.origins_complete = hint[2]
        else:
            views.origins_complete = {
                id_: seq for id_, seq in views._ordinals.items() if id_
            } == self.journal_rows
        views._share_ordinals(self.journal_rows)
        self.source_views = views

    @property
    def _origins_complete(self) -> bool:
        return self.source_views.origins_complete


def journal_coordinates_for_page(
    index: TranscriptIndex, page: "TranscriptPage"
) -> tuple[str, dict[str, int]] | None:
    """Coordinates only when the payload and index share one verified source.

    Feature support does not imply readiness. A stale/building index, raced
    page, unknown domain or missing id has no authority; never fabricate a
    coordinate for it or attach a fresh generation to an old page's payload.
    This is a bounded lookup over the page, with no filesystem/journal scan.
    """
    source = page.source_signature
    indexed = (index.sig.get("inode"), index.sig.get("size"), index.sig.get("mtime"))
    if not index.journal_generation or source is None or source != indexed:
        return None
    if any(entry.id not in index.journal_rows for entry in page.entries):
        return None
    return index.journal_generation, {
        entry.id: index.journal_rows[entry.id] for entry in page.entries
    }


def _index_dir(config_dir: str | Path) -> Path:
    return Path(config_dir) / "cache" / _INDEX_DIRNAME


def index_path(config_dir: str | Path, session_id: str) -> Path:
    """Where one session's index lives."""
    return _index_dir(config_dir) / f"{session_id}.json"


def _journal_path(config_dir: str | Path, session_id: str) -> Path:
    return Path(config_dir) / "sessions" / session_id / TRANSCRIPT_FILENAME


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------


def _read_raw(config_dir: str | Path, session_id: str) -> dict[str, Any] | None:
    """The cache file's raw document, or ``None`` when absent/unreadable/junk.

    Deliberately version-agnostic: parts of it (``naming``) survive a version
    mismatch, so the reader cannot be the thing that discards it.

    TWO LAYOUTS ARE READ HERE, and both return the same whole document. A file
    without ``store`` is the classic single document. A file WITH ``store`` is a
    small HEAD naming an immutable snapshot plus a committed prefix of an
    append-only delta log (see "Incremental publication" above
    :func:`write_index`); the document is the snapshot with every committed delta
    applied and the head's own fields on top. ``_publication_identity`` is the
    HEAD's identity in both layouts, because the head is what every publication
    atomically replaces — the receipt semantics callers rely on are unchanged.
    """
    path = index_path(config_dir, session_id)
    # A compaction can retire the snapshot named by a head this reader already
    # holds; the retry re-reads the (newer) head instead of failing the read.
    for _attempt in range(3):
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                stamp = os.fstat(handle.fileno())
                raw = handle.read()
        except OSError:
            return None
        try:
            loaded = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(loaded, dict):
            return None
        if "store" in loaded:
            try:
                loaded = _assemble(path.parent, session_id, loaded)
            except FileNotFoundError:
                continue
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                # A delta that fails its frame inside the COMMITTED range is not a
                # torn write (those lie past the committed length and are never
                # read); it is damage. The cache is derived: answering "unusable"
                # sends the caller to the rescan that rebuilds it from the journal.
                return None
            if loaded is None:
                return None
        # Private read receipt, deliberately ignored by write_index's explicit payload.
        loaded["_publication_identity"] = (stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)
        return loaded
    return None


def _index_from_raw(raw: dict[str, Any] | None) -> TranscriptIndex | None:
    """Typed view of a cache document, or ``None`` when it is not usable."""
    if not isinstance(raw, dict) or raw.get("version") != TRANSCRIPT_INDEX_VERSION:
        return None
    scan = ScanState.from_payload(raw.get("scan"))
    if scan is None:
        return None
    sig = raw.get("sig")
    coverage = raw.get("coverage")
    naming = raw.get("naming")
    if not isinstance(sig, dict) or not isinstance(coverage, dict):
        return None
    checkpoints = raw.get("checkpoints")
    messages = raw.get("messages")
    if not isinstance(checkpoints, list) or not isinstance(messages, list):
        return None
    raw_ranges = raw.get("journal_ranges")
    raw_rows = raw.get("journal_rows")
    if (
        not isinstance(raw_ranges, dict)
        or not isinstance(raw_rows, dict)
        or raw_ranges.keys() != raw_rows.keys()
    ):
        return None
    size = sig.get("size")
    if type(size) is not int:
        return None
    # One pass validates every row id/ordinal and its byte span (the same
    # rules the two separate comprehensions this replaces applied); the spans
    # stay in the decoded document and the table builder reads them from there.
    for row_id, seq in raw_rows.items():
        if type(row_id) is not str and not isinstance(row_id, str):
            return None
        if type(seq) is not int or seq < 0:
            return None
        span = raw_ranges[row_id]
        if (
            type(span) is not list
            and type(span) is not tuple
            and not isinstance(span, (list, tuple))
        ):
            return None
        if len(span) != 2:
            return None
        start, end = span
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= size:
            return None
    # The isinstance narrows for the TYPE CHECKER the same shape the validator
    # already refuses at runtime (it answers False for a non-list): one
    # condition, so the facts map reaching the constructor is provably the
    # list the validator just accepted.
    facts = raw.get("source_projection_facts")
    if not isinstance(facts, list) or not valid_source_projection_facts(facts, scan, raw_rows):
        return None
    # A document an incremental refresh wrote before ``scan.rows`` recorded the
    # journal's total holds a suffix-only count (O1, #3034 QA). The validated
    # facts table has exactly one entry per scanned row on both scan paths, so
    # its length IS the total: restating it here heals those caches on read,
    # with no version bump and no forced rescan of every session's index.
    if scan.rows != len(facts):
        scan = replace(scan, rows=len(facts))
    parsed_checkpoints = [c for c in (Checkpoint.from_payload(c) for c in checkpoints) if c]
    parsed_messages = [m for m in (MessageDoc.from_payload(m) for m in messages) if m]
    raw_runs = raw.get("runs")
    parsed_runs = (
        [r for r in (RunRecord.from_payload(r) for r in raw_runs) if r]
        if isinstance(raw_runs, list)
        else []
    )
    raw_condensed = raw.get("condensed_runs")
    if not isinstance(raw_condensed, list):
        return None
    parsed_condensed: list[CondensedRunSummary] = []
    for item in raw_condensed:
        parsed_item = CondensedRunSummary.from_payload(item)
        if parsed_item is None:
            return None
        parsed_condensed.append(parsed_item)
    tail_facts = _valid_tail_facts(raw.get("tail_facts"), size)
    if tail_facts is None:
        return None
    # Every id/ordinal was validated above, so the dict is already the filtered
    # journal_rows the old comprehension rebuilt (str keys, non-negative ints).
    journal_rows = dict(raw_rows)
    # The decoded dicts are only the transport format: fold them into the packed
    # table here so the settled index (and every process that holds it) keeps
    # arrays and shared id strings, not one dict and one tuple per row.
    table = RowTable.from_validated_facts(facts, raw_ranges, journal_rows)
    fact_table = FactTable(table)
    return TranscriptIndex(
        checkpoints=parsed_checkpoints,
        messages=parsed_messages,
        publication_identity=raw.get("_publication_identity"),
        sig=sig,
        coverage=coverage,
        naming=naming if isinstance(naming, dict) else {},
        scan=scan,
        runs=parsed_runs,
        condensed_runs=parsed_condensed,
        tail_facts=tail_facts,
        journal_generation=(
            raw["journal_generation"] if isinstance(raw.get("journal_generation"), str) else ""
        ),
        source_projection_facts=fact_table,
        journal_ranges=JournalRanges(table, journal_rows),
        journal_rows=journal_rows,
        # The validator just proved each non-empty id's LAST ordinal equals the
        # journal_rows map, which is exactly origins_complete; skip the
        # 296k-entry rebuild the default path does to learn the same fact.
        _origins_complete_hint=(fact_table, journal_rows, True),
    )


def read_index(config_dir: str | Path, session_id: str) -> TranscriptIndex | None:
    """The cached index as a typed view (no freshness check), else ``None``."""
    return _read_indexed(config_dir, session_id)[1]


# ---------------------------------------------------------------------------
# Incremental publication: immutable snapshot + append-only delta + small head
# ---------------------------------------------------------------------------
#
# WHY THIS EXISTS. The canonical document holds the whole transcript's derived
# facts — every message doc, checkpoint, run, journal row/range and source
# fact. A one-row append re-derives only the resume window's suffix, yet base
# serialised and fsynced the WHOLE document on every refresh, and the live
# trigger (``serving.py``'s journal-order correction calls ``start_refresh`` on
# every durable commit) made that a per-row cost. Measured on a real 470 MB
# journal (2026-11-03, 62.9 MB index): every one-row append refresh took
# 1.3-1.55 s of CPU and rewrote 62.9 MB; the operator's session republished it
# 9x in 60 s (~570 MB/min of writes for ~100 KB of new facts).
#
# THE LAYOUT. ``<sid>.json`` stays the commit point and keeps base's resume head
# (``version, sig, scan, journal_generation`` first, in order — the paint hold's
# ``_read_resume_head`` and the read model's ``header()`` parse only that), but
# it becomes a HEAD of a few KB that also carries ``coverage``, ``naming`` and a
# ``store`` pointer:
#
#   ``<sid>.snap.<id>.snapshot``  an IMMUTABLE whole document (base's JSON), written
#                             once per compaction, never modified afterwards.
#   ``<sid>.delta.<id>.log``  append-only frames, each one the re-derived suffix
#                             of one publication, bound to that snapshot.
#   head ``store``            ``{"snapshot", "delta", "frames", "length"}`` — the
#                             COMMITTED prefix of the delta.
#
# A publication appends ONE frame (the suffix past the previous publication's
# kept prefix), fsyncs it, then atomically replaces the head with the new
# committed length. The cost is the suffix plus the head, not the history.
#
# CRASH SAFETY. A reader trusts only ``[0, length)`` of the delta, the head's
# number, and the head is replaced atomically (temp + fsync + ``os.replace``)
# AFTER the frame is durable. So:
#   * a crash mid-frame leaves bytes past ``length`` that no head names; the next
#     writer truncates them before appending (a torn tail is ignored, never read);
#   * a crash between frame and head leaves the old head: the old publication is
#     served, intact, and the next refresh re-derives the same suffix;
#   * every frame is ``<len> <crc32>\n<json>\n``; a frame inside the committed
#     range that fails its check is damage, and ``_read_raw`` answers ``None`` so
#     the caller rescans the journal — the cache is derived, never authority.
# Snapshots are never modified in place (a compaction writes a NEW id), so a
# reader that resolved a head always finds consistent files or a missing one
# (retired by a later compaction), and retries on the newer head.
#
# MIGRATION. A classic document (no ``store`` key) reads exactly as before. The
# first incremental publication over one HARD-LINKS the existing file as the
# snapshot (no copy, no re-serialisation), so no session pays a forced rebuild;
# where links are unsupported it falls back to one ordinary whole write.
#
# COMPACTION. When the committed delta exceeds ``_DELTA_COMPACT_FRACTION`` of the
# snapshot (or ``_DELTA_COMPACT_FRAMES`` frames), the next publication writes a
# whole new snapshot and an empty delta. Amortised, the bytes written per
# publication stay proportional to the new content.

#: Compact once the delta is this fraction of its snapshot's size. A quarter
#: keeps read amplification (snapshot + delta parsed per cold read) at <=1.25x
#: while amortising one whole write over many appends.
_DELTA_COMPACT_FRACTION = 0.25
#: ... or once it holds this many frames, so a session of tiny appends against a
#: tiny snapshot does not grow an unbounded chain of frames to replay.
_DELTA_COMPACT_FRAMES = 512
#: Below this snapshot size the whole document IS the cheap write: a small
#: session keeps base's single-file layout and pays nothing for the store.
_STORE_MIN_BYTES = 1 << 20

#: The list sections a frame carries a suffix of. Each is ordered by ``seq``
#: (``first_seq`` for runs) and an incremental refresh keeps a PREFIX of each and
#: re-derives the rest — exactly the shape a ``(keep, tail)`` frame encodes.
_LIST_SECTIONS = ("checkpoints", "messages", "runs", "condensed_runs", "source_projection_facts")
#: The snapshot sections that grow with the session, written and read in batches.
_BATCHED_SECTIONS = (*_LIST_SECTIONS, "journal_rows", "journal_ranges")

#: Store file ids are writer-minted uuid hex; anything else in a head is refused
#: rather than joined into a path.
_STORE_ID = re.compile(r"[0-9a-f]{32}\Z")
#: The two store file shapes, and nothing else, are what ``_retire`` and
#: ``_sweep_missing`` may reclaim; group 1 is the owning session id.
#:
#: NEITHER SHAPE MAY END IN ``.json``. Builds before this store sweep the cache
#: directory with "unlink any ``*.json`` whose STEM is not a session directory"
#: (``_sweep_missing`` as shipped through 0.96.1), and the stem of
#: ``<sid>.snap.<hex>.json`` is ``<sid>.snap.<hex>`` — so one old process doing
#: one full scan deleted every live snapshot (PR #3387 review R2 / QA Q1). Old
#: running sessions keep that code in memory across ``lop-update``, so the
#: mixed fleet is the normal state; a non-``.json`` suffix is what that sweep
#: provably skips. ``test_an_old_builds_sweep_leaves_store_files_alone`` runs a
#: copy of the old predicate against a store directory.
_STORE_FILE = re.compile(
    r"([A-Za-z0-9_-]{1,128})\."
    r"(?:snap\.[0-9a-f]{32}\.snapshot(?:\.(?:zst|gz))?|delta\.[0-9a-f]{32}\.log)\Z"
)
#: A snapshot being staged: ``<snapshot name>.<pid>.tmp``. A writer that dies
#: mid-write leaves one the size of the whole index; ``_retire`` reclaims it once
#: its pid is gone (or it is older than ``_STAGED_GRACE_S`` — pids are reused).
_STAGED_FILE = re.compile(
    r"([A-Za-z0-9_-]{1,128})\.snap\.[0-9a-f]{32}\.snapshot(?:\.(?:zst|gz))?\.([0-9]{1,10})\.tmp\Z"
)
_STAGED_GRACE_S = 3600.0

#: Parse memo: head path -> (head identity, typed index, store, small raw fields).
#: Bounded like the resident set. Worker threads read and write it (refreshes run
#: under ``asyncio.to_thread``), hence the lock around every compound access.
_ParseMemo = tuple[tuple[int, int, int], Any, "dict[str, Any] | None", dict[str, Any]]
_PARSED: "OrderedDict[str, _ParseMemo]" = OrderedDict()
#: A COUNT cap, not the retention policy: the byte budget below is. It only
#: stops a stream of tiny sessions from growing the map without bound, and over
#: it the CHEAPEST entry (smallest :func:`_estimate_index_bytes`) is evicted
#: first, so one expensive-to-rebuild parse is never displaced by N cheap ones.
#: 64 covers the live runtimes a daemon hosts at once (33 measured) plus viewers.
_PARSED_SESSIONS = 16
#: What ``_PARSED`` RESTS at, by :func:`_estimate_index_bytes` (always keeps at
#: least 1 entry so a single large active session still hits memo).
_PARSED_MAX_BYTES = 48 * 1024 * 1024
#: What it may hold while every entry is IN USE. One session of 278k rows (seen live)
#: is over the resting budget by itself, so each refresh of any other session evicted
#: it and its next append decoded the whole index again: seconds of GIL, and a larger
#: peak than keeping it. Above this the oldest goes even if it is in use.
#: THE LAST ENTRY MAY EXCEED THE CEILING WHILE IT IS THE ACTIVE SESSION, up to
#: :data:`_SINGLE_SESSION_MAX_BYTES`: one huge history that is being used must not
#: re-decode its whole snapshot on every refresh (a 330 MB journal weighs 167 MB
#: under the calibrated estimator). It is still released on the same idle window
#: as any entry over the resting budget, so a quiet process keeps nothing huge.
_PARSED_IN_USE_MAX_BYTES = 96 * 1024 * 1024
#: Hard ceiling for the ONE entry that may stay above the shared in-use budget
#: while it is in use (the active open). Bounds the worst case a single session
#: can retain; anything heavier is dropped at once even while in use.
#: 256 MB mirrors what the old (2.1x under-counting) estimate allowed a single
#: in-use session to occupy while keeping the multi-session ceiling tight.
_SINGLE_SESSION_MAX_BYTES = 256 * 1024 * 1024
#: An entry untouched this long is not in use, and is dropped if over the resting budget.
_PARSED_IDLE_S = 120.0
_PARSED_SIZES: dict[str, int] = {}
_PARSED_USED: dict[str, float] = {}
_PARSED_BYTES = 0
#: The one pending trim, armed only while over the resting budget.
_PARSED_TRIM: threading.Timer | None = None


def _estimate_index_bytes(index: "TranscriptIndex") -> int:
    """Resident memory weight estimate for one ``TranscriptIndex``.

    CALIBRATED AGAINST THE REAL OBJECT GRAPH. The byte budgets below are what
    bound the serve heap's tracked-object count (a cached ``MessageDoc``, its
    strings, a ``CondensedSegmentSummary`` and its ``ActionBucket``s each cost
    GC work), so this has to track what Python actually retains. On a real
    80 MB session (13,777 messages, 43,800 rows, 16 runs / 3,116 collapsed
    segments / 6,857 action buckets) the estimate was 15.6 MB for 32.6 MB of
    retained objects — 2.1x under — because the condensed summaries and
    buckets were charged 512 B per RUN and message text was charged per
    codepoint. The budgets therefore admitted twice the sessions they named.

    Every term is measured on that fixture:
    * messages: ``MessageDoc`` slots object 88 + ts/seq numbers 52 + list slot 8,
      plus id/role/text via ``getsizeof`` (PEP-393 stores 1/2/4 bytes per
      codepoint by string kind; ``len()`` under-counts non-ASCII text 2-4x);
    * ``journal_rows``: dict slot (~44 B) + int value (28 B) + the shared
      entry-id string (``getsizeof``; the RowTable reuses the same objects);
    * ``source_projection_facts``: the packed RowTable itself (offsets/flags/
      classes arrays, ids list, sparse call/result maps — 121 B/row measured);
    * ``condensed_runs``: :func:`condensed_run_bytes` (segments, buckets,
      intents, optional dicts) — previously a flat 512 B per run;
    * runs/checkpoints/views: small, kept at measured per-record cost.

    Cached on the ``_retained_bytes`` field: ``_detached()`` copies it with the
    shallow copy, so the event-loop ``_remember`` after a worker publish reuses
    the worker's computation. A cold ``probe_index`` that parsed from disk still
    pays this once on the loop thread (6.4 ms for the 80 MB fixture, 27 ms for
    a 330 MB one).
    """
    cached = index._retained_bytes
    if cached is not None:
        return cached
    getsizeof = sys.getsizeof
    message_bytes = 0
    for message in index.messages:
        message_bytes += (
            148 + getsizeof(message.id) + getsizeof(message.role) + getsizeof(message.text)
        )
    journal_rows = index.journal_rows
    journal_row_bytes = len(journal_rows) * 72 + sum(getsizeof(key) for key in journal_rows)
    fact_bytes = len(index.source_projection_facts) * 128
    condensed_bytes = sum(condensed_run_bytes(run) for run in index.condensed_runs)
    views = index.source_views
    unshared_ordinals_bytes = 0 if views._ordinals is journal_rows else len(views._ordinals) * 112
    views_overhead = (
        unshared_ordinals_bytes
        + sum(len(items) * 64 + 64 for items in views.preserved_sets.values())
        + len(views.compactions) * 256
        + len(views.prunes) * 128
        + len(views.duplicates) * 64
    )
    total = max(
        1024,
        journal_row_bytes
        + fact_bytes
        + message_bytes
        + len(index.runs) * 768
        + condensed_bytes
        + len(index.checkpoints) * 512
        + views_overhead,
    )
    index._retained_bytes = total
    return total


# Reentrant: the resident helpers below call each other while holding it
# (``fresh_resident`` -> ``_touch_resident``), and the trimmer runs on the same
# lock the worker threads take, so every ``_RESIDENT*`` read/write is consistent.
_PARSED_LOCK = threading.RLock()


def _frame(payload: dict[str, Any]) -> bytes:
    """One delta record: ``<len> <crc32>\\n<body>\\n`` (body is compact JSON)."""
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return b"%d %08x\n" % (len(body), zlib.crc32(body)) + body + b"\n"


def _frames(data: bytes, count: int) -> list[dict[str, Any]]:
    """Decode exactly ``count`` committed frames from ``data``; raise on damage.

    ``data`` is already cut to the head's committed length, so anything this
    rejects is inside the committed range: corruption, not a torn append.
    """
    out: list[dict[str, Any]] = []
    position = 0
    for _ in range(count):
        newline = data.index(b"\n", position)
        size_text, crc_text = data[position:newline].split(b" ")
        size = int(size_text)
        body = data[newline + 1 : newline + 1 + size]
        if len(body) != size or zlib.crc32(body) != int(crc_text, 16):
            raise ValueError("delta frame failed its check")
        if data[newline + 1 + size : newline + 2 + size] != b"\n":
            raise ValueError("delta frame is not terminated")
        loaded = json.loads(body)
        if not isinstance(loaded, dict):
            raise ValueError("delta frame is not an object")
        out.append(loaded)
        position = newline + 2 + size
    if position != len(data):
        raise ValueError("committed delta length does not end on a frame")
    return out


def _store_paths(directory: Path, session_id: str, store: dict[str, Any]) -> tuple[Path, Path]:
    snapshot, delta = store["snapshot"], store["delta"]
    if not (_STORE_ID.fullmatch(str(snapshot)) and _STORE_ID.fullmatch(str(delta))):
        raise ValueError("unsafe store identity")
    encoding = store.get("encoding")
    if encoding == "zstd":
        snap_name = f"{session_id}.snap.{snapshot}.snapshot.zst"
    elif encoding == "gzip":
        snap_name = f"{session_id}.snap.{snapshot}.snapshot.gz"
    else:
        snap_name = f"{session_id}.snap.{snapshot}.snapshot"
    return (
        directory / snap_name,
        directory / f"{session_id}.delta.{delta}.log",
    )


def _apply_frame(document: dict[str, Any], frame: dict[str, Any]) -> None:
    """Fold one frame into a whole document (in place)."""
    keep = frame["keep"]
    rows_keep = int(keep["rows"])
    rows, ranges = document["journal_rows"], document["journal_ranges"]
    # The ids at or past the cut are exactly the ids of the facts past the cut:
    # the facts table has one entry per ordinal and ``journal_rows`` names each
    # id's LAST ordinal (``valid_source_projection_facts`` pins ``last == rows``).
    # Walking that suffix keeps a cold read O(frames x suffix), not O(frames x
    # history) — 512 frames over 97k rows would otherwise be ~50M dict probes.
    facts = document["source_projection_facts"]
    if not 0 <= rows_keep <= len(facts):
        raise ValueError("frame keeps more rows than its base holds")
    for fact in facts[rows_keep:]:
        id_ = fact.get("id")
        if id_ and rows.get(id_, -1) >= rows_keep:
            del rows[id_]
            ranges.pop(id_, None)
    for section in _LIST_SECTIONS:
        current = document[section]
        cut = int(keep[section])
        if not 0 <= cut <= len(current):
            raise ValueError("frame keeps more than its base holds")
        del current[cut:]
        current.extend(frame["tail"][section])
    rows.update(frame["tail"]["journal_rows"])
    ranges.update(frame["tail"]["journal_ranges"])


def _assemble(directory: Path, session_id: str, head: dict[str, Any]) -> dict[str, Any] | None:
    """Snapshot + committed delta prefix + head fields -> the whole document.

    Accepts zstd-1 (``.snapshot.zst``), gzip-1 (``.snapshot.gz``), legacy
    zlib-1 / plain JSON (``.snapshot``), and compact (``journal_rows`` derived
    from ``source_projection_facts``) snapshots.
    """
    store = head["store"]
    snapshot_path, delta_path = _store_paths(directory, session_id, store)
    raw_bytes = snapshot_path.read_bytes()
    encoding = store.get("encoding")
    pieces: Iterable[bytes]
    if encoding == "zstd":
        if _zstd_decoder is None:
            raise ValueError("zstd decoder unavailable for snapshot")
        pieces = batched_json.decompress(raw_bytes, _zstd_decoder)
    elif encoding == "gzip":
        try:
            pieces = (gzip.decompress(raw_bytes),)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError("corrupt gzip snapshot") from exc
    elif encoding == "zlib":
        try:
            pieces = (zlib.decompress(raw_bytes),)
        except zlib.error as exc:
            raise ValueError("corrupt zlib snapshot") from exc
    elif encoding in (None, "", "plain", "json"):
        pieces = (raw_bytes,)
    else:
        raise ValueError(f"unsupported snapshot encoding: {encoding!r}")
    try:
        document = batched_json.decode(pieces)
    except Exception as exc:  # noqa: BLE001 — zstd.ZstdError differs by backend
        raise ValueError("corrupt snapshot") from exc
    # No version gate here: ``_read_raw`` is version-agnostic by contract (naming
    # survives a bump), and the head's fields — version included — overwrite the
    # snapshot's below, so ``_index_from_raw`` judges the HEAD's version.
    if not isinstance(document, dict):
        return None
    if store.get("compact") == 1 and "journal_rows" not in document:
        facts = document.get("source_projection_facts")
        if not isinstance(facts, list):
            raise ValueError("compact snapshot missing source_projection_facts")
        rebuilt_rows: dict[str, int] = {}
        for fact in facts:
            if not isinstance(fact, dict):
                raise ValueError("invalid fact in compact snapshot")
            fid = fact.get("id")
            fseq = fact.get("seq")
            if isinstance(fid, str) and fid and type(fseq) is int and fseq >= 0:
                rebuilt_rows[fid] = fseq
        document["journal_rows"] = rebuilt_rows
    frames, length = int(store["frames"]), int(store["length"])
    if frames:
        with delta_path.open("rb") as handle:
            data = handle.read(length)
        if len(data) != length:
            raise ValueError("delta is shorter than its committed length")
        for frame in _frames(data, frames):
            _apply_frame(document, frame)
    # The head's own fields are the publication's truth; the snapshot's copies
    # describe the compaction it was cut at.
    for key, value in head.items():
        if key != "store":
            document[key] = value
    document["store"] = store
    return document


def _head(index: "TranscriptIndex", store: dict[str, Any]) -> dict[str, Any]:
    """The small commit-point document: base's resume head, THEN ``store``.

    ``store`` sits immediately after the four resume-head keys so the bounded
    head reader can price a refresh's hydration (snapshot + committed delta) from
    the same 4 KiB it already reads, with no extra ``stat`` on the event loop.
    """
    return {
        "version": TRANSCRIPT_INDEX_VERSION,
        "sig": index.sig,
        "scan": index.scan.to_payload(),
        "journal_generation": index.journal_generation,
        "store": store,
        "coverage": index.coverage,
        "naming": index.naming,
        "tail_facts": index.tail_facts,
    }


def _common_prefix(old: list[Any], new: list[Any]) -> int:
    """How many leading entries ``new`` shares with ``old``.

    Identity first: an incremental refresh carries the kept prefix as the SAME
    objects, so the comparison is a pointer check for all of it; equality is the
    fallback that keeps a re-parsed base (fresh objects) honest.
    """
    if isinstance(old, FactTable) and isinstance(new, FactTable):
        # Packed columns compare in C; building a dict per row to compare them
        # would put the old per-row cost back on every append.
        return old.rows.common_fact_prefix(new.rows)
    limit = min(len(old), len(new))
    position = 0
    while position < limit and (old[position] is new[position] or old[position] == new[position]):
        position += 1
    return position


def _encode(section: str, items: list[Any]) -> list[Any]:
    if section == "source_projection_facts":
        return items
    return [item.to_payload() for item in items]


def _delta_frame(base: "TranscriptIndex", index: "TranscriptIndex") -> dict[str, Any]:
    """The suffix ``index`` adds over ``base``, as one frame (O(suffix))."""
    keep: dict[str, int] = {}
    tail: dict[str, Any] = {}
    hint_cuts: dict[str, int] | None = None
    if (
        index._incremental_base is not None
        and base.publication_identity is not None
        and index._incremental_base[0] == base.publication_identity
    ):
        hint_cuts = index._incremental_base[1]
    for section in _LIST_SECTIONS:
        old, new = getattr(base, section), getattr(index, section)
        if hint_cuts is not None and section in hint_cuts:
            candidate_cut = hint_cuts[section]
            if (
                0 <= candidate_cut <= len(old)
                and candidate_cut <= len(new)
                and (
                    candidate_cut == 0
                    or (old[0] is new[0] and old[candidate_cut - 1] is new[candidate_cut - 1])
                )
            ):
                # Advance past any identical tail items starting from candidate_cut.
                limit = min(len(old), len(new))
                cut = candidate_cut
                while cut < limit and (old[cut] is new[cut] or old[cut] == new[cut]):
                    cut += 1
            else:
                cut = _common_prefix(old, new)
        else:
            cut = _common_prefix(old, new)
        keep[section] = cut
        tail[section] = _encode(section, new[cut:])
    # Rows: every kept id keeps its ordinal (append preserves the prefix), so the
    # frame's cut is the first ordinal the two disagree on, found from the facts
    # table that carries one entry per ordinal. Slice source_projection_facts
    # instead of scanning all journal_rows items (O(suffix), not O(191k)).
    rows_keep = keep["source_projection_facts"]
    keep["rows"] = rows_keep
    facts = index.source_projection_facts
    j_rows = index.journal_rows
    if index._origins_complete and len(facts) == index.scan.rows and rows_keep <= len(facts):
        tail_rows: dict[str, int] = {}
        for fact in facts[rows_keep:]:
            row_id = fact.get("id")
            if row_id:
                seq = j_rows.get(row_id, -1)
                if seq >= rows_keep:
                    tail_rows[row_id] = seq
        tail["journal_rows"] = tail_rows
    else:
        tail["journal_rows"] = {i: s for i, s in j_rows.items() if s >= rows_keep}
    tail["journal_ranges"] = {i: index.journal_ranges[i] for i in tail["journal_rows"]}
    return {"keep": keep, "tail": tail}


def _frame_is_exact(
    base: "TranscriptIndex", index: "TranscriptIndex", frame: dict[str, Any]
) -> bool:
    """Would applying ``frame`` to ``base`` reproduce ``index``'s row maps?

    The list sections are exact by construction (prefix + tail). The two id maps
    are rebuilt by ordinal, which is right only when the ids kept below the cut
    keep their ordinal and span — true for every append, and CHECKED so a
    refresh shape this module does not produce falls back to a whole write.

    O(SUFFIX), not O(history) (QA Q3: walking all 97k rows cost ~56 ms per
    append). The checks, and why they suffice:

    * both views are ``origins_complete`` (``__post_init__`` already proved
      ``journal_rows`` == last-ordinal-per-id of the facts table), and the facts
      prefix up to the cut is shared, so the kept ids and their ordinals are a
      function of that identical prefix — equal by construction;
    * spans: the same journal inode and lineage (``journal_generation``, checked
      by the caller) means kept rows were read from the same bytes;
    * ``_apply_frame`` deletes every id whose base ordinal is past the cut
      ("dropped") and re-adds the tail. So the result is right exactly when each
      dropped id either REAPPEARS at or past the cut in ``index`` (it is then in
      the tail) or is gone from ``index`` altogether; a dropped id whose
      surviving occurrence lies below the cut would be lost. That is checked
      per id — not as a count, which two errors can balance (review round 2,
      R2-m1: ``[a@0,b@1,a@2]`` -> ``[a@0,b@1,c@2,b@3]`` counted equal while
      dropping ``a``). Kept ids are right by the shared
      prefix because tail ids always override them. Cost: O(suffix + dropped).
    """
    rows_keep = frame["keep"]["rows"]
    if not (base._origins_complete and index._origins_complete):
        return False
    if base.sig.get("inode") != index.sig.get("inode"):
        return False
    dropped = {
        fact["id"]
        for fact in base.source_projection_facts[rows_keep:]
        if fact["id"] and base.journal_rows.get(fact["id"], -1) >= rows_keep
    }
    # Absent from ``index`` is also right (the delete stands); only a survivor
    # BELOW the cut — which the delete would lose — refuses the frame.
    return all(index.journal_rows.get(id_, rows_keep) >= rows_keep for id_ in dropped)


def _write_durable(path: Path, data: bytes) -> None:
    """Whole-file write through the descriptor that wrote it (base's fsync rule)."""
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _retire(directory: Path, session_id: str, keep: dict[str, Any] | None) -> None:
    """Drop this session's store files the live head no longer names.

    Only files of the fixed ``<sid>.snap.<hex>.snapshot`` / ``<sid>.delta.<hex>.log``
    shape are considered, so nothing else in the cache directory is touched; a
    reader that already opened a retired file holds its descriptor and keeps
    reading, and one that resolved a head and finds its file gone retries.
    """
    names = set()
    if keep is not None:
        snapshot_path, delta_path = _store_paths(directory, session_id, keep)
        names = {snapshot_path.name, delta_path.name}
    try:
        entries = list(directory.glob(f"{session_id}.*"))
    except OSError:
        return
    for entry in entries:
        staged = _STAGED_FILE.fullmatch(entry.name)
        if staged is not None:
            if staged.group(1) == session_id and _staged_is_orphan(entry, int(staged.group(2))):
                try:
                    entry.unlink()
                except OSError:
                    pass
            continue
        match = _STORE_FILE.fullmatch(entry.name)
        if match is None or match.group(1) != session_id or entry.name in names:
            continue
        try:
            entry.unlink()
        except OSError:
            continue


def _staged_is_orphan(entry: Path, pid: int) -> bool:
    """A staged snapshot nobody can still be writing.

    Called under the session's publish lock. OUR OWN PID'S temp is always ours to
    drop: ``_publish_lock`` takes the in-process ``_PUBLISH_THREADS`` lock as well
    as the cross-process flock, so no other thread of this process can be
    mid-write on this session's snapshot while we hold it — the write that made
    the temp has returned (and its ``finally`` failed to unlink it). A dead pid's
    temp is an orphan. A live foreign pid's is one only past the grace period,
    because pids are reused and a crashed writer's number may now name another
    process.

    LIVENESS GOES THROUGH ``procstate.pid_liveness``, NEVER ``os.kill(pid, 0)``
    (review round 2, R2-M2): on Windows CPython's ``os.kill`` with signal 0 calls
    ``TerminateProcess``, and the pid here is by construction a stale one that may
    now name an unrelated process. Only a proven ``False`` is "dead"; ``None``
    (unprovable) is treated as alive and falls through to the grace period.
    """
    from local_operator.procstate import pid_liveness

    if pid == os.getpid():
        return True
    if pid_liveness(pid) is False:
        return True
    try:
        return time.time() - entry.stat().st_mtime > _STAGED_GRACE_S
    except OSError:
        return False


def _publish_store(
    directory: Path, session_id: str, path: Path, index: "TranscriptIndex"
) -> tuple[dict[str, Any], dict[str, Any] | None, bool, bool]:
    """Stage ``index`` (CALLER HOLDS THE PUBLISH LOCK): ``(head, store, moved, created)``.

    Writes whatever the commit needs BESIDE the head — a delta frame, a hard link
    or a new snapshot — durably, and returns the document the caller then
    publishes with the head replace (the one commit point). ``moved`` says the
    store changed identity, so superseded files are reclaimable after the commit;
    ``created`` says a new directory entry (link, snapshot or delta) now exists
    that the head is about to name, so the directory must be synced first.

    The delta path runs when the disk publication is the one this process last
    parsed or wrote (memo identity) and ``index`` extends it. Anything else is
    one whole write: a classic document for a small index (base's layout), the
    hard-linked migration of a classic document that IS the base, or a fresh
    snapshot (a rebuild, a cold process, or a compaction).
    """
    store, base = _store_state(path)
    frame: dict[str, Any] | None = None
    if base is not None and base.journal_generation == index.journal_generation:
        candidate = _delta_frame(base, index)
        if _frame_is_exact(base, index, candidate):
            frame = candidate
    if frame is not None and store is not None and base is not None:
        snapshot_bytes = int(store.get("snapshot_bytes") or 0)
        length, frames = int(store["length"]), int(store["frames"])
        if _frame_is_empty(base, frame):
            # Nothing past the base changed (a naming patch, a re-publication):
            # the head alone carries naming/coverage, so no frame is appended.
            return _head(index, store), store, False, False
        _snapshot_path, delta_path = _store_paths(directory, session_id, store)
        delta_present = delta_path.exists()
        if (
            # A delta the head says holds committed bytes but which is GONE was
            # removed behind our back; appending to a fresh file would pad the
            # committed range with zeros (review R5). Re-snapshot instead.
            (delta_present or length == 0)
            and snapshot_bytes
            and length <= snapshot_bytes * _DELTA_COMPACT_FRACTION
            and frames < _DELTA_COMPACT_FRAMES
        ):
            record = _frame(frame)
            # Truncate to the COMMITTED length first: bytes past it are a torn
            # append from a writer that died before its head landed. No head
            # names them, and they must not end up between two committed frames.
            with delta_path.open("r+b" if delta_present else "wb") as handle:
                handle.truncate(length)
                handle.seek(length)
                handle.write(record)
                handle.flush()
                os.fsync(handle.fileno())
            new_store = dict(store, frames=frames + 1, length=length + len(record))
            return _head(index, new_store), new_store, False, not delta_present
    if frame is not None and store is None:
        # MIGRATION: the classic document on disk is exactly ``base`` (memo
        # identity, checked under this lock). Link it as the snapshot instead of
        # re-serialising it, and publish the suffix as the first frame — an
        # existing v8 cache moves to the store without any whole rewrite.
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        if size >= _STORE_MIN_BYTES:
            new_store = _new_store(size)
            snapshot_path, delta_path = _store_paths(directory, session_id, new_store)
            try:
                os.link(path, snapshot_path)
            except OSError:
                pass  # no hard links here: fall through to one whole write
            else:
                record = _frame(frame)
                _write_durable(delta_path, record)
                new_store.update(frames=1, length=len(record))
                return _head(index, new_store), new_store, True, True
    compact = index._origins_complete
    snapshot_doc = _document_parts(index)
    if compact:
        # Omit journal_rows when provably derivable from source_projection_facts.
        snapshot_doc.pop("journal_rows", None)
    # Encoded and compressed piece by piece: one ``json.dumps`` of a long session
    # held the GIL for its whole length and held the text twice.
    if _zstd is not None:
        compressor: Any = _zstd.ZstdCompressor(level=1)
        encoding = "zstd"
    else:
        compressor = zlib.compressobj(1)
        encoding = "zlib"
    size, packed = 0, []
    for piece in batched_json.encode(snapshot_doc, _BATCHED_SECTIONS):
        size += len(piece)
        packed.append(compressor.compress(piece))
    if size < _STORE_MIN_BYTES:
        return _document(index), None, store is not None, False
    packed.append(compressor.flush())
    # Keep snapshot_bytes as the uncompressed JSON byte count so paint-hold
    # hydration pricing and delta-compaction fraction stay honest.
    new_store = _new_store(size, encoding=encoding, compact=1 if compact else 0)
    snapshot_path, _delta_path = _store_paths(directory, session_id, new_store)
    staged = snapshot_path.with_name(f"{snapshot_path.name}.{os.getpid()}.tmp")
    try:
        _write_durable(staged, b"".join(packed))
        staged.replace(snapshot_path)
    finally:
        staged.unlink(missing_ok=True)
    return _head(index, new_store), new_store, True, True


def _new_store(
    snapshot_bytes: int, *, encoding: str | None = None, compact: int = 0
) -> dict[str, Any]:
    """A fresh store pointer; ``snapshot_bytes`` prices hydration from the head."""
    store: dict[str, Any] = {
        "snapshot": uuid4().hex,
        "delta": uuid4().hex,
        "snapshot_bytes": snapshot_bytes,
        "frames": 0,
        "length": 0,
    }
    if encoding is not None:
        store["encoding"] = encoding
    if compact:
        store["compact"] = compact
    return store


def _frame_is_empty(base: "TranscriptIndex", frame: dict[str, Any]) -> bool:
    """True when the frame neither cuts nor adds anything over ``base``."""
    keep, tail = frame["keep"], frame["tail"]
    return all(keep[s] == len(getattr(base, s)) for s in _LIST_SECTIONS) and not any(
        tail[key] for key in (*_LIST_SECTIONS, "journal_rows", "journal_ranges")
    )


def _store_state(path: Path) -> tuple[dict[str, Any] | None, "TranscriptIndex | None"]:
    """``(store, base)`` of the publication on disk now, from the parse memo.

    ``base`` is ``None`` unless the head's current identity is the one this
    process last parsed or wrote; that identity check, under the publish lock,
    is what lets a frame be computed against ``base`` without decoding the
    document — and it is the whole-file receipt the memo shares with
    ``_previous_if_current``/``expected_publication``.
    """
    try:
        st = path.stat()
    except OSError:
        return None, None
    with _PARSED_LOCK:
        memo = _PARSED.get(str(path))
    if memo is None or memo[0] != (st.st_ino, st.st_size, st.st_mtime_ns):
        return None, None
    return memo[2], memo[1]


def _hydration_bytes(head_bytes: int, store: Any) -> int:
    """What a cold read of this publication decodes: head + snapshot + delta."""
    if not isinstance(store, dict):
        return head_bytes
    try:
        return head_bytes + int(store.get("snapshot_bytes") or 0) + int(store.get("length") or 0)
    except (TypeError, ValueError):
        return head_bytes


def _read_indexed(
    config_dir: str | Path, session_id: str, *, remember: bool = False
) -> tuple[dict[str, Any] | None, "TranscriptIndex | None"]:
    """``(raw, index)`` for the publication on disk, reusing this process's parse.

    THE PARSE MEMO. ``refresh_index``, ``probe_index`` and ``read_index`` each
    decoded the whole document, three times per append refresh (0.22 s each on
    the 62.9 MB index, plus 0.32 s of typing). The memo keys the typed view by
    the head's ``(ino, size, mtime_ns)``: every publication replaces the head,
    so a hit means exactly "the bytes this process last parsed or wrote".

    ``raw`` on a hit carries only the SMALL fields (resume head, coverage,
    naming, store) plus the receipt. Every caller of this pairing reads exactly
    those from it (``preserved_naming``, ``patch_naming``'s receipt); a consumer
    that needs the bulk sections calls ``_read_raw`` itself.

    ``remember`` IS ONLY FOR THE PATHS THAT PUBLISH. A cold parse is memoised
    only by ``refresh_index`` (its next step is the write that needs ``base``)
    and by ``write_index`` itself after a commit. Read-only callers —
    ``probe_index`` (boot prewarm probes up to 32 journals), ``read_index``,
    ``patch_naming``'s look — still HIT the memo but never fill it: retaining
    their parse kept a whole typed index alive per probed session (review R1:
    379 MB vs 130 MB RSS after one probe of the 62.9 MB fixture).
    """
    path = index_path(config_dir, session_id)
    try:
        st = path.stat()
    except OSError:
        return None, None
    identity = (st.st_ino, st.st_size, st.st_mtime_ns)
    with _PARSED_LOCK:
        memo = _PARSED.get(str(path))
        if memo is not None and memo[0] == identity:
            _touch_parsed_locked(str(path))
    if memo is not None and memo[0] == identity:
        raw = {**memo[3], "_publication_identity": identity}
        # The same version gate ``_index_from_raw`` applies: a memo made under
        # another build's constant is that build's document, naming and all.
        if raw.get("version") != TRANSCRIPT_INDEX_VERSION:
            return raw, None
        return raw, _detached(memo[1], identity)
    if memo is not None:
        caught_up = _catch_up(path, memo)
        if caught_up is not None:
            # Always kept, even for a read-only caller: it replaces this path's own
            # entry and shares almost every object with it, so nothing extra stays.
            index, small = caught_up
            receipt = small["_publication_identity"]
            _remember_parse(path, receipt, index, small)
            return small, _detached(index, receipt)
    supplied = _PREVIOUS_INDEX.get()
    if (
        supplied is not None
        and supplied.publication_identity == identity
        and supplied.version == TRANSCRIPT_INDEX_VERSION
    ):
        # Reuse the stale index probe_index() already decoded instead of reading
        # and JSON-parsing a 125 MB .snapshot a second time. Read only the small
        # head file (when using store layout) to preserve the store pointer.
        head_raw = _read_head_only(path)
        if head_raw is not None:
            head_raw["_publication_identity"] = identity
            if remember:
                _remember_parse(path, identity, supplied, head_raw)
            return head_raw, _detached(supplied, identity)
    raw = _read_raw(config_dir, session_id)
    index = _index_from_raw(raw)
    if remember and raw is not None and index is not None:
        receipt = raw.get("_publication_identity")
        if isinstance(receipt, tuple) and len(receipt) == 3:
            _remember_parse(path, receipt, index, raw)
    return raw, index


def _catch_up(path: Path, memo: _ParseMemo) -> tuple[TranscriptIndex, dict[str, Any]] | None:
    """The publication on disk, derived from an older parse plus the frames since it.

    WHY. A live session has two writers: its runtime republishes after every durable
    row, and the desktop server refreshes the same index for the page it shows. Each
    publication replaces the head, so each one invalidated the other process's memo
    and cost it a decode of the WHOLE document: ~1 s of CPU per 90k rows, with
    ``json.loads`` never releasing the GIL. In the server that was the event loop's
    longest pause. The snapshot has not moved, though, and the delta is append-only,
    so the bytes this process has not seen are just the new frames.

    ``None`` is "decode the document", and covers everything but that one case:
    another snapshot or lineage, a shorter delta, damage, or a frame that does not
    apply cleanly. The checks are :func:`_index_from_raw`'s, made on the new part
    only; the part before it passed them when it was parsed.
    """
    _identity, base, store, _small = memo
    if store is None or not base._origins_complete or not base.journal_generation:
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            stamp = os.fstat(handle.fileno())
            if stamp.st_size > 256 * 1024:
                return None  # a whole document, not a head
            head = json.loads(handle.read())
        new_store = head["store"]
        same = ("snapshot", "delta", "snapshot_bytes", "encoding")
        if (
            head["version"] != TRANSCRIPT_INDEX_VERSION
            or head["journal_generation"] != base.journal_generation
            or any(new_store.get(key) != store.get(key) for key in same)
            or new_store["length"] < store["length"]
            or new_store["frames"] < store["frames"]
        ):
            return None
        data = b""
        if new_store["length"] > store["length"]:
            with _store_paths(path.parent, path.stem, store)[1].open("rb") as handle:
                handle.seek(store["length"])
                data = handle.read(new_store["length"] - store["length"])
            if len(data) != new_store["length"] - store["length"]:
                return None
        index = _apply_frames(base, head, _frames(data, new_store["frames"] - store["frames"]))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None
    if index is None:
        return None
    head["_publication_identity"] = (stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)
    return index, head


_FRAME_TYPES: dict[str, Callable[[Any], Any]] = {
    "checkpoints": Checkpoint.from_payload,
    "messages": MessageDoc.from_payload,
    "runs": RunRecord.from_payload,
    "condensed_runs": CondensedRunSummary.from_payload,
    "source_projection_facts": lambda fact: fact,
}


def _apply_frames(
    base: TranscriptIndex, head: dict[str, Any], frames: list[dict[str, Any]]
) -> TranscriptIndex | None:
    """``base`` with ``frames`` and the head's fields applied; ``base`` is untouched."""
    scan = ScanState.from_payload(head["scan"])
    size = head["sig"]["size"]
    if scan is None or type(size) is not int or not isinstance(head["coverage"], dict):
        return None
    tail_facts = _valid_tail_facts(head["tail_facts"], size)
    if tail_facts is None:
        return None
    # Fold the frames into ONE cut and suffix per section, so a long gap between
    # reads copies the history once rather than once per frame.
    lists: dict[str, list[Any]] = {}
    facts_cut = 0
    facts_tail: list[Any] = []
    base_rows = base._row_table
    for section, typed in _FRAME_TYPES.items():
        old = getattr(base, section)
        cut, tail = len(old), []
        for frame in frames:
            keep = int(frame["keep"][section])
            if not 0 <= keep <= cut + len(tail):
                return None
            tail = tail[: max(0, keep - cut)] + frame["tail"][section]
            cut = min(cut, keep)
        items = [typed(item) for item in tail]
        if any(item is None for item in items):
            return None
        if section == "source_projection_facts":
            # Keep only the rewritten suffix as dicts: the kept prefix is seeded
            # from the packed table, never rebuilt dict by dict.
            facts_cut, facts_tail = cut, items
            continue
        lists[section] = old[:cut] + items
    # The two id maps follow from the facts and the frames' spans: an id's row is its
    # LAST ordinal. Any id a frame dropped must come back in the suffix, because its
    # row would otherwise be an earlier one that no frame names.
    rows = dict(base.journal_rows)
    for fid in base_rows.ids[facts_cut:]:
        if fid and rows.get(fid, -1) >= facts_cut:
            del rows[fid]
            if fid in base.source_views.duplicates:
                return None
    new_rows = {fact["id"]: fact["seq"] for fact in facts_tail if fact["id"]}
    spans: dict[str, Any] = {}
    for frame in frames:
        spans.update(frame["tail"]["journal_ranges"])
    if not valid_source_projection_facts(facts_tail, scan, new_rows, first_seq=facts_cut):
        return None
    for id_, seq in new_rows.items():
        if not _valid_byte_range(spans[id_], size):
            return None
        rows[id_] = seq
    builder = base_rows.builder(facts_cut)
    for fact in facts_tail:
        seq = len(builder)
        fid = fact.get("id")
        span = spans.get(fid) if fid and new_rows.get(fid) == seq else None
        builder.append(fact, span[0] if span else None, span[1] if span else None)
    table = builder.build()
    fact_view = FactTable(table)
    views = _views_after_append(base, table, facts_cut)
    naming = head.get("naming")
    return TranscriptIndex(
        checkpoints=lists["checkpoints"],
        messages=lists["messages"],
        runs=lists["runs"],
        condensed_runs=lists["condensed_runs"],
        sig=head["sig"],
        coverage=head["coverage"],
        naming=naming if isinstance(naming, dict) else {},
        scan=scan if scan.rows == table.n else replace(scan, rows=table.n),
        tail_facts=tail_facts,
        journal_generation=base.journal_generation,
        journal_rows=rows,
        journal_ranges=JournalRanges(table, rows),
        source_projection_facts=fact_view,
        _precomputed_views=(fact_view, rows, views) if views is not None else None,
    )


def _read_head_only(path: Path) -> dict[str, Any] | None:
    """Read a small ``<sid>.json`` head without assembling its ``.snapshot``."""
    try:
        st = path.stat()
        if st.st_size > 256 * 1024:
            # Classic whole-document layout: synthesize small raw metadata only
            # when the head fits in memory cheaply; otherwise caller falls back.
            return None
        loaded = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, dict):
        return None
    small = {
        key: loaded[key]
        for key in (*_HEAD_KEYS, "coverage", "naming", "tail_facts", "store")
        if key in loaded
    }
    return small


def _detached(
    index: "TranscriptIndex", identity: tuple[int, int, int] | None = None
) -> "TranscriptIndex":
    """A copy whose fields a caller may REBIND without touching the memo's view.

    Shallow by design — copying the sections would cost what the memo saves.
    Callers rebind (``index.naming = ...``) and never mutate the sections in
    place; the derivation builds new lists for every refresh.
    """
    out = _shallow_copy(index)
    out.naming = dict(index.naming) if isinstance(index.naming, dict) else {}
    if identity is not None:
        # The receipt names the head THIS view was served from, as a fresh parse
        # would; a memo entry made at write time carries the caller's old one.
        out.publication_identity = identity
    return out


def _remember_parse(
    path: Path, identity: tuple[int, int, int], index: "TranscriptIndex", raw: dict[str, Any]
) -> None:
    """Memoise a parsed or just-written publication under its head identity."""
    small = {
        key: raw[key] for key in (*_HEAD_KEYS, "coverage", "naming", "tail_facts") if key in raw
    }
    store = raw.get("store") if isinstance(raw.get("store"), dict) else None
    if store is not None:
        small["store"] = store
    global _PARSED_BYTES
    path_key = str(path)
    est_bytes = _estimate_index_bytes(index)
    with _PARSED_LOCK:
        _drop_parsed_locked(path_key)
        _PARSED[path_key] = (identity, _detached(index, identity), store, small)
        _PARSED_SIZES[path_key] = est_bytes
        _PARSED_BYTES += est_bytes
        _touch_parsed_locked(path_key)
        _trim_parsed_locked()


def _touch_parsed_locked(path_key: str) -> None:
    """Mark one entry as in use now. Call with ``_PARSED_LOCK`` held."""
    if path_key in _PARSED:
        _PARSED.move_to_end(path_key)
        _PARSED_USED[path_key] = time.monotonic()


def _drop_parsed_locked(path_key: str) -> None:
    """Forget one entry and its weight. Call with ``_PARSED_LOCK`` held."""
    global _PARSED_BYTES
    _PARSED.pop(path_key, None)
    _PARSED_USED.pop(path_key, None)
    _PARSED_BYTES = max(0, _PARSED_BYTES - _PARSED_SIZES.pop(path_key, 0))


def _drop_resident_locked(key: tuple[str, str]) -> None:
    """Forget one resident index and its weight. Call with ``_PARSED_LOCK`` held."""
    global _RESIDENT_BYTES
    _RESIDENT.pop(key, None)
    _RESIDENT_STAMP.pop(key, None)
    _RESIDENT_USED.pop(key, None)
    _RESIDENT_BYTES = max(0, _RESIDENT_BYTES - _RESIDENT_SIZES.pop(key, 0))


def _cheapest_parsed_locked() -> str:
    """The cheapest-to-rebuild memo entry, oldest among equals. Lock held.

    Cost-aware eviction: an entry's rebuild cost scales with its estimated
    bytes, so when the count cap or the resting budget forces an eviction the
    smallest entry goes first. Iterating the recency-ordered map with a strict
    ``<`` keeps the least-recently-used entry among equal sizes.
    """
    best = ""
    best_size = -1
    for key in _PARSED:
        size = _PARSED_SIZES.get(key, 0)
        if best_size < 0 or size < best_size:
            best, best_size = key, size
    return best


def _trim_parsed_locked() -> None:
    """Evict down to the budgets: oldest over the ceiling, cheapest otherwise.

    THE SHARED CEILING BINDS EVERY ENTRY EXCEPT ONE ACTIVE SESSION. Over the
    ceiling (``_PARSED_IN_USE_MAX_BYTES``) the least-recently-used entry goes at
    once, even while in use; when it is the ONLY entry it may stay while it is
    in use if its calibrated weight is within ``_SINGLE_SESSION_MAX_BYTES``
    (the active open must not re-decode its whole snapshot on every refresh),
    and it is released on the idle window like any entry over the resting
    budget. An entry over the hard single-session cap goes immediately.
    Under the ceiling but over the count cap or the resting budget the CHEAPEST
    entry goes first: one 80 MB parse that took ~10 s to hydrate is not dropped
    because a handful of small sessions were refreshed beside it. Over the
    resting budget an entry stays only while it is in use and is released after
    the idle window.

    Over the resting budget with nothing to release yet, a single timer is armed
    for the earliest idle deadline: nothing may refresh again afterwards, so the
    release cannot wait for one.
    """
    global _PARSED_TRIM
    now = time.monotonic()
    waits: list[float] = []
    while _PARSED:
        if _PARSED_BYTES > _PARSED_IN_USE_MAX_BYTES and (
            len(_PARSED) > 1
            or _PARSED_SIZES.get(next(iter(_PARSED)), 0) > _SINGLE_SESSION_MAX_BYTES
        ):
            _drop_parsed_locked(next(iter(_PARSED)))
            continue
        if len(_PARSED) > _PARSED_SESSIONS:
            _drop_parsed_locked(_cheapest_parsed_locked())
            continue
        if _PARSED_BYTES <= _PARSED_MAX_BYTES:
            break
        # Over the resting budget: release idle entries, cheapest first, so the
        # expensive parse is kept while cheap idle ones go. While every entry is
        # still in use, arm for the earliest idle deadline and keep them.
        victim = ""
        victim_size = -1
        earliest: float | None = None
        for key in _PARSED:
            idle = now - _PARSED_USED.get(key, 0.0)
            if idle >= _PARSED_IDLE_S:
                size = _PARSED_SIZES.get(key, 0)
                if victim_size < 0 or size < victim_size:
                    victim, victim_size = key, size
            else:
                remaining = _PARSED_IDLE_S - idle
                if earliest is None or remaining < earliest:
                    earliest = remaining
        if victim:
            _drop_parsed_locked(victim)
            continue
        if earliest is not None:
            waits.append(earliest)
        break
    while _RESIDENT:
        key = next(iter(_RESIDENT))
        if len(_RESIDENT) > _RESIDENT_SESSIONS or (
            _RESIDENT_BYTES > _RESIDENT_IN_USE_MAX_BYTES
            and (len(_RESIDENT) > 1 or _RESIDENT_SIZES.get(key, 0) > _SINGLE_SESSION_MAX_BYTES)
        ):
            _drop_resident_locked(key)
            continue
        if _RESIDENT_BYTES <= _RESIDENT_MAX_BYTES:
            break
        idle = now - _RESIDENT_USED.get(key, 0.0)
        if idle >= _RESIDENT_IDLE_S:
            _drop_resident_locked(key)
            continue
        waits.append(_RESIDENT_IDLE_S - idle)
        break
    if waits and _PARSED_TRIM is None:
        _PARSED_TRIM = threading.Timer(max(0.0, min(waits)), _trim_parsed_when_idle)
        _PARSED_TRIM.name = "transcript-index-trim"
        _PARSED_TRIM.daemon = True
        _PARSED_TRIM.start()


def _trim_parsed_when_idle() -> None:
    global _PARSED_TRIM
    with _PARSED_LOCK:
        _PARSED_TRIM = None
        _trim_parsed_locked()


@contextmanager
def _publish_lock(path: Path) -> Iterator[None]:
    """Serialize one session's writers on every platform; readers never lock.

    ``fcntl`` DOES NOT EXIST ON WINDOWS, and this runs inside
    ``refresh_index``/``patch_naming``: an unconditional import made the whole
    cache raise there and left ``checkpoints_view`` at ``error``. Use the POSIX
    advisory lock where it exists, ``msvcrt.locking`` where it does not, and an
    in-process lock either way — so a platform with neither still serialises the
    writers this process has, and the same thread can never deadlock itself.
    Atomic replace is what protects READERS, so they take no lock at all.
    """
    with _PUBLISH_THREADS.setdefault(str(path), threading.Lock()):
        handle = None
        try:
            try:
                import fcntl as _fcntl
            except ImportError:  # pragma: no cover - Windows only
                _fcntl = None  # type: ignore[assignment]
            if _fcntl is not None:
                handle = path.open("a")
                _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX)
            else:
                try:
                    import msvcrt as _msvcrt
                except ImportError:  # pragma: no cover - exotic platforms
                    _msvcrt = None  # type: ignore[assignment]
                # ``getattr`` because this module is only importable on Windows:
                # a POSIX type-checker sees a stub without these members, and the
                # lock's absence there is exactly the branch we are NOT in.
                locking = getattr(_msvcrt, "locking", None) if _msvcrt else None
                if _msvcrt is not None and locking is not None:
                    handle = path.open("a")
                    handle.seek(0)
                    locking(handle.fileno(), getattr(_msvcrt, "LK_LOCK", 1), 1)
            yield
        finally:
            if handle is not None:
                handle.close()


def _read_model() -> Any:
    """The read-model module, imported lazily (it imports this one)."""
    from local_operator.session import index_read_model

    return index_read_model


#: ``write_index``'s ``expected_publication`` for a refresh that found NO cache
#: head: the file must still be absent when the delayed writer publishes.
_EXPECT_NO_PUBLICATION = ("absent",)


def write_index(
    config_dir: str | Path,
    session_id: str,
    index: TranscriptIndex,
    *,
    expected_publication: tuple[int, int, int] | tuple[str] | None = None,
    previous: tuple[tuple[int, int, int], dict[str, Any]] | None = None,
) -> bool:
    """Persist the index atomically (unique temp + replace), best-effort.

    THIS IS BASE'S WRITE PATH, plus one small locked step. The canonical document
    is written exactly as it always was; the read-model companion is NOT built
    here. Building it on this path cost a measured ~1.3 s per append refresh, so
    the append's own publication landed after the open it was meant to serve.
    ``index_read_model.schedule_materialize`` now derives the companion from the
    completed index afterwards, off this path.

    The one addition inside the lock is the naming merge and its sidecar: naming
    is mutable metadata a concurrent ``patch_naming`` can overwrite, so the merge
    and the document it lands in must be one atomic step. Readers never take the
    lock — atomic replace is what protects them.

    ``expected_publication`` is compare-and-publish for a delayed writer
    (``_EXPECT_NO_PUBLICATION`` for "the head was absent when I read it"): it
    republishes only when the head is still the document this writer read (and
    the journal still matches the derived signature); otherwise it declines and
    returns ``False`` so a caller can re-read the newer publication instead of
    overwriting it with a pre-pause snapshot. A write FAILURE (unwritable cache)
    is logged and returns ``True``: retrying the scan cannot fix it, and the
    best-effort contract is unchanged.

    ``previous`` is the document the CALLER already parsed, WITH the identity it
    was parsed from (``patch_naming`` reads it to build its merge). Handing it in
    removes a second full JSON decode of an index that is routinely tens of MB —
    the round-3 M3 cost — and it is safe only because the identity is re-checked
    under the lock: if the file moved since that parse, the document is re-read, so
    the merge can never run on a stale view (which is the round-1 R4 defect).

    A FAILURE TO REPLACE IS REPORTED, NEVER SWALLOWED. A previous round fsynced a
    read-only descriptor and then swallowed the ``OSError`` in a trailing
    handler; on Windows that meant the index was rebuilt on every open and never
    written. Durability is taken on the handle that wrote the bytes, and a
    failure that leaves the old document in place is logged at ERROR level.
    """
    from local_operator.session import index_read_model

    path = index_path(config_dir, session_id)
    payload_ok = False
    moved = False
    store: dict[str, Any] | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{uuid4().hex}.tmp")
        try:
            with _publish_lock(path.with_suffix(".publish.lock")):
                if expected_publication is not None:
                    try:
                        current = path.stat()
                        current_identity: tuple[int, int, int] | None = (
                            current.st_ino,
                            current.st_size,
                            current.st_mtime_ns,
                        )
                    except OSError:
                        current_identity = None
                    if expected_publication == _EXPECT_NO_PUBLICATION:
                        if current_identity is not None:
                            return False
                    elif current_identity != expected_publication:
                        return False
                    try:
                        journal_st = _journal_path(config_dir, session_id).stat()
                    except OSError:
                        return False
                    if not _sig_matches(index.sig, journal_st):
                        return False
                else:
                    latest = _previous_if_current(previous, path)
                    if latest is None:
                        # The sidecar is the same naming section for the same
                        # publication and costs a few KB; the document costs a full
                        # decode of the whole index on every write (round-3 M3, and
                        # the reason a one-row append could miss the open budget).
                        sidecar = index_read_model.naming_for_root(config_dir, session_id)
                        latest = (
                            {"naming": sidecar}
                            if sidecar is not None
                            else _read_indexed(config_dir, session_id)[0]
                        )
                    if latest is not None:
                        merged = preserved_naming(latest, {c.id for c in index.checkpoints})
                        live = {c.id for c in index.checkpoints if c.kind == KIND_USER}
                        own = index.naming.get("items") if isinstance(index.naming, dict) else None
                        # UNION with THIS write winning (see round-1 R4): the disk
                        # read is what a concurrent ``patch_naming`` just landed,
                        # this index is what the caller derived. Neither clobbers
                        # the other, and both are filtered to live turns.
                        items = dict(merged.get("items") or {})
                        if (
                            isinstance(own, dict)
                            and index.naming.get("prompt_version") == NAMING_PROMPT_VERSION
                        ):
                            items.update({k: v for k, v in own.items() if k in live})
                        index.naming = {"prompt_version": NAMING_PROMPT_VERSION, "items": items}
                # The sidecar is keyed by the DERIVED token, so it is correct even
                # if the companion lands later; it costs a few KB, not the body.
                try:
                    index_read_model.write_naming(
                        config_dir, session_id, index_read_model.token_for(index), index.naming
                    )
                except (OSError, ValueError):
                    logger.debug("read-model naming unavailable for %s", session_id)
                # Everything BESIDE the head (a delta frame, a migration link or
                # a new snapshot) is made durable first; the head replace below
                # is the one commit point, exactly as base's whole document was.
                head, store, moved, created = _publish_store(path.parent, session_id, path, index)
                if created:
                    # The head is about to NAME a link/snapshot/delta that was
                    # just created. Sync the directory first so a power loss
                    # cannot persist the head's rename without that entry (the
                    # read side copes — a missing file rescans — but that is a
                    # rebuild this ordering avoids). Only paid when an entry is new.
                    index_read_model._fsync_directory(path.parent)
                with tmp.open("w", encoding="utf-8") as handle:
                    handle.write(json.dumps(head, separators=(",", ":")))
                    handle.flush()
                    # fsync the descriptor that WROTE these bytes. A read-only
                    # handle cannot be synced on Windows, and that is exactly the
                    # round-2 Q10 defect.
                    os.fsync(handle.fileno())
                tmp.replace(path)
                payload_ok = True
                try:
                    st = path.stat()
                    _remember_parse(path, (st.st_ino, st.st_size, st.st_mtime_ns), index, head)
                except OSError:
                    pass
                if moved:
                    # INSIDE the lock, unlike the read-model collect below: the
                    # set this keeps is "what the head names NOW", and only the
                    # lock makes that true. Outside it, another process could
                    # commit a newer snapshot between this head and the sweep,
                    # and the sweep would delete the file its head names. A few
                    # unlinks is the whole cost. A reader still holding an older
                    # head re-reads on the missing file (see ``_read_raw``).
                    _retire(path.parent, session_id, store)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError:
        if not payload_ok:
            logger.error(
                "could not write the transcript index for %s; the previous document is "
                "still in place and this read serves it",
                session_id,
                exc_info=True,
            )
        return True
    # Reclaim outside the lock: unlink cost must not sit in the critical section.
    try:
        index_read_model.collect(config_dir, session_id, index_read_model.token_for(index))
    except OSError:
        pass
    return True


def _previous_if_current(
    previous: tuple[tuple[int, int, int], dict[str, Any]] | None, path: Path
) -> dict[str, Any] | None:
    """The caller's parsed document, but only if the file has not moved since.

    One ``stat`` under the lock is what makes reusing a parse sound: the same
    identity means the bytes are the ones the caller read, so the merge sees the
    truth; any motion falls back to a fresh read.
    """
    if previous is None:
        return None
    identity, document = previous
    try:
        current = path.stat()
    except OSError:
        return None
    if (current.st_ino, current.st_size, current.st_mtime_ns) != identity:
        return None
    return document


def _document(index: TranscriptIndex) -> dict[str, Any]:
    """The canonical document, in base's key order (the head reader depends on it)."""
    out: dict[str, Any] = {}
    for key, value in _document_parts(index).items():
        if isinstance(value, (map, FactTable)):
            out[key] = list(value)
        elif isinstance(value, JournalRanges):
            out[key] = dict(value)
        else:
            out[key] = value
    return out


def _document_parts(index: TranscriptIndex) -> dict[str, Any]:
    """:func:`_document`, with the converted sections still lazy (one pass each)."""
    return {
        # The LIVE constant, not ``index.version``: a cache must be stamped
        # with the version this build writes, and reading it back compares
        # against the same live constant (see ``_index_from_raw``).
        "version": TRANSCRIPT_INDEX_VERSION,
        # THE RESUME HEAD: ``version``, ``sig``, ``scan`` and
        # ``journal_generation`` come FIRST and in this order, so that
        # :func:`_read_resume_head` can say how many bytes the next refresh would
        # re-read from a few KB at the top of the file, with no parse of the
        # whole multi-MB document (the paint hold decides that on the event
        # loop). Readers of the document are order-blind (``json.loads``); only
        # the head reader depends on this, and it falls back to the pre-head
        # rule for any file laid out otherwise. The read model derives its own
        # token from exactly these fields, so publishing a companion needs no
        # field here and no second canonical write.
        "sig": index.sig,
        "scan": index.scan.to_payload(),
        "journal_generation": index.journal_generation,
        "coverage": index.coverage,
        "checkpoints": map(Checkpoint.to_payload, index.checkpoints),
        "messages": map(MessageDoc.to_payload, index.messages),
        "runs": map(RunRecord.to_payload, index.runs),
        "condensed_runs": map(CondensedRunSummary.to_payload, index.condensed_runs),
        "tail_facts": index.tail_facts,
        "naming": index.naming,
        "journal_rows": index.journal_rows,
        "journal_ranges": index.journal_ranges,
        "source_projection_facts": index.source_projection_facts,
    }


#: How much of the cache file :func:`_read_resume_head` reads. The head holds
#: four small fields (an id, a uuid and a handful of integers: ~300 bytes
#: measured on the 51.7 MB fixture), so 4 KiB is generous; a head that does not
#: fit simply answers "unknown" and the caller keeps the pre-head rule.
_RESUME_HEAD_BYTES = 4096

_HEAD_KEYS = ("version", "sig", "scan", "journal_generation")


def _read_resume_head(
    config_dir: str | Path, session_id: str
) -> tuple[dict[str, Any], ScanState, str, int] | None:
    """``(sig, scan, journal_generation, document_bytes)`` from the first bytes.

    See :func:`_resume_head_and_identity`, which also returns the head's
    ``(ino, size, mtime_ns)`` from the same descriptor.
    """
    return _resume_head_and_identity(config_dir, session_id)[0]


def _resume_head_and_identity(
    config_dir: str | Path, session_id: str
) -> tuple[tuple[dict[str, Any], ScanState, str, int] | None, tuple[int, int, int] | None]:
    """``(head, identity)``: :func:`_read_resume_head`'s tuple plus the head file's
    ``(ino, size, mtime_ns)`` from the SAME ``fstat``.

    The identity is what the parse memo (``_PARSED``) is keyed by, so the paint
    hold can tell "this process already holds this exact publication parsed"
    (hydration costs nothing) from "a refresh would decode the whole document"
    without a second path lookup on the event loop (see
    ``test_the_paint_cost_does_not_stat_the_cache``). ``identity`` is ``None``
    only when the file could not be opened; ``head`` is ``None`` whenever the
    head cannot be vouched for, as documented below.

    ``document_bytes`` comes from the SAME open descriptor's ``fstat``. The paint
    hold runs on the event loop, so the hydration charge it needs must not cost a
    second path lookup (``stat``) on that loop: the bounded head read is already
    happening here, and one ``fstat`` on the handle is all this adds.

    WHY (conversation-first-paint R2): the paint hold must decide whether a
    refresh is payable by the bytes it will RE-READ, and that is
    ``journal size - scan.window_offset`` -- a figure that lives inside a cache
    document of up to several MB. Parsing it on the event loop would be the very
    cost the hold exists to keep off the first frame, so :func:`write_index`
    puts these fields first and this decodes only them, value by value, from a
    bounded read.

    ``None`` for anything it cannot vouch for: no file, an unreadable one, the
    wrong version, or a head laid out otherwise (every cache written before
    this). The caller then keeps its pre-head answer, so an old cache costs the
    old behaviour until its next write, never a wrong deferral.
    """
    try:
        with index_path(config_dir, session_id).open("rb") as handle:
            st = os.fstat(handle.fileno())
            head = handle.read(_RESUME_HEAD_BYTES)
    except OSError:
        return None, None
    size = st.st_size
    identity = (st.st_ino, st.st_size, st.st_mtime_ns)
    # A cut multibyte character can only sit at the END of the read, past the
    # fields this decodes; ``ignore`` keeps the prefix intact.
    text = head.decode("utf-8", errors="ignore")
    decoder = json.JSONDecoder()
    values: dict[str, Any] = {}
    position = 1 if text.startswith("{") else -1
    try:
        for expected in _HEAD_KEYS:
            if position < 0:
                return None, identity
            key, position = decoder.raw_decode(text, position)
            if key != expected or text[position : position + 1] != ":":
                return None, identity
            values[key], position = decoder.raw_decode(text, position + 1)
            if text[position : position + 1] != ",":
                return None, identity
            position += 1
        # A store head names its snapshot and committed delta right after the
        # resume head; a cold refresh decodes all three, so that is the
        # hydration figure (not the few-KB head's own size).
        if text.startswith('"store"', position):
            key, position = decoder.raw_decode(text, position)
            if text[position : position + 1] == ":":
                store, position = decoder.raw_decode(text, position + 1)
                size = _hydration_bytes(size, store)
    except ValueError:
        return None, identity
    sig = values["sig"]
    scan = ScanState.from_payload(values["scan"])
    generation = values["journal_generation"]
    if (
        values["version"] != TRANSCRIPT_INDEX_VERSION
        or not isinstance(sig, dict)
        or scan is None
        or not isinstance(generation, str)
    ):
        return None, identity
    return (sig, scan, generation, size), identity


def _rederive_bytes(
    st: os.stat_result, sig: dict[str, Any], scan: ScanState, generation: str
) -> int:
    """How many journal bytes :func:`refresh_index` would read for this cache.

    The same ladder, in the same order, minus the one check that needs the
    journal's bytes (``_verify_tail``; a tail that fails it rescans, which this
    reports as the cheaper incremental figure -- the pre-R2 direction, and rare):
    current -> nothing; grown on the same inode -> from the resume WINDOW, not
    from the old end, because the incremental path re-derives the window's run
    whole; anything else -> the whole journal.
    """
    if generation and _sig_matches(sig, st):
        return 0
    if generation and st.st_ino == sig.get("inode") and st.st_size > scan.offset:
        anchor = (
            scan.watermark_offset
            if scan.watermark_offset is not None and scan.watermark_offset >= scan.window_offset
            else scan.window_offset
        )
        return max(0, st.st_size - anchor)
    return st.st_size


def _cached_refresh_cost(
    config_dir: str | Path, session_id: str, journal: os.stat_result
) -> tuple[bool, int | None, int]:
    """``(has_previous, rederive_bytes, hydration_bytes)`` without hydrating.

    An exact disk HIT avoids journal work, not ``_read_raw``/``_index_from_raw``:
    the cache still contains the entire transcript's derived facts. Price that
    document before starting its uninterruptible JSON step. Both figures come
    from the ONE bounded head read (its ``fstat`` sizes the document), because
    this runs inside the paint hold's event-loop decision and a separate ``stat``
    there would be new loop I/O. Missing/old heads retain the previous
    unknown-rederivation policy, but an existing document is never free.

    This describes a REFRESH, which reads disk even if an older object is held.
    A validated resident HIT bypasses refresh in the consumers; charging it here
    as resident would exempt work that ``refresh_index`` actually still does.
    """
    return _refresh_cost_and_identity(config_dir, session_id, journal)[:3]


def _refresh_cost_and_identity(
    config_dir: str | Path, session_id: str, journal: os.stat_result
) -> tuple[bool, int | None, int, tuple[int, int, int] | None]:
    """:func:`_cached_refresh_cost` plus the head identity its one read saw."""
    head, identity = _resume_head_and_identity(config_dir, session_id)
    if head is None:
        # No head means no document this build can vouch for; the pre-head rule
        # (whatever a fresh reader sees) is the caller's fallback, not ours.
        return _stat_or_none(index_path(config_dir, session_id)) is not None, None, 0, None
    rederive = _rederive_bytes(journal, *head[:3])
    return True, rederive, head[3], identity


def _paint_refresh_cost(
    config_dir: str | Path, session_id: str, journal: os.stat_result
) -> tuple[bool, int | None, int]:
    """``(has_previous, rederive_bytes, hydration_bytes)`` for the paint hold.

    ``hydration_bytes`` is 0 on a parse-memo hit, else the document's decode
    expressed in scan-rate bytes (:data:`_HYDRATION_DECODE_BYTES_PER_S`).

    WHY (first-paint S1, 2026-11-24). ``refresh_index`` decodes the whole index
    document (``_read_indexed`` -> ``_read_raw`` -> one ``json.loads``) unless
    this process's parse memo already holds the publication on disk. That decode
    is a single C call: it holds the GIL for its whole length even in a worker
    thread, so it cannot pause for an open the way the row scan does. Measured on
    the installed v0.112.9: a 90 MB index parsed in 1,539 ms and froze the event
    loop 1,653 ms under ``asyncio.to_thread``; a 19 MB one, 302 ms. An ACTIVE
    conversation's index is republished by its live runtime (another process)
    after every turn, so the desktop server's memo goes stale between visits and
    the next open's refresh re-decoded it beside the first frame -- ``index_wait``
    (bounded at 120 ms) measured 1,150 ms on the 463 MB conversation. The three
    paint-hold decisions used to compute this hydration figure and drop it.

    WHY ONLY ON A MEMO MISS. A memo hit (the head's ``(ino, size, mtime_ns)`` is
    the one this process last parsed or wrote) is served by ``_read_indexed``
    without reading the document, so charging it would defer refreshes that cost
    almost nothing -- trading a ``ready`` frame for nothing. The identity comes
    from the SAME ``fstat`` as the head read, so this adds no ``stat`` on the
    loop; the memo lookup is one dict get under ``_PARSED_LOCK``, the same thing
    :func:`_store_state` already does on the loop.

    Kept apart from :func:`_cached_refresh_cost`, which deliberately prices the
    refresh's disk read regardless of what is resident (its callers price the
    document, not this process's memo).
    """
    has_previous, rederive, hydration, identity = _refresh_cost_and_identity(
        config_dir, session_id, journal
    )
    if hydration and identity is not None:
        with _PARSED_LOCK:
            memo = _PARSED.get(str(index_path(config_dir, session_id)))
        if memo is not None and memo[0] == identity:
            return has_previous, rederive, 0
    # Express the decode in scan-rate bytes so it shares the ONE budget with
    # rederivation (see _HYDRATION_DECODE_BYTES_PER_S for why not 1:1).
    return (
        has_previous,
        rederive,
        hydration * _FIRST_PAINT_SCAN_BYTES_PER_S // _HYDRATION_DECODE_BYTES_PER_S,
    )


def _sweep_missing(config_dir: str | Path) -> None:
    """Drop cache files whose session directory is gone (design D8's cleanup
    bullet: "cache files for missing sessions cleaned in the same pass that
    builds").

    Runs on the BUILD pass only — a full scan — because a per-session refresh
    cannot see other sessions, and this is the one moment that can prune. A
    session that is merely closed still has its directory; only a deleted one
    loses its cache. Best-effort, like the write: an unreadable directory must
    never fail a build. ``write_index``'s pid-temps are skipped by suffix.
    """
    try:
        entries = list(_index_dir(config_dir).iterdir())
    except OSError:
        return
    sessions = Path(config_dir) / "sessions"
    for entry in entries:
        # A store file is named ``<sid>.snap.<id>.snapshot`` / ``<sid>.delta.<id>.log``:
        # its owner is the leading id, never the stem (which would read every live
        # snapshot as an orphan and delete it).
        store = _STORE_FILE.fullmatch(entry.name)
        if store is not None:
            owner = store.group(1)
        elif entry.suffix == ".json" and "." not in entry.stem:
            owner = entry.stem
        elif entry.name.endswith((".build.lock", ".publish.lock")):
            # Review round 1, n1: the 0-byte lock files beside a deleted
            # session's cache. Safe to unlink: with the session directory gone
            # no writer for it can start, so nobody holds or waits on them.
            owner = entry.name.rsplit(".", 2)[0]
        else:
            continue
        try:
            if not (sessions / owner).is_dir():
                st = os.lstat(entry)
                if stat.S_ISREG(st.st_mode):
                    entry.unlink()
        except OSError:
            continue


@contextmanager
def _try_evict_lock(lock_path: Path) -> Iterator[bool]:
    """Acquire ``lock_path`` non-blocking (in-process + cross-process), yielding True if held."""
    from local_operator.procstate import O_BINARY
    from local_operator.wakes.lock import _try_lock, _unlock

    tlock = _PUBLISH_THREADS.setdefault(str(lock_path), threading.Lock())
    if not tlock.acquire(blocking=False):
        yield False
        return
    fd: int | None = None
    flocked = False
    try:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | O_BINARY, 0o600)
            flocked = _try_lock(fd)
        except OSError:
            flocked = False
        yield flocked
    finally:
        if fd is not None:
            if flocked:
                try:
                    _unlock(fd)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
        tlock.release()


@contextmanager
def _try_hold_session_evict_locks(index_dir: Path, sid: str) -> Iterator[bool]:
    """Hold a session's build, publish, and read-model locks non-blocking during eviction.

    Acquires in ``build -> publish -> read-model`` order matching :func:`refresh_index`
    so concurrent writers never race into an active unlink pass, and immediately
    releases any held lock when another process or thread owns the session.
    """
    rm_dir = index_dir / "read-models" / sid
    with _try_evict_lock(index_dir / f"{sid}.build.lock") as build_ok:
        if not build_ok:
            yield False
            return
        with _try_evict_lock(index_dir / f"{sid}.publish.lock") as pub_ok:
            if not pub_ok:
                yield False
                return
            if rm_dir.is_dir():
                with _try_evict_lock(rm_dir / ".build.lock") as rm_ok:
                    yield rm_ok
            else:
                yield True


@dataclass
class _EvictBucket:
    head_files: list[Path] = field(default_factory=list)
    body_files: list[Path] = field(default_factory=list)
    total_bytes: int = 0
    newest_mtime_ns: int = 0


def evict_transcript_index_cache(
    config_dir: str | Path,
    *,
    max_bytes: int = TRANSCRIPT_INDEX_MAX_BYTES,
    exclude_session_id: str | None = None,
) -> int:
    """Trim ``cache/transcript_index/`` (and ``read-models/``) to ``max_bytes``.

    Evicts oldest idle sessions first while skipping sessions with an active
    ``.build.lock`` or ``.publish.lock``. Unlinks regular files only
    (``S_ISREG`` via ``lstat``), deleting heads (``<sid>.json`` /
    ``latest.json``) before snapshot/delta/SQLite payloads so concurrent
    readers observe clean misses. Never removes directories.
    """
    index_dir = _index_dir(config_dir)
    if not index_dir.is_dir():
        return 0
    buckets: dict[str, _EvictBucket] = {}
    grand_total = 0

    def _add(sid: str, path: Path, size: int, mtime_ns: int, *, is_head: bool) -> None:
        nonlocal grand_total
        bucket = buckets.get(sid)
        if bucket is None:
            bucket = _EvictBucket()
            buckets[sid] = bucket
        if is_head:
            bucket.head_files.append(path)
        else:
            bucket.body_files.append(path)
        bucket.total_bytes += size
        if mtime_ns > bucket.newest_mtime_ns:
            bucket.newest_mtime_ns = mtime_ns
        grand_total += size

    try:
        top_entries = list(os.scandir(index_dir))
    except OSError:
        return 0
    for entry in top_entries:
        name = entry.name
        if name == "read-models" or name.endswith((".build.lock", ".publish.lock")):
            continue
        path = Path(entry.path)
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        store_match = _STORE_FILE.fullmatch(name)
        if store_match is not None:
            _add(store_match.group(1), path, st.st_size, st.st_mtime_ns, is_head=False)
            continue
        staged_match = _STAGED_FILE.fullmatch(name)
        if staged_match is not None:
            _add(staged_match.group(1), path, st.st_size, st.st_mtime_ns, is_head=False)
            continue
        if name.endswith(".json") and "." not in name[:-5]:
            _add(name[:-5], path, st.st_size, st.st_mtime_ns, is_head=True)

    read_models_dir = index_dir / "read-models"
    if read_models_dir.is_dir():
        try:
            rm_entries = list(os.scandir(read_models_dir))
        except OSError:
            rm_entries = []
        for rm_entry in rm_entries:
            if not rm_entry.is_dir(follow_symlinks=False):
                continue
            sid = rm_entry.name
            try:
                children = list(os.scandir(rm_entry.path))
            except OSError:
                continue
            for child in children:
                if child.name == ".build.lock":
                    continue
                cpath = Path(child.path)
                try:
                    st = os.lstat(cpath)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                _add(
                    sid,
                    cpath,
                    st.st_size,
                    st.st_mtime_ns,
                    is_head=(child.name == "latest.json"),
                )

    limit = max(0, max_bytes)
    if grand_total <= limit:
        return 0

    ordered = sorted(buckets.items(), key=lambda item: item[1].newest_mtime_ns)
    removed = 0
    for sid, bucket in ordered:
        if grand_total <= limit:
            break
        if exclude_session_id is not None and sid == exclude_session_id:
            continue
        with _try_hold_session_evict_locks(index_dir, sid) as held:
            if not held:
                continue
            evicted_any = False
            for target in (*bucket.head_files, *bucket.body_files):
                if target.name.endswith((".build.lock", ".publish.lock")):
                    continue
                try:
                    st = os.lstat(target)
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    target.unlink(missing_ok=True)
                    removed += 1
                    evicted_any = True
                except OSError:
                    continue
            if evicted_any:
                grand_total -= bucket.total_bytes
                key = str(index_path(config_dir, sid))
                with _PARSED_LOCK:
                    _drop_parsed_locked(key)
    return removed


def patch_naming(config_dir: str | Path, session_id: str, items: dict[str, Any]) -> bool:
    """Merge ``items`` into the cache's ``naming`` section.

    The naming slice's write path. A cache that does not exist yet gets a
    minimal document with empty scan sections and the EVALUATED-EMPTY signature
    (size -1), so the next refresh treats it as stale, scans the journal, and
    carries the naming forward (see :func:`preserved_naming`). Returns whether
    the write was attempted.

    THIS READ IS OUTSIDE THE LOCK, and that is deliberate rather than a claim:
    it only decides which document shape to hand ``write_index`` (an existing
    index, a version-mismatched one, or the empty skeleton). The merge that
    must be atomic — this patch against whatever a concurrent writer landed —
    happens INSIDE ``write_index``, which re-reads ``naming`` under the publish
    lock and unions it with this write winning. An earlier version of this
    docstring claimed the whole function was under that lock; it never was.
    """
    # ``remember=True`` because this read PUBLISHES (review round 2, R2-M1): the
    # write below computes its delta against the memo's ``base``. A read that
    # does not fill the memo leaves ``write_index`` with no base on a cold or
    # foreign-published head, and a naming-only patch then re-serialised the
    # whole snapshot — once per named turn. The memo is replaced by the
    # publication straight after, so this retains nothing a probe would not.
    raw, index = _read_indexed(config_dir, session_id, remember=True)
    if index is not None and raw is not None:
        naming = raw.get("naming")
        merged = dict(naming) if isinstance(naming, dict) else {}
        current = merged.get("items")
        merged_items = dict(current) if isinstance(current, dict) else {}
        merged_items.update(items)
        merged["prompt_version"] = NAMING_PROMPT_VERSION
        merged["items"] = merged_items
        index.naming = merged
        # Hand the parse over WITH its identity: write_index would otherwise decode
        # this same document again under the lock (round-3 M3), and the identity
        # check there keeps a concurrent patch from being merged over stale bytes.
        receipt = raw.get("_publication_identity")
        if isinstance(receipt, tuple) and len(receipt) == 3:
            write_index(config_dir, session_id, index, previous=(receipt, raw))
        else:
            write_index(config_dir, session_id, index)
        return True
    if raw is not None:
        # A document exists but is unreadable or another version's: leave it to
        # the refresh, which owns version handling, rather than half-rewriting.
        return False
    empty = TranscriptIndex(
        checkpoints=[],
        messages=[],
        sig={"size": -1, "mtime": -1.0, "last_id": ""},
        coverage={"first_id": "", "last_id": "", "complete": False},
        naming={"prompt_version": NAMING_PROMPT_VERSION, "items": dict(items)},
        scan=ScanState(rows=0, offset=0, window_offset=0, window_rows=0),
    )
    write_index(config_dir, session_id, empty)
    return True


def preserved_naming(raw: dict[str, Any] | None, user_checkpoint_ids: set[str]) -> dict[str, Any]:
    """The ``naming`` section to carry across a (re)scan.

    Kept when its ``prompt_version`` matches this build; items are filtered to
    turn keys that still exist (the opening user entry id — D2's key). Names are
    LLM spend, so a scan never silently drops a still-reachable one; an item
    whose turn is gone is unreachable and goes.
    """
    naming = raw.get("naming") if isinstance(raw, dict) else None
    if not isinstance(naming, dict) or naming.get("prompt_version") != NAMING_PROMPT_VERSION:
        return {"prompt_version": NAMING_PROMPT_VERSION, "items": {}}
    items = naming.get("items")
    if not isinstance(items, dict):
        items = {}
    kept = {
        key: value
        for key, value in items.items()
        if key in user_checkpoint_ids and isinstance(value, dict)
    }
    return {"prompt_version": NAMING_PROMPT_VERSION, "items": kept}


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Row:
    """One journal row, classified to exactly what the derivation needs."""

    ordinal: int
    offset: int
    end: int
    id: str
    ts: float
    kind: str  # user | assistant | tool | inject | start | marker | compaction | other
    text: str = ""
    token: str = ""
    #: ``attention_started`` details (``opener`` and ``input_count``) for
    #: invocation-boundary stamping during condensed projection.
    opener: str = ""
    input_count: int = 1
    marker_kind: str | None = None
    eligible: bool = True
    #: A tool row's ``tool_call_id`` / ``tool_name``, for the client's own key
    #: vocabulary (``tool:<call_id>``) and for its cross-session filter.
    tool_call_id: str = ""
    tool_name: str = ""
    #: A marker row's own ``details.anchor`` — the id the PRODUCER gives the
    #: record (``attention.py``: ``completion-<token>``), which is the id the
    #: desktop's reducer keys it by. See ``RunRecord.key_id``.
    anchor: str = ""
    #: ``payload.custom_type`` of an inject row — the same payload field the
    #: injection rule at ``_classify`` already inspects; None on other kinds.
    custom_type: str | None = None
    #: The four facts a tool row contributes to its run's counters, read from the
    #: payload the same way the desktop's own ``isFailedCall`` reads them (see
    #: ``_tool_failure``): ``is_error`` from the row, and the fault/delivery
    #: vocabulary from ``provider_payload.details``. The three exclusions are why
    #: they are carried rather than inferred: a stopped call, a never-sent call and
    #: a partial ``send`` delivery all carry ``is_error`` while being settled
    #: non-failures, and a bar that counted them would state a failure that never
    #: happened.
    is_error: bool = False
    duration_s: float | None = None
    fault: str | None = None
    delivery: str | None = None
    #: True for a row whose body the scanner dropped (a row past
    #: ``_MAX_KEPT_LINE_BYTES``): the row still counts as an action, but nothing
    #: inside it can be read, so a run containing one is only ever ``complete:
    #: False`` (see :class:`RunRecord`).
    body_dropped: bool = False
    source_fact: dict[str, Any] | None = None
    # Exact-generation mobile scans use this inverse; it holds no child body.
    display_seats: tuple[str, ...] = ()
    #: True when this row PAINTS as a completed turn — the desktop's terminal
    #: vocabulary (``boundaryKindOf``/``isTerminalMarker``): a
    #: ``completion_attention`` marker the renderer turns into a ``complete``
    #: notice (an anchor is what makes it renderable at all), or a
    #: ``session_incident``, which the renderer paints at ``level: "error"``.
    terminal: bool = False
    #: Desktop condensed projection record for this row (``None`` for unpaintable
    #: / bookkeeping rows). Built from the already-parsed JSON entry in ``_classify``.
    condense_record: CondenseRecord | None = None
    #: Tool call ids declared on an assistant row (preserves ``argsByCall`` across
    #: collapsed segment spans and pinned tool rows).
    declared_call_ids: tuple[str, ...] = ()
    #: Non-empty ``tool_op(args)`` values keyed by ``tool_call_id`` on an assistant row.
    declared_call_ops: dict[str, str] | None = None
    #: Sanitized ``arguments["i"]`` intent strings keyed by ``tool_call_id`` on an assistant row.
    declared_call_intents: dict[str, str] | None = None
    #: Tail-fact discriminator for cold-open pointer tracking:
    #: ``"frontend_checkpoint" | "spend" | "selected_model" | "shrink" | None``.
    tail_fact_kind: str | None = None
    #: True iff this message row carries a parseable ``usage`` payload.
    has_valid_usage: bool = False


def _head_id(head: bytes) -> str:
    """The entry id from a row's head, if it opens with the canonical shape."""
    if not head.startswith(b'{"id":"'):
        return ""
    end = head.find(b'"', 7)
    if end < 0:
        return ""
    return head[7:end].decode("utf-8", "replace")


def _head_ts(head: bytes) -> float:
    """The entry timestamp from a row's head, 0.0 when it cannot be read."""
    marker = head.find(b'"ts":')
    if marker < 0:
        return 0.0
    rest = head[marker + 5 :]
    end = rest.find(b",")
    if end < 0:
        return 0.0
    try:
        return float(rest[:end])
    except ValueError:
        return 0.0


def _skip_eligible(head: bytes) -> bool:
    """Whether a row may be dropped whole once it is large.

    Only rows whose classification needs nothing beyond the head qualify: tool
    results and non-attention custom rows. A row whose discriminators are not
    visible in the head is kept and parsed — a wrong drop would be silent.
    """
    if b'"type":"message"' in head:
        return b'"role":"tool"' in head and b'"kind":"custom"' not in head
    if b'"type":"custom"' in head:
        return (
            _ATTENTION_STARTED.encode() not in head
            and _COMPLETION_ATTENTION.encode() not in head
            and b'"supplement_v1"' not in head
            and b'"tool_call_diff_binding_v1"' not in head
        )
    return b'"type":"compaction"' in head or b'"type":"prune"' in head


def _content_text(payload: dict[str, Any]) -> str:
    """The text parts of a message payload's content, in order."""
    content = payload.get("content")
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict):
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "".join(parts)


#: The keys an injected row's displayable text has lived under, in priority
#: order. ``text`` is the mechanism's own key; ``body`` is ``peer_message``'s —
#: a peer's message indexed as "" and was therefore unfindable (review round 1,
#: MAJOR-2); ``summary`` is the compaction marker's. Rows carrying none of them
#: (the gate-timeout notice, notices without a body) index as empty,
#: deliberately: find cannot fabricate text a row does not carry.
_INJECT_TEXT_KEYS = ("text", "body", "summary")


def _inject_text(details: Any) -> str:
    """The first non-empty string among the known injected-text keys."""
    if not isinstance(details, dict):
        return ""
    for key in _INJECT_TEXT_KEYS:
        value = details.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _is_harness_user_row(entry_id: str, payload: dict[str, Any], text: str) -> bool:
    """Whether a role-user message row is harness chrome, not the operator's words.

    The SAME both-legs decision every display fold makes, asked from the one
    implementation (:mod:`local_operator.harness.rows`): the structural stamp
    (``provider_payload.harness_injected``) on rows this build minted, and the
    text recognisers — the chrome prompt families and the legacy notice heads —
    for rows written before the stamp existed. Lazy import, like the folds:
    ``harness.rows`` pulls ``compaction.cutpoint`` on first use.

    The entry id rides IN beside the payload because the notice predicate's
    third leg — the legacy elision-id check — reads it, and a message payload
    carries no id (``encode_message_payload`` excludes it; the id is already
    the entry's). Payload-only, that leg is silently unreachable — which is how
    a pre-#857 ``compaction-elision-<count>`` row (journalled by the previous
    revision; the retained ``PRESERVED_TURN_ELISION_ID_PREFIX`` exists so such
    transcripts still parse) stayed filed as the operator's words (QA round 1,
    Q-1).

    WHY THE INDEX ASKS (F1 of local-operator-ui#670): every index product is a
    human readout — the rail's hover card, find's snippets — and a harness row
    filed as "user" paints the harness's words as the operator's. The UI review
    reproduced it on a row carrying the stamp (this module did not read
    ``provider_payload`` at all), and rows written before the stamp existed leak
    by text on top; both legs close here because both reach the index. Skipped
    WHOLE rather than marked injected: the find wire carries no injected flag (a
    marked doc still arrives as a user-role snippet), and a find hit's reveal
    jump must land on a row that renders — these rows render nowhere. The row
    itself stays in the journal and in the model's context, the folds' exact
    contract.
    """
    from local_operator.harness.rows import is_harness_chrome, is_harness_notice_row

    # A row-shaped view: the predicate reads id, provider_payload and content,
    # and the id lives on the entry rather than in the payload.
    return is_harness_notice_row({**payload, "id": entry_id}) or is_harness_chrome(text)


def _tool_duration(payload: dict[str, Any]) -> float | None:
    """The ``duration_s`` a tool row reports, or ``None`` when it reports none.

    Read from ``provider_payload`` rather than from the row's top level for the
    reason the desktop's own reducer does: the tool facts (``details``,
    ``useless``, ``duration_s``) are a provider envelope, and a row that carries
    no envelope contributes no worked time rather than a ``0`` — the difference
    between "the tool was instant" and "the producer stated nothing", which the
    bar's `Took` line refuses to conflate.
    """
    provider_payload = payload.get("provider_payload")
    if not isinstance(provider_payload, dict):
        return None
    value = provider_payload.get("duration_s")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _tool_fault_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """The fault and delivery words a tool row's ``details`` carry, if any.

    Both ride inside ``provider_payload.details`` — ``__fault`` for a call the
    harness never ran or the user aborted, ``delivery`` for a ``send`` with a
    partial outcome — and both exist to EXCLUDE a row from a failure count.
    """
    provider_payload = payload.get("provider_payload")
    details = provider_payload.get("details") if isinstance(provider_payload, dict) else None
    if not isinstance(details, dict):
        return {"fault": None, "delivery": None}
    fault = details.get("__fault")
    delivery = details.get("delivery")
    # ``details.delivery`` IS A DICT (``builtin.py`` writes ``{"state": ...}``),
    # and the desktop reads ``details.delivery.state``
    # (``transcript-reducer.ts:414``). Reading it as a string made
    # ``row.delivery`` the repr of the dict, so a partial ``send`` was counted as
    # a FAILURE — measured: the server said 3 where the desktop's own fold said 1.
    # A plain string is what an older writer left behind, so both shapes are
    # accepted rather than the newer one silently failing on an old journal.
    if isinstance(delivery, dict):
        delivery = delivery.get("state")
    return {
        "fault": str(fault) if fault is not None else None,
        "delivery": str(delivery) if delivery is not None else None,
    }


def _tool_failure(row: _Row) -> bool:
    """Whether a tool row is a genuine FAILURE, in the desktop's own terms.

    The client's predicate is ``isFailedCall``
    (``turn-collapse-model.ts``), and the bar's count is only useful if the
    backend states the number the client would have derived itself. Three
    settled non-failures carry ``is_error`` and are excluded there, so they are
    excluded here:

    - a never-run or aborted call (``__fault`` of ``skipped``/``aborted``) —
      ``isInterruptedFault``'s two words;
    - a partial ``send`` delivery (``mailbox``/``unconfirmed``), which draws the
      amber row rather than a red one;
    - and the ``stopped``/``never_sent``/``not_run_reason`` arms, which the
      DURABLE payload does not carry at all: the reducer hard-codes those to
      their defaults on this path, so a row read from a journal cannot be any of
      them.
    """
    if not row.is_error:
        return False
    if row.fault in ("skipped", "aborted"):
        return False
    return row.delivery not in ("mailbox", "unconfirmed")


def _row_is_invisible(entry: dict[str, Any]) -> bool:
    """Whether the SERVED page would never contain this row.

    The predicates live in ``harness.rows`` beside the filter that applies them
    (``visible_transcript_rows``); this is the index asking the same question the
    reader does, in the same place, so the counts and the page cannot disagree
    about which rows exist.

    THE SHAPE MATTERS AND IS NOT UNIFORM: these read ``row["payload"]``
    themselves, so they take the ENVELOPE — while ``is_harness_injection``
    unwraps a payload and takes the PAYLOAD (``open_frame.strip_entry`` passes it
    that way). Handing either one the other's shape matches nothing and fails
    silently, which is how the first version of this check came to count every
    hidden row it was written to exclude.
    """
    from local_operator.harness.rows import (
        is_ask_gate_divert_row,
        is_binding_notice_row,
        is_hidden_tool_row,
        is_internal_transcript_notice_row,
    )

    return (
        is_hidden_tool_row(entry)
        or is_ask_gate_divert_row(entry)
        or is_binding_notice_row(entry)
        or is_internal_transcript_notice_row(entry)
    )


_DROPPED_TOOL_CALL_ID_RE = re.compile(rb'(?<!\\)"tool_call_id"\s*:\s*"([^"\\]+)"')
_DROPPED_TOOL_NAME_RE = re.compile(rb'(?<!\\)"tool_name"\s*:\s*"([^"\\]+)"')
_DROPPED_INLINE_DATA_RE = re.compile(rb'(?<!\\)"data"\s*:\s*"[^"]')
_DROPPED_ATTACHMENT_RE = re.compile(rb'(?<!\\)"attachment"\s*:\s*"[^"]')
_DROPPED_SCAN_OVERLAP = 256


def _carries_send_marker(pieces: list[bytes]) -> bool:
    """Whether a line's bytes, already in hand, say this is a ``send`` result.

    Only used on a row whose body is being DROPPED, and only over bytes the
    reader has streamed anyway, so it costs nothing the read was not already
    paying.
    """
    return any(_SEND_MARKER in piece for piece in pieces)


def _scan_dropped_tool_bytes(
    buf: bytes,
    *,
    tool_call_id: str,
    tool_name: str,
    has_inline_media: bool,
) -> tuple[str, str, bool]:
    """Extract ``(tool_call_id, tool_name, has_inline_media)`` from streamed dropped tool bytes.

    Runs only on >2 MiB tool rows whose body is dropped so the condensed
    projection preserves ``first_id`` (``tool:<call_id>``), ``tool_name``, and
    the legacy inline-base64 pin without holding the multi-megabyte line in RAM.
    """
    for m in _DROPPED_TOOL_CALL_ID_RE.finditer(buf):
        tool_call_id = m.group(1).decode("utf-8", errors="replace")
    for m in _DROPPED_TOOL_NAME_RE.finditer(buf):
        tool_name = m.group(1).decode("utf-8", errors="replace")
    if not has_inline_media:
        for m in _DROPPED_INLINE_DATA_RE.finditer(buf):
            ctx = buf[max(0, m.start() - 256) : min(len(buf), m.end() + 256)]
            if b'"type":"document"' not in ctx and not _DROPPED_ATTACHMENT_RE.search(ctx):
                has_inline_media = True
                break
    return tool_call_id, tool_name, has_inline_media


def is_tool_head(head: bytes) -> bool:
    """Whether a row's HEAD (the bytes before its body) declares a tool result."""
    return b'"role":"tool"' in head


_FRONTEND_CHECKPOINT_TYPE = "frontend_state_checkpoint_v1"
_SESSION_SPEND_TYPE = "session_spend.v1"
_SELECTED_MODEL_TYPE = "selected_model"
_MAX_TRACKED_SELECTION_RANGES = 32


def _tail_fact_kind_from_head(head: bytes) -> str | None:
    """Tail-fact discriminator from raw line head bytes when a large row's body was dropped."""
    if b'"type":"compaction"' in head or b'"type":"prune"' in head:
        return "shrink"
    if b'"type":"custom"' in head:
        if b'"frontend_state_checkpoint_v1"' in head:
            return "frontend_checkpoint"
        if b'"session_spend.v1"' in head:
            return "spend"
        if b'"selected_model"' in head:
            return "selected_model"
    return None


def _tail_fact_kind_from_entry(entry: dict[str, Any]) -> tuple[str | None, bool]:
    """Return ``(tail_fact_kind, has_valid_usage)`` for a parsed journal entry."""
    etype = entry.get("type")
    payload = entry.get("payload")
    payload_map = payload if isinstance(payload, dict) else {}
    provider = payload_map.get("provider_payload")
    provider_map = provider if isinstance(provider, dict) else {}

    # Shrink check matches `transcript.read_cold_tail` and `usages_since_newest_shrink`
    if (
        etype in ("compaction", "prune")
        or provider_map.get("__shrunk")
        or (etype == "message" and provider_map.get("pruned"))
    ):
        return "shrink", False

    if etype == "custom":
        ctype = payload_map.get("custom_type")
        if ctype == _FRONTEND_CHECKPOINT_TYPE:
            return "frontend_checkpoint", False
        if ctype == _SESSION_SPEND_TYPE:
            return "spend", False
        if ctype == _SELECTED_MODEL_TYPE:
            return "selected_model", False
        return None, False

    if etype == "message":
        raw_usage = payload_map.get("usage")
        if isinstance(raw_usage, dict):
            from local_operator.session.usage_seed import parse_usage

            return None, parse_usage(raw_usage) is not None
    return None, False


def _declared_calls_from_payload(
    payload: dict[str, Any],
) -> tuple[tuple[str, ...], dict[str, str] | None, dict[str, str] | None]:
    """Extract declared ``tool_calls`` ids, non-empty ``tool_op`` values, and intents."""
    raw_calls = payload.get("tool_calls")
    if not isinstance(raw_calls, list) or not raw_calls:
        return (), None, None
    ids: list[str] = []
    ops: dict[str, str] = {}
    intents: dict[str, str] = {}
    for call in raw_calls:
        if not isinstance(call, dict):
            continue
        cid = call.get("id")
        if not isinstance(cid, str) or not cid:
            continue
        ids.append(cid)
        args = call.get("arguments")
        if isinstance(args, dict):
            op = tool_op(args)
            if op:
                ops[cid] = op
            intent = sanitize_intent(args.get(INTENT_FIELD))
            if intent:
                intents[cid] = intent
    return tuple(ids), (ops or None), (intents or None)


def _classify(
    ordinal: int,
    line_start: int,
    line_end: int,
    head: bytes,
    line: bytes | None,
    dropped_tool_name: str = "",
    dropped_tool_call_id: str = "",
    dropped_has_inline_media: bool = False,
    *,
    display_seats: bool = False,
) -> _Row:
    """One complete line -> a :class:`_Row` (dropped bodies classify from head)."""
    id_ = _head_id(head)
    ts = _head_ts(head)
    if line is None:
        # Body dropped: only tool/compaction/other rows are ever dropped, see
        # _skip_eligible. A compaction keeps its own kind because it is a RECORD
        # on the wire (the marker a transcript pins) while ``other`` is where the
        # rows no client ever sees land — and the run partition must treat the
        # two differently.
        tf_kind = _tail_fact_kind_from_head(head)
        cond_rec: CondenseRecord | None = None
        if is_tool_head(head):
            kind = "tool"
            tcid = dropped_tool_call_id or id_
            rec_id = f"tool:{tcid}" if dropped_tool_call_id else id_
            cond_rec = CondenseRecord(
                kind="tool",
                id=rec_id,
                entry_id=id_,
                seq=ordinal,
                ts=float(round(ts * 1000.0)),
                tool_name=dropped_tool_name,
                tool_call_id=tcid,
                body_dropped=True,
                is_image_gen=is_image_gen_tool(dropped_tool_name),
                has_inline_media=dropped_has_inline_media,
            )
        elif b'"type":"compaction"' in head:
            kind = "compaction"
            cond_rec = CondenseRecord(
                kind="compaction",
                id=id_,
                entry_id=id_,
                seq=ordinal,
                ts=float(round(ts * 1000.0)),
                text="Context compacted",
            )
        else:
            kind = "other"
        return _Row(
            ordinal=ordinal,
            offset=line_start,
            end=line_end,
            id=id_,
            ts=ts,
            kind=kind,
            # The name a dropped row still has to carry: see ``dropped_tool_name``
            # and the note at its call site (UI review round 2, M2).
            tool_name=dropped_tool_name if kind == "tool" else "",
            body_dropped=True,
            source_fact={
                "id": id_,
                "seq": ordinal,
                "source_class": "opaque",
                "flags": ["opaque_causal" if kind == "tool" else "global_unknown"],
            },
            condense_record=cond_rec,
            tail_fact_kind=tf_kind,
        )
    fact = source_projection_fact(None, ordinal)

    def make_row(**kwargs: Any) -> _Row:
        captured = {**fact, "id": kwargs.get("id", "")}
        return _Row(**kwargs, source_fact=captured)

    try:
        entry = json.loads(line)
    except ValueError:
        return make_row(
            ordinal=ordinal, offset=line_start, end=line_end, id=id_, ts=ts, kind="other"
        )
    if not isinstance(entry, dict):
        return make_row(
            ordinal=ordinal, offset=line_start, end=line_end, id=id_, ts=ts, kind="other"
        )
    fact = source_projection_fact(entry, ordinal)
    tf_kind, valid_usage = _tail_fact_kind_from_entry(entry)
    id_ = entry.get("id") if isinstance(entry.get("id"), str) else id_
    if _row_is_invisible(entry):
        # F5: A ROW THE CLIENT NEVER RECEIVES IS NOT WORK. The page is filtered
        # through ``harness.rows.visible_transcript_rows`` before it is served —
        # hidden wake deliveries, the ``patience`` arm's ledger rows and a
        # diverted ask's result — so a count that included them would state work
        # the reader cannot see, and the client's own fold would contradict it
        # (reproduced: a run of one visible call and one hidden row reported
        # ``action_count=2``, worked 3.5 s, against the fold's 1 and 3.0 s).
        return make_row(
            ordinal=ordinal,
            offset=line_start,
            end=line_end,
            id=id_,
            ts=ts,
            kind="other",
            tail_fact_kind=tf_kind,
            has_valid_usage=valid_usage,
        )
    if not id_:
        id_ = str(entry.get("id", ""))
    if not ts:
        try:
            ts = float(entry.get("ts", 0.0))
        except (TypeError, ValueError):
            ts = 0.0
    cond_rec = durable_record_from_entry(entry, seq=ordinal)
    etype = entry.get("type")
    if etype == "compaction":
        # Classified before the payload branches: a compaction is a transcript
        # RECORD (the marker a reader pins) and never a message, whatever the
        # payload holds.
        return make_row(
            ordinal=ordinal,
            offset=line_start,
            end=line_end,
            id=id_,
            ts=ts,
            kind="compaction",
            condense_record=cond_rec,
            tail_fact_kind=tf_kind,
            has_valid_usage=valid_usage,
        )
    payload = entry.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    if etype == "message":
        if payload.get("kind") == "custom" and payload.get("custom_type"):
            inject_type = str(payload.get("custom_type"))
            return make_row(
                ordinal=ordinal,
                offset=line_start,
                end=line_end,
                id=id_,
                ts=ts,
                kind="inject",
                text=_inject_text(payload.get("details")),
                custom_type=inject_type,
                # The desktop paints this one at ``level: "error"``, which is its
                # second terminal-marker arm (``boundaryKindOf``'s ``custom``
                # case). Every other custom is an info-level statement.
                terminal=inject_type == _SESSION_INCIDENT,
                condense_record=cond_rec,
                tail_fact_kind=tf_kind,
                has_valid_usage=valid_usage,
            )
        role = payload.get("role")
        if role == "user" or role == "assistant":
            text = _content_text(payload)
            if role == "user" and _is_harness_user_row(id_, payload, text):
                # Harness chrome, skipped whole: no user checkpoint (the rail
                # would caption it "Your message"), no find doc, no turn content.
                return make_row(
                    ordinal=ordinal,
                    offset=line_start,
                    end=line_end,
                    id=id_,
                    ts=ts,
                    kind="other",
                    condense_record=cond_rec,
                    tail_fact_kind=tf_kind,
                    has_valid_usage=valid_usage,
                )
            declared_ids, declared_ops, declared_intents = (
                _declared_calls_from_payload(payload) if role == "assistant" else ((), None, None)
            )
            return make_row(
                ordinal=ordinal,
                offset=line_start,
                end=line_end,
                id=id_,
                ts=ts,
                kind=str(role),
                text=text,
                condense_record=cond_rec,
                declared_call_ids=declared_ids,
                declared_call_ops=declared_ops,
                declared_call_intents=declared_intents,
                tail_fact_kind=tf_kind,
                has_valid_usage=valid_usage,
            )
        if role == "tool":
            return make_row(
                ordinal=ordinal,
                offset=line_start,
                end=line_end,
                id=id_,
                ts=ts,
                kind="tool",
                is_error=payload.get("is_error") is True,
                duration_s=_tool_duration(payload),
                tool_call_id=str(payload.get("tool_call_id") or ""),
                tool_name=str(payload.get("tool_name") or ""),
                **_tool_fault_fields(payload),
                condense_record=cond_rec,
                tail_fact_kind=tf_kind,
                has_valid_usage=valid_usage,
            )
        return make_row(
            ordinal=ordinal,
            offset=line_start,
            end=line_end,
            id=id_,
            ts=ts,
            kind="other",
            condense_record=cond_rec,
            tail_fact_kind=tf_kind,
            has_valid_usage=valid_usage,
        )
    if etype == "custom":
        custom_type = payload.get("custom_type")
        if display_seats:
            from local_operator.harness.peer_cycle_display import (
                CUSTOM_TYPE,
                MAX_SOURCE_IDS,
            )

            if custom_type == CUSTOM_TYPE:
                details = payload.get("details")
                if isinstance(details, dict):
                    roots = details.get("roots")
                    seats = [details.get("peer_id")]
                    if isinstance(roots, list) and 0 < len(roots) <= MAX_SOURCE_IDS:
                        seats += [root.get("parent_id") for root in roots if isinstance(root, dict)]
                    return make_row(
                        ordinal=ordinal,
                        offset=line_start,
                        end=line_end,
                        id=id_,
                        ts=ts,
                        kind="other",
                        display_seats=tuple(seat for seat in seats if isinstance(seat, str)),
                    )
        if custom_type == _ATTENTION_STARTED:
            details = payload.get("details")
            token = ""
            opener = ""
            input_count = 1
            if isinstance(details, dict):
                token = str(details.get("token", ""))
                opener = str(details.get("opener") or "")
                raw_count = details.get("input_count")
                if (
                    isinstance(raw_count, int)
                    and not isinstance(raw_count, bool)
                    and raw_count >= 1
                ):
                    input_count = raw_count
            return make_row(
                ordinal=ordinal,
                offset=line_start,
                end=line_end,
                id=id_,
                ts=ts,
                kind="start",
                token=token,
                opener=opener,
                input_count=input_count,
                condense_record=cond_rec,
                tail_fact_kind=tf_kind,
                has_valid_usage=valid_usage,
            )
        if custom_type == _COMPLETION_ATTENTION:
            details = payload.get("details")
            token = ""
            anchor = ""
            marker_kind: str | None = None
            eligible = True
            anchored = False
            if isinstance(details, dict):
                token = str(details.get("token", ""))
                kind = details.get("kind")
                marker_kind = str(kind) if kind is not None else None
                eligible = bool(details.get("eligible", True))
                # THE ANCHOR IS WHAT MAKES THE ROW RENDERABLE, so a run's
                # settlement cannot be read off the marker's kind alone: the
                # renderer returns a notice only for a marker carrying an anchor
                # string (``durableRecord``), and a marker without one paints
                # nothing at all — a boundary the client cannot see is not a
                # boundary.
                anchored = isinstance(details.get("anchor"), str)
                anchor = str(details.get("anchor") or "") if anchored else ""
            return make_row(
                ordinal=ordinal,
                offset=line_start,
                end=line_end,
                id=id_,
                ts=ts,
                kind="marker",
                anchor=anchor,
                token=token,
                marker_kind=marker_kind,
                eligible=eligible,
                terminal=anchored and marker_kind in _TERMINAL_MARKER_KINDS,
                condense_record=cond_rec,
                tail_fact_kind=tf_kind,
                has_valid_usage=valid_usage,
            )
    return make_row(
        ordinal=ordinal,
        offset=line_start,
        end=line_end,
        id=id_,
        ts=ts,
        kind="other",
        condense_record=cond_rec,
        tail_fact_kind=tf_kind,
        has_valid_usage=valid_usage,
    )


class _RowReader:
    """Streams a journal's complete rows from ``start_offset``.

    Reads in chunks and splits lines without copying a line more than once
    (``b"".join(parts)`` at the boundary), so a single huge row costs one pass;
    skip-eligible giant rows stop being materialised at
    :data:`_MAX_KEPT_LINE_BYTES` and only their head is kept.
    """

    def __init__(
        self,
        path: Path,
        start_offset: int,
        start_ordinal: int,
        *,
        stop_offset: int | None = None,
        display_seats: bool = False,
    ) -> None:
        self._path = path
        self._start_offset = start_offset
        self._stop_offset = stop_offset
        self._display_seats = display_seats
        self._next_ordinal = start_ordinal
        #: Complete rows yielded.
        self.rows = 0
        #: Byte offset just past the last complete row.
        self.last_end = start_offset
        #: Entry id of the last complete row (``""`` when it could not be read).
        self.last_id = ""
        #: Entry id of the first complete row.
        self.first_id = ""
        #: True when bytes beyond :attr:`last_end` did not form a complete line.
        self.torn = False
        #: Bytes read (the S1 spike's read-cost reading).
        self.input_bytes = 0
        #: The handle's own stat, taken after the read: what was SCANNED, rather
        #: than what the path says now (a concurrent replace lies about that).
        self.st: os.stat_result | None = None
        #: The handle's stat at open, for the replace detection below.
        self.st_open: os.stat_result | None = None

    def __iter__(self) -> Iterator[_Row]:
        with self._path.open("rb") as handle:
            self.st_open = os.fstat(handle.fileno())
            handle.seek(self._start_offset)
            line_start = self._start_offset
            line_len = 0
            parts: list[bytes] = []
            head = b""
            dropped = False
            # Per-ROW state, reset after each yield below: it has to exist before
            # the first row streams, which is why it is initialised here too.
            send_attr = False
            dropped_tool_call_id = ""
            dropped_tool_name = ""
            dropped_has_inline_media = False
            dropped_overlap = b""
            while True:
                if self._stop_offset is not None:
                    remaining = self._stop_offset - handle.tell()
                    if remaining <= 0:
                        break
                    chunk = handle.read(min(_CHUNK_BYTES, remaining))
                else:
                    chunk = handle.read(_CHUNK_BYTES)
                if not chunk:
                    break
                self.input_bytes += len(chunk)
                pos = 0
                while True:
                    newline = chunk.find(b"\n", pos)
                    if newline < 0:
                        piece = chunk[pos:]
                        if piece:
                            if len(head) < _ROW_HEAD_BYTES:
                                head = head + piece[: _ROW_HEAD_BYTES - len(head)]
                            line_len += len(piece)
                            if not dropped:
                                parts.append(piece)
                                if line_len > _MAX_KEPT_LINE_BYTES and _skip_eligible(head):
                                    send_attr = send_attr or _carries_send_marker(parts)
                                    if is_tool_head(head):
                                        joined = b"".join(parts)
                                        (
                                            dropped_tool_call_id,
                                            dropped_tool_name,
                                            dropped_has_inline_media,
                                        ) = _scan_dropped_tool_bytes(
                                            joined,
                                            tool_call_id=dropped_tool_call_id,
                                            tool_name=dropped_tool_name,
                                            has_inline_media=dropped_has_inline_media,
                                        )
                                        dropped_overlap = joined[-_DROPPED_SCAN_OVERLAP:]
                                    dropped = True
                                    parts.clear()
                            else:
                                if _SEND_MARKER in piece:
                                    send_attr = True
                                if is_tool_head(head):
                                    scan_buf = dropped_overlap + piece
                                    (
                                        dropped_tool_call_id,
                                        dropped_tool_name,
                                        dropped_has_inline_media,
                                    ) = _scan_dropped_tool_bytes(
                                        scan_buf,
                                        tool_call_id=dropped_tool_call_id,
                                        tool_name=dropped_tool_name,
                                        has_inline_media=dropped_has_inline_media,
                                    )
                                    dropped_overlap = scan_buf[-_DROPPED_SCAN_OVERLAP:]
                        break
                    piece = chunk[pos:newline]
                    pos = newline + 1
                    if piece:
                        if len(head) < _ROW_HEAD_BYTES:
                            head = head + piece[: _ROW_HEAD_BYTES - len(head)]
                        line_len += len(piece)
                        if not dropped:
                            parts.append(piece)
                            if line_len > _MAX_KEPT_LINE_BYTES and _skip_eligible(head):
                                send_attr = send_attr or _carries_send_marker(parts)
                                if is_tool_head(head):
                                    joined = b"".join(parts)
                                    (
                                        dropped_tool_call_id,
                                        dropped_tool_name,
                                        dropped_has_inline_media,
                                    ) = _scan_dropped_tool_bytes(
                                        joined,
                                        tool_call_id=dropped_tool_call_id,
                                        tool_name=dropped_tool_name,
                                        has_inline_media=dropped_has_inline_media,
                                    )
                                    dropped_overlap = joined[-_DROPPED_SCAN_OVERLAP:]
                                dropped = True
                                parts.clear()
                        else:
                            if _SEND_MARKER in piece:
                                send_attr = True
                            if is_tool_head(head):
                                scan_buf = dropped_overlap + piece
                                (
                                    dropped_tool_call_id,
                                    dropped_tool_name,
                                    dropped_has_inline_media,
                                ) = _scan_dropped_tool_bytes(
                                    scan_buf,
                                    tool_call_id=dropped_tool_call_id,
                                    tool_name=dropped_tool_name,
                                    has_inline_media=dropped_has_inline_media,
                                )
                                dropped_overlap = scan_buf[-_DROPPED_SCAN_OVERLAP:]
                    if dropped and is_tool_head(head):
                        # Preserve the real tool_name (with ``send_attr`` fallback for
                        # UI review round 2, M2) plus ``tool_call_id`` and inline
                        # base64 pin (R1-8).
                        tool_name_override = dropped_tool_name or (
                            CROSS_SESSION_TOOL_NAME if send_attr else ""
                        )
                    else:
                        tool_name_override = ""
                    row = _classify(
                        self._next_ordinal,
                        line_start,
                        line_start + line_len + 1,
                        head,
                        None if dropped else b"".join(parts),
                        dropped_tool_name=tool_name_override,
                        dropped_tool_call_id=dropped_tool_call_id if dropped else "",
                        dropped_has_inline_media=dropped_has_inline_media if dropped else False,
                        display_seats=self._display_seats,
                    )
                    self.rows += 1
                    self._next_ordinal += 1
                    # YIELD THE GIL, PERIODICALLY, BECAUSE THIS LOOP IS A THREAD
                    # ON THE SERVER'S OWN PROCESS (review/QA round 1, item 1): a
                    # cold scan of a large journal parses JSON back to back, and
                    # while it does, every other session's read on the same server
                    # waits behind it — measured at 322-674 ms of stall for
                    # another session's snapshot during a 118 MB scan. CPython
                    # releases the GIL on ``time.sleep``, so a zero-length sleep
                    # every ``_SCAN_YIELD_ROWS`` rows hands the loop its turn at a
                    # cost no reader can measure.
                    if self.rows % _SCAN_YIELD_ROWS == 0:
                        time.sleep(0)
                    self.last_end = row.end
                    self.last_id = row.id
                    if self.rows == 1:
                        self.first_id = row.id
                    yield row
                    line_start = self.last_end
                    line_len = 0
                    parts = []
                    head = b""
                    dropped = False
                    send_attr = False
                    dropped_tool_call_id = ""
                    dropped_tool_name = ""
                    dropped_has_inline_media = False
                    dropped_overlap = b""
            if line_len > 0:
                self.torn = True
            self.st = os.fstat(handle.fileno())


class _Replaced(Exception):
    """The journal was atomically replaced while it was being read."""


class _RunBuilder:
    """The open run a :class:`_Derivation` is filling, in mutable form.

    Split from :class:`RunRecord` because a run's counters are written once per
    tool row: rebuilding a frozen record per row would make the scan's cost
    proportional to the number of rows rather than the number of runs.
    """

    def __init__(
        self,
        *,
        opening_user_id: str,
        first_seq: int,
        start_ts: float,
        opened_with_user_row: bool,
        last_painter: str | None = None,
        saw_terminal: bool = False,
        saw_work: bool = False,
        last_work_seq: int = -1,
        key_id: str = "",
        worked_any: bool = False,
        cross_actions: int = 0,
        cross_worked: float = 0.0,
        action_count: int = 0,
        failed_count: int = 0,
        worked_seconds: float = 0.0,
        complete: bool = True,
        closing_answer_id: str = "",
    ) -> None:
        self.opening_user_id = opening_user_id
        #: The closing answer the REGION has seen so far, by the index's own
        #: per-turn rule (an assistant row with text in it; the last one wins).
        #: A carried run starts with none, so the region's own rows decide its
        #: answer — seeding it from the prefix's record pinned a run to the answer
        #: it had BEFORE the append that completed it.
        self.answer_id = ""
        self.closing_answer_id = closing_answer_id
        self.first_seq = first_seq
        self.last_seq = first_seq
        self.start_ts = start_ts
        self.end_ts = start_ts
        self.last_id = opening_user_id or ""
        self.action_count = action_count
        self.failed_count = failed_count
        self.worked_seconds = worked_seconds
        self.complete = complete
        self.last_painter = last_painter
        self.saw_terminal = saw_terminal
        self.saw_work = saw_work
        #: The region's last WORK row (F4's settlement test reads it); a carried
        #: run seeds it from the prefix so a marker older than the prefix's work
        #: stays older.
        self.last_work_seq = last_work_seq
        self.key_id = key_id
        self.worked_any = worked_any
        self.cross_actions = cross_actions
        self.cross_worked = cross_worked
        self.opened_with_user_row = opened_with_user_row

    def touch(self, row: _Row) -> None:
        self.last_seq = row.ordinal
        self.end_ts = row.ts
        self.last_id = row.id


def _clip_tail_facts(previous: dict[str, Any] | None, window_offset: int) -> dict[str, Any]:
    """Keep only tail-fact pointers strictly before ``window_offset`` for incremental scans."""
    if not isinstance(previous, dict) or window_offset <= 0:
        return default_tail_facts()
    out = default_tail_facts()
    for key in ("frontend_checkpoint", "spend", "usage"):
        val = previous.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 2 and val[1] <= window_offset:
            out[key] = [int(val[0]), int(val[1])]
            if key in ("frontend_checkpoint", "spend"):
                sval = previous.get(f"{key}_seq")
                if type(sval) is int and sval >= 0:
                    out[f"{key}_seq"] = sval
    raw_sel = previous.get("selection_ranges")
    if isinstance(raw_sel, list):
        out["selection_ranges"] = [
            [int(item[0]), int(item[1])]
            for item in raw_sel
            if isinstance(item, (list, tuple)) and len(item) == 2 and item[1] <= window_offset
        ]
    out["selection_complete"] = bool(previous.get("selection_complete", True))
    shrink_off = previous.get("last_shrink_offset")
    if isinstance(shrink_off, int) and shrink_off < window_offset:
        out["last_shrink_offset"] = shrink_off
    return out


@dataclass
class _TailDerivationState:
    """In-memory snapshot of ``_Derivation`` at EOF for O(appended) continuation.

    Lets incremental refresh over a long active trailing run (e.g. 2,000 rows /
    15 MB since the last user message) consume ONLY ``[previous.scan.offset, EOF)``
    while producing the exact same checkpoints, runs, condensed runs, and tail
    facts as re-reading from ``window_offset``.
    """

    window_offset: int
    window_rows: int
    offset: int
    rows: int
    run_cut_seq: int
    open_run: _RunBuilder | None
    prev_row: _Row | None
    closed_runs_in_window: list[RunRecord]
    users: list[_Row]
    user_ords: list[int]
    content: list[bool]
    last_row: list[_Row | None]
    last_text: list[str]
    answer_row: list[_Row | None]
    answer_text: list[str]
    starts: dict[str, int]
    start_ords: list[int]
    start_offsets: list[int]
    markers: list[tuple[int, str, str | None, bool]]
    last_start: tuple[int, int] | None
    last_start_le_user: tuple[int, int] | None
    last_user: tuple[int, int] | None
    last_marker: tuple[int, int] | None
    cond_closed_in_window: list[CondensedRunSummary]
    cond_rows: list[RawRunRow]
    cond_call_ops: dict[str, str]
    cond_call_intents: dict[str, str]
    cond_opens_with_user: bool
    cond_last_painter: CondenseRecord | None
    cond_saw_terminal: bool
    cond_saw_quiet_close: bool
    cond_saw_work: bool
    cond_last_work_seq: int
    cond_complete: bool
    emitted_tail_condensed: bool = False

    def restore(
        self,
        tail_facts: dict[str, Any],
        *,
        has_prior_condensed_runs: bool,
    ) -> "_Derivation":
        drv = _Derivation(
            prior_tail_facts=tail_facts,
            has_prior_condensed_runs=has_prior_condensed_runs,
        )
        drv.runs = list(self.closed_runs_in_window)
        drv._open_run = _shallow_copy(self.open_run) if self.open_run is not None else None
        drv._prev_row = self.prev_row
        drv.users = list(self.users)
        drv.user_ords = list(self.user_ords)
        drv.content = list(self.content)
        drv.last_row = list(self.last_row)
        drv.last_text = list(self.last_text)
        drv.answer_row = list(self.answer_row)
        drv.answer_text = list(self.answer_text)
        drv.starts = dict(self.starts)
        drv.start_ords = list(self.start_ords)
        drv.start_offsets = list(self.start_offsets)
        drv.markers = list(self.markers)
        drv._last_start = self.last_start
        drv._last_start_le_user = self.last_start_le_user
        drv._last_user = self.last_user
        drv._last_marker = self.last_marker
        drv._condensed_runs = list(self.cond_closed_in_window)
        drv._cond_rows = list(self.cond_rows)
        drv._cond_call_ops = dict(self.cond_call_ops)
        drv._cond_call_intents = dict(self.cond_call_intents)
        drv._cond_opens_with_user = self.cond_opens_with_user
        drv._cond_last_painter = self.cond_last_painter
        drv._cond_saw_terminal = self.cond_saw_terminal
        drv._cond_saw_quiet_close = self.cond_saw_quiet_close
        drv._cond_saw_work = self.cond_saw_work
        drv._cond_last_work_seq = self.cond_last_work_seq
        drv._cond_complete = self.cond_complete
        return drv


def _suffix_cut_desc(items: list[Any], predicate: Callable[[Any], bool]) -> int:
    """Return index of the first item from the tail satisfying ``predicate``."""
    idx = len(items)
    while idx > 0 and predicate(items[idx - 1]):
        idx -= 1
    return idx


def _watermark_for(
    window_offset: int,
    window_rows: int,
    total_rows: int,
    end_offset: int,
    tail_state: _TailDerivationState | None,
) -> tuple[int | None, int | None]:
    if (
        tail_state is not None
        and total_rows - window_rows >= _LONG_RUN_WINDOW_ROWS
        and end_offset > window_offset
    ):
        return end_offset, total_rows
    return None, None


class _Derivation:
    """Accumulates the scan's raw facts and derives checkpoints and docs."""

    def __init__(
        self,
        carry: RunRecord | None = None,
        *,
        prior_tail_facts: dict[str, Any] | None = None,
        has_prior_condensed_runs: bool = False,
    ) -> None:
        # THE CARRIED RUN (see ``_scan_incremental``): an incremental scan
        # re-derives from a resume window, and a steered run can straddle that
        # window — its opening user row lies above it while the window sits on
        # the steer's own ``attention_started``. The prefix's record is handed in
        # as the OPEN run so the region's rows continue it instead of opening a
        # second head-cut run beside it, which would state half a count twice.
        self.runs: list[RunRecord] = []
        self._open_run: _RunBuilder | None = None
        self._prev_row: _Row | None = None
        if carry is not None:
            self._open_run = _RunBuilder(
                opening_user_id=carry.opening_user_id,
                closing_answer_id=carry.closing_answer_id,
                first_seq=carry.first_seq,
                start_ts=carry.start_ts,
                opened_with_user_row=carry.opened_with_user_row,
                last_painter=carry.last_painter,
                saw_terminal=carry.saw_terminal,
                saw_work=carry.saw_work,
                last_work_seq=carry.last_work_seq,
                key_id=carry.key_id,
                worked_any=carry.worked_any,
                cross_actions=carry.cross_actions,
                cross_worked=carry.cross_worked,
                action_count=carry.action_count,
                failed_count=carry.failed_count,
                worked_seconds=carry.worked_seconds,
                complete=carry.complete,
            )
            self._open_run.last_seq = carry.last_seq
            self._open_run.end_ts = carry.end_ts
            self._open_run.last_id = carry.last_id
        # Tail-fact byte-range pointers maintained incrementally for cold-open proofs
        self.tail_facts: dict[str, Any] = (
            dict(prior_tail_facts) if prior_tail_facts is not None else default_tail_facts()
        )
        if "selection_ranges" in self.tail_facts:
            self.tail_facts["selection_ranges"] = list(self.tail_facts["selection_ranges"])
        # Condensed run projection accumulator (mirrors desktop `walkTurns` closure rules)
        self._condensed_runs: list[CondensedRunSummary] = []
        self._has_prior_condensed_runs = has_prior_condensed_runs
        self._cond_rows: list[RawRunRow] = []
        self._cond_call_ops: dict[str, str] = {}
        self._cond_call_intents: dict[str, str] = {}
        self._cond_opens_with_user = False
        self._cond_last_painter: CondenseRecord | None = None
        self._cond_saw_terminal = False
        self._cond_saw_quiet_close = False
        self._cond_saw_work = False
        self._cond_last_work_seq = -1
        self._cond_complete = True
        self._cond_pending_invocation_start = False
        self.users: list[_Row] = []
        self.user_ords: list[int] = []
        self.messages: list[MessageDoc] = []
        self.starts: dict[str, int] = {}
        self.start_ords: list[int] = []
        self.start_offsets: list[int] = []
        self.markers: list[tuple[int, str, str | None, bool]] = []
        self.content: list[bool] = []
        self.last_row: list[_Row | None] = []
        self.last_text: list[str] = []
        self.answer_row: list[_Row | None] = []
        self.answer_text: list[str] = []
        self._last_start: tuple[int, int] | None = None
        self._last_start_le_user: tuple[int, int] | None = None
        self._last_user: tuple[int, int] | None = None
        self._last_marker: tuple[int, int] | None = None

    def _cond_closed(self) -> bool:
        """Exact desktop ``walkTurns`` closure predicate for condensed run boundaries."""
        if not self._cond_rows:
            return True
        settled_tail = (
            self._cond_last_painter is not None
            and self._cond_last_painter.kind == "assistant"
            and not self._cond_last_painter.streaming
            and not self._cond_last_painter.calls_tools
        )
        nothing_has_run_yet = (not self._cond_opens_with_user) and (not self._cond_saw_work)
        return (
            self._cond_saw_terminal
            or self._cond_saw_quiet_close
            or settled_tail
            or nothing_has_run_yet
        )

    def _flush_condensed_run(self, *, is_tail_run: bool, settled: bool) -> None:
        if not self._cond_rows:
            return
        older = self._has_prior_condensed_runs or bool(self._condensed_runs)
        summary = project_run(
            self._cond_rows,
            settled=settled,
            is_tail_run=is_tail_run,
            older_rows_exist=older,
            complete=self._cond_complete,
        )
        if summary is not None:
            self._condensed_runs.append(summary)
        self._cond_rows = []
        self._cond_call_ops.clear()
        self._cond_call_intents.clear()
        self._cond_opens_with_user = False
        self._cond_last_painter = None
        self._cond_saw_terminal = False
        self._cond_saw_quiet_close = False
        self._cond_saw_work = False
        self._cond_last_work_seq = -1
        self._cond_complete = True
        self._cond_pending_invocation_start = False

    def seed_condensed_row(self, row: _Row) -> None:
        """Feed one pre-window row from a straddling run into the condensed accumulator."""
        self._track_condensed_run(row)

    def _track_condensed_run(self, row: _Row) -> None:
        if row.kind == "start":
            if row.opener == "job_result":
                target = find_preceding_job_result_raw_index(
                    self._cond_rows, max_back=row.input_count
                )
                if target is not None:
                    prev_item = self._cond_rows[target]
                    assert prev_item.record is not None
                    self._cond_rows[target] = replace(
                        prev_item, record=replace(prev_item.record, invocation_start=True)
                    )
                    self._cond_pending_invocation_start = False
                    return
            self._cond_pending_invocation_start = True
            return
        rec = row.condense_record
        if rec is None:
            return
        if self._cond_pending_invocation_start:
            if is_invocation_user_clear(rec):
                self._cond_pending_invocation_start = False
            elif is_invocation_start_candidate(rec):
                rec = replace(rec, invocation_start=True)
                self._cond_pending_invocation_start = False
        if row.declared_call_ops:
            self._cond_call_ops.update(row.declared_call_ops)
        if row.declared_call_intents:
            self._cond_call_intents.update(row.declared_call_intents)
        if rec.kind == "tool":
            patched_op = (
                self._cond_call_ops[rec.tool_call_id]
                if (not rec.tool_op and rec.tool_call_id in self._cond_call_ops)
                else rec.tool_op
            )
            # Match durable_record_from_entry precedence: assistant tool_calls["i"]
            # overrides any fallback intent carried on the tool row itself.
            patched_intent = (
                self._cond_call_intents[rec.tool_call_id]
                if rec.tool_call_id in self._cond_call_intents
                else rec.intent
            )
            if patched_op != rec.tool_op or patched_intent != rec.intent:
                rec = replace(rec, tool_op=patched_op, intent=patched_intent)

        raw_item = RawRunRow(
            seq=row.ordinal,
            entry_id=row.id,
            ts_s=row.ts,
            record=rec,
            declared_call_ids=row.declared_call_ids,
        )

        if rec.kind == "user":
            if not self._cond_rows or self._cond_closed():
                self._flush_condensed_run(is_tail_run=False, settled=True)
                self._cond_opens_with_user = True
            self._cond_rows.append(raw_item)
            return

        if not self._cond_rows:
            self._cond_opens_with_user = False
        self._cond_rows.append(raw_item)
        if row.body_dropped:
            self._cond_complete = False
        if paints_something(rec) and not is_statement_row(rec):
            self._cond_last_painter = rec
        if is_terminal_marker(rec):
            self._cond_saw_terminal = True
        if is_quiet_turn_close(rec):
            self._cond_saw_quiet_close = True
        if rec.kind in ("tool", "assistant"):
            self._cond_saw_work = True
            self._cond_last_work_seq = row.ordinal

    def _track_tail_facts(self, row: _Row) -> None:
        tf = row.tail_fact_kind
        if tf == "frontend_checkpoint":
            self.tail_facts["frontend_checkpoint"] = [row.offset, row.end]
            self.tail_facts["frontend_checkpoint_seq"] = row.ordinal
        elif tf == "spend":
            self.tail_facts["spend"] = [row.offset, row.end]
            self.tail_facts["spend_seq"] = row.ordinal
        elif tf == "selected_model":
            ranges = self.tail_facts["selection_ranges"]
            # Maintain a sliding window of the NEWEST ``_MAX_TRACKED_SELECTION_RANGES``
            # entries (evicting oldest on overflow) and mark ``selection_complete=False``
            # so cold-tail readers never resolve stale switches from truncated history.
            if len(ranges) >= _MAX_TRACKED_SELECTION_RANGES:
                del ranges[: len(ranges) - _MAX_TRACKED_SELECTION_RANGES + 1]
                self.tail_facts["selection_complete"] = False
            ranges.append([row.offset, row.end])
        elif tf == "shrink":
            self.tail_facts["usage"] = None
            self.tail_facts["last_shrink_offset"] = row.offset
        if row.has_valid_usage and tf != "shrink":
            self.tail_facts["usage"] = [row.offset, row.end]

    def emit_condensed_runs(
        self,
        *,
        prior_condensed_runs: list[CondensedRunSummary] | None = None,
        prior_mega_tail: tuple[int, CondensedRunSummary] | None = None,
    ) -> list[CondensedRunSummary]:
        """Finalize the tail condensed run and return all condensed runs in order."""
        if self._cond_rows:
            if (
                prior_mega_tail is not None
                and not self._condensed_runs
                and len(self._cond_rows) >= prior_mega_tail[0] > 0
                and len(self._cond_rows) > MAX_CONDENSED_SINGLE_RUN_ROWS
            ):
                prev_len, prev_summary = prior_mega_tail
                self._condensed_runs.append(
                    extend_uncollapsed_mega_run(prev_summary, self._cond_rows[prev_len:])
                )
                self._cond_rows = []
                return list(prior_condensed_runs or []) + self._condensed_runs
            resolvable = [ordinal for ordinal, token, _, _ in self.markers if token in self.starts]
            last_marker_ordinal = resolvable[-1] if resolvable else -1
            last_start_ordinal = max(self.starts.values(), default=-1)
            first_seq = self._cond_rows[0].seq
            if last_start_ordinal >= 0 or last_marker_ordinal >= 0:
                tail_settled = (
                    last_marker_ordinal > last_start_ordinal
                    and last_marker_ordinal >= self._cond_last_work_seq
                    and last_marker_ordinal >= first_seq
                )
            else:
                # Legacy / markerless journal: settled iff the tail run closed cleanly
                # (settled non-tool-calling assistant, quiet close, or terminal marker).
                tail_settled = self._cond_closed() and self._cond_saw_work
            self._flush_condensed_run(is_tail_run=True, settled=tail_settled)
        return list(prior_condensed_runs or []) + self._condensed_runs

    def _run_closed(self) -> bool:
        """The client's closure test, evaluated as its own ``walkTurns`` does.

        Three arms, and the desktop's module comment is the authority for each:
        a TERMINAL marker seen since the run opened; a tail whose last painting
        row is a settled assistant row (``settledTail`` — every durable row is
        settled by construction, so that is "the last painter is an assistant");
        and an EMPTY PREAMBLE, a run that opened off a non-user row and has done
        no work of its own, which cannot be steered into.
        """
        run = self._open_run
        if run is None:
            return True
        return (
            run.saw_terminal
            or run.last_painter == "assistant"
            or (not run.opened_with_user_row and not run.saw_work)
        )

    def _open_head_cut_run(self, row: _Row) -> _RunBuilder:
        """Start a run whose head is not in the rows being read."""
        return _RunBuilder(
            opening_user_id="",
            first_seq=row.ordinal,
            start_ts=row.ts,
            opened_with_user_row=False,
        )

    def _ensure_run(self, row: _Row) -> _RunBuilder:
        if self._open_run is None:
            self._open_run = self._open_head_cut_run(row)
        return self._open_run

    def consume(self, row: _Row) -> None:
        kind = row.kind
        self._track_tail_facts(row)
        self._track_condensed_run(row)
        self._track_run(row)
        self._prev_row = row
        if kind == "user":
            self.users.append(row)
            self.user_ords.append(row.ordinal)
            self.content.append(False)
            self.last_row.append(None)
            self.last_text.append("")
            self.answer_row.append(None)
            self.answer_text.append("")
            self._last_user = (row.offset, row.ordinal)
            self._last_start_le_user = self._last_start
            self.messages.append(
                MessageDoc(
                    id=row.id,
                    ts=row.ts,
                    role="user",
                    text=row.text[:DOC_TEXT_CAP],
                    injected=False,
                    seq=row.ordinal,
                )
            )
            return
        if kind == "assistant":
            self.messages.append(
                MessageDoc(
                    id=row.id,
                    ts=row.ts,
                    role="assistant",
                    text=row.text[:DOC_TEXT_CAP],
                    injected=False,
                    seq=row.ordinal,
                )
            )
        elif kind == "inject":
            # Injected rows are conversation INPUTS and stay searchable; the
            # find slice demotes them by ``injected`` and drops the hidden
            # cross-session ones by ``custom_type``. Role is "user" because the
            # wire's role vocabulary is user|agent and these are not the agent.
            self.messages.append(
                MessageDoc(
                    id=row.id,
                    ts=row.ts,
                    role="user",
                    text=row.text[:DOC_TEXT_CAP],
                    injected=True,
                    seq=row.ordinal,
                    custom_type=row.custom_type,
                )
            )
        elif kind == "start":
            self.starts[row.token] = row.ordinal
            self.start_ords.append(row.ordinal)
            self.start_offsets.append(row.offset)
            self._last_start = (row.offset, row.ordinal)
            return
        elif kind == "marker":
            self.markers.append((row.ordinal, row.token, row.marker_kind, row.eligible))
            self._last_marker = (row.offset, row.ordinal)
            return
        # Span content: any message row that is not the opening user row. Rows
        # before the first user checkpoint belong to no span (pre-mechanism
        # history and admission scaffolding both look like this).
        if kind in ("assistant", "tool", "inject") and self.users:
            index = len(self.users) - 1
            self.content[index] = True
            self.last_row[index] = row
            if row.text:
                self.last_text[index] = row.text
            # The completion target rule (QA round 1's Q1 ruling): a turn
            # closes on its last ASSISTANT row with non-empty content — the
            # ``closingAnswerId`` semantics D1 cites — and only falls back to
            # the last message row when the turn has no answer. Tracked here,
            # not at emit time, because the region is re-derived on every
            # incremental refresh.
            if kind == "assistant" and row.text:
                self.answer_row[index] = row
                self.answer_text[index] = row.text

    def _track_run(self, row: _Row) -> None:
        """The run partition, in the client's own unit (see :class:`RunRecord`).

        A user row OPENS a run when no run is open or the open one is closed;
        otherwise it is a steer and the run keeps its identity — which is why the
        identity of a steered run is its FIRST user row and its count is the
        whole steered span.
        """
        kind = row.kind
        if kind == "user":
            if self._open_run is None or self._run_closed():
                self._close_run()
                self._open_run = _RunBuilder(
                    opening_user_id=row.id,
                    first_seq=row.ordinal,
                    start_ts=row.ts,
                    opened_with_user_row=True,
                )
            else:
                self._open_run.touch(row)
            return
        if kind in ("start", "other"):
            # NEITHER KIND IS A RECORD THE CLIENT EVER SEES, so neither may open a
            # run NOR extend one. ``attention_started`` is dropped by the
            # renderer's projection and ``other`` is where harness chrome, prune
            # markers and unknown types land. Two failures came from treating
            # them as rows: opening a run on a leading ``attention_started``
            # produced an empty head-cut run at the top of every journal (a fact
            # entry with no rows, no count and no identity), and TOUCHING a run
            # with a young run's start row made the next run's marker resolve
            # against the previous run's span.
            return
        run = self._ensure_run(row)
        run.touch(row)
        # THE CLIENT'S KEY, tracked on every record it keys: a tool result is
        # ``tool:<call_id>``, a marker notice ``prov-<token>``, anything else its
        # entry id (``transcript-reducer.ts:2838``, ``:2979``).
        if kind == "tool":
            run.key_id = f"tool:{row.tool_call_id}" if row.tool_call_id else row.id
        elif kind == "marker":
            # THE PRODUCER'S OWN ANCHOR (QA round 2, Q5): ``attention.py`` names
            # the record ``completion-<token>`` and that is the id the desktop's
            # reducer keys it by, so it is what a run's facts must be published
            # under. ``prov-<token>`` was a spelling invented here; a client never
            # derived it, so on a head-cut interrupted run — the case Q2 exists
            # for — the fact matched nothing and the bar kept its loaded span.
            run.key_id = row.anchor or (f"prov-{row.token}" if row.token else "")
        elif row.id:
            run.key_id = row.id
        if kind in ("assistant", "tool"):
            run.saw_work = True
            run.last_work_seq = row.ordinal
        if kind == "assistant" and row.text:
            # ``paintsSomething``: an assistant row paints only with text in it,
            # so an empty one is not the run's last painter.
            run.last_painter = "assistant"
            run.answer_id = row.id
        elif kind == "tool":
            run.last_painter = "tool"
            run.action_count += 1
            if row.body_dropped:
                # The row counts as an action (the head names the role); what is
                # inside it — a failure, a duration — is unknowable, and the run
                # says so rather than reporting an exact-looking number.
                run.complete = False
            else:
                if _tool_failure(row):
                    run.failed_count += 1
                if row.duration_s is not None:
                    run.worked_seconds += row.duration_s
                    # The client states ``null``, never ``0s``, for a run that
                    # reported no figure at all (``workedSeconds``), so whether
                    # anything reported one is part of the fact.
                    run.worked_any = True
            # THE CROSS-SESSION SPLIT IS OUTSIDE THE ``body_dropped`` TEST (UI
            # review round 2, M2): the desktop hides the ROW, not its body, so a
            # ``send`` whose body the strip removed is still an action the client
            # subtracts. Counting it only when the body survived left the
            # subtraction one short and a hidden action in the bar.
            if row.tool_name == CROSS_SESSION_TOOL_NAME:
                run.cross_actions += 1
                if row.duration_s is not None:
                    run.cross_worked += row.duration_s
        if row.terminal:
            run.saw_terminal = True

    def _close_run(self) -> None:
        """Finalise the open run with the span it actually accumulated.

        NOT extended to "the row before the next user row". A run's span is the
        rows TOUCHED while it was open, and the row between a run's last record
        and the next user row belongs to the NEXT run — a young run's
        ``attention_started`` sits exactly there. Extending the span made one run
        own the next run's start row, which the resolution floor then mis-bound,
        and it is why the span is stated as rows touched rather than as an
        interval between two user rows.
        """
        run = self._open_run
        if run is None:
            return
        self.runs.append(
            RunRecord(
                opening_user_id=run.opening_user_id,
                closing_answer_id=run.closing_answer_id,
                last_id=run.last_id,
                first_seq=run.first_seq,
                last_seq=run.last_seq,
                start_ts=run.start_ts,
                end_ts=run.end_ts,
                action_count=run.action_count,
                failed_count=run.failed_count,
                worked_seconds=run.worked_seconds,
                # Settled and outcome are decided in ``emit``, where every
                # marker of the region is in hand: a run's closure can be
                # proven by a marker that arrived after its last row.
                settled=False,
                outcome=None,
                complete=run.complete,
                answer_id=run.answer_id,
                key_id=run.key_id,
                worked_any=run.worked_any,
                cross_actions=run.cross_actions,
                cross_worked=run.cross_worked,
                last_work_seq=run.last_work_seq,
                last_painter=run.last_painter,
                saw_terminal=run.saw_terminal,
                saw_work=run.saw_work,
                opened_with_user_row=run.opened_with_user_row,
            )
        )
        self._open_run = None

    def window(self) -> tuple[int, int]:
        """The ``(offset, ordinal)`` the next append must re-derive from.

        Backs up from the rewind user to the START of its run when one exists:
        the region must contain the start row itself or the first re-derived
        turn's marker resolves against nothing and its outcome is dropped on
        every append (review round 1, BLOCKER-1).
        """
        anchor = (
            self._last_start_le_user or self._last_user or self._last_start or self._last_marker
        )
        if anchor is None:
            return (0, 0)
        rewind = bisect_right(self.user_ords, anchor[1]) - 1
        if rewind >= 0:
            user = self.users[rewind]
            index = bisect_right(self.start_ords, user.ordinal) - 1
            if index >= 0:
                return (self.start_offsets[index], self.start_ords[index])
            return (user.offset, user.ordinal)
        return anchor

    def snapshot_tail(
        self,
        window_offset: int,
        window_rows: int,
        total_rows: int,
        end_offset: int,
    ) -> _TailDerivationState | None:
        """Capture active window state before ``emit()`` closes the open run.

        Skips runs that straddle ``window_rows`` (steered turns whose opening
        user row sits above the rewind window) so those keep the standard
        ``carry`` re-derivation path verbatim.
        """
        if self._open_run is not None and self._open_run.first_seq < window_rows:
            return None
        # Note: an open condensed run (``self._cond_rows``) IS permitted to start
        # before ``window_rows`` — ``cond_rows`` holds the full active run in memory
        # and ``_scan_incremental`` drops the single tentative trailing emitted
        # condensed run via ``emitted_tail_condensed`` before re-emitting it.
        u_idx = bisect_right(self.user_ords, window_rows - 1)
        s_idx = bisect_right(self.start_ords, window_rows - 1)
        m_cut = _suffix_cut_desc(self.markers, lambda m: m[0] >= window_rows)
        r_cut = _suffix_cut_desc(self.runs, lambda r: r.last_seq >= window_rows)
        c_cut = _suffix_cut_desc(self._condensed_runs, lambda cr: cr.last_seq >= window_rows)
        if s_idx == 0:
            starts_slice = dict(self.starts)
        else:
            starts_slice = {tok: o for tok, o in self.starts.items() if o >= window_rows}
        last_start = (
            self._last_start
            if self._last_start is not None and self._last_start[1] >= window_rows
            else None
        )
        last_start_le_user = (
            self._last_start_le_user
            if self._last_start_le_user is not None and self._last_start_le_user[1] >= window_rows
            else None
        )
        last_user = (
            self._last_user
            if self._last_user is not None and self._last_user[1] >= window_rows
            else None
        )
        last_marker = (
            self._last_marker
            if self._last_marker is not None and self._last_marker[1] >= window_rows
            else None
        )
        return _TailDerivationState(
            window_offset=window_offset,
            window_rows=window_rows,
            offset=end_offset,
            rows=total_rows,
            run_cut_seq=window_rows,
            open_run=_shallow_copy(self._open_run) if self._open_run is not None else None,
            prev_row=self._prev_row,
            closed_runs_in_window=list(self.runs[r_cut:]),
            users=list(self.users[u_idx:]),
            user_ords=list(self.user_ords[u_idx:]),
            content=list(self.content[u_idx:]),
            last_row=list(self.last_row[u_idx:]),
            last_text=list(self.last_text[u_idx:]),
            answer_row=list(self.answer_row[u_idx:]),
            answer_text=list(self.answer_text[u_idx:]),
            starts=starts_slice,
            start_ords=list(self.start_ords[s_idx:]),
            start_offsets=list(self.start_offsets[s_idx:]),
            markers=list(self.markers[m_cut:]),
            last_start=last_start,
            last_start_le_user=last_start_le_user,
            last_user=last_user,
            last_marker=last_marker,
            cond_closed_in_window=list(self._condensed_runs[c_cut:]),
            cond_rows=list(self._cond_rows),
            cond_call_ops=dict(self._cond_call_ops),
            cond_call_intents=dict(self._cond_call_intents),
            cond_opens_with_user=self._cond_opens_with_user,
            cond_last_painter=self._cond_last_painter,
            cond_saw_terminal=self._cond_saw_terminal,
            cond_saw_quiet_close=self._cond_saw_quiet_close,
            cond_saw_work=self._cond_saw_work,
            cond_last_work_seq=self._cond_last_work_seq,
            cond_complete=self._cond_complete,
        )

    def emit(
        self,
        *,
        prior_checkpoints: list[Checkpoint],
        prior_messages: list[MessageDoc],
        turn_base: int,
        prior_runs: list[RunRecord] | None = None,
    ) -> tuple[list[Checkpoint], list[MessageDoc], list[RunRecord]]:
        """Derive this region's checkpoints, docs and runs, merged behind the priors."""
        outcomes: dict[int, str | None] = {}
        for ordinal, token, marker_kind, eligible in self.markers:
            start = self.starts.get(token)
            if start is None:
                continue
            # The LAST user checkpoint in [start, marker]; see S3 note 1.
            index = bisect_right(self.user_ords, ordinal) - 1
            if index < 0 or self.user_ords[index] < start:
                continue
            if marker_kind == "closed":
                # A NEUTRAL CLOSURE (v2 directive, 2026-09-29, session
                # 23fc556c3799) is INERT for the rail: it records that a
                # zero-work follow-up run ended after the previous turn's
                # output was delivered, so it may neither claim the tick
                # (``closed`` is not a rail outcome) nor CLEAR it — the
                # earlier ``complete`` marker for the same turn must stand,
                # which is exactly the masking this fix exists to stop.
                continue
            if marker_kind == "retired":
                # RETIRE-FOR-BUILD (2026-09-29): the rail's vocabulary is
                # frozen (``CheckpointOutcome``), so the kind is normalized to
                # an EXISTING cut value — and ``interrupted`` (CircleSlash,
                # warning) is the honest one: ``error`` is the failure framing
                # this arm exists to remove, while the warning slash is the
                # rail's "cut short" mark and matches the row's own warning
                # tier. Eligibility keeps its usual no-claim rule below.
                marker_kind = OUTCOME_INTERRUPTED
            outcomes[index] = marker_kind if eligible else None

        # Only markers bound to a run by token count as evidence: an orphan
        # marker (no ``attention_started``) cannot say a run ended, and the tail
        # rule below leans on that (S3 note 1's token discipline).
        resolvable = [ordinal for ordinal, token, _, _ in self.markers if token in self.starts]
        last_marker_ordinal = resolvable[-1] if resolvable else -1
        last_start_ordinal = max(self.starts.values(), default=-1)
        tail = len(self.users) - 1

        checkpoints = list(prior_checkpoints)
        for index, user in enumerate(self.users):
            checkpoints.append(
                Checkpoint(
                    id=user.id,
                    kind=KIND_USER,
                    turn=turn_base + index + 1,
                    ts=user.ts,
                    seq=user.ordinal,
                    text=_flatten(user.text, CHECKPOINT_TEXT_CAP),
                    outcome=None,
                )
            )
            if not self.content[index]:
                continue
            # The completion TARGET: the turn's closing answer row, falling
            # back to its last message row only when there is no answer (the
            # Q1 ruling above; ``text`` follows the same row).
            answer = self.answer_row[index]
            closing = answer if answer is not None else self.last_row[index]
            if closing is None:
                continue
            closing_text = self.answer_text[index] if answer is not None else self.last_text[index]
            if index in outcomes:
                outcome = outcomes[index]
            elif index == tail and not (
                last_marker_ordinal > last_start_ordinal and last_marker_ordinal >= user.ordinal
            ):
                # No marker resolves the live tail and no newer settled run
                # followed it: the rail draws an in-progress dot (S3 note 2).
                outcome = OUTCOME_OPEN
            else:
                outcome = None
            checkpoints.append(
                Checkpoint(
                    id=closing.id,
                    kind=KIND_COMPLETION,
                    turn=turn_base + index + 1,
                    ts=closing.ts,
                    seq=closing.ordinal,
                    text=_flatten(closing_text, CHECKPOINT_TEXT_CAP),
                    outcome=outcome,
                )
            )
        return (
            checkpoints,
            list(prior_messages) + self.messages,
            self._emit_runs(prior_runs or [], last_marker_ordinal, last_start_ordinal),
        )

    def _emit_runs(
        self,
        prior_runs: list[RunRecord],
        last_marker_ordinal: int,
        last_start_ordinal: int,
    ) -> list[RunRecord]:
        """Close the open run and decide every run's settlement and outcome.

        DECIDED HERE RATHER THAN AT ``_close_run`` because a run's closure can be
        proven by a row that arrives after its own last row: a run whose last row
        is a tool call is closed by the marker that lands when the turn finishes,
        and a record emitted the moment the run stopped growing would keep
        calling that run live for the rest of the journal's life.
        """
        self._close_run()
        runs = list(prior_runs) + self.runs
        carried = len(prior_runs)
        out: list[RunRecord] = []
        for position, run in enumerate(runs):
            is_tail = position == len(runs) - 1
            outcome: str | None = None
            if position < carried and run.settled and not is_tail:
                # A SETTLED PRIOR RUN'S OUTCOME IS FINAL, and this region cannot
                # recompute it. ``_scan_incremental`` keeps only runs whose last
                # row lies above the re-derived region, so their markers and
                # ``attention_started`` rows were consumed by an EARLIER scan and
                # are absent from ``self.markers``/``self.starts``: recomputing
                # here resolved nothing and overwrote every settled run's
                # error/complete with None after any append (measured on a real
                # journal: error,error,complete -> None,None,None) until a full
                # rescan. Settled means the earlier scan already decided the
                # outcome from every marker inside the run's own rows, and a kept
                # run gains no rows, so the stored value is what a full scan
                # derives -- PROVIDED the earlier scan derived it correctly. A run
                # frozen right after an imperfect recompute (from an unsettled
                # tail whose start lay outside that scan's window) keeps that
                # scan's ``None`` until a full rescan: the freeze makes the earlier
                # error sticky rather than self-healing on the next append. Not a
                # regression -- the pre-freeze code never healed it either (#3032
                # review M2: 36 of 4,881 measured steps). An UNSETTLED kept run is
                # the previous scan's open tail (a user-less hub/wake run the
                # window moved past): its stored
                # ``open`` is provisional and its closing marker may sit in this
                # region, so it keeps the recompute below. The tail is excluded
                # defensively: a region with no run of its own leaves a kept run
                # as the tail, and that one must still take the open-tail rule.
                out.append(run)
                continue
            # The run before this one: a marker's ``attention_started`` is written
            # BEFORE its user row, so the start row legitimately lies ABOVE the
            # run's opening user row — requiring ``start >= first_seq`` dropped
            # every outcome for every run whose marker resolved normally. What
            # proves the binding is that the start sits inside this run and not
            # inside the previous one.
            floor = runs[position - 1].last_seq if position > 0 else -1
            for ordinal, token, marker_kind, eligible in self.markers:
                if ordinal < run.first_seq or ordinal > run.last_seq:
                    continue
                start = self.starts.get(token)
                if start is None or start <= floor or start > ordinal:
                    continue
                if marker_kind == "closed":
                    # The neutral closure: the run is over with no outcome to
                    # state, exactly as the checkpoint rule reads it.
                    continue
                if marker_kind == "retired":
                    marker_kind = OUTCOME_INTERRUPTED
                outcome = marker_kind if eligible else None
            # F4: THE TAIL RUN IS SETTLED ONLY WHEN NOTHING CAN JOIN IT ANY
            # MORE, which is stricter than "a marker resolved it once". A run
            # that is resolved and then CONTINUED without a user row — a wake,
            # hub or peer follow-up — keeps the same identity here and in the
            # client's ``walkTurns``, so a count stated for it would move on
            # every row that lands afterwards: reproduced as a run reported
            # ``settled: true, actions: 1`` and then ``actions: 3`` with the
            # same key, after a wake turn appended to it. The rail's own
            # open-tail rule is the test — the newest resolvable marker must be
            # newer than the newest ``attention_started`` AND newer than the
            # run's last WORK row — and a run that fails it is stated as LIVE
            # with no outcome and, on the wire, no counts, so a client keeps
            # its own fold for it rather than trusting a number about to
            # change.
            # A marker bound to the run above is not enough for the TAIL: the
            # region can hold a marker whose work continued afterwards, and the
            # decision must not depend on which loop proved what.
            settled = not is_tail
            if is_tail:
                settled = (
                    last_marker_ordinal > last_start_ordinal
                    and last_marker_ordinal >= run.last_work_seq
                    and last_marker_ordinal >= run.first_seq
                )
                if not settled:
                    outcome = OUTCOME_OPEN
            closing = run.answer_id or run.closing_answer_id
            if not closing:
                closing = self._run_answer_id(run)
            out.append(
                RunRecord(
                    opening_user_id=run.opening_user_id,
                    closing_answer_id=closing,
                    last_id=run.last_id,
                    first_seq=run.first_seq,
                    last_seq=run.last_seq,
                    start_ts=run.start_ts,
                    end_ts=run.end_ts,
                    action_count=run.action_count,
                    failed_count=run.failed_count,
                    worked_seconds=run.worked_seconds,
                    # A RUN THAT IS NOT THE TAIL IS OVER, whatever marker it has:
                    # the next user row closed it (that is what makes it not the
                    # tail), and only the LAST run can still grow. This is the
                    # same rule the checkpoints state for the rail's tail turn,
                    # applied to the unit the bar is drawn over.
                    settled=settled,
                    outcome=outcome,
                    complete=run.complete,
                    answer_id=run.answer_id,
                    key_id=run.key_id,
                    worked_any=run.worked_any,
                    cross_actions=run.cross_actions,
                    cross_worked=run.cross_worked,
                    last_work_seq=run.last_work_seq,
                    last_painter=run.last_painter,
                    saw_terminal=run.saw_terminal,
                    saw_work=run.saw_work,
                    opened_with_user_row=run.opened_with_user_row,
                )
            )
        return out

    def _run_answer_id(self, run: RunRecord) -> str:
        """The id the client would elect as this run's closing answer.

        The COMPLETION CHECKPOINT's own rule — the turn's answer row
        (``answer_row``), or its last message row when the turn has no answer —
        and it lives here rather than in the wire layer so the two cannot drift:
        a run's ``closing_answer_id`` is the id the client's own bar keys on.
        """
        low = bisect_right(self.user_ords, run.first_seq - 1)
        high = bisect_right(self.user_ords, run.last_seq)
        for index in range(high - 1, low - 1, -1):
            if not self.content[index]:
                continue
            answer = self.answer_row[index]
            if answer is not None:
                return answer.id
        return ""


def _flatten(text: str, limit: int) -> str:
    """Collapse whitespace and cap — the display-text rule for checkpoints."""
    return " ".join(text.split())[:limit]


def _verify_tail(path: Path, end: int, last_id: str) -> bool:
    """Whether the row ending at ``end`` is still the one recorded.

    The append-only cheap check: the last scanned row must still end exactly at
    the recorded coverage end and still parse to ``last_id``. A failure (or a row
    larger than :data:`_TAIL_VERIFY_LIMIT`) means the file cannot be trusted as a
    prefix of what is there now, and the caller rescans.
    """
    if end <= 0 or not last_id:
        return False
    try:
        with path.open("rb") as handle:
            handle.seek(end - 1)
            if handle.read(1) != b"\n":
                return False
            # Walk back to the previous newline; bounded so a giant tail row
            # degrades to a rescan instead of an unbounded read.
            position = end - 1
            start: int | None = None
            scanned = 0
            while position > 0 and scanned <= _TAIL_VERIFY_LIMIT:
                step = min(position, _CHUNK_BYTES)
                position -= step
                scanned += step
                handle.seek(position)
                window = handle.read(step)
                found = window.rfind(b"\n")
                if found >= 0:
                    start = position + found + 1
                    break
            if start is None:
                start = 0
            if end - 1 - start > _TAIL_VERIFY_LIMIT:
                return False
            handle.seek(start)
            raw = handle.read(end - 1 - start)
    except OSError:
        return False
    try:
        entry = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return False
    return isinstance(entry, dict) and str(entry.get("id", "")) == last_id


def read_source_index(
    path: Path, expected: os.stat_result
) -> tuple[TranscriptIndex, dict[str, list[str]]]:
    """Read only the positional/causal facts for this resolved journal generation.

    A cache-copy inode is not the live journal's inode. Nor can a previously
    published incremental index attest to a rewrite followed by growth. For
    readers needing this stronger proof, scan this exact descriptor and retain
    no search/run data or bodies. An enclosing reader can memoize this exact
    generation; it must never reuse it across unwitnessed growth.
    """
    from local_operator.session.tail_anchor import source_stamp

    stamp = source_stamp(expected)
    # The range bounds work even if a writer keeps appending. It is not an EOF
    # witness by itself: the descriptor's full stamp must still match below.
    reader = _RowReader(path, 0, 0, stop_offset=expected.st_size, display_seats=True)
    rows: dict[str, int] = {}
    display: dict[str, list[str]] = {}
    builder = RowTable.empty().builder()
    for row in reader:
        builder.append(
            row.source_fact or source_projection_fact(None, row.ordinal), row.offset, row.end
        )
        for seat in dict.fromkeys(row.display_seats):
            display.setdefault(seat, []).append(row.id)
        if row.id:
            rows[row.id] = row.ordinal
    if (
        reader.torn
        or reader.last_end != expected.st_size
        or reader.st_open is None
        or reader.st is None
        or source_stamp(reader.st_open) != stamp
        or source_stamp(reader.st) != stamp
        or source_stamp(path.stat()) != stamp
    ):
        raise OSError("journal dependency source is incomplete or changed")
    table = builder.build()
    index = TranscriptIndex(
        checkpoints=[],
        messages=[],
        sig={"inode": expected.st_ino, "size": expected.st_size, "mtime": expected.st_mtime},
        coverage={"complete": True},
        naming={},
        scan=ScanState(rows=reader.rows, offset=reader.last_end, window_offset=0, window_rows=0),
        journal_rows=rows,
        journal_ranges=JournalRanges(table, rows),
        source_projection_facts=FactTable(table),
        exact_source_stamp=stamp,
    )
    return index, display


def _scan_full(path: Path, naming_raw: dict[str, Any] | None) -> TranscriptIndex:
    """A first read (or a rewrite's forced rescan) of the whole journal.

    Pauses between rows when run as a background refresh (``_YIELD_TO``, see
    "Yielding to other opens"); the rows and their order are unaffected.
    """
    yield_to = _YIELD_TO.get()
    reader = _RowReader(path, 0, 0)
    state = _Derivation()
    journal_rows: dict[str, int] = {}
    builder = RowTable.empty().builder()
    for row in reader:
        if yield_to is not None:
            yield_to()
        builder.append(
            row.source_fact or source_projection_fact(None, row.ordinal), row.offset, row.end
        )
        if row.id:
            journal_rows[row.id] = row.ordinal
        state.consume(row)
    _assert_same_file(reader)
    window_offset, window_rows = state.window()
    tail_state = state.snapshot_tail(window_offset, window_rows, reader.rows, reader.last_end)
    pre_flush_cond = len(state._condensed_runs)
    checkpoints, messages, runs = state.emit(prior_checkpoints=[], prior_messages=[], turn_base=0)
    condensed_runs = state.emit_condensed_runs(prior_condensed_runs=[])
    if tail_state is not None:
        tail_state.emitted_tail_condensed = len(state._condensed_runs) > pre_flush_cond
    naming = preserved_naming(naming_raw, {c.id for c in checkpoints if c.kind == KIND_USER})
    wm_off, wm_rows = _watermark_for(
        window_offset, window_rows, reader.rows, reader.last_end, tail_state
    )
    table = builder.build()
    fact_view = FactTable(table)
    return TranscriptIndex(
        checkpoints=checkpoints,
        messages=messages,
        sig={
            "size": reader.last_end,
            "mtime": reader.st.st_mtime if reader.st else 0.0,
            "inode": reader.st.st_ino if reader.st else 0,
            "last_id": reader.last_id,
        },
        coverage={
            "first_id": reader.first_id,
            "last_id": reader.last_id,
            "complete": not reader.torn,
        },
        journal_generation=uuid4().hex,
        journal_rows=journal_rows,
        journal_ranges=JournalRanges(table, journal_rows),
        source_projection_facts=fact_view,
        _origins_complete_hint=(fact_view, journal_rows, True),
        _tail_state=tail_state,
        naming=naming,
        runs=runs,
        condensed_runs=condensed_runs,
        tail_facts=state.tail_facts,
        scan=ScanState(
            rows=reader.rows,
            offset=reader.last_end,
            window_offset=window_offset,
            window_rows=window_rows,
            watermark_offset=wm_off,
            watermark_rows=wm_rows,
        ),
    )


def _turn_base_for(checkpoints: list[Checkpoint]) -> int:
    for cp in reversed(checkpoints):
        if cp.kind == KIND_USER:
            return cp.turn
    return 0


def _scan_incremental(
    path: Path, previous: TranscriptIndex, naming_raw: dict[str, Any] | None
) -> TranscriptIndex:
    """Re-derive from the resume window (or active tail watermark) through appended bytes."""
    yield_to = _YIELD_TO.get()
    window_offset = previous.scan.window_offset
    window_rows = previous.scan.window_rows
    ts: _TailDerivationState | None = previous._tail_state
    can_resume_tail = (
        isinstance(ts, _TailDerivationState)
        and previous.scan.watermark_offset is not None
        and previous.scan.rows - window_rows >= _LONG_RUN_WINDOW_ROWS
        and ts.offset == previous.scan.offset
        and ts.rows == previous.scan.rows
        and ts.window_offset == window_offset
        and ts.window_rows == window_rows
        and len(previous.source_projection_facts) == previous.scan.rows
        and previous._origins_complete
    )
    if can_resume_tail and ts is not None:
        cp_cut = _suffix_cut_desc(previous.checkpoints, lambda c: c.seq >= window_rows)
        keep_checkpoints = previous.checkpoints[:cp_cut]
        turn_base = _turn_base_for(keep_checkpoints)
        msg_cut = len(previous.messages)
        keep_messages = previous.messages
        run_cut = _suffix_cut_desc(previous.runs, lambda r: r.last_seq >= ts.run_cut_seq)
        keep_runs = previous.runs[:run_cut]
        drop_cond = len(ts.cond_closed_in_window) + (1 if ts.emitted_tail_condensed else 0)
        cr_cut = max(0, len(previous.condensed_runs) - drop_cond)
        keep_condensed = previous.condensed_runs[:cr_cut]
        reader = _RowReader(path, ts.offset, ts.rows)
        state = ts.restore(
            previous.tail_facts,
            has_prior_condensed_runs=bool(keep_condensed),
        )
        journal_rows = dict(previous.journal_rows)
        builder = previous._row_table.builder()
        facts_cut = len(builder)
        for row in reader:
            if yield_to is not None:
                yield_to()
            builder.append(
                row.source_fact or source_projection_fact(None, row.ordinal), row.offset, row.end
            )
            if row.id:
                journal_rows[row.id] = row.ordinal
            state.consume(row)
        _assert_same_file(reader)
        total_rows = ts.rows + reader.rows
        new_window_offset, new_window_rows = state.window()
        next_tail_state = state.snapshot_tail(
            new_window_offset, new_window_rows, total_rows, reader.last_end
        )
        pre_flush_cond = len(state._condensed_runs)
        checkpoints, messages, runs = state.emit(
            prior_checkpoints=keep_checkpoints,
            prior_messages=keep_messages,
            turn_base=turn_base,
            prior_runs=keep_runs,
        )
        prior_mega_tail: tuple[int, CondensedRunSummary] | None = None
        if (
            ts.emitted_tail_condensed
            and len(ts.cond_rows) > MAX_CONDENSED_SINGLE_RUN_ROWS
            and previous.condensed_runs
            and not previous.condensed_runs[-1].complete
            and not previous.condensed_runs[-1].settled
        ):
            prior_mega_tail = (len(ts.cond_rows), previous.condensed_runs[-1])
        condensed_runs = state.emit_condensed_runs(
            prior_condensed_runs=keep_condensed,
            prior_mega_tail=prior_mega_tail,
        )
        if next_tail_state is not None:
            next_tail_state.emitted_tail_condensed = len(state._condensed_runs) > pre_flush_cond
        naming = preserved_naming(naming_raw, {c.id for c in checkpoints if c.kind == KIND_USER})
        wm_off, wm_rows = _watermark_for(
            new_window_offset, new_window_rows, total_rows, reader.last_end, next_tail_state
        )
        table = builder.build()
        fact_view = FactTable(table)
        if facts_cut == previous._row_table.n:
            views = previous.source_views.extend_append_only(table, origins_complete=True)
        else:
            views = SourceProjectionViews.build(fact_view)
            views.origins_complete = True
        precomputed_tail = (fact_view, journal_rows, views)
        # Preserve the prior committed ``last_id`` when a torn trailing append
        # yields zero complete new rows (``reader.rows == 0``), so ``_extends()``
        # and incremental companion rebuilds retain the true boundary witness.
        tail_last_id = reader.last_id if reader.rows > 0 else str(previous.sig.get("last_id") or "")
        return TranscriptIndex(
            checkpoints=checkpoints,
            messages=messages,
            sig={
                "size": reader.last_end,
                "mtime": reader.st.st_mtime if reader.st else 0.0,
                "inode": reader.st.st_ino if reader.st else 0,
                "last_id": tail_last_id,
            },
            coverage={
                "first_id": previous.coverage.get("first_id", reader.first_id),
                "last_id": tail_last_id,
                "complete": not reader.torn,
            },
            journal_generation=previous.journal_generation,
            journal_rows=journal_rows,
            journal_ranges=JournalRanges(table, journal_rows),
            source_projection_facts=fact_view,
            _precomputed_views=precomputed_tail,
            _origins_complete_hint=(fact_view, journal_rows, True),
            _tail_state=next_tail_state,
            _incremental_base=(
                previous.publication_identity,
                {
                    "checkpoints": cp_cut,
                    "messages": msg_cut,
                    "runs": run_cut,
                    "condensed_runs": cr_cut,
                    "source_projection_facts": facts_cut,
                },
            ),
            naming=naming,
            runs=runs,
            condensed_runs=condensed_runs,
            tail_facts=state.tail_facts,
            scan=ScanState(
                rows=total_rows,
                offset=reader.last_end,
                window_offset=new_window_offset,
                window_rows=new_window_rows,
                watermark_offset=wm_off,
                watermark_rows=wm_rows,
            ),
        )

    cp_cut = _suffix_cut_desc(previous.checkpoints, lambda c: c.seq >= window_rows)
    keep_checkpoints = previous.checkpoints[:cp_cut]
    msg_cut = _suffix_cut_desc(previous.messages, lambda m: m.seq >= window_rows)
    keep_messages = previous.messages[:msg_cut]
    turn_base = _turn_base_for(keep_checkpoints)
    # A RUN CAN STRADDLE THE WINDOW, and it is the one section that cannot simply
    # be cut at it: the window is chosen for the RAIL, and the run that contains it
    # may open at a user row ABOVE the window (the window then names a steer's own
    # ``attention_started``), so that run is re-derived WHOLE — its record is
    # handed to the derivation as the open run and the kept prefix stops before
    # it. Cutting the keeps at ``window_rows`` instead would emit the straddling
    # run twice, once truncated and once head-cut, and the two counts would not
    # reconcile with any surface's ledger.
    straddle_idx = _suffix_cut_desc(previous.runs, lambda r: r.last_seq >= window_rows)
    straddle = previous.runs[straddle_idx] if straddle_idx < len(previous.runs) else None
    # ONLY A RUN THE REGION STARTS INSIDE IS CARRIED. When the window sits ABOVE
    # the run's opening user row the region re-derives the whole run from its
    # first row, and carrying the prefix's counters as well would count those
    # rows twice — measured as a run of 2 actions and 5 s reporting 4 and 10 s.
    carry = straddle if straddle is not None and window_rows > straddle.first_seq else None
    cut = carry.first_seq if carry is not None else window_rows
    run_cut = _suffix_cut_desc(previous.runs, lambda r: r.last_seq >= cut)
    keep_runs = previous.runs[:run_cut]
    # Condensed runs: keep all prior condensed runs strictly before the re-derived
    # region EXCEPT the last prior condensed run (which might still be extended by
    # a wake/peer/steer continuation in `[window_rows..]` or transition from tail
    # `qg:` key to non-tail `seg:` key when a new user run opens after it).
    seed_condensed_run: CondensedRunSummary | None = None
    keep_condensed: list[CondensedRunSummary] = []
    cr_cut = 0
    if previous.condensed_runs:
        first_affected_idx = _suffix_cut_desc(
            previous.condensed_runs, lambda cr: cr.last_seq >= window_rows
        )
        if first_affected_idx >= len(previous.condensed_runs):
            first_affected_idx = len(previous.condensed_runs) - 1
        cr_cut = first_affected_idx
        keep_condensed = list(previous.condensed_runs[:first_affected_idx])
        candidate = previous.condensed_runs[first_affected_idx]
        if candidate.first_seq < window_rows:
            seed_condensed_run = candidate
    reader = _RowReader(path, window_offset, window_rows)
    state = _Derivation(
        carry=carry,
        prior_tail_facts=_clip_tail_facts(previous.tail_facts, window_offset),
        has_prior_condensed_runs=bool(keep_condensed),
    )
    if seed_condensed_run is not None:
        seed_span = previous.journal_ranges.get(seed_condensed_run.first_id)
        if seed_span is not None and seed_span[0] < window_offset:
            seed_reader = _RowReader(
                path,
                seed_span[0],
                seed_condensed_run.first_seq,
                stop_offset=window_offset,
            )
            for srow in seed_reader:
                if yield_to is not None:
                    yield_to()
                state.seed_condensed_row(srow)
            _assert_same_file(seed_reader)
    # This is a suffix RE-READ, not merely an append. Retain only the prefix
    # before the reader's ordinal resume point; derive suffix ids in this same
    # verified view so stale suffix mappings cannot survive a re-derivation.
    prev_facts = previous.source_projection_facts
    prev_rows = previous._row_table
    if (
        previous._origins_complete
        and not previous.source_views.duplicates
        and len(prev_facts) == previous.scan.rows
        and 0 <= window_rows <= prev_rows.n
    ):
        journal_rows = dict(previous.journal_rows)
        for fid in prev_rows.ids[window_rows:]:
            if fid and journal_rows.get(fid, -1) >= window_rows:
                del journal_rows[fid]
        builder = prev_rows.builder(window_rows)
        origins_hint: bool | None = True
    else:
        journal_rows = {id_: seq for id_, seq in previous.journal_rows.items() if seq < window_rows}
        builder = prev_rows.builder(min(window_rows, prev_rows.n))
        origins_hint = None
    facts_cut = len(builder)
    for row in reader:
        if yield_to is not None:
            yield_to()
        builder.append(
            row.source_fact or source_projection_fact(None, row.ordinal), row.offset, row.end
        )
        if row.id:
            journal_rows[row.id] = row.ordinal
        state.consume(row)
    _assert_same_file(reader)
    total_rows = window_rows + reader.rows
    new_window_offset, new_window_rows = state.window()
    next_tail_state = state.snapshot_tail(
        new_window_offset, new_window_rows, total_rows, reader.last_end
    )
    pre_flush_cond = len(state._condensed_runs)
    checkpoints, messages, runs = state.emit(
        prior_checkpoints=keep_checkpoints,
        prior_messages=keep_messages,
        turn_base=turn_base,
        prior_runs=keep_runs,
    )
    condensed_runs = state.emit_condensed_runs(prior_condensed_runs=keep_condensed)
    if next_tail_state is not None:
        next_tail_state.emitted_tail_condensed = len(state._condensed_runs) > pre_flush_cond
    naming = preserved_naming(naming_raw, {c.id for c in checkpoints if c.kind == KIND_USER})
    wm_off, wm_rows = _watermark_for(
        new_window_offset, new_window_rows, total_rows, reader.last_end, next_tail_state
    )
    table = builder.build()
    fact_view = FactTable(table)
    views = _views_after_append(previous, table, facts_cut) if origins_hint else None
    precomputed_inc = (fact_view, journal_rows, views) if views is not None else None
    inc_last_id = reader.last_id if reader.rows > 0 else str(previous.sig.get("last_id") or "")
    return TranscriptIndex(
        checkpoints=checkpoints,
        messages=messages,
        sig={
            "size": reader.last_end,
            "mtime": reader.st.st_mtime if reader.st else 0.0,
            "inode": reader.st.st_ino if reader.st else 0,
            "last_id": inc_last_id,
        },
        coverage={
            "first_id": previous.coverage.get("first_id", reader.first_id),
            "last_id": inc_last_id,
            "complete": not reader.torn,
        },
        journal_generation=previous.journal_generation,
        journal_rows=journal_rows,
        journal_ranges=JournalRanges(table, journal_rows),
        source_projection_facts=fact_view,
        _precomputed_views=precomputed_inc,
        _origins_complete_hint=(
            (fact_view, journal_rows, origins_hint) if origins_hint is not None else None
        ),
        _tail_state=next_tail_state,
        _incremental_base=(
            previous.publication_identity,
            {
                "checkpoints": cp_cut,
                "messages": msg_cut,
                "runs": run_cut,
                "condensed_runs": cr_cut,
                "source_projection_facts": facts_cut,
            },
        ),
        naming=naming,
        runs=runs,
        condensed_runs=condensed_runs,
        tail_facts=state.tail_facts,
        scan=ScanState(
            # THE JOURNAL'S TOTAL, NOT THIS READ'S: the reader re-read only the
            # suffix starting at ordinal ``window_rows``, so the rows before it
            # (kept, not re-read) are added back. ``open_frame.tail_head_reachable``
            # subtracts a run's ``first_seq`` from this count, and the
            # suffix-only count (6,973 against 10,377 on the 51.7 MB fixture)
            # made the head hunt run on, so the frame depended on how the
            # index was refreshed (O1, #3034 QA). Same total ``_scan_full`` records.
            rows=total_rows,
            offset=reader.last_end,
            window_offset=new_window_offset,
            window_rows=new_window_rows,
            watermark_offset=wm_off,
            watermark_rows=wm_rows,
        ),
    )


def _assert_same_file(reader: _RowReader) -> None:
    """Refuse a scan whose inode was swapped away mid-read."""
    if reader.st is None or reader.st_open is None:
        return
    if (reader.st.st_ino, reader.st.st_dev) != (reader.st_open.st_ino, reader.st_open.st_dev):
        raise _Replaced()


def _sig_matches(sig: dict[str, Any], st: os.stat_result) -> bool:
    """Is the cached scan exactly current for this stat?

    The inode is part of the comparison on purpose: ``compact_file`` REPLACES
    the journal (tmp + ``os.replace``), so a rewrite can preserve the size
    and can even make the file LONGER than the recorded scan (folding a
    one-byte tool body into a long notice, with the prune row itself dropped);
    a size+mtime test alone then happily pairs old ordinals with new bytes.
    An append never changes the inode, so requiring it costs nothing there.
    """
    return (
        sig.get("size") == st.st_size
        and sig.get("mtime") == st.st_mtime
        and sig.get("inode") == st.st_ino
    )


def refresh_index(config_dir: str | Path, session_id: str) -> TranscriptIndex | None:
    """Bring one session's cache up to date; ``None`` when there is no journal.

    A background refresh started by :func:`start_refresh` runs with
    :data:`_YIELD_TO` set, and this calls it at every pause point -- between rows
    and before each whole-document JSON step -- so a CPU-bound scan in a worker
    thread steps aside while another conversation's first frame is being built
    (see "Yielding to other opens"). It never changes what is built, only when
    the thread holds the GIL. A synchronous caller sees no pause at all.

    The whole invalidation ladder, in order: an exact (size, mtime, inode)
    match reuses; a GROWN file from the SAME inode whose recorded tail still
    verifies increments; anything else — including a compact rewrite, whose
    ``os.replace`` changes the inode — rescans. One retry covers a concurrent
    ``compact_file`` (which replaces the file, changing the inode under the
    read).

    ONE BUILDER PER SESSION ACROSS PROCESSES. The whole ladder runs under a
    per-session build lock (``<sid>.build.lock`` beside the cache, the same
    flock + in-process lock :func:`_publish_lock` uses). ``lop serve`` and the
    mesh relay are separate processes and both open the same journal when a
    viewer opens a conversation; ``start_refresh``'s single-flight joins only
    within one process, so each used to scan the same bytes (transcript-index
    ADR caller map). Under the lock the second builder re-reads the cache AFTER
    the first one published, takes the exact-signature hit and returns without
    scanning. Lock order is build -> publish, never the reverse, so the nested
    ``write_index`` cannot deadlock against it. A waiter costs a blocked worker
    thread for at most one build — work it would otherwise have spent
    scanning the same bytes itself — and never more than
    :data:`_BUILD_LOCK_WAIT_S`, after which it scans independently.
    """
    if not _journal_path(config_dir, session_id).exists():
        return None  # No journal, nothing to build: never create a lock for it.
    lock = index_path(config_dir, session_id).with_suffix(".build.lock")
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        # An unwritable cache dir cannot hold a lock either; the ladder below
        # degrades exactly as it did before the lock existed.
        return _refresh_index_locked(config_dir, session_id)
    with _build_lock(lock, _BUILD_LOCK_WAIT_S) as held:
        if not held:
            # QA round 1, Q1: a LIVE but frozen holder (a SIGSTOPped or
            # swapped-out ``serve``) would otherwise pin this worker for as long
            # as it stays frozen — flock only frees on death. Past the bound,
            # scan independently: that is exactly the pre-lock behaviour, safe
            # because the cache write is atomic and idempotent, so the lock is
            # a dedup optimisation and never a correctness guarantee.
            logger.info(
                "transcript index build lock for session %s still held after %.0f s; "
                "scanning independently",
                session_id,
                _BUILD_LOCK_WAIT_S,
            )
        return _refresh_index_locked(config_dir, session_id)


#: Unpatched reference so :func:`start_refresh` honours unit tests that
#: monkeypatch ``refresh_index`` while offloading huge real journals to
#: ``local_operator.session.index_builder`` in production.
_ORIGINAL_REFRESH_INDEX = refresh_index
#: Journals at or above this size (32 MiB) offload background refreshes to the
#: ``index_builder`` subprocess (``os.nice(10)``, machine-wide lock, zero GIL
#: contention in ``lop serve``, and full memory release on exit).
_SUBPROCESS_BUILD_MIN_BYTES: int = 32 * 1024 * 1024
#: Grace period after ``terminate()`` before ``kill()`` when a subprocess build
#: is cancelled.
_SUBPROCESS_REAP_TIMEOUT_S: float = 2.0


async def _run_index_builder_subprocess(
    config_dir: str | Path,
    session_id: str,
) -> int | None:
    """Run ``local_operator.session.index_builder`` out of process and return exit code.

    Delegates to :func:`~local_operator.session.journal_order.run_detached_index_builder`
    so spawning runs off ``MainThread`` via ``macos_disclaim.spawn_disclaimed``
    (kernel ``posix_spawn`` on macOS instead of a ``MainThread`` ``fork()``).

    Returns ``None`` if the child could not be spawned (``OSError``, including
    ``DeadBootstrapError``), letting the caller fall back cleanly to an
    in-process refresh. On cancellation, terminates and reaps the child
    (escalating to ``kill()`` past :data:`_SUBPROCESS_REAP_TIMEOUT_S`) so no
    orphan builder leaks.
    """
    from local_operator.session.journal_order import run_detached_index_builder

    try:
        return await run_detached_index_builder(
            config_dir,
            session_id,
            reap_timeout_s=_SUBPROCESS_REAP_TIMEOUT_S,
        )
    except OSError:
        logger.debug(
            "transcript index builder spawn failed for session %s; falling back in-process",
            session_id,
            exc_info=True,
        )
        return None


#: How long a builder waits for another builder of the SAME session before it
#: scans on its own (see :func:`refresh_index`). Sized above the slowest build
#: measured, so a waiter behind a healthy build still dedups: a cold scan of the
#: anchor conversations is ~7-8.5 s of GIL-held CPU in serve
#: (docs/design/transcript-index-off-process.md, PR #4219), and QA round 1 on
#: #4224 measured 0.5-2.7 s for its synthetic journals. 30 s leaves ~3.5x for
#: load and ``_YIELD_TO`` pauses; reaching it means the holder is stuck, not slow.
_BUILD_LOCK_WAIT_S = 30.0
#: Poll step for the non-blocking flock retry; small against any build, large
#: enough that a waiter costs no measurable CPU.
_BUILD_LOCK_POLL_S = 0.05


#: Build lock holds active on the current THREAD (``_build_lock`` registers
#: them here) so a yield pause can hand the lock off while it sleeps instead of
#: keeping a waiter blocked behind the sleep. Thread-local, not a contextvar,
#: because ``_scan_full`` runs in the same worker thread that took the lock.
_BUILD_LOCK_HELD = threading.local()


class _HeldBuildLock:
    """:func:`_publish_lock`'s two-level lock, held and hand-off-able.

    ``_build_lock`` yields whether the lock was held (callers and tests branch
    on it); the halves live here so a background scan's yield pause can drop
    them before sleeping and retake them after. Holding the lock across the
    sleep made a waiter -- a request-path read, or another process's builder --
    block behind a PAUSED holder for the whole yield budget, and stacked behind
    one open those waits became multi-second opens.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.thread_lock: threading.Lock | None = None
        self.handle: Any = None
        self.held = False

    def acquire(self, wait_s: float) -> bool:
        deadline = time.monotonic() + wait_s
        thread_lock = _PUBLISH_THREADS.setdefault(str(self.path), threading.Lock())
        if not thread_lock.acquire(timeout=max(wait_s, 0.0)):
            return False
        handle: Any = None
        try:
            try:
                import fcntl as _fcntl
            except ImportError:  # pragma: no cover - Windows only
                _fcntl = None  # type: ignore[assignment]
            _msvcrt: Any = None
            if _fcntl is None:  # pragma: no cover - Windows only
                try:
                    import msvcrt as _msvcrt
                except ImportError:  # pragma: no cover - exotic platforms
                    _msvcrt = None
            locking = getattr(_msvcrt, "locking", None) if _msvcrt is not None else None
            if _fcntl is not None or locking is not None:
                try:
                    handle = self.path.open("a")
                except OSError:
                    handle = None  # Unopenable lock file: in-process half only.
            held = True
            if handle is not None:
                while True:
                    try:
                        if _fcntl is not None:
                            _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                        # ``handle`` is only opened when ``_fcntl`` or ``locking``
                        # is available, so with no fcntl ``locking`` is set here;
                        # the explicit check states that for the type checker
                        # rather than silencing it with an ignore.
                        elif locking is not None:  # pragma: no cover - Windows only
                            handle.seek(0)
                            locking(handle.fileno(), getattr(_msvcrt, "LK_NBLCK", 2), 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            held = False
                            break
                        time.sleep(_BUILD_LOCK_POLL_S)
            if not held:
                if handle is not None:
                    handle.close()
                thread_lock.release()
                return False
            self.thread_lock = thread_lock
            self.handle = handle
            self.held = True
            return True
        except BaseException:
            # A KeyboardInterrupt or an unexpected failure in open/flock must
            # release the in-process half (and the advisory handle if opened);
            # the old ``_build_lock`` try/finally did this.
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    pass
            thread_lock.release()
            raise

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        handle, self.handle = self.handle, None
        lock, self.thread_lock = self.thread_lock, None
        try:
            if handle is not None:
                handle.close()
        finally:
            if lock is not None:
                lock.release()

    def reacquire(self) -> bool:
        """Retake after a pause handoff; may raise if acquisition is interrupted.

        A lost race leaves this hold unheld and the scan running unlocked, the
        same contract as a waiter that timed out :data:`_BUILD_LOCK_WAIT_S` (the
        lock is a dedup optimisation; the cache write is atomic and the resume
        race is guarded by ``write_index``'s compare-and-publish).
        """
        if self.held:
            return True
        return self.acquire(_BUILD_LOCK_WAIT_S)


@contextmanager
def _build_lock(path: Path, wait_s: float) -> Iterator[bool]:
    """:func:`_publish_lock`'s two-level lock, but BOUNDED: yields whether held.

    The publish lock may block indefinitely because its holder only writes one
    document; the build lock is held for a whole scan, so a frozen holder must
    not freeze its waiters (Q1). The in-process lock is acquired with a timeout
    and the advisory lock is retried non-blocking until the same deadline.
    Yields ``False`` (holding nothing) when the deadline passes; the caller
    then proceeds unlocked. A platform with no advisory lock keeps the
    in-process half only, as :func:`_publish_lock` does.
    """
    hold = _HeldBuildLock(path)
    if not hold.acquire(wait_s):
        yield False
        return
    stack = getattr(_BUILD_LOCK_HELD, "holds", None)
    if stack is None:
        stack = []
        _BUILD_LOCK_HELD.holds = stack
    stack.append(hold)
    try:
        yield True
    finally:
        stack.pop()
        hold.release()


@contextmanager
def _build_lock_handoff() -> Iterator[None]:
    """Hand the thread's build lock off around a background yield pause.

    A scan pauses between rows so another open's first frame gets the
    interpreter. That sleep must not keep the session's build lock: a
    request-path read (or another process's builder) waiting on it would sit
    behind a paused holder for the yield budget, and stacked across refreshes
    that became multi-second opens. The lock is dropped for the pause and
    retaken after (see :meth:`_HeldBuildLock.reacquire`).
    """
    stack = getattr(_BUILD_LOCK_HELD, "holds", None)
    hold = stack[-1] if stack else None
    if hold is None or not hold.held:
        yield
        return
    hold.release()
    try:
        yield
    finally:
        hold.reacquire()


def _refresh_index_locked(config_dir: str | Path, session_id: str) -> TranscriptIndex | None:
    """:func:`refresh_index`'s ladder; the caller holds the session's build lock."""
    path = _journal_path(config_dir, session_id)
    yield_to = _YIELD_TO.get()
    for attempt in range(3):
        # Pause BEFORE the stat (review round 1, MINOR-3): a pause between them
        # would let ``st`` age by up to the yield budget before it is compared
        # with the cache's signature.
        if yield_to is not None:
            yield_to()
        try:
            st = path.stat()
        except OSError:
            return None
        raw, previous = _read_indexed(config_dir, session_id, remember=True)
        # The head this ladder read, for compare-and-publish below: the build
        # lock can be handed off during a yield pause, so another builder (a
        # request-path refresh, or another process) may publish a NEWER document
        # while this scan is paused; that older derivation must not overwrite it.
        receipt = raw.get("_publication_identity") if isinstance(raw, dict) else None
        if isinstance(receipt, tuple) and len(receipt) == 3:
            expected_publication: tuple[Any, ...] = receipt
        else:
            cache_st = _stat_or_none(index_path(config_dir, session_id))
            expected_publication = (
                (cache_st.st_ino, cache_st.st_size, cache_st.st_mtime_ns)
                if cache_st is not None
                else _EXPECT_NO_PUBLICATION
            )
        if previous is not None and previous.journal_generation and _sig_matches(previous.sig, st):
            from local_operator.session import index_read_model

            # Exact HITs never reach write_index. Reuse this parsed snapshot for
            # migration; the async refresher schedules it on return from workers.
            index_read_model.schedule_materialize(config_dir, session_id, previous)
            return previous
        try:
            if (
                previous is not None
                and bool(previous.journal_generation)
                and st.st_ino == previous.sig.get("inode")
                and st.st_size > previous.scan.offset
                and _verify_tail(path, previous.scan.offset, str(previous.sig.get("last_id", "")))
            ):
                if open_trace.enabled():
                    # The row that counts SCANS (``index.refresh_start`` counts
                    # requests, which a hit or a joined build also produce).
                    open_trace.mark("index.scan", session=session_id, kind="incremental")
                index = _scan_incremental(path, previous, raw)
            else:
                if open_trace.enabled():
                    open_trace.mark("index.scan", session=session_id, kind="full")
                index = _scan_full(path, raw)
                # D8's cleanup bullet rides the build pass, and a build is the
                # only moment that can see the whole cache directory.
                _sweep_missing(config_dir)
        except _Replaced:
            if attempt >= 2:
                raise
            continue
        if yield_to is not None:
            # The last pause sits ABOVE the naming re-read, never between it and
            # the write (review round 1, MAJOR-1): a name saved during a pause
            # there would be overwritten by the document below, reopening the
            # lost-write window the merge exists to close. Pausing here also
            # keeps the ``json.dumps`` (one uninterruptible C call, ~20-60 ms for
            # the 51.7 MB fixture's 4.5 MB index) out of another open's frame.
            yield_to()
        # A naming write can land WHILE this scan runs, and that pairing is by
        # design rather than by accident: the daemon refreshes a stale cache
        # for the manifest route while the session's owner writes a freshly
        # bought name through ``patch_naming`` — a DIFFERENT process, so no
        # process-local lock can span them. The scan carried its section from
        # the document read before it ran, and the whole-document write below
        # would silently drop anything that landed since: the rail then reads
        # pending, the spend is gone, and nothing retries (agent review round
        # 1, MAJOR-1, reproduced exactly here). Merging the on-disk section one
        # last time — the same read-merge-write ``patch_naming`` performs, from
        # the other side — shrinks that window from the scan's whole duration
        # to this copy. Per-key the disk wins: an item there is the newer write
        # for its turn key, while keys only the scan carries (version-bump
        # preservation) stay put.
        # THE NAMING SIDECAR FIRST (review round 5, MAJOR-2). This merge only
        # needs the newest ``naming`` section, and the sidecar carries exactly that
        # for the publication on disk — including when the journal has moved, which
        # is the append case. Reading the document here decoded the whole index a
        # second time on every append (measured: ~90 ms on an 11 MB document);
        # the sidecar is a few KB. Precedence is unchanged: the section is still
        # merged with the disk winning per turn key.
        sidecar = _read_model().naming_for_root(config_dir, session_id)
        fresh_section = preserved_naming(
            (
                {"naming": sidecar}
                if sidecar is not None
                else _read_indexed(config_dir, session_id)[0]
            ),
            {c.id for c in index.checkpoints if c.kind == KIND_USER},
        )
        if fresh_section["items"]:
            carried = index.naming.get("items") if isinstance(index.naming, dict) else None
            merged = dict(carried) if isinstance(carried, dict) else {}
            merged.update(fresh_section["items"])
            index.naming = {"prompt_version": NAMING_PROMPT_VERSION, "items": merged}
        # Only an explicit ``False`` is the compare-and-publish decline; a
        # substituted/legacy writer returning ``None`` is treated as settled.
        if (
            write_index(
                config_dir,
                session_id,
                index,
                expected_publication=expected_publication,
            )
            is not False
        ):
            return index
        # Another writer published a newer head while this scan ran or paused
        # (the build lock was handed off, or another process won it), or the
        # journal moved during the pre-write pause. Do not clobber it: restart
        # the ladder against the published state; the final attempt serves the
        # newest document rather than writing its pre-pause derivation.
        if attempt < 2:
            continue
        _raw_latest, latest_index = _read_indexed(config_dir, session_id, remember=True)
        if latest_index is not None and latest_index.journal_generation:
            return latest_index
        return index
    return None


# ---------------------------------------------------------------------------
# Probe and orchestration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexProbe:
    """What the cheap read tells the caller before any scan is attempted."""

    state: str  # "missing" | "ready" | "stale"
    index: TranscriptIndex | None
    built_at: float | None
    #: The journal's size when it could be stat'ed. ``checkpoints_view`` reads it
    #: to decide whether the first-paint budget can pay for the scan at all; the
    #: probe already stats the journal, so this costs no second syscall.
    journal_bytes: int | None = None


def probe_index(config_dir: str | Path, session_id: str) -> IndexProbe:
    """Stat the journal and read the cache; never scans."""
    path = _journal_path(config_dir, session_id)
    try:
        st = path.stat()
    except OSError:
        return IndexProbe(state="missing", index=None, built_at=None)
    _raw, index = _read_indexed(config_dir, session_id)
    cache_st = _stat_or_none(index_path(config_dir, session_id))
    built_at = _mtime_or_none(cache_st)
    if (
        index is not None
        and cache_st is not None
        and index.publication_identity != (cache_st.st_ino, cache_st.st_size, cache_st.st_mtime_ns)
    ):
        # A naming write can replace the head while we decode the snapshot.
        # Never put the NEW head's stamp on old bytes: a late probe would then
        # mask the new names in the resident cache until another write.
        built_at = None
    if index is not None and _sig_matches(index.sig, st):
        return IndexProbe(state="ready", index=index, built_at=built_at, journal_bytes=st.st_size)
    return IndexProbe(state="stale", index=index, built_at=built_at, journal_bytes=st.st_size)


#: In-flight refreshes and the resident parsed indexes, keyed by
#: ``(str(config_dir), session_id)``. LOOP-ONLY MUTATION: entries are created,
#: read and dropped from event loop threads; the worker only computes and
#: returns (``page_cache``'s cross-thread rule). Each entry carries the loop it
#: belongs to so a torn-down test loop reads as absent rather than as a future
#: bound to a dead loop, and so a caller on ANOTHER live loop joins through
#: ``_join_across_loops`` instead of touching that loop's task directly.
_IN_FLIGHT: dict[tuple[str, str], tuple[asyncio.AbstractEventLoop, "asyncio.Task[Any]"]] = {}
_RESIDENT: "OrderedDict[tuple[str, str], TranscriptIndex]" = OrderedDict()
#: Approximate in-memory byte budget for ``_RESIDENT``. The same two budgets as the
#: parse memo: kept above the resting budget only while in use (idle release), and
#: never above the ceiling, single entry included.
_RESIDENT_MAX_BYTES = 48 * 1024 * 1024
_RESIDENT_IN_USE_MAX_BYTES = 96 * 1024 * 1024
_RESIDENT_IDLE_S = 120.0
_RESIDENT_SIZES: dict[tuple[str, str], int] = {}
_RESIDENT_USED: dict[tuple[str, str], float] = {}
_RESIDENT_BYTES = 0
#: The latest cross-loop proxy per session, with the JOINER's loop, so
#: :func:`in_flight_refresh` on that loop can find a build another loop owns.
#: Same loop-only rule as ``_IN_FLIGHT``; each entry drops itself on settle.
_JOINED: dict[tuple[str, str], tuple[asyncio.AbstractEventLoop, "asyncio.Task[Any]"]] = {}

#: The cache file's mtime each resident index was remembered under. The fast
#: path revalidates the JOURNAL's stat; a naming write (``patch_naming``) moves
#: the CACHE file and leaves the journal alone, so without this stamp a resident
#: index keeps answering ``pending`` for as long as the journal stays quiet
#: (BE-2's isolated run measured 87 s of exactly that). A moved stamp falls
#: through to the disk read, which is where the write landed.
_RESIDENT_STAMP: dict[tuple[str, str], float] = {}
_FAILURES: dict[tuple[str, str], float] = {}


def _key(config_dir: str | Path, session_id: str) -> tuple[str, str]:
    return (str(config_dir), session_id)


def scan_payable_in_budget(
    journal_bytes: int | None,
    *,
    has_previous: bool,
    wait_s: float,
    rederive_bytes: int | None = None,
    hydration_bytes: int = 0,
) -> bool:
    """Whether a refresh can plausibly land inside a first-paint wait of ``wait_s``.

    THE ONE RULE for "is this scan worth paying for on the paint path", shared
    by :func:`checkpoints_view`'s first-paint wager and the paint hold below so
    the two can never disagree about which journals are small enough. Every
    byte figure is planned against :data:`_FIRST_PAINT_SCAN_BYTES_PER_S` (see
    that constant for the measurement and why it is not a fraction of it).

    WITH A PREVIOUS INDEX THE FIGURE IS THE RE-READ, NOT ZERO
    (conversation-first-paint R2, 2026-10-27). The incremental path re-derives
    from the resume window -- the start of the run holding the last user turn --
    so a long agent run puts the window arbitrarily far back: on the 51.7 MB
    fixture a ONE-ROW append re-read 37.9 MB / 6,973 rows at 304-637 ms CPU,
    more than its cold scan, and the old "a previous index is always payable"
    let that run straight through the paint hold (append opens 351-375 ms under
    load; 101 ms with the scan deferred). ``rederive_bytes`` is that re-read;
    ``None`` means the caller could not state it (a cache laid out before the
    resume head) or chose not to (the manifest wager -- see the note at its call
    in :func:`checkpoints_view`), preserving the old unknown-rederivation
    allowance. Callers that have proven a complete request projection can use
    ``hydration_bytes`` to account its avoided disk work. The paint-hold
    predicates pass it only for a parse-memo miss (see :func:`_paint_refresh_cost`
    and the note in :func:`_defer_for_paint`).
    """
    # Hydration and rederivation spend ONE budget, not two independent wagers.
    # Use the existing planning rate for both; this is a scheduling estimate,
    # not a promise about wall time on a contended host. An exact disk signature
    # removes only journal work; never infer zero hydration from that signature.
    budget = _FIRST_PAINT_SCAN_BYTES_PER_S * wait_s
    if has_previous:
        return hydration_bytes + (rederive_bytes or 0) <= budget
    return journal_bytes is not None and hydration_bytes + journal_bytes <= budget


# ---------------------------------------------------------------------------
# The paint hold: a cold full scan never competes with a desktop first frame
# ---------------------------------------------------------------------------
#
# WHY THIS EXISTS (CORE-PROFILE L2, 2026-10-25). A cold open of an 8-100 MB
# journal started ``_scan_full`` from inside the open itself (``_frame_index``,
# the journal-order correction, the parallel ``/checkpoints``), and that scan
# spent 806-1,277 ms of CPU under the GIL WHILE the snapshot was being built --
# a scan that cannot finish inside the 120 ms snapshot budget anyway, so the
# frame was ``building`` either way and the only effect of starting it early was
# a slower first paint. The desktop ``/events`` route therefore holds the session
# from its entry until the snapshot frame has been written, and a refresh that
# would be a COLD, UNPAYABLE full scan (by :func:`scan_payable_in_budget`, the
# same rule the manifest's wager uses) waits for that release before it starts.
#
# WHAT IT NEVER CHANGES. A payable refresh (small journal, or a previous index
# that makes it incremental) is never deferred, so every frame that was
# ``ready`` on first paint stays ``ready``; an unpayable one was ``building`` on
# that frame already, so deferring it changes no response, only who pays the
# CPU when. Only the desktop events route takes a hold: the TUI, the mobile
# relay and prewarm never do, so in a process with no desktop open nothing here
# runs (``_PAINT_HOLDS`` is empty and the check is one dict lookup).
#
# HOW IT CANNOT WEDGE. Holds are REFCOUNTED per session (two concurrent opens of
# one conversation both hold; the scan starts when the LAST one releases), each
# release function is idempotent, and the deferred task stops waiting after
# :data:`_PAINT_HOLD_CEILING_S` whatever happens -- so a hold leaked by a path
# nobody anticipated costs one deferral of that length, never a scan that never
# starts. No caller ever waits UNBOUNDED on a deferred task while holding: the
# open frame asks :func:`refresh_deferred` and answers without facts instead of
# spending its budget on a task that cannot run until it returns, and the
# manifest never waits on an unpayable build at all.

#: The longest a deferred scan waits for a paint hold to be released. A desktop
#: snapshot lands in tens of ms warm and a few seconds cold on a loaded host;
#: this is the backstop for a hold whose release was somehow missed, not a
#: budget anyone is expected to reach.
_PAINT_HOLD_CEILING_S = 15.0

#: In-process writer serialisation per publish-lock path. USED BY EVERY PLATFORM:
#: the advisory lock is cross-PROCESS, this one is cross-THREAD, and neither
#: replaces the other (a thread cannot flock its own descriptor twice safely).
_PUBLISH_THREADS: dict[str, threading.Lock] = {}

#: Live hold counts per session key. LOOP-ONLY MUTATION, like ``_IN_FLIGHT``.
_PAINT_HOLDS: dict[tuple[str, str], int] = {}
#: When each live hold's count last rose from zero (``time.monotonic``). Only
#: :func:`_yield_to_other_opens` reads it, to ignore a hold too old to be a first
#: frame still being built. Loop-only mutation, like ``_PAINT_HOLDS``.
_PAINT_HOLD_SINCE: dict[tuple[str, str], float] = {}
#: The event a deferred refresh waits on, set when the key's count reaches zero.
#: Keyed with its loop so a torn-down test loop reads as absent.
_PAINT_RELEASED: dict[tuple[str, str], tuple[asyncio.AbstractEventLoop, asyncio.Event]] = {}
#: Keys whose in-flight refresh is currently waiting on a hold (see
#: :func:`refresh_deferred`).
_DEFERRED: set[tuple[str, str]] = set()


def hold_paint(
    config_dir: str | Path, session_id: str, *, note_activity: bool = True
) -> Callable[[], None]:
    """Take a paint hold on one session; returns its idempotent release.

    Call from the event loop. The returned function may be called any number of
    times from any exit path (snapshot written, error, disconnect, generator
    close) and releases exactly once, which is what lets the route call it from
    every one of those paths without counting.

    ``note_activity=False`` keeps the hold's scan-pausing effect without
    stamping the interactive-open activity window: for a worker's background
    retry steps, which are no longer the user's click (``hold_pick``).
    """
    key = _key(config_dir, session_id)
    loop = asyncio.get_running_loop()
    if not _PAINT_HOLDS.get(key):
        _PAINT_HOLD_SINCE[key] = time.monotonic()
    _PAINT_HOLDS[key] = _PAINT_HOLDS.get(key, 0) + 1
    entry = _PAINT_RELEASED.get(key)
    if entry is None or entry[0] is not loop or entry[1].is_set():
        _PAINT_RELEASED[key] = (loop, asyncio.Event())
    # An interactive open is starting (or continuing): stamp the process-wide
    # activity window so GIL-heavy background builders that no first frame
    # waits on defer (``defer_to_interactive_open``). The session id is kept
    # so this conversation's own facade build is exempt; the hold key lets a
    # hold that goes STALE (older than ``_YIELD_HOLD_STALE_S``) stop counting
    # as interactive activity, exactly as it stops being yielded to.
    if note_activity:
        note_interactive_open(session_id, hold_key=key)
    released = False

    def release() -> None:
        nonlocal released
        if released:
            return
        released = True
        remaining = _PAINT_HOLDS.get(key, 1) - 1
        if remaining > 0:
            _PAINT_HOLDS[key] = remaining
            return
        _PAINT_HOLDS.pop(key, None)
        since = _PAINT_HOLD_SINCE.pop(key, None)
        current = _PAINT_RELEASED.pop(key, None)
        if current is not None:
            current[1].set()
        # The first frame is written: keep the trailing quiet window so the
        # renderer's immediate follow-up reads get the interpreter too -- but
        # a hold already past the staleness cap was not a first frame, so it
        # stamps nothing and its own take stamp is cleared if it is still the
        # one on record (a stale hold is not interactive activity, before or
        # after its release).
        still_a_first_frame = since is None or time.monotonic() - since <= _YIELD_HOLD_STALE_S
        if note_activity and still_a_first_frame:
            # EXTEND THE TRAILING WINDOW WITHOUT STEALING A NEWER OPEN'S NAME.
            # A release is the end of THIS conversation's open. When the user
            # has already clicked the next conversation, that open's stamp is
            # newer and its own cold build must stay exempt; overwriting
            # ``_INTERACTIVE_SESSION`` with this old session id here made the
            # new conversation's build sleep out a window its own click began.
            if _INTERACTIVE_KEY == key or _INTERACTIVE_SESSION == session_id:
                note_interactive_open(session_id)
            else:
                _note_interactive_trailing()
        elif _INTERACTIVE_KEY == key:
            # The clear is NOT gated on ``note_activity``: a bare lease hold
            # (``note_activity=False``) shares the session key with a paint
            # hold, and when the lease is the last release at count 0 the
            # paint's take stamp must not outlive the hold -- a later bare
            # lease take would otherwise read as a live interactive hold for
            # up to ``_YIELD_HOLD_STALE_S``. Count 0 means no hold on this key
            # is live, so this cannot clear a live paint hold's stamp.
            _clear_interactive_open()

    return release


def hold_pick(
    config_dir: str | Path, session_id: str, *, note_activity: bool = True
) -> Callable[[], None]:
    """Make background scans give way to a settings pick; returns the release.

    Under a key of its own (no session id contains a colon), not the session's: a
    paint hold also defers the START of its own session's scan for up to
    :data:`_PAINT_HOLD_CEILING_S`, which is right for a first frame and wrong for a
    pick, whose attempt may start a runtime. This way every scan treats a pick as
    another conversation's open: at most :data:`_YIELD_BUDGET_S` before it starts and
    the same while it runs, and nothing at all once the hold is
    :data:`_YIELD_HOLD_STALE_S` old.

    ``note_activity=False`` (a settings-intent worker's RETRY steps) pauses
    scans without re-arming the interactive-open activity window: only the
    POST itself, or the worker's first step, is the user's action; a retry
    1-30 s later must not keep deferring unrelated background builders.
    """
    return hold_paint(config_dir, f"pick:{session_id}", note_activity=note_activity)


# ---------------------------------------------------------------------------
# Yielding to other opens: a background scan never starves another first frame
# ---------------------------------------------------------------------------
#
# WHY THIS EXISTS (conversation-first-paint, residual 2, 2026-10-27). The paint
# hold above protects an open from ITS OWN cold scan. It does nothing for the
# NEXT conversation: switching from the 51.7 MB journal to the 8 MB legacy one
# released the first hold at its snapshot, the deferred scan started 0.2 ms
# later in a worker thread, and the legacy open -- loop-thread Python the whole
# way (facade build, attention, page reads) -- then fought that thread for the
# GIL: 298-306 ms back-to-back (5/5, real ``lop serve``) against 28-40 ms opened
# first or after a 3 s gap. Attribution, same rig, injected in place of the
# scan's first 0.5 s: ``time.sleep`` (thread and executor slot occupied, GIL
# free) -> legacy 29-32 ms; a busy loop (GIL held) -> 707-739 ms. The executor
# is not the contended resource, and no lock is: the GIL is. Python's 5 ms
# switch interval hands the loop thread only a share of the interpreter, so
# every millisecond of the open stretched by the scan's share. With this rule:
# legacy-after-real 76-122 ms (median 103) against base 308-417 (median 347),
# 6/6 interleaved reps at load ~38; the real open and the frames unchanged, and
# the real index reaches ``ready`` ~50 ms later (median 402 vs 350 ms after its
# snapshot) because it gave way. The open's own ``a.acquire`` fell from 143-182
# to 16-22 ms. The residual above the 28-40 ms floor lies BEFORE the route takes
# its hold: previous snapshot to this route's entry is 51-86 ms (base 117-144),
# which includes the client's new request and the server's parse of it, both
# still sharing the GIL with the scan -- nothing marks an open as in flight
# earlier than ``hold_paint``.
#
# THE RULE. A background refresh pauses at row boundaries (and before the cache
# read and the naming merge + document write) while ANOTHER conversation's paint
# hold is younger than :data:`_YIELD_HOLD_STALE_S` (or its interactive-open
# window is live), sleeping in short slices that release the GIL. Its own
# session is exempt (own-session exemption, restored 2027-01-02): a scan of the
# conversation being opened must not pause behind that open and hold the build
# lock a request-path read waits on. The short-lived "ITS OWN OPEN TOO"
# (own-open-yield, 2026-10-28) made the scan pause for its own open; live
# desktop receipts then showed 0.9 s cold opens becoming 13-17 s while the
# open's own cold build waited behind a scan paused on its own hold, with the
# paused holder still holding the session's build lock. Genuinely OTHER
# conversations' opens still pause the scan (that is the switch-open win).
#
# HOW IT NEVER STACKS. Every waiter (scan pause, read-model build, sync and
# async deferral) charges its sleep to the open it yields to, and one open may
# only charge :data:`_OPEN_YIELD_CAP_S` in total across ALL waiters
# (``_yield_headroom``/``_charge_yield``); past the cap the waiter returns at
# once. Sleep happens with the session's build lock handed off
# (``_build_lock_handoff``), so a request-path read cannot block on a paused
# holder.
#
# ONLY UNPAYABLE SCANS YIELD (review round 1, MAJOR-2). ``checkpoints_view``
# awaits a refresh it starts for up to ``_FIRST_PAINT_WAIT_S`` when the scan is
# PAYABLE in that budget, and its consumers do not re-read a ``building``
# answer (d560b2ec6a8 removed exactly that regression). A payable scan that
# paused would turn those ``ready`` answers into ``building`` or stale ones, so
# a scan yields only when :func:`scan_payable_in_budget` -- the same rule the
# view and the paint hold use -- says no wait could have paid for it anyway. A
# payable scan is short by that rule's own definition; the contention this
# exists for is the cold multi-MB scan (the 51.7 MB journal's deferred one).
# Decided lazily, in the worker, the first time another hold is seen: two
# ``stat`` calls there, none on the loop and none when nobody is opening.
#
# WHAT IT NEVER CHANGES. The rows consumed, their order and the document
# written are identical; only wall time moves, and only while another open is
# mid-first-frame. The task still settles exactly once, through ``_wrapped``.
# It does REORDER work: the next conversation's own deferred scan now starts
# while this one is still running, so this one's ``ready`` lands later (QA
# round 1: cache written ~470 ms later, polled ``ready`` ~280 ms later) while
# both conversations' indexes finish at the same time as before.
#
# HOW IT CANNOT WEDGE. Paint holds are released on every exit of the events
# route, but a leaked one (or a user switching conversations nonstop) must not
# stall indexing: a scan's cumulative pause is capped at :data:`_YIELD_BUDGET_S`,
# and a hold older than :data:`_YIELD_HOLD_STALE_S` is ignored outright, so a
# leak costs at most the scans started inside its first seconds, never every
# later scan until restart (review round 1, MINOR-2).
#
# THREAD SAFETY. The check runs in the worker thread and only READS the hold
# tables: ``len``/``in`` on ``_PAINT_HOLDS`` and a ``dict.copy()`` of
# ``_PAINT_HOLD_SINCE`` -- each a single C-level operation that holds the dict
# for its whole duration, so the loop's concurrent mutation can never be seen
# mid-iteration. It never writes them.

#: Sleep slice while yielding: short enough that the scan resumes within a few
#: ms of the other open's snapshot, long enough to hand the GIL over outright.
_YIELD_SLICE_S = 0.002
#: Ceiling on one refresh's total pause. A desktop first frame is tens to a few
#: hundred ms; this only bounds a leaked hold or a nonstop run of opens.
_YIELD_BUDGET_S = 2.0
#: A hold older than this is not a first frame still being built (a cold one on
#: a loaded host is a few seconds at worst); it is ignored, not yielded to.
#: Consequence: an open still building its first frame after 5 s loses its
#: priority, and background refreshes compete with it for the GIL exactly as
#: they did before #3026 (#3026 review N1).
_YIELD_HOLD_STALE_S = 5.0


# ---------------------------------------------------------------------------
# Interactive open activity window: a process-wide "an interactive open just
# happened" signal that GIL-heavy background builders defer to.
# ---------------------------------------------------------------------------
#
# WHY THIS EXISTS (GIL convoy, 2026-12-31). Live ``desktop-interactions`` rows
# show the warm-switch history stage spending 10-30x its own CPU in WALL time
# (``history_select_ms`` 169/742/515 against ``history_select_cpu_ms``
# 10/70/42), and an injected spike proved the same condensed read is 10-30 ms
# in a quiet ``lop serve`` and 350-2 000 ms beside six same-process JSON-burning
# threads. The threads are the snapshot/desktop-snapshot pools, wire-state
# builds, cold facade loads, read-model builders and index scans: all other
# work in the same interpreter. The paint-hold rules above only pause index
# SCANS (and read-model builds) while a per-session hold is live.
#
# THE RULE. Any interactive open (``hold_paint`` for an ``/events`` open, or
# ``hold_pick`` for a settings/model pick) stamps ONE process-wide monotonic
# timestamp. GIL-heavy background work that NO first frame is waiting on calls
# :func:`defer_to_interactive_open` (or its async twin) and sleeps in short
# GIL-releasing slices while the stamp is fresher than
# :data:`_INTERACTIVE_WINDOW_S`, so the open's own loop work and history
# worker get the interpreter to themselves.
#
# NOT PER-SESSION, AND BOUNDED. The stamp is one float (plus the session id of
# the open it belongs to, so only that conversation's own facade build is
# exempt -- see :func:`defer_to_interactive_open_async`). It is not a hold
# table and cannot leak: no release is owed. The window is short and one
# deferral never sleeps past ``budget_s``, so nonstop clicking delays
# background work by at most that and never starves it.

#: Trailing window after interactive open activity during which GIL-heavy
#: background builders defer.
_INTERACTIVE_WINDOW_S = 0.3
#: Ceiling on one deferral, so a burst of clicks never starves background work.
_INTERACTIVE_DEFER_BUDGET_S = 1.0
#: Cap on the TOTAL yield time (seconds) chargeable to ONE interactive open
#: across every background builder (scans, read-model builds, prewarm steps)
#: that pauses or defers behind it. Each single wait is already bounded (its
#: own yield budget); without a shared per-open ceiling N builders each spent
#: their full budget behind the same open and those waits STACKED into
#: multi-second opens. Set to one refresh yield budget: no single open can
#: charge the process more than that in aggregate; past it every waiter's
#: window reads as spent and it returns at once.
_OPEN_YIELD_CAP_S = _YIELD_BUDGET_S
#: Monotonic time of the last interactive open activity (0.0 = none yet). A
#: single float, so reads from worker threads need no lock.
_INTERACTIVE_AT = 0.0
#: Session id of the open that made the last stamp (``None`` for a settings
#: pick, which exempts nobody). Read-only companion of ``_INTERACTIVE_AT``.
_INTERACTIVE_SESSION: str | None = None
#: The paint-hold key that made the last stamp, when it came from a hold
#: (``None`` once released, or for a direct stamp). A hold older than
#: :data:`_YIELD_HOLD_STALE_S` is not a first frame still being painted -- the
#: same rule :func:`_young_hold_besides` applies -- so its stamp stops counting
#: too: a stale hold must not keep background builders deferred.
_INTERACTIVE_KEY: tuple[str, str] | None = None
#: Monotonic id of the latest interactive-open stamp: each
#: ``note_interactive_open`` starts a new epoch so yield budgets charged to one
#: open never carry over to the next.
_INTERACTIVE_EPOCH = 0
#: Process-wide yield ledger behind :data:`_OPEN_YIELD_CAP_S`, keyed by the
#: open's token (``("open", epoch)`` or the young holds it belongs to):
#: ``token -> [charged_seconds, last_touched_monotonic]``. Guarded by
#: ``_YIELD_CHARGE_LOCK`` because worker threads (scan pauses, sync deferrals)
#: and the event loop (async deferral) both charge it. Bounded: old tokens are
#: pruned on insert.
_YIELD_CHARGES: dict[tuple[Any, ...], list[float]] = {}
_YIELD_CHARGE_LOCK = threading.Lock()


def _yield_headroom(token: tuple[Any, ...]) -> float:
    """Seconds of per-open yield budget still chargeable to ``token``."""
    with _YIELD_CHARGE_LOCK:
        entry = _YIELD_CHARGES.get(token)
        charged = entry[0] if entry is not None else 0.0
    return max(0.0, _OPEN_YIELD_CAP_S - charged)


def _charge_yield(token: tuple[Any, ...], seconds: float) -> None:
    """Charge one yield sleep to the open behind ``token``."""
    if seconds <= 0.0:
        return
    now = time.monotonic()
    with _YIELD_CHARGE_LOCK:
        entry = _YIELD_CHARGES.get(token)
        if entry is None:
            _YIELD_CHARGES[token] = [seconds, now]
        else:
            entry[0] += seconds
            entry[1] = now
        if len(_YIELD_CHARGES) > 64:
            oldest = sorted(_YIELD_CHARGES.items(), key=lambda item: item[1][1])[:32]
            for stale, _ in oldest:
                _YIELD_CHARGES.pop(stale, None)


def _interactive_window_token() -> tuple[Any, ...]:
    """The ledger token naming the open behind the current interactive window."""
    return ("open", _INTERACTIVE_EPOCH)


def _yield_target_token(
    own: tuple[str, str] | None, session_id: str | None
) -> tuple[Any, ...] | None:
    """The open a background pause would yield to now, or ``None`` for none.

    One spelling shared by the scan pause and ``yield_to_any_open`` so the
    predicate and the charge ledger always name the same open: an interactive
    window from ANOTHER conversation (or from a pick, which exempts nobody) is
    one open; with no such window, the young paint holds besides ``own`` are
    the causes (a bare lease hold stamps no interactive window). The scan's own
    conversation is exempt from its own window (own-session exemption) but a
    genuinely other conversation's hold or window still pauses it.
    """
    # Fast path: nothing is open anywhere (the common case on every row a
    # background scan consumes) -- two dict/float reads, no copy.
    if not _PAINT_HOLDS and not interactive_open_recent():
        return None
    if session_id is None:
        if interactive_open_recent():
            return _interactive_window_token()
    else:
        if not (session_id is not None and _INTERACTIVE_SESSION == session_id):
            if interactive_open_recent():
                return _interactive_window_token()
    cutoff = time.monotonic() - _YIELD_HOLD_STALE_S
    holds = tuple(
        sorted(
            (k, t)
            for k, t in _PAINT_HOLD_SINCE.copy().items()
            if k != own and t > cutoff and _PAINT_HOLDS.get(k)
        )
    )
    if holds:
        return ("holds", holds)
    return None


def _note_interactive_trailing() -> None:
    """Extend the trailing window without changing the open it belongs to."""
    global _INTERACTIVE_AT
    _INTERACTIVE_AT = time.monotonic()


def note_interactive_open(
    session_id: str | None = None, *, hold_key: tuple[str, str] | None = None
) -> None:
    """Stamp interactive open activity (see :func:`defer_to_interactive_open`)."""
    global _INTERACTIVE_AT, _INTERACTIVE_SESSION, _INTERACTIVE_KEY, _INTERACTIVE_EPOCH
    if hold_key is None and _INTERACTIVE_KEY is not None:
        # A direct re-stamp for the session whose paint hold is live (the
        # /events route naming its own open before the cold build) keeps the
        # hold binding: the live-hold window then covers the whole open instead
        # of only the 0.3 s trailing window.
        current = _INTERACTIVE_KEY
        if session_id is not None and current[1] == session_id and _PAINT_HOLDS.get(current):
            hold_key = current
    _INTERACTIVE_AT = time.monotonic()
    _INTERACTIVE_SESSION = session_id
    _INTERACTIVE_KEY = hold_key
    _INTERACTIVE_EPOCH += 1


def _clear_interactive_open() -> None:
    """Drop the interactive-open stamp (a stale hold's stamp must not outlive it)."""
    global _INTERACTIVE_AT, _INTERACTIVE_SESSION, _INTERACTIVE_KEY, _INTERACTIVE_EPOCH
    _INTERACTIVE_AT = 0.0
    _INTERACTIVE_SESSION = None
    _INTERACTIVE_KEY = None
    _INTERACTIVE_EPOCH += 1


def interactive_open_remaining(window_s: float | None = None) -> float:
    """Seconds left in the interactive-open window (0.0 when clear).

    A stamp made by a paint hold that is already older than
    :data:`_YIELD_HOLD_STALE_S` reads as clear: it is not an interactive open
    still being painted (same staleness rule as :func:`_young_hold_besides`).
    While that hold is STILL LIVE in ``_PAINT_HOLDS`` and younger than the
    staleness cap the open is in flight -- not only the trailing window after
    its last take/release stamp -- so the remaining time runs to the staleness
    cap: an open whose first frame takes 300-800 ms does not lose deferral for
    its middle (the trailing stamp alone covered only 0.3 s). Callers stay
    bounded per call by their own deferral budget
    (:data:`_INTERACTIVE_DEFER_BUDGET_S`).
    ``_PAINT_HOLD_SINCE.get``/``_PAINT_HOLDS.get`` are one C-level read each,
    safe from worker threads like the other hold-table reads.
    """
    now = time.monotonic()
    key = _INTERACTIVE_KEY
    remaining = 0.0
    if key is not None:
        since = _PAINT_HOLD_SINCE.get(key)
        if since is not None:
            hold_left = since + _YIELD_HOLD_STALE_S - now
            if hold_left <= 0.0:
                return 0.0
            if _PAINT_HOLDS.get(key):
                remaining = hold_left
    at = _INTERACTIVE_AT
    if at > 0.0:
        if window_s is None:
            window_s = _INTERACTIVE_WINDOW_S
        trailing = at + window_s - now
        if trailing > remaining:
            remaining = trailing
    return remaining if remaining > 0.0 else 0.0


def interactive_open_recent(window_s: float | None = None) -> bool:
    """Whether an interactive open happened within the trailing window."""
    return interactive_open_remaining(window_s) > 0.0


def _interactive_open_recent_besides(session_id: str | None) -> bool:
    """Recent interactive activity for a conversation OTHER than ``session_id``.

    The own-session exemption for scans (:func:`_yield_to_other_opens`): a
    background refresh of this conversation does not yield to this
    conversation's own open, mirroring ``_young_hold_besides(own)``.
    """
    if session_id is not None and _INTERACTIVE_SESSION == session_id:
        return False
    return interactive_open_recent()


def defer_to_interactive_open(
    *,
    budget_s: float | None = None,
    window_s: float | None = None,
) -> float:
    """Wait in GIL-releasing slices while interactive open activity is recent.

    Synchronous sender: safe from worker threads (the scan, read-model and
    wire-state callers run on pool threads). Returns the seconds spent waiting.
    Never waits past ``budget_s`` (default :data:`_INTERACTIVE_DEFER_BUDGET_S`),
    and returns at once (one float compare) when no open is recent -- the
    common case in every non-desktop process.
    """
    if budget_s is None:
        budget_s = _INTERACTIVE_DEFER_BUDGET_S
    spent = 0.0
    deadline = time.monotonic() + budget_s
    while True:
        now = time.monotonic()
        # Staleness-aware: a stamp made by a hold past the staleness cap reads
        # as clear (``interactive_open_remaining``).
        remaining = interactive_open_remaining(window_s)
        if remaining <= 0.0:
            return spent
        budget_left = deadline - now
        if budget_left <= 0.0:
            return spent
        token = _interactive_window_token()
        headroom = _yield_headroom(token)
        if headroom <= 0.0:
            return spent
        time.sleep(min(_YIELD_SLICE_S, remaining, budget_left, headroom))
        elapsed = time.monotonic() - now
        spent += elapsed
        _charge_yield(token, elapsed)


async def defer_to_interactive_open_async(
    session_id: str | None = None,
    *,
    budget_s: float | None = None,
    window_s: float | None = None,
) -> float:
    """Async twin of :func:`defer_to_interactive_open` (never blocks the loop).

    ``session_id`` names the conversation this caller works for. When the
    latest interactive open is THAT conversation the deferral is skipped: a
    click's own cold facade build IS its first frame and must not wait out the
    window its own request started. Any other conversation (or a settings
    pick, which exempts nobody) defers.
    """
    if budget_s is None:
        budget_s = _INTERACTIVE_DEFER_BUDGET_S
    spent = 0.0
    deadline = time.monotonic() + budget_s
    while True:
        now = time.monotonic()
        if session_id is not None and _INTERACTIVE_SESSION == session_id:
            return spent
        remaining = interactive_open_remaining(window_s)
        if remaining <= 0.0:
            return spent
        budget_left = deadline - now
        if budget_left <= 0.0:
            return spent
        token = _interactive_window_token()
        headroom = _yield_headroom(token)
        if headroom <= 0.0:
            return spent
        await asyncio.sleep(min(_YIELD_SLICE_S, remaining, budget_left, headroom))
        elapsed = time.monotonic() - now
        spent += elapsed
        _charge_yield(token, elapsed)


#: The pause callable the CURRENT background refresh honours; ``None`` (every
#: synchronous caller: the TUI, peer cycle display, tests) means never pause.
_YIELD_TO: contextvars.ContextVar[Callable[[], None] | None] = contextvars.ContextVar(
    "transcript_index_yield_to", default=None
)
#: Optional already-decoded stale index handed from ``checkpoints_view`` into
#: ``start_refresh`` so ``refresh_index`` avoids decoding a huge ``.snapshot`` twice.
_PREVIOUS_INDEX: contextvars.ContextVar["TranscriptIndex | None"] = contextvars.ContextVar(
    "transcript_index_previous_index", default=None
)
#: Optional ``ServerExecutors``-like object handed from ``checkpoints_view`` (or
#: server callers) into ``start_refresh`` without changing its two-argument
#: signature that tests and callers substitute.
_REFRESH_EXECUTORS: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "transcript_index_refresh_executors", default=None
)


def _executor_lane(executors: Any, *lanes: str) -> Any:
    if executors is None or getattr(executors, "closed", False):
        return None
    for lane in lanes:
        pool = getattr(executors, lane, None)
        if pool is not None:
            return pool
    return None


async def _run_off_loop(
    executors: Any,
    lanes: tuple[str, ...],
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run ``fn`` on the first available executor lane, preserving contextvars.

    Falls back to :func:`asyncio.to_thread` when ``executors`` is ``None`` or
    does not expose any named lane (CLI, mobile relay, standalone tests).
    """
    pool = _executor_lane(executors, *lanes)
    if pool is None:
        return await asyncio.to_thread(fn, *args, **kwargs)
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    call = functools.partial(ctx.run, fn, *args, **kwargs)
    return await loop.run_in_executor(pool, call)


def _yield_to_other_opens(
    own: tuple[str, str], config_dir: str | Path, session_id: str
) -> Callable[[], None]:
    """The ``yield_to`` callable for one background refresh of ``own``.

    Yields to ANOTHER conversation's open (its paint hold, or the trailing
    interactive-open window) and to a settings pick; this conversation's own
    open is exempt (see ``_yield_target_token``), so a refresh of the
    conversation being opened does not pause for that open's own hold.
    """
    spent = 0.0
    #: ``None`` until another hold is first seen; then whether this scan may yield.
    unpayable: bool | None = None

    def may_yield() -> bool:
        nonlocal unpayable
        if unpayable is None:
            journal = _stat_or_none(_journal_path(config_dir, session_id))
            if journal is None:
                unpayable = False
            else:
                # Hydration counts here too (memo miss only), so this pause and
                # ``refresh_paused_for_paint`` -- which mirrors it -- keep
                # agreeing with ``_defer_for_paint`` about what is unpayable.
                has_previous, rederive, hydration = _paint_refresh_cost(
                    config_dir, session_id, journal
                )
                unpayable = not scan_payable_in_budget(
                    journal.st_size,
                    has_previous=has_previous,
                    rederive_bytes=rederive,
                    hydration_bytes=hydration,
                    wait_s=_FIRST_PAINT_WAIT_S,
                )
        return unpayable

    def pause() -> None:
        nonlocal spent
        if spent >= _YIELD_BUDGET_S:
            return
        token = _yield_target_token(own, session_id)
        if token is None or _yield_headroom(token) <= 0.0:
            return
        if not may_yield():
            return
        # Never sleep while holding the session's build lock: a request-path
        # read waiting on it must not sit behind a paused holder.
        with _build_lock_handoff():
            while spent < _YIELD_BUDGET_S:
                target = _yield_target_token(own, session_id)
                if target is None or not may_yield():
                    break
                headroom = _yield_headroom(target)
                if headroom <= 0.0:
                    break
                # Measured, not counted: on a loaded host a 2 ms sleep can
                # overrun several-fold, and the budget is a wall-clock promise.
                started = time.monotonic()
                time.sleep(min(_YIELD_SLICE_S, headroom))
                elapsed = time.monotonic() - started
                spent += elapsed
                _charge_yield(target, elapsed)

    return pause


def _young_hold_besides(own: tuple[str, str] | None) -> bool:
    """Whether a paint hold younger than the staleness cap is live for any key but ``own``."""
    holds = _PAINT_HOLDS
    if len(holds) <= (1 if own is not None and own in holds else 0):
        return False  # the common case: one len, no copy
    cutoff = time.monotonic() - _YIELD_HOLD_STALE_S
    return any(k != own and t > cutoff for k, t in _PAINT_HOLD_SINCE.copy().items())


def yield_to_any_open() -> Callable[[], None]:
    """A pause for work that NO first frame waits on: the library indexer (R3).

    WHY (conversation-first-paint, residual tail R3, 2026-10-27). The library
    indexer's thread reacts to a journal's FSEvents by scanning it at once --
    which is precisely when the user is opening it (a conversation that just
    synced, was copied in, or finished a turn). It is not a ``start_refresh``
    task, so the per-refresh rule above never applied: on a real ``lop serve``
    at load 30-80 it spent a median 264 ms of GIL-holding CPU inside the open
    of the 51.7 MB journal it was scanning (miss shape, 301 ms median; with this
    pause, spike ``libyield``, 166 ms).

    THE SAME RULE, MINUS THE PAYABLE EXEMPTION. Same slice, same cumulative
    :data:`_YIELD_BUDGET_S` per returned pause (one indexer batch), same
    :data:`_YIELD_HOLD_STALE_S` cap on a leaked hold, and the open of the very
    journal being scanned wins as well (no per-session exemption here: that is
    the measured case). Same per-open charge cap as the refresh pause. The
    refresh rule's "payable"
    exemption does not apply, deliberately: no
    caller holds a budget on this thread's progress (the request-path ledger
    reads never install a pause, and a lock they lose to a paused batch answers
    from the last published scan, its documented non-blocking behaviour).
    Content is unaffected: lines are consumed in the same order, only later.
    """
    spent = 0.0

    def pause() -> None:
        nonlocal spent
        if spent >= _YIELD_BUDGET_S:
            return
        with _build_lock_handoff():
            while spent < _YIELD_BUDGET_S:
                token = _yield_target_token(None, None)
                if token is None:
                    break
                headroom = _yield_headroom(token)
                if headroom <= 0.0:
                    break
                started = time.monotonic()
                time.sleep(min(_YIELD_SLICE_S, headroom))
                elapsed = time.monotonic() - started
                spent += elapsed
                _charge_yield(token, elapsed)

    return pause


def refresh_deferred(config_dir: str | Path, session_id: str) -> bool:
    """Whether this session's in-flight refresh is waiting on a paint hold.

    The open frame's question: a task in this state cannot finish before the
    hold its own request owns is released, so awaiting it would only spend the
    snapshot budget idle.
    """
    return _key(config_dir, session_id) in _DEFERRED


def paint_hold_live(config_dir: str | Path, session_id: str) -> bool:
    """Whether a desktop first-frame paint hold is live for this session.

    The route takes it from its entry until the snapshot frame is written, so
    while it is held any refresh a bridge starts from the open path is priced
    against that frame's own budget (``OPEN_FRAME_SNAPSHOT_BUDGET_S``), not the
    manifest's longer first-paint wait. One dict lookup.
    """
    return bool(_PAINT_HOLDS.get(_key(config_dir, session_id)))


def refresh_paused_for_paint(
    config_dir: str | Path,
    session_id: str,
    *,
    wait_s: float = _FIRST_PAINT_WAIT_S,
) -> bool:
    """Whether awaiting this session's refresh from inside its own open is futile.

    :func:`refresh_deferred`, plus a refresh ALREADY RUNNING while an
    interactive open is being painted: an unpayable scan cannot land inside the
    snapshot budget, so the open frame's ``asyncio.wait`` would idle the whole
    remaining budget for the same ``building`` answer. The gate is "futile to
    await", NOT the scan's pause predicate: the own-session exemption in
    :func:`_yield_target_token` lets an own scan run unpaused, but an unpayable
    one still cannot land inside ``OPEN_FRAME_SNAPSHOT_BUDGET_S``, so the
    frame must answer ``building`` at once instead of awaiting it. Any live
    young paint hold (this session's own included) or a recent interactive
    window, then in-flight + :func:`scan_payable_in_budget`. Loop thread; two
    ``stat`` calls, and only while an open is live.

    ``wait_s`` IS THE BUDGET THE CALLER ACTUALLY HAS. It defaults to the
    manifest's ``_FIRST_PAINT_WAIT_S`` (0.2 s); the desktop event stream's
    snapshot budget is ``open_frame.OPEN_FRAME_SNAPSHOT_BUDGET_S`` (0.12 s) and
    it passes that, because a hydration or scan priced payable against 0.2 s
    can still be impossible to land inside 0.12 s -- the wait would burn the
    snapshot's whole budget for the same ``building`` frame, and the refresh
    would start its GIL-heavy decode beside the frame being built. Same
    predicate, same constants, only the wait it is priced against is the
    caller's own.
    """
    if refresh_deferred(config_dir, session_id):
        return True
    key = _key(config_dir, session_id)
    # "Futile to await", not the scan-pause predicate: include this session's
    # own open here (``None`` exempts nothing) -- an unpaused unpayable own
    # scan still cannot land inside the frame's snapshot budget.
    if not (_young_hold_besides(None) or interactive_open_recent()):
        return False
    entry = _IN_FLIGHT.get(key)
    if entry is None or entry[0] is not asyncio.get_running_loop() or entry[1].done():
        return False
    journal = _stat_or_none(_journal_path(config_dir, session_id))
    if journal is None:
        return False
    has_previous, rederive, hydration = _paint_refresh_cost(config_dir, session_id, journal)
    return not scan_payable_in_budget(
        journal.st_size,
        has_previous=has_previous,
        rederive_bytes=rederive,
        hydration_bytes=hydration,
        wait_s=wait_s,
    )


def _defer_for_paint(
    config_dir: str | Path,
    session_id: str,
    *,
    wait_s: float = _FIRST_PAINT_WAIT_S,
) -> asyncio.Event | None:
    """The hold event a NEW refresh must wait on, or ``None`` to start now.

    Decided synchronously when the task is created, so :func:`refresh_deferred`
    is already true for the caller that just started it. Costs nothing when no
    hold is live (one dict lookup -- every non-desktop process); otherwise two
    ``stat`` calls, the same cost ``fresh_resident`` already pays on the loop.
    """
    key = _key(config_dir, session_id)
    if not _PAINT_HOLDS.get(key):
        return None
    entry = _PAINT_RELEASED.get(key)
    if entry is None or entry[0] is not asyncio.get_running_loop():
        return None
    journal = _stat_or_none(_journal_path(config_dir, session_id))
    if journal is None:
        return None
    # HYDRATION COUNTS, BUT ONLY WHEN THIS PROCESS WOULD ACTUALLY DECODE
    # (first-paint S1, 2026-11-24). #3111 left this admission on rederivation
    # alone: ready read-model consumers never reach here (they answer WITHOUT
    # scheduling a refresh), so this flight serves only FALLBACKS -- missing,
    # stale or corrupt projections -- and #3111's rule was that readiness is
    # never traded for latency: a fallback must keep the original admission
    # and wait, never be stranded behind a hold deferred for a request that
    # failed. That rule still holds here, because the deferral below remains
    # "unpayable by ``scan_payable_in_budget``", the same predicate the frame's
    # wait is planned with, with the decode priced at its FASTEST measured rate
    # (:data:`_HYDRATION_DECODE_BYTES_PER_S`): a refresh it refuses could not
    # have landed inside the first-paint wait, so that frame was ``building``
    # either way (#3111's own HIT cells answered ``building`` 6/6 after paying
    # the wait), while a decode that could land is still admitted and waited
    # for (``test_disk_fallback_keeps_original_admission_and_derives_all_facts``). What
    # changes is who pays the decode: the open no longer loses its event loop
    # to a GIL-holding ``json.loads`` (1.6 s on a 90 MB index); the fallback
    # serves ``building`` at once and the refresh starts when the snapshot is
    # written, bounded by :data:`_PAINT_HOLD_CEILING_S` like any deferral.
    # A memo HIT charges nothing (see :func:`_paint_refresh_cost`), so a
    # refresh this process can serve from its parse keeps the original
    # admission exactly.
    has_previous, rederive, hydration = _paint_refresh_cost(config_dir, session_id, journal)
    if scan_payable_in_budget(
        journal.st_size,
        has_previous=has_previous,
        rederive_bytes=rederive,
        hydration_bytes=hydration,
        wait_s=wait_s,
    ):
        return None
    return entry[1]


def _active_other_paint_events(
    exclude_key: tuple[str, str], loop: asyncio.AbstractEventLoop
) -> list[asyncio.Event]:
    """Fresh paint-release events held by OTHER sessions on ``loop``."""
    now = time.monotonic()
    events: list[asyncio.Event] = []
    for other_key, count in list(_PAINT_HOLDS.items()):
        if other_key == exclude_key or count <= 0:
            continue
        since = _PAINT_HOLD_SINCE.get(other_key)
        if since is None or now - since > _YIELD_HOLD_STALE_S:
            continue
        entry = _PAINT_RELEASED.get(other_key)
        if entry is not None and entry[0] is loop and not entry[1].is_set():
            events.append(entry[1])
    return events


def _is_unpayable_refresh(config_dir: str | Path, session_id: str) -> bool:
    journal = _stat_or_none(_journal_path(config_dir, session_id))
    if journal is None:
        return False
    has_previous, rederive, hydration = _paint_refresh_cost(config_dir, session_id, journal)
    return not scan_payable_in_budget(
        journal.st_size,
        has_previous=has_previous,
        rederive_bytes=rederive,
        hydration_bytes=hydration,
        wait_s=_FIRST_PAINT_WAIT_S,
    )


def _touch_resident(key: tuple[str, str]) -> None:
    """Mark a session served from ``_RESIDENT`` as in use.

    Its parse memo too: a page polling a quiet session never reads that memo, which
    would otherwise look idle and be dropped just before the session's next append.
    All ``_RESIDENT*`` state is touched under ``_PARSED_LOCK``: the trimmer runs on
    that lock from worker and timer threads.
    """
    with _PARSED_LOCK:
        if key in _RESIDENT:
            _RESIDENT.move_to_end(key)
            _RESIDENT_USED[key] = time.monotonic()
        _touch_parsed_locked(str(index_path(*key)))


def _remember(key: tuple[str, str], index: TranscriptIndex, cache_mtime: float | None) -> None:
    """Keep a just-built index resident (loop thread only), with the cache
    file's mtime it must still match to be served from here."""
    global _RESIDENT_BYTES
    est_bytes = _estimate_index_bytes(index)
    with _PARSED_LOCK:
        prev_size = _RESIDENT_SIZES.pop(key, 0)
        _RESIDENT_BYTES = max(0, _RESIDENT_BYTES - prev_size)
        _RESIDENT[key] = index
        _RESIDENT_SIZES[key] = est_bytes
        _RESIDENT_BYTES += est_bytes
        _RESIDENT.move_to_end(key)
        if cache_mtime is None:
            _RESIDENT_STAMP.pop(key, None)
        else:
            _RESIDENT_STAMP[key] = cache_mtime
        _RESIDENT_USED[key] = time.monotonic()
        # Same budgets as the parse memo: count and ceiling trim at once; over the
        # resting budget a single entry stays while in use and is released on idle.
        _trim_parsed_locked()


def resident(config_dir: str | Path, session_id: str) -> TranscriptIndex | None:
    """The resident parsed index for a session, when one is held."""
    key = _key(config_dir, session_id)
    with _PARSED_LOCK:
        entry = _RESIDENT.get(key)
        if entry is not None:
            _RESIDENT.move_to_end(key)
            _RESIDENT_USED[key] = time.monotonic()
    return entry


def _journal_order_doc(
    index: TranscriptIndex | FrameSelection, entry_id: str, seq: int, role: str
) -> MessageDoc | None:
    """Exact existing doc at a raw ordinal; no body/history scan or role guess."""
    if type(seq) is not int or seq < 0 or index.journal_rows.get(entry_id) != seq:
        return None
    at = bisect_left(index.messages, seq, key=lambda doc: doc.seq)
    if at == len(index.messages):
        return None
    doc = index.messages[at]
    return (
        doc
        if doc.id == entry_id and doc.seq == seq and doc.role == role and not doc.injected
        else None
    )


def journal_order_opener(
    index: TranscriptIndex | FrameSelection, entry_id: str, seq: int
) -> tuple[str, int] | None:
    """The genuine run opener of an exact source assistant, not a viewer guess.

    Sparse ready corrections previously stated an assistant's coordinate while
    its optimistic opening user still had none. The desktop then correctly put
    the known assistant before the unknown suffix. Close that metadata dependency
    with the user's REAL coordinate; do not invent its slot, re-rank the known
    reply, or infer a parent from a last-user/admission/frame/generation scan.

    MessageDoc.seq, RunRecord.first_seq/last_seq and journal_rows all derive from
    the SAME _Row.ordinal, which counts every complete journal line (including
    invisible/prune/tool rows). These are not display/turn ordinals. Exact role,
    raw ID, membership and opener-first equality are each necessary: run_key can
    name a tool/marker, a steer does not become a new opener, and head-cut/injected
    inputs have no genuine opening user to contribute. The existing source
    signature/freshness gate belongs to the caller; this helper never grants it.

    Both sequences are scan ordered. Keyed bisects read only a bounded number of
    existing records, with no whole-history walk, new cache, body or journal read.
    Missing proof (including an old cache without docs/runs) contributes nothing.
    """
    if not index.journal_generation or type(seq) is not int or seq < 0:
        return None
    if _journal_order_doc(index, entry_id, seq, "assistant") is None:
        return None
    run_at = bisect_right(index.runs, seq, key=lambda run: run.first_seq) - 1
    if run_at < 0:
        return None
    run = index.runs[run_at]
    if not (run.first_seq <= seq <= run.last_seq) or not run.opening_user_id:
        return None
    opener_id = run.opening_user_id
    opener_seq = index.journal_rows.get(opener_id)
    if not isinstance(opener_id, str) or not 1 <= len(opener_id) <= 128:
        return None  # the existing source-metadata raw-ID wire bound, not truncation
    if type(opener_seq) is not int or opener_seq != run.first_seq or not (0 <= opener_seq < seq):
        return None
    if _journal_order_doc(index, opener_id, opener_seq, "user") is None:
        return None
    return opener_id, opener_seq


def journal_order_correction_batches(
    index: TranscriptIndex | FrameSelection, rows: list[dict[str, Any]]
) -> Iterator[list[dict[str, Any]]]:
    """Pack existing ready metadata into <=128-row dependency-closed events.

    Call only after every descriptor's original page signature matches this fresh
    index, as DesktopSessionBridge's correction already requires. A newly known
    assistant travels with its exact run-opening user's coordinate in the SAME
    event: flushing 127 rows before a pair is intentional. Re-include the opener
    in each new event rather than globally deduplicating it, since a viewer may
    join/replay from a later receipt. No user body/new record is published here.
    """
    # Also send already-supplied genuine user facts first. A requested steer U2
    # is not the run opener, but splitting its true coordinate behind A2 at a
    # frame boundary would repeat the race. This partitions only bounded INPUT
    # descriptors by exact source proof; it never selects a last user from history.
    # Ordering user rows ahead of the others is deliberate: the viewer orders by
    # the stored journal_seq, not by arrival, so this only matters for the ONE
    # event boundary a flush can fall on — and the opener is re-prepended into
    # each later event, so a split pair is still emitted user-first there too.
    users: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for row in rows:
        entry_id = row.get("id")
        seq = row.get("journal_seq")
        # The `type(seq) is int` guard is required for type narrowing only: the
        # underlying lookup already rejects non-int ordinals, so it adds no
        # authority — it just lets the callers below type-check.
        is_user = (
            isinstance(entry_id, str)
            and type(seq) is int
            and _journal_order_doc(index, entry_id, seq, "user") is not None
        )
        (users if is_user else others).append(row)
    chunk: list[dict[str, Any]] = []
    in_chunk: set[str] = set()
    for row in users + others:
        entry_id = row.get("id")
        seq = row.get("journal_seq")
        opener = (
            journal_order_opener(index, entry_id, seq)
            if isinstance(entry_id, str) and type(seq) is int
            else None
        )
        dependency = (
            {"id": opener[0], "type": "message", "role": "user", "journal_seq": opener[1]}
            if opener is not None
            else None
        )
        unit = (
            [dependency] if dependency is not None and dependency["id"] not in in_chunk else []
        ) + [row]
        if len(chunk) + len(unit) > 128:
            yield chunk
            chunk = []
            in_chunk.clear()
            # A dependency present in the old chunk is not proof in this event.
            unit = ([dependency] if dependency is not None else []) + [row]
        chunk.extend(unit)
        in_chunk.update(item["id"] for item in unit)
    if chunk:
        yield chunk


def apply_journal_order(
    root: Path,
    session_id: str,
    answer: dict[str, Any],
    source: tuple[int, int, float] | None,
    ids: list[str],
) -> bool:
    """Join owner coordinates only when page and resident index share a witness.

    Both desktop-local and peer-stored reads must use this equality check:
    current disk state alone cannot attest rows read before a concurrent rewrite.
    False leaves the page untouched; each transport owns its readiness policy.
    """
    index = fresh_resident(root, session_id)
    if index is None or not index.journal_generation or source is None:
        return False
    if source != (index.sig.get("inode"), index.sig.get("size"), index.sig.get("mtime")):
        return False
    if any(row["id"] not in index.journal_rows for row in answer["entries"]):
        return False
    answer["entries"] = [
        {**row, "journal_seq": index.journal_rows[row["id"]]} for row in answer["entries"]
    ]
    answer["journal_order_state"] = "ready"
    answer["journal_generation"] = index.journal_generation
    answer["journal_ordinals"] = {
        id_: index.journal_rows[id_] for id_ in ids if id_ in index.journal_rows
    }
    # The synchronous ready page has the same sparse-A race as the asynchronous
    # correction. Carry actual opener coordinates as bounded source sidecars,
    # never user bodies: at most one extra ID per bounded page/request identity.
    # Missing-ID reporting still describes ONLY the IDs the caller requested.
    for id_ in dict.fromkeys([row["id"] for row in answer["entries"]] + ids):
        seq = index.journal_rows.get(id_)
        if seq is None:
            continue
        opener = journal_order_opener(index, id_, seq)
        if opener is not None:
            answer["journal_ordinals"][opener[0]] = opener[1]
    answer["journal_missing_ids"] = [id_ for id_ in ids if id_ not in index.journal_rows]
    return True


def fresh_resident(config_dir: str | Path, session_id: str) -> TranscriptIndex | None:
    """The resident index for a session, but only while it is still CURRENT.

    THE HOT-PATH DOOR, and it exists because the open cannot pay a scan. The
    resident index is revalidated against one stat of the journal plus the cache
    file's own mtime — the same two facts ``checkpoints_view``'s fast path reads
    — so a caller on a paint path gets either an index whose ``runs`` describe
    the journal as it is now, or ``None``. It never scans, never reads the cache
    file and never waits: the caller decides what to do with ``None`` (the open
    frame starts a refresh and answers without facts — see ``open_frame``).

    Synchronous on purpose. Its two ``stat`` calls — paid only on the resident
    branch — are microseconds, and the page builder's callers invoke it through
    ``asyncio.to_thread``, so there is no event loop to block — and keeping it
    sync is what lets it share the revalidation rule with the async callers
    instead of re-implementing it around ``await``.

    ONE CALLER IS ON THE EVENT LOOP, AND THAT IS BOUNDED. The desktop bridge's
    ``_warm_resident_scan`` asks this on the request's own thread to decide
    whether a background scan is owed at all; answering that costs a bare
    ``_RESIDENT.get()`` and no ``stat`` at all when nothing is resident, and the
    two stats above — tens of microseconds — when something is. Skipping the ask
    would mean arming a scan the cache is about to make pointless. Every other
    caller is still a worker, so the pair stays inside a frame's noise rather
    than on a paint path's budget.
    """
    key = _key(config_dir, session_id)
    with _PARSED_LOCK:
        index = _RESIDENT.get(key)
    if index is None:
        return None
    st, cache_st = _freshness_pair(config_dir, session_id)
    with _PARSED_LOCK:
        if _RESIDENT.get(key) is not index:
            return None
        stamp = _RESIDENT_STAMP.get(key)
        cache_stable = (stamp is None and cache_st is None) or (
            stamp is not None and cache_st is not None and stamp == cache_st.st_mtime
        )
        if st is not None and _sig_matches(index.sig, st) and cache_stable:
            _touch_resident(key)
            return index
    return None


#: Journals at or above this size are answered from the persisted read-model
#: companion (``index_read_model``) on the open path, and a companion answer no
#: longer arms a resident hydration for them. WHY 64 MiB, from data
#: (``docs/design/transcript-index-off-process.md``, "Measurements"): hydrating
#: a persisted index costs ~1.2-1.4 ms of GIL-held serve CPU per journal MB (86 ms
#: for the 70 MB fixture, ~1.1 s for the 808 MB anchor's 84 MB snapshot), all of
#: it uninterruptible ``json.loads`` plus typing, against the open frame's whole
#: 120 ms ``OPEN_FRAME_SNAPSHOT_BUDGET_S``; a companion read is page-bounded
#: (median 1.7 ms over 146 traced reads on the operator's desktop). At 64 MiB a
#: hydration is ~75 ms -- most of a frame -- while below it the measured 36.5 MB
#: case (25/25 companion reopens without a resident copy) keeps base's
#: resident-first behaviour unchanged. On the operator's machine (2026-11-18,
#: ``ls -S`` of session journals) the twelve largest live journals run
#: 174-827 MB, all well above the line.
COMPANION_FIRST_MIN_BYTES = 64 << 20


def companion_first(config_dir: str | Path, session_id: str) -> bool:
    """Whether this journal is large enough to serve opens from the companion.

    One ``stat``, no read: callers sit on the event loop (``fresh_resident``'s
    two stats are the precedent). A missing journal answers ``False`` so the
    caller keeps base's path, which already knows how to say "no journal".
    """
    st = _stat_or_none(_journal_path(config_dir, session_id))
    return st is not None and st.st_size >= COMPANION_FIRST_MIN_BYTES


def _join_across_loops(
    owner_loop: asyncio.AbstractEventLoop,
    owner: "asyncio.Task[Any]",
    loop: asyncio.AbstractEventLoop,
    session_id: str,
) -> "asyncio.Task[Any] | None":
    """A task on ``loop`` that settles with ``owner``'s outcome, or ``None``.

    Neither loop may touch the other's objects directly: asyncio tasks and
    futures are not thread-safe. So the done-callback is REGISTERED on the
    owner's loop (``call_soon_threadsafe``) and the result is DELIVERED on the
    joiner's loop the same way. ``None`` means the owner's loop refused the
    callback (it closed between the ``is_running`` check and now); the caller
    then starts its own scan, which is the pre-join behaviour and still correct
    (same journal, idempotent cache write). The joiner never cancels the
    owner: cancelling the proxy only abandons this caller's wait.
    """
    bridge: asyncio.Future[Any] = loop.create_future()

    def deliver(settled: "asyncio.Task[Any]") -> None:
        def settle() -> None:
            if bridge.done():
                return
            if settled.cancelled():
                # Review round 1, m2: the owner is only ever cancelled by its
                # own loop's teardown (the relay page loop cancels every pending
                # task on stop). Nobody cancelled THIS caller, so a borrowed
                # ``CancelledError`` would read as its own cancellation (a
                # ``persist_record`` under ``shield`` would abort its caller).
                # Report it as the failure it is.
                bridge.set_exception(RuntimeError("index refresh owner loop shut down"))
            elif settled.exception() is not None:
                bridge.set_exception(settled.exception())  # type: ignore[arg-type]
            else:
                bridge.set_result(settled.result())

        try:
            loop.call_soon_threadsafe(settle)
        except RuntimeError:
            pass  # The joiner's loop closed; nobody is left to answer.

    try:
        owner_loop.call_soon_threadsafe(owner.add_done_callback, deliver)
    except RuntimeError:
        return None

    async def _joined() -> Any:
        return await bridge

    return loop.create_task(_joined(), name=f"transcript-index-join:{session_id}")


def current_without_build(config_dir: str | Path, session_id: str) -> TranscriptIndex | None:
    """A CURRENT index for the session if one is already in memory; never builds.

    For callers whose contract is "never a scan" but which run synchronously —
    several on an event loop (the TUI's render path, the runtime's
    ``history_page``). Two sources, both bounded by a few ``stat`` calls:

    1. :func:`fresh_resident` — the index a refresh left resident here.
    2. The persisted publication, but ONLY when this process has already parsed
       that exact head (the parse memo, keyed by the head's ino/size/mtime) AND
       its signature still matches the journal. A cold parse is deliberately
       NOT done here: on an anchor-sized session decoding the document is
       hundreds of milliseconds, which is exactly the stall this door exists to
       keep off the caller. :func:`start_refresh` performs that parse off the
       loop and leaves the result resident for the next ask.

    ``None`` means "not ready"; pair it with :func:`arm_refresh` to start one.
    """
    index = fresh_resident(config_dir, session_id)
    if index is not None:
        return index
    path = index_path(config_dir, session_id)
    try:
        st = path.stat()
        journal_st = _journal_path(config_dir, session_id).stat()
    except OSError:
        return None
    identity = (st.st_ino, st.st_size, st.st_mtime_ns)
    with _PARSED_LOCK:
        memo = _PARSED.get(str(path))
    if memo is None or memo[0] != identity or memo[3].get("version") != TRANSCRIPT_INDEX_VERSION:
        return None
    view = memo[1]
    if not view.journal_generation or not _sig_matches(view.sig, journal_st):
        return None
    return _detached(view, identity)


def in_flight_refresh(config_dir: str | Path, session_id: str) -> "asyncio.Task[Any] | None":
    """The refresh task running for this session on the CALLING loop, if any.

    For a reader that answered "not ready" and wants to re-ask once the armed
    refresh lands (``mobile/peer_cycles.py``), without polling and without
    arming anything itself. Either the task this loop owns or, when the build
    is owned by another live loop, the proxy :func:`start_refresh` gave this
    loop (``_JOINED``; review round 1, m1 — before it the lookup answered
    ``None`` after a cross-loop join and the reader never re-asked). ``None``
    off a loop, or when nothing for this loop is still running.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    key = _key(config_dir, session_id)
    for table in (_IN_FLIGHT, _JOINED):
        entry = table.get(key)
        if entry is not None and entry[0] is loop and not entry[1].done():
            return entry[1]
    return None


def arm_refresh(config_dir: str | Path, session_id: str) -> "asyncio.Task[Any] | None":
    """Start (or join) the background refresh WITHOUT awaiting it.

    Returns the task now in flight for the caller's loop — the owned task, or
    the cross-loop proxy :func:`start_refresh` hands a joiner — so a reader
    that answered "not ready" can re-ask on its completion without polling
    (``mobile/peer_cycles.py``). Returning the task itself, rather than having
    the reader look it up again, is what makes the proxy visible: proxies are
    never recorded in ``_IN_FLIGHT`` (review round 1, m1). ``None`` when the
    calling thread runs no event loop (a ``to_thread`` worker):
    ``start_refresh`` is loop-resident and there is no loop here to own the
    task; such callers build directly instead (see
    ``peer_cycle_display._index_or_arm``).
    The failed build's exception is retrieved here because this caller owns no
    await on the task (the point is not to wait); an unobserved failure would
    surface as a second, misleading traceback at GC.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return None
    try:
        task, _started = start_refresh(config_dir, session_id)
    except Exception:  # noqa: BLE001 — a refresh is an optimisation, not the answer
        logger.debug("index refresh arm failed for %s", session_id, exc_info=True)
        return None
    task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    return task


def start_refresh(
    config_dir: str | Path,
    session_id: str,
    *,
    wait_s: float | None = None,
) -> "tuple[asyncio.Task[Any], bool]":
    """Start (or join) the background refresh for one session.

    Single-flight per session, with the strong reference asyncio tasks need —
    a bare ``create_task`` has only a weak referent and would be collected
    mid-flight (the pattern serving.py uses for the same reason).

    SINGLE-FLIGHT SPANS THE PROCESS'S LOOPS, not just one loop. ``lop serve``
    runs the desktop bridge on its main loop and the relay's stored-page reads
    on the relay's own page loop; both open the same journal when a viewer
    opens a conversation, and before this join each started its own scan of it
    (the transcript-index ADR's caller map, ``relay.py`` "duplicated, not
    joined"). A caller on another loop whose recorded task is still running
    on a LIVE loop now gets a proxy task on its own loop that settles with the
    owner's result (see :func:`_join_across_loops`) — one scan, one
    ``index.refresh_start`` row. Only an entry whose loop has stopped (a closed
    ``asyncio.run``, a torn-down page loop) is replaced with a fresh task: its
    task can never finish, so joining it would hang the caller.

    Returns ``(task, started)``: ``started`` is True only when THIS call created
    the task, False when it joined one already in flight. The distinction is
    :func:`checkpoints_view`'s to spend — only the call that STARTS a build
    owes the first-paint wait for it (see the comment there for the measured
    cost of re-paying it on every poll).
    """
    key = _key(config_dir, session_id)
    loop = asyncio.get_running_loop()
    entry = _IN_FLIGHT.get(key)
    if entry is not None:
        entry_loop, task = entry
        if entry_loop is loop and not task.done():
            return task, False
        if entry_loop is loop:
            _IN_FLIGHT.pop(key, None)
        elif not task.done() and entry_loop.is_running():
            proxy = _join_across_loops(entry_loop, task, loop, session_id)
            if proxy is not None:
                _JOINED[key] = (loop, proxy)

                def _forget(done: "asyncio.Task[Any]", key: tuple[str, str] = key) -> None:
                    # Only this proxy's own entry: a newer join may have replaced it.
                    if _JOINED.get(key, (None, None))[1] is done:
                        _JOINED.pop(key, None)

                proxy.add_done_callback(_forget)
                return proxy, False

    previous_index = _PREVIOUS_INDEX.get()
    refresh_executors = _REFRESH_EXECUTORS.get()
    hold = _defer_for_paint(
        config_dir,
        session_id,
        wait_s=_FIRST_PAINT_WAIT_S if wait_s is None else wait_s,
    )
    if hold is not None:
        _DEFERRED.add(key)

    async def _run() -> TranscriptIndex | None:
        if hold is not None:
            # See "The paint hold" above: an unpayable cold scan starts once the
            # desktop's first frame is written, never later than the ceiling.
            try:
                await asyncio.wait_for(hold.wait(), _PAINT_HOLD_CEILING_S)
            except asyncio.TimeoutError:
                logger.warning(
                    "transcript index refresh for session %s waited the paint-hold "
                    "ceiling (%.0f s); starting it anyway",
                    session_id,
                    _PAINT_HOLD_CEILING_S,
                )
            finally:
                _DEFERRED.discard(key)
        # Global cross-session paint yield BEFORE entering ``refresh_index``
        # (so tab 1's whole-index ``json.loads`` cannot GIL-starve tabs 2-6
        # while they hold fresh paint holds). Bounded by ``_YIELD_BUDGET_S`` and
        # intentionally excluded from ``_DEFERRED`` so ``refresh_deferred``
        # continues to report only the session's own paint hold.
        running_loop = asyncio.get_running_loop()
        if _PAINT_HOLDS and (hold is not None or _is_unpayable_refresh(config_dir, session_id)):
            budget_end = time.monotonic() + _YIELD_BUDGET_S
            while True:
                other_events = _active_other_paint_events(key, running_loop)
                if not other_events:
                    break
                remaining = budget_end - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(other_events[0].wait(), remaining)
                except asyncio.TimeoutError:
                    break
        if open_trace.enabled():
            # The evidence row for the paint hold: its timestamp against the
            # route's ``a.wire.frame kind=snapshot`` row says whether the scan
            # started before or after the first frame was written.
            open_trace.mark("index.refresh_start", session=session_id, deferred=hold is not None)
        result: TranscriptIndex | None = None
        offloaded = False
        if (
            refresh_index is _ORIGINAL_REFRESH_INDEX
            and os.environ.get("LOCAL_OPERATOR_INDEX_SUBPROCESS") != "0"
        ):
            journal_stat = await _run_off_loop(
                refresh_executors,
                ("meta", "background"),
                _stat_or_none,
                _journal_path(config_dir, session_id),
            )
            if journal_stat is not None and journal_stat.st_size >= _SUBPROCESS_BUILD_MIN_BYTES:
                from local_operator.session import index_builder

                returncode = await _run_index_builder_subprocess(config_dir, session_id)
                if returncode == 0:
                    offloaded = True
                    # NOT deferred: this run IS the shared refresh task an
                    # interactive open awaits (``_frame_index`` waits up to its
                    # remaining snapshot budget), so a deferral here would make
                    # the open spend that budget on a sleeping task.
                    result = await _run_off_loop(
                        refresh_executors,
                        ("background",),
                        read_index,
                        config_dir,
                        session_id,
                    )
                elif returncode == index_builder.EXIT_BUSY:
                    # Another builder holds the machine-wide lock; do NOT fall
                    # back to an in-process huge-journal parse (defeats GIL
                    # isolation). Existing index/prefix keeps serving.
                    logger.debug(
                        "transcript index builder busy for session %s; "
                        "skipping in-process huge-journal parse",
                        session_id,
                    )
                    return None
                elif returncode is not None:
                    logger.warning(
                        "transcript index builder exited %d for session %s; "
                        "falling back in-process",
                        returncode,
                        session_id,
                    )
        if not offloaded:
            # Set in THIS task's own context, which ``to_thread`` copies into the
            # worker: only this refresh yields, and ``refresh_index``'s signature
            # (which tests and callers substitute) stays two-argument.
            _YIELD_TO.set(_yield_to_other_opens(key, config_dir, session_id))
            _PREVIOUS_INDEX.set(previous_index)
            try:
                result = await _run_off_loop(
                    refresh_executors, ("background",), refresh_index, config_dir, session_id
                )
            finally:
                # Drop the strong reference immediately once the worker finishes
                # instead of keeping a prior multi-MB TranscriptIndex pinned.
                _PREVIOUS_INDEX.set(None)
        if result is not None:
            from local_operator.session import index_read_model

            index_read_model.schedule_materialize(config_dir, session_id, result)
        return result

    async def _wrapped() -> TranscriptIndex | None:
        try:
            index = await _run()
        except Exception:
            _FAILURES[key] = time.monotonic()
            logger.warning(
                "transcript index refresh failed for session %s; serving the previous state",
                session_id,
                exc_info=True,
            )
            raise
        _FAILURES.pop(key, None)
        if index is not None:
            cache_mtime = _mtime_or_none(
                await _run_off_loop(
                    refresh_executors,
                    ("meta", "interactive"),
                    _stat_or_none,
                    index_path(config_dir, session_id),
                )
            )
            _remember(key, index, cache_mtime)
        return index

    task = loop.create_task(_wrapped(), name=f"transcript-index:{session_id}")
    _IN_FLIGHT[key] = (loop, task)

    def _drop(settled: "asyncio.Task[Any]") -> None:
        current = _IN_FLIGHT.get(key)
        if current is not None and current[1] is settled:
            _IN_FLIGHT.pop(key, None)
            # A task cancelled before its body ran never reached the ``finally``
            # that clears the deferred mark; a stale mark would make the open
            # frame skip a wait it could pay.
            _DEFERRED.discard(key)

    task.add_done_callback(_drop)
    return task, True


def resolve_naming_items(
    checkpoints: list[Checkpoint], naming: Any
) -> list[tuple[Checkpoint, Any]]:
    """Pair each checkpoint with the raw naming item its turn owns.

    THE ONE SPELLING of the turn policy, shared by the canonical manifest and the
    read model: a completion belongs to the LAST user checkpoint of its turn, and
    only a prompt-version-matching section supplies items at all.
    """
    section = naming if isinstance(naming, dict) else {}
    items = section.get("items") if section.get("prompt_version") == NAMING_PROMPT_VERSION else {}
    items = items if isinstance(items, dict) else {}
    users = {c.turn: c.id for c in checkpoints if c.kind == KIND_USER}
    return [
        (c, items.get(users.get(c.turn)) if c.kind == KIND_COMPLETION else None)
        for c in checkpoints
    ]


def checkpoint_entry(
    checkpoint: Checkpoint,
    item: Any,
    *,
    naming_state_fn: Any = None,
) -> dict[str, Any]:
    """Evaluate naming at read time: cooldown expiry needs no publication write."""
    if naming_state_fn is None:
        from local_operator.session import checkpoint_naming

        naming_state_fn = checkpoint_naming.naming_state

    entry = checkpoint.to_payload()
    if checkpoint.kind == KIND_COMPLETION:
        state = naming_state_fn(item)
        entry["naming"] = {
            "state": state,
            "name": item.get("name") if state == "ready" and isinstance(item, dict) else None,
            "summary": (
                (item.get("summary") or "") if state == "ready" and isinstance(item, dict) else None
            ),
        }
    return entry


def _manifest_state(
    session_id: str, state: str, index: TranscriptIndex | None, built_at: float | None
) -> dict[str, Any]:
    """The D9 wire shape for the checkpoints manifest."""
    checkpoints: list[dict[str, Any]] = []
    if index is not None:
        from local_operator.session import checkpoint_naming

        naming_state_fn = checkpoint_naming.naming_state
        checkpoints = [
            checkpoint_entry(c, item, naming_state_fn=naming_state_fn)
            for c, item in resolve_naming_items(index.checkpoints, index.naming)
        ]
    payload: dict[str, Any] = {"session_id": session_id, "index": {"state": state}}
    if built_at is not None:
        payload["index"]["built_at"] = built_at
    payload["checkpoints"] = checkpoints
    return payload


async def _manifest_state_off_loop(
    session_id: str,
    state: str,
    index: TranscriptIndex | None,
    built_at: float | None,
    *,
    executors: Any = None,
) -> dict[str, Any]:
    """Build the checkpoint manifest without holding the event loop.

    ``_manifest_state`` walks every checkpoint and calls ``to_payload`` for
    each. The largest live index measured here holds ~2,850 checkpoints and
    builds a ~1.5 MB manifest (2-4 ms warm, 98 ms first); a synchronous loop
    on its own, but the live-stall watchdog caught the main thread inside it
    behind a busy GIL. This is pure list/dict work over the resident index, so
    hand it to the interactive executor (fallback: default executor) the same
    way the surrounding freshness and probe reads run. Callers and tests of the
    synchronous helper are unchanged.
    """
    return await _run_off_loop(
        executors, ("interactive", "meta"), _manifest_state, session_id, state, index, built_at
    )


def _project_checkpoints(
    config_dir: str | Path, session_id: str
) -> tuple[Result, tuple[int, ...] | None]:
    """Get the compact answer or identify a shareable disk read in the same worker hop.

    An append changes only the journal, a naming write only the head. Replacing
    either file may preserve size and mtime. A poll after either change must be
    independent of an older probe still decoding the previous publication.
    Missing files have no reliable identity and no snapshot worth sharing.
    """
    projected = _read_model().checkpoint_manifest(config_dir, session_id, prefix_ok=True)
    if projected.state in ("ready", "building"):
        return projected, None
    journal, head = _freshness_pair(config_dir, session_id)
    if journal is None or head is None:
        return projected, None
    return projected, (
        journal.st_dev,
        journal.st_ino,
        journal.st_size,
        journal.st_mtime_ns,
        head.st_dev,
        head.st_ino,
        head.st_size,
        head.st_mtime_ns,
    )


async def checkpoints_view(
    config_dir: str | Path,
    session_id: str,
    *,
    wait_s: float = _FIRST_PAINT_WAIT_S,
    executors: Any = None,
) -> dict[str, Any]:
    """The ``sessions.checkpoints`` manifest for one local session.

    Fast path: the resident index, revalidated against one stat. Else the disk
    cache decides; a stale/missing cache starts a background build and awaits it
    only for the first-paint budget, answering ``building`` (with whatever the
    previous scan has) when it is still running. Only the poll that STARTS a
    build waits that budget; a poll that JOINS one answers ``building``
    immediately instead of re-awaiting the same build. A failure inside the
    cooldown answers ``error`` without hammering a broken journal.
    """
    key = _key(config_dir, session_id)
    with _PARSED_LOCK:
        resident_index = _RESIDENT.get(key)
    if resident_index is not None:
        st, cache_st = await _run_off_loop(
            executors, ("meta", "interactive"), _freshness_pair, config_dir, session_id
        )
        with _PARSED_LOCK:
            still = _RESIDENT.get(key) is resident_index
            stamp = _RESIDENT_STAMP.get(key)
        cache_stable = still and (
            # No cache file at all: an unwritable root never held one, so
            # nothing on disk could have moved — serve the resident rather
            # than rescanning on every poll (measured 1,2,3 scans across
            # successive calls before this clause; 1,1,1 with it, and the
            # module's promise is that an unwritable cache costs the SPEED of
            # the next read, never the read).
            (stamp is None and cache_st is None)
            # A file exists: it may only be served from when it is the same
            # one the entry was remembered under (patch_naming rewrites it).
            or (stamp is not None and cache_st is not None and stamp == cache_st.st_mtime)
        )
        if st is not None and _sig_matches(resident_index.sig, st) and cache_stable:
            _touch_resident(key)
            return await _manifest_state_off_loop(
                session_id,
                "ready",
                resident_index,
                _mtime_or_none(cache_st),
                executors=executors,
            )
    from local_operator.session import index_read_model

    projected, probe_identity = await _run_off_loop(
        executors, ("meta", "interactive"), _project_checkpoints, config_dir, session_id
    )
    if projected.state == "ready":
        return projected.value
    if projected.state == "building" and isinstance(projected.value, dict):
        # Companion answered with valid prefix checkpoints while non-neutral rows
        # appended: skip synchronous probe_index() / .snapshot JSON decode and
        # trigger background refresh (awaiting within wait_s only when cheap).
        failed_at = _FAILURES.get(key)
        if failed_at is not None and (time.monotonic() - failed_at) < _FAILURE_COOLDOWN_S:
            return {**projected.value, "index": {**projected.value["index"], "state": "error"}}
        head_info, head_identity = await _run_off_loop(
            executors,
            ("meta", "interactive"),
            _resume_head_and_identity,
            config_dir,
            session_id,
        )
        journal_st = await _run_off_loop(
            executors,
            ("meta", "interactive"),
            _stat_or_none,
            _journal_path(config_dir, session_id),
        )
        hydration_bytes = head_info[3] if head_info is not None else 0
        if head_identity is not None:
            with _PARSED_LOCK:
                memo = _PARSED.get(str(index_path(config_dir, session_id)))
            if memo is not None and memo[0] == head_identity:
                hydration_bytes = 0
        exec_token = _REFRESH_EXECUTORS.set(executors)
        try:
            task, started = start_refresh(config_dir, session_id)
        finally:
            _REFRESH_EXECUTORS.reset(exec_token)
        if started:
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            payable = hydration_bytes <= _PROBE_HYDRATION_HOLD_BYTES and scan_payable_in_budget(
                journal_st.st_size if journal_st is not None else None,
                has_previous=True,
                wait_s=wait_s,
            )
            if payable and not refresh_paused_for_paint(config_dir, session_id):
                done, _pending = await asyncio.wait({task}, timeout=wait_s)
                if task in done:
                    if task.cancelled() or task.exception() is not None:
                        return {
                            **projected.value,
                            "index": {**projected.value["index"], "state": "error"},
                        }
                    built = task.result()
                    if built is not None:
                        cache_st = await _run_off_loop(
                            executors,
                            ("meta", "interactive"),
                            _stat_or_none,
                            index_path(config_dir, session_id),
                        )
                        return await _manifest_state_off_loop(
                            session_id,
                            "ready",
                            built,
                            _mtime_or_none(cache_st),
                            executors=executors,
                        )
                    return await _manifest_state_off_loop(
                        session_id, "ready", None, None, executors=executors
                    )
        return projected.value

    # Guard against synchronous multi-megabyte .snapshot decode during paint holds.
    if _PAINT_HOLDS or refresh_paused_for_paint(config_dir, session_id):
        head_info, head_identity = await _run_off_loop(
            executors,
            ("meta", "interactive"),
            _resume_head_and_identity,
            config_dir,
            session_id,
        )
        hydration_bytes = head_info[3] if head_info is not None else 0
        if head_identity is not None:
            with _PARSED_LOCK:
                memo = _PARSED.get(str(index_path(config_dir, session_id)))
            if memo is not None and memo[0] == head_identity:
                hydration_bytes = 0
        if hydration_bytes > _PROBE_HYDRATION_HOLD_BYTES:
            failed_at = _FAILURES.get(key)
            if failed_at is not None and (time.monotonic() - failed_at) < _FAILURE_COOLDOWN_S:
                return await _manifest_state_off_loop(
                    session_id, "error", resident_index, None, executors=executors
                )
            exec_token = _REFRESH_EXECUTORS.set(executors)
            try:
                task, started = start_refresh(config_dir, session_id)
            finally:
                _REFRESH_EXECUTORS.reset(exec_token)
            if started:
                task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            return await _manifest_state_off_loop(
                session_id, "building", resident_index, None, executors=executors
            )

    # Legacy, stale, corrupt and archive cases still need the full probe.
    # Refresh coalescing comes too late for cold reads: each poll can already
    # have decoded the whole snapshot, tying up every interactive worker. Share
    # just that read until its last waiter leaves, on the original lane. Each
    # caller retains its own refresh budget, cancellation and mutable wire payload.
    worker = functools.partial(_run_off_loop, executors, ("interactive", "meta"))
    if probe_identity is None:
        probe = await worker(probe_index, config_dir, session_id)
    else:
        with open_io.use_worker(worker):
            probe = await open_io.offload_coalesced(
                ("checkpoint-probe", key, probe_identity), probe_index, config_dir, session_id
            )
    if probe.state == "missing":
        # No journal: a draft or a session with nothing written yet. An empty
        # manifest is the honest answer, matching history's empty page.
        return await _manifest_state_off_loop(session_id, "ready", None, None, executors=executors)
    if probe.state == "ready":
        if probe.index is not None and probe.built_at is not None:
            _remember(key, probe.index, probe.built_at)
            index_read_model.schedule_materialize(config_dir, session_id, probe.index)
        return await _manifest_state_off_loop(
            session_id, "ready", probe.index, probe.built_at, executors=executors
        )

    failed_at = _FAILURES.get(key)
    if failed_at is not None and (time.monotonic() - failed_at) < _FAILURE_COOLDOWN_S:
        return await _manifest_state_off_loop(
            session_id, "error", probe.index, probe.built_at, executors=executors
        )
    # Pass ``probe.index`` through the ``_PREVIOUS_INDEX`` ContextVar so
    # ``start_refresh`` stays strictly two-argument (many callers and tests
    # substitute ``start_refresh(config_dir, session_id)``).
    prev_token = _PREVIOUS_INDEX.set(probe.index)
    exec_token = _REFRESH_EXECUTORS.set(executors)
    try:
        task, started = start_refresh(config_dir, session_id)
    finally:
        _REFRESH_EXECUTORS.reset(exec_token)
        _PREVIOUS_INDEX.reset(prev_token)
    if started:
        # Retrieve a failed build's exception on every path that does not await
        # the task to completion. Both `building` answers do exactly that (the
        # unpayable budget below, and a wager that timed out), and an unobserved
        # failure would surface as a second, misleading traceback at GC. Same
        # shape as `desktop_sessions`' no-wait refresh.
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        # FIRST PAINT: only the call that STARTS the build owes this wait — the
        # rail's loading state must be able to appear within the budget (design
        # D3) even while the build runs on. The wait is a wager that the refresh
        # lands inside the budget and this answer can be `ready`.
        #
        # A USABLE PREVIOUS INDEX MAKES THAT WAGER NEARLY FREE (agent review
        # round 1, MAJOR-1): with one, `refresh_index` takes the incremental
        # path for a journal that grew on the same inode (measured: 2.1-2.4 ms
        # for a one-row append), so `asyncio.wait` returns at the build's own
        # time rather than at the budget. Gating that on TOTAL bytes refused a
        # wait that always pays, and answered `building` where the old answer was
        # `ready` — which the consumer does not re-read. So the size gate is for
        # the COLD case only, where the build is a full scan and the wait really
        # does cost the whole budget.
        #
        # NO `rederive_bytes` HERE, DELIBERATELY (conversation-first-paint R2).
        # The paint hold judges an incremental refresh by its re-read, because
        # there a wrong "payable" puts a 300-640 ms scan on the GIL beside a
        # first frame. This wager's errors run the other way: an over-generous
        # wait is an idle `await` (no CPU, no paint) that answers `building` at
        # the budget, while a refused wait answers `building` where the scan
        # might have landed — the regression QA Q1 pinned. And a refresh the
        # hold defers OR pauses is never awaited: the shared pause predicate
        # below uses the same original rederivation admission as the worker.
        # Ready probes still return above; changing their acquisition requires
        # complete witnessed facts, not replacing that ready answer with building.
        payable = scan_payable_in_budget(
            probe.journal_bytes, has_previous=probe.index is not None, wait_s=wait_s
        )
        if payable and not refresh_paused_for_paint(config_dir, session_id):
            done, _pending = await asyncio.wait({task}, timeout=wait_s)
            settled = task in done
        else:
            settled = False
    else:
        # JOINED an in-flight build: the starting call already owns the
        # first-paint wait for it, so re-awaiting it here would charge EVERY
        # poll the full budget for the same build (measured: 6 polls over one
        # 3.0 s bda7 scan, ~220 ms each). Answer from the task's own state
        # instead — near-zero wait — and let the shared path below serve a
        # build that settled since this poll joined it.
        settled = task.done()
    if not settled:
        return await _manifest_state_off_loop(
            session_id, "building", probe.index, probe.built_at, executors=executors
        )
    error = task.exception()
    if error is not None:
        return await _manifest_state_off_loop(
            session_id, "error", probe.index, probe.built_at, executors=executors
        )
    built = task.result()
    if built is not None:
        cache_st = await _run_off_loop(
            executors,
            ("meta", "interactive"),
            _stat_or_none,
            index_path(config_dir, session_id),
        )
        return await _manifest_state_off_loop(
            session_id, "ready", built, _mtime_or_none(cache_st), executors=executors
        )
    return await _manifest_state_off_loop(session_id, "ready", None, None, executors=executors)


def _stat_or_none(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError:
        return None


def _freshness_pair(
    config_dir: str | Path, session_id: str
) -> tuple[os.stat_result | None, os.stat_result | None]:
    """The journal and cache stats the resident ready path needs, ONE hop."""
    return (
        _stat_or_none(_journal_path(config_dir, session_id)),
        _stat_or_none(index_path(config_dir, session_id)),
    )


def _mtime_or_none(st: os.stat_result | None) -> float | None:
    return st.st_mtime if st is not None else None


def _reset_for_tests() -> None:
    """Drop the module's loop state (test isolation; never called in production).

    The in-process caches are keyed by config root, which tests frequently
    re-create under new ``tmp_path``s — but the LRU keeps up to
    :data:`_RESIDENT_SESSIONS` entries alive across them, so a suite must be
    able to start clean.
    """
    global _PARSED_BYTES, _PARSED_TRIM, _RESIDENT_BYTES
    global _INTERACTIVE_AT, _INTERACTIVE_SESSION, _INTERACTIVE_KEY, _INTERACTIVE_EPOCH
    _IN_FLIGHT.clear()
    _JOINED.clear()
    _INTERACTIVE_AT = 0.0
    _INTERACTIVE_SESSION = None
    _INTERACTIVE_KEY = None
    _INTERACTIVE_EPOCH = 0
    with _YIELD_CHARGE_LOCK:
        _YIELD_CHARGES.clear()
    with _PARSED_LOCK:
        _RESIDENT.clear()
        _RESIDENT_SIZES.clear()
        _RESIDENT_BYTES = 0
        _RESIDENT_STAMP.clear()
        _RESIDENT_USED.clear()
        _PARSED.clear()
        _PARSED_SIZES.clear()
        _PARSED_USED.clear()
        _PARSED_BYTES = 0
        if _PARSED_TRIM is not None:
            _PARSED_TRIM.cancel()
            _PARSED_TRIM = None
    _FAILURES.clear()
    _PAINT_HOLDS.clear()
    _PAINT_HOLD_SINCE.clear()
    _PAINT_RELEASED.clear()
    _DEFERRED.clear()
    # The read model's own in-process state is keyed by the same roots, so a
    # suite that re-creates a tmp_path must not inherit a memo or a remembered
    # publication failure from the previous one.
    from local_operator.session import index_read_model

    index_read_model.reset_for_tests()
