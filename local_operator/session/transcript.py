"""Append-only JSONL transcript store.

The transcript is the session's durable memory: every LLM-visible message,
every compaction marker, and every host custom entry (wake schedules, skill
prompts, …) is one line in ``<dir>/transcript.jsonl``.

Entry shape::

    {"id": ..., "ts": ..., "type": "message" | "compaction" | "custom" | "prune",
     "payload": {...}}

Replay semantics: the latest
compaction entry wins; ``build_llm_history`` returns a marker message for that
summary plus every entry from ``first_kept_entry_id`` onward — never anything
before it. Custom entries are ignored by replay, so bookkeeping like wake
schedules never enters LLM context.

Footprint. Two things keep the file from growing the way an unbounded harness
transcript does (the failure mode that fills a volume: 200 MB single files).

- **Slim rows.** Message payloads are written with ``exclude_defaults``, the
  entry id is not repeated inside the payload, and a ``raw_arguments`` string
  that round-trips to the structured ``arguments`` is dropped. Together those
  are ~26% of a real transcript, measured on a 66-entry deepseek run. Reading
  is unchanged: every omitted field is a pydantic default, so rows written by
  older builds still load.
- **Prune entries.** Compaction blanks superseded and useless tool outputs in
  the LIVE context; without a record of that the transcript keeps the original
  multi-kilobyte text and a resumed session pays for output the session it
  resumes had already thrown away. ``append_prune`` journals the blanking,
  replay applies it, and :meth:`Transcript.compact_file` folds the journal
  into the message rows so the dead bytes leave the disk too.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from array import array
from collections.abc import Iterable, Iterator, Mapping, Set
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Literal, Sequence, TextIO

from local_operator.harness.message_types import (
    SESSION_BINDING_NOTICE_MESSAGE_TYPE,
    SESSION_CREDENTIAL_REDACTION_MESSAGE_TYPE,
    SESSION_INCIDENT_MESSAGE_TYPE,
    SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE,
    TEAM_REDERIVATION_NOTICE_MESSAGE_TYPE,
)
from local_operator.harness.rows import (
    is_internal_transcript_notice,
    is_visible_transcript_row,
)
from local_operator.harness.types import (
    ATTACHMENT_KINDS,
    CACHE_DIAGNOSTICS_ID_KEY,
    AgentMessage,
    AudioContent,
    CustomMessage,
    DocumentContent,
    ImageContent,
    Message,
    TextContent,
    cache_diagnostics_id_of,
    drop_blank_text_blocks,
)

# The read-side resolver for a transcript that may be stored compressed. Imported
# at module scope because this module's READERS all need it and ``compression`` is
# stdlib-only by contract (whose own lazy imports keep the harness out of ITS
# graph), so this adds no cycle and no weight to the CLI path.
from local_operator.session import compression
from local_operator.session.attachments import AttachmentStore

# The engagement reader — and the transcript filename it looks for — live in
# ``session/runtime/engagement.py``, a stdlib-only module, so the peer-send core
# can ask "has this COLD session been engaged?" without paying for this module's
# dependency weight (that module's docstring has the whole reason). Re-exported
# rather than redefined: exactly one definition of each, and every existing
# importer of ``session.transcript`` keeps resolving.
from local_operator.session.channel_spend import (
    CHANNEL_SPEND_CUSTOM_TYPE,
    CHANNEL_SPEND_VERSION,
    map_image_cost_labels,
    usd_to_micro,
)
from local_operator.session.creation import (
    ensure_session_created_at,
    read_session_cwd,
    record_session_cwd,
    session_created_at,
)
from local_operator.session.credential_binding import SESSION_BINDING_CUSTOM_TYPE
from local_operator.session.runtime.engagement import (  # noqa: F401
    TRANSCRIPT_FILENAME,
    durable_conversation_path,
)
from local_operator.session.spend import (
    SESSION_SPEND_CUSTOM_TYPE,
    SessionSpend,
    spend_boundary,
)
from local_operator.supplements.contract import SUPPLEMENT_CUSTOM_TYPE

if TYPE_CHECKING:
    from local_operator.session.history_window import _DisplayWindowCache
    from local_operator.session.input_classifiers import ProfileTrustFold
    from local_operator.session.session import Session
    from local_operator.session.side_conversations import SideSnapshot

logger = logging.getLogger(__name__)

ENTRY_MESSAGE = "message"

#: The host's profile-trust EPISODE record (``Session``'s durable taint bit;
#: ``details = {"untrusted": bool}``). Defined here, beside the journal, because
#: a fork cut must treat it as prefix state (``fork_snapshot``).
PROFILE_TRUST_CUSTOM_TYPE = "profile_trust"
#: The conversation's latched inline-UI head row (``Session.
#: _settle_inline_ui_head_latch``; ``details = {"text": str | None,
#: "compaction_id": str | None}``). Defined here, beside the journal, for the
#: same reason as :data:`PROFILE_TRUST_CUSTOM_TYPE`: a fork cut must drop the
#: rows decided under compactions the child does not keep (``fork_snapshot``).
INLINE_UI_HEAD_LATCH_CUSTOM_TYPE = "inline_ui_head_latch_v1"
#: A live picker or approval has no answer Message. This journal-only cut
#: records a change away from desktop, never an opt-in or an answer value.
INLINE_UI_DRIVER_VETO = "inline_ui_driver_veto_v1"
ENTRY_COMPACTION = "compaction"
ENTRY_CUSTOM = "custom"

CUSTOM_KIND_MESSAGE = "message"
CUSTOM_KIND_CUSTOM = "custom"

#: Journal entry recording that compaction blanked a tool result in the live
#: context. Replay applies it; :meth:`Transcript.compact_file` folds it away.
ENTRY_PRUNE = "prune"

#: Custom types whose append is BOOKKEEPING ABOUT a session rather than work
#: done IN it, so the activity clock must not move for them.
#:
#: An ALLOW-LIST, for the same asymmetry that governs
#: ``session._PERSISTABLE_CUSTOM_TYPES``. Omitting a type that belongs here
#: costs one extra clock bump — today's behaviour, a mislabelled age on one
#: picker row. Admitting one that does NOT belong hides real work from
#: ``retention.session_activity``, and that clock is shared with
#: ``session.cleanup``: a session whose newest write is wrongly called
#: bookkeeping ranks as older than it is on the picker AND ages toward
#: deletion. A deny-list cannot see a type that does not exist yet; this one
#: excludes it by default.
#:
#: ``session_incident``, ``session_mcp_unavailable``, ``session_spend.v1``
#: and ``session_credential_redaction`` are the members.
#: ``session_model_switch`` is a deliberate act whose
#: consequences a user may want ranked, and every other custom type is a
#: separate argument nobody has made yet.
#:
#: ``session_credential_redaction`` joins them for the same reason
#: ``session_incident`` is here, and it is worth stating because the record's
#: surface changed without its CLOCK rule changing: it is a notice ABOUT the
#: session (the credential-shape guard masked something that reached a tool)
#: and never work a turn carried, so its append must not move
#: ``retention.session_activity``. Its writer calls ``preserve_mtime=True``,
#: and that request is honoured only when the whole batch is in this set (see
#: :func:`_is_bookkeeping_batch`), so omitting it here would silently restamp
#: the session as freshly worked in AND age it toward deletion sooner.
#:
#: ``session_mcp_unavailable`` is here because it is the SECOND MCP-grant case,
#: and the first one is what measured the rule. It is journalled from the MCP
#: breaker and from a post-gate auth failure — an event at boot or mid-session
#: that no user asked for — so without this exemption every expired grant would
#: restamp the session as freshly worked in, the 5.1 h lie on session
#: ``965426f4d60d`` that ``FINDING-resume-clock.md`` records. Its writer passes
#: ``preserve_mtime=True``, and that request is honoured only when the whole
#: batch is in this set (see :func:`_is_bookkeeping_batch`), so a type missing
#: here silently loses the exemption while every call site still looks right.
#:
#: ``session_spend.v1`` is here for two reasons, and the second is the one that
#: made it necessary. It is bookkeeping ABOUT the session (a running total the
#: runtime maintains, never work a user asked for), and the ONE-TIME REBUILD for
#: a pre-ledger session appends one to a transcript that may be months old —
#: without this exemption, merely OPENING an old session would rank it as
#: freshly worked on the picker and, worse, reset its age for
#: ``session.cleanup``. The exemption is scoped to the TYPE (not to the rebuild's
#: call site) because the type is what the allow-list names, so a live accrual
#: during a real turn is exempt too — which costs nothing, since that turn's own
#: messages move the clock in the same batch.
#:
#: ``mesh_credential_binding.v1`` is here for the same reason and by the same
#: rule: it is bookkeeping ABOUT the session — which account served it — written
#: on every CHANGE of that answer, and its writer calls ``append_custom`` with
#: ``preserve_mtime=True``. Omitting it here would silently restamp the session
#: as freshly worked on every account change AND age it toward deletion (the
#: exemption is honoured only when the whole batch is in this set — see
#: :func:`_is_bookkeeping_batch`). It never reaches the model: unlisted custom
#: types are no conversation content on either replay path.
#:
#: ``session_credential_binding_notice.v1`` (the account-change NOTICE, slice B)
#: rides the same exemption for the same reason one level up: it ANNOUNCES a
#: change to that bookkeeping, is written by the Session with
#: ``preserve_mtime=True``, and announcing an account change is never work a
#: turn carried. Its own note in ``harness/message_types.py`` states the
#: operator-facing surface.
#:
#: ``frontend_state_checkpoint_v1`` is here for the CLOSING checkpoint a runtime
#: leaves at teardown (``Session._write_closing_checkpoint``). That row is the
#: tail anchor the next cold open reads its compaction boundary and its status
#: from, and writing it must not restamp a conversation the user finished hours
#: ago as freshly worked — the same rule the spend ledger follows one line up.
#: The type is RESTATED as a literal here rather than imported, because the
#: constant lives in ``frontend_state``, whose import graph reaches the TUI, and
#: ``_COLLAPSIBLE_CUSTOM_TYPES`` above already restates it for the same reason;
#: ``tests/unit/session/test_transcript.py`` pins the two spellings together.
#:
#: ONE CONSEQUENCE, named because it is a behaviour change rather than a
#: tidy-up: ``is_bookkeeping_entry`` is also what decides whether a session
#: holds "a conversation" (``is_pristine``, ``transcript_is_bookkeeping_only``),
#: so a journal whose only rows are checkpoints now reads as pristine. That is
#: the honest answer — a checkpoint is a record ABOUT the session; it carries no
#: turn the user would recognise — and it is reachable only for a runtime that
#: ended a turn without persisting a message, since every ordinary turn writes
#: its own message rows in the same pass.
#: The busy-turn checkpoint record (see `service_handoff` / the checkpoint
#: contract). It is BOOKKEEPING, not a conversation row: a checkpoint is a
#: record ABOUT the session and must not advance the activity clock, or a
#: mid-turn rollover would re-rank the session as freshly worked. Declared here,
#: above the bookkeeping set that lists it, so the set can name it.
CHECKPOINT_CUSTOM_TYPE = "busy_turn_checkpoint_v1"

#: The phase vocabulary for a checkpoint record. ``resume`` means the successor
#: may carry the turn forward from the committed batch; ``deferred`` means the
#: work could not be checkpointed and the successor must NOT claim to continue
#: it (provider streams, PTY, native children, non-idempotent effects).
CHECKPOINT_PHASES = ("resume", "deferred")

# A provider request carried a job card whose turn was owed across a build
# handoff. Keep the receipt addressable by card ID even after compaction.
HELD_JOB_RESULT_SEEN = "held_job_result_seen"
#: Explicit stop or wait can discharge the same reference without a provider receipt.
HELD_JOB_RESULT_RETIRED = "held_job_result_retired"

BOOKKEEPING_CUSTOM_TYPES: frozenset[str] = frozenset(
    {
        SESSION_INCIDENT_MESSAGE_TYPE,
        SESSION_CREDENTIAL_REDACTION_MESSAGE_TYPE,
        SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE,
        SESSION_BINDING_NOTICE_MESSAGE_TYPE,
        # A team re-derivation notice is written when a session is OPENED
        # (``Session._journal_team_rederivation``), never by work a turn did.
        TEAM_REDERIVATION_NOTICE_MESSAGE_TYPE,
        SESSION_SPEND_CUSTOM_TYPE,
        CHANNEL_SPEND_CUSTOM_TYPE,
        "auxiliary_usage_v1",
        SESSION_BINDING_CUSTOM_TYPE,
        "frontend_state_checkpoint_v1",
        HELD_JOB_RESULT_RETIRED,
        HELD_JOB_RESULT_SEEN,
        # Idle / pre-wake compaction's anti-thrash receipts
        # (``compaction/idle.py``): written while the session is parked, so
        # they must not move the activity clock. Literals pinned against
        # ``COMPACTION_IDLE_*_TYPE`` by a unit test (this module does not import
        # the compaction package).
        "compaction_idle_pass",
        "compaction_idle_declined",
        # The cache keep-alive's per-fire outcome record
        # (``Session._record_keepalive_fire``): written overnight with the
        # operator away. Literal pinned against
        # ``keepalive.KEEPALIVE_FIRE_CUSTOM_TYPE`` by a unit test, as above.
        "cache_keepalive_fire",
        # Each finite display proof has its own deterministic key. Unlike the
        # hot checkpoint this archive must survive compaction of later turns.
        "frontend_peer_cycle_display_v1",
        # A turn supplement lands AFTER the turn settled (memo §2.4 "Activity clock"):
        # re-ranking a session as freshly worked because a callout arrived would reorder
        # the sidebar for nothing. The writer passes ``preserve_mtime=True``.
        SUPPLEMENT_CUSTOM_TYPE,
        # The video lane's durable job record (``local_operator.video.records``):
        # its writes are caused by a generation the user started, but the
        # terminal transition lands minutes later with the user away — a
        # bookkeeping row, never a sign the operator returned. The writer
        # passes ``preserve_mtime=True``. The literal is pinned against
        # ``video.records.VIDEO_JOB_CUSTOM_TYPE`` by a unit test (the
        # ``stt.sidecar`` drift rule: this module does not import the writer).
        "video_job_v1",
        # Music observation and upload receipts likewise never mark a session active.
        "music_job_v1",
        "music_reference_v1",
        # The audio lane's post-cancel settlement record (``local_operator.
        # audiogen.settle``): a job that refused a mid-flight cancel finishes
        # minutes later, so the row lands while the user is away. Bookkeeping
        # by the same rule as the video record above; the writer passes
        # ``preserve_mtime=True`` and the literal is pinned against
        # ``audiogen.settle.AUDIO_SETTLE_CUSTOM_TYPE`` by a unit test.
        "audio_settle_v1",
        # A busy-turn handoff checkpoint is a record ABOUT the session (see
        # ``CHECKPOINT_CUSTOM_TYPE``): its write must not read as operator
        # activity, or a mid-turn rollover would keep the session ranked fresh.
        CHECKPOINT_CUSTOM_TYPE,
    }
)

#: The forked transcription sidecar's durable record (the writer and the
#: payload shape live in ``stt/sidecar.py``: ``{message_id, status, path,
#: text, error, at}``, read BY ``message_id`` — every record is its own
#: answer, so nothing collapses it and nothing treats it as a newest-wins
#: row). Named here, beside the journal's other type vocabulary, so READERS
#: never retype the literal; deliberately NOT imported from the writer, which
#: would pull ``httpx`` into this module's import graph — ``this module is a
#: leaf on purpose`` (see the note above ``_COLLAPSIBLE_CUSTOM_TYPES``).
#: Drift is not left to care: ``tests/unit/session/test_transcript.py`` pins
#: this constant against ``stt.sidecar.STT_TRANSCRIPT_CUSTOM_TYPE``.
#: NOT a member of :data:`BOOKKEEPING_CUSTOM_TYPES` (its arrival follows a
#: user row and is evidence work happened — the safe direction for an
#: unknown type is "moves the clock") and NOT of
#: ``_COLLAPSIBLE_CUSTOM_TYPES`` (records for different messages are not
#: superseded copies of one another).
STT_TRANSCRIPT_CUSTOM_TYPE = "stt_transcript_v1"


#: Owner-only mode for transcript.jsonl and its rewrite temp, matching spill
#: files and compression archives (``compression._reserve``).
_TRANSCRIPT_MODE = 0o600


def _keep_private(fd: int) -> None:
    """Make an open transcript descriptor owner-only (best-effort).

    WHY (follow-up to PR #3756): a transcript holds every tool result the model
    read, and a credential the redactor did not recognise is in it verbatim, yet
    it was created with the process umask (``0644``, world-readable to every
    local account) while the spill files beside it were ``0600``. Applied on
    EVERY open for writing rather than only at creation, so a transcript written
    by an older build, ``fork``, or an import becomes private on its next append.
    A filesystem that refuses ``chmod`` (some network mounts) must not fail the
    append: losing the turn is worse than a wider mode, so errors are swallowed.
    The containing ``sessions/`` directory is already ``0700``; this closes the
    file itself for a copy, a backup or a looser parent.
    """
    fchmod = getattr(os, "fchmod", None)
    if fchmod is None:  # Windows: POSIX modes do not apply
        return
    try:
        fchmod(fd, _TRANSCRIPT_MODE)
    except OSError:
        logger.debug("transcript: could not restrict mode", exc_info=True)


def is_bookkeeping_entry(entry: "TranscriptEntry") -> bool:
    """Whether ``entry`` is a :data:`BOOKKEEPING_CUSTOM_TYPES` record.

    The per-row half of :func:`_is_bookkeeping_batch`, split out for the one
    reader that asks the question a row at a time: ``is_pristine``'s transcript
    probes (``session/runtime/serving.py``). A session whose whole transcript is
    records ABOUT it — the MCP-unavailable cards a boot writes, the spend and
    binding ledgers — has nothing the user would call a conversation, and the
    composer's own directory change must not be refused as "work or history"
    (measured 2026-10-05: a fresh phone session carrying three MCP cards was
    told "This session already has messages, so its working directory can't
    change"). Keeping ONE predicate for both callers is what stops the batch
    exemption and the per-row one from drifting apart.
    """
    return bool(
        # The type is checked FIRST and for both spellings: the exemption is a
        # property of the TYPE, and the type is what the allow-list names.
        # ``append_custom`` writes ``{custom_type, details}`` with NO ``kind``,
        # so matching only the ``CustomMessage`` spelling (a ``message`` entry
        # with ``kind: custom``) would let exactly the bookkeeping rows this
        # allow-list exists to exempt advance the activity clock — including
        # the spend record the pre-ledger rebuild appends to an old session.
        entry.payload.get("custom_type") in BOOKKEEPING_CUSTOM_TYPES
        and (
            (entry.type == ENTRY_MESSAGE and entry.payload.get("kind") == CUSTOM_KIND_CUSTOM)
            or entry.type == ENTRY_CUSTOM
        )
    )


def _is_bookkeeping_batch(entries: list["TranscriptEntry"]) -> bool:
    """Whether EVERY row in ``entries`` is a :data:`BOOKKEEPING_CUSTOM_TYPES`
    record, and the batch is therefore safe to write without moving the clock.

    ``all``, not ``any``, and that is the whole point: one real user message in
    the batch means the append IS work, and freezing the clock over it would
    hide that turn from ``retention.session_activity`` — the ONE RANKING CLOCK,
    shared with ``session.cleanup``, so the session would rank as older than it
    is on the picker AND age toward deletion. An empty batch answers False: a
    write with nothing bookkeeping in it has earned no exemption.
    """
    return bool(entries) and all(is_bookkeeping_entry(entry) for entry in entries)


def transcript_is_bookkeeping_only(path: str | Path) -> bool:
    """Whether the transcript FILE at ``path`` exists and holds only bookkeeping rows.

    The file half of :func:`is_bookkeeping_entry`, for ``is_pristine``'s second
    transcript leg: the probe has already asked the in-memory entries, and this
    asks the same question of what is actually on disk, because "a transcript
    file that exists at all" stopped being sufficient the moment the first
    bookkeeping card could create one on a session nobody has typed in.

    Deliberately conservative, and every edge keeps the OLD "a write happened"
    verdict: ``True`` only when at least one row parses AND every row is a
    :data:`BOOKKEEPING_CUSTOM_TYPES` record. An absent file, an empty file, a
    blank or unparseable line, or any row this module cannot classify answers
    ``False`` — the direction that keeps a session alive, matching the
    fail-closed contract ``is_pristine`` documents.
    """
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    saw_row = False
    for line in lines:
        if not line.strip():
            continue
        # ``from_json`` drops malformed lines with a warning; a row this
        # probe cannot read is exactly the "a write happened" verdict it must
        # keep, not a bookkeeping one it may not.
        entry = TranscriptEntry.from_json(line)
        if entry is None or not is_bookkeeping_entry(entry):
            return False
        saw_row = True
    return saw_row


def is_bookkeeping_message(message: object) -> bool:
    """Whether ``message`` is a :data:`BOOKKEEPING_CUSTOM_TYPES` custom record.

    The third spelling of the same question, for the one reader that sees the
    conversation as MESSAGES rather than rows: ``is_pristine``'s
    ``session.history()`` leg. The context window is seeded from the
    transcript, so a fresh session's own MCP card is IN it as a
    ``CustomMessage`` — measured live on 2026-10-05, the leg that kept
    refusing a pristine move for an empty phone session after the transcript
    legs were fixed. A plain message, or any custom type outside the set, is
    work; only the records a session writes ABOUT itself pass.
    """
    return isinstance(message, CustomMessage) and message.custom_type in BOOKKEEPING_CUSTOM_TYPES


#: Rewrite the file only once this many bytes are provably reclaimable. A
#: prune pass runs on most turns, and rewriting a multi-megabyte transcript
#: every turn would cost far more I/O than the blanking saves. 256 KiB makes
#: the rewrite amortized-free while still bounding a long session's file.
COMPACT_FILE_THRESHOLD_BYTES = 256 * 1024

#: Minimum fraction of the journal that must be provably dead before open-time
#: detection schedules an idle post-boot ``compact_file()`` rewrite.
COMPACT_FILE_MIN_RATIO = 0.20

#: Emergency open-time fold ratio: synchronous rewrite during ``Transcript.__init__``
#: only fires when dead bytes meet BOTH ``COMPACT_FILE_THRESHOLD_BYTES`` AND this
#: fraction of file size (preserves 670/974 MiB ``96cf57e7acb7`` protection while
#: eliminating 690 MB inode-swap cascades caused by ~1 MB of superseded checkpoints).
OPEN_FOLD_EMERGENCY_RATIO = 0.50

#: Absolute dead-bytes threshold above which open defers an idle post-boot
#: ``compact_file()`` even if the ratio is below ``COMPACT_FILE_MIN_RATIO``.
OPEN_FOLD_EMERGENCY_BYTES = 64 * 1024 * 1024

#: Backward chunk size when locating the newest compaction marker in binary mode.
_BACKWARD_COMPACTION_CHUNK_BYTES = 256 * 1024

#: Cap backward binary compaction probe so an uncompacted 690 MB file does not
#: scan twice before entering the forward pass.
_BACKWARD_COMPACTION_MAX_SCAN_BYTES = 64 * 1024 * 1024


def _open_fold_policy(dead_bytes: int, file_size: int) -> Literal["skip", "defer", "immediate"]:
    """Classify open-time handling of superseded collapsible rows."""
    if dead_bytes <= 0:
        return "skip"
    emergency = max(COMPACT_FILE_THRESHOLD_BYTES, int(file_size * OPEN_FOLD_EMERGENCY_RATIO))
    if dead_bytes >= emergency:
        return "immediate"
    defer_floor = max(COMPACT_FILE_THRESHOLD_BYTES, int(file_size * COMPACT_FILE_MIN_RATIO))
    if dead_bytes >= defer_floor or dead_bytes >= OPEN_FOLD_EMERGENCY_BYTES:
        return "defer"
    return "skip"


def _has_bare_cr(raw_line: bytes) -> bool:
    """True when ``raw_line`` contains ``\\r`` not immediately before ``\\n``."""
    if b"\r" not in raw_line:
        return False
    return b"\r" in raw_line.replace(b"\r\n", b"")


def _first_positive_context_tokens(entry: "TranscriptEntry") -> int:
    """Return ``usage.context_tokens`` if ``entry`` is a message with a positive int."""
    if entry.type != ENTRY_MESSAGE:
        return 0
    usage = entry.payload.get("usage")
    if not isinstance(usage, dict):
        return 0
    ctx = usage.get("context_tokens")
    if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
        return ctx
    return 0


#: Marks the entry that sat at or before a prune whose journal entry has since
#: been folded away. Read by :func:`usages_since_newest_shrink` as the surviving
#: evidence of WHERE the blanking happened; see :func:`_shrink_marked`.
#: Lives under ``provider_payload`` so an older build simply ignores it.
SHRUNK_KEY = "context_shrunk_here"

#: Custom-entry types whose SUPERSEDED copies :meth:`Transcript.compact_file`
#: drops on disk, keeping only the newest. These are the NEWEST-WINS types: every
#: reader of one takes the last entry of that type — through
#: :meth:`latest_custom`, through a backward scan, or by folding a window and
#: keeping the final match — so every older entry is dead weight the moment a
#: newer one lands. A reader that WALKS the type (a parent/child log) is a
#: different thing and must never be added here.
#:
#: ``subagent_roster`` is the reason this exists. Before v0.40.0 the roster
#: re-appended a full snapshot to the transcript on every roster move, and a
#: real fan-out left ~247 giant superseded roster entries in one file — a 125 MB
#: transcript that loads whole into memory on every resume and is re-serialized
#: wholesale on every compaction. v0.40.0 stopped writing NEW bloat (the roster
#: moved to a replaced sidecar) but never healed transcripts already bloated;
#: collapsing here is that heal, so an upgraded session sheds the dead entries on
#: its next compaction instead of carrying them forever.
#:
#: This is an ALLOWLIST, not "every custom type", because it is NOT safe to
#: collapse a type that accumulates. ``hub_communication`` is read by ITERATION
#: (``subagent_view`` folds the whole parent/child message log), so dropping its
#: older entries would erase history; it is deliberately absent. Add a type here
#: only after confirming nothing reads it by iteration.
#:
#: ``session_spend.v1`` belongs here for exactly the reason its record carries a
#: RUNNING TOTAL rather than a per-call delta list: the newest row is the whole
#: answer, so the older ones are dead bytes. Without this it would accumulate one
#: row per provider call forever — the failure mode that left
#: ``frontend_state_checkpoint_v1`` holding 35.1% of all transcript bytes on the
#: operator's store (design §2.3, §R9).
#:
#: ``frontend_state_checkpoint_v1`` is that failure mode, completed. The writer
#: appends the FULL frontend state at every turn end
#: (``frontend_state.checkpoint`` ← ``Session``'s turn end), and every reader is
#: a NEWEST-WINS reader: ``latest_custom`` / ``read_latest_custom`` on the
#: cold-open and desktop paths, ``read_replay_suffix(checkpoint_types=…)`` for
#: the replayed checkpoint, ``PreviewPane.checkpoint`` (which folds its window
#: and keeps the last match), and the desktop renderer, which lists the type in
#: ``SILENT_CUSTOM_TYPES`` — bookkeeping, never painted. Measured on the
#: operator's store: 1,100 rows / 379.8 MB across 216 sessions, of which
#: 353.5 MB (93.1%) is superseded, and on the 262 MB journal those rows are 75%
#: of the whole-file parse cost. Collapsing keeps the newest per session and
#: drops the rest on the next :meth:`Transcript.compact_file`, which the prune
#: pass in ``Session`` already runs (256 KiB reclaimable threshold).
#:
#: The literal is INLINE rather than imported: ``FRONTEND_CHECKPOINT_CUSTOM_TYPE``
#: lives in ``frontend_state``, whose import graph reaches the TUI, and this
#: module is a leaf on purpose (see :func:`read_replay_suffix`). Drift is not
#: left to care — ``tests/unit/session/test_transcript.py`` pins this member
#: against that module's constant, so a rename shows up as a failing test
#: rather than as a type that is silently never collapsed.
#:
#: ``mesh_credential_binding.v1`` IS DELIBERATELY ABSENT, and the reason is the
#: granularity of this collapse rather than an auditability trade. This pass
#: keeps ONE newest row PER TYPE, while binding rows are per (type, provider)
#: facts: a session on openai and anthropic carries a live row for each, and
#: collapsing to the newest row of the type would drop the other provider's
#: binding — ``recall_for`` would answer ``None`` and resolution would silently
#: fall back to placement. That is a behaviour loss, not a storage
#: optimisation, so the type may join only if this machinery learns a per-key
#: collapse. Accumulation is not the hazard meanwhile: rows are appended on an
#: account CHANGE (rare — the spend/checkpoint failure mode above was a row per
#: call/turn), and §5.5's move assertion compares row bytes.
#: ``tests/unit/session/test_credential_binding.py`` pins two providers' rows
#: across a real compaction, so this member cannot be added back without
#: addressing the granularity above first.
#:
#: ``todo_snapshot`` and ``wake_schedules`` are the same failure mode at a larger
#: scale (incident 2026-11-24, session ``1375449bf925``: an 820 MB journal held
#: 4,425 ``todo_snapshot`` rows / 403 MB and 3,028 ``wake_schedules`` rows /
#: 27 MB, every one but the newest superseded, and the runtime sat at ~1.19 GB
#: RSS a minute after boot). Each row is a FULL snapshot, not a delta:
#: ``Session._persist_todo_snapshot`` writes the whole list whenever its
#: fingerprint changes, and ``Session._persist_wake_schedules`` writes the whole
#: schedule set on every arm/cancel/fire. Every reader was audited as
#: newest-wins: ``latest_custom`` / ``latest_custom_entry`` in ``Session``
#: (todo restore, wake restore, the aida/librarian cadence ``previous`` row),
#: ``read_latest_custom`` / ``read_latest_custom_entry`` in ``wakes.arm``,
#: ``projects``, ``todo_panel``, ``serving``, ``harness.subagent``,
#: ``mobile.tui_handle`` and the aida/librarian proactive passes,
#: ``network.carry``'s ``latest_custom_details``, ``mobile.durable``'s tracked
#: set (it iterates, but overwrites one dict slot per type), and
#: ``workspace_rest._no_wake_schedule``, which walks the journal BACKWARD and
#: returns at the first match. Nothing renders or diffs older snapshots
#: (``open_frame`` and the desktop reducer drop both types unpainted). The fork
#: guard in the wake restore compares only the NEWEST row's ``ts`` with the
#: fork instant, which the fold never changes.
#:
#: Literals are inline for the leaf-module reason above; the owners are
#: ``session.session.TODO_SNAPSHOT_CUSTOM_TYPE`` and
#: ``harness.wake.WAKE_SCHEDULES_CUSTOM_TYPE``, and
#: ``tests/unit/session/test_transcript_footprint.py`` pins both.
#: ``system_prefix`` and ``active_model_route`` are also strictly newest-wins
#: (verified: ``session.py`` reads both exclusively through ``latest_custom`` /
#: ``latest_custom_entry``; nothing renders or iterates older snapshots).
#: ``mesh_credential_binding.v1``, ``hub_communication``, ``file_provenance_v1``
#: and ``NATIVE_TYPES`` remain strictly EXCLUDED.
_COLLAPSIBLE_CUSTOM_TYPES = frozenset(
    {
        "subagent_roster",
        SESSION_SPEND_CUSTOM_TYPE,
        "frontend_state_checkpoint_v1",
        "todo_snapshot",
        "wake_schedules",
        "system_prefix",
        "active_model_route",
    }
)

#: The prefix every :meth:`TranscriptEntry.to_json` CUSTOM row opens with, up to
#: and including its ``custom_type`` — read WITHOUT parsing the row so the open
#: path can find superseded collapsible rows before materialising any of them
#: (see :func:`_superseded_collapsible_lines`).
#:
#: SOUND, NOT COMPLETE, and only the first property is load-bearing. A line that
#: matches IS a custom row of the captured type: the anchors are top-level keys of
#: one JSON object, and an id or type value cannot hide an unescaped quote (the
#: classes refuse ``"`` and ``\\``). A row this misses — a different key order,
#: an escaped id, a payload whose first key is not ``custom_type`` — is simply
#: loaded as before, so the cost of a miss is memory, never a dropped row.
#: Whitespace after separators is tolerated so rows from a build that wrote
#: ``json.dumps`` defaults still match.
_CUSTOM_ROW_PREFIX = re.compile(
    r'\{"id":\s*"[^"\\]*",\s*"ts":\s*[-+0-9.eE]+,\s*"type":\s*"custom",\s*'
    r'"payload":\s*\{"custom_type":\s*"([^"\\]+)"'
)
_CUSTOM_ROW_PREFIX_BYTES = re.compile(
    rb'\{"id":\s*"[^"\\]*",\s*"ts":\s*[-+0-9.eE]+,\s*"type":\s*"custom",\s*'
    rb'"payload":\s*\{"custom_type":\s*"([^"\\]+)"'
)


#: The head every writer row opens with: its ``id`` and its ``type``. Read in the
#: open scan WITHOUT parsing the row, so the loader can find the newest
#: compaction and its anchor's line before it decides which rows stay resident
#: (see :class:`_OpenLayout`). Same soundness rule as :data:`_CUSTOM_ROW_PREFIX`:
#: a match IS such a row; a miss (foreign key order, an escaped id) only makes the
#: loader fall back to the eager load, never drop a row.
_ROW_HEAD = re.compile(r'\{"id":\s*"([^"\\]*)",\s*"ts":\s*[-+0-9.eE]+,\s*"type":\s*"([a-z_]+)"')


class _OpenLayout:
    """What the open scan learns about row positions, for the suffix-only load.

    WHY (fleet swap pressure, 2026-11): a compaction bounds the model's context
    but never bounded a runtime's boot memory, because the loader built a
    resident :class:`TranscriptEntry` for every row. Large journals are only
    0.2-6.6% post-compaction (measured: 79bddc262663 keeps 5.05 MB of 236.8 MB).
    The loader can only drop a prefix row it has proved is before the cut, and it
    cannot un-drop one, so the cut's LINE must be known before pass B starts.
    That is this object: collected in the same streaming pass that already finds
    superseded collapsible rows, transient (discarded once the cut is computed).

    * ``first_line_of`` — id -> first physical line that carries it. First, not
      last, because :func:`context_cut_index` resolves the anchor scanning
      forward and takes the first parsed match.
    * ``newest_compaction`` — (line, raw text) of the newest compaction row; only
      that one row is parsed, to read its ``first_kept_entry_id``.
    * ``first_unmatched`` — the first non-blank line the head regex missed. Such
      a line could be the anchor's real first occurrence (or a compaction the
      regex cannot see), so a cut past it is unsound and the load stays eager.
    """

    __slots__ = ("first_line_of", "newest_compaction", "first_unmatched")

    def __init__(self) -> None:
        self.first_line_of: dict[str, int] = {}
        self.newest_compaction: tuple[int, str] | None = None
        self.first_unmatched: int | None = None

    def observe(self, number: int, line: str) -> None:
        match = _ROW_HEAD.match(line)
        if match is None:
            if self.first_unmatched is None and line.strip():
                self.first_unmatched = number
            return
        self.first_line_of.setdefault(match.group(1), number)
        if match.group(2) == ENTRY_COMPACTION:
            self.newest_compaction = (number, line)


class _StalePrefix(OSError):
    """The journal under a lazily-loaded prefix is not the file it was indexed in."""


class _AnchorMoved(Exception):
    """Pass B found the cut line does not hold the anchor row; reload eagerly."""


#: Custom types whose PREFIX rows stay resident in full under the suffix-only
#: load. Each is read by a boot- or turn-path consumer that folds or searches
#: every row of its type (session_state fold, model restore, trust episode,
#: credential binding per provider, supplements per job, channel spend, receipts,
#: incident dedupe, hidden wake ids, attention origin) — rows that are few and
#: small next to the message bodies the prefix drops. Collapsible types ride
#: along: at most their newest copy survives the open fold, and
#: ``selection_from_payloads`` reads ``frontend_state_checkpoint_v1`` in order.
#: Taint/flag rows are kept by predicate, not by this list (see
#: :meth:`_PrefixSink.observe`).
_PREFIX_KEEP_CUSTOM_TYPES: frozenset[str] = frozenset(
    {
        "session_state",
        PROFILE_TRUST_CUSTOM_TYPE,
        "selected_model",
        SESSION_BINDING_CUSTOM_TYPE,
        SUPPLEMENT_CUSTOM_TYPE,
        "session_channel_spend.v1",
        "auxiliary_usage_v1",
        "session_incident",
        "wake_prompt",
        "completion_attention",
        "system_prefix",
    }
)

#: ``provider_payload.details`` keys a prefix message SKELETON keeps: exactly the
#: keys the full-history money readers (``search_spend_rows``,
#: ``channel_backfill_rows``) and the profile-receipt dedupe read. A new money key
#: added there must be added here; ``test_transcript_suffix_load`` pins the
#: parity of every full projection between the lazy and the eager load.
_SKELETON_DETAIL_KEYS: tuple[str, ...] = (
    "search_cost",
    "read_cost",
    "provider",
    "cost_usd",
    "generation_id",
    "model",
    "cost_source",
    "billing_basis",
    "cost_provenance",
    "receipt_id",
    "status",
    "lost_usage_rows",
)

#: Detail keys whose presence alone makes a message row a money/receipt row.
_SKELETON_TRIGGER_DETAIL_KEYS = frozenset({"search_cost", "read_cost", "cost_usd", "receipt_id"})


def _skeleton(entry: "TranscriptEntry") -> "TranscriptEntry | None":
    """A prefix row reduced to what the full-history projections read, or None.

    THE ONE REDUCTION (design brief §2.2): money is "not invalidated by
    compaction" (:func:`all_usage_rows`), so the prefix's ``usage``, search/read
    costs, image costs and lost-row flags must still reach the boot-time spend
    rebuild after the prefix's message bodies are dropped. Only rows that carry
    one of those become skeletons; everything else returns None and costs
    nothing. ``id``/``ts``/``type`` are kept because ``channel_backfill_rows``
    mints record ids and timestamps from them.
    """
    payload = entry.payload or {}
    provider_payload = payload.get("provider_payload")
    provider_payload = provider_payload if isinstance(provider_payload, dict) else {}
    details = provider_payload.get("details")
    details = details if isinstance(details, dict) else {}
    lost = payload.get(LOST_USAGE_KEY) or provider_payload.get(LOST_USAGE_KEY)
    usage = payload.get("usage") if entry.type == ENTRY_MESSAGE else None
    money = entry.type == ENTRY_MESSAGE and any(
        key in details for key in _SKELETON_TRIGGER_DETAIL_KEYS
    )
    if not (lost or isinstance(usage, dict) or money):
        return None
    kept: dict[str, Any] = {
        key: payload[key]
        for key in ("role", "kind", "custom_type", "tool_name", "tool_call_id", "usage")
        if key in payload
    }
    if "spend_session_id" in payload:
        kept["spend_session_id"] = payload["spend_session_id"]
    if payload.get(LOST_USAGE_KEY):
        kept[LOST_USAGE_KEY] = payload[LOST_USAGE_KEY]
    small_provider: dict[str, Any] = {}
    if provider_payload.get(LOST_USAGE_KEY):
        small_provider[LOST_USAGE_KEY] = provider_payload[LOST_USAGE_KEY]
    small_details = {key: details[key] for key in _SKELETON_DETAIL_KEYS if key in details}
    if small_details:
        small_provider["details"] = small_details
    if small_provider:
        kept["provider_payload"] = small_provider
    return TranscriptEntry(id=entry.id, ts=entry.ts, type=entry.type, payload=kept)


_PREFIX_SAVE_LOCK = threading.Lock()
_PENDING_PREFIX_SAVES: dict[Path, threading.Thread] = {}
_TAIL_WITNESS_BYTES = 4096


class _TailWitnessHandle:
    """Minimal seekable read-only shim holding the pre-read prefix tail bytes.

    Captures the final ``min(4096, prefix_end)`` bytes synchronously under the
    open journal FD during ``Transcript.__init__`` so the background prefix
    cache writer never keeps a file descriptor open and cannot race a later
    inode swap or truncation.
    """

    def __init__(self, prefix_end: int, tail_bytes: bytes) -> None:
        self._start = prefix_end - len(tail_bytes)
        self._tail = tail_bytes
        self._pos = self._start

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        elif whence == 2:
            self._pos = self._start + len(self._tail) + offset
        return self._pos

    def read(self, size: int = -1) -> bytes:
        rel = self._pos - self._start
        if rel < 0 or rel > len(self._tail):
            return b""
        chunk = self._tail[rel:] if size < 0 else self._tail[rel : rel + size]
        self._pos += len(chunk)
        return chunk


@dataclass(frozen=True, slots=True)
class _PrefixSaveSnapshot:
    """Detached immutable copy of ``_PrefixSink`` fields for off-thread saving."""

    offsets: array[int]
    lengths: array[int]
    ts: array[float]
    ids: list[str]
    compactions: list[TranscriptEntry]
    residue_index: list[int]
    injection_ids: set[str]
    has_message: bool
    has_assistant: bool
    has_non_bookkeeping: bool
    has_channel_activity: bool
    latest_by_type: dict[str, TranscriptEntry]
    latest_custom_entries: dict[str, TranscriptEntry]
    latest_user: TranscriptEntry | None
    prefix_end: int
    identity: tuple[int, int]
    skip_bytes: int
    residue_bytes: int
    first_context_tokens: int
    profile_trust_fold: ProfileTrustFold | None
    input_driver: str | None
    input_driver_known: bool
    prefix_prunes: dict[str, str | dict[str, Any]]
    prefix_prunes_known: bool
    _residue_zlib: bytes | None
    _residue_cache: list[TranscriptEntry] | None

    @property
    def residue(self) -> list[TranscriptEntry]:
        return [] if self._residue_cache is None else self._residue_cache


def _snapshot_prefix_for_save(sink: _PrefixSink) -> _PrefixSaveSnapshot:
    raw_zlib = sink._residue_zlib
    raw_cache = sink._residue_cache
    has_zlib = isinstance(raw_zlib, (bytes, bytearray))
    return _PrefixSaveSnapshot(
        offsets=array(sink.offsets.typecode, sink.offsets),
        lengths=array(sink.lengths.typecode, sink.lengths),
        ts=array(sink.ts.typecode, sink.ts),
        ids=list(sink.ids),
        compactions=list(sink.compactions),
        residue_index=list(sink.residue_index),
        injection_ids=set(sink.injection_ids),
        has_message=bool(sink.has_message),
        has_assistant=bool(sink.has_assistant),
        has_non_bookkeeping=bool(sink.has_non_bookkeeping),
        has_channel_activity=bool(sink.has_channel_activity),
        latest_by_type=dict(sink.latest_by_type),
        latest_custom_entries=dict(sink.latest_custom_entries),
        latest_user=sink.latest_user,
        prefix_end=int(sink.prefix_end),
        identity=(int(sink.identity[0]), int(sink.identity[1])),
        skip_bytes=int(sink.skip_bytes),
        residue_bytes=int(sink.residue_bytes),
        first_context_tokens=int(sink.first_context_tokens),
        profile_trust_fold=sink.profile_trust_fold,
        input_driver=sink.input_driver,
        input_driver_known=bool(sink.input_driver_known),
        prefix_prunes=dict(sink.prefix_prunes) if sink.prefix_prunes_known else {},
        prefix_prunes_known=bool(sink.prefix_prunes_known),
        _residue_zlib=bytes(raw_zlib) if has_zlib else None,
        _residue_cache=None if has_zlib else (list(raw_cache) if raw_cache is not None else None),
    )


def _schedule_prefix_cache_save(
    cache_path: Path,
    handle: BinaryIO,
    sink: _PrefixSink,
    admitted_command_ids: set[str],
    first_context_tokens: int,
) -> threading.Thread | None:
    """Persist the witnessed prefix sidecar on a single-flight daemon thread.

    Moving zlib compression, JSON serialization, and atomic write off
    ``Transcript.__init__`` keeps cold runtime boots responsive. Returns the
    in-flight thread (new or already running for ``cache_path``) so
    :meth:`Transcript.close` can join it cleanly without leaving stray threads.
    """
    prefix_end = int(sink.prefix_end)
    if prefix_end <= 0 or not sink.ids:
        return None
    with _PREFIX_SAVE_LOCK:
        existing = _PENDING_PREFIX_SAVES.get(cache_path)
        if existing is not None and existing.is_alive():
            return existing
        tail_len = min(_TAIL_WITNESS_BYTES, prefix_end)
        handle.seek(prefix_end - tail_len)
        tail_bytes = handle.read(tail_len)
        if len(tail_bytes) != tail_len:
            return None
        snapshot = _snapshot_prefix_for_save(sink)
        admitted_copy = set(admitted_command_ids)
        witness_handle = _TailWitnessHandle(prefix_end, tail_bytes)
        first_ctx = int(first_context_tokens)

        def _worker() -> None:
            try:
                from local_operator.session import prefix_cache

                prefix_cache.save_prefix_cache(
                    cache_path,
                    witness_handle,  # type: ignore[arg-type]
                    snapshot,
                    admitted_copy,
                    first_ctx,
                )
            except Exception:  # noqa: BLE001 — best-effort sidecar must never crash thread
                logger.debug("deferred prefix_cache save failed for %s", cache_path, exc_info=True)
            finally:
                with _PREFIX_SAVE_LOCK:
                    if _PENDING_PREFIX_SAVES.get(cache_path) is threading.current_thread():
                        _PENDING_PREFIX_SAVES.pop(cache_path, None)

        thread = threading.Thread(
            target=_worker,
            name=f"lop-prefix-save-{cache_path.stem[:12]}",
            daemon=True,
        )
        _PENDING_PREFIX_SAVES[cache_path] = thread
        try:
            thread.start()
        except RuntimeError:
            # Interpreter shutdown or thread exhaustion: drop entry cleanly.
            _PENDING_PREFIX_SAVES.pop(cache_path, None)
            return None
        return thread


def flush_pending_prefix_saves(timeout_s: float = 5.0) -> bool:
    """Wait up to ``timeout_s`` for any deferred prefix cache writes to finish.

    Returns ``True`` when all observed in-flight writes finished within the
    deadline, ``False`` if any remained alive.
    """
    deadline = time.monotonic() + max(0.0, timeout_s)
    with _PREFIX_SAVE_LOCK:
        threads = list(_PENDING_PREFIX_SAVES.values())
    all_done = True
    for thread in threads:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if thread.is_alive():
                all_done = False
            continue
        thread.join(timeout=remaining)
        if thread.is_alive():
            all_done = False
    return all_done


def read_appended_entries_since(
    directory: Path,
    *,
    expected_ino: int | None,
    offset: int,
    max_bytes: int = 4 * 1024 * 1024,
) -> tuple[list[TranscriptEntry], int, int] | None:
    """Read complete JSONL entries appended to a plain transcript past ``offset``.

    Returns ``(entries, inode, new_offset)`` when the session currently holds a
    plain transcript whose inode matches ``expected_ino`` (or any plain inode
    when ``expected_ino is None`` and ``offset == 0`` for a newly created
    journal) and whose unread growth ``size - offset`` fits inside
    ``max_bytes``. Returns ``None`` on archive-only sessions, inode change,
    truncation, growth past ``max_bytes``, or I/O error.
    """
    if offset < 0 or max_bytes <= 0:
        return None
    if expected_ino is None and offset != 0:
        return None
    try:
        observed = compression.observe_transcript_source(directory, plain_only=True)
    except OSError:
        return None
    if observed is None:
        return None
    _name, st = observed
    if expected_ino is not None and st.st_ino != expected_ino:
        return None
    if st.st_size < offset:
        return None
    if st.st_size == offset:
        return ([], st.st_ino, offset)
    if st.st_size - offset > max_bytes:
        return None
    try:
        resolved = compression.transcript_for_read(directory, read_only=True)
    except OSError:
        return None
    if resolved is None:
        return None
    try:
        with resolved.open("rb") as handle:
            fst = os.fstat(handle.fileno())
            if fst.st_ino != st.st_ino or fst.st_size < offset:
                return None
            unread = fst.st_size - offset
            if unread == 0:
                return ([], fst.st_ino, offset)
            if unread > max_bytes:
                return None
            if offset > 0:
                # Verify ``offset`` sits cleanly on a JSONL line boundary. A
                # stat captured mid-line would seek past the row's opening
                # bytes and silently drop the completed row via JSON error.
                handle.seek(offset - 1)
                if handle.read(1) != b"\n":
                    return None
            handle.seek(offset)
            chunk = handle.read(unread)
    except OSError:
        return None
    last_nl = chunk.rfind(b"\n")
    if last_nl < 0:
        # Only an incomplete trailing line has been flushed so far.
        return ([], st.st_ino, offset)
    complete = chunk[: last_nl + 1]
    entries: list[TranscriptEntry] = []
    for raw_line in complete.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            entry = TranscriptEntry.from_json(raw_line.decode("utf-8", errors="replace"))
        except Exception:  # noqa: BLE001 — skip malformed tail lines individually
            continue
        if entry is not None:
            entries.append(entry)
    return (entries, st.st_ino, offset + len(complete))


def read_appended_messages_since(
    directory: Path,
    *,
    expected_ino: int | None,
    offset: int,
    max_bytes: int = 4 * 1024 * 1024,
) -> tuple[list[AgentMessage], int, int] | None:
    """Rehydrate replayable message rows appended past ``offset`` (bounded)."""
    result = read_appended_entries_since(
        directory, expected_ino=expected_ino, offset=offset, max_bytes=max_bytes
    )
    if result is None:
        return None
    entries, ino, new_offset = result
    messages: list[AgentMessage] = []
    for entry in entries:
        if entry.type != ENTRY_MESSAGE:
            continue
        msg = _entry_to_message(entry)
        if msg is not None:
            messages.append(msg)
    return (messages, ino, new_offset)


class _PrefixSink:
    """Everything the runtime still needs from rows it does NOT keep resident.

    WHY: see :class:`_OpenLayout`. Rows before the newest compaction's anchor
    are parsed once at open (pass B still feeds ``_index_entry``, so the
    newest-row slots, ``_entry_ids`` and admitted command ids are exact over the
    whole journal), then reduced into the fields below and dropped. Field by
    field:

    * ``offsets`` / ``lengths`` / ``ids`` — the row index: for each prefix row
      the eager load would have kept (in order), its byte range in the CURRENT
      file and its id. ``entries()`` reads the prefix back through it, and a
      row whose bytes no longer parse to the recorded id means the index is
      stale (I5), never a silent misread.
    * ``positions`` — id -> index among prefix rows (last occurrence wins, the
      ``index_of`` rule of the fork guard).
    * ``compactions`` — prefix compaction rows reduced to id/ts/type and
      ``first_kept_entry_id``: what the fork guard reads. The 680 KB
      ``preserve_data`` blocks stay on disk.
    * ``residue`` — the ordered projection rows: money skeletons
      (:func:`_skeleton`), prune rows, keep-set customs
      (:data:`_PREFIX_KEEP_CUSTOM_TYPES`), and taint/flag source rows in full.
      ``history_projection()`` is ``residue + suffix``.
    * ``has_*`` flags — whole-history booleans the session asks once at boot,
      computed with the SAME predicates on the full parsed row.
    * ``injection_ids`` — :func:`_journal_injection_ids` over the prefix: the
      context replay resolves preserved-turn provenance against the WHOLE
      journal, and those ids sit before the cut by definition.
    * ``latest_*`` — the newest-row slots as of the prefix's end, so a
      ``compact_file`` that re-indexes the suffix can re-seed them.
    * ``prefix_end`` / ``identity`` — byte length of the prefix and the
      ``(st_ino, st_dev)`` of the file it was indexed in (I5).
    * ``skip_bytes`` — superseded collapsible rows left on disk INSIDE the
      prefix (an unfolded open). ``compact_file`` copies the prefix verbatim,
      so these are not bytes it can free.
    """

    def __init__(self) -> None:
        from array import array

        self.offsets = array("Q")
        self.lengths = array("Q")
        self.ids: list[str] = []
        # User turns can be separated by thousands of tool results. Keep raw
        # positions, not bodies or a policy about which turns count as chrome.
        self.user_indices = array("Q")
        self.user_index_complete = True
        #: Entry time of each prefix row, parallel to ``ids`` (8 bytes/row).
        #: WHY: a compaction's preserved user turns sit BEFORE its anchor, so
        #: the display page hoists prefix rows and must stamp their true entry
        #: time (:meth:`Transcript.entry_times_for`) without re-reading the
        #: prefix. Kept as a compact array rather than ``TranscriptEntry`` rows
        #: so the boot footprint stays the index's, not the journal's.
        self.ts = array("d")
        self._positions: dict[str, int] | None = None
        self._entry_ids_set: set[str] | None = None
        self.compactions: list[TranscriptEntry] = []
        self._residue_cache: list[TranscriptEntry] | None = []
        self._residue_zlib: bytes | None = None
        #: Prefix-row index of each ``residue`` row, so ``recent_entries`` can
        #: keep its "newest N rows of the journal" window exact.
        self.residue_index: list[int] = []
        self.injection_ids: set[str] = set()
        self.has_message = False
        self.has_assistant = False
        self.has_non_bookkeeping = False
        self.has_channel_activity = False
        self.latest_by_type: dict[str, TranscriptEntry] = {}
        self.latest_custom_entries: dict[str, TranscriptEntry] = {}
        self.latest_user: TranscriptEntry | None = None
        self.prefix_end = 0
        self.identity: tuple[int, int] = (0, 0)
        self.skip_bytes = 0
        self.residue_bytes = 0
        self.first_context_tokens = 0
        self.admitted_command_ids: set[str] = set()
        # Exact O(1) prefix folds for ``Session._reconstruct_profile_trust``
        # and ``Session._reconstruct_input_driver`` so resumed sessions never
        # materialise the dropped prefix to answer either boot/turn probe.
        self._pt_known = True
        self._pt_has_record = False
        self._pt_record_tainted = False
        self._pt_untrusted_since_assistant = False
        self._pt_legacy_tainted = False
        self.input_driver: str | None = None
        self.input_driver_known = True
        self.prefix_prunes: dict[str, str | dict[str, Any]] = {}
        self.prefix_prunes_known = True
        self._prunes_fallback_cache: dict[str, str | dict[str, Any]] | None = None
        #: Newest valid ``completion_attention`` row seen in the prefix
        #: ``(prefix_index, entry, byte_length)``. Kept as a single slot and
        #: spliced into ``residue`` at :meth:`finalize` so historical attention
        #: markers (20k+ rows on long sessions) never bloat ``residue`` while
        #: old-v1 sidecar fallbacks still see the exact newest valid origin.
        self._latest_valid_attention: tuple[int, TranscriptEntry, int] | None = None
        from local_operator.community.taint import entry_is_community_source
        from local_operator.harness.bridge_egress import entry_is_taint_source
        from local_operator.session.attention import ATTENTION_CUSTOM_TYPE
        from local_operator.session.input_classifiers import (
            INPUT_SURFACES,
            _input_surface_of,
            _profile_input_class,
        )

        self._sources = (entry_is_taint_source, entry_is_community_source)
        self._attention_custom_type = ATTENTION_CUSTOM_TYPE
        self._input_surfaces = INPUT_SURFACES
        self._input_surface_of = _input_surface_of
        self._profile_input_class = _profile_input_class

    @property
    def profile_trust_fold(self) -> ProfileTrustFold | None:
        """4-bool summary of ``_reconstruct_profile_trust`` over the prefix, or ``None``."""
        if not self._pt_known:
            return None
        from local_operator.session.input_classifiers import ProfileTrustFold

        return ProfileTrustFold(
            has_record=self._pt_has_record,
            record_tainted=self._pt_record_tainted,
            untrusted_since_assistant=self._pt_untrusted_since_assistant,
            legacy_tainted=self._pt_legacy_tainted,
        )

    @property
    def positions(self) -> dict[str, int]:
        """Lazy id -> last prefix index mapping (avoids 191k-entry dict build on boot)."""
        pos = self._positions
        if pos is None:
            pos = {row_id: idx for idx, row_id in enumerate(self.ids)}
            self._positions = pos
        return pos

    @positions.setter
    def positions(self, value: dict[str, int]) -> None:
        self._positions = value

    def last_position(self, entry_id: str) -> int | None:
        """A one-off join must not allocate a journal-sized dict just for one key."""
        if self._positions is not None:
            return self._positions.get(entry_id)
        return next((i for i in reversed(range(len(self.ids))) if self.ids[i] == entry_id), None)

    @property
    def entry_ids_set(self) -> set[str]:
        """Lazy set of all prefix row ids for constant-time ``has_entry`` lookups."""
        cached = self._entry_ids_set
        if cached is None:
            cached = set(self.ids)
            self._entry_ids_set = cached
        return cached

    @property
    def residue(self) -> list[TranscriptEntry]:
        """Ordered projection rows; decoded lazily when restored from prefix cache."""
        cached = self._residue_cache
        if cached is None:
            from local_operator.session import prefix_cache

            cached = prefix_cache.decode_residue_entries(
                self._residue_zlib or b"",
                lambda eid, ts_val, etype, payload: TranscriptEntry(
                    id=eid, ts=ts_val, type=etype, payload=payload
                ),
            )
            self._residue_cache = cached
            # Retain ``_residue_zlib`` (one non-GC-tracked bytes buffer) so
            # ``release_residue_cache()`` can drop the decoded Python object
            # graph after boot without re-compressing.
        return cached

    @residue.setter
    def residue(self, value: list[TranscriptEntry]) -> None:
        self._residue_cache = value
        self._residue_zlib = None
        self.prefix_prunes = collect_prunes(value)
        self.prefix_prunes_known = True
        self._prunes_fallback_cache = None

    def release_residue_cache(self) -> None:
        """Drop decoded residue entries when compressed zlib bytes are already held."""
        if self._residue_zlib is not None and self._residue_cache is not None:
            self._residue_cache = None

    def prunes(self) -> dict[str, str | dict[str, Any]]:
        """Prefix prune map without permanently decoding ``residue``."""
        if self.prefix_prunes_known:
            return dict(self.prefix_prunes)
        if self._prunes_fallback_cache is not None:
            return dict(self._prunes_fallback_cache)
        if self._residue_cache is not None:
            computed = collect_prunes(self._residue_cache)
        elif self._residue_zlib:
            computed = _collect_prunes_from_residue_zlib(self._residue_zlib)
        else:
            computed = {}
        self._prunes_fallback_cache = computed
        return dict(computed)

    @classmethod
    def from_loaded(cls, loaded: Any) -> "_PrefixSink":
        """Reconstruct a ``_PrefixSink`` from a validated ``prefix_cache.LoadedPrefix``."""
        sink = cls.__new__(cls)
        sink.offsets = loaded.offsets
        sink.lengths = loaded.lengths
        sink.ts = loaded.ts
        sink.ids = loaded.ids
        # A v1 sidecar knows only the last user. Reconstruct the sparse index
        # newest first, and only as far as readers actually walk.
        sink.user_indices = array("Q")
        sink.user_index_complete = loaded.latest_user is None
        sink._positions = None
        sink._entry_ids_set = None
        sink.compactions = [
            TranscriptEntry(id=item[0], ts=float(item[1]), type=item[2], payload=item[3])
            for item in loaded.compactions
        ]
        sink._residue_cache = None
        sink._residue_zlib = loaded.residue_zlib
        sink.residue_index = loaded.residue_index
        sink.injection_ids = loaded.injection_ids
        sink.has_message = loaded.has_message
        sink.has_assistant = loaded.has_assistant
        sink.has_non_bookkeeping = loaded.has_non_bookkeeping
        sink.has_channel_activity = loaded.has_channel_activity
        sink.latest_by_type = {
            k: TranscriptEntry(id=v[0], ts=float(v[1]), type=v[2], payload=v[3])
            for k, v in loaded.latest_by_type.items()
        }
        sink.latest_custom_entries = {
            k: TranscriptEntry(id=v[0], ts=float(v[1]), type=v[2], payload=v[3])
            for k, v in loaded.latest_custom_entries.items()
        }
        lu = loaded.latest_user
        sink.latest_user = (
            TranscriptEntry(id=lu[0], ts=float(lu[1]), type=lu[2], payload=lu[3])
            if lu is not None
            else None
        )
        sink.prefix_end = loaded.prefix_end
        sink.identity = loaded.identity
        sink.skip_bytes = loaded.skip_bytes
        sink.residue_bytes = loaded.residue_bytes
        sink.first_context_tokens = loaded.first_context_tokens
        sink.admitted_command_ids = loaded.admitted_command_ids
        pt_fold = getattr(loaded, "profile_trust_fold", None)
        if pt_fold is not None:
            sink._pt_known = True
            sink._pt_has_record = bool(pt_fold.has_record)
            sink._pt_record_tainted = bool(pt_fold.record_tainted)
            sink._pt_untrusted_since_assistant = bool(pt_fold.untrusted_since_assistant)
            sink._pt_legacy_tainted = bool(pt_fold.legacy_tainted)
        else:
            sink._pt_known = False
            sink._pt_has_record = False
            sink._pt_record_tainted = False
            sink._pt_untrusted_since_assistant = False
            sink._pt_legacy_tainted = False
        sink.input_driver_known = bool(getattr(loaded, "input_driver_known", False))
        sink.input_driver = (
            getattr(loaded, "input_driver", None) if sink.input_driver_known else None
        )
        sink.prefix_prunes_known = bool(getattr(loaded, "prefix_prunes_known", False))
        loaded_prunes = getattr(loaded, "prefix_prunes", None)
        sink.prefix_prunes = (
            dict(loaded_prunes)
            if (sink.prefix_prunes_known and isinstance(loaded_prunes, dict))
            else {}
        )
        sink._prunes_fallback_cache = None
        sink._latest_valid_attention = None
        from local_operator.community.taint import entry_is_community_source
        from local_operator.harness.bridge_egress import entry_is_taint_source

        sink._sources = (entry_is_taint_source, entry_is_community_source)
        return sink

    def observe(self, entry: TranscriptEntry, offset: int, length: int) -> None:
        idx = len(self.ids)
        if self._positions is not None:
            self._positions[entry.id] = idx
        if self._entry_ids_set is not None:
            self._entry_ids_set.add(entry.id)
        self.ids.append(entry.id)
        self.ts.append(float(entry.ts))
        self.offsets.append(offset)
        self.lengths.append(length)
        if self.first_context_tokens == 0:
            ctx = _first_positive_context_tokens(entry)
            if ctx > 0:
                self.first_context_tokens = ctx
        payload = entry.payload or {}
        custom_type = payload.get("custom_type")
        if entry.type == ENTRY_MESSAGE:
            self.has_message = True
            if payload.get("role") == "assistant":
                self.has_assistant = True
            if payload.get("role") == "user":
                self.user_indices.append(idx)
            if payload.get("kind") == CUSTOM_KIND_CUSTOM and custom_type:
                self.injection_ids.add(entry.id)
        if not is_bookkeeping_entry(entry):
            self.has_non_bookkeeping = True
            if not custom_type:
                self.has_channel_activity = True
        # Update the profile-trust and input-driver folds BEFORE the early
        # returns below (keep-set customs, taint sources, and compactions).
        if entry.type == ENTRY_CUSTOM:
            if custom_type == PROFILE_TRUST_CUSTOM_TYPE:
                self._pt_has_record = True
                details = payload.get("details")
                flag = details.get("untrusted") if isinstance(details, Mapping) else None
                self._pt_record_tainted = (not isinstance(flag, bool)) or flag
            elif custom_type == self._attention_custom_type:
                details = payload.get("details")
                origin = details.get("origin") if isinstance(details, Mapping) else None
                if isinstance(origin, str) and origin in self._input_surfaces:
                    self.input_driver = origin
        elif entry.type == ENTRY_MESSAGE:
            role = payload.get("role")
            if role == "tool":
                # Both reconstructions ignore tool messages (and any corrupt row
                # that fails _entry_to_message is also a no-op), so avoid
                # allocating Message objects on the dominant prefix row type.
                pass
            elif role == "assistant":
                # Assistant rows never stamp input_driver and only clear
                # ``untrusted_since_assistant`` in the legacy fold. When it is
                # already False, clearing is a no-op whether the row parses or
                # fails; validate only on the rare True->False transition so
                # corrupt assistant rows keep exact parity with _entry_to_message.
                if self._pt_untrusted_since_assistant:
                    msg = _entry_to_message(entry)
                    if msg is not None and getattr(msg, "role", None) == "assistant":
                        self._pt_untrusted_since_assistant = False
            else:
                msg = _entry_to_message(entry)
                if msg is not None:
                    msg_role = getattr(msg, "role", None)
                    if msg_role == "user":
                        stamped = self._input_surface_of(msg)
                        if stamped is not None:
                            self.input_driver = stamped
                    if msg_role == "tool":
                        pass
                    elif msg_role == "assistant":
                        self._pt_untrusted_since_assistant = False
                    else:
                        kind = self._profile_input_class(msg)
                        if kind == "untrusted":
                            if self._pt_has_record:
                                self._pt_record_tainted = True
                            self._pt_untrusted_since_assistant = True
                            self._pt_legacy_tainted = True
                        elif kind == "owner":
                            self._pt_legacy_tainted = self._pt_untrusted_since_assistant
        residue = self.residue
        self._residue_zlib = None
        if entry.type == ENTRY_COMPACTION:
            first_kept = payload.get("first_kept_entry_id")
            stub = TranscriptEntry(
                id=entry.id,
                ts=entry.ts,
                type=entry.type,
                payload={} if first_kept is None else {"first_kept_entry_id": first_kept},
            )
            self.compactions.append(stub)
            # Also in the residue: the economic gate's backward walk reads the
            # POSITION of each marker between usage rows (its yield window).
            residue.append(stub)
            self.residue_index.append(idx)
            return
        if entry.type == ENTRY_PRUNE:
            target = payload.get("target")
            if target:
                key = str(target)
                value = payload.get("replacement", str(payload.get("notice", "")))
                self.prefix_prunes[key] = _merge_prune_value(self.prefix_prunes.get(key), value)
            residue.append(entry)
            self.residue_index.append(idx)
            self.residue_bytes += length
            return
        if (
            entry.type == ENTRY_CUSTOM
            and custom_type == self._attention_custom_type
            and not any(source(entry.type, payload) for source in self._sources)
        ):
            # ``input_driver`` was already folded above. Keep only the single
            # newest valid ``completion_attention`` marker (inserted at
            # :meth:`finalize`) instead of retaining tens of thousands of
            # superseded prefix markers in ``residue``.
            details = payload.get("details")
            origin = details.get("origin") if isinstance(details, Mapping) else None
            if isinstance(origin, str) and origin in self._input_surfaces:
                self._latest_valid_attention = (idx, entry, length)
            return
        if (
            (custom_type in _PREFIX_KEEP_CUSTOM_TYPES or custom_type in _COLLAPSIBLE_CUSTOM_TYPES)
            and (entry.type == ENTRY_CUSTOM or payload.get("kind") == CUSTOM_KIND_CUSTOM)
            or any(source(entry.type, payload) for source in self._sources)
        ):
            residue.append(entry)
            self.residue_index.append(idx)
            self.residue_bytes += length
            return
        skeleton = _skeleton(entry)
        if skeleton is not None:
            residue.append(skeleton)
            self.residue_index.append(idx)

    def finalize(self) -> None:
        """Splice the single newest valid ``completion_attention`` row into residue."""
        latest = self._latest_valid_attention
        if latest is None:
            return
        from bisect import bisect_left

        attn_idx, attn_entry, attn_length = latest
        residue = self.residue
        pos = bisect_left(self.residue_index, attn_idx)
        residue.insert(pos, attn_entry)
        self.residue_index.insert(pos, attn_idx)
        self.residue_bytes += attn_length
        self._latest_valid_attention = None

    def drop_superseded_slots(self, dropped_indices: set[int]) -> None:
        """Compact out the handful of superseded collapsible custom rows in-place."""
        if not dropped_indices:
            return
        from array import array

        new_offsets = array("Q")
        new_lengths = array("Q")
        new_ts = array("d")
        new_ids: list[str] = []
        remap: dict[int, int] = {}
        indexed_slots = set(self.residue_index)
        indexed_slots.update(self.user_indices)
        if self._latest_valid_attention is not None:
            indexed_slots.add(self._latest_valid_attention[0])
        for old_idx in range(len(self.ids)):
            if old_idx in dropped_indices:
                continue
            new_idx = len(new_ids)
            if old_idx in indexed_slots:
                remap[old_idx] = new_idx
            new_offsets.append(self.offsets[old_idx])
            new_lengths.append(self.lengths[old_idx])
            new_ts.append(self.ts[old_idx])
            new_ids.append(self.ids[old_idx])
        old_residue = self.residue
        new_residue: list[TranscriptEntry] = []
        new_residue_index: list[int] = []
        for entry, old_idx in zip(old_residue, self.residue_index):
            if old_idx in dropped_indices:
                continue
            new_residue.append(entry)
            new_residue_index.append(remap[old_idx])
        if self._latest_valid_attention is not None:
            attn_idx, attn_entry, attn_length = self._latest_valid_attention
            if attn_idx in dropped_indices:
                self._latest_valid_attention = None
            else:
                self._latest_valid_attention = (remap[attn_idx], attn_entry, attn_length)
        self.offsets = new_offsets
        self.lengths = new_lengths
        self.ts = new_ts
        self.ids = new_ids
        self._residue_cache = new_residue
        self._residue_zlib = None
        self.residue_index = new_residue_index
        # Only custom rows collapse, but their removal shifts user slots.
        self.user_indices = array("Q", (remap[i] for i in self.user_indices))
        self._positions = None
        self._entry_ids_set = None


def _entry_from_raw_bytes(
    raw_line: bytes, *, warn_malformed: bool = True
) -> "TranscriptEntry | None":
    """Parse one UTF-8 JSONL bytes line into ``TranscriptEntry`` without re-encoding.

    Propagates ``UnicodeDecodeError`` so byte-corrupt journals fail identically
    to text-mode loading.
    """
    try:
        raw = json.loads(raw_line)
    except UnicodeDecodeError:
        raise
    except (json.JSONDecodeError, ValueError):
        if warn_malformed:
            logger.warning(
                "dropping malformed transcript line: %.120s",
                raw_line.decode("utf-8", errors="replace"),
            )
        return None
    if not isinstance(raw, dict):
        if warn_malformed:
            logger.warning(
                "dropping malformed transcript line: %.120s",
                raw_line.decode("utf-8", errors="replace"),
            )
        return None
    try:
        return TranscriptEntry(
            id=str(raw["id"]),
            ts=float(raw.get("ts", 0.0)),
            type=str(raw["type"]),
            payload=_decoded_payload(raw),
            inline_ui_source_version=_parse_inline_ui_version(raw.get("inline_ui_source_version")),
            inline_ui_source_blocks=_read_inline_ui_blocks(raw.get("inline_ui_source_blocks")),
            inline_ui_admission=_inline_ui_admission(raw),
        )
    except (KeyError, TypeError, ValueError):
        if warn_malformed:
            logger.warning(
                "dropping malformed transcript line: %.120s",
                raw_line.decode("utf-8", errors="replace"),
            )
        return None


def _find_newest_compaction_binary(
    handle: BinaryIO, file_size: int
) -> tuple[int, str | None] | None:
    """Seek backward in 256 KiB binary chunks to find the newest compaction row."""
    if file_size <= 0:
        return None
    pos = file_size
    scanned = 0
    carry = b""
    while pos > 0 and scanned < _BACKWARD_COMPACTION_MAX_SCAN_BYTES:
        step = min(pos, _BACKWARD_COMPACTION_CHUNK_BYTES)
        pos -= step
        scanned += step
        handle.seek(pos)
        chunk = handle.read(step)
        if not chunk:
            break
        buf = chunk + carry
        # Split on LF; the leading slice before the first LF may be partial unless pos == 0.
        lines = buf.splitlines(keepends=True)
        if pos > 0 and lines:
            carry = lines[0]
            candidates = lines[1:]
            base_off = pos + len(carry)
        else:
            carry = b""
            candidates = lines
            base_off = pos
        if not candidates:
            continue
        # Compute exact start offsets forward, then scan backward for newest compaction.
        offsets: list[int] = []
        cursor = base_off
        for ln in candidates:
            offsets.append(cursor)
            cursor += len(ln)
        for idx in range(len(candidates) - 1, -1, -1):
            ln = candidates[idx]
            if b'"compaction"' not in ln:
                continue
            try:
                raw = json.loads(ln)
            except (UnicodeDecodeError, ValueError):
                continue
            if (
                isinstance(raw, dict)
                and "id" in raw
                and raw.get("type") == ENTRY_COMPACTION
                and isinstance(raw.get("payload"), dict)
            ):
                first_kept = raw["payload"].get("first_kept_entry_id")
                return offsets[idx], (str(first_kept) if first_kept is not None else None)
    return None


def _superseded_collapsible_lines(
    handle: TextIO, layout: _OpenLayout | None = None
) -> tuple[frozenset[int], int]:
    """Line numbers (0-based, physical) of superseded collapsible rows, and their bytes.

    WHY THIS EXISTS (incident 2026-11-24, session ``96cf57e7acb7``): a 974 MB
    journal whose 922 ``frontend_state_checkpoint_v1`` rows (670 MiB) were all
    but one superseded. :meth:`Transcript.compact_file` drops exactly those rows,
    but its only caller is the prune pass, and a session that never prunes a
    tool output never folds — so every cold open parsed all 73,053 rows into
    resident objects: 2,392 MiB of footprint from one ``Transcript(...)``
    (measured on an APFS clone), re-paid by every wake that engaged the session
    until swap filled the disk.

    One streaming pass holding one line at a time. A row is a CANDIDATE when
    :data:`_CUSTOM_ROW_PREFIX` matches, and only a candidate that also PARSES as
    a custom row of that type may become "the newest" (PR #4513 R1): a crash
    that tears the newest checkpoint mid-row, followed by an append that runs
    onto it, leaves a line that still opens with the prefix — counting it would
    make the fold delete the last valid copy, which the loader then drops as
    malformed. The one line is parsed and discarded, so residency stays one row.

    The caller passes the SAME handle the loader then reads (after ``seek(0)``,
    PR #4513 R2): the returned numbers index that handle's line iteration, and a
    journal replaced between two separate opens would have its rows skipped by
    another file's numbers. The handle is text, utf-8, ``newline=""`` — the
    loader's line splitting (universal newlines, so a stray ``\\r`` numbers the
    same either way) with line endings left untranslated, so the byte counts
    below and the fold's copy are exact; a binary read splits only on ``\\n``
    and would number a stray ``\\r`` differently. A byte-corrupt journal raises
    here as it would in the loader. For each
    collapsible type the NEWEST matching line is kept and every older matching
    line is returned — the same newest-wins rule
    :meth:`Transcript._superseded_custom_indices` applies, so dropping these
    yields exactly the list a prune-free ``compact_file`` would leave. A newer
    row of the same type the prefix MISSED only makes the dropped ones more
    superseded, never less. The byte total counts newlines: it is what a
    rewrite frees on disk.
    """
    newest: dict[str, tuple[int, int]] = {}
    superseded: set[int] = set()
    dead_bytes = 0
    for number, line in enumerate(handle):
        if layout is not None:
            layout.observe(number, line)
        match = _CUSTOM_ROW_PREFIX.match(line)
        if match is None:
            continue
        custom_type = match.group(1)
        if custom_type not in _COLLAPSIBLE_CUSTOM_TYPES:
            continue
        if not _is_loadable_custom_row(line, custom_type):
            # Left for the loader to keep or drop exactly as before; it neither
            # supersedes an earlier row nor can be superseded (R1).
            continue
        previous = newest.get(custom_type)
        if previous is not None:
            superseded.add(previous[0])
            dead_bytes += previous[1]
        # Bytes, not characters: this total is compared with what a rewrite
        # frees on disk (``reclaimable_bytes`` vs ``compact_file``).
        newest[custom_type] = (number, len(line.encode("utf-8")))
    return frozenset(superseded), dead_bytes


def _is_loadable_custom_row(line: str, custom_type: str) -> bool:
    """Whether ``line`` loads as a custom row of ``custom_type`` (see R1 above).

    Mirrors what :meth:`TranscriptEntry.from_json` needs (an object with an
    ``id`` and a ``type``) plus the payload's ``custom_type`` that
    ``latest_custom`` matches on. ``from_json`` itself is not called: it logs
    every malformed row, and the loader already does that once.
    """
    try:
        raw = json.loads(line)
    except ValueError:
        return False
    if not isinstance(raw, dict) or "id" not in raw or raw.get("type") != ENTRY_CUSTOM:
        return False
    payload = raw.get("payload")
    return isinstance(payload, dict) and payload.get("custom_type") == custom_type


def _decoded_payload(raw: dict[str, Any]) -> dict[str, Any]:
    # The prefix cache stores (id, ts, type, payload). Carry the writer in
    # that in-memory projection, but never in the strict on-disk Message
    # schema: older readers ignore new envelope fields, not message fields.
    payload = dict(raw.get("payload", {}))
    writer = raw.get("spend_session_id")
    if isinstance(writer, str):
        payload["spend_session_id"] = writer
    return payload


@dataclass
class TranscriptEntry:
    """One line of the transcript. ``id`` is stable and referenced by
    compaction entries (``first_kept_entry_id``)."""

    id: str
    ts: float
    type: str  # ENTRY_MESSAGE | ENTRY_COMPACTION | ENTRY_CUSTOM
    payload: dict[str, Any] = field(default_factory=dict)

    # Envelope-only metadata: older journal readers ignore unknown envelope
    # keys. The public payload is already prose, so even old journal and file
    # readers cannot accidentally display component JSON.
    inline_ui_source_version: int | None = None
    inline_ui_source_blocks: tuple[tuple[int, str], ...] = ()
    # The original desktop driver's passive presentation choice. This stays
    # on the envelope, never in model context or in a replayed Message's live
    # hint. Absence (pre-contract) is distinct from an explicit opt-out.
    inline_ui_admission: bool | None = None

    def to_json(self) -> str:
        row: dict[str, Any] = {
            "id": self.id,
            "ts": self.ts,
            "type": self.type,
            "payload": self.payload,
        }
        if "spend_session_id" in self.payload:
            payload = dict(self.payload)
            row["spend_session_id"] = payload.pop("spend_session_id")
            row["payload"] = payload
        if self.inline_ui_admission is not None:
            row["inline_ui_admission"] = self.inline_ui_admission is True
        if self.inline_ui_source_version is not None:
            row["inline_ui_source_version"] = self.inline_ui_source_version
            if self.inline_ui_source_blocks:
                row["inline_ui_source_blocks"] = self.inline_ui_source_blocks
        return json.dumps(row, separators=(",", ":"))

    @staticmethod
    def from_json(line: str, *, warn_malformed: bool = True) -> "TranscriptEntry | None":
        """Parse one line; malformed lines are dropped individually (a corrupt
        row must never destroy the whole replay).

        Speculative readers may inspect rows replay would never reach. They
        suppress the payload-bearing warning without changing replay's parser.
        """
        try:
            raw = json.loads(line)
            return TranscriptEntry(
                id=str(raw["id"]),
                ts=float(raw.get("ts", 0.0)),
                type=str(raw["type"]),
                payload=_decoded_payload(raw),
                inline_ui_source_version=_parse_inline_ui_version(
                    raw.get("inline_ui_source_version")
                ),
                inline_ui_source_blocks=_read_inline_ui_blocks(raw.get("inline_ui_source_blocks")),
                inline_ui_admission=_inline_ui_admission(raw),
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            if warn_malformed:
                logger.warning("dropping malformed transcript line: %.120s", line)
            return None

    @staticmethod
    def from_json_bytes(raw: bytes, *, warn_malformed: bool = True) -> "TranscriptEntry | None":
        """Fast-path UTF-8 byte parser via lazy ``pydantic_core.from_json``.

        Parses valid UTF-8 JSON directly in Rust without an intermediate
        ``str`` decode copy, falling back to
        ``from_json(raw.decode("utf-8", errors="replace"))`` on ``ValueError``
        so lossy UTF-8 bytes, lone surrogates, and malformed-line warnings
        preserve exact parity with :meth:`from_json`.
        """
        from_json = _RUST_FROM_JSON
        if from_json is None:
            from_json = _get_rust_from_json()
        parsed: Any = None
        if from_json and from_json is not False:
            try:
                parsed = from_json(raw)
            except ValueError:
                parsed = None
        if parsed is None:
            return TranscriptEntry.from_json(
                raw.decode("utf-8", errors="replace"), warn_malformed=warn_malformed
            )
        try:
            if type(parsed) is not dict:
                raise TypeError("transcript line must be a JSON object")
            pget = parsed.get
            raw_id = parsed["id"]
            raw_type = parsed["type"]
            raw_ts = pget("ts", 0.0)
            if "payload" not in parsed:
                payload: dict[str, Any] = {}
            else:
                raw_payload = parsed["payload"]
                # ``parsed`` is freshly decoded and never shared, so reuse its
                # payload dict directly without an extra shallow copy.
                payload = raw_payload if type(raw_payload) is dict else dict(raw_payload)
            writer = pget("spend_session_id")
            if type(writer) is str or isinstance(writer, str):
                payload["spend_session_id"] = writer
            raw_ver = pget("inline_ui_source_version")
            raw_blocks = pget("inline_ui_source_blocks")
            return TranscriptEntry(
                id=raw_id if type(raw_id) is str else str(raw_id),
                ts=raw_ts if type(raw_ts) is float else float(raw_ts),
                type=raw_type if type(raw_type) is str else str(raw_type),
                payload=payload,
                inline_ui_source_version=(
                    raw_ver if (type(raw_ver) is int and raw_ver > 0) else None
                ),
                inline_ui_source_blocks=(
                    _read_inline_ui_blocks(raw_blocks) if raw_blocks is not None else ()
                ),
                inline_ui_admission=_inline_ui_admission(parsed),
            )
        except (KeyError, TypeError, ValueError):
            if warn_malformed:
                logger.warning(
                    "dropping malformed transcript line: %.120s",
                    raw.decode("utf-8", errors="replace"),
                )
            return None


_RUST_FROM_JSON: Callable[[bytes | str], Any] | Literal[False] | None = None


def _get_rust_from_json() -> Callable[[bytes | str], Any] | None:
    """Lazily import ``pydantic_core.from_json`` without touching the CLI import graph."""
    global _RUST_FROM_JSON
    if _RUST_FROM_JSON is None:
        try:
            from pydantic_core import from_json as _pc_from_json

            _RUST_FROM_JSON = _pc_from_json
        except ImportError:
            _RUST_FROM_JSON = False
    return _RUST_FROM_JSON if _RUST_FROM_JSON is not False else None


def _inline_ui_admission(row: dict[str, Any]) -> bool | None:
    # Invalid declarations must not become absent (eligible for legacy proof)
    # when an archive fold rewrites the journal.
    return row["inline_ui_admission"] is True if "inline_ui_admission" in row else None


def _parse_inline_ui_version(value: object) -> int | None:
    # Preserve positive future versions across journal rewrites without
    # interpreting them; a malformed marker cannot make the row unreadable.
    return value if type(value) is int and value > 0 else None


def _read_inline_ui_blocks(value: object) -> tuple[tuple[int, str], ...]:
    if not isinstance(value, list):
        return ()
    blocks: list[tuple[int, str]] = []
    for item in value:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or type(item[0]) is not int
            or not isinstance(item[1], str)
            or item[0] < 0
            or (blocks and item[0] <= blocks[-1][0])
        ):
            return ()
        blocks.append((item[0], item[1]))
    return tuple(blocks)


def _pin_image_grid_blocks(
    directory: Path, cwd: str, blocks: tuple[tuple[int, str], ...]
) -> tuple[tuple[int, str], ...]:
    """Rewrite each valid `image_grid` fence's `src` to its pinned store path.

    Best-effort: :func:`~local_operator.session.inline_image_store.pin_inline_image`
    never raises and returns ``None`` for a source the relay route would refuse,
    in which case that item keeps its original path. Readers project the JOINED
    text, so the joined rewrite is the authority: a fence split across blocks is
    pinned only when the per-block rewrites recombine to exactly the joined
    result, and otherwise every block stays original (no partial/incorrect
    rewrite). ``cwd`` is read from the session's durable record only on the
    first actual pin, so rows with no grid never touch disk for it.
    """
    from local_operator.session.inline_image_store import pin_inline_image
    from local_operator.session.inline_ui_text import rewrite_image_grid_srcs

    resolved_cwd: list[str] = [cwd] if cwd else []

    def pin(src: str) -> str | None:
        if not resolved_cwd:
            resolved_cwd.append(read_session_cwd(directory))
        return pin_inline_image(directory, src, cwd=resolved_cwd[0])

    joined = "".join(text for _, text in blocks)
    rewritten_joined = rewrite_image_grid_srcs(joined, pin)
    if rewritten_joined == joined:
        return blocks
    per_block = tuple((index, rewrite_image_grid_srcs(text, pin)) for index, text in blocks)
    if "".join(text for _, text in per_block) != rewritten_joined:
        # A fence spans a block boundary (or a boundary breaks the joined
        # fence): per-block rewrites cannot reproduce what readers project, so
        # leave every block untouched rather than store a partial rewrite.
        return blocks
    return per_block


def _normalize_native_provenance_rows(rows: list[TranscriptEntry]) -> list[TranscriptEntry]:
    """Strip a native provenance fact down to its bookkeeping payload.

    Native provenance facts are BOOKKEEPING, never conversation messages.
    Existing replay/audit/display decoders already skip ``ENTRY_CUSTOM``; no old
    client must understand a new hidden flag. Called for every message commit
    that carries file-capture bindings (``append_messages`` and the mixed
    ``append_batch``), before proof publication, so metadata failures cannot
    create phantom transcript cards.
    """
    from local_operator.session.file_provenance import NATIVE_TYPES

    return [
        (
            TranscriptEntry(
                row.id,
                row.ts,
                ENTRY_CUSTOM,
                {
                    "custom_type": row.payload["custom_type"],
                    "details": row.payload.get("details", {}),
                },
            )
            if row.payload.get("custom_type") in NATIVE_TYPES
            else row
        )
        for row in rows
    ]


def _message_entry(
    id_: str,
    ts: float,
    type_: str,
    payload: dict[str, Any],
    message: Message | CustomMessage,
    *,
    directory: Path | None = None,
    cwd: str = "",
) -> TranscriptEntry:
    entry = TranscriptEntry(id_, ts, type_, payload)
    if not isinstance(message, Message):
        if message._inline_ui_driver_veto:
            entry.inline_ui_admission = False
        return entry
    if message.role == "user" and message._inline_ui_viewer_capable is not None:
        from local_operator.session.input_classifiers import _input_surface_of

        if _input_surface_of(message) == "desktop":
            entry.inline_ui_admission = message._inline_ui_viewer_capable
    if message.role != "assistant" or message._inline_ui_source_version != 1:
        return entry
    from local_operator.session.inline_ui_text import project_inline_ui
    from local_operator.session.runtime.inline_ui_egress import (
        is_text_block,
        replace_text_content,
    )

    # Read the already privacy-filtered encoding; never recover text that the
    # standard retained-message seam discarded. Preserve block order for replay.
    blocks = tuple(
        (i, block["text"])
        for i, block in enumerate(payload.get("content", ()))
        if is_text_block(block)
    )
    original_source = "".join(text for _, text in blocks)
    source = original_source
    if directory is not None and "lop-ui" in source:
        # Pin every grid raster the relay route could serve BEFORE projecting to
        # fallback Markdown, so both the stored fence (`inline_ui_source_blocks`)
        # and the fallback `text` link to immutable content-addressed bytes and
        # survive scratchpad reclamation or an overwritten original. A failure
        # here must never fail the message write: keep the original blocks.
        try:
            pinned_blocks = _pin_image_grid_blocks(directory, cwd, blocks)
        except Exception:  # noqa: BLE001 -- best-effort durability, never fatal
            logger.warning(
                "inline image pinning failed; keeping original image_grid srcs",
                exc_info=True,
            )
            pinned_blocks = blocks
        blocks = pinned_blocks
        source = "".join(text for _, text in blocks)
    text = project_inline_ui(source, streaming=False, source_version=1, capabilities=frozenset())[
        "text"
    ]
    # Compare against the ORIGINAL source: a row with no rendered inline UI stays
    # byte-identical (no source blocks, no payload rewrite).
    if text != original_source:
        entry.inline_ui_source_version = 1
        entry.inline_ui_source_blocks = blocks
        replace_text_content(payload, text)
    return entry


def _replay_inline_ui_source(entry: TranscriptEntry, payload: dict[str, Any]) -> None:
    if entry.inline_ui_source_version != 1 or not entry.inline_ui_source_blocks:
        return
    from local_operator.session.runtime.inline_ui_egress import is_text_block

    content = [block for block in payload.get("content", []) if not is_text_block(block)]
    for index, text in entry.inline_ui_source_blocks:
        if index > len(content):
            return  # Malformed optional source metadata cannot damage the prose row.
        content.insert(index, {"type": "text", "text": text})
    payload["content"] = content


def encode_message_payload(
    message: Message | CustomMessage, attachments: AttachmentStore | None = None
) -> dict[str, Any]:
    """Serialize a message for one transcript row, omitting what a reader can
    reconstruct.

    Three redundancies, measured at 26% of a real 66-entry transcript:

    - ``exclude_defaults`` drops the ``"is_error":false``/``"usage":null``/
      ``"tool_calls":[]`` filler that ``model_dump`` writes on every row.
      Reading is unaffected because every omitted value IS the pydantic
      default, so rows from older builds and rows from this one both load.
    - The message ``id`` is already the entry id; repeating it inside the
      payload buys nothing and ``_entry_to_message`` overwrites it from the
      entry anyway.
    - ``raw_arguments`` is the provider's verbatim JSON argument string. When
      it round-trips to the same object as ``arguments`` it is a second,
      *escape-inflated* copy of data already on the row — on the measured
      transcript, 22.9 KB of escaped duplicate against 22.0 KB of structure.
      Dropped in that case only: wire clients fall back to
      ``json.dumps(arguments)``, which is the same call, and a string that
      does NOT round-trip (a model emitting non-canonical or repaired JSON) is
      kept verbatim because that is exactly where byte fidelity matters.
    """
    from local_operator.memory_privacy import retained_message

    # Also cover direct journal producers/alternate provider payloads that did
    # not pass through the loop's retained-copy seam. Never mutate execution.
    message = retained_message(message)
    message = _without_blank_user_text(message)
    payload = message.model_dump(exclude_defaults=True, exclude={"id"})
    _stamp_audio_discriminants(message, payload)
    _stamp_document_discriminants(message, payload)
    _stamp_cache_diagnostics_id(message, payload)
    _stamp_prestaged_image_refs(message, payload, attachments)
    _externalize_attachments(payload, attachments)
    for call in payload.get("tool_calls") or ():
        raw = call.get("raw_arguments")
        if raw is None:
            continue
        try:
            redundant = json.loads(raw) == call.get("arguments", {})
        except (json.JSONDecodeError, TypeError):
            redundant = False
        if redundant:
            call.pop("raw_arguments")
    return payload


def _stamp_cache_diagnostics_id(message: Message | CustomMessage, payload: dict[str, Any]) -> None:
    """Write the turn's diagnosed Anthropic id into the row's ``usage``, in place.

    The id rides ``Usage`` as a PRIVATE attribute so no frame or receipt pays
    for it, which also means ``model_dump`` above never sees it: this encoder is
    the one place it reaches disk (see ``CACHE_DIAGNOSTICS_ID_KEY``). A row
    without a diagnosed call gains nothing, so every other row stays
    byte-identical.
    """
    usage_payload = payload.get("usage")
    if not isinstance(usage_payload, dict):
        return
    diagnosed = cache_diagnostics_id_of(getattr(message, "usage", None))
    if diagnosed:
        usage_payload[CACHE_DIAGNOSTICS_ID_KEY] = diagnosed


def newest_cache_diagnostics_id(entries: Sequence[TranscriptEntry]) -> str | None:
    """The newest persisted cache-diagnostics id in ``entries``, or ``None``.

    Read by a resumed ``Session`` to continue the diagnostics chain. Newest row
    wins, uncut by compaction: the API compares against the last REQUEST it
    fingerprinted, which a later rewrite of the local context does not change.
    """
    for entry in reversed(entries):
        if entry.type != ENTRY_MESSAGE:
            continue
        usage_payload = entry.payload.get("usage")
        if isinstance(usage_payload, dict):
            value = usage_payload.get(CACHE_DIAGNOSTICS_ID_KEY)
            if isinstance(value, str) and value:
                return value
    return None


def _without_blank_user_text(message: Message | CustomMessage) -> Message | CustomMessage:
    """A user ``message`` with its removable blank text blocks dropped.

    Applied in the encoder so NO producer can persist an empty text block
    (``{}`` on disk; #2460 was one producer, ``Message.user``, and fixing the
    constructor alone leaves every hand-built ``Message(role="user", ...)``
    able to write it again). User rows only: assistant and tool rows have
    their own emptiness rules at the wire (``_is_empty_assistant``,
    ``EMPTY_TOOL_RESULT_TEXT``), and a pruned tool row's text is a notice.
    Returns the same object when nothing changes, so an unaffected row is
    byte-identical and keeps its compaction-cache identity.
    """
    if not isinstance(message, Message) or message.role != "user":
        return message
    content = drop_blank_text_blocks(message.content)
    if len(content) == len(message.content):
        return message
    return message.model_copy(update={"content": content})


#: Key a content block carries when its media lives in the attachment store
#: instead of inline. Deliberately NOT a pydantic field of ``ImageContent``:
#: the wire model never sees it, because :func:`_resolve_attachments` inlines
#: the bytes back before replay, and an older build reading a row that
#: carries it simply ignores the unknown key — the block still parses as an
#: image with an empty ``data``, which degrades like any missing media.
#:
#: :class:`~local_operator.harness.types.AttachmentContent` spells the same
#: key as a DECLARED field — there the digest is durable payload, not an
#: encoding convention, which is why neither pass below ever touches an
#: artifact block's reference.
ATTACHMENT_KEY = "attachment"

#: Placeholder ``data`` an unresolvable reference is rehydrated with. Empty
#: string would parse identically; the marker exists so a host that inspects
#: the replayed message can tell "no image" from "image we could not load".
ATTACHMENT_MISSING = ""


def _stamp_audio_discriminants(message: Message | CustomMessage, payload: dict[str, Any]) -> None:
    """Re-add ``type: "audio"`` to encoded audio blocks, in place.

    ``exclude_defaults`` drops ``type`` because it IS each block model's
    default — harmless while every data-carrying block was an image, because
    the ``Content`` union then could not be confused about what it was. With
    TWO carriers the missing discriminant is ambiguous, and pydantic's smart
    union resolves that ambiguity toward ``ImageContent`` (measured: a row
    block ``{"data": ..., "mime_type": "audio/webm"}`` parses as an IMAGE
    carrying audio bytes, and ``{"data": ...}`` — the wav default's row — the
    same). A recording replayed as an image is re-sent as a base64 image on
    every later turn, so the row MUST say what it holds.

    Stamped from the SOURCE message's blocks, zipped positionally with the
    dump (same list, same order — the dump is taken above, before anything
    mutates either side), rather than guessed from mime prefixes: the source
    model is the authority on which block is audio.

    Only audio is stamped. Image rows keep dropping their default, so every
    pre-existing row stays byte-identical — a message without audio blocks
    gains nothing from this pass.
    """
    content = payload.get("content")
    source = getattr(message, "content", None)
    if not isinstance(content, list) or not isinstance(source, list):
        return
    for block, encoded in zip(source, content):
        if isinstance(block, AudioContent) and isinstance(encoded, dict):
            encoded["type"] = block.type


def _stamp_document_discriminants(
    message: Message | CustomMessage, payload: dict[str, Any]
) -> None:
    """Re-add ``type: "document"`` to encoded document blocks, in place.

    Same trap as audio (see :func:`_stamp_audio_discriminants`): the encoder
    dumps with ``exclude_defaults`` and ``type`` IS the model default, so a
    typeless durable row with a ``data`` string parses back as
    :class:`ImageContent` — a PDF replayed as an image on every later turn.
    Stamped from the SOURCE blocks rather than guessed from ``filename``/
    ``mime_type``: a live block is the authority on what it is.

    Documents are stamped ALWAYS (unlike audio, which only needs the stamp
    when it exists): the contract's durable shape carries the discriminant,
    which is also what lets a reader tell a document row from an attachment
    reference without inferring from key combos.
    """
    content = payload.get("content")
    source = getattr(message, "content", None)
    if not isinstance(content, list) or not isinstance(source, list):
        return
    for block, encoded in zip(source, content):
        if isinstance(block, DocumentContent) and isinstance(encoded, dict):
            encoded["type"] = block.type


def _stamp_prestaged_image_refs(
    message: Message | CustomMessage,
    payload: dict[str, Any],
    attachments: AttachmentStore | None,
) -> None:
    """Write pre-staged ``ImageContent.digest`` directly under ``attachment``.

    Avoids base64 decode, SHA-256 re-hash, and duplicate blob write when an
    image was already staged in ``AttachmentStore`` via ``POST /v1/desktop/attachments``
    (or resolved earlier from the same store).
    """
    if attachments is None:
        return
    content = payload.get("content")
    source = getattr(message, "content", None)
    if not isinstance(content, list) or not isinstance(source, list):
        return
    for block, encoded in zip(source, content):
        if not isinstance(block, ImageContent) or not isinstance(encoded, dict):
            continue
        digest = getattr(block, "digest", None)
        if not isinstance(digest, str) or not digest:
            continue
        if attachments.has(digest):
            encoded.pop("data", None)
            encoded[ATTACHMENT_KEY] = digest
            encoded["mime_type"] = block.mime_type


def _externalize_attachments(payload: dict[str, Any], attachments: AttachmentStore | None) -> None:
    """Move inline base64 image payloads out of ``payload`` into the store.

    In place, on the encoded payload dict. A block whose write fails keeps
    its inline data — the fallback is larger on disk, never wrong to read.
    Only blocks above a small floor are externalized: a 200-byte inline
    image costs less than the reference plus the store round-trip, and
    churning the store for favicon-sized images buys nothing.
    """
    if attachments is None:
        return
    content = payload.get("content")
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, dict):
            continue
        # DOCUMENTS are externalized like images but on their own arm, because
        # the identifying key is ``type`` (stamped just above) and the durable
        # row also drops the live ``digest`` field: the reference lives under
        # ``attachment``, mirroring the image convention. Below the floor the
        # bytes stay inline -- a small text file costs less than a reference
        # plus a store round-trip on every replay.
        if block.get("type") == "document" or (
            "filename" in block and "mime_type" in block and "data" in block
        ):
            data = block.get("data")
            if not isinstance(data, str) or len(data) < _ATTACHMENT_FLOOR_BYTES:
                continue
            ref = attachments.put(data, str(block.get("mime_type", "application/octet-stream")))
            if ref is None:
                continue
            block.pop("data", None)
            block.pop("digest", None)
            block[ATTACHMENT_KEY] = ref.digest
            block["mime_type"] = ref.mime_type
            continue
        # An ARTIFACT block is ref-based by construction — its bytes were
        # cached by its producer before the block existed — so there is
        # nothing to externalize, and the guard is explicit rather than by
        # accident of shape: ``data`` is not a field it carries, and the
        # ``attachment`` key it does carry is the reference itself.
        if block.get("kind") in ATTACHMENT_KINDS:
            continue
        # Identify media blocks by the ``data`` key, NOT by ``type``: the
        # encoder dumps with ``exclude_defaults``, and ``type`` IS the
        # pydantic default on every content model, so the discriminant is
        # absent from the encoded row (audio blocks are stamped back by
        # ``_stamp_audio_discriminants``; the attachment model's ``kind`` is
        # required precisely so it cannot be dropped the same way). A text
        # block never carries ``data``.
        data = block.get("data")
        if not isinstance(data, str) or len(data) < _ATTACHMENT_FLOOR_BYTES:
            continue
        # Which default the absent mime falls back to depends on WHICH block
        # this is: the encoder drops ``type`` and, with it, a defaulted
        # ``mime_type`` — ``image/png`` for an image, ``audio/wav`` for a
        # recording — so the block's own discriminant is what decides. The
        # audio branch is reachable because the stamp above guarantees the
        # type on every audio block this pass ever sees.
        default_mime = "audio/wav" if block.get("type") == "audio" else "image/png"
        ref = attachments.put(data, str(block.get("mime_type", default_mime)))
        if ref is None:
            continue
        block.pop("data", None)
        block[ATTACHMENT_KEY] = ref.digest
        block["mime_type"] = ref.mime_type


def _resolve_attachments(payload: dict[str, Any], attachments: AttachmentStore) -> None:
    """Inline the bytes an externalized block references, on a cloned content list.

    The mirror of :func:`_externalize_attachments` on the read path. A
    reference that no longer resolves degrades to an empty image rather than
    raising, for the same reason malformed transcript lines are dropped
    individually: one missing attachment must not take down a resume.

    Clones ``content`` and every dict block before mutating so callers that
    shallow-copied ``entry.payload`` (such as :func:`_entry_to_message`) never
    mutate the resident :class:`TranscriptEntry` in place — otherwise a
    ``build_llm_history()`` followed by :meth:`Transcript.compact_file` would
    re-inline full base64 payloads (or ``data=""``) back into ``transcript.jsonl``.
    """
    raw_content = payload.get("content")
    if not isinstance(raw_content, list):
        return
    content = [dict(block) if isinstance(block, dict) else block for block in raw_content]
    payload["content"] = content
    for block in content:
        if not isinstance(block, dict):
            continue
        # DOCUMENTS: the mirror of the externalize arm above, and the digest is
        # RESTORED onto the block rather than popped (amendment 4) -- a
        # resolved document row keeps naming its retained copy, which the path
        # hint and a later compaction manifest both read. A missing blob
        # becomes a named TEXT notice: an empty document block would render as
        # nothing at all, which is how the operator's PDF silently vanished in
        # the first place.
        if block.get("type") == "document" or (
            "filename" in block and "mime_type" in block and ATTACHMENT_KEY in block
        ):
            digest = block.get(ATTACHMENT_KEY)
            if not isinstance(digest, str):
                continue
            resolved_document = attachments.get(digest)
            if resolved_document is None:
                filename = str(block.get("filename") or "an attached file")
                mime = str(block.get("mime_type") or "unknown type")
                logger.warning("transcript references missing attachment %s", digest)
                block.clear()
                block.update(
                    {
                        "type": "text",
                        "text": (
                            f"[The attached file {filename} ({mime}) could not be loaded from "
                            "the attachment store; its retained copy is missing. Ask the user "
                            "to attach the file again.]"
                        ),
                    }
                )
                continue
            data, mime_type = resolved_document
            block.pop(ATTACHMENT_KEY, None)
            block["data"] = data
            block["mime_type"] = mime_type
            block["digest"] = digest
            continue
        # Artifact blocks are NOT resolved here, deliberately. This pass
        # inlines bytes for consumers that need them in memory and, for a
        # legacy image block, POPS the digest as it goes — correct where the
        # digest is an encoding detail of the row. An artifact's digest is
        # THE durable fact (provenance, name and content type hang off it),
        # and its bytes have a served route of their own, so popping it here
        # would both lose the reference at the next ``compact_file`` fold and
        # base64-inline media — video included — into every replay. Consumers
        # read the store on demand instead (the TUI's mount, the desktop UI's
        # digest route, the mobile daemon).
        if block.get("kind") in ATTACHMENT_KINDS:
            continue
        digest = block.pop(ATTACHMENT_KEY, None)
        if not isinstance(digest, str):
            continue
        resolved = attachments.get(digest)
        if resolved is None:
            logger.warning("transcript references missing attachment %s", digest)
            block["data"] = ATTACHMENT_MISSING
            continue
        data, mime_type = resolved
        block["data"] = data
        block["mime_type"] = mime_type
        if block.get("type") in (None, "image"):
            block["digest"] = digest
            try:
                block["byte_len"] = attachments.size_for(digest)
            except OSError:
                pass


#: Below this many base64 characters an image stays inline. The reference
#: itself is ~60 bytes of JSON plus a store round-trip on every replay, so
#: the break-even is well under a kilobyte; 1 KiB is the conservative round
#: number that keeps genuinely tiny images (thumbnails, 1px spacers) out of
#: the store entirely.
_ATTACHMENT_FLOOR_BYTES = 1024


def _entry_start_in_bytes(buf: bytes, entry_id: str) -> int | None:
    """Offset inside ``buf`` where the row carrying ``entry_id`` opens, or None.

    The same byte needle the cursor locator uses, accepted only at a line start
    (buffer start or right after a newline). ``None`` means "cannot re-anchor
    exactly": the caller keeps its older, wider suffix, which is still verified.
    """
    needle = _cursor_needle(entry_id)
    index = buf.find(needle)
    while index != -1:
        if index == 0 or buf[index - 1] == 0x0A:
            return index
        index = buf.find(needle, index + 1)
    return None


@dataclass(frozen=True)
class TailAnchor:
    """The verified byte suffix a cached tail page's rows were decoded from.

    ``[suffix_start, size)`` spans the returned rows (plus any skipped blank,
    hidden or malformed lines between them) from the OLDEST returned row's
    first byte, and ``digest`` is blake2b over exactly those bytes. An APPEND
    leaves that range byte-identical, so a digest match over the longer file
    proves the cached rows are still that file suffix's rows; a rewrite or
    rotation changes the digest (or the inode) and the caller falls back to a
    normal read. Extending a page RE-ANCHORS to the oldest row the new page
    keeps, so the suffix stays the page window's own span and does not grow
    with the session's append history.
    """

    suffix_start: int
    size: int
    digest: bytes


_TAIL_ANCHOR_DIGEST_SIZE = 16
#: An append larger than this is read from EOF instead: the normal tail reader
#: already stops after ``limit + 1`` rows, so a huge catch-up gains nothing
#: from extension.
_TAIL_EXTEND_MAX_APPEND_BYTES = 4 << 20
#: The suffix an anchor may cover. A page of normal rows spans far less; a
#: monster-row page past this is simply not anchored (and an extension that
#: cannot re-anchor below the bound answers None), so extension never reads or
#: hashes more than this on any append, whatever the chain length.
_TAIL_ANCHOR_MAX_SUFFIX_BYTES = 8 << 20


def _tail_digest(*chunks: "bytes | memoryview") -> bytes:
    digest = hashlib.blake2b(digest_size=_TAIL_ANCHOR_DIGEST_SIZE)
    for chunk in chunks:
        digest.update(chunk)
    return digest.digest()


def tail_anchor_for_page(directory: str | Path, page: TranscriptPage) -> TailAnchor | None:
    """Anchor for a just-read plain-journal tail page, or ``None`` if not reusable.

    Only a page whose verified source signature still matches the file, rendered
    from the plain journal (never an archive decode), with at least one row,
    gets an anchor. The oldest returned row is located by the same verified
    byte search the cursor reader uses; anything that does not line up simply
    answers ``None`` — the cache then behaves exactly as it did before.
    """
    if (
        page.source_signature is None
        or page.source_is_plain is not True
        or page.archive_generation is not None
        or not page.entries
    ):
        return None
    path, codec = compression.transcript_source(Path(directory))
    if codec is not None:
        # An archived session is never anchored: its page came from the plain
        # journal (`source_is_plain` above), so an archive now present means
        # the source moved and the ordinary read owns the answer.
        return None
    try:
        with path.open("rb") as handle:
            st = os.fstat(handle.fileno())
            if _page_source_signature(st) != page.source_signature:
                return None
            size = st.st_size
            start = _locate_cursor_row(handle, size, page.entries[0].id, want_start=True)
            if start is None or start >= size or size - start > _TAIL_ANCHOR_MAX_SUFFIX_BYTES:
                return None
            handle.seek(start)
            suffix = handle.read(size - start)
    except OSError:
        return None
    if len(suffix) != size - start or not suffix.endswith(b"\n"):
        return None
    return TailAnchor(suffix_start=start, size=size, digest=_tail_digest(suffix))


def extend_cached_tail_page(
    directory: str | Path,
    *,
    previous: TranscriptPage,
    anchor: TailAnchor,
    inode: int,
    limit: int,
    visible_only: bool = False,
) -> tuple[TranscriptPage, TailAnchor] | None:
    """Extend a cached plain-journal tail page across an append, or ``None``.

    The returned page has exactly the rows, order, ``has_more`` and source
    witness :func:`read_transcript_page` would produce for the same tail
    request on the same file snapshot: the cached rows are still the newest
    ``len(previous.entries)`` rows BELOW the cached size once the anchored
    suffix digest matches, and only bytes past that size are decoded (and only
    as many as the page needs). ANY mismatch — different inode, a non-tail or
    non-plain source, a rewritten or rotated suffix, an append too large to be
    worth reading whole, a short read — answers ``None`` so the caller runs the
    ordinary read, which is always correct.
    """
    if (
        previous.source_is_plain is not True
        or previous.archive_generation is not None
        or inode <= 0
        or anchor.suffix_start >= anchor.size
    ):
        return None
    path, codec = compression.transcript_source(Path(directory))
    if codec is not None:
        return None
    try:
        handle = path.open("rb")
    except OSError:
        return None
    with handle:
        try:
            st = os.fstat(handle.fileno())
        except OSError:
            return None
        source = _page_source_signature(st)
        size = st.st_size
        suffix_len = anchor.size - anchor.suffix_start
        if (
            st.st_ino != inode
            or size <= anchor.size
            or size - anchor.size > _TAIL_EXTEND_MAX_APPEND_BYTES
        ):
            return None
        handle.seek(anchor.suffix_start)
        suffix = handle.read(suffix_len)
        if len(suffix) != suffix_len:
            return None
        if not suffix.endswith(b"\n") or _tail_digest(suffix) != anchor.digest:
            return None
        handle.seek(anchor.size)
        appended = handle.read(size - anchor.size)
        if len(appended) != size - anchor.size:
            return None
        try:
            end_stat = os.fstat(handle.fileno())
        except OSError:
            return None
    verified = source if _page_source_signature(end_stat) == source else None
    new_entries: list[TranscriptEntry] = []
    new_starts: list[int] = []
    position = anchor.size
    for raw in appended.split(b"\n"):
        line_start = position
        position += len(raw) + 1
        if not raw.strip():
            continue
        entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
        if entry is None:
            continue
        if visible_only and not _is_visible_page_entry(entry):
            continue
        new_entries.append(entry)
        new_starts.append(line_start)
    old = previous.entries
    old_count = len(old)
    new_count = len(new_entries)
    if new_count >= limit:
        first_new = new_count - limit
        entries = tuple(new_entries[first_new:])
        has_more = new_count > limit or old_count > 0 or previous.has_more
        new_suffix_start = new_starts[first_new]
    else:
        need = limit - new_count
        if old_count > need:
            first_old = old_count - need
            entries = old[first_old:] + tuple(new_entries)
            has_more = True
            # Re-anchor to the oldest row the new page keeps, so the suffix is
            # that row's span + this append, not every byte since the page was
            # first cached (an unbounded chain made extension slower than the
            # full read it replaces). Not found -> keep the wider verified one.
            relative = _entry_start_in_bytes(suffix, old[first_old].id)
            new_suffix_start = anchor.suffix_start + (relative or 0)
        else:
            entries = old + tuple(new_entries)
            has_more = previous.has_more
            new_suffix_start = anchor.suffix_start
    if size - new_suffix_start > _TAIL_ANCHOR_MAX_SUFFIX_BYTES:
        # Cannot keep the anchor bounded: the ordinary read re-anchors from a
        # fresh page (or leaves a monster page unanchored).
        return None
    page = TranscriptPage(
        entries=entries,
        has_more=has_more,
        source_signature=verified,
        source_is_plain=True,
        archive_generation=None,
    )
    if new_suffix_start >= anchor.size:
        # The whole new page is appended rows: the suffix is a tail of appended.
        new_digest = _tail_digest(memoryview(appended)[new_suffix_start - anchor.size :])
    else:
        new_digest = _tail_digest(
            memoryview(suffix)[new_suffix_start - anchor.suffix_start :], appended
        )
    new_anchor = TailAnchor(suffix_start=new_suffix_start, size=size, digest=new_digest)
    return page, new_anchor


@dataclass(frozen=True)
class TranscriptPage:
    """One stable-ID page read from the durable JSONL transcript.

    ``before_id`` is deliberately an entry ID rather than a byte offset. File
    compaction replaces the JSONL atomically, so offsets become lies while IDs
    remain meaningful and let callers reconcile a replacement without keeping
    an unbounded mirror in memory.

    ``has_newer`` is answered ONLY on an anchored (around) page, where the
    reader bounds both sides of the page; ``None`` on every other mode means
    the question was not asked, not that the answer is no — a ``before_id``
    page has newer rows above it by construction. A ``False`` here is a fact
    (the walk saw the file's end), never merely "the window ran out".
    """

    entries: tuple[TranscriptEntry, ...]
    has_more: bool
    reconciled: bool = False
    #: Anchored pages only: a row newer than the page's newest exists.
    has_newer: bool | None = None
    #: Internal proof for source-order annotation, not a wire DTO field. Identity
    #: comes from the descriptor that supplied these payloads and is retained
    #: only if its inode/size/mtime did not change during the read. A raced page
    #: remains a legacy read but cannot borrow authority from a newer index.
    source_signature: tuple[int, int, float] | None = field(default=None, compare=False)
    #: The descriptor can belong to a materialized archive, whose inode is not
    #: the canonical plain journal's. Keep that distinction even on a raced read.
    source_is_plain: bool | None = field(default=None, compare=False)
    #: The compressed source of the descriptor, not the cache file's identity.
    archive_generation: compression.ArchiveGeneration | None = field(default=None, compare=False)


def _page_source_signature(st: os.stat_result) -> tuple[int, int, float]:
    return (st.st_ino, st.st_size, st.st_mtime)


#: Backward read granularity, shared by the two readers below. One MiB is large
#: enough that a compaction's kept window (355-456 messages on the reference
#: runtimes) and a 100-row display page (389 KB on a real long conversation)
#: are inside the first chunk or two, and small enough that a whole-file
#: fallback on a journal with no compaction costs no more than the forward
#: parse it replaces.
_BACKWARD_CHUNK_BYTES = 1 << 20


def _iter_complete_lines_backward(
    handle: BinaryIO,
    end_of_file: int,
    *,
    chunk_bytes: int = _BACKWARD_CHUNK_BYTES,
    max_bytes: int | None = None,
) -> Iterator[tuple[int, list[bytes]]]:
    """Yield ``(chunk_start, lines)`` pairs reading backward from ``end_of_file``.

    ``lines`` are the rows whose terminating newline lies in the chunk that
    starts at ``chunk_start`` (byte offset from the start of the file), newest
    row first, and the final pair — ``chunk_start == 0`` — carries the file's
    leading fragment, which is a complete row unless the file's head is torn.
    Blank and malformed rows are the CALLER's to skip: this walker splits bytes
    only, so both readers can share one copy of the byte handling and stay
    byte-identical on boundaries.

    WHY a generator over a plain helper that parses rows: the two readers want
    the same bytes split the same way but disagree about what a row means (the
    display page skips a cursor row, the replay suffix tracks compaction
    boundaries) and about when to stop. Sharing the split keeps the one trap in
    one place; sharing the loop would fuse two different stop conditions.

    THE TRAP, and it is the same one twice: the bytes of a row larger than a
    chunk must cost ONE pass, never one copy per chunk. So the fragments of a row
    whose head is still unread are carried in a LIST and joined exactly once — in
    the chunk that turns out to hold the row's terminating newline (``chunk[:b]``
    is the head, the carried fragments are the contiguous tail behind it).

    Both halves of that were wrong at first, in this function and in the suffix
    reader it was extracted from: the first version re-SPLIT the carried tail on
    every step (quadratic in the row's size), and the fix for that still
    re-COPIED it on every step via ``pending = chunk + pending`` — measured by
    review on a single row at EOF, 32 MiB 0.036 s -> 64 MiB 0.289 s -> 128 MiB
    1.654 s against a 0.024 s single-read floor, i.e. the quadratic survived as
    an extra copy per chunk and the page path was 2.6x SLOWER than the forward
    reader it replaces once a row reached tens of MB. Accumulating the fragments
    and joining once restores the O(R) this docstring claims: one pass over the
    row's bytes, however many chunks it spans.
    """
    position = end_of_file
    # A bounded consumer must not read a giant unterminated row to BOF merely
    # to learn it exceeded its budget. Never yield the partial leading row at
    # this floor: only BOF proves that fragment is a complete journal row.
    floor = max(0, end_of_file - max_bytes) if max_bytes is not None else 0
    # Fragments of one row, in READ order (newest first), each piece contiguous
    # with the next. Never joined until the boundary that ends the row arrives.
    carried: list[bytes] = []
    while True:
        if position <= floor:
            return
        chunk_start = max(floor, position - chunk_bytes)
        handle.seek(chunk_start)
        chunk = handle.read(position - chunk_start)
        position = chunk_start
        if position > 0:
            boundary = chunk.find(b"\n")
            if boundary < 0:
                # No row ends in this chunk: all of it is row tail, and it is
                # contiguous with what is already carried. Keep it WITHOUT
                # copying the fragments held so far.
                carried.append(chunk)
                continue
            # Everything before the first newline is the tail of a row whose
            # head is still unread; keep it for the next chunk. Everything
            # after it are complete rows, except the last one, which continues
            # into the carried fragments (a newline is one byte and cannot
            # straddle a boundary, so searching this chunk alone is exact).
            complete = chunk[boundary + 1 :].split(b"\n")
            if carried:
                complete[-1] += b"".join(reversed(carried))
            carried = [chunk[:boundary]]
        else:
            complete = chunk.split(b"\n")
            if carried:
                complete[-1] += b"".join(reversed(carried))
            carried = []
        complete.reverse()
        yield position, complete
        if position == 0:
            return


#: Forward read granularity for the anchored page's newer half. Unlike the
#: backward walker's chunk (tuned for whole-file fallbacks and page windows),
#: this half reads a bounded number of rows forward from a known offset, so a
#: chunk is the most it can ever over-read: the walker stops the moment its
#: caller stops consuming.
_FORWARD_CHUNK_BYTES = 1 << 20


def _iter_complete_lines_forward(
    handle: BinaryIO,
    start: int,
    *,
    end_of_file: int,
    chunk_bytes: int = _FORWARD_CHUNK_BYTES,
) -> Iterator[bytes]:
    """Yield the journal's lines forward from ``start``, oldest first.

    The other half of the anchored read (see :func:`_read_around_page`), and
    deliberately the only forward walk inside the file. Lines are yielded as raw
    bytes and blank/malformed rows are the CALLER's to skip, exactly as in
    :func:`_iter_complete_lines_backward` — one splitter, two directions, so
    the two halves of a page cannot disagree about where a row begins.

    ``end_of_file`` is a hard bound, taken from the same stat as the rest of the
    read, so a row appended while the page is being assembled is not half-seen;
    hitting the recorded end is the ordinary exit, not an error.

    The file's UNTERMINATED final line is yielded once the bound is reached, and
    the caller's parse decides whether it is a row: the backward walker treats
    the file's opening fragment as a complete row unless the HEAD is torn, and
    this is the same judgement at the other end — a fragment cut by a crash
    mid-append no longer parses and is dropped, while one that parses differs
    from any other row only in its missing newline. Rows larger than a chunk are
    handled with the backward walker's discipline: fragments accumulate in a
    list and are joined exactly once, so a row costs one pass per chunk read,
    never one copy per chunk.
    """
    handle.seek(start)
    position = start
    fragments: list[bytes] = []
    unfinished = False
    while position < end_of_file:
        chunk = handle.read(min(chunk_bytes, end_of_file - position))
        if not chunk:
            break
        position += len(chunk)
        rest = chunk
        if unfinished:
            boundary = chunk.find(b"\n")
            if boundary < 0:
                fragments.append(chunk)
                continue
            fragments.append(chunk[:boundary])
            yield b"".join(fragments)
            fragments = []
            unfinished = False
            rest = chunk[boundary + 1 :]
        pieces = rest.split(b"\n")
        tail = pieces.pop()
        for piece in pieces:
            yield piece
        fragments = [tail]
        unfinished = True
    if unfinished:
        final = b"".join(fragments)
        if final:
            yield final


def validate_page_request(
    before_id: str | None,
    through_id: str | None,
    around_id: str | None,
    before: int | None,
    after: int | None,
    limit: int,
) -> None:
    """The page read's preconditions, shared by the sync reader and the façade.

    One validator rather than one per entry point, because these two are a
    CONTRACT rather than input hygiene: whichever door a caller uses, the same
    request has to fail the same way. It is not theoretical housekeeping — the
    desktop route distinguishes the third precondition by TYPE (``history``
    catches ``FileNotFoundError`` and reconciles, while both-cursors is a
    programming error its tests pin), so a second copy of this check that drifted
    by one clause would change what a client observes.

    The anchored mode's clauses sit beside the cursor pair's for the same
    reason: an anchor named together with a cursor, or a ``before``/``after``
    with no anchor to count from, describes no window this reader could honour,
    and answering it with some OTHER window is exactly the silent substitution
    the cursor rules exist to prevent. The upper bounds are the wire's
    (``≤ 500`` per side, declared by the route's query parameters); this
    validator keeps only the part a caller cannot spell around — the sign.
    """
    if sum(one is not None for one in (before_id, through_id, around_id)) > 1:
        raise ValueError("choose at most one of before_id, through_id or around_id")
    if (before is not None or after is not None) and around_id is None:
        raise ValueError("before and after are only meaningful with around_id")
    if before is not None and before < 0:
        raise ValueError("before must not be negative")
    if after is not None and after < 0:
        raise ValueError("after must not be negative")
    if limit < 1:
        raise ValueError("limit must be at least 1")


#: How far back from EOF the page reader searches for a requested cursor in RAW
#: BYTES before it gives up on the windowed search and scans the whole file.
#: The window is a COST bound, not a correctness one, and the trade it makes is
#: between two measured shapes: a cursor inside it costs what it reads (~7 ms
#: for this window on a 262 MB journal), a cursor outside costs one whole-file
#: byte pass either way (~115 ms). 16 MiB is ~2,800 rows of a large journal —
#: measured read-only on the largest in the operator's store (251 MiB): 2,870
#: newline-terminated rows in its last 16 MiB, ~179 rows/MiB — i.e. the first
#: ~28 pages of desktop scroll-back, which is the run of pagination a reader
#: actually performs; past it the pass is flat in depth, so a larger window only
#: buys a little and lengthens the miss path it precedes.
_PAGE_LOCATE_WINDOW_BYTES = 16 << 20


def _cursor_needle(cursor_id: str) -> bytes:
    """The byte sequence a row carrying ``cursor_id`` OPENS with.

    ``TranscriptEntry.to_json`` writes the id first with compact separators, so
    every row this format produces starts ``{"id":"<id>"``. A payload can also
    contain an unescaped ``{"id":…}`` — nested objects in a checkpoint's state
    are real, and one was measured echoing a cursor — which is why a hit is only
    ever a CANDIDATE: :func:`_verified_row_end` re-reads the row and checks the
    parsed id before the locator believes it.
    """
    return b'{"id":"' + cursor_id.encode("utf-8") + b'"'


def _byte_before(handle: BinaryIO, offset: int) -> bytes:
    """The single byte at ``offset - 1``, or ``b""`` at the file's start.

    Its own seek because both locators scan by reading windows and are done with
    the window by the time a candidate is checked; one extra read per CANDIDATE
    (not per row) is what keeping them loop-free costs.
    """
    if offset <= 0:
        return b""
    handle.seek(offset - 1)
    return handle.read(1)


def _verified_row_end(handle: BinaryIO, start: int, cursor_id: str) -> int | None:
    """The offset just past the row at ``start``, if that row is the cursor's.

    ``None`` means ``start`` is not a row carrying ``cursor_id`` — either the
    candidate was an echo inside a payload's nested object, or the bytes there
    are torn. Returning the END offset rather than the start is what lets the
    caller hand it straight to :func:`_iter_complete_lines_backward` as its
    ``end_of_file``: the walk then yields exactly the cursor's row first and
    continues into the older rows, which is the same sequence it produced after
    passing the newer ones.
    """
    handle.seek(start)
    raw = handle.readline()
    entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
    if entry is None or entry.id != cursor_id:
        return None
    return start + len(raw)


def _locate_cursor_row_in_bytes(
    handle: BinaryIO,
    end_of_file: int,
    cursor_id: str,
    window: int | None,
    *,
    want_start: bool = False,
) -> int | None:
    """The newest cursor row whose start lies within ``window`` bytes of EOF.

    Reading BACKWARD is what keeps the documented "an id that appears more than
    once resolves to the newest occurrence" rule, and it is the reason this is
    the only locator: the first candidate found scanning from the end IS the
    newest, whereas a scan from the head finds the OLDEST and would leave the
    same cursor resolving differently depending on which one answered it. The
    newest occurrence may sit anywhere above the cursor, so this is also the only
    direction in which "stop early" is an exact optimisation — hence one
    function, run twice, rather than two locators with two rules.

    NO PER-ROW WORK: candidates are found with ``rfind`` over raw bytes, and a
    row is read only where a candidate actually starts a line. That is what makes
    the deep page bounded rather than proportional to the rows above it — the
    whole-journal case is one byte pass (~80-200 ms on the operator's 262 MB
    journal) instead of the ~4 s of JSON-decoding-plus-pydantic the walk paid for
    the same 21 000 skipped rows (measured: 3.4-4.5 s before, and the same walk
    with the cursor located in bytes is 3.9 ms when the cursor is inside the
    window and one pass otherwise).

    Windows overlap by the needle's length so an occurrence straddling a boundary
    is still seen; it is seen twice at worst, and verification is idempotent.
    """
    low = 0 if window is None else max(0, end_of_file - window)
    position = end_of_file
    overlap = len(_cursor_needle(cursor_id)) - 1
    needle = _cursor_needle(cursor_id)
    while position > low:
        start = max(low, position - _BACKWARD_CHUNK_BYTES)
        read_start = max(low, start - overlap)
        handle.seek(read_start)
        buf = handle.read(position - read_start)
        index = buf.rfind(needle)
        while index != -1:
            hit = read_start + index
            # A LINE START is the cheap necessary condition, and it rejects the
            # payload echoes that make this a search rather than a lookup:
            # nested ``{"id": …}`` objects (checkpoint state carries them) sit
            # after a comma or a bracket, never at the start of a row. The parse
            # below is the sufficient one.
            if _byte_before(handle, hit) in (b"", b"\n"):
                row_end = _verified_row_end(handle, hit, cursor_id)
                if row_end is not None:
                    return hit if want_start else row_end
            index = buf.rfind(needle, 0, index)
        position = start
    return None


def _locate_cursor_row(
    handle: BinaryIO, end_of_file: int, cursor_id: str, *, want_start: bool = False
) -> int | None:
    """Where the NEWEST row carrying ``cursor_id`` ends, or ``None``.

    The windowed search first, because the pages a reader actually waits on —
    the open's own tail follow-ups and the first scrolls back, ~1,400 rows of a
    large journal at ``_PAGE_LOCATE_WINDOW_BYTES`` — have their cursor inside it
    and are answered without reading the rest of the file. The unbounded pass
    then covers a genuinely deep cursor, so the cost of ANY page is bounded by
    one byte pass over the journal rather than by how far back the reader has
    scrolled. (The index that would make it O(page) is deliberately not built:
    it would have to be invalidated whenever ``compact_file`` replaces the file
    and when another process appends, which is the invalidation surface
    ``page_cache`` needs a file IDENTITY for — see :class:`TranscriptPage`.)

    ``None`` is not "the cursor does not exist": it means no row carrying it
    could be located in bytes, and the caller then walks from EOF exactly as it
    always did — the only path that can answer whether the cursor exists at all.
    """
    located = _locate_cursor_row_in_bytes(
        handle, end_of_file, cursor_id, _PAGE_LOCATE_WINDOW_BYTES, want_start=want_start
    )
    if located is not None:
        return located
    return _locate_cursor_row_in_bytes(handle, end_of_file, cursor_id, None, want_start=want_start)


def _locate_row_in_bytes(handle: BinaryIO, end_of_file: int, raw: bytes) -> int | None:
    """The offset just past the NEWEST row whose bytes are exactly ``raw``.

    The byte needle that names cursors assumes a row OPENS with its id; a row
    whose layout does not is exactly the case the walk exists to serve, and once
    the walk has found such a row this puts the forward half of an anchored page
    back on the same footing: search the row's own bytes, newest first, and
    return the offset just past its terminating newline — or past its bytes at
    EOF, for an unterminated final row.

    The checks are the cursor search's, one step stricter because the needle is
    a whole row rather than a prefix: a candidate counts only when it starts a
    line AND the byte after it ends one (or ends the file). Together they reject
    both a longer row that merely CONTAINS these bytes and an echo inside a
    payload's nested object, without parsing a single row. Reading newest-first
    keeps the duplicate rule the cursors state: an id that appears more than
    once resolves to its newest occurrence.
    """
    if not raw:
        return None
    overlap = len(raw) - 1
    position = end_of_file
    while position > 0:
        start = max(0, position - _BACKWARD_CHUNK_BYTES)
        read_start = max(0, start - overlap)
        handle.seek(read_start)
        buf = handle.read(position - read_start)
        index = buf.rfind(raw)
        while index != -1:
            hit = read_start + index
            after = hit + len(raw)
            if _byte_before(handle, hit) in (b"", b"\n"):
                if after == end_of_file:
                    return after
                if after < end_of_file:
                    handle.seek(after)
                    if handle.read(1) == b"\n":
                        return after + 1
            index = buf.rfind(raw, 0, index)
        position = start
    return None


@contextmanager
def _verify_page_source(
    handle: BinaryIO, expected_source: tuple[int, int, int, int, int] | None
) -> Iterator[None]:
    if expected_source is None:
        yield
        return
    from local_operator.session.tail_anchor import source_stamp

    # A path stat cannot prove that the descriptor behind a page (including
    # a cursor miss) saw the generation that licensed prunes and ranges.
    def check() -> None:
        if source_stamp(os.fstat(handle.fileno())) != expected_source:
            raise OSError("journal source changed while reading page")

    check()
    try:
        yield
    finally:
        check()


def _transcript_page_entry(raw: bytes, *, strict: bool) -> TranscriptEntry | None:
    if not strict:
        return TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
    entry = TranscriptEntry.from_json(raw.decode("utf-8"), warn_malformed=False)
    if entry is None:
        raise OSError("journal page contains a malformed row")
    return entry


#: Maximum line length the cursor-offset hint verifier will read before
#: declining to the full byte-search locator. Matches `_CUSTOM_NEEDLE_LOOKBACK_BYTES`.
_MAX_CURSOR_HINT_LINE_BYTES = 4 << 20


def _verify_cursor_offset_hint(
    handle: BinaryIO,
    end_of_file: int,
    cursor_id: str,
    offset_hint: int | None,
) -> int | None:
    """Verify a caller-supplied ``byte_start`` hint for ``cursor_id`` in O(1).

    Returns the row's END byte offset (just past its terminating newline,
    matching :func:`_locate_cursor_row`) iff ``offset_hint`` sits on a line
    boundary and the row at that offset parses to ``entry.id == cursor_id``.
    Any mismatch, stale offset, or oversized line returns ``None`` so the
    caller silently falls back to :func:`_locate_cursor_row`.
    """
    if (
        offset_hint is None
        or type(offset_hint) is not int
        or offset_hint < 0
        or offset_hint >= end_of_file
    ):
        return None
    try:
        if offset_hint > 0:
            handle.seek(offset_hint - 1)
            if handle.read(1) != b"\n":
                return None
        else:
            handle.seek(0)
        raw = handle.readline(_MAX_CURSOR_HINT_LINE_BYTES + 1)
        if not raw or len(raw) > _MAX_CURSOR_HINT_LINE_BYTES or not raw.endswith(b"\n"):
            return None
        line_end = offset_hint + len(raw)
        if line_end > end_of_file:
            return None
        entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
        if entry is None or entry.id != cursor_id:
            return None
        return line_end
    except OSError:
        return None


def _is_visible_page_entry(entry: TranscriptEntry) -> bool:
    # The wire filter needs only this envelope, not a second serialize/decode
    # pass. A hidden ID can still locate a cursor; it just does not fill a slot.
    return is_visible_transcript_row({"type": entry.type, "payload": entry.payload})


def _read_around_page(
    path: Path,
    around_id: str,
    *,
    before: int | None,
    after: int | None,
    limit: int,
    cursor_offset_hint: int | None = None,
    anchor_end: int | None = None,
    expected_source: tuple[int, int, int, int, int] | None = None,
    archive_proof: compression.ArchiveReadProof | None = None,
    source_is_plain: bool | None = None,
    visible_only: bool = False,
    require_located_anchor: bool = False,
) -> TranscriptPage:
    """The anchored page behind ``read_transcript_page(around_id=...)``.

    THE WINDOW. Up to ``before`` rows older than the anchor, the anchor row
    itself, up to ``after`` rows newer — oldest first — with ``has_more`` and
    ``has_newer`` each answered from one lookahead row beyond the window, so a
    ``False`` means the walk saw the file's own edge and a ``True`` means one
    more row provably exists. An unset count defaults to a window centred on the
    anchor and at most ``limit`` rows wide: ``limit`` is the page size
    everywhere else on this surface, so an around read without explicit counts
    returns a page of the same size rather than one twice as tall.

    THE TWO HALVES, and why they are two. The older half is the SAME backward
    walk the cursors use, handed the anchor's END offset — the locator yields
    END offsets, so its first row is the anchor and the walk then continues into
    exactly the older rows. The newer half is the module's only forward walk,
    started at the same offset, which is what keeps an anchored page from paying
    for the rows between the anchor and EOF.

    ANCHOR RESOLUTION mirrors the cursor rules: the byte locator first; on a
    miss, the backward walk from EOF — the only pass that can answer whether the
    row exists at all, and the one that collects the older rows anyway, so a
    miss costs one walk and nothing else. A row the needle could not name (a
    layout that does not open with the id) is still served: its own bytes are
    then located individually so the forward half reads from its position. A row
    no pass can vouch for returns the empty reconciled page, exactly as a
    missing ``through_id`` does — and so does a file that moved under the read,
    where serving half a window would be an answer about a file that no longer
    exists at either end. A duplicate id resolves to the newest occurrence,
    like the cursors: this is the one answer that cannot send a caller paging
    into rows they have already seen.
    """
    with path.open("rb") as handle:
        return _read_around_page_from_handle(
            handle,
            around_id,
            before=before,
            after=after,
            limit=limit,
            cursor_offset_hint=cursor_offset_hint,
            anchor_end=anchor_end,
            expected_source=expected_source,
            archive_proof=archive_proof,
            source_is_plain=source_is_plain,
            visible_only=visible_only,
            require_located_anchor=require_located_anchor,
        )


def _read_around_page_from_handle(
    handle: BinaryIO,
    around_id: str,
    *,
    before: int | None,
    after: int | None,
    limit: int,
    cursor_offset_hint: int | None = None,
    anchor_end: int | None = None,
    expected_source: tuple[int, int, int, int, int] | None = None,
    archive_proof: compression.ArchiveReadProof | None = None,
    source_is_plain: bool | None = None,
    visible_only: bool = False,
    require_located_anchor: bool = False,
) -> TranscriptPage:
    if before is None:
        before = limit // 2
    if after is None:
        after = max(0, limit - before - 1)
    strict = expected_source is not None
    with _verify_page_source(handle, expected_source):
        source = _page_source_signature(os.fstat(handle.fileno()))
        handle.seek(0, os.SEEK_END)
        end_of_file = handle.tell()
        # An exact-source range has already supplied the row end. A caller's
        # hint is only a byte start and must be verified on this open handle.
        located_end = anchor_end
        if located_end is None:
            located_end = _verify_cursor_offset_hint(
                handle, end_of_file, around_id, cursor_offset_hint
            )
        if located_end is None:
            located_end = _locate_cursor_row(handle, end_of_file, around_id)
            if located_end is None and require_located_anchor:
                # A SPECULATIVE anchor (a cursor candidate alternative): the
                # byte locator is the cheap proof of existence, and the decoding
                # walk from EOF is linear in the whole journal. Returning the
                # miss shape here keeps a wrong candidate bounded to one byte
                # scan instead of decoding every row; callers that need the walk
                # fallback leave the flag off.
                return TranscriptPage((), False, True)
        anchor: TranscriptEntry | None = None
        anchor_bytes: bytes | None = None
        older: list[TranscriptEntry] = []
        has_older = False
        walk_end = end_of_file if located_end is None else located_end
        for _chunk_start, lines in _iter_complete_lines_backward(handle, walk_end):
            for raw in lines:
                if not raw.strip():
                    continue
                entry = _transcript_page_entry(raw, strict=strict)
                if entry is None:
                    continue
                if anchor is None:
                    if located_end is not None:
                        # Located path: the walk starts exactly at the anchor's
                        # row, so anything else first means the file moved under
                        # the read — the miss shape, not a page.
                        if entry.id != around_id:
                            return TranscriptPage((), False, True)
                        anchor = entry
                        continue
                    if entry.id != around_id:
                        continue
                    anchor = entry
                    anchor_bytes = raw
                    continue
                if visible_only and not _is_visible_page_entry(entry):
                    continue
                older.append(entry)
                if len(older) > before:
                    has_older = True
                    break
            if has_older:
                break
        if anchor is None:
            return TranscriptPage((), False, True)
        if located_end is None:
            # The walk found rows the needle could not name (a layout that does
            # not open with the id). The forward half needs the anchor's END
            # OFFSET, so its exact bytes are located once; bytes that cannot
            # place the row they were read from mean the file moved mid-read.
            located_end = _locate_row_in_bytes(handle, end_of_file, anchor_bytes or b"")
            if located_end is None:
                return TranscriptPage((), False, True)
        newer: list[TranscriptEntry] = []
        has_newer = False
        forward = (
            _iter_complete_lines_forward(handle, located_end, end_of_file=end_of_file)
            if after or not strict or visible_only
            else ()
        )
        for raw in forward:
            if not raw.strip():
                continue
            entry = _transcript_page_entry(raw, strict=strict)
            if entry is None or (visible_only and not _is_visible_page_entry(entry)):
                continue
            newer.append(entry)
            if len(newer) > after:
                has_newer = True
                break
        if strict and not after and not visible_only:
            has_newer = located_end < end_of_file
        # Resolve a hidden anchor as usual, but spend neither half's visible
        # row budget on it (or on any of its hidden neighbours).
        visible_anchor = () if visible_only and not _is_visible_page_entry(anchor) else (anchor,)
        page = tuple(reversed(older[:before])) + visible_anchor + tuple(newer[:after])
        end_stat = os.fstat(handle.fileno())
        verified = source if _page_source_signature(end_stat) == source else None
        return TranscriptPage(
            page,
            has_older,
            False,
            has_newer,
            source_signature=verified,
            source_is_plain=source_is_plain,
            archive_generation=(
                archive_proof.for_descriptor(end_stat) if verified and archive_proof else None
            ),
        )


def _resolved_transcript_path(
    directory: str | Path,
    *,
    read_only: bool = False,
    archive_proof: list[compression.ArchiveReadProof] | None = None,
) -> Path | None:
    """The path a READER may open for ``directory``, or ``None`` when there is none.

    THE read-side resolver for this module: a plain transcript is returned
    unchanged; an archive is decompressed into the bounded cache (or restored in
    place when free space is tight) and that path is returned. Callers keep their
    byte arithmetic — offsets, backward walks, seeks — untouched, because the
    materialised copy is byte-identical to the journal the archive was made from.
    ``None`` means the session has neither form, which every caller already maps
    to its own "empty history" answer.

    ``read_only`` is ``transcript_for_read``'s: no in-place restore, the cache
    copy or the typed error (see there).
    """
    return compression.transcript_for_read(
        Path(directory), read_only=read_only, archive_proof=archive_proof
    )


def read_transcript_page(
    directory: str | Path,
    *,
    before_id: str | None = None,
    through_id: str | None = None,
    around_id: str | None = None,
    before: int | None = None,
    after: int | None = None,
    limit: int = 100,
    cursor_offset_hint: int | None = None,
    read_only: bool = False,
    visible_only: bool = False,
    require_located_anchor: bool = False,
) -> TranscriptPage:
    """Read a tail page, or the page immediately before ``before_id``.

    The read runs BACKWARD from EOF in chunks, one
    :func:`_iter_complete_lines_backward` pair at a time, so its cost is the page
    plus whatever it takes to reach the requested cursor. It used to scan forward
    from byte 0 and JSON-decode every row: on a real 243 MB conversation the
    desktop open path spent 1.7 s and read the whole file to produce the same
    100 rows this returns in milliseconds, and every ``loadOlder`` page re-paid
    the scan from byte 0. The cursor stays an ID rather than a byte offset
    because ``compact_file`` replaces the file atomically and old offsets become
    lies, so the read stays stateless — only its direction changed.

    WHICH PAGES THAT MAKES CHEAP, stated so this cannot read as a promise the
    code does not keep. The tail page — no cursor, which is what an open asks
    for — costs the chunk that carries it. An early ``before_id`` page costs the
    chunk between its cursor and EOF. A DEEP one used to cost the whole journal
    read backward: locating an id without an index meant walking to it, and the
    walk starts at the end (measured on the operator's 262 MB journal: 8 ms at
    98% depth, but 3.3-4.5 s at 2-75%, whether each row was parsed or only
    scanned).

    THE CURSOR IS NOW LOCATED BY BYTES, then the same walk runs from there (see
    :func:`_locate_cursor_row`). That is what makes a deep page bounded: the
    locator does no per-row work, and the walk it hands off to traverses one
    chunk plus the page instead of everything above the cursor. Cost becomes
    min(bytes from EOF to the cursor, one byte pass over the file) + the page,
    where both terms are C-level ``rfind`` over chunks rather than one
    JSON-decode into a pydantic model per row skipped — so the cost stops being
    proportional to the cursor's DEPTH, which is the property the deep case
    lacked. Measured on the operator's 262 MB journal, best of 5 (this host runs
    many agents at once, so absolute ms move ±40% and the ratios are the signal):
    98% depth 1.5-6 ms — unchanged, the tail pages were always cheap — and
    115-260 ms at 2%, 25%, 50% and 75%, against 1 762 ms at 2%, 1 451 ms at 25%,
    1 211 ms at 50% and 1 146 ms at 75% before. The residual is one byte pass over
    the file (~115 ms standalone on this box, and the same ~115 ms whether the
    cursor is 2% or 75% of the way in), so the reader's cost is now flat in the
    cursor's depth rather than linear in it.

    NO INDEX IS BUILT, deliberately, and the reason is the one the cursor's own
    type already carries: ``compact_file`` REPLACES the file, so a persisted
    id->offset map is a cache with an invalidation surface, one that a second
    process appending to the journal invalidates too — this reader is stateless
    on purpose (see the class docstring above), and the field it would be
    derived from is the whole file.

    The locator can only ever make this reader FASTER, never wrong, which is why
    it is allowed to be an optimisation at all. A hit is accepted only when the
    byte before it ends a line and the row parses with that exact id, so a
    payload that happens to echo an id (nested ``{"id": …}`` objects are real —
    checkpoint states carry them) is rejected and the search continues. If no row
    can be located — an id written by a build whose row layout this needle does
    not match, say — the walk falls back to today's full backward walk from EOF
    and the answer is the one it always was; the locator is never asked to decide
    whether the cursor exists.

    Contract, unchanged from the forward implementation: ``before_id`` is
    EXCLUDED and the page is the one immediately before it; ``through_id`` is
    INCLUDED and is the page's newest row, and rows appended after it are
    skipped because they are newer than the frontend state this page is paired
    with. Neither id means the tail page, and ``has_more`` reports that a
    ``limit + 1``-th row exists. Malformed rows are skipped independently,
    matching normal replay. If a requested ID vanished during replacement, a
    ``before_id`` returns the current tail with ``reconciled=True`` so a reader
    can dedupe by stable ID instead of getting stuck on a stale cursor, while a
    missing ``through_id`` returns an empty reconciled page: a replaced file
    cannot satisfy that snapshot, and serving a newer tail under an older state
    cursor would silently fold unseen rows into the paired watermark.

    ``around_id`` is the third mode (design §D4): ONE anchored page — up to
    ``before`` rows older than the anchor, the anchor row, up to ``after`` rows
    newer, oldest→newest — with ``has_more`` and ``has_newer`` answering "rows
    exist beyond this edge" from a one-row lookahead each, so a ``False`` is a
    fact rather than a bound. The anchor is located by the same byte search as
    the cursors, the older half is the same backward walk from the anchor's END
    offset, and the newer half is the module's only forward walk from that same
    offset — an anchored page costs the locator plus the two bounded halves,
    never the rows between the anchor and EOF. ``before``/``after`` unset mean a
    window centred on the anchor and at most ``limit`` rows wide; the anchor's
    own walk means an anchor that exists only under a row layout the needle
    cannot name is still served (see :func:`_read_around_page`).

    ``cursor_offset_hint`` is an optional byte start for the requested cursor.
    It only skips the byte search when the row verifies on the open handle.
    ``read_only`` allows a cached copy of a compressed journal but never
    restores that journal in place just to serve a page. ``visible_only``
    selects a display page without spending slots or lookahead on rows already
    hidden by the wire; raw IDs still locate bounds and replay is unchanged.

    TWO DELIBERATE, NAMED DIFFERENCES from the forward reader, both about inputs
    that are already anomalous:

    - A cursor id that appears MORE THAN ONCE resolves to the NEWEST occurrence,
      not the oldest. Entry ids are ``uuid4().hex`` on the append path, so a
      repeat means a corrupted or concatenated journal; the forward reader
      stopped at whichever occurrence it met first — the oldest — and
      reproducing that answer would mean walking to the file's start whenever an
      id repeats, discarding the whole optimisation for the corrupt case that is
      the only way to reach it. Row order is unaffected and the cursor row is
      still never in the page, so nothing can loop on a duplicate.
    - Rows are decoded with ``errors="replace"``, like
      :func:`read_replay_suffix` already did. A byte-corrupt line is now dropped
      as malformed instead of raising ``UnicodeDecodeError`` out of a display
      read (a 500 on the desktop open). Robustness, not an accidental change:
      the two readers of the same file no longer disagree about a damaged row.
    """
    validate_page_request(before_id, through_id, around_id, before, after, limit)
    archive_proof: list[compression.ArchiveReadProof] = []
    opened = compression.open_seekable_transcript(
        directory, read_only=read_only, archive_proof=archive_proof
    )
    if opened is None:
        # Same answer the plain-only reader gave for an absent file: the
        # callers distinguish "no journal" with FileNotFoundError, and a
        # compressed journal is NOT absent.
        raise FileNotFoundError(Path(directory) / TRANSCRIPT_FILENAME)
    handle, _logical_size, source_is_plain = opened
    with handle:
        page = _read_transcript_page_from_handle(
            handle,
            before_id=before_id,
            through_id=through_id,
            around_id=around_id,
            before=before,
            after=after,
            limit=limit,
            cursor_offset_hint=cursor_offset_hint,
            archive_proof=archive_proof[0] if archive_proof else None,
            source_is_plain=source_is_plain,
            visible_only=visible_only,
            require_located_anchor=require_located_anchor,
        )
    if before_id is not None and page.reconciled:
        # Legacy fallback asks for the current tail, which can now belong to a
        # different source generation. Resolve it again and keep its receipt.
        return replace(
            read_transcript_page(
                directory, limit=limit, read_only=read_only, visible_only=visible_only
            ),
            reconciled=True,
        )
    return page


def _read_resolved_transcript_page(
    path: Path,
    *,
    before_id: str | None = None,
    through_id: str | None = None,
    around_id: str | None = None,
    before: int | None = None,
    after: int | None = None,
    limit: int,
    cursor_offset_hint: int | None = None,
    anchor_end: int | None = None,
    expected_source: tuple[int, int, int, int, int] | None = None,
    archive_proof: compression.ArchiveReadProof | None = None,
    source_is_plain: bool | None = None,
    visible_only: bool = False,
) -> TranscriptPage:
    """Read one resolved path; an expected source also requires strict parsing."""
    with path.open("rb") as handle:
        return _read_transcript_page_from_handle(
            handle,
            before_id=before_id,
            through_id=through_id,
            around_id=around_id,
            before=before,
            after=after,
            limit=limit,
            cursor_offset_hint=cursor_offset_hint,
            anchor_end=anchor_end,
            expected_source=expected_source,
            archive_proof=archive_proof,
            source_is_plain=source_is_plain,
            visible_only=visible_only,
        )


def _read_transcript_page_from_handle(
    handle: BinaryIO,
    *,
    before_id: str | None = None,
    through_id: str | None = None,
    around_id: str | None = None,
    before: int | None = None,
    after: int | None = None,
    limit: int,
    cursor_offset_hint: int | None = None,
    anchor_end: int | None = None,
    expected_source: tuple[int, int, int, int, int] | None = None,
    archive_proof: compression.ArchiveReadProof | None = None,
    source_is_plain: bool | None = None,
    visible_only: bool = False,
    require_located_anchor: bool = False,
) -> TranscriptPage:
    """Read one page from an open seekable handle (plain, seekable .zst, or cache)."""
    if around_id is not None:
        return _read_around_page_from_handle(
            handle,
            around_id,
            before=before,
            after=after,
            limit=limit,
            cursor_offset_hint=cursor_offset_hint,
            anchor_end=anchor_end,
            expected_source=expected_source,
            archive_proof=archive_proof,
            source_is_plain=source_is_plain,
            visible_only=visible_only,
            require_located_anchor=require_located_anchor,
        )
    # Newest-first, holding at most ``limit + 1`` rows: the extra row is the
    # forward reader's lookahead, kept here only so ``has_more`` can be answered
    # without reading further back, and dropped when the page is assembled.
    retained: list[TranscriptEntry] = []
    found = before_id is None and through_id is None
    # Rows above a cursor are NEWER than the page's window and must be
    # discarded until the cursor is reached. ``through_id`` is inclusive, so its
    # row is kept the moment it matches; ``before_id`` is exclusive, so its row
    # only ends the skip.
    skipping = before_id is not None or through_id is not None
    strict = expected_source is not None
    with _verify_page_source(handle, expected_source):
        source = _page_source_signature(os.fstat(handle.fileno()))
        handle.seek(0, os.SEEK_END)
        end_of_file = handle.tell()
        cursor_id = through_id if through_id is not None else before_id
        if cursor_id is not None:
            # Verify any index-supplied byte_start hint in O(1) first; on ANY
            # mismatch silently fall back to the stateless byte-search locator.
            located = _verify_cursor_offset_hint(handle, end_of_file, cursor_id, cursor_offset_hint)
            if located is None:
                located = _locate_cursor_row(handle, end_of_file, cursor_id)
            if located is not None:
                end_of_file = located
        for _chunk_start, lines in _iter_complete_lines_backward(handle, end_of_file):
            for raw in lines:
                if not raw.strip():
                    continue
                entry = _transcript_page_entry(raw, strict=strict)
                if entry is None:
                    continue
                if entry.id == before_id:
                    found = True
                    skipping = False
                    continue
                if skipping:
                    if entry.id != through_id:
                        continue
                    found = True
                    skipping = False
                if visible_only and not _is_visible_page_entry(entry):
                    continue
                retained.append(entry)
                if len(retained) > limit:
                    break
            if len(retained) > limit:
                break
        end_stat = os.fstat(handle.fileno())
        verified = source if _page_source_signature(end_stat) == source else None
        archive_generation = (
            archive_proof.for_descriptor(end_stat) if verified and archive_proof else None
        )
    if not found:
        return TranscriptPage((), False, True)
    rows = tuple(reversed(retained[:limit]))
    return TranscriptPage(
        entries=rows,
        has_more=len(retained) > limit,
        source_signature=verified,
        source_is_plain=source_is_plain,
        archive_generation=archive_generation,
    )


#: How far back from a needle hit the reader will look for that row's opening
#: newline. Bounded by the writer's own batching — the largest row measured on
#: the real store is a 0.9 MB checkpoint — so 4 MiB is an order of magnitude of
#: headroom, and a candidate whose start is further back is reported UNVERIFIABLE
#: rather than absent. The safe direction: the caller falls back to the walk.
_CUSTOM_NEEDLE_LOOKBACK_BYTES = 4 << 20

#: Chunk the needle scan reads at a time, shared with the line walker so the two
#: readers of one file pay the same syscall shape.
_CUSTOM_NEEDLE_CHUNK_BYTES = _BACKWARD_CHUNK_BYTES


def find_row_for_custom_type(
    directory: str | Path, custom_type: str, *, read_only: bool = False
) -> tuple[int, TranscriptEntry] | None:
    """The newest CUSTOM row of ``custom_type``, found by BYTES, with its offset.

    Returns ``(offset, entry)`` for the row's first byte, or ``None``. This is the
    fast path :func:`read_latest_custom_entry` and the durable fold's roster
    fallback both use, and it is a SCAN, not a parse: it walks the file's chunks
    backward looking for the bytes every row of this type carries, and JSON-decodes
    only the candidate rows it finds. Measured on the real store's 118 MB journal:
    66 ms to scan the whole file, against 457 ms for the parse walk's answer.

    THE NEEDLE IS EXACT FOR THIS FORMAT, which is what makes that safe rather than
    optimistic: ``TranscriptEntry.to_json`` has serialized with compact separators
    since the format was introduced (5cf2814a4f), so a row of this type contains
    ``"custom_type":"<type>"`` verbatim — the same assumption
    :func:`_cursor_needle` already makes for row ids. A type whose ESCAPED spelling
    differs from its literal one (a quote, a backslash, a control character) cannot
    be searched for by bytes at all, and answers ``None`` without reading, which is
    why the callers keep their parse walk as the authority for that case.

    ``None`` therefore means "no row of this type, spelled the way this format
    spells it" — and a caller that needs the stronger claim (a journal written by
    something that re-serialized it) uses the walk, exactly as
    :func:`read_latest_custom_entry` documents.
    """
    encoded = json.dumps(custom_type)
    if encoded != f'"{custom_type}"':
        return None
    needle = b'"custom_type":' + encoded.encode("utf-8")
    path = _resolved_transcript_path(directory, read_only=read_only)
    if path is None:
        return None
    try:
        handle = path.open("rb")
    except OSError:
        return None
    with handle:
        handle.seek(0, os.SEEK_END)
        end_of_file = handle.tell()
        overlap = len(needle) - 1
        position = end_of_file
        while position > 0:
            start = max(0, position - _CUSTOM_NEEDLE_CHUNK_BYTES)
            read_start = max(0, start - overlap)
            handle.seek(read_start)
            buf = handle.read(position - read_start)
            index = buf.rfind(needle)
            while index != -1:
                offset = read_start + index
                located = _row_at_offset(handle, offset)
                if located is not None:
                    row_offset, entry = located
                    if (
                        entry.type == ENTRY_CUSTOM
                        and str(entry.payload.get("custom_type", "")) == custom_type
                    ):
                        return row_offset, entry
                index = buf.rfind(needle, 0, index)
            position = start
    return None


#: The fixed head every row this module writes starts with: ``to_json`` emits
#: ``{"id":<string>,"ts":<number>,...`` with compact separators, in that key
#: order. :func:`read_custom_entries` reads ONLY this head (no JSON decode) to
#: learn how old a chunk is, so a ``min_ts`` walk can stop at the first chunk that
#: is entirely older than the caller's window. A row that does not match (a
#: hand-written or foreign-serialized line) simply gives no age, and the walk
#: carries on — the bound is an optimization, never a filter on its own.
_ROW_TS_HEAD = re.compile(rb'\{"id":"(?:[^"\\]|\\.)*","ts":(-?[0-9][0-9.eE+-]*)[,}]')


def _chunk_head_ts(buf: bytes, chunk_offset: int, chunk_start: int) -> float | None:
    """The ``ts`` of the first row that STARTS inside ``buf`` at or after
    ``chunk_start`` (an absolute offset; ``chunk_offset`` is ``buf``'s own), or
    ``None`` when no such row's head is readable without a decode."""
    relative = max(0, chunk_start - chunk_offset)
    if chunk_start == 0:
        row = 0
    else:
        newline = buf.find(b"\n", max(0, relative - 1))
        if newline == -1:
            return None
        row = newline + 1
    match = _ROW_TS_HEAD.match(buf, row)
    if match is None:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def read_custom_entries(
    directory: str | Path,
    custom_type: str,
    *,
    max_rows: int | None = None,
    custom_messages: bool = False,
    min_ts: float | None = None,
    strict: bool = False,
) -> list[TranscriptEntry]:
    """Every custom row of ``custom_type``, NEWEST first, without parsing the journal.

    The multi-row sibling of :func:`read_latest_custom_entry`, for one consumer
    class the single-row answer cannot serve: append-only rows where MULTIPLE
    live objects each need their latest revision — the video phase's
    ``video_job_v1`` records are written one row per state transition and the
    reader groups them per job id (newest-wins per id).

    Same scan, same needle, same per-row decode as
    :func:`find_row_for_custom_type`; the differences are that it collects
    instead of returning on first match, dedupes by row OFFSET (a payload string
    that happens to contain the needle decodes to the same enclosing row), and
    answers newest-first, so a caller may truncate from the tail and keep the
    newest rows. ``max_rows`` bounds the walk for a journal that has accumulated
    very many rows of this type; ``None`` reads all of them. The walk cost is
    the distance from EOF to the OLDEST returned row — never worse than the
    one-row reader's worst case, which reaches the file start itself.

    ``custom_messages`` selects the OTHER row shape that carries a
    ``custom_type``: a delivered ``CustomMessage`` is persisted as
    ``{"type":"message","payload":{"kind":"custom","custom_type":...}}``,
    not as a ``custom`` entry. The default keeps the ``custom``-entry filter
    exactly as every existing caller (video, music) relies on; a caller that
    wants message rows has to say so. WHY IT IS AN OPTION AND NOT A LOOSER
    FILTER: the Team Bridge repair asked this reader for ``team_bridge_message``
    rows, which only ever exist as message rows — so every needle hit decoded
    and was rejected, ``max_rows`` was never reached, and the walk went to byte
    zero on every call (1.07 s warm / ~3.6 s cold, measured on a 688 MB journal,
    synchronously on the event loop at every turn start and ask tick) while
    returning nothing.

    ``min_ts`` bounds the walk by AGE: rows older than it are not returned, and
    the walk stops at the first chunk whose leading row is older (read from
    the row head, see :data:`_ROW_TS_HEAD`). The journal is append-only and
    ``ts`` is the append clock, so everything before that chunk is older too —
    which makes the cost proportional to the window the caller cares about,
    not to the journal's lifetime. A clock step backwards could hide a row
    written in that gap; callers pass a window, not an exact cut, so that is
    the accepted trade. ``strict`` distinguishes an unreadable journal from an
    empty result for consumers that must not mistake missing records for zero.
    """
    encoded = json.dumps(custom_type)
    if encoded != f'"{custom_type}"':
        return []
    if max_rows is not None and max_rows <= 0:
        return []
    needle = b'"custom_type":' + encoded.encode("utf-8")
    path = _resolved_transcript_path(directory, read_only=strict)
    if path is None:
        if strict:
            raise FileNotFoundError("Cannot read the session journal")
        return []
    try:
        handle = path.open("rb")
    except OSError:
        if strict:
            raise
        return []
    entries: list[TranscriptEntry] = []
    seen_offsets: set[int] = set()

    def _matches(entry: TranscriptEntry) -> bool:
        if custom_messages:
            if entry.type != ENTRY_MESSAGE or entry.payload.get("kind") != "custom":
                return False
        elif entry.type != ENTRY_CUSTOM:
            return False
        if str(entry.payload.get("custom_type", "")) != custom_type:
            return False
        return min_ts is None or entry.ts >= min_ts

    with handle:
        handle.seek(0, os.SEEK_END)
        end_of_file = handle.tell()
        overlap = len(needle) - 1
        position = end_of_file
        while position > 0:
            start = max(0, position - _CUSTOM_NEEDLE_CHUNK_BYTES)
            read_start = max(0, start - overlap)
            handle.seek(read_start)
            buf = handle.read(position - read_start)
            index = buf.rfind(needle)
            while index != -1:
                offset = read_start + index
                located = _row_at_offset(handle, offset)
                if located is None and strict:
                    raise ValueError("Cannot decode a candidate session journal record")
                if located is not None:
                    row_offset, entry = located
                    if row_offset not in seen_offsets and _matches(entry):
                        seen_offsets.add(row_offset)
                        entries.append(entry)
                        if max_rows is not None and len(entries) >= max_rows:
                            return entries
                index = buf.rfind(needle, 0, index)
            if min_ts is not None:
                # Every row from this chunk's first row onward has been
                # considered; if that first row is already outside the window,
                # so is everything above it.
                head_ts = _chunk_head_ts(buf, read_start, start)
                if head_ts is not None and head_ts < min_ts:
                    return entries
            position = start
    return entries


def _row_at_offset(handle: Any, offset: int) -> tuple[int, TranscriptEntry] | None:
    """The complete row containing byte ``offset``, with its first byte offset.

    ``None`` when the row's start is further back than
    :data:`_CUSTOM_NEEDLE_LOOKBACK_BYTES` (an unverifiable candidate, not an
    absence) or when the row does not parse.
    """
    block = 64 << 10
    position = offset
    while True:
        start = max(0, position - block)
        handle.seek(start)
        window = handle.read(position - start)
        # THE LAST newline before the hit, not the first: the row's first byte is
        # the one after the newline that TERMINATES the row above it, and the
        # leftmost newline in this window is some earlier row's terminator — a
        # mistake that slices the wrong row and answers a whole-journal question
        # with an older row (measured: it made ``_latest_entry_id`` return the
        # previous snapshot, which the monitors' post-append guard correctly
        # refused as "the conversation changed while your change was applied").
        boundary = window.rfind(b"\n")
        if boundary >= 0:
            row_start = start + boundary + 1
            break
        if start == 0:
            row_start = 0
            break
        if offset - start > _CUSTOM_NEEDLE_LOOKBACK_BYTES:
            return None
        position = start
    handle.seek(row_start)
    raw = handle.readline()
    entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
    if entry is None:
        return None
    return row_start, entry


def read_latest_custom_entry(
    directory: str | Path, custom_type: str, *, read_only: bool = False
) -> TranscriptEntry | None:
    """Newest custom row of ``custom_type``, without parsing the journal above it.

    WHY THIS EXISTS. Answering "what did the last ``todo_snapshot`` /
    ``frontend_state`` / ``subagent_roster`` row say" is a ONE-ROW question, and
    every caller that asked it built a whole ``Transcript`` to answer it — a
    construction that JSON-decodes the entire journal into memory. On the
    operator's store that is **2286.7 ms of construction and 2059.5 ms for the
    read** on the 261 MB conversation, 580.7/546.3 ms on the 96 MB one — the
    before column of the A/B in ``docs/evidence/session-load-central-cache``,
    whose raw run is committed beside it as ``bench_ab.json``: median of 3 samples
    per operation, on the clean ``origin/main`` worktree the artifact's own
    ``trees.base`` records (``bf67bf699``, ``dirty: false``). That artifact
    carries ONE load figure for the whole run — ``176.87 273.00 312.10`` at
    completion — while the 179-260 range the README quotes with it is the same
    run's console log, which is not committed: the harness only learned to record
    a load per worker after this run.
    Two of those callers are on the desktop OPEN path — ``DesktopSessions.
    session().locate()`` when a session carries no ``desktop.json`` marker, and
    ``_persisted_children`` — so a cold open paid seconds of JSON decode for one
    row it then discarded.

    The scan is the same backward walk as :func:`read_transcript_page`, and the
    stop condition already existed in this module: ``read_replay_suffix``'s
    ``checkpoint_types`` parameter is this scan with a compaction boundary and a
    cursor beside it. Here it is alone, so the walk ends at the first matching
    row and the cost is the distance from EOF to that row — a handful of chunks
    for a snapshot re-appended on every change, and for a legacy row written
    once near byte zero it reaches the file start, which is exactly today's cost
    and never worse. There is deliberately NO byte budget: a bounded "not found"
    would have to invent an answer for a caller that today always gets one, and
    a second bound beside the honest one (stop when the row is not there) would
    be a policy with no consumer.

    Contract, matched row for row against :meth:`Transcript.latest_custom_entry`
    — the resident object's own answer — rather than against a restatement of
    it: ``type == ENTRY_CUSTOM`` and the same
    ``str(payload.get("custom_type", ""))`` expression ``_index_entry`` uses, so
    a row with no ``custom_type`` key is treated identically by both; malformed
    rows are skipped individually, as in replay; an ABSENT journal answers
    ``None``, which is what ``Transcript(absent)`` reports for the same
    question. Nothing here creates the directory, so a pure read of somebody
    else's session leaves nothing behind — the ``defer_materialise`` guarantee
    the TUI's child reads used to borrow from ``Transcript`` by construction.

    ONE NAMED DIVERGENCE from that reference, in the safe direction, and it is
    the same one the page reader documents: this scan decodes with
    ``errors="replace"``, so a BYTE-CORRUPT journal — an interrupted append
    truncated mid-character — is read with the damaged bytes replaced. A row
    that still parses is answered (a stray ``\xff`` inside a string value
    becomes U+FFFD), and a row that no longer parses is skipped like any
    malformed line. The resident implementation decodes through
    ``Transcript.__init__``'s strict ``read_text`` and raises
    ``UnicodeDecodeError`` for the same file, so "matched row for row" is exact
    for every well-formed journal — and for a malformed LINE, which both skip —
    but NOT for invalid UTF-8. Answering rather than failing is deliberate, and
    it is pinned by
    ``tests/unit/session/test_transcript.py::test_a_byte_corrupt_journal_is_read_where_the_resident_object_raises``
    so the sentence cannot drift away from the behaviour.
    """
    located = find_row_for_custom_type(directory, custom_type, read_only=read_only)
    if located is not None:
        return located[1]
    path = _resolved_transcript_path(directory, read_only=read_only)
    if path is None:
        return None
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        for _chunk_start, lines in _iter_complete_lines_backward(handle, handle.tell()):
            for raw in lines:
                if not raw.strip():
                    continue
                entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
                if entry is None or entry.type != ENTRY_CUSTOM:
                    continue
                if str(entry.payload.get("custom_type", "")) == custom_type:
                    return entry
    return None


def read_entry_by_id(
    directory: str | Path, entry_id: str, *, read_only: bool = False
) -> TranscriptEntry | None:
    """The NEWEST row carrying ``entry_id`` as its transcript entry id, or ``None``.

    The by-ID sibling of :func:`read_latest_custom_entry`, with the same two
    guarantees: it NEVER creates the directory (a pure read of another
    session's journal leaves nothing behind; pass ``read_only`` to also
    forbid restoring a compressed journal in place), and it answers with the same
    parse semantics the walk uses — a malformed line is skipped individually
    and an absent journal answers ``None``.

    WHY SCANNING BYTES IS SOUND HERE: a message's OWN id IS its entry id
    (``append_message`` persists it rather than minting one — the compaction
    contract depends on that), and ``TranscriptEntry.to_json`` has written the
    id first with compact separators since the format existed, so every row
    opens ``{"id":"<id>"``. The byte scan is the fast path — the same
    needle / line-start / parse-verify shape the cursor locator already uses
    for row ids; a candidate is believed only after :func:`_row_at_offset`
    re-reads the row and the parsed id matches. The parse walk below stays the
    authority for a journal re-serialized by something other than this writer,
    exactly as :func:`read_latest_custom_entry` documents for its own fast
    path. Scanning backward makes the newest occurrence win, matching the
    resolution rule the cursor locator keeps.
    """

    encoded = json.dumps(entry_id)
    if encoded != f'"{entry_id}"':
        # An escaped spelling cannot be searched for by bytes; the walk answers.
        return _walk_entry_by_id(directory, entry_id, read_only=read_only)
    needle = b'{"id":' + encoded.encode("utf-8")
    path = _resolved_transcript_path(directory, read_only=read_only)
    if path is None:
        return None
    try:
        handle = path.open("rb")
    except OSError:
        return None
    with handle:
        handle.seek(0, os.SEEK_END)
        end_of_file = handle.tell()
        overlap = len(needle) - 1
        position = end_of_file
        while position > 0:
            start = max(0, position - _CUSTOM_NEEDLE_CHUNK_BYTES)
            read_start = max(0, start - overlap)
            handle.seek(read_start)
            buf = handle.read(position - read_start)
            index = buf.rfind(needle)
            while index != -1:
                offset = read_start + index
                if _byte_before(handle, offset) in (b"", b"\n"):
                    located = _row_at_offset(handle, offset)
                    if located is not None and located[1].id == entry_id:
                        return located[1]
                index = buf.rfind(needle, 0, index)
            position = start
    return _walk_entry_by_id(directory, entry_id, read_only=read_only)


def _walk_entry_by_id(
    directory: str | Path, entry_id: str, *, read_only: bool = False
) -> TranscriptEntry | None:
    """Parse-walk fallback for :func:`read_entry_by_id` (re-serialized rows)."""

    path = _resolved_transcript_path(directory, read_only=read_only)
    if path is None:
        return None
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        for _chunk_start, lines in _iter_complete_lines_backward(handle, handle.tell()):
            for raw in lines:
                if not raw.strip():
                    continue
                entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
                if entry is not None and entry.id == entry_id:
                    return entry
    return None


def read_latest_custom(
    directory: str | Path, custom_type: str, *, read_only: bool = False
) -> dict[str, Any] | None:
    """Details mapping of the newest ``custom_type`` row — the single-scan twin.

    ``Transcript.latest_custom``'s projection, reproduced verbatim (``dict`` of
    ``payload["details"]``, including its behaviour on a details value that is
    not a mapping) so a caller cannot tell which implementation answered it.
    Kept as a second wrapper rather than a parameter because the majority of
    callers want only the mapping and must not be handed the entry.

    ``read_only`` refuses the in-place restore of a compressed session (see
    ``compression.transcript_for_read``) — for display-only callers.
    """
    entry = read_latest_custom_entry(directory, custom_type, read_only=read_only)
    return dict(entry.payload.get("details", {})) if entry is not None else None


@dataclass(frozen=True)
class ReplaySuffix:
    """What :func:`read_replay_suffix` found, with the facts a caller needs.

    ``entries`` is the journal suffix in append order — enough to reproduce
    :meth:`Transcript.build_llm_history` exactly (see the reader for why a
    suffix is sufficient). ``through_present`` tells a caller whose cursor was
    NOT found whether it should trust the whole-file fallback semantics or
    treat the cursor as unknown; ``checkpoint`` is the newest row of the FIRST
    requested type, so a single-type caller reads exactly what it always did,
    and ``checkpoints`` maps every requested type to its newest details — the
    cold money reader needs two types out of one pass and must not pay a second
    read for the second (§4 of the design).
    """

    entries: tuple[TranscriptEntry, ...]
    through_present: bool
    checkpoint: dict[str, Any] | None
    #: Newest row of each requested custom type, keyed by type. Additive: a
    #: caller requesting one type sees the same value in ``checkpoint``.
    checkpoints: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: WHERE each requested type's newest row sits in the journal, as the
    #: 1-based index at which the backward scan met it — LOWER IS NEWER, because
    #: the scan walks from EOF. Two artifacts that disagree about the same fact
    #: (the ledger record and the turn-end checkpoint, both carrying money) can
    #: only be reconciled by their own order, and this is that order taken from
    #: the one pass that already reads both (QA round 1, Q2). A type the scan
    #: never met is absent, which is the caller's signal that the order cannot be
    #: established rather than that the type is old.
    checkpoint_order: dict[str, int] = field(default_factory=dict)
    #: Bytes actually read, for the caller's own evidence; not a contract.
    bytes_read: int = 0
    #: Did the backward walk reach the file's FIRST chunk — the one holding the
    #: journal's opening row? THIS is the caller's fact for "the window is the
    #: whole journal", and it is deliberately not derived from :attr:`bytes_read`
    #: or from a stat: the walk stops early when it finds its stopping row, and
    #: only the pair with ``chunk_start == 0`` means the file's first row was in
    #: hand. A span compared against a caller's earlier ``st_size`` part company
    #: with the truth as soon as the file grows between the stat and this read's
    #: own EOF — a window that stopped short can then look like a full read,
    #: which is the unsafe direction for every consumer of "I saw everything".
    reached_bof: bool = False
    #: Parsed rows actually visited by a bounded metadata scan.
    rows_read: int = 0
    #: :func:`read_cold_tail` only: the journal holds NO usage receipt at all —
    #: none in the tail and the spelling absent from every byte below it. This
    #: is what lets a caller tell "no seed is eager's own answer" apart from
    #: "the tail met receipts but none parsed", which must still decline
    #: because eager would keep looking further back for a parseable one.
    usage_proven_absent: bool = False
    #: :func:`read_cold_tail` only: bytes the absence proof scanned below the
    #: tail, for the caller's evidence; not a contract. With a prior proof
    #: (``known_absent``) this is only the span the prior proof did not cover.
    absence_scan_bytes: int = 0
    #: :func:`read_cold_tail` only: ``absence_needles`` are now proven absent from
    #: ``[0, absence_covered_end)``, a row boundary (the start of the oldest row
    #: the tail consumed). Both are ``0``/``()`` when no absence was proven. A
    #: caller may persist them so the NEXT read of a grown journal scans only
    #: the bytes above this boundary (``replay_cache.build_cold_tail_metadata``).
    absence_covered_end: int = 0
    absence_needles: tuple[bytes, ...] = ()
    #: Recovery is a met checkpoint, not a certificate of its absence.
    recovered_checkpoint: bool = False
    #: :func:`read_cold_tail` only: chronological ``custom`` payloads sufficient
    #: to run ``model_selection.selection_from_payloads`` without a second scan
    #: of the journal when ``tail-anchor.v1.json`` is absent. Populated ONLY
    #: when the backward tail walk either settled on a valid ``version == 2``
    #: ``selected_model`` row (in which case no older row can alter the answer)
    #: OR reached BOF (``low == 0``). ``None`` means selection was not proven
    #: by the tail walk and the caller must fall back to ``read_selection_reading``.
    selection_payloads: tuple[dict[str, Any], ...] | None = None


#: Ceiling on the bytes BELOW the bounded tail that :func:`read_cold_tail` will
#: scan to prove a type absent. Above it the tail declines to eager, which is no
#: faster on such a journal but is the established answer. Measured warm:
#: 2.9 ms for 8 MB and 15.5 ms for 51.7 MB, so 128 MiB is about 40 ms warm; a
#: cold page cache pays a sequential read up to this cap (L7 design, risk 1).
ABSENCE_SCAN_MAX_BYTES = 128 << 20

#: Read granularity of :func:`_spellings_absent`. Matches the eager reader's
#: chunk so the scan costs the same per byte as the walk it replaces.
_ABSENCE_SCAN_WINDOW_BYTES = 1 << 20

#: Rows-worth of the cold tail :func:`read_cold_tail` walks from EOF BEFORE it
#: asks whether the facts it is still missing are proven absent from the whole
#: journal by a byte scan (:func:`_spellings_absent_backward`).
#:
#: WHY. A checkpoint-less journal (the legacy population: no frontend checkpoint
#: row and often no spend row either) can never satisfy the walk's early return,
#: so it used to be parsed row by row all the way to the file's start — 781 rows
#: / 1.57 MB on the p90 fixture, 600 rows on the legacy absence test — just to
#: learn that the types it looked for are not there. Bytes can answer that
#: question at memchr speed, so after this much of the tail is parsed and the
#: parsed facts are settled (a usage seed is in hand, or no usage row was met),
#: the remaining missing facts get the same absence proof the post-loop path
#: already runs — only earlier, and from the tail down so a marker that DOES sit
#: below the tail is found in its first window instead of costing a full scan.
#: A probe that does not prove absence is simply abandoned (one attempt) and the
#: walk continues exactly as it always did; nothing about the answer changes.
_EARLY_ABSENCE_PROBE_BYTES = 32 << 10

#: The ``key: value`` separators a JSON row can carry around a needle. The
#: repo's one writer is compact; ``json.dumps``' default is ``": "``. Both are
#: searched for, so absence does not rest on which writer produced the row
#: (review round 1, MAJOR-1). A JSONL row cannot hold a raw newline, so an
#: indented writer cannot produce a third spelling inside one row.
_KEY_SEPARATORS = (b":", b": ")

#: The byte spellings every persisted usage receipt carries: the message payload
#: key ``usage`` holding an object (see :func:`read_cold_tail`).
_USAGE_SPELLINGS = tuple(b'"usage"' + sep + b"{" for sep in _KEY_SEPARATORS)


def _spellings_absent(
    handle: BinaryIO,
    start: int,
    end: int,
    needles: tuple[bytes, ...],
    *,
    window_bytes: int = _ABSENCE_SCAN_WINDOW_BYTES,
) -> bool:
    """Whether none of ``needles`` occurs in the byte range ``[start, end)``.

    Streams fixed windows forward and never holds more than one window plus
    the overlap, so the cost in memory does not grow with the journal. Each
    window reads ``len(longest needle) - 1`` bytes past its end: a needle
    written across a window boundary has its first byte in one window and
    its last in the next, and only that overlap lets one of them see it whole.
    The overlap never reads past ``end``. A match that only overlaps ``end``
    is outside the range and must not count.

    Raises ``OSError`` from the handle. A caller proving absence must treat an
    unreadable byte as "not proven", never as "absent".
    """
    if not needles or start >= end:
        return True
    overlap = max(len(needle) for needle in needles) - 1
    position = start
    while position < end:
        stop = min(end, position + window_bytes)
        handle.seek(position)
        window = handle.read(min(end, stop + overlap) - position)
        if any(needle in window for needle in needles):
            return False
        position = stop
    return True


def _spellings_absent_backward(
    handle: BinaryIO,
    start: int,
    end: int,
    needles: tuple[bytes, ...],
    *,
    window_bytes: int = _ABSENCE_SCAN_WINDOW_BYTES,
) -> bool:
    """Whether none of ``needles`` occurs in ``[start, end)``, newest window first.

    The same proof as :func:`_spellings_absent` — the same overlap so a needle
    split across a window boundary is seen whole, the same ``end``-bounded read
    so a match running past ``end`` is outside the range — walked from ``end``
    DOWN. The direction matters for the early probe in :func:`read_cold_tail`:
    the marker it is looking for (a checkpoint row below the tail) is usually
    near the tail it just walked, so the first window that contains it ends the
    probe instead of the scan streaming the whole prefix first. Raises ``OSError``
    from the handle, and a caller proving absence must treat that as "not
    proven", like its sibling.
    """
    if not needles or start >= end:
        return True
    overlap = max(len(needle) for needle in needles) - 1
    position = end
    while position > start:
        window_start = max(start, position - window_bytes)
        handle.seek(window_start)
        window = handle.read(min(end, position + overlap) - window_start)
        if any(needle in window for needle in needles):
            return False
        position = window_start
    return True


def _custom_type_spellings(custom_type: str) -> tuple[bytes, ...] | None:
    """``"custom_type":"<type>"`` under every separator in ``_KEY_SEPARATORS``.

    ``None`` when the type's JSON-escaped spelling differs from its literal
    one, because then no fixed byte string is safe to search for. Same rule
    as :func:`find_row_for_custom_type`.
    """
    encoded = json.dumps(custom_type)
    if encoded != f'"{custom_type}"':
        return None
    return tuple(b'"custom_type"' + sep + encoded.encode("utf-8") for sep in _KEY_SEPARATORS)


def custom_type_proven_absent(
    directory: str | Path,
    custom_type: str,
    *,
    max_scan_bytes: int = ABSENCE_SCAN_MAX_BYTES,
) -> bool:
    """Whether NO byte of the plain journal spells a ``custom_type`` row, proven by scan.

    ``True`` is a proof that :func:`read_latest_custom_entry` would answer ``None``;
    ``False`` means only "not proven" and the caller walks as before.

    WHY (L10): ``DesktopSessions._locate`` asks for the frontend checkpoint of a
    session with no ``desktop.json`` marker, and a legacy journal has none, so the
    backward walk JSON-decodes the whole file to find nothing — 81-90 ms of a
    117-191 ms open on the 8 MB legacy fixture. The tail-anchor sidecar answers the
    same question only after core-start prewarm has written it. This is the same
    proof made on the spot with :func:`read_cold_tail`'s scanner: a row the walk
    could match must carry ``"custom_type"`` and the type's spelling under one of
    ``_KEY_SEPARATORS`` (the walk's ``str(payload["custom_type"]) == custom_type``
    has no other byte form this format writes), so if neither spelling occurs the
    walk's answer is ``None``. A spelling found anywhere — including inside message
    text — proves nothing, and the walk decides.

    DECLINES (``False``) rather than guesses: an archive (the walk materialises it,
    and this scan reads plain bytes only), a type with no fixed spelling, a journal
    larger than ``max_scan_bytes``, and any read error. The scan covers the file's
    size at its ``fstat``, torn final row included. A row appended after that
    instant is one this proof did not cover — the walk, starting LATER, could have
    seen it — so the fallback cwd answered is the one the walk would have given had
    it started at that same instant (#3001 review NIT-1).

    PURE READ: nothing is written. The tail-anchor sidecar stays prewarm's to
    publish (its module contract), and at ~3 ms warm per 8 MB this scan is cheaper
    than the sidecar write's fsync it would otherwise motivate on the open path.
    """
    spellings = _custom_type_spellings(custom_type)
    if spellings is None:
        return False
    path, codec = compression.transcript_source(Path(directory))
    if codec is not None:
        return False
    try:
        with path.open("rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            if size > max_scan_bytes:
                return False
            return _spellings_absent(handle, 0, size, spellings)
    except OSError:
        return False


def _cold_witness(handle: BinaryIO) -> tuple[int, int, int, int]:
    stat = os.fstat(handle.fileno())
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


_COLD_CHECKPOINT_SEARCH_BLOCK_BYTES = 64 << 10


def _rfind_checkpoint_spelling(window: bytes, needle: bytes, start: int, stop: int) -> int:
    """Exact newest spelling, with forward substring search for the miss-heavy gaps."""
    # CPython's forward bytes.find skips through long misses faster than
    # bytes.rfind. Visit blocks newest-first, using reverse substring search
    # only in the block known to contain a hit. The needle-width overlap
    # catches split matches; indices avoid copying any of the journal bytes.
    width = max(_COLD_CHECKPOINT_SEARCH_BLOCK_BYTES, 2 * len(needle))
    while stop - start >= len(needle):
        block_start = max(start, stop - width)
        first = window.find(needle, block_start, stop)
        if first >= 0:
            return window.rfind(needle, first, stop)
        if block_start == start:
            break
        stop = block_start + len(needle) - 1
    return -1


def _recover_cold_checkpoint(
    handle: BinaryIO,
    *,
    low: int,
    max_bytes: int,
    name: str,
    needles: tuple[bytes, ...],
    spend: dict[str, Any] | None,
    stats: dict[str, Any] | None,
) -> tuple[int | None, tuple[dict[str, Any], int, int] | None]:
    """The newest complete-row needle's file offset, plus recovery if rows prove it.

    One byte window sees both writer spellings without per-chunk overlap or a
    second read. As in the bounded tail walker, discard the fragment at a
    non-BOF floor: it might be the end of an arbitrarily large older row.
    """
    started = time.monotonic() if stats is not None else 0.0
    read = rows = candidates = 0
    outcome = "unreadable"
    try:
        floor = max(0, low - max_bytes)
        handle.seek(floor)
        window = handle.read(low - floor)
        read = len(window)
        if read != low - floor or not window.endswith(b"\n"):
            return None, None
        # The trailing newline above guarantees a delimiter even if the
        # entire window is the trailing fragment of a single oversized row.
        complete = window.find(b"\n") + 1 if floor else 0
        hits = [_rfind_checkpoint_spelling(window, needle, complete, read) for needle in needles]
        newest = max(hits, default=-1)
        if newest < 0:
            outcome = "no_spelling"
            return None, None

        # A reused absence witness covers a prefix. Only the newest hit can
        # rule out absence in the remaining suffix; use its absolute BYTE
        # position, not the candidate's row start or a window-relative index.
        hit_offset = floor + newest
        if spend is not None and SessionSpend.from_details(spend) is None:
            outcome = "invalid_spend"
            return hit_offset, None

        def parse(raw: bytes) -> TranscriptEntry:
            nonlocal rows
            rows += 1
            entry = TranscriptEntry.from_json(raw.decode("utf-8"), warn_malformed=False)
            if entry is None or not isinstance(entry.payload.get("provider_payload") or {}, dict):
                raise ValueError  # Decline, including on rows eager may never reach.
            return entry

        def is_checkpoint(entry: TranscriptEntry) -> bool:
            return entry.type == ENTRY_CUSTOM and entry.payload.get("custom_type") == name

        # A spelling inside another row (e.g. nested details) buys no order
        # walk. Check whole candidate rows newest-first and consume every hit
        # on that line together. Keep each needle's position so a sparse or
        # absent spelling doesn't rescan the same prefix for every candidate.
        rejected: set[int] = set()
        hit = newest
        try:
            while hit >= 0:
                left = max(complete, window.rfind(b"\n", complete, hit) + 1)
                right = window.index(b"\n", hit)
                candidates += 1
                candidate = parse(window[left:right])
                if is_checkpoint(candidate):
                    break
                rejected.add(left)
                for index, needle in enumerate(needles):
                    if hits[index] >= left:
                        hits[index] = _rfind_checkpoint_spelling(window, needle, complete, left)
                hit = max(hits)
            else:
                outcome = "not_checkpoint"
                return hit_offset, None

            # Eager's ordinal counts every newer parsed row, including shrinks.
            # Don't seed from this walk, and don't decode known non-matches or
            # the candidate twice. An alternate writer can hide a newer actual
            # checkpoint in the gap without either byte spelling: still let
            # that row win, just as eager does.
            order = 1
            pos = read - 1
            while pos > right:
                start = window.rfind(b"\n", left, pos) + 1
                if start not in rejected:
                    raw = window[start:pos]
                    if not raw.strip():
                        pos = start - 1
                        continue
                    entry = parse(raw)
                    if is_checkpoint(entry):
                        candidate = entry
                        break
                order += 1
                pos = start - 1
            details = dict(candidate.payload.get("details", {}))
        except (UnicodeError, TypeError, ValueError, OverflowError, RecursionError):
            # Damage could affect the ordinal (eager replaces bad UTF-8 and
            # skips malformed JSON). Leave the canonical facts to that reader.
            outcome = "malformed"
            return hit_offset, None
        outcome = "matched"
        return hit_offset, (details, order, read)
    finally:
        if stats is not None:
            stats["lookup_bytes"] = read
            stats["lookup_rows"] = rows  # Actual continuation decode attempts, not the ordinal.
            stats["lookup_candidates"] = candidates
            stats["lookup_ms"] = round((time.monotonic() - started) * 1000, 3)
            stats["lookup_outcome"] = outcome


def read_cold_tail(
    directory: str | Path,
    *,
    checkpoint_types: tuple[str, ...],
    max_bytes: int = 4 * 1024 * 1024,
    max_rows: int = 1024,
    max_scan_bytes: int = ABSENCE_SCAN_MAX_BYTES,
    known_absent: tuple[int, frozenset[bytes]] | None = None,
    desktop_source: tuple[int, int, int, int] | None = None,
    stats: dict[str, Any] | None = None,
) -> ReplaySuffix | None:
    """Prove first-frame facts from a bounded plain-journal suffix, or decline.

    This is NOT replay: entries are only the evidence for the newest usage
    receipt, never a message-list substitute. Each fact (every checkpoint
    type, plus the usage seed) is either MET in the newest 4 MiB / 256 rows,
    or PROVEN ABSENT from every byte below them. Damaged or incomplete lines,
    archives and a shrink row met before a usage receipt keep the exact eager
    path. A bound alone is never taken as proof of absence. The exact desktop
    open may additionally meet its required checkpoint in one preceding
    tail-sized window, without widening the seed or opportunistic spend facts.

    WHY the absence proof (L7 design R1): legacy journals carry no checkpoint
    and no spend row at all. Requiring the tail to *meet* them sent every such
    journal to the eager reader, which read to BOF because nothing stopped it:
    about 1 s for an 8 MB journal. Scanning the bytes below the tail for each
    missing type's spelling costs milliseconds at memchr speed. It needs no
    prefix witness or stored offsets, because it reads the very bytes it
    reasons about.

    WHY the facts equal eager's under ANY eager window. A type met in the tail
    is its newest row: no compaction separates it from EOF, so eager's buffer,
    which always reaches back to the newest compaction, holds it as well.
    That is the #2974 argument. A type whose spelling is absent from
    ``[0, tail)`` and that was not met in the tail exists nowhere in the file,
    so eager finds none however far it reads, with or without a sidecar or
    chunk alignment. A parseable usage receipt met before any shrink row is
    newer than every shrink, so it survives
    :func:`usages_since_newest_shrink` in eager's suffix and is the newest
    parseable reading there too.

    THE SPELLINGS, and why a false absence is impossible for this repo's
    writers:

    * A checkpoint type is ``"custom_type":"<type>"``, a custom row's payload
      key followed by the type literal in quotes. The ``"type":"custom"``
      envelope is deliberately not matched. The type string is the one piece
      no format change can move. A usage receipt is ``"usage":{``. Each is
      ALSO searched with ``json.dumps``' default ``": "`` separator, so a row
      written by a writer that forgot ``separators=`` is still seen (review
      round 1, MAJOR-1). That costs only false presences, which decline.
    * Every journal row is written by :meth:`TranscriptEntry.to_json`, whose
      ``json.dumps(..., separators=(",", ":"))`` with the default
      ``ensure_ascii`` has been unchanged since the format was introduced
      (381377fe82d). Checked: ``git log -S'separators='`` and ``-S'json.dumps('``
      on ``transcript.py``, and ``-S`` on the two type constants in
      ``frontend_state.py`` / ``spend.py``. Each constant was introduced once,
      with the same literal: ``"frontend_state_checkpoint_v1"`` (b0bde07e4a6)
      and ``"session_spend.v1"`` (f31d50929e5). Rewriters (``compact_file``
      folds, the import service's ``append_imported``) and the mobile
      projection also serialise through ``to_json``. Neither type literal
      contains a character JSON escapes, so ``ensure_ascii`` cannot change its
      bytes. A type whose escaped spelling does differ is never scanned for:
      the tail declines, as :func:`find_row_for_custom_type` does.
    * A FALSE PRESENCE is always safe. When the spelling appears without being
      a real row (a nested object in another row, for instance), the scan says
      "present" and the tail declines to eager. A conversation that merely
      quotes the type inside message TEXT does not even match, because the
      quotes in a JSON string are escaped as ``\\"``.
    * The assumption that remains: a row's key/value separator is ``:`` or
      ``": "``, the only two ``json.dumps`` produces on one line (a JSONL row
      holds no raw newline, so ``indent=`` cannot appear). A writer emitting
      other whitespace (``" : "``, tabs) would defeat it; none exists, and
      ``to_json`` is still the repo's only row writer.
    * The spend type does not need special handling: it reaches this function
      as one of ``checkpoint_types`` (``build_cold_tail_metadata`` passes the
      required AND opportunistic types), so a spend row below the tail is
      scanned for like the checkpoint and declines when present.

    Bounds: the scan covers ``[0, low + longest - 1)``, where ``low`` is the
    start of the oldest row the tail consumed. The overlap is redundant,
    since the byte before ``low`` is a newline that no spelling contains, but
    it keeps the bound conservative. Above ``max_scan_bytes``
    (:data:`ABSENCE_SCAN_MAX_BYTES`) the tail declines.

    ``known_absent`` (``(boundary, needles)``) is a PRIOR proof that every
    needle in ``needles`` is absent from ``[0, boundary)`` of THIS file. The
    caller owns validating it against the journal (same inode, unchanged row
    ending at ``boundary``: ``replay_cache._prior_absence``); this function only
    uses it, and only when it covers every needle this read needs. Then the
    scan starts at ``boundary - (longest needle - 1)`` instead of ``0``: a
    spelling wholly inside ``[0, boundary)`` is excluded by the prior proof, and
    any other occurrence ends past ``boundary`` so starts at or above that
    start. The overlap is DEFENSIVE: ``boundary`` is always a row start and no
    needle contains a newline, so today no real journal places a spelling
    across it; it keeps the answer exact if either ever stops holding.
    WHY: an ACTIVE session's journal grows between opens, so the cold
    metadata record misses on every open, and without this each open re-scanned
    the whole journal below the tail (measured on a 55 MB fixture with no spend
    row: 55,112,712 bytes per grown open). The answer is unchanged either way;
    only the bytes read differ.

    When the walk stops: once every fact is met (as before), at the
    4 MiB / 256-row bound, or at a shrink row met AFTER a parseable usage
    receipt. That shrink is older than the seed, so the seed stays exact, and
    walking on would only refuse. The shrink row itself is not consumed, so
    it lies in the scanned range, and any unmet type below it is still
    looked for. A shrink met BEFORE a parseable receipt still declines.

    THE CHECKPOINT-LESS SHORT-CUT: a journal that carries none of the required
    types can never take the early return, so it used to be parsed to its first
    byte (or the bound). Instead, once ``_EARLY_ABSENCE_PROBE_BYTES`` of tail rows
    have been walked and the parsed facts are settled (a seed is in hand, or no
    usage row was met), the missing types get the SAME absence proof the
    post-loop code runs at the bound, proved by :func:`_spellings_absent_backward`
    from the tail down over ``[0, scan_end)``. If that probe proves absence the
    walk stops there with ``early_proven`` set, the post-loop proof is the same
    statement and skips its second pass, and the desktop checkpoint recovery is
    skipped because there is proven nothing below to recover. If the probe does
    NOT prove absence (a missing spelling IS below the tail) it is abandoned after
    that one attempt and the walk continues exactly as it always did, so every
    accepted or declined answer and every field it reports agree with the walk —
    only the bytes a checkpoint-less tail parses differ.

    What each guard protects, because two of them look alike:

    * The usage SEED's soundness is owned by :func:`usages_since_newest_shrink`,
      which the caller runs over these entries: it drops every reading older
      than the newest shrink, so a pre-shrink context figure can never be
      seeded whether or not this function refuses.
    * The shrink refusal below is deliberate CONSERVATISM on top of that. It
      declines any window containing a shrink rather than reasoning about
      which facts survive one, so the deferred path only ever serves journals
      with no shrink near EOF. Removing it would not make a seed wrong; it
      would make the tail serve opens it is not tested for. Pinned by
      ``test_tail_declines_a_shrink_straddling_the_needed_facts``.
    """
    from local_operator.session.compression import transcript_source

    # Lazy: usage_seed -> model_selection -> this module.
    from local_operator.session.model_selection import (
        SELECTED_MODEL_CUSTOM_TYPE,
        SELECTION_VERSION,
        _selection,
    )
    from local_operator.session.usage_seed import parse_usage

    # Only fixed reasons, never row content or exception strings, go to the
    # caller's opt-in trace.
    def decline(reason: str) -> None:
        if stats is not None:
            stats["decline_reason"] = reason

    path, codec = transcript_source(Path(directory))
    if codec is not None:
        return decline("archive")
    spellings = {name: _custom_type_spellings(name) for name in checkpoint_types}
    checkpoints: dict[str, dict[str, Any]] = {}
    order: dict[str, int] = {}
    parsed: list[TranscriptEntry] = []
    have_usage = False
    # A receipt that VALIDATES. Only that one may stop the walk at a shrink,
    # because only a parseable reading is guaranteed to be eager's seed.
    have_seed = False
    # Piggyback model-selection evidence onto the SAME single backward pass so
    # ``build_cold_tail_metadata`` avoids a second scan of the journal when
    # ``tail-anchor.v1.json`` is absent. Only trusted when a valid v2
    # ``selected_model`` row was met OR the walk reached BOF (``low == 0``).
    selection_seen_rev: list[dict[str, Any]] = []
    selection_settled = False
    # Set once the whole-journal absence probe has answered (either way): one
    # attempt is enough, a failed probe never changes how the walk proceeds.
    probe_done = False
    # The probe proved every still-missing fact absent from the whole journal, so
    # the walk stopped below the tail instead of parsing the rest of it.
    early_proven = False
    # Bytes the probe actually scanned; what a suffix built on it reports as
    # ``absence_scan_bytes`` (the proof ran, just earlier than the post-loop one).
    early_scan_bytes = 0
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            # Start of the oldest row consumed. The walker yields chunk
            # starts rather than row starts, so this is priced per row: each
            # consumed line is its bytes plus the newline that ends it.
            low = end
            first = True
            stopped = False
            for start, lines in _iter_complete_lines_backward(
                handle, end, chunk_bytes=64 * 1024, max_bytes=max_bytes
            ):
                # A complete JSON object without its terminating newline can
                # still be an interrupted append. Let eager replay decide it.
                if first and (not lines or lines[0] != b""):
                    return decline("torn_tail")
                for index, raw in enumerate(lines):
                    # The first chunk's leading b"" is the zero bytes after
                    # the final newline, not a row.
                    width = 0 if first and index == 0 else len(raw) + 1
                    if not raw.strip():
                        low -= width
                        continue
                    if len(parsed) >= max_rows:
                        stopped = True
                        break
                    entry = TranscriptEntry.from_json(raw.decode("utf-8"))
                    if entry is None:
                        return decline("malformed_tail")
                    provider = entry.payload.get("provider_payload") or {}
                    if not isinstance(provider, dict):
                        return decline("malformed_tail")
                    # Conservatism, not the seed's boundary (see docstring):
                    # every shrink spelling usages_since_newest_shrink honours.
                    if (
                        entry.type in (ENTRY_COMPACTION, ENTRY_PRUNE)
                        or provider.get(SHRUNK_KEY)
                        or (entry.type == ENTRY_MESSAGE and provider.get("pruned"))
                    ):
                        if not have_seed:
                            return decline("shrink_before_seed")
                        stopped = True
                        break
                    parsed.append(entry)
                    low -= width
                    if entry.type == ENTRY_CUSTOM:
                        name = entry.payload.get("custom_type")
                        if name in checkpoint_types and name not in checkpoints:
                            checkpoints[name] = dict(entry.payload.get("details", {}))
                            order[name] = len(parsed)
                        if not selection_settled and name in (
                            SELECTED_MODEL_CUSTOM_TYPE,
                            "frontend_state_checkpoint_v1",
                        ):
                            selection_seen_rev.append(entry.payload)
                            if name == SELECTED_MODEL_CUSTOM_TYPE:
                                details = entry.payload.get("details")
                                if (
                                    isinstance(details, dict)
                                    and details.get("version") == SELECTION_VERSION
                                    and _selection(
                                        details.get("selector"),
                                        details.get("effort"),
                                        authoritative=True,
                                        boot=details.get("boot"),
                                        fast=details.get("fast"),
                                        auth_route_default=details.get("auth_route_default"),
                                    )
                                    is not None
                                ):
                                    selection_settled = True
                    if entry.type == ENTRY_MESSAGE and isinstance(entry.payload.get("usage"), dict):
                        have_usage = True
                        if not have_seed and parse_usage(entry.payload["usage"]) is not None:
                            have_seed = True
                    # Stop on a PARSEABLE receipt, not merely a usage dict: an
                    # unparseable newest one is skipped by the seed, and the
                    # older parseable one eager would seed from must be in hand.
                    if have_seed and all(name in checkpoints for name in checkpoint_types):
                        # A SYNTHETIC suffix: ``through_present=True`` is not a
                        # cursor search (this reader takes no cursor), only the
                        # field's required value. Nothing consumes it from a
                        # tail result today — the caller reads the checkpoints,
                        # their order, the entries' usage and ``bytes_read`` —
                        # so never hand this to a replay consumer as if it were
                        # a :func:`read_replay_suffix` result.
                        return ReplaySuffix(
                            entries=tuple(reversed(parsed)),
                            through_present=True,
                            checkpoint=checkpoints[checkpoint_types[0]],
                            checkpoints=checkpoints,
                            checkpoint_order=order,
                            bytes_read=end - start,
                            rows_read=len(parsed),
                            selection_payloads=(
                                tuple(reversed(selection_seen_rev))
                                if (selection_settled or low == 0)
                                else None
                            ),
                        )
                    # THE CHECKPOINT-LESS SHORT-CUT (see _EARLY_ABSENCE_PROBE_BYTES).
                    # The early return above needs every required type MET; a
                    # journal that carries none of them never gets there and used
                    # to parse its whole length row by row just to miss them. Once
                    # the parsed facts are settled (a seed is in hand, or no usage
                    # row was met) and a probe window of rows has been walked, the
                    # facts still missing get the SAME absence proof the post-loop
                    # code runs at the walk's bound — just now, and from the tail
                    # down so a marker that really is below the tail ends the probe
                    # on its first windows. A proof that fails simply abandons the
                    # probe and the walk continues exactly as before.
                    if (
                        not probe_done
                        and low > 0
                        and (have_seed or not have_usage)
                        and end - low >= _EARLY_ABSENCE_PROBE_BYTES
                    ):
                        probe_done = True
                        probe_needles: list[bytes] = []
                        probe_supported = True
                        for probe_name in checkpoint_types:
                            if probe_name in checkpoints:
                                continue
                            spelling = spellings[probe_name]
                            if spelling is None:
                                probe_supported = False
                                break
                            probe_needles.extend(spelling)
                        if probe_supported and not have_usage:
                            probe_needles.extend(_USAGE_SPELLINGS)
                        if probe_supported and probe_needles:
                            probe_longest = max(len(needle) for needle in probe_needles)
                            probe_end = min(end, low + probe_longest - 1)
                            probe_start = 0
                            if known_absent is not None and set(probe_needles) <= known_absent[1]:
                                probe_start = max(
                                    0, min(known_absent[0], probe_end) - (probe_longest - 1)
                                )
                            if probe_end <= max_scan_bytes and _spellings_absent_backward(
                                handle, probe_start, probe_end, tuple(probe_needles)
                            ):
                                early_proven = True
                                early_scan_bytes = probe_end - probe_start
                                stopped = True
                                break
                first = False
                if stopped:
                    break
            # Here the walk stopped (row bound, a shrink below a seed, or the
            # whole-journal absence probe) or the walker ran out (byte bound, or
            # BOF with ``low == 0``).
            bytes_read = end - low
            if low >= end:
                return decline("empty_tail")
            # What is still unproven. A usage receipt that the tail met but
            # could not parse is not proven absent: eager would look further
            # back for a parseable one. So this declines (design row 15).
            if have_usage and not have_seed:
                return decline("no_usable_seed")
            missing = [name for name in checkpoint_types if name not in checkpoints]
            needles: list[bytes] = []
            for name in missing:
                spelling = spellings[name]
                if spelling is None:
                    return decline("unsupported_spelling")
                needles.extend(spelling)
            if not have_usage:
                needles.extend(_USAGE_SPELLINGS)
            longest = max(len(n) for n in needles)
            scan_end = min(end, low + longest - 1)

            def absence_start(needed: list[bytes]) -> int:
                if known_absent is not None and set(needed) <= known_absent[1]:
                    return max(0, min(known_absent[0], scan_end) - (longest - 1))
                return 0

            # ``early_proven`` already proved the missing spellings absent from
            # [0, scan_end), so that proof needs no second pass.
            scan_start = scan_end if early_proven else absence_start(needles)
            recovery = None
            name = checkpoint_types[0]
            frontend_needles = spellings[name]
            # Only the exact desktop caller supplies the witness. A seed met
            # before any shrink lets this lookup cross shrinks for order without
            # changing usage; spend must be valid in the tail or still pass its
            # original absence proof, on the original range and cap. Don't
            # pay for a lookup when the cap already rules that proof out, or when
            # ``early_proven`` proved the checkpoint spelling absent below the
            # walk's stop — there is then nothing below to recover.
            if (
                not early_proven
                and desktop_source is not None
                and have_seed
                and name in missing
                and frontend_needles
                and low
                and (SESSION_SPEND_CUSTOM_TYPE in checkpoints or scan_end <= max_scan_bytes)
            ):
                hit, recovery = _recover_cold_checkpoint(
                    handle,
                    low=low,
                    max_bytes=max_bytes,
                    name=name,
                    needles=frontend_needles,
                    spend=checkpoints.get(SESSION_SPEND_CUSTOM_TYPE),
                    stats=stats,
                )
                if recovery is not None:
                    remaining = [needle for needle in needles if needle not in frontend_needles]
                    if remaining:
                        # The hit is not a reason to scan the whole prefix for
                        # frontend needles first. Prove only the remaining fact.
                        spend_start = absence_start(remaining)
                        if scan_end > max_scan_bytes or not _spellings_absent(
                            handle, spend_start, scan_end, tuple(remaining)
                        ):
                            return decline("spend_unproven")
                    else:
                        spend_start = scan_end
                    if _cold_witness(handle) != desktop_source or end != desktop_source[1]:
                        return decline("source_changed")
                    checkpoints[name], extra_rows, lookup_bytes = recovery
                    order[name] = len(parsed) + extra_rows
                    bytes_read += lookup_bytes
                    needles = remaining
                    scan_start = spend_start
                elif hit is not None and scan_start <= hit and scan_end <= max_scan_bytes:
                    # This exact supported spelling is in the original scan's
                    # range; that proof would decline too. If a prior proof
                    # skips it, run the original path rather than guess.
                    return decline("below_tail_presence")
            if recovery is None:
                # Unchanged legacy proof when the continuation has no hit or
                # was not admitted. The cap bounds the proof RANGE, not I/O.
                if scan_end > max_scan_bytes:
                    return decline("absence_cap")
                if not _spellings_absent(handle, scan_start, scan_end, tuple(needles)):
                    return decline("below_tail_presence")
            return ReplaySuffix(
                entries=tuple(reversed(parsed)),
                through_present=True,
                checkpoint=checkpoints.get(checkpoint_types[0]),
                checkpoints=checkpoints,
                checkpoint_order=order,
                bytes_read=bytes_read,
                rows_read=len(parsed),
                usage_proven_absent=not have_usage,
                absence_scan_bytes=early_scan_bytes if early_proven else scan_end - scan_start,
                absence_covered_end=low if needles else 0,
                absence_needles=tuple(needles),
                recovered_checkpoint=recovery is not None,
                selection_payloads=(
                    tuple(reversed(selection_seen_rev))
                    if (selection_settled or (low == 0 and not stopped))
                    else None
                ),
            )
    except (OSError, UnicodeError, TypeError, ValueError):
        return decline("read_error")


def read_replay_suffix(
    directory: str | Path,
    *,
    through_id: str | None = None,
    checkpoint_types: tuple[str, ...] | str | None = None,
    opportunistic_types: tuple[str, ...] | str | None = None,
) -> ReplaySuffix:
    """Read only the journal suffix :func:`replay_entries` needs, from EOF.

    WHY: an attach used to build a whole ``Transcript``, which JSON-decodes
    every line — 220 ms for a 47 MB journal and 1.5 s for 204 MB on the
    reference machine — when the replay only ever looks at rows from the
    latest compaction's ``first_kept_entry_id`` onward (a few hundred
    messages). Reading 1 MiB chunks backward and stopping once that boundary is
    inside the buffer makes the cost proportional to the live window rather
    than to the journal's history: 6.6–17 ms on the same files.

    WHY a suffix is exactly sufficient: every prune that affects a replayed
    row is appended AFTER that row (a prune targets an existing message), so
    once the buffer holds the compaction marker and its ``first_kept`` row it
    holds every prune those rows can carry. A ``compaction`` row itself embeds
    its summary; nothing before ``first_kept`` is read by the replay at all.

    Stop conditions, all of which must be met before returning:

    - the newest ``compaction`` row AND its ``first_kept_entry_id`` row are
      both in the buffer (or the file start is reached — no compaction means
      today's whole-file cost, which is the correct fallback, not a shortcut);
    - ``through_id``, when given, is in the buffer — a cursor not yet seen
      means "read further", never "cut at the tail" (the strict-cut contract);
    - the newest custom row of EVERY REQUIRED type is in the buffer, so the
      caller does not pay a second read for it. "Required" is the load-bearing
      word (review R1-2): a type that may legitimately be ABSENT from a journal
      must not gate this, or the reader walks to the start of the file for the
      whole population that lacks it — which is what happened when the spend
      record joined the request, taking a 16.7 MB journal from a 4.19 MB read to
      its full length on every cold open, and making a store-wide census cost
      29 s. Such types go in ``opportunistic_types``: collected when the backward
      scan already passes them (the scan still reaches the compaction boundary,
      so anything inside the replayed window IS collected) and never a stop
      condition. Types are parameters rather than imports: the frontend
      checkpoint's type constant lives in ``frontend_state``, whose import
      graph reaches the TUI, and this module must stay a leaf.

    Malformed rows are skipped individually, matching forward replay. The byte
    handling — chunk boundaries, and a row larger than a chunk — lives in
    :func:`_iter_complete_lines_backward`, shared with the display page reader
    so the two cannot drift on where a row begins.
    """
    opened = compression.open_seekable_transcript(directory)
    if opened is None:
        # ``Transcript(directory)`` treats an absent journal as empty history
        # — a session that has not written yet, or whose directory a sweep
        # removed. The attach path relies on that, so the suffix reader
        # answers the same way rather than turning "nothing yet" into an
        # error the whole-file parse never raised.
        return ReplaySuffix(
            entries=(),
            through_present=through_id is None,
            checkpoint=None,
            bytes_read=0,
            reached_bof=False,
        )
    handle, _logical_size, source_is_plain = opened
    with handle:
        # Normalise the request ONCE, so every stop/collect site below reads the
        # same tuple: an empty request means "no custom rows wanted" (the cheapest
        # read), and a bare string is one type — the spelling every existing caller
        # already uses.
        wanted: tuple[str, ...] = (
            (checkpoint_types,)
            if isinstance(checkpoint_types, str)
            else tuple(checkpoint_types or ())
        )
        # Collected but never required: see the stop-condition note in the docstring.
        opportunistic: tuple[str, ...] = (
            (opportunistic_types,)
            if isinstance(opportunistic_types, str)
            else tuple(opportunistic_types or ())
        )
        collectible = wanted + opportunistic
        # A REQUIRED TYPE MAY ALREADY BE PROVEN ABSENT (``session.tail_anchor``).
        # Without the proof, "this journal has no checkpoint row anywhere" is a
        # whole-file fact, so the walk below is a scan to BOF — 570-650 ms of CPU on a
        # 35 MB checkpointless journal, once per fresh process, and the one cost the
        # replay cache in ``attached`` cannot remove. The sidecar is written by the
        # pre-warm job (see ``index_prewarm``), never by a reader, and it is believed
        # only after validation against THIS journal version (inode, a file that has
        # not shrunk, and a scan of the bytes appended since the record). What it
        # relaxes is one requirement of the stop condition below; the compaction
        # boundary is still required, so a proven-absent checkpoint can never cut a
        # journal short of the replay's own boundary.
        proven_absent: set[str] = set()
        if wanted and source_is_plain:
            from local_operator.session.tail_anchor import (
                ANCHOR_CUSTOM_TYPE,
                proves_absent,
            )

            if ANCHOR_CUSTOM_TYPE in wanted and proves_absent(Path(directory)):
                proven_absent.add(ANCHOR_CUSTOM_TYPE)
        checkpoints: dict[str, dict[str, Any]] = {}
        checkpoint_order: dict[str, int] = {}
        met = 0  # 1-based: the scan walks newest-first, so lower means newer
        compaction: TranscriptEntry | None = None
        first_kept_id: str | None = None
        seen_ids: set[str] = set()
        cursor_reached = through_id is None
        parsed: list[TranscriptEntry] = []  # newest first while reading backward
        bytes_read = 0
        reached_bof = False
        handle.seek(0, os.SEEK_END)
        # EOF as the handle saw it. Re-stat'ing after the close would measure a
        # file an appending runtime may have grown in between, reporting bytes
        # this call never read (round 5, NIT).
        end_of_file = handle.tell()
        # The carried-tail invariant (never re-split the bytes held over between
        # chunks) now lives in the walker; ``bytes_read`` is priced from the
        # chunk this loop last consumed, so it names bytes the caller actually
        # looked at rather than the walker's internal position.
        for chunk_start, lines in _iter_complete_lines_backward(handle, end_of_file):
            bytes_read = end_of_file - chunk_start
            for raw in lines:
                if not raw.strip():
                    continue
                entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
                if entry is None:
                    continue
                parsed.append(entry)
                met += 1
                seen_ids.add(entry.id)
                if through_id is not None and entry.id == through_id:
                    # Rows after the cursor are discarded by the replay, so a
                    # compaction among them is NOT the boundary: the replay
                    # of the cut list sees only compactions at or before the
                    # cursor. Forget any marker met above the cut and keep
                    # looking below it, exactly as the forward parse would
                    # after ``entries[: index + 1]``.
                    compaction = None
                    first_kept_id = None
                    cursor_reached = True
                if (
                    compaction is None
                    and entry.type == ENTRY_COMPACTION
                    and (through_id is None or cursor_reached)
                ):
                    compaction = entry
                    first_kept_id = entry.payload.get("first_kept_entry_id") or None
                if collectible and entry.type == ENTRY_CUSTOM:
                    custom_type = entry.payload.get("custom_type")
                    if (
                        isinstance(custom_type, str)
                        and custom_type in collectible
                        and custom_type not in checkpoints
                    ):
                        details = dict(entry.payload.get("details", {}))
                        checkpoints[custom_type] = details
                        # First hit wins going backward, so this is the type's
                        # NEWEST row: its meeting index is what orders it against
                        # another type's newest row.
                        checkpoint_order[custom_type] = met
            # The walker's last pair is ``chunk_start == 0``: reaching it means
            # the file's leading fragment was consumed, which is the only way this
            # read can claim the whole journal. ``reached_bof`` is read from the
            # SAME expression the stop below turns on, so the two cannot drift —
            # an inner-loop stop added later would otherwise leave the flag
            # describing a chunk whose tail was skipped.
            at_start = chunk_start == 0
            reached_bof = at_start
            boundary_seen = compaction is not None and (
                first_kept_id is None or first_kept_id in seen_ids
            )
            cursor_seen = through_id is None or through_id in seen_ids
            checkpoint_seen = all(name in checkpoints or name in proven_absent for name in wanted)
            if at_start or (boundary_seen and cursor_seen and checkpoint_seen):
                break
            # A journal with no compaction has no boundary to stop at: keep
            # reading to the start, which is the forward parse's cost and the
            # honest one — never pretend a prefix is the whole history.
    parsed.reverse()
    return ReplaySuffix(
        entries=tuple(parsed),
        through_present=through_id is None or through_id in seen_ids,
        # The FIRST requested type, deliberately: every pre-existing caller
        # passes one type and must see the value it always saw here.
        checkpoint=checkpoints.get(wanted[0]) if wanted else None,
        checkpoints=checkpoints,
        checkpoint_order=checkpoint_order,
        bytes_read=bytes_read,
        reached_bof=reached_bof,
    )


class ReadOnlyTranscript(RuntimeError):
    """A write was attempted on a ``Transcript(..., read_only=True)`` view.

    A read-only view exists so a pure reader (the phone's image fetch, the
    mobile projection fold) can read a compressed session WITHOUT restoring it
    into a plain file for good. Reads behave exactly as they do on a writer; a
    write is a programming error at the caller, not a condition to handle, so it
    fails loudly instead of appending to whatever copy the resolver handed back.
    """


class Transcript:
    """Append-only JSONL store, thread/async-safe via an asyncio lock.

    Message entries reuse the message's own ``id`` as the entry id so
    compaction can reference ``first_kept_entry_id`` without a second mapping.

    ``read_only=True`` is the PURE READER variant: no writer lock, no restore,
    rows served from the bounded decompressed cache, and every write API raising
    :class:`ReadOnlyTranscript`. It is what a caller that only folds history
    wants — constructing the writer variant turns an archive back into a plain
    file for good, so merely browsing a 280 MB conversation re-inflated it on
    the serving device (review m2).
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        defer_materialise: bool = False,
        read_only: bool = False,
        cwd: str | None = None,
    ) -> None:
        self.directory = Path(directory)
        # Immutable provenance. Keep this out of replay: prompt and prefix-cache
        # history belong to the conversation, only accounting starts at the cut.
        self.spend_boundary = spend_boundary(self.directory)
        self._read_only = read_only
        # THE CREATOR'S WORKING DIRECTORY, recorded at birth beside the created-at
        # sidecar (``creation.CWD_RECORD_NAME``). Only the session factory knows it
        # (``build_session``'s ``effective_cwd``); every other constructor passes
        # nothing and records nothing. Kept on the object because a deferred
        # (speculative) transcript materialises its directory only at the first
        # append, which is where the second birth write below runs.
        self._birth_cwd = cwd
        # ``defer_materialise`` is what makes a speculative runtime leave
        # nothing behind: a viewer's first keystroke warms a runtime BEFORE
        # the user has committed to a message, and an abandoned draft must not
        # cost a directory on disk. Deferring is safe because the append path
        # already recreates a vanished directory (see ``rebuild`` in
        # ``_append``) — it has to, since another process's sweep can remove a
        # still-empty session directory underneath a live session. So the
        # eager mkdir here was never the thing that made writes work; it only
        # made the directory exist earlier than any write needed it.
        #
        # The flag is NOT sticky: the first real append materialises the
        # directory through that same self-healing path, after which this
        # object behaves identically to an eagerly-materialised one.
        self._writer_lock_held = False
        if not defer_materialise and not read_only:
            self.directory.mkdir(parents=True, exist_ok=True)
        if read_only:
            # No lock and no restore: rows come from the bounded cache
            # (``compression.transcript_for_read``), which is what keeps a read
            # from rewriting the store. ``read_only=True`` is passed THROUGH:
            # without it the resolver's last resort is ``restore_for_write``,
            # which publishes the plain file back into the store without the
            # lock — a viewing device would silently undo the compression, on
            # the very device whose cache-miss path is a full disk. An archive
            # this build cannot decode (or cannot copy for want of space) raises
            # the resolver's typed error here rather than loading an empty
            # conversation — the same honesty the writer path gets below.
            resolved = compression.transcript_for_read(self.directory, read_only=True)
            self.path = resolved if resolved is not None else self.directory / TRANSCRIPT_FILENAME
        else:
            self.path = self.directory / TRANSCRIPT_FILENAME
        # THE WRITER LOCK, held for this object's whole lifetime, and taken
        # BEFORE the first read or create.
        #
        # Why the lock comes first: a compressed transcript is the LIVE copy of
        # the conversation, and the compression pass takes this same lock
        # non-blocking before it touches a session. A writer that opened the
        # plain path without it could read an empty directory while an archive
        # held the whole body, or create a fresh empty file that shadows it.
        # Holding it is also the statement the compressor tests: this session is
        # in use, so its transcript is not rewritten under a live writer.
        #
        # ``restore_for_write`` is unconditional on an existing directory: it is
        # a no-op when the plain file is present, and a verified in-place restore
        # when an archive is. Reading before restoring is the one ordering that
        # can turn a compressed session into an empty one.
        if not read_only and self.directory.is_dir():
            # BOUNDED WAIT, not a single try: the lock's other holder can be the
            # COMPRESSOR, and the loser of that race silently loses the
            # conversation. The compressor publishes its archive and unlinks the
            # plain file after the restore below looked and found the plain file
            # present; this runtime would then append to a fresh empty file that
            # every reader prefers over the archive holding the real history. A
            # single-session compress takes well under a second, so a few
            # seconds of waiting closes the realistic window.
            #
            # Still bounded, and still proceed-with-a-warning when it expires:
            # the remaining holder then is a second real runtime, which is the
            # harness's documented two-writer hazard (``resume.live_runtime_pid``
            # exists so a second front end attaches instead of opening another
            # writer) — not something a longer wait resolves, and refusing here
            # would turn a transient contention into a session that cannot open.
            self._writer_lock_held = compression.acquire_writer(
                self.directory, wait_s=compression.WRITER_LOCK_WAIT_S
            )
            if not self._writer_lock_held:
                logger.warning(
                    "transcript: %s stayed locked for %.1fs; opening WITHOUT the "
                    "writer lock (a second runtime holds it)",
                    self.directory,
                    compression.WRITER_LOCK_WAIT_S,
                )
            if not compression.restore_for_write(self.directory):
                # An archive that EXISTS but cannot be made readable must fail
                # this open, not load zero rows: a live runtime over an empty
                # conversation reads as "this session lost its history" and only
                # the next append would say otherwise (review m4). Same class of
                # fact as a byte-corrupt plain journal, which already raises.
                error = compression.unreadable_archive_error(self.directory)
                if error is not None:
                    self.close()
                    raise error
        # Claims can precreate the directory; the journal distinguishes a legacy
        # conversation from new work. Keep birth in memory across directory loss.
        self._created_at = session_created_at(self.directory) if self.path.exists() else None
        if not defer_materialise and not read_only:
            self._created_at = ensure_session_created_at(
                self.directory, self._created_at if self._created_at is not None else time.time()
            )
            # Write-once (``source="birth"``): an existing record is the creator's or
            # a runtime's later one, and a reopen from another folder must not win.
            # An idle exec/TUI session has no other durable cwd record, which is how
            # a move left its worktree behind (``mobility._session_cwd_at``).
            record_session_cwd(self.directory, self._birth_cwd, source="birth")
        self._lock = asyncio.Lock()
        self._entries: list[TranscriptEntry] = []
        # Paging tokens survive appends, but not a replay-changing mutation or
        # a new runtime. The signing key never leaves this resident transcript.
        self._history_generation = 0
        self._history_page_key = os.urandom(32)
        self._display_window_cache: _DisplayWindowCache | None = None
        #: Memo for the audit pager's hoisted-turn lookup, keyed by
        #: ``_history_generation``. See ``history_window._hoisted_turn_ids``:
        #: the answer costs a filtered whole-journal scan and is asked once per
        #: audit page, so it is cached rather than recomputed per scroll.
        self._audit_hoisted_cache: tuple[int, frozenset[str]] | None = None
        # Derived indexes only describe durable rows. They are updated after
        # fsync, rebuilt after a file fold, and never published from a worker.
        self._entry_ids: set[str] = set()
        self._latest_by_type: dict[str, TranscriptEntry] = {}
        self._latest_custom_entries: dict[str, TranscriptEntry] = {}
        self._latest_user: TranscriptEntry | None = None
        # Command identities live beside the append-only rows that prove their
        # admission.  Replay builds this once; hot-path lookups must not scan a
        # transcript whose model-facing window may also have been compacted.
        self._admitted_command_ids: set[str] = set()
        self._admission_handlers: list[Callable[[str], None]] = []
        # Notify all row kinds only after fsync, never token-time settlement.
        self._commit_handlers: list[
            Callable[[tuple[TranscriptEntry, ...], tuple[int, int, float]], None]
        ] = []
        #: Shared content-addressed media store. Write path: image payloads
        #: are externalized to it on append. Read path: references are
        #: resolved back to inline base64 on replay, so anything downstream
        #: of :meth:`build_llm_history` sees the same ``ImageContent`` it
        #: always has. Owned by the transcript rather than passed per call
        #: because both paths need the SAME store.
        self._attachments = AttachmentStore()
        #: Bytes of superseded collapsible rows still ON DISK that this open
        #: skipped in memory (see :meth:`_collapse_superseded_on_open`): the
        #: rewrite was not ours to do (no writer lock, read-only, below the
        #: threshold) or failed. Priced into :meth:`reclaimable_bytes`, and
        #: reason enough for :meth:`compact_file` to run, which zeroes it.
        self._load_collapsed_bytes = 0
        #: True when open-time dead bytes met the 20% ratio or 64 MiB threshold
        #: (below the 50% emergency synchronous fold) so runtime can schedule an
        #: idle post-boot ``compact_file()``.
        self._needs_idle_compact = False
        #: True when a warm prefix cache hit observed a newer compaction inside
        #: the appended suffix so runtime can refresh the sidecar off-loop.
        self._prefix_cache_stale = False
        #: Cached first positive ``usage.context_tokens`` across the full journal
        #: (O(1) replacement for ``all_usage_rows()`` during pre-turn sweeps).
        self._first_context_tokens = 0
        #: The rows BEFORE the resident suffix, or ``None`` when every row is
        #: resident (no compaction, a lockless/read-only open, an unresolvable
        #: anchor). See :class:`_PrefixSink` and :meth:`entries`.
        self._prefix: _PrefixSink | None = None
        #: Background daemon thread persisting ``<sid>.prefix.v1.bin`` on first
        #: cold binary open; joined in :meth:`close` (never in ``__del__``).
        self._prefix_save_thread: threading.Thread | None = None
        #: Id the row at the suffix cut must carry when the cut is the anchor
        #: rather than the compaction row itself (set by ``_suffix_cut``,
        #: checked in ``_load_rows``); ``None`` when there is nothing to check.
        self._expected_cut_id: str | None = None
        #: Whether the open fold rewrote the journal (offsets then index the
        #: post-fold file, which no longer holds the skipped lines).
        self._open_folded = False
        #: How many times a caller paid a FULL re-read of the prefix from disk
        #: (:meth:`entries` / :meth:`iter_entries` on a lazy transcript). The boot
        #: tripwire: a real ``create_session(resume=...)`` must leave it at 0, and
        #: a non-zero count in production names an unmigrated full-history reader
        #: (each one is logged at INFO with its caller).
        self.full_materialisations = 0
        if self.path.exists():
            # STREAM the file rather than ``read_text().splitlines()``. The eager
            # form materialises the whole journal twice before the first row is
            # parsed — once as one decoded string, once as the list of lines —
            # which is 885 MB of traced peak (3.38x the file) and ~2.7 s on the
            # 262 MB journal on the operator's store. Iterating the handle holds
            # one row at a time, so the peak is the resident entries themselves
            # plus a single row.
            #
            # Read through an OPEN HANDLE deliberately, not by re-stat'ing the
            # path: ``compact_file`` replaces the journal with ``os.replace``,
            # and an open handle keeps the inode it opened, so a fold landing
            # mid-construction cannot splice the old file's rows and the new
            # file's rows into one entry list. A path re-read could.
            #
            # Same rows, same order, same tolerance: rows are written by
            # ``to_json`` with ``ensure_ascii`` on, so a row can never carry a
            # raw newline or any other character ``splitlines`` would break on,
            # and both forms decode strictly (a byte-corrupt journal still
            # raises, which ``read_latest_custom_entry`` documents and pins).
            #
            # SUPERSEDED COLLAPSIBLE ROWS ARE NEVER MATERIALISED. Streaming bounds
            # the copy of the file, not the rows: a journal that never ran
            # ``compact_file`` (it runs only after a prune) kept every
            # superseded checkpoint, and resident rows were 2.45x the file — see
            # :func:`_superseded_collapsible_lines` for the incident. Those rows
            # are skipped here (the list is then exactly what a prune-free
            # ``compact_file`` leaves), and an owning writer also folds them off
            # disk so the NEXT open does not pay the scan or the bytes again.
            #
            # ONE HANDLE for the scan, the fold's copy and the load (PR #4513
            # R2): the skip list is line numbers, valid only for the file they
            # were counted in. Opening the path twice let a journal replaced in
            # between have its rows skipped by another file's numbers. After a
            # fold the rows still come from this handle — the pre-fold inode,
            # whose content minus ``skip`` is byte-for-byte the new file — so no
            # number is ever applied to a file it was not counted in.
            # ``newline=""``: same line splitting as the default, endings left
            # untranslated so the fold copies bytes exactly (``json.loads``
            # ignores the trailing ``\r\n`` either way).
            #
            # SUFFIX-ONLY RESIDENCY (fleet swap pressure, 2026-11): an owning
            # writer keeps resident only the rows from the newest compaction's
            # anchor onward; older rows are parsed once here, reduced into
            # :class:`_PrefixSink` and dropped. See :meth:`_load_rows`.
            loaded_fast = False
            if self._may_load_lazily():
                loaded_fast = self._try_fast_binary_open()
            if not loaded_fast:
                with self.path.open(encoding="utf-8", newline="") as handle:
                    layout = _OpenLayout() if self._may_load_lazily() else None
                    skip = self._collapse_superseded_on_open(handle, layout)
                    cut = self._suffix_cut(layout, skip)
                    try:
                        self._load_rows(handle, skip, cut)
                    except _AnchorMoved:
                        # The anchor line did not parse to the anchor id (a torn or
                        # duplicated row the head regex could not tell apart). Rows
                        # already dropped cannot be un-dropped, so start over eagerly:
                        # the eager list is always correct.
                        self._reset_loaded_state()
                        handle.seek(0)
                        self._load_rows(handle, skip, None)
                if self._prefix is not None:
                    self._save_prefix_cache_from_path()

    # -- lifetime -----------------------------------------------------------

    def _join_prefix_save_thread(
        self, timeout_s: float = 5.0, *, cache_path: Path | None = None
    ) -> None:
        """Join any deferred prefix sidecar write before close or sync rewrite."""
        current = threading.current_thread()
        thread = getattr(self, "_prefix_save_thread", None)
        if thread is not None:
            self._prefix_save_thread = None
            if thread.is_alive() and thread is not current:
                thread.join(timeout=timeout_s)
        if cache_path is not None:
            with _PREFIX_SAVE_LOCK:
                pending = _PENDING_PREFIX_SAVES.get(cache_path)
            if pending is not None and pending is not thread and pending is not current:
                if pending.is_alive():
                    pending.join(timeout=timeout_s)

    def close(self) -> None:
        """Release this instance's hold on the session's writer lock.

        Idempotent and safe from a finaliser: the released kernel lock is what
        lets the compression pass treat the session as idle again, so a runtime
        that left it held would keep the session permanently uncompressed. The
        call never raises — ``__del__`` can run during interpreter shutdown, and
        a finaliser that raises turns a clean exit into a traceback — and the
        in-process refcount in ``compression.release_writer`` makes closing one
        of two ``Transcript`` objects on the same directory keep the lock for
        the one that is still open.
        """
        self._join_prefix_save_thread(timeout_s=5.0)
        self._release_writer_lock(finalising=False)

    def __del__(self) -> None:
        # The finaliser path, not ``close``: the GC can run this on a thread
        # that is inside ``compression.acquire_writer`` holding the writer
        # guard, and ``release_writer`` would wait on that guard forever.
        self._release_writer_lock(finalising=True)

    def _release_writer_lock(self, *, finalising: bool) -> None:
        if not getattr(self, "_writer_lock_held", False):
            return
        self._writer_lock_held = False
        try:
            if finalising:
                compression.release_writer_from_finaliser(self.directory)
            else:
                compression.release_writer(self.directory)
        except Exception:  # noqa: BLE001 — a finaliser must never raise
            logger.debug("transcript: writer lock release failed", exc_info=True)

    # -- append -------------------------------------------------------------

    def _require_writable(self) -> None:
        """Refuse a write on a read-only view, naming the directory.

        One guard for every write entry point: the append methods all funnel
        through :meth:`_append`, and compaction is the other writer. Reads on a
        read-only view are untouched.
        """
        if getattr(self, "_read_only", False):
            raise ReadOnlyTranscript(
                f"{self.directory}: this transcript was opened read-only; "
                "writes need a writer Transcript"
            )

    async def append_message(
        self,
        message: Message | CustomMessage,
        *,
        producer_command_id: str | None = None,
        preserve_mtime: bool = False,
    ) -> TranscriptEntry:
        """Append one LLM-visible message (or a custom transcript message).

        BOTH kinds persist the message's own ``id`` as the entry id (never
        mint a new one): compaction's ``first_kept_entry_id`` must be able to
        reference a custom entry that renders into LLM context.

        ``producer_command_id`` is deliberately separate from that message id.
        Hosts use message ids for several unrelated purposes, so treating every
        user row as producer admission lets imported or seeded history suppress
        a later command whose namespace happens to collide. The marker lives on
        the transcript envelope, where replay preserves it without exposing
        transport bookkeeping to either model-facing history or the UI.

        ``preserve_mtime`` REQUESTS that the file's modification time be put
        back after the durable write, so the append does not advance the
        session's activity clock. The writer honours it only when the whole
        batch is :data:`BOOKKEEPING_CUSTOM_TYPES`, and ignores it otherwise —
        see :meth:`_write_entries` for the enforcement and the window the
        restore does not cover.
        """
        entries = await self.append_messages(
            [message],
            producer_command_id=producer_command_id,
            preserve_mtime=preserve_mtime,
        )
        return entries[0]

    async def append_messages(
        self,
        messages: Sequence[Message | CustomMessage],
        *,
        producer_command_id: str | None = None,
        preserve_mtime: bool = False,
        checkpoint: dict[str, Any] | None = None,
        _file_captures: Mapping[str, Any] | None = None,
    ) -> list[TranscriptEntry]:
        """Durably commit an ordered message batch with one fsync.

        The caller owns the safe pairing boundary (assistant plus all tool
        results). Admission markers are only meaningful for a single user row;
        ordinary batches do not invent producer identities. Serialization and
        attachment writes run with the journal write off the event loop.

        ``preserve_mtime`` is forwarded to :meth:`_write_entries`, which holds
        the rule; it is opt-in so every existing call site keeps moving the
        activity clock exactly as it did.

        ``checkpoint`` rides the SAME atomic write as the pair it describes (see
        :data:`CHECKPOINT_CUSTOM_TYPE`): a busy-turn handoff must never expose a
        checkpoint whose committed batch is not yet durable, or one whose durable
        batch has no checkpoint — both are the split this argument exists to
        prevent. It is written AFTER the message rows in the batch, so a reader
        that scans backward for the newest checkpoint sees it.
        """
        if producer_command_id is not None and len(messages) != 1:
            raise ValueError("producer admission requires exactly one message")
        if not messages and checkpoint is None:
            return []

        provenance_pending: list[dict[str, Any]] = []

        def build() -> list[TranscriptEntry]:
            rows = []
            for message in messages:
                kind = CUSTOM_KIND_MESSAGE if isinstance(message, Message) else CUSTOM_KIND_CUSTOM
                payload = {"kind": kind, **encode_message_payload(message, self._attachments)}
                if producer_command_id is not None:
                    payload["producer_command_id"] = producer_command_id
                rows.append(
                    _message_entry(
                        message.id,
                        time.time(),
                        ENTRY_MESSAGE,
                        payload,
                        message,
                        directory=self.directory,
                        cwd="",
                    )
                )
            if _file_captures is not None:
                rows = _normalize_native_provenance_rows(rows)
            if checkpoint is not None:
                rows.append(
                    TranscriptEntry(
                        uuid.uuid4().hex,
                        time.time(),
                        ENTRY_CUSTOM,
                        {"custom_type": CHECKPOINT_CUSTOM_TYPE, "details": checkpoint},
                    )
                )
            if _file_captures:
                # Only sealed native tickets can add receipts. Generic/imported
                # commits keep their exact old row builder and cannot issue.
                from local_operator.session.file_provenance import prepare_batch

                rows, pending = prepare_batch(self, rows, _file_captures)
                provenance_pending.extend(pending)
            return rows

        def finish(rows: list[TranscriptEntry], source: tuple[int, int, float]) -> None:
            if provenance_pending:
                from local_operator.session.file_provenance import finish_batch

                finish_batch(self, rows, provenance_pending, end=source[1])

        return await self._commit(
            build, preserve_mtime=preserve_mtime, _file_finish=finish if _file_captures else None
        )

    async def append_batch(
        self,
        items: Sequence[
            tuple[str, dict[str, Any]]
            | tuple[str, dict[str, Any], str | None]
            | Message
            | CustomMessage
        ],
        *,
        producer_command_id: str | None = None,
        preserve_mtime: bool = False,
        _file_captures: Mapping[str, Any] | None = None,
    ) -> list[TranscriptEntry]:
        """Durably commit mixed custom bookkeeping + message rows in ONE ``fsync``.

        Preserves exact caller ordering (e.g. ``attention_started`` strictly
        before the user message row) while cutting admission durability from 2
        fsyncs to 1 and avoiding orphaned ``attention_started`` rows if user
        message validation/encoding raises.

        ``_file_captures`` is the same provenance-binding argument
        :meth:`append_messages` takes, on the same worker/finish boundary: a
        message row admitted with a capture ticket must be able to ride the
        SAME batch as the custom marker ahead of it. Without it every attended
        prompt (whose admission always binds a ticket, even an empty one) fell
        back to two commits — the ``attention_started`` marker and the user row
        an fsync apart, measured at 1.12 s on a loaded host (2026-12-30).
        """
        if not items:
            return []
        msg_count = sum(1 for item in items if isinstance(item, (Message, CustomMessage)))
        if producer_command_id is not None and msg_count != 1:
            raise ValueError("producer admission requires exactly one message")

        provenance_pending: list[dict[str, Any]] = []

        def build() -> list[TranscriptEntry]:
            now = time.time()
            rows: list[TranscriptEntry] = []
            for item in items:
                if isinstance(item, (Message, CustomMessage)):
                    kind = CUSTOM_KIND_MESSAGE if isinstance(item, Message) else CUSTOM_KIND_CUSTOM
                    payload = {"kind": kind, **encode_message_payload(item, self._attachments)}
                    if producer_command_id is not None:
                        payload["producer_command_id"] = producer_command_id
                    rows.append(
                        _message_entry(
                            item.id,
                            now,
                            ENTRY_MESSAGE,
                            payload,
                            item,
                            directory=self.directory,
                            cwd="",
                        )
                    )
                else:
                    custom_type = item[0]
                    details = item[1]
                    entry_id = item[2] if len(item) == 3 else None
                    rows.append(
                        TranscriptEntry(
                            entry_id or uuid.uuid4().hex,
                            now,
                            ENTRY_CUSTOM,
                            {"custom_type": custom_type, "details": details},
                        )
                    )
            if _file_captures is not None:
                rows = _normalize_native_provenance_rows(rows)
            if _file_captures:
                # Only sealed native tickets can add receipts. Generic/imported
                # commits keep their exact old row builder and cannot issue.
                from local_operator.session.file_provenance import prepare_batch

                rows, pending = prepare_batch(self, rows, _file_captures)
                provenance_pending.extend(pending)
            return rows

        def finish(rows: list[TranscriptEntry], source: tuple[int, int, float]) -> None:
            if provenance_pending:
                from local_operator.session.file_provenance import finish_batch

                finish_batch(self, rows, provenance_pending, end=source[1])

        return await self._commit(
            build, preserve_mtime=preserve_mtime, _file_finish=finish if _file_captures else None
        )

    async def append_imported(
        self,
        entries: Sequence[TranscriptEntry],
        *,
        messages: Mapping[str, Message | CustomMessage] | None = None,
    ) -> list[TranscriptEntry]:
        """Commit pre-built imported rows with their SOURCE timestamps.

        Why this exists instead of ``append_message``: the live append path
        stamps ``time.time()``, and an imported conversation whose every row
        claims the import moment loses its real chronology, its per-turn cost
        history and any later "what happened when" query. Here the caller owns
        both the entry id and the timestamp; this method only validates and
        publishes.

        ``messages`` re-encodes message rows through ``encode_message_payload``
        against THIS transcript's attachment store, so inline base64 leaves the
        row and the bytes live once in the content-addressed store. An entry
        without a matching message keeps its payload verbatim (compaction and
        custom rows).

        Validation is deliberately strict and runs BEFORE the write: duplicate
        ids (inside the batch or against committed rows), an unknown entry
        type, a non-finite timestamp, or a compaction anchor absent from both
        this batch and the existing journal is a programming error that would
        otherwise produce a transcript replay can silently misread. An anchor
        LATER in the same batch is legal — imported rows are written archive
        first, compaction marker after — so the known-id set is the union, not
        just the committed prefix.
        """
        incoming = list(entries)
        if not incoming:
            return []
        ids = [entry.id for entry in incoming]
        if len(set(ids)) != len(ids):
            raise ValueError("imported batch contains duplicate entry ids")
        all_ids = self.entry_ids()
        known = all_ids | set(ids)
        existing = all_ids.intersection(ids)
        if existing:
            raise ValueError(f"imported entry ids already committed: {sorted(existing)[:3]}")
        for entry in incoming:
            if entry.type not in (ENTRY_MESSAGE, ENTRY_COMPACTION, ENTRY_CUSTOM):
                raise ValueError(f"unsupported imported entry type: {entry.type}")
            if not math.isfinite(entry.ts) or entry.ts < 0:
                raise ValueError("imported entry timestamp must be finite and non-negative")
            if entry.type == ENTRY_COMPACTION:
                anchor = str(entry.payload.get("first_kept_entry_id") or "")
                if not anchor or anchor not in known:
                    raise ValueError(
                        "compaction anchor must exist in the imported batch or transcript"
                    )

        supplied = messages or {}
        for entry in incoming:
            if entry.type == ENTRY_MESSAGE and entry.id not in supplied:
                raise ValueError("every imported message entry must carry its Message")
        for entry_id, message in supplied.items():
            if entry_id not in set(ids):
                raise ValueError("a supplied message does not match any imported entry")
            if message.id != entry_id:
                raise ValueError("message id must equal its transcript entry id")
            if not isinstance(message, (Message, CustomMessage)):
                raise ValueError("imported messages must be Message or CustomMessage")

        def build() -> list[TranscriptEntry]:
            rows: list[TranscriptEntry] = []
            for entry in incoming:
                message = supplied.get(entry.id)
                if message is None:
                    rows.append(entry)
                    continue
                kind = CUSTOM_KIND_MESSAGE if isinstance(message, Message) else CUSTOM_KIND_CUSTOM
                payload = {
                    "kind": kind,
                    **encode_message_payload(message, self._attachments),
                }
                rows.append(
                    _message_entry(
                        entry.id,
                        entry.ts,
                        entry.type,
                        payload,
                        message,
                        directory=self.directory,
                        cwd="",
                    )
                )
            return rows

        return await self._commit(build)

    async def append_compaction(
        self,
        summary: str,
        first_kept_entry_id: str,
        tokens_before: int,
        preserve_data: dict[str, Any] | None = None,
        preserved_user_turns: list[dict[str, str]] | None = None,
        preserved_turns_cap: int | None = None,
        preserved_turns_dropped: int = 0,
        preserved_turns_shed: int = 0,
        carried_asks: list[dict[str, Any]] | None = None,
        carried_decisions: list[dict[str, Any]] | None = None,
        resume_card: dict[str, Any] | None = None,
        trigger: str | None = None,
    ) -> TranscriptEntry:
        """Record a compaction marker. Replay treats the LATEST one as the
        boundary: summary marker + entries from ``first_kept_entry_id`` on.

        ``preserve_data`` carries strategy-specific replay payloads (e.g.
        ``{"snapcompact": Archive.model_dump()}``) that replay renders back
        into LLM context instead of plain text.

        ``preserved_user_turns`` carries the VERBATIM text of every
        user-authored turn that fell into the summarized partition, so replay
        can re-inject them unparaphrased between the marker and the kept
        window. This is the structural half of "never summarize a user turn":
        a summarizer paraphrases, and a paraphrased constraint is how an agent
        later does the forbidden thing, so the user's own words must survive a
        compaction byte for byte rather than as a best-effort summary clause.
        Replay reconstructs ``[marker, *preserved_user_turns, *kept]`` — the
        contiguous-suffix replay (``first_kept_entry_id`` onward) alone would
        drop these turns on the next resume, since they sit BEFORE the cut in
        the transcript, so they have to ride the marker payload instead.

        ``preserved_turns_cap`` records the token bound the WRITING pass
        applied to that block. Replay re-applies the same figure rather than
        recomputing one, which is what keeps a resumed context byte-identical
        to the live context it resumed from: the cap depends on the session's
        ``keep_recent_tokens`` and model window, neither of which replay can
        see. A record written before this field existed replays under
        ``DEFAULT_PRESERVED_TURN_CAP`` instead, so an already-poisoned session
        heals on resume rather than carrying its unbounded block forward.

        ``preserved_turns_dropped`` / ``preserved_turns_shed`` are the running
        totals of GENUINE turns evicted and harness injections shed, kept apart
        because they mean opposite things to the operator. Replay renders the
        elision notice from these numbers rather than storing the notice as a
        turn: when it WAS a stored turn, the persist path journalled it inside
        the replayed suffix and each pass re-counted it, doubling the reported
        figure on every resume.

        ``carried_asks`` / ``carried_decisions`` are the pass's COUNT-bounded
        retention tiers: the asks still waiting on the operator and the most
        recently created decision facts. They ride the marker rather than the
        verbatim user-turn block because that block is token-capped with
        oldest-first eviction, and a still-blocked question must never lose a
        slot to newer chatter. Both lists are OPTIONAL and additive: a record
        without them (every record written before this existed) replays with no
        carried tier, which is the old behaviour. Re-reading live state on every
        pass is the writer's job — this method only stores what it was handed.

        ``resume_card`` is the stored card a ``compaction.resume_replay =
        "card"`` pass built (:mod:`local_operator.compaction.resume_card`). Its
        presence is what switches THIS record's context replay to card mode.
        """
        payload: dict[str, Any] = {
            "summary": summary,
            "first_kept_entry_id": first_kept_entry_id,
            "tokens_before": tokens_before,
        }
        if preserve_data is not None:
            payload["preserve_data"] = preserve_data
        if preserved_user_turns:
            payload["preserved_user_turns"] = preserved_user_turns
            if preserved_turns_cap is not None:
                payload["preserved_turns_cap"] = preserved_turns_cap
        # Recorded even with an empty block: the counts describe turns that are
        # NO LONGER in it, so gating them on the block being non-empty would
        # drop the elision record exactly when everything had been evicted.
        if preserved_turns_dropped > 0:
            payload["preserved_turns_dropped"] = preserved_turns_dropped
        if preserved_turns_shed > 0:
            payload["preserved_turns_shed"] = preserved_turns_shed
        # Omitted rather than spelled as empty lists: "nothing to carry" and
        # "this record predates the tier" must read the same on replay.
        if carried_asks:
            payload["carried_asks"] = carried_asks
        if carried_decisions:
            payload["carried_decisions"] = carried_decisions
        # Written only by a card-mode pass, so a default-mode record is
        # byte-identical to one written before the card existed (#3448).
        if resume_card is not None:
            payload["resume_card"] = resume_card
        # Only non-default triggers are spelled (today: ``"idle"``), for the
        # same byte-identity reason: a size or manual pass writes the record
        # it always wrote. The idle pass's measured after-size rides its
        # ``compaction_idle_pass`` custom row, because it is only known after
        # this marker is committed.
        if trigger:
            payload["trigger"] = trigger
        return await self._append(ENTRY_COMPACTION, payload)

    async def append_custom(
        self,
        custom_type: str,
        details: dict[str, Any],
        *,
        preserve_mtime: bool = False,
        entry_id: str | None = None,
    ) -> TranscriptEntry:
        """Append a host bookkeeping entry (wake schedules, checkpoints, …).

        Custom entries never enter LLM context. ``preserve_mtime`` forwards the
        bookkeeping request to the write path (it is still validated there
        against :data:`BOOKKEEPING_CUSTOM_TYPES`): the per-session spend record
        must not move the activity clock, or a live session appending one per
        provider call would keep re-ranking itself as freshly worked.
        """
        return await self._append(
            ENTRY_CUSTOM,
            {"custom_type": custom_type, "details": details},
            entry_id=entry_id,
            preserve_mtime=preserve_mtime,
        )

    async def append_prune(
        self,
        target_entry_id: str,
        notice: str,
        *,
        replacement: Message | None = None,
        tool_calls_arguments: Mapping[str, dict[str, Any]] | None = None,
        entry_id: str | None = None,
    ) -> TranscriptEntry:
        """Journal that compaction blanked a tool result or compacted assistant tool-call args.

        Without this the transcript and the live context disagree the moment
        pruning fires: the session drops a 12 KB tool output or verbose
        historical tool-call arguments down to a short stub, then a resume
        replays the original payload back in and the resumed turn costs more
        tokens than the turn it resumed from. Journalling instead of rewriting
        the row keeps the store append-only on the hot path; :meth:`compact_file`
        folds the journal in later, off the hot path.
        """
        if replacement is not None and tool_calls_arguments is not None:
            raise ValueError("cannot combine replacement and tool_calls_arguments")
        if tool_calls_arguments is not None:
            cleaned_args: dict[str, dict[str, Any]] = {}
            for call_id, args in tool_calls_arguments.items():
                if not isinstance(call_id, str) or not call_id or not isinstance(args, dict):
                    raise ValueError(
                        "tool_calls_arguments must map non-empty call ids to argument dicts"
                    )
                cleaned_args[call_id] = dict(args)
            if not cleaned_args:
                raise ValueError("tool_calls_arguments must not be empty")
            target = next((row for row in self._entries if row.id == target_entry_id), None)
            if target is None and self._prefix is not None:
                position = self._prefix.positions.get(target_entry_id)
                if position is not None:
                    target = self._read_prefix_rows(position, position + 1)[0]
            if target is not None and target.payload.get("role") != "assistant":
                raise ValueError("tool_calls_arguments prune must target an assistant message")
            # Store under "replacement" without "role": "tool" or "notice" so
            # pre-Gen-31 builds cleanly treat it as a safe no-op.
            payload: dict[str, Any] = {
                "target": target_entry_id,
                "replacement": {
                    "kind": "tool_calls_arguments",
                    "tool_calls_arguments": cleaned_args,
                },
            }
            return await self._append(ENTRY_PRUNE, payload, entry_id=entry_id)

        payload = {"target": target_entry_id, "notice": notice}
        if replacement is not None:
            # Continuations replace a queued result, not its call or identity.
            # Reuse the append-only overlay so forks/readers never see a second
            # orphan tool result or a half-rewritten conversation.
            target = next((row for row in self._entries if row.id == target_entry_id), None)
            if target is None and self._prefix is not None:
                position = self._prefix.positions.get(target_entry_id)
                if position is not None:
                    target = self._read_prefix_rows(position, position + 1)[0]
            if target is None:
                raise StopIteration
            if (
                target.payload.get("role") != "tool"
                or replacement.role != "tool"
                or target.payload.get("tool_call_id") != replacement.tool_call_id
                or target.payload.get("tool_name") != replacement.tool_name
            ):
                raise ValueError("a result replacement must preserve its tool identity")
            payload["replacement"] = {
                "kind": CUSTOM_KIND_MESSAGE,
                **encode_message_payload(replacement, self._attachments),
            }
        return await self._append(ENTRY_PRUNE, payload, entry_id=entry_id)

    async def _append(
        self,
        type: str,
        payload: dict[str, Any],
        entry_id: str | None = None,
        *,
        preserve_mtime: bool = False,
    ) -> TranscriptEntry:
        entry = TranscriptEntry(entry_id or uuid.uuid4().hex, time.time(), type, payload)
        self._require_writable()
        return (await self._commit(lambda: [entry], preserve_mtime=preserve_mtime))[0]

    async def _commit(
        self,
        build: Callable[[], list[TranscriptEntry]],
        *,
        preserve_mtime: bool = False,
        _file_finish: Callable[[list[TranscriptEntry], tuple[int, int, float]], None] | None = None,
    ) -> list[TranscriptEntry]:
        """Serialize writes and acknowledge only after durable publication.

        A cancelled coroutine cannot cancel a running filesystem syscall.
        Shield the worker and KEEP the ordering lock until it settles, then
        publish its committed rows before propagating cancellation. Otherwise
        a successor can race a still-running write, or a retry can omit rows
        that reached disk. Callers must await this boundary before exposing a
        message to a model/fork; notably Session's aside drain does so too.
        """
        self._require_writable()
        async with self._lock:

            def write() -> tuple[list[TranscriptEntry], tuple[int, int, float]]:
                rows = build()
                # Stamp only new commits, never replay or rewrites: the copied
                # prefix stays byte-identical, and compaction cannot turn old
                # purchases into local ones. Keep the tag outside model/tool
                # details and don't mutate callers' prebuilt import rows.
                if self.spend_boundary is not None:
                    rows = [
                        replace(
                            row, payload={**row.payload, "spend_session_id": self.directory.name}
                        )
                        for row in rows
                    ]
                source = self._write_entries(rows, preserve_mtime=preserve_mtime)
                if _file_finish is not None:
                    # Same worker/shield/order lock: cancellation cannot expose
                    # an unlogged proof or abandon finalization halfway through.
                    _file_finish(rows, source)
                return rows, source

            worker = asyncio.create_task(asyncio.to_thread(write))
            cancelled = False
            while True:
                try:
                    rows, source = await asyncio.shield(worker)
                    break
                except asyncio.CancelledError:
                    cancelled = True
                    if worker.done():
                        rows, source = worker.result()
                        break
            for entry in rows:
                self._entries.append(entry)
                self._index_entry(entry)
                command_id = _admitted_command_id(entry)
                if command_id is not None:
                    self._admitted_command_ids.add(command_id)
                    for handler in list(self._admission_handlers):
                        try:
                            handler(command_id)
                        except Exception:  # noqa: BLE001 - observers cannot undo durability
                            logger.exception("transcript admission handler failed")
            if rows and source is not None:
                for handler in list(self._commit_handlers):
                    try:
                        handler(tuple(rows), source)
                    except Exception:  # noqa: BLE001 - observers cannot undo durability
                        logger.exception("transcript commit handler failed")
            if cancelled:
                raise asyncio.CancelledError
            return rows

    def _suffix_replays_cut(self, through_id: str) -> bool:
        """Whether replay cut at ``through_id`` reads only resident rows.

        Not merely "the cut row is resident": replay slices at the cut FIRST,
        so a cut between the anchor and the newest compaction row drops that
        compaction, and the governing boundary becomes an older compaction (or
        none: row 0) whose kept window lies in the dropped prefix. The suffix
        answers only when the sliced resident rows still hold a compaction
        whose cut resolves among them — exactly ``context_cut_index``'s rule.
        """
        index = next(
            (i for i in range(len(self._entries) - 1, -1, -1) if self._entries[i].id == through_id),
            None,
        )
        if index is None:
            # Not resident: either in the prefix (needs it) or unknown (the full
            # read raises the same "no longer retained" error eager does).
            return False
        sliced = self._entries[: index + 1]
        compaction = next((row for row in reversed(sliced) if row.type == ENTRY_COMPACTION), None)
        if compaction is None:
            return False
        first_kept = compaction.payload.get("first_kept_entry_id")
        return first_kept is None or any(row.id == first_kept for row in sliced)

    def _fork_rows(self, through_entry_id: str | None) -> list[TranscriptEntry]:
        """The rows the fork rule is evaluated over (I8).

        A cut in the resident suffix (or no cut) needs only the suffix: the
        suffix starts at the newest anchor, so the governing compaction is the
        newest one and every row the rule inspects after the cut is resident —
        identical to the eager answer. A cut in the dropped prefix needs the
        whole journal, read back once (counted; off-loop under the lock).
        """
        if (
            self._prefix is not None
            and through_entry_id is not None
            and through_entry_id in self._prefix.positions
            and not any(row.id == through_entry_id for row in self._entries)
        ):
            return self.entries()
        return self._entries

    def _fork_governing_compaction(
        self, through_entry_id: str | None, rows: Sequence[TranscriptEntry] | None = None
    ) -> TranscriptEntry | None:
        """The compaction whose summary a fork's child replays, if any.

        THE ONE PLACE THE CUT/COMPACTION RULE LIVES; ``fork_snapshot``'s
        docstring states it. The governing compaction is the NEWEST compaction
        whose ANCHOR (``first_kept_entry_id``) sits at-or-before the cut — not
        the newest compaction ROW at-or-before it, which is the distinction that
        makes a cut inside the kept window legal: a compaction is written after
        the window it preserves, so its row usually sits AFTER any point in that
        window while its anchor sits before it.

        ``None`` while compactions EXIST therefore means "this cut is before
        every anchor", which ``fork_snapshot`` refuses; ``None`` with no
        compactions means the conversation has none.
        """
        if rows is None:
            rows = self._fork_rows(through_entry_id)
        compactions = [row for row in rows if row.type == ENTRY_COMPACTION]
        if not compactions:
            return None
        if through_entry_id is None:
            return compactions[-1]
        index_of = {row.id: position for position, row in enumerate(rows)}
        cut_index = index_of.get(through_entry_id)
        if cut_index is None:
            return None
        for row in reversed(compactions):
            # An unresolvable anchor (a row this journal no longer holds) is read
            # as "after the cut": the conservative side, and the only one that
            # cannot produce a child replaying summarized-away rows.
            anchor = index_of.get(str(row.payload.get("first_kept_entry_id", "")))
            if anchor is not None and anchor <= cut_index:
                return row
        return None

    async def fork_snapshot(
        self,
        *,
        message: str = "",
        is_compacting: Callable[[], bool] = lambda: False,
        side: SideSnapshot | None = None,
        through_entry_id: str | None = None,
    ) -> tuple[str, bool, str | None]:
        """Copy a committed transcript without racing append or file compaction.

        The runtime, not a viewer's cache, defines this boundary. Cancellation of
        a waiter cannot stop a filesystem copy, so retain the same ordering lock
        as `_commit` until the worker settles, even after repeated cancellation.
        The returned fork excludes live messages not yet durably committed.

        ``through_entry_id`` names the transcript entry the copy must STOP at:
        the child keeps the committed, paired prefix AT-OR-BEFORE that entry and
        loses every conversation row after it — "fork the conversation from that
        point on". It is the same copy either way, so the parent is untouched
        whether or not a cut point is named.

        Returns ``(fork_id, omitted, landed_entry_id)``. ``landed_entry_id`` is
        the conversation row the child's copy ACTUALLY stops at, which is the
        named entry unless the cut landed at-or-before an unfinished tool batch;
        it is ``None`` when nothing was retained, and it is what lets a caller
        tell the user the fork started one message earlier than they pointed.

        **THE COMPACTION RULE — the one place it is stated.** A cut is legal
        at-or-after the ANCHOR (``first_kept_entry_id``) of the newest
        compaction whose anchor is at-or-before it, and the child then replays
        the parent's compacted view truncated there: that summary, then the rows
        from its anchor. A cut BEFORE every anchor is REFUSED, because the child
        could only replay history the parent had already summarized away — the
        context the compaction exists to drop.

        What the child keeps, precisely:

        * every conversation row up to the cut, minus whatever the unpaired-tail
          trim drops (a cut never splits a call from its results);
        * the GOVERNING compaction's marker row, retained even when its own row
          sits after the cut — which is the ordinary case, because a compaction
          is written after the kept window it preserves. It is the boundary
          record of the retained prefix, not a conversation row, so "everything
          after the cut is not copied" is a rule about the CONVERSATION;
        * every other journal row (prune, custom) wholesale, and every compaction
          row BEFORE the governing one, which replay cannot reach;
        * and NOT any compaction row AFTER the governing one: replay reads the
          LAST marker it finds, so a later one would take the child's history
          back past its own cut.
        """
        from local_operator.fork import fork_session
        from local_operator.session.errors import ForkRefused
        from local_operator.session.session import _paired_prefix

        async with self._lock:
            if is_compacting():
                raise ForkRefused(reason="history_rewriting")
            if through_entry_id is not None and not self.has_entry(through_entry_id):
                # An UNKNOWN id must refuse rather than fall through: replay's
                # own ``through_id`` leaves the journal untouched when it finds
                # no such row, so an id from another session (or a stale view)
                # would fork the WHOLE conversation — the one failure here that
                # produces extra content instead of an error.
                raise ForkRefused(reason="entry_unknown")

            def copy_snapshot() -> tuple[str, bool, str | None]:
                # Replay resolves attachments and can traverse a long history.
                # It belongs off-loop with the copy, under the same writer lock,
                # or /fork would freeze the UI and the original tool it preserves.
                history = self.build_llm_history()
                cut = (
                    history
                    if through_entry_id is None
                    else self.build_llm_history(through_id=through_entry_id)
                )
                # ``strict`` is the whole discipline of a cut. The paired prefix
                # is the longest prefix the child's first request may replay, so
                # a cut aimed INSIDE an unfinished tool batch lands at-or-before
                # that batch (the same exclusion the live journal tail gets)
                # instead of truncating a call away from its results.
                paired = _paired_prefix(cut, strict=True)
                retained = {item.id for item in paired}
                # Measured against the FULL history, never against ``cut``: every
                # conversation row after the cut point is excluded, together with
                # the rows the cut itself dropped.
                excluded = {item.id for item in history if item.id not in retained}
                rows = self._fork_rows(through_entry_id)
                compactions = [row for row in rows if row.type == ENTRY_COMPACTION]
                governing = self._fork_governing_compaction(through_entry_id, rows)
                if compactions and governing is None:
                    # Only reachable WITH a cut point: no anchor is at-or-before
                    # it, so the child's whole history would be rows the parent
                    # had summarized away. Refuse BEFORE allocating a fork.
                    raise ForkRefused(reason="before_anchor")
                if governing is not None:
                    anchor = str(governing.payload.get("first_kept_entry_id", ""))
                    if anchor in excluded:
                        # Canonical replay falls back to full history if its
                        # latest anchor disappears, so a child that kept this
                        # marker without the anchor would replay from row 0 — the
                        # summarized context resurrected. The anchor gets dropped
                        # here only by the unpaired-tail trim: an anchor at-or-.
                        # before the cut is retained by construction.
                        raise ForkRefused(reason="unfinished_batch")
                    # The governing marker is the boundary record of the retained
                    # prefix, and every LATER marker must go so replay cannot
                    # outrank it (see the docstring's rule).
                    excluded.discard(governing.id)
                    later = False
                    for row in compactions:
                        if row is governing:
                            later = True
                            continue
                        if later:
                            excluded.add(row.id)
                    # THE HEAD-ROW LATCH IS COMPACTION STATE. On an Anthropic
                    # thinking wire every signed thinking block is bound to ALL
                    # content before it, including the latched head row at
                    # ``messages[0]``; the latch is re-decided only at a
                    # compaction that left no signed thinking. A row decided
                    # under a marker this child drops describes history the
                    # child does not replay: kept, it would outrank the row its
                    # retained blocks were signed under, so every request
                    # would rewrite their prefix (HTTP 400) and miss the
                    # message cache. Drop those rows; ``latest_custom`` then
                    # restores the newest surviving one, decided under the
                    # governing marker or before it.
                    dropped_markers = {row.id for row in compactions if row.id in excluded}
                    excluded.update(
                        row.id
                        for row in self._entries
                        if row.type == ENTRY_CUSTOM
                        and row.payload.get("custom_type") == INLINE_UI_HEAD_LATCH_CUSTOM_TYPE
                        and (row.payload.get("details") or {}).get("compaction_id")
                        in dropped_markers
                    )
                if through_entry_id is not None:
                    # EPISODE FACTS ARE PREFIX STATE. A ``profile_trust`` row
                    # after the cut describes conversation the child does not
                    # have -- a later owner turn's CLEAN marker would launder
                    # the child's own untrusted tail, a later taint would
                    # misdescribe a clean prefix. Drop every such row; the
                    # child rebuilds its episode from what it kept (newest
                    # retained record plus the retained rows after it).
                    last_kept = max(
                        (i for i, row in enumerate(rows) if row.id in retained),
                        default=-1,
                    )
                    excluded.update(
                        row.id
                        for i, row in enumerate(rows)
                        if i > last_kept
                        and row.type == ENTRY_CUSTOM
                        and row.payload.get("custom_type") == PROFILE_TRUST_CUSTOM_TYPE
                    )
                landed = paired[-1].id if paired else None
                fork_id = fork_session(
                    self.directory.parent.parent,
                    self.directory.name,
                    message=message,
                    exclude_entry_ids=frozenset(excluded),
                    side=replace(side, cut_entry_id=landed) if side is not None else None,
                )
                return fork_id, bool(excluded), landed

            worker = asyncio.create_task(asyncio.to_thread(copy_snapshot))
            cancelled = False
            while True:
                try:
                    result = await asyncio.shield(worker)
                    break
                except asyncio.CancelledError:
                    cancelled = True
                    if worker.done():
                        result = worker.result()
                        break
            if cancelled:
                raise asyncio.CancelledError
            return result

    def _write_entries(
        self, entries: list[TranscriptEntry], *, preserve_mtime: bool = False
    ) -> tuple[int, int, float]:
        """Worker-only durable write; no in-memory index changes before fsync.

        A vanished file must be rebuilt from committed memory, even when its
        directory still exists (append mode would silently create one row).
        A failed append rolls back to its old byte boundary; a failed rebuild
        removes its partial journal so a restart cannot admit rejected rows.

        ``preserve_mtime`` restores the file's modification time after the
        append, because this file's mtime IS the session's activity clock
        (``retention.session_activity_path``, shared with ``session.cleanup``).
        An append carrying only :data:`BOOKKEEPING_CUSTOM_TYPES` is a record
        ABOUT a session, never work IN it, so it must not rank the session as
        freshly worked: ``resume.write_session_title`` and the two scan
        sentinels (``resume._write_title_scan_sentinel``,
        ``resume._write_origin_scan_sentinel``) already stat-then-``os.utime``
        for exactly that reason, and this applies the same rule to the
        transcript.

        **The flag is a request this method validates, never an instruction it
        obeys.** :func:`_is_bookkeeping_batch` gates the restore, so a caller
        that sets it on a batch carrying a real user message gets the ordinary
        clock-advancing write: one careless call site must not be able to erase
        a turn from the picker's ranking and from ``session.cleanup``'s age.
        Both exits restore — the rollback path as well as the success path,
        because ``open("a")`` and ``os.truncate`` each stamp the file even when
        the write itself fails. Best-effort by the same contract as the sites
        above — a failed restore costs one wrong age on one picker row, while
        raising would cost the entry, and the boot-time incident is the only
        thing telling the model why its last run failed.

        **What the restore does NOT protect against:** a reader that stats the
        file in the window between the ``fsync`` and the ``os.utime`` — one
        syscall wide — observes the advanced mtime. Every stat-keyed reader
        downstream also carries the SIZE, which still changes on every append:
        ``search_index.build_index``'s ``[st_size, st_mtime, title_mtime]``
        still invalidates, ``mobile.durable.DurableFoldCache`` takes its
        ``size >`` branch first, and ``session.catalog._row_stat_key``
        carries size for the documented reason that a coarse filesystem
        timestamp can hide an append inside the same second. In-process the
        append path is serialized by ``self._lock`` (``_commit``,
        ``compact_file``), and cross-process ``resume.live_runtime_pid``
        exists so a second front end attaches to the live runtime rather than
        opening a second writer.
        """
        written: os.stat_result | None = None
        previous: os.stat_result | None = None
        append_base: os.stat_result | None = None
        appended_tail = ""
        appended_bytes = 0
        # A VANISHED PLAIN FILE WITH AN ARCHIVE BESIDE IT IS NOT A MISSING
        # JOURNAL. The rebuild below writes this object's in-memory rows over the
        # plain name; when the file went away because a compression pass replaced
        # it, that rebuild would publish a journal starting at whatever this
        # runtime happened to replay while the archive — the actual conversation
        # — sat beside it, and every reader prefers the plain name. So the
        # archive is restored first, and an archive this build cannot decode
        # REFUSES the append: a failed turn is recoverable, a shadowed
        # conversation is not.
        if not self.path.exists() and compression.archive_path(self.directory) is not None:
            if not compression.restore_for_write(self.directory):
                raise OSError(
                    f"{self.directory} holds an archived transcript this build cannot "
                    "restore; refusing to rebuild the journal from memory over it"
                )
        rebuild = not self.path.exists()
        if self._created_at is None and not rebuild:
            # Another runtime may have materialized a speculative transcript
            # before our first append. Adopt its birth for later self-healing.
            self._created_at = session_created_at(self.directory)
        if not rebuild:
            try:
                previous = self.path.stat()
            except FileNotFoundError:
                rebuild = True
            else:
                previous_size = previous.st_size
                # Off the SAME stat as the rollback boundary: the restore is
                # not worth a second syscall on a path every turn takes. The
                # flag is a REQUEST, honoured only for a batch that is wholly
                # bookkeeping — see :func:`_is_bookkeeping_batch`.
                previous_mtime = (
                    previous.st_mtime if preserve_mtime and _is_bookkeeping_batch(entries) else None
                )
                try:
                    with self.path.open("a", encoding="utf-8") as handle:
                        append_base = os.fstat(handle.fileno())
                        _keep_private(handle.fileno())
                        for entry in entries:
                            # Retain the LAST row's bytes: the selection ledger's
                            # boundary digest is otherwise a 2 MB backward read of
                            # a file this writer already holds in memory, per turn.
                            appended_tail = entry.to_json() + "\n"
                            # to_json emits ASCII, so these character lengths
                            # give the exact byte advance of the writer batch.
                            appended_bytes += len(appended_tail)
                            handle.write(appended_tail)
                        handle.flush()
                        os.fsync(handle.fileno())
                        self._restore_mtime(previous_mtime)
                        written = os.fstat(handle.fileno())
                except FileNotFoundError:
                    rebuild = True
                except BaseException:
                    # The BYTES roll back, but the clock does not roll back with
                    # them. Opening in append mode does NOT stamp the file; the
                    # ``write()`` above does, and ``os.truncate`` stamps it
                    # again even when it truncates to the identical size. So a
                    # bookkeeping append that got its bytes out and then failed
                    # at ``fsync`` still moves the mtime (measured at +24763 h
                    # on a forced fsync failure). Restore it here too, or the
                    # rollback path reintroduces the very defect the success
                    # path closes.
                    try:
                        os.truncate(self.path, previous_size)
                    except FileNotFoundError:
                        pass
                    self._restore_mtime(previous_mtime)
                    raise
        if rebuild and self._prefix is not None:
            # I4: the rebuild writes this object's RESIDENT rows, which under a
            # lazily dropped prefix are only the suffix. Publishing them would
            # be a truncated history under the session's own name; a failed
            # append is recoverable, that is not. (The legitimate rebuild is a
            # swept EMPTY directory, which never has a prefix.)
            raise OSError(
                f"{self.path}: journal vanished under a lazily-loaded prefix; "
                "refusing to rebuild a truncated history"
            )
        if rebuild:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._created_at = ensure_session_created_at(
                self.directory, self._created_at if self._created_at is not None else time.time()
            )
            # The deferred transcript's birth: same write-once record as the
            # constructor's (see there), now that the directory exists.
            record_session_cwd(self.directory, self._birth_cwd, source="birth")
            try:
                with self.path.open("w", encoding="utf-8") as handle:
                    _keep_private(handle.fileno())
                    for row in (*self._entries, *entries):
                        handle.write(row.to_json() + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    written = os.fstat(handle.fileno())
            except BaseException:
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                raise
        assert written is not None
        committed_source = written
        # Keep the writer descriptor's identity. Adopt a bookkeeping-restored
        # mtime only for that same inode/size, never a replacement file's stamp.
        try:
            current = self.path.stat()
        except OSError:
            current = written
        if (current.st_ino, current.st_size) == (written.st_ino, written.st_size):
            written = current
        # Shared by _append and append_imported, after journal fsync. A failed
        # sidecar write cannot reject committed rows; stale hints fail validation.
        from local_operator.session.tail_anchor import (
            source_stamp,
            update_selection_after_commit,
        )

        # The witness may reuse a prefix only for the descriptor that actually
        # received this batch, and never when another append advanced its end.
        previous_source = (
            append_base
            if not rebuild
            and previous is not None
            and append_base is not None
            and source_stamp(previous) == source_stamp(append_base)
            and append_base.st_size + appended_bytes == committed_source.st_size
            else None
        )
        update_selection_after_commit(
            self.directory,
            previous_source=previous_source,
            appended_end=None if rebuild else written.st_size,
            tail_row=None if rebuild else appended_tail.encode("utf-8"),
            committed_source=committed_source,
        )
        return _page_source_signature(written)

    def _restore_mtime(self, previous_mtime: float | None) -> None:
        """Put a bookkeeping append's pre-write mtime back, best-effort.

        ``None`` means the batch never earned the exemption and the clock is
        meant to move. Never raises: a failed restore costs one wrong age on one
        picker row, while propagating would cost the entry itself — and on the
        rollback path it would mask the original write failure the caller is
        about to re-raise.
        """
        if previous_mtime is None:
            return
        try:
            os.utime(self.path, (previous_mtime, previous_mtime))
        except OSError:
            logger.debug(
                "could not restore transcript mtime after a bookkeeping append",
                exc_info=True,
            )

    def _collapse_superseded_on_open(
        self, handle: TextIO, layout: _OpenLayout | None = None
    ) -> frozenset[int]:
        """Find superseded collapsible rows before loading; fold them off disk when ours.

        Returns the loader's line numbers to skip. Two outcomes, both bounded:

        * an OWNING writer (not read-only, writer lock held) with at least
          :data:`COMPACT_FILE_THRESHOLD_BYTES` to free streams a copy without
          those lines and moves it over the journal with ``os.replace`` — the same
          crash-safe dance as :meth:`_replace_file`, the same amortisation rule
          as :meth:`compact_file` — and returns nothing to skip, because the
          file now holds exactly the rows the loader should read;
        * otherwise (a viewer, a second writer without the lock, a small
          reclaim, or a rewrite that failed — ENOSPC is the realistic one, on
          the full disk this incident produced) the rows stay on disk and are
          only skipped in memory. That list is the one a prune-free
          ``compact_file`` would leave, and the same method later takes the
          bytes off disk (``_load_collapsed_bytes`` makes it run).

        Never weaker than before: a scan or decode error propagates exactly as
        the loader's own read would have raised it.

        Returns with ``handle`` rewound to the start, and the returned numbers
        index THAT handle's lines (the caller loads from it): see R2 in
        ``__init__``. Even after a successful fold the skip list is returned,
        because the caller still reads the pre-fold inode.

        SOLE OWNERSHIP, not a share of the lock (PR #4513 Q1): the writer lock
        is refcounted per process, so a second in-process ``Transcript`` on the
        same directory — the parent's peek of a running in-process subagent —
        also "holds" it while the child is appending. A fold there copied the
        file, then replaced it over rows the child appended meanwhile (QA lost
        2 and 7 of 20). So the fold needs this open to be the ONLY holder in the
        process, checked here and again right before the rename
        (:meth:`_rewrite_without_lines`); any other open takes the lockless
        path and skips in memory.
        """
        # Two-argument form only when indexing: keeps the one-argument call
        # shape existing tests patch for the eager/read-only path.
        skip, dead_bytes = (
            _superseded_collapsible_lines(handle)
            if layout is None
            else _superseded_collapsible_lines(handle, layout)
        )
        handle.seek(0)
        if not skip:
            return frozenset()
        file_size = os.fstat(handle.fileno()).st_size
        policy = _open_fold_policy(dead_bytes, file_size)
        if (
            policy == "immediate"
            and not self._read_only
            and self._writer_lock_held
            and self._sole_writer()
        ):
            try:
                folded = self._rewrite_without_lines(handle, skip)
            except OSError as exc:
                handle.seek(0)
                folded = False
                logger.warning(
                    "transcript: could not fold %d superseded rows (%d bytes) out of %s "
                    "on open (%s); skipping them in memory instead",
                    len(skip),
                    dead_bytes,
                    self.path,
                    exc,
                )
            else:
                handle.seek(0)
                if not folded:
                    logger.info(
                        "transcript: another holder of %s appeared mid-fold; "
                        "skipping superseded rows in memory instead",
                        self.path,
                    )
                else:
                    logger.info(
                        "transcript: folded %d superseded rows (%d bytes) out of %s on open",
                        len(skip),
                        dead_bytes,
                        self.path,
                    )
                    # The rows are off disk; the skip list still applies to the
                    # handle the caller loads from (the pre-fold inode).
                    self._open_folded = True
                    return skip
        if policy == "defer":
            self._needs_idle_compact = True
        self._load_collapsed_bytes = dead_bytes
        return skip

    def _save_prefix_cache_from_path(self) -> None:
        from local_operator.session import prefix_cache

        sink = self._prefix
        if sink is None:
            return
        cache_path = prefix_cache.cache_path_for_session_dir(self.directory)
        if cache_path is None:
            return
        self._join_prefix_save_thread(timeout_s=5.0, cache_path=cache_path)
        try:
            with self.path.open("rb") as fh:
                st = os.fstat(fh.fileno())
                if (st.st_ino, st.st_dev) != sink.identity or st.st_size < sink.prefix_end:
                    return
                prefix_cache.save_prefix_cache(
                    cache_path, fh, sink, sink.admitted_command_ids, sink.first_context_tokens
                )
        except OSError:
            pass

    def _try_fast_binary_open(self) -> bool:
        """Fast ``"rb"`` open: witnessed prefix sidecar first, else single-pass cold scan."""
        from local_operator.session import prefix_cache

        cache_path = prefix_cache.cache_path_for_session_dir(self.directory)
        try:
            with self.path.open("rb", buffering=1024 * 1024) as handle:
                st = os.fstat(handle.fileno())
                if st.st_size == 0:
                    return True
                if cache_path is not None and self._try_load_from_prefix_cache(
                    handle, st, cache_path
                ):
                    return True
                comp = _find_newest_compaction_binary(handle, st.st_size)
                if comp is None:
                    return False
                comp_offset, first_kept_id = comp
                if comp_offset <= 0:
                    return False
                handle.seek(0)
                if not self._load_lazy_binary(handle, st, comp_offset, first_kept_id):
                    self._reset_loaded_state()
                    return False
                if cache_path is not None and self._prefix is not None:
                    self._prefix_save_thread = _schedule_prefix_cache_save(
                        cache_path,
                        handle,
                        self._prefix,
                        self._prefix.admitted_command_ids,
                        self._prefix.first_context_tokens,
                    )
                return True
        except UnicodeDecodeError:
            self._reset_loaded_state()
            return False
        except OSError:
            self._reset_loaded_state()
            return False

    def _try_load_from_prefix_cache(
        self, handle: BinaryIO, st: os.stat_result, cache_path: Path
    ) -> bool:
        """Restore ``self._prefix`` from witnessed sidecar and scan only ``[prefix_end, EOF)``."""
        from local_operator.session import prefix_cache

        loaded = prefix_cache.load_prefix_cache(cache_path, handle, st)
        if loaded is None:
            return False
        try:
            sink = _PrefixSink.from_loaded(loaded)
        except (KeyError, TypeError, ValueError, IndexError):
            self._reset_loaded_state()
            return False
        handle.seek(loaded.prefix_end)
        suffix_entries: list[TranscriptEntry | None] = []
        newest_suffix_collapsible: dict[str, tuple[int, int]] = {}
        suffix_dead_bytes = 0
        saw_compaction_in_suffix = False
        prefix_custom_types = set(sink.latest_custom_entries.keys())
        for raw_line in handle:
            if _has_bare_cr(raw_line):
                self._reset_loaded_state()
                return False
            if not raw_line.strip():
                continue
            c_match = _CUSTOM_ROW_PREFIX_BYTES.match(raw_line)
            c_type: str | None = None
            if c_match is not None:
                cand_type = c_match.group(1).decode("utf-8", errors="ignore")
                if cand_type in _COLLAPSIBLE_CUSTOM_TYPES:
                    c_type = cand_type
            entry = _entry_from_raw_bytes(raw_line)
            if entry is None:
                continue
            if (
                c_type is not None
                and entry.type == ENTRY_CUSTOM
                and entry.payload.get("custom_type") == c_type
            ):
                if c_type in prefix_custom_types:
                    # A suffix collapsible row supersedes a prefix row: fall back
                    # to cold scan so prefix row dropping stays bit-identical.
                    self._reset_loaded_state()
                    return False
                prev = newest_suffix_collapsible.get(c_type)
                if prev is not None:
                    old_slot, old_len = prev
                    suffix_entries[old_slot] = None
                    suffix_dead_bytes += old_len
                newest_suffix_collapsible[c_type] = (len(suffix_entries), len(raw_line))
            if entry.type == ENTRY_COMPACTION:
                saw_compaction_in_suffix = True
            suffix_entries.append(entry)

        total_dead = sink.skip_bytes + suffix_dead_bytes
        policy = _open_fold_policy(total_dead, st.st_size)
        if policy == "immediate":
            self._reset_loaded_state()
            return False

        self._prefix = sink
        self._latest_by_type = dict(sink.latest_by_type)
        self._latest_custom_entries = dict(sink.latest_custom_entries)
        self._latest_user = sink.latest_user
        self._admitted_command_ids = set(sink.admitted_command_ids)
        self._first_context_tokens = sink.first_context_tokens
        if sink.compactions:
            self._history_generation += len(sink.compactions)
        for item in suffix_entries:
            if item is None:
                continue
            self._index_entry(item)
            cmd_id = _admitted_command_id(item)
            if cmd_id is not None:
                self._admitted_command_ids.add(cmd_id)
            self._entries.append(item)
        self._load_collapsed_bytes = sink.skip_bytes + suffix_dead_bytes
        if policy == "defer":
            self._needs_idle_compact = True
        if saw_compaction_in_suffix:
            self._prefix_cache_stale = True
        return True

    def _load_lazy_binary(
        self,
        handle: BinaryIO,
        st: os.stat_result,
        comp_offset: int,
        first_kept_id: str | None,
    ) -> bool:
        """Single-pass binary cold loader merging collapsible scan + ``_PrefixSink``."""
        sink = _PrefixSink()
        # (region: 0=prefix 1=suffix, slot_idx, res_idx_or_-1, raw_len, entry_id)
        newest_collapsible: dict[str, tuple[int, int, int, int, str]] = {}
        dropped_prefix_slots: set[int] = set()
        suffix_entries: list[TranscriptEntry | None] = []
        prefix_dead_bytes = 0
        suffix_dead_bytes = 0
        in_suffix = False
        position = 0
        cut_found_offset: int | None = None
        prefix_latest_by_type: dict[str, TranscriptEntry] = {}
        prefix_latest_custom: dict[str, TranscriptEntry] = {}
        prefix_latest_user: TranscriptEntry | None = None
        prefix_admitted: set[str] = set()

        for raw_line in handle:
            if _has_bare_cr(raw_line):
                return False
            length = len(raw_line)
            if not raw_line.strip():
                position += length
                continue

            c_match = _CUSTOM_ROW_PREFIX_BYTES.match(raw_line)
            c_type: str | None = None
            if c_match is not None:
                cand_type = c_match.group(1).decode("utf-8", errors="ignore")
                if cand_type in _COLLAPSIBLE_CUSTOM_TYPES:
                    c_type = cand_type

            entry = _entry_from_raw_bytes(raw_line)
            if entry is None:
                if not in_suffix and position == comp_offset:
                    return False
                position += length
                continue

            is_collapsible = (
                c_type is not None
                and entry.type == ENTRY_CUSTOM
                and entry.payload.get("custom_type") == c_type
            )

            if not in_suffix:
                should_cut = (
                    first_kept_id is not None and entry.id == first_kept_id
                ) or position >= comp_offset
                if should_cut:
                    if position == 0:
                        return False
                    if first_kept_id is not None and entry.id != first_kept_id:
                        # Anchor id never appeared at or before compaction row -> eager.
                        return False
                    in_suffix = True
                    cut_found_offset = position
                    sink.prefix_end = position
                    prefix_latest_by_type = dict(self._latest_by_type)
                    prefix_latest_custom = dict(self._latest_custom_entries)
                    prefix_latest_user = self._latest_user
                    prefix_admitted = set(self._admitted_command_ids)

            if not in_suffix:
                res_before = len(sink.residue_index)
                slot_idx = len(sink.ids)
                if is_collapsible and c_type is not None:
                    prev = newest_collapsible.get(c_type)
                    if prev is not None:
                        _reg, old_slot, old_res, old_len, _old_id = prev
                        dropped_prefix_slots.add(old_slot)
                        prefix_dead_bytes += old_len
                        if old_res >= 0:
                            sink.residue_bytes = max(0, sink.residue_bytes - old_len)
                        if old_res >= 0 and sink._residue_cache is not None:
                            # Immediately release superseded payload from RAM.
                            sink._residue_cache[old_res] = TranscriptEntry(
                                id="", ts=0.0, type=ENTRY_CUSTOM, payload={}
                            )
                self._latest_by_type[entry.type] = entry
                if entry.type == ENTRY_CUSTOM:
                    self._latest_custom_entries[str(entry.payload.get("custom_type", ""))] = entry
                if entry.type == ENTRY_MESSAGE and entry.payload.get("role") == "user":
                    self._latest_user = entry
                if entry.type in (ENTRY_COMPACTION, ENTRY_PRUNE):
                    self._history_generation += 1
                    self._display_window_cache = None
                if self._first_context_tokens == 0:
                    ctx = _first_positive_context_tokens(entry)
                    if ctx > 0:
                        self._first_context_tokens = ctx
                cmd_id = _admitted_command_id(entry)
                if cmd_id is not None:
                    self._admitted_command_ids.add(cmd_id)
                sink.observe(entry, position, length)
                if is_collapsible and c_type is not None:
                    new_res = res_before if len(sink.residue_index) > res_before else -1
                    newest_collapsible[c_type] = (0, slot_idx, new_res, length, entry.id)
            else:
                if is_collapsible and c_type is not None:
                    prev = newest_collapsible.get(c_type)
                    if prev is not None:
                        old_reg, old_slot, old_res, old_len, _old_id = prev
                        if old_reg == 0:
                            dropped_prefix_slots.add(old_slot)
                            prefix_dead_bytes += old_len
                            if old_res >= 0:
                                sink.residue_bytes = max(0, sink.residue_bytes - old_len)
                            if old_res >= 0 and sink._residue_cache is not None:
                                sink._residue_cache[old_res] = TranscriptEntry(
                                    id="", ts=0.0, type=ENTRY_CUSTOM, payload={}
                                )
                            prefix_latest_custom.pop(c_type, None)
                        else:
                            if old_slot == 0 and cut_found_offset == position:
                                return False
                            suffix_entries[old_slot] = None
                            suffix_dead_bytes += old_len
                    newest_collapsible[c_type] = (1, len(suffix_entries), -1, length, entry.id)
                suffix_entries.append(entry)
            position += length

        if not in_suffix or not sink.ids:
            return False
        if first_kept_id is not None and (not suffix_entries or suffix_entries[0] is None):
            # Anchor line itself was superseded -> fall back to eager load.
            return False

        total_dead = prefix_dead_bytes + suffix_dead_bytes
        policy = _open_fold_policy(total_dead, st.st_size)
        if policy == "immediate":
            # Emergency >=50% dead ratio: let the text loader synchronously fold.
            return False

        if dropped_prefix_slots:
            sink.drop_superseded_slots(dropped_prefix_slots)
            sink.skip_bytes = prefix_dead_bytes
        if not sink.ids:
            return False
        sink.finalize()
        sink.latest_by_type = prefix_latest_by_type
        sink.latest_custom_entries = prefix_latest_custom
        sink.latest_user = prefix_latest_user
        sink.admitted_command_ids = prefix_admitted
        sink.identity = (st.st_ino, st.st_dev)
        sink.user_indices.reverse()  # same newest-first order as the sidecar fallback
        self._prefix = sink
        self._latest_by_type = dict(prefix_latest_by_type)
        self._latest_custom_entries = dict(prefix_latest_custom)
        self._latest_user = prefix_latest_user
        self._admitted_command_ids = set(prefix_admitted)
        for item in suffix_entries:
            if item is None:
                continue
            self._index_entry(item)
            cmd_id = _admitted_command_id(item)
            if cmd_id is not None:
                self._admitted_command_ids.add(cmd_id)
            self._entries.append(item)
        self._load_collapsed_bytes = prefix_dead_bytes + suffix_dead_bytes
        if policy == "defer":
            self._needs_idle_compact = True
        return True

    def _sole_writer(self) -> bool:
        """Whether this object is the process's only holder of the writer lock (Q1)."""
        return compression.writer_holders(self.directory) == 1

    #: Test/diagnostic switch: force the eager all-rows load. Class-level so a
    #: test can build an eager twin of a lazy transcript on the same directory.
    _force_eager: bool = False

    def _may_load_lazily(self) -> bool:
        """I6: only the process's sole lock-holding writer drops the prefix.

        A read-only view and a lockless second writer load eagerly, as before:
        the mobile viewer reads through the compression cache (whose file this
        object's offsets would not describe), and a concurrent in-process reader
        (the parent's peek of a running child) is never the sole writer — the
        same reasoning as the open fold's Q1 rule.
        """
        return (
            not self._force_eager
            and not self._read_only
            and self._writer_lock_held
            and self._sole_writer()
        )

    def _suffix_cut(self, layout: _OpenLayout | None, skip: frozenset[int]) -> int | None:
        """Physical line where the resident suffix starts, or None for eager.

        The cut is the newest compaction's ANCHOR (``first_kept_entry_id``),
        not the compaction row: the anchor sits 24-988 rows before its row on
        the measured fleet, and every row from it on is what the context replay
        reads. ``min(anchor, compaction)`` keeps the compaction row itself
        resident either way. A compaction without an anchor keeps from its own
        row (``context_cut_index`` replays from the row after it; the marker
        still needs the row). Every doubt answers None, which is today's load:
        an unparseable newest compaction, an anchor no matched line carries
        (eager replay falls back to full history there, and so must this), a
        line the head regex missed before the cut, or an anchor on a line the
        open fold skips.
        """
        if layout is None or layout.newest_compaction is None:
            return None
        line, text = layout.newest_compaction
        compaction = TranscriptEntry.from_json(text)
        if compaction is None or compaction.type != ENTRY_COMPACTION:
            return None
        first_kept = compaction.payload.get("first_kept_entry_id")
        if first_kept is None:
            cut = line
        else:
            anchor = layout.first_line_of.get(str(first_kept))
            if anchor is None:
                return None
            cut = min(anchor, line)
        if layout.first_unmatched is not None and layout.first_unmatched < cut:
            return None
        if cut <= 0 or cut in skip:
            return None
        self._expected_cut_id = str(first_kept) if first_kept is not None and cut != line else None
        return cut

    def _load_rows(self, handle: TextIO, skip: frozenset[int], cut: int | None) -> None:
        """Pass B: parse every row; keep resident only lines at or after ``cut``.

        Prefix rows still go through ``_index_entry`` and the admitted-command
        set, so the newest-row slots, ``has_entry`` and ``has_admitted_command``
        are exact over the WHOLE journal; then :meth:`_PrefixSink.observe`
        reduces them and they are dropped. Offsets are BYTE positions in the
        file the prefix will be read back from: after an open fold that is the
        new file, which no longer holds the skipped lines (I2).
        """
        sink = _PrefixSink() if cut is not None else None
        position = 0
        for number, line in enumerate(handle):
            # ensure_ascii rows make characters equal bytes, but a foreign
            # writer's row may not; offsets must be exact for the seek-back.
            length = len(line.encode("utf-8")) if sink is not None else 0
            if number in skip:
                if sink is not None and not self._open_folded:
                    position += length
                    # ``cut is not None`` restates what ``sink`` already
                    # implies, so the type checker can narrow ``cut``.
                    if cut is not None and number < cut:
                        sink.skip_bytes += length
                continue
            if sink is not None and number == cut:
                sink.prefix_end = position
                sink.latest_by_type = dict(self._latest_by_type)
                sink.latest_custom_entries = dict(self._latest_custom_entries)
                sink.latest_user = self._latest_user
                sink.admitted_command_ids = set(self._admitted_command_ids)
            if line.strip():
                entry = TranscriptEntry.from_json(line)
                if entry is not None:
                    if sink is not None and number == cut:
                        expected = self._expected_cut_id
                        if expected is not None and entry.id != expected:
                            raise _AnchorMoved
                    self._index_entry(entry)
                    command_id = _admitted_command_id(entry)
                    if command_id is not None:
                        self._admitted_command_ids.add(command_id)
                    if sink is not None and cut is not None and number < cut:
                        sink.observe(entry, position, length)
                    else:
                        self._entries.append(entry)
                elif sink is not None and number == cut:
                    raise _AnchorMoved
            position += length
        if sink is None:
            return
        stat = os.stat(self.path) if self._open_folded else os.fstat(handle.fileno())
        sink.finalize()
        sink.identity = (stat.st_ino, stat.st_dev)
        sink.user_indices.reverse()
        self._prefix = sink
        # Superseded rows left on disk inside the prefix are copied verbatim by
        # ``compact_file``, so they are not bytes a fold can free.
        self._load_collapsed_bytes = max(self._load_collapsed_bytes - sink.skip_bytes, 0)

    def _reset_loaded_state(self) -> None:
        self._entries = []
        self._prefix = None
        self._expected_cut_id = None
        self._entry_ids.clear()
        self._latest_by_type.clear()
        self._latest_custom_entries.clear()
        self._latest_user = None
        self._admitted_command_ids.clear()
        self._first_context_tokens = 0
        self._load_collapsed_bytes = 0
        self._needs_idle_compact = False
        self._prefix_cache_stale = False
        self._history_generation = 0
        self._display_window_cache = None

    def _rewrite_without_lines(self, source: TextIO, skip: frozenset[int]) -> bool:
        """Copy ``source`` minus ``skip`` to a temp file and replace the journal.

        ``True`` when the journal was replaced; ``False`` when another in-process
        holder of the writer lock appeared during the copy, in which case the
        journal is untouched and the caller skips in memory (Q1: its appends
        since the copy began would be lost by the rename).

        Line-for-line VERBATIM, BYTES included: ``source`` is the loader's own
        handle opened with ``newline=""`` and the sink is written the same way,
        so a ``\r\n`` journal stays ``\r\n`` and no surviving row changes by a
        byte. fsync before ``os.replace``: the replaced file is the whole
        conversation, and a crash must leave either the old journal or a
        complete new one; the directory is fsynced after it (best-effort) so the
        rename itself survives a power loss (R4). The original atime/mtime are
        carried over (R3): mtime reads as "last activity" (session lists sort
        by it), and a fold on an idle boot is not activity. A partial temp file
        is removed on any failure; the original is never touched.

        The temp name is ``transcript.jsonl.fold``, NOT ``compact_file``'s
        ``.compact`` (Q1: a fold would truncate and rename a file a compaction
        was writing). It is fixed rather than ``mkstemp``-unique on purpose:
        only the process's sole lock holder folds (the flock excludes other
        processes, :meth:`_sole_writer` other objects), so it has exactly one
        possible writer, and a fixed name means a crash mid-fold leaves at most
        one orphan, overwritten by the next fold — a unique name would strand a
        journal-sized file per crash on the very disk this incident filled.
        """
        stat = os.fstat(source.fileno())
        tmp = self.path.with_suffix(self.path.suffix + ".fold")
        replaced = False
        try:
            with tmp.open("w", encoding="utf-8", newline="") as sink:
                _keep_private(sink.fileno())
                for number, line in enumerate(source):
                    if number not in skip:
                        sink.write(line)
                sink.flush()
                os.fsync(sink.fileno())
            os.utime(tmp, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            # Re-checked as late as possible: a holder that arrived during the
            # copy may already have appended rows the temp file does not have.
            if self._sole_writer():
                os.replace(tmp, self.path)
                replaced = True
        finally:
            # One cleanup for every way out: a failure, an interrupt, or a
            # holder that appeared mid-copy all leave the journal untouched.
            if not replaced:
                tmp.unlink(missing_ok=True)
        if replaced:
            compression._fsync_dir(self.directory)
            from local_operator.session import _search_dirty

            _search_dirty.note_session(self.directory)
        return replaced

    def _index_entry(self, entry: TranscriptEntry) -> None:
        if entry.type in (ENTRY_COMPACTION, ENTRY_PRUNE):
            self._history_generation += 1
            self._display_window_cache = None
        self._entry_ids.add(entry.id)
        self._latest_by_type[entry.type] = entry
        if entry.type == ENTRY_CUSTOM:
            self._latest_custom_entries[str(entry.payload.get("custom_type", ""))] = entry
        if entry.type == ENTRY_MESSAGE and entry.payload.get("role") == "user":
            self._latest_user = entry
        if self._first_context_tokens == 0:
            ctx = _first_positive_context_tokens(entry)
            if ctx > 0:
                self._first_context_tokens = ctx

    def has_entry(self, entry_id: str) -> bool:
        """Constant-time durable identity check for repeated turn flushes."""
        if entry_id in self._entry_ids:
            return True
        return self._prefix is not None and entry_id in self._prefix.entry_ids_set

    def latest_entry(self, entry_type: str) -> TranscriptEntry | None:
        """Newest durable row of a journal type, without copying history."""
        return self._latest_by_type.get(entry_type)

    def latest_user_entry(self) -> TranscriptEntry | None:
        return self._latest_user

    def has_admitted_command(self, command_id: str) -> bool:
        """Return whether an append-only user row already owns ``command_id``."""
        return command_id in self._admitted_command_ids

    def subscribe_commits(
        self, handler: Callable[[tuple[TranscriptEntry, ...], tuple[int, int, float]], None]
    ) -> Callable[[], None]:
        """Observe all durable rows with the actual writer-source identity.

        Callbacks run on the owner loop and must only enqueue bounded work;
        they must not mutate these row references or scan the journal inline.
        The writer source lets a late correction reject a replaced journal.
        """
        self._commit_handlers.append(handler)

        def unsubscribe() -> None:
            try:
                self._commit_handlers.remove(handler)
            except ValueError:
                pass

        return unsubscribe

    def subscribe_admitted_commands(self, handler: Callable[[str], None]) -> Callable[[], None]:
        """Observe user command IDs after their durable append boundary."""
        self._admission_handlers.append(handler)

        def unsubscribe() -> None:
            try:
                self._admission_handlers.remove(handler)
            except ValueError:
                pass

        return unsubscribe

    # -- replay -------------------------------------------------------------

    def live_entries(self) -> list[TranscriptEntry]:
        """The RESIDENT rows: from the newest compaction's anchor onward.

        What every boot and hot path reads. On a transcript without a lazily
        dropped prefix (no compaction, a read-only or lockless open) it is every
        row, exactly what :meth:`entries` returns. On a lazy one it is the
        suffix the context replay reads, plus every append since the open. A
        caller that needs older rows asks a dedicated method
        (:meth:`history_projection`, :meth:`entry_ids`, :meth:`prefix_flag`) or
        pays :meth:`entries`.
        """
        return list(self._entries)

    def entries(self) -> list[TranscriptEntry]:
        """ALL entries in append order — the unchanged "every row" contract.

        With a lazily dropped prefix the prefix is read back from disk through
        the row index on every call (deliberately not cached: caching would put
        the whole journal back in memory, which is the defect). Each such call
        bumps :attr:`full_materialisations` and logs at INFO with its caller, so
        an unmigrated full-history reader is visible rather than silently
        re-paying the boot peak. Correct, just slower.
        """
        if self._prefix is None:
            return list(self._entries)
        self._note_materialisation()
        return [*self._read_prefix_rows(0, len(self._prefix.ids)), *self._entries]

    def iter_entries(self) -> Iterator[TranscriptEntry]:
        """Every row in append order, streaming the prefix one row at a time.

        For off-boot full-history readers that only walk forward (memory
        recovery): the peak is one prefix row plus the resident suffix. Counts
        as a materialisation for the tripwire, because it re-reads the prefix.
        """
        if self._prefix is None:
            yield from list(self._entries)
            return
        self._note_materialisation()
        yield from self._stream_prefix_rows(range(len(self._prefix.ids)))
        yield from list(self._entries)

    def entry_ids(self) -> set[str]:
        """Every durable row id, prefix included, with no re-read."""
        if self._prefix is None:
            return set(self._entry_ids)
        return self._entry_ids | self._prefix.entry_ids_set

    def entry_times_for(self, ids: Iterable[str]) -> dict[str, float]:
        """``{id: ts}`` for each of ``ids`` that is a journal row, prefix included.

        The display page's id→time join (``history_window._entry_time_join``).
        It must resolve prefix rows too: the context replay hoists a
        compaction's preserved user turns onto the page, and those rows sit
        before the anchor by definition, so a join over the resident suffix
        alone left them unstamped (PR #4591 review R1). Served from the open
        scan's ``ts`` array: no re-read, not counted as a materialisation.
        Resident rows win over a prefix row of the same id (last occurrence,
        the eager ``dict`` comprehension's rule).
        """
        wanted = set(ids)
        wanted.discard("")
        found: dict[str, float] = {}
        prefix = self._prefix
        if prefix is not None:
            for entry_id in wanted:
                index = prefix.positions.get(entry_id)
                if index is not None:
                    found[entry_id] = prefix.ts[index]
        for entry in self._entries:
            if entry.id in wanted:
                found[entry.id] = entry.ts
        return found

    def history_projection(self) -> list[TranscriptEntry]:
        """The prefix RESIDUE plus the resident rows, in append order.

        The input of every whole-history *projection* (money, prunes, receipts,
        keep-set customs, taint rows): each prefix row those readers can act on
        survives here in full or as a :func:`_skeleton`, every other prefix row is
        absent. Feeding this to the same module functions the eager path uses is
        what makes their totals identical (pinned by the parity test). Not a
        substitute for :meth:`entries` in a reader that needs message bodies.
        """
        if self._prefix is None:
            return list(self._entries)
        return [*self._prefix.residue, *self._entries]

    @property
    def has_prefix(self) -> bool:
        """Whether rows before the resident suffix were dropped at open."""
        return self._prefix is not None

    @property
    def prefix_rows(self) -> int:
        """How many rows the open dropped from residency (0 when eager)."""
        return len(self._prefix.ids) if self._prefix is not None else 0

    def prefix_flag(self, name: str) -> bool:
        """A whole-prefix boolean computed at open (False when eager: no prefix).

        ``name`` is one of ``has_message``, ``has_assistant``,
        ``has_non_bookkeeping``, ``has_channel_activity``. Callers OR it with
        the same predicate over :meth:`live_entries`.
        """
        if self._prefix is None:
            return False
        return bool(getattr(self._prefix, name))

    def prefix_profile_trust_fold(self) -> ProfileTrustFold | None:
        """Exact 4-bool profile-trust fold over the dropped prefix, or ``None``.

        Returns ``None`` when eager (no prefix) or when restored from an older
        v1 sidecar that did not store ``profile_trust_fold``.
        """
        if self._prefix is None:
            return None
        return self._prefix.profile_trust_fold

    def resolve_prefix_input_driver(self) -> str | None:
        """Resolve the newest valid input driver in the dropped prefix.

        Fast path (cold open or new-v1 sidecar): returns the O(1) prefix fold
        with zero disk reads. Fallback (older v1 sidecar without
        ``input_driver_known``): inspects ``prefix.residue`` in RAM for the
        newest valid ``completion_attention`` origin and reads only prefix user
        rows strictly newer than that marker (never a full materialisation).
        """
        prefix = self._prefix
        if prefix is None:
            return None
        if prefix.input_driver_known:
            return prefix.input_driver
        from local_operator.session.attention import ATTENTION_CUSTOM_TYPE
        from local_operator.session.input_classifiers import (
            INPUT_SURFACES,
            _input_surface_of,
        )

        residue = prefix.residue
        residue_index = prefix.residue_index
        if len(residue) != len(residue_index):
            raise _StalePrefix(f"{self.path}: prefix residue index length mismatch")
        attn_idx: int | None = None
        attn_origin: str | None = None
        for row, idx in zip(reversed(residue), reversed(residue_index)):
            if row.type != ENTRY_CUSTOM:
                continue
            if row.payload.get("custom_type") != ATTENTION_CUSTOM_TYPE:
                continue
            details = row.payload.get("details")
            origin = details.get("origin") if isinstance(details, Mapping) else None
            if isinstance(origin, str) and origin in INPUT_SURFACES:
                attn_idx = idx
                attn_origin = origin
                break

        if attn_idx is not None:
            if prefix.latest_user is None:
                return attn_origin
            last_user_pos = prefix.last_position(prefix.latest_user.id)
            if last_user_pos is not None and last_user_pos <= attn_idx:
                return attn_origin
            for entry in self._prefix_users_newest_first(min_exclusive=attn_idx):
                message = _entry_to_message(entry)
                if getattr(message, "role", None) != "user":
                    continue
                stamped = _input_surface_of(message)
                if stamped is not None:
                    return stamped
            return attn_origin

        for entry in self._prefix_users_newest_first():
            message = _entry_to_message(entry)
            if getattr(message, "role", None) != "user":
                continue
            stamped = _input_surface_of(message)
            if stamped is not None:
                return stamped
        return None

    def entries_since_ms(self, cutoff_ms: int) -> list[TranscriptEntry]:
        """Rows needed for a backward timestamp-bounded scan down to ``cutoff_ms``.

        Matches ``wakes.patience.scan_entries``'s exact stop rule
        (``0 < ts_ms <= cutoff_ms``): when a resident row already satisfies it,
        returns only the resident suffix (0 prefix reads). Otherwise locates
        the newest stop row in ``prefix.ts`` (RAM) and reads only the prefix
        slice strictly newer than it — zero full materialisation.
        """
        prefix = self._prefix
        if prefix is None:
            return list(self._entries)
        for row in reversed(self._entries):
            if 0 < _entry_ts_ms(row) <= cutoff_ms:
                return list(self._entries)
        ts_arr = prefix.ts
        lo = 0
        for idx in range(len(ts_arr) - 1, -1, -1):
            ts_ms = int(float(ts_arr[idx]) * 1000)
            if 0 < ts_ms <= cutoff_ms:
                lo = idx + 1
                break
        if lo >= len(ts_arr):
            return list(self._entries)
        return [*self._read_prefix_rows(lo, len(ts_arr)), *self._entries]

    def _note_materialisation(self) -> None:
        import inspect

        self.full_materialisations += 1
        frame = inspect.currentframe()
        caller = "?"
        try:
            outer = frame.f_back.f_back if frame is not None and frame.f_back else None
            if outer is not None:
                caller = f"{outer.f_code.co_filename}:{outer.f_lineno} {outer.f_code.co_name}"
        finally:
            del frame
        logger.info(
            "transcript: full materialisation of %s from %s (%d prefix rows)",
            self.directory,
            caller,
            len(self._prefix.ids) if self._prefix is not None else 0,
        )

    def _verify_prefix_source(self, handle: BinaryIO) -> None:
        """I5: the open file must be the one the prefix was indexed in."""
        assert self._prefix is not None
        stat = os.fstat(handle.fileno())
        if (stat.st_ino, stat.st_dev) != self._prefix.identity or stat.st_size < (
            self._prefix.prefix_end
        ):
            raise _StalePrefix(f"{self.path}: journal replaced under a lazily-loaded prefix")

    def _verify_prefix_read_source(self, handle: BinaryIO) -> None:
        """I5 for a READ-BACK, tolerant of our own ``compact_file`` replace.

        WHY (PR #4591 review R2): ``compact_file`` runs ``os.replace`` in a
        worker thread and adopts the new inode only after it, while the event
        loop keeps serving. An ``entries()`` landing in that window sees a new
        inode whose prefix bytes are a verbatim copy, and a strict raise there
        made ``_reconstruct_profile_trust`` fail closed and cache "tainted" for
        the runtime's life. So an identity mismatch alone is not fatal here:
        the file must still cover ``prefix_end``, and every row read is then
        checked against its recorded id (:meth:`_stream_prefix_rows`), which is
        what still refuses a foreign replace (T8). The COPY in
        :meth:`_replace_file` stays strict: it writes, so it must be sure.
        """
        prefix = self._prefix
        assert prefix is not None
        stat = os.fstat(handle.fileno())
        if (stat.st_ino, stat.st_dev) == prefix.identity and stat.st_size >= prefix.prefix_end:
            return
        if stat.st_size < prefix.prefix_end:
            raise _StalePrefix(f"{self.path}: journal shorter than its lazily-loaded prefix")
        logger.debug(
            "transcript: %s changed inode under its prefix; verifying rows by id", self.path
        )

    def _stream_prefix_rows(self, indices: Iterable[int]) -> Iterator[TranscriptEntry]:
        """Read the requested slots in caller order on one handle, verified by id.

        Each row's bytes must parse to the id the index recorded; anything else
        means the file changed under the index (a foreign replace, an archive
        restore) and raises :class:`_StalePrefix` — never a silent misread.
        """
        prefix = self._prefix
        assert prefix is not None
        with self.path.open("rb") as handle:
            self._verify_prefix_read_source(handle)
            for index in indices:
                handle.seek(prefix.offsets[index])
                raw = handle.read(prefix.lengths[index])
                entry = TranscriptEntry.from_json(raw.decode("utf-8"))
                if entry is None or entry.id != prefix.ids[index]:
                    raise _StalePrefix(f"{self.path}: prefix row {index} no longer matches")
                yield entry

    def _read_prefix_rows(self, lo: int, hi: int) -> list[TranscriptEntry]:
        return list(self._stream_prefix_rows(range(lo, hi)))

    def _prefix_users_newest_first(self, *, min_exclusive: int = -1) -> Iterator[TranscriptEntry]:
        """Seek known users directly, extending an incomplete sidecar index on demand.

        When ``min_exclusive >= 0``, yields only user rows at prefix indices
        strictly greater than ``min_exclusive`` and stops there without marking
        the whole prefix index complete.
        """
        prefix = self._prefix
        assert prefix is not None
        known = prefix.user_indices
        if known:
            eligible = (
                [idx for idx in known if idx > min_exclusive] if min_exclusive >= 0 else known
            )
            if eligible:
                yield from filter(_is_user_entry, self._stream_prefix_rows(eligible))
        if prefix.user_index_complete:
            return
        # A warm cache without role metadata still knows the latest raw user.
        # Its LAST id occurrence is a safe upper bound even for reused ids.
        if known:
            start = known[-1] - 1
        else:
            assert prefix.latest_user is not None
            last = prefix.last_position(prefix.latest_user.id)
            start = last if last is not None else len(prefix.ids) - 1
        if start <= min_exclusive:
            return
        indices = range(start, min_exclusive, -1)
        for index, entry in zip(indices, self._stream_prefix_rows(indices)):
            if _is_user_entry(entry):
                # Record only proven positions, before yielding: a caller stops
                # on its last match. An interrupted walk can resume below it.
                if not known or index < known[-1]:
                    known.append(index)
                yield entry
        if min_exclusive < 0:
            prefix.user_index_complete = True

    def recent_entries(self, limit: int) -> list[TranscriptEntry]:
        """The newest ``limit`` entries in append order, without copying the rest.

        For per-turn-end readers (the economic compaction gate) on journals
        that are hundreds of thousands of rows long, where ``entries()``'s
        full copy would be paid at every wake.
        """
        if limit <= 0:
            return []
        if self._prefix is None or limit <= len(self._entries):
            return list(self._entries[-limit:])
        # The window reaches into the dropped prefix: hand back the residue rows
        # inside it (usage skeletons and compaction stubs — what the only caller,
        # the economic gate, reads), never a re-read of message bodies.
        low = len(self._prefix.ids) + len(self._entries) - limit
        older = [
            row
            for row, index in zip(self._prefix.residue, self._prefix.residue_index)
            if index >= low
        ]
        return [*older, *self._entries]

    def latest_custom(self, custom_type: str) -> dict[str, Any] | None:
        """Details of the newest custom entry of ``custom_type`` (backward
        scan, first hit wins — each change appends a full snapshot)."""
        entry = self.latest_custom_entry(custom_type)
        return dict(entry.payload.get("details", {})) if entry is not None else None

    def latest_custom_entry(self, custom_type: str) -> TranscriptEntry | None:
        """The newest custom ENTRY of ``custom_type``, timestamp included.

        The twin of :meth:`latest_custom` for the one caller that needs to know
        WHEN the snapshot was written rather than only what it said: a forked
        session tells its parent's inherited title from a title of its own by
        comparing that timestamp against the moment of the fork (see
        ``Session._is_unnamed_fork``). Kept as a separate method so the common
        case still gets the details mapping and cannot accidentally depend on
        entry internals.
        """
        return self._latest_custom_entries.get(custom_type)

    def usages_since_compaction(self) -> list[dict[str, Any]]:
        """Every message entry's ``usage`` recorded after the newest shrink.

        A delegate to :func:`usages_since_newest_shrink`, which the cold viewer
        also calls on the journal suffix it has already read: ONE implementation
        of the boundary, so an owner and a runtime-less viewer cannot come to
        disagree about which readings survived a compaction or a prune. See that
        function for why the boundary is positional and why it matters.
        """
        return usages_since_newest_shrink(self._entries)

    def spend_projection(self) -> list[TranscriptEntry]:
        """All local receipts, even pre-compaction, without loading old bodies."""
        entries = self.history_projection()
        cut = self.spend_boundary
        return entries if cut is None else [entry for entry in entries if cut.owns_entry(entry)]

    def all_usage_rows(self) -> list[dict[str, Any]]:
        """Every message entry's ``usage``, oldest first, with NO boundary.

        The one-time rebuild's input (design §6.2): a session's money is not
        invalidated by a later rewrite of its context, so the sum must include
        rows a compaction or prune pushed outside the replay window. Delegating
        to the module function keeps that rule in one place, exactly as
        :meth:`usages_since_compaction` delegates the opposite one.
        """
        return all_usage_rows(self.history_projection())

    def first_context_tokens(self) -> int:
        """O(1) cached first positive ``usage.context_tokens`` across the journal.

        Replaces copying every usage dict via :meth:`all_usage_rows` in pre-turn
        sweep checks (``session.py``) when only the baseline context size is needed.
        """
        return self._first_context_tokens

    def lost_money_rows(self) -> bool:
        """Whether this journal POSITIVELY reports a dropped money row.

        Not a marker count: compactions and prunes rewrite and hide rows without
        removing any money (see :func:`lost_money_rows`), so a marker is not a
        reason to claim ``≥``.
        """
        return lost_money_rows(self.spend_projection())

    def search_spend_rows(self) -> list[dict[str, Any]]:
        """Every ``web_search`` cost this conversation recorded, oldest first.

        The search twin of :meth:`usages_since_compaction`, and deliberately NOT
        bounded by the newest compaction the way that one is. That boundary
        exists because a context SIZE reading taken before a pass describes a
        context that no longer exists; money already spent is not invalidated by
        a later rewrite of the context, so a figure from before the marker is a
        fact rather than a stale reading. Copying the boundary here would
        silently drop a resumed conversation's earlier search spend and make the
        restored total a floor for no reason -- and the whole point of restoring
        it is that the search ledger is process-wide and starts empty in a new
        process (see ``local_operator.web_search.cost``).

        Read off ``provider_payload["details"]["search_cost"]``, the harness's
        own tool-result bookkeeping. PRUNING KEEPS IT: ``_pruned_entry`` copies
        the payload and adds a flag, because it blanks content rather than
        details, so a blanked tool result still yields its cost. A compaction
        that drops rows out of the file is the remaining lossy path, which is
        why the caller treats this as best-effort and never as a guarantee.

        Returns the recorded mappings plus the serving ``provider``, raw: this
        module owns persistence and not the search cost model, so parsing stays
        with the caller -- the same split :meth:`usages_since_compaction` makes
        for ``Usage``.
        """
        rows: list[dict[str, Any]] = []
        for entry in self.spend_projection():
            if entry.type != ENTRY_MESSAGE:
                continue
            details = (entry.payload.get("provider_payload") or {}).get("details")
            if not isinstance(details, dict):
                continue
            # BOTH money rows: ``web_search`` records its per-search price under
            # ``search_cost`` and ``web_read`` records its own under
            # ``read_cost``. Reading only the first restored a read-heavy
            # conversation's searches while silently dropping its reads, so the
            # recovered figure sat below what the live ledger had shown for the
            # same conversation.
            for key, kind in (("search_cost", "search"), ("read_cost", "read")):
                cost = details.get(key)
                if not isinstance(cost, dict):
                    continue
                rows.append(
                    {
                        **cost,
                        # The writer's own ledger key wins where it states one:
                        # ``web_read`` carries no ``provider`` field, so deriving
                        # ``<provider>:read`` labelled every restored read
                        # ``:read`` -- one kind of spend split across two rows on
                        # resume, against the live path's ``deepseek:read``.
                        "provider": str(cost.get("ledger_provider") or "")
                        or (
                            str(details.get("provider") or "")
                            if kind == "search"
                            else f"{str(details.get('provider') or '')}:read"
                        ),
                        "kind": kind,
                    }
                )
        return rows

    def channel_spend_rows(self) -> list[dict[str, Any]]:
        """Every channel-spend RECORD this journal carries, oldest first.

        The channel twin of :meth:`search_spend_rows`, read off the same
        ``session_channel_spend.v1`` custom rows the Session appends (see
        ``session/channel_spend.py``). Deliberately NO compaction/prune
        boundary, for the reason that method documents: money already spent is
        not invalidated by a later rewrite of the context.

        Rows come back as their raw ``details`` mappings and are NOT deduped
        here: a higher ``rev`` row can arrive after a lower one, and the fold
        is the one place that decides which revision wins. The ``start``
        marker is skipped (``channel_spend_tracked`` reads it); malformed rows
        are dropped individually, so one bad line cannot hide the rest.
        """
        rows: list[dict[str, Any]] = []
        for entry in self.spend_projection():
            if entry.type != ENTRY_CUSTOM:
                continue
            payload = entry.payload
            if payload.get("custom_type") != CHANNEL_SPEND_CUSTOM_TYPE:
                continue
            details = payload.get("details")
            if not isinstance(details, dict):
                continue
            if details.get("kind") == "start":
                continue
            rows.append(dict(details))
        return rows

    def channel_spend_tracked(self) -> bool:
        """Whether the journal carries the one-time channel ``start`` marker.

        False for a pre-feature session: its total is inference-only and every
        surface must say "channels not tracked" rather than implying $0 of
        channel spend (the no-fabricated-zeros rule). A BACKFILLED legacy
        journal deliberately has rows but no marker — recovered history is
        partial by definition, and the combiner degrades it.
        """
        # Older forks relied on an inherited start marker and wrote no local
        # one. It proves tracking, not payment. Losing it would backfill a
        # second purchase from every natively recorded search's tool result.
        cut = self.spend_boundary
        inherited_start = False
        for entry in self.history_projection():
            if entry.type != ENTRY_CUSTOM:
                continue
            payload = entry.payload
            if payload.get("custom_type") != CHANNEL_SPEND_CUSTOM_TYPE:
                continue
            details = payload.get("details")
            if not isinstance(details, dict):
                continue
            if details.get("kind") == "start":
                if cut is None or cut.legacy_cut is not None or cut.owns_entry(entry):
                    return True
                inherited_start = True
            elif inherited_start and cut is not None and cut.owns_entry(entry):
                # A newly created branch still writes its own marker. If it
                # already has native purchases, the copied marker suffices.
                return True
        return False

    def channel_backfill_rows(self) -> list[dict[str, Any]]:
        """Record-shaped rows recovered from a pre-feature journal, one pass.

        WHAT IS RECOVERED (design §3.5): legacy ``search_cost``/``read_cost``
        tool details become ``search``/``read`` rows priced from the SAME
        client table the live emission uses (labelled
        ``client-search-table-legacy``), and image tool rows that carry a
        ``cost_usd`` figure become ``image`` rows with the recorded labels.
        WHAT IS NOT: any row whose money is absent is not invented (no
        fabricated zeros) — an unpriced search keeps ``amount=None``, and an
        image row without a figure yields no row at all.

        Record ids are the idempotency contract: ``legacy:<entry id>`` for the
        search/read pair (the entry is the only stable identity those rows
        have) and ``image:<generation id>`` for an image generation, falling
        back to ``legacy:<entry id>`` when the provider returned no id. Running
        the backfill twice therefore lands the same ids, and the fold (plus the
        Session's append guard) makes the second run a no-op.

        TWO DOCUMENTED LIMITS of recovering from a pre-feature journal, both
        visible in the rows it emits rather than silently wrong:

        - A base-code image row's ``details`` carried only ``cost_usd`` (the
          wave-2 ``cost_source``/``billing_basis``/``cost_provenance`` labels
          arrive with PR #2141), so a recovered ``openai-sub`` image reads
          ``estimated``/``none`` rather than ``subscription_api_equivalent``:
          the figure is real, its basis is the best label available for a row
          that never recorded one.
        - The details carry no asset count (the caption prose is not parsed),
          so a recovered image row states NO unit count rather than a zero —
          the wire row reports ``units: None`` and the panel omits the note
          (QA round 1, Q6: ``$0.053   0 images`` was a fabricated zero).
        """
        rows: list[dict[str, Any]] = []
        for entry in self.spend_projection():
            if entry.type != ENTRY_MESSAGE:
                continue
            details = (entry.payload.get("provider_payload") or {}).get("details")
            if not isinstance(details, dict):
                continue
            ts_ms = int(round(float(entry.ts) * 1000))
            for key, kind in (("search_cost", "search"), ("read_cost", "read")):
                cost = details.get(key)
                if not isinstance(cost, dict):
                    continue
                provider = str(cost.get("ledger_provider") or "") or (
                    str(details.get("provider") or "")
                    if kind == "search"
                    else f"{str(details.get('provider') or '')}:read"
                )
                rows.append(
                    {
                        "version": CHANNEL_SPEND_VERSION,
                        "record_id": f"legacy:{entry.id}",
                        "ts_ms": ts_ms,
                        "channel": kind,
                        "provider": provider,
                        "units": 1,
                        "unit": "searches" if kind == "search" else "reads",
                        "amount_micro": usd_to_micro(cost.get("usd")),
                        "billing_basis": "estimated",
                        "cost_source": "catalogue",
                        "price_version": "client-search-table-legacy",
                        "status": "ok",
                        "detail": "backfilled from the tool row's own cost details",
                    }
                )
            # ONLY a real image tool row, matched on the tool name rather than
            # on "has a provider and a cost_usd key": any OTHER tool that
            # reports a per-call cost would otherwise be misfiled as an image
            # (review round 1, MINOR 2 — a `classify` row with a cost became an
            # image record).
            if entry.payload.get("tool_name") != "generate_image":
                continue
            if str(details.get("provider") or "") and "cost_usd" in details:
                amount = usd_to_micro(details.get("cost_usd"))
                if amount is None:
                    continue  # an image row without a figure is not invented
                generation_id = str(details.get("generation_id") or "")
                basis, source, price_version = map_image_cost_labels(
                    route=str(details.get("provider") or ""),
                    cost_source=details.get("cost_source"),
                    billing_basis=details.get("billing_basis"),
                    cost_provenance=details.get("cost_provenance"),
                    has_amount=True,
                )
                rows.append(
                    {
                        "version": CHANNEL_SPEND_VERSION,
                        "record_id": (
                            f"image:{generation_id}" if generation_id else f"legacy:{entry.id}"
                        ),
                        "ts_ms": ts_ms,
                        "channel": "image",
                        "provider": str(details.get("provider") or ""),
                        "model": str(details.get("model") or ""),
                        # The legacy details carry no asset count (see the
                        # docstring): NO count and no unit spelling, so the
                        # wire row reports units unknown (None) rather than a
                        # zero beside a real dollar figure.
                        "units": 0,
                        "unit": "",
                        "amount_micro": amount,
                        "billing_basis": basis,
                        "cost_source": source,
                        "price_version": price_version,
                        "status": "ok",
                        "request_id": generation_id,
                    }
                )
        return rows

    def release_prefix_residue_cache(self) -> None:
        """Drop decoded prefix residue after boot folds when compressed bytes exist."""
        if self._prefix is not None:
            self._prefix.release_residue_cache()

    def pending_prunes(self) -> dict[str, str | dict[str, Any]]:
        """Latest append-only result replacement for each original message id."""
        if self._prefix is None:
            return collect_prunes(self._entries)
        merged = self._prefix.prunes()
        for key, value in collect_prunes(self._entries).items():
            merged[key] = _merge_prune_value(merged.get(key), value)
        return merged

    def build_llm_history(self, *, through_id: str | None = None) -> list[AgentMessage]:
        """Replay the transcript into LLM-visible messages.

        Latest compaction entry wins: a marker for its summary followed by the
        entries from ``first_kept_entry_id`` onward. Without compaction, every
        message entry replays. Custom entries are ignored.

        Prune entries are applied last, so a replayed history matches the
        pruned live context byte for byte rather than resurrecting the tool
        output compaction already decided was dead weight.
        """
        if self._prefix is None:
            return replay_entries(self._entries, self._attachments, through_id=through_id)
        if through_id is not None and not self._suffix_replays_cut(through_id):
            # The cut's replay needs rows that are not resident: read them back
            # (rare, off the boot path, counted).
            return replay_entries(self.entries(), self._attachments, through_id=through_id)
        # Context replay (or a cut inside the suffix) reads only rows from the
        # anchor on, which is exactly the resident list; prunes and preserved-
        # turn provenance that live in the prefix are passed alongside.
        return replay_entries(
            self._entries,
            self._attachments,
            through_id=through_id,
            extra_injection_ids=self._prefix.injection_ids,
            extra_prunes=self._prefix.prunes(),
        )

    # -- lifecycle ----------------------------------------------------------

    def _superseded_custom_indices(self) -> set[int]:
        """Indices of collapsible custom entries that a newer copy supersedes.

        For each type in :data:`_COLLAPSIBLE_CUSTOM_TYPES` the NEWEST entry is
        kept and every older one is returned for dropping. These types are read
        only through :meth:`latest_custom`, so an older copy is pure dead weight
        — the pre-v0.40.0 roster bloat this heals is exactly a long run of them
        (see the constant's note). Keeping the newest is load-bearing: it is the
        one ``latest_custom`` returns and a resume restores from.
        """
        protected_anchor_ids = {
            str(entry.payload["first_kept_entry_id"])
            for entry in self._entries
            if entry.type == ENTRY_COMPACTION
            and isinstance(entry.payload.get("first_kept_entry_id"), str)
        }
        newest_by_type: dict[str, int] = {}
        for index, entry in enumerate(self._entries):
            if entry.type != ENTRY_CUSTOM:
                continue
            custom_type = entry.payload.get("custom_type")
            if custom_type in _COLLAPSIBLE_CUSTOM_TYPES:
                newest_by_type[custom_type] = index
        keep = set(newest_by_type.values())
        return {
            index
            for index, entry in enumerate(self._entries)
            if entry.type == ENTRY_CUSTOM
            and entry.payload.get("custom_type") in _COLLAPSIBLE_CUSTOM_TYPES
            and index not in keep
            and entry.id not in protected_anchor_ids
        }

    def _is_session_held(self) -> bool:
        """Whether an operator hold protects this session from structural folding.

        Fail-closed: an unreadable holds file counts as held so live or archive
        compaction never alters a protected session's historical payloads.
        """
        try:
            from local_operator.session import cleanup
            from local_operator.session.retention import SESSIONS_DIRNAME

            if self.directory.parent.name != SESSIONS_DIRNAME:
                return False
            return cleanup.hold_for(self.directory.parent, self.directory.name) is not None
        except Exception:  # noqa: BLE001 — fail closed on unreadable holds
            return True

    def reclaimable_bytes(self) -> int:
        """Bytes :meth:`compact_file` would free right now.

        The dead weight is the difference between each pruned/structurally-folded
        row as written and its folded form, plus the journal entries themselves
        — MINUS the few bytes the fold adds back, which is the boundary mark it
        leaves in place of the journal entry's position (see :func:`_shrink_marked`)
        — PLUS every superseded collapsible custom entry dropped whole (see
        :meth:`_superseded_custom_indices`). Priced identically to
        :meth:`compact_file` so equality assertions hold to the byte.
        """
        prunes = self._foldable_prunes()
        superseded = self._superseded_custom_indices()
        skip_structural = self._is_session_held()
        cut_idx, superseded_compactions = (
            (0, set()) if skip_structural else _structural_fold_plan(self._entries)
        )
        structural_candidates = bool(superseded_compactions) or cut_idx > 0
        if (
            not prunes
            and not superseded
            and not self._load_collapsed_bytes
            and not structural_candidates
        ):
            return 0
        # Rows the open skipped in memory but left on disk: a fold frees them too.
        total = self._load_collapsed_bytes
        boundary: TranscriptEntry | None = None
        newest_prune = max(
            (
                index
                for index, entry in enumerate(self._entries)
                if entry.type == ENTRY_PRUNE and not self._keeps_prune_row(entry)
            ),
            default=-1,
        )
        for index, entry in enumerate(self._entries):
            if index in superseded:
                # Dropped whole, newline included, exactly as the fold writes it.
                total += len(entry.to_json()) + 1
                continue
            if entry.type == ENTRY_PRUNE and not self._keeps_prune_row(entry):
                total += len(entry.to_json()) + 1
                continue
            original_entry = entry
            modified = False
            if entry.type == ENTRY_MESSAGE and entry.id in prunes:
                entry = _pruned_entry(entry, prunes[entry.id])
                modified = True
            if not skip_structural:
                entry, struct_changed = _fold_structural_entry(
                    index,
                    entry,
                    cut_idx=cut_idx,
                    superseded_compactions=superseded_compactions,
                )
                if struct_changed:
                    modified = True
            if modified:
                total += len(original_entry.to_json()) - len(entry.to_json())
            if index <= newest_prune:
                boundary = entry
        if boundary is not None:
            total -= len(_shrink_marked(boundary).to_json()) - len(boundary.to_json())
        return max(total, 0)

    async def compact_file(
        self, min_reclaim_bytes: int = COMPACT_FILE_THRESHOLD_BYTES, *, opportunistic: bool = False
    ) -> int:
        """Fold prunes, superseded customs and structural bloat, then rewrite the file.

        This is the half of the footprint story that the in-context caps do
        not cover. A tool output the session already blanked still occupies
        its original kilobytes on disk, forever, in a file that only ever
        grows — the exact shape that let a sibling harness accumulate 233 MB
        single-file transcripts and fill a volume. Folding is semantically
        invisible: entry ids, order and types are unchanged, the journal
        entries disappear because their effect is now materialized, and
        :meth:`build_llm_history` produces the same messages either way.

        It ALSO drops superseded collapsible custom entries (see
        :meth:`_superseded_custom_indices`) and — when the session is NOT held
        by an operator hold — folds superseded compaction payloads (beyond the
        newest 2 compactions), pre-compaction assistant ``native_replay`` blobs,
        and oversized (> 4 KiB) non-allowlisted pre-compaction tool ``details``
        keys so live long-running sessions stop growing quadratically across
        compactions.

        Returns the bytes reclaimed (0 when below ``min_reclaim_bytes``, so
        the caller can invoke it every turn without rewriting a large file
        for a few hundred bytes). Crash-safe: the new file is written beside
        the old one and moved over it with an atomic ``os.replace``, so an
        interrupted compaction leaves the original transcript intact.

        SUFFIX-ONLY LOAD (``has_prefix``): the bytes before the newest
        compaction's anchor are copied VERBATIM, never re-rendered, so a prune
        row whose target is a PREFIX row is kept unfolded (the eager path folds
        it). This is intentional: history is unchanged (the replay still
        applies the kept prune), the prefix row index stays valid byte for byte,
        and folding would mean re-reading and rewriting the very rows the lazy
        open exists not to hold. Only prunes of resident rows are folded.
        """
        self._require_writable()
        async with self._lock:
            prunes = self._foldable_prunes()
            superseded = self._superseded_custom_indices()
            skip_structural = self._is_session_held()
            cut_idx, superseded_compactions = (
                (0, set()) if skip_structural else _structural_fold_plan(self._entries)
            )
            structural_candidates = bool(superseded_compactions) or cut_idx > 0
            if (
                not prunes
                and not superseded
                and not self._load_collapsed_bytes
                and not structural_candidates
            ):
                return 0
            before = self.path.stat().st_size if self.path.exists() else 0
            # WHERE the newest prune sat, before the entries carrying that fact
            # are dropped. Folding is meant to be semantically invisible, and
            # without this it is not: a prune's position is what tells a reader
            # which usage readings predate the blanking, and the target row it
            # points at can be hundreds of entries older than the prune itself.
            # Discarding it silently promoted every reading in between back to
            # "current" — measured as three stale figures restored on a folded
            # transcript that correctly reported none before the fold.
            newest_prune = max(
                (
                    index
                    for index, entry in enumerate(self._entries)
                    if entry.type == ENTRY_PRUNE and not self._keeps_prune_row(entry)
                ),
                default=-1,
            )
            folded: list[TranscriptEntry] = []
            boundary = -1
            any_structural_change = False
            for index, entry in enumerate(self._entries):
                if entry.type == ENTRY_PRUNE and not self._keeps_prune_row(entry):
                    continue
                # Superseded roster/newest-wins customs are dropped whole: a
                # newer copy of the same type survives, and nothing reads the
                # older ones. This is what heals a pre-v0.40.0 bloated file.
                if index in superseded:
                    continue
                if entry.type == ENTRY_MESSAGE and entry.id in prunes:
                    entry = _pruned_entry(entry, prunes[entry.id])
                if not skip_structural:
                    entry, struct_changed = _fold_structural_entry(
                        index,
                        entry,
                        cut_idx=cut_idx,
                        superseded_compactions=superseded_compactions,
                    )
                    if struct_changed:
                        any_structural_change = True
                folded.append(entry)
                # Remember which SURVIVING entry is the last one at or before
                # the newest prune. Marked after the loop rather than inside it,
                # because only the final such entry is the boundary — marking
                # every one of them puts the mark on the newest row in the file
                # and a backward scan then stops at the end, refusing the whole
                # history instead of the part that predates the blanking.
                if index <= newest_prune:
                    boundary = len(folded) - 1
            if (
                not prunes
                and not superseded
                and not self._load_collapsed_bytes
                and not any_structural_change
            ):
                return 0
            if boundary >= 0:
                folded[boundary] = _shrink_marked(folded[boundary])
            # Re-serializing and rewriting the WHOLE transcript is proportional
            # to session length (hundreds of ms on a long one), and it runs on
            # the loop every session shares. Off to a worker: the ``_lock`` held
            # across the await keeps it exclusive against appends, and the
            # ``os.replace`` is still atomic, so an interrupted rewrite leaves
            # the original intact exactly as before. The boundary mark is
            # applied ABOVE, so the worker serializes the marked list.
            payload, reclaimed = await asyncio.to_thread(self._render_folded, folded, before)
            # I2: a lazily dropped prefix is NOT rendered from memory (it is not
            # there). When ``skip_bytes == 0``, copy ``[0, prefix_end)`` verbatim;
            # when superseded collapsible rows sit inside the prefix (deferred
            # idle compaction), stream only the surviving ``(offset, length)``
            # spans so dead prefix bytes are actually reclaimed on disk.
            prefix = self._prefix
            prefix_end = prefix.prefix_end if prefix is not None else 0
            filter_prefix = prefix is not None and prefix.skip_bytes > 0
            kept_prefix_bytes = (
                sum(prefix.lengths) if (filter_prefix and prefix is not None) else prefix_end
            )
            reclaimed -= kept_prefix_bytes
            if reclaimed < min_reclaim_bytes:
                return 0
            # A turn has already journalled its prunes. Replacing a long transcript
            # here for a small saving would invalidate every desktop journal ordinal
            # mid-turn. Use the same cumulative size gate as on open, including its
            # absolute cap. Explicit and idle reclamation keep their own minimum.
            if opportunistic and _open_fold_policy(reclaimed, before) == "skip":
                return 0
            # The replace is a filesystem side effect too. A cancellation
            # cannot release the ordering lock until it finishes and the new
            # in-memory index is published, or a later append may be erased
            # by the still-running replace worker.
            # The prefix argument only when there is a prefix: the eager call
            # shape (one argument) is unchanged for patched replacements.
            # Two typed calls rather than a ``(str, int)`` / ``(str,)`` tuple
            # splat, which the type checker could only see as ``str | int``.
            if filter_prefix:
                replace = asyncio.to_thread(
                    self._replace_file, payload, prefix_end, filter_prefix=True
                )
            elif prefix_end:
                replace = asyncio.to_thread(self._replace_file, payload, prefix_end)
            else:
                replace = asyncio.to_thread(self._replace_file, payload)
            worker = asyncio.create_task(replace)
            cancelled = False
            while True:
                try:
                    await asyncio.shield(worker)
                    break
                except asyncio.CancelledError:
                    cancelled = True
                    if worker.done():
                        worker.result()
                        break
            self._entries = folded
            # The rewrite came from ``_entries``, which never held the rows the
            # open skipped, so they are off disk now too.
            self._load_collapsed_bytes = 0
            self._history_generation += 1
            self._display_window_cache = None
            self._entry_ids.clear()
            self._latest_by_type.clear()
            self._latest_custom_entries.clear()
            self._latest_user = None
            self._first_context_tokens = 0
            self._needs_idle_compact = False
            if self._prefix is not None:
                # The prefix rows are still on disk and still indexed: re-seed
                # the whole-journal indexes from the slots captured at the cut.
                self._latest_by_type.update(self._prefix.latest_by_type)
                self._latest_custom_entries.update(self._prefix.latest_custom_entries)
                self._latest_user = self._prefix.latest_user
                self._first_context_tokens = self._prefix.first_context_tokens
            for entry in folded:
                self._index_entry(entry)
            if cancelled:
                raise asyncio.CancelledError
            return reclaimed

    def _foldable_prunes(self) -> dict[str, str | dict[str, Any]]:
        """The prune map ``compact_file`` may fold into rows it rewrites.

        Eager: every prune (unchanged). Lazy: only prunes whose target is a
        RESIDENT row, because only resident rows are rewritten; a prefix row is
        copied byte for byte, so its prune must stay journalled (I2).
        """
        if self._prefix is None:
            return self.pending_prunes()
        resident = {entry.id for entry in self._entries}
        return {
            target: notice
            for target, notice in collect_prunes(self._entries).items()
            if target in resident
        }

    def _keeps_prune_row(self, entry: TranscriptEntry) -> bool:
        """Whether a resident prune row must survive a fold (its target is in the prefix)."""
        return (
            self._prefix is not None
            and entry.type == ENTRY_PRUNE
            and str(entry.payload.get("target")) in self._prefix.positions
        )

    @staticmethod
    def _render_folded(folded: list[TranscriptEntry], before: int) -> tuple[str, int]:
        """Serialize the folded entries and price the rewrite.

        Worker-thread half of :meth:`compact_file`: this is the O(session)
        string building, kept out of the loop. Returns the payload alongside
        the bytes it reclaims so the caller can decide whether the rewrite is
        worth doing without re-measuring.
        """
        payload = "".join(entry.to_json() + "\n" for entry in folded)
        return payload, before - len(payload.encode("utf-8"))

    def _replace_file(
        self, payload: str, prefix_end: int = 0, *, filter_prefix: bool = False
    ) -> None:
        """Write the compacted transcript beside the old one and move it over.

        Worker-thread half of :meth:`compact_file`. Crash safety is the whole
        point of the temp-file dance: ``os.replace`` is atomic, so an
        interrupted compaction leaves the original transcript readable.

        ``prefix_end`` > 0 (a lazily dropped prefix): bytes ``[0, prefix_end)``
        of the CURRENT journal are copied first — verbatim when
        ``filter_prefix=False``, or coalesced surviving ``(offset, length)``
        spans when ``filter_prefix=True`` (reclaiming superseded collapsible
        custom rows from the prefix without loading rows into RAM). After the
        rename the index adopts the new inode (and updated offsets/sidecar when
        filtered), and the first suffix byte is re-checked to start a row.
        """
        from array import array

        tmp = self.path.with_suffix(self.path.suffix + ".compact")
        new_offsets: Any = None
        new_prefix_end = prefix_end
        try:
            with tmp.open("wb") as sink:
                _keep_private(sink.fileno())
                if prefix_end:
                    with self.path.open("rb") as source:
                        self._verify_prefix_source(source)
                        if filter_prefix and self._prefix is not None:
                            new_offsets = array("Q")
                            new_prefix_end = 0
                            span_start = -1
                            span_len = 0

                            def _flush_span() -> None:
                                nonlocal span_start, span_len
                                if span_len <= 0:
                                    return
                                source.seek(span_start)
                                rem = span_len
                                while rem:
                                    chunk = source.read(min(rem, 1 << 20))
                                    if not chunk:
                                        raise _StalePrefix(
                                            f"{self.path}: journal shorter than its prefix"
                                        )
                                    sink.write(chunk)
                                    rem -= len(chunk)
                                span_start = -1
                                span_len = 0

                            for off, length in zip(self._prefix.offsets, self._prefix.lengths):
                                new_offsets.append(new_prefix_end)
                                new_prefix_end += length
                                if span_len > 0 and off == span_start + span_len:
                                    span_len += length
                                else:
                                    _flush_span()
                                    span_start = off
                                    span_len = length
                            _flush_span()
                        else:
                            remaining = prefix_end
                            while remaining:
                                chunk = source.read(min(remaining, 1 << 20))
                                if not chunk:
                                    raise _StalePrefix(
                                        f"{self.path}: journal shorter than its prefix"
                                    )
                                sink.write(chunk)
                                remaining -= len(chunk)
                sink.write(payload.encode("utf-8"))
                if prefix_end:
                    sink.flush()
                    os.fsync(sink.fileno())
            os.replace(tmp, self.path)
            from local_operator.session import _search_dirty

            _search_dirty.note_session(self.directory)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        if prefix_end and self._prefix is not None:
            stat = os.stat(self.path)
            self._prefix.identity = (stat.st_ino, stat.st_dev)
            if new_offsets is not None:
                self._prefix.offsets = new_offsets
                self._prefix.prefix_end = new_prefix_end
                self._prefix.skip_bytes = 0
            with self.path.open("rb") as check:
                check.seek(new_prefix_end)
                if payload and not check.read(7) == b'{"id":"':
                    raise _StalePrefix(f"{self.path}: suffix did not land at the prefix end")
                if new_offsets is not None:
                    from local_operator.session import prefix_cache

                    cache_path = prefix_cache.cache_path_for_session_dir(self.directory)
                    if cache_path is not None:
                        self._join_prefix_save_thread(timeout_s=5.0, cache_path=cache_path)
                        prefix_cache.save_prefix_cache(
                            cache_path,
                            check,
                            self._prefix,
                            self._admitted_command_ids,
                            self._first_context_tokens,
                        )

    def flush(self) -> None:
        """Writes are flushed per append; provided for dispose() symmetry."""
        return None


def _pruned_entry(entry: TranscriptEntry, notice: str | dict[str, Any]) -> TranscriptEntry:
    """``entry`` with its content folded down to ``notice``.

    A fresh entry rather than a mutation: ``reclaimable_bytes`` measures the
    original against the folded form and must not destroy the original to do
    it. ``tool_calls`` are left alone — pruning only ever blanks tool RESULTS,
    and dropping an assistant message's calls would break call/result pairing
    for every provider.
    """
    if isinstance(notice, dict):
        if (
            entry.payload.get("role") == notice.get("role") == "tool"
            and entry.payload.get("tool_call_id") == notice.get("tool_call_id")
            and entry.payload.get("tool_name") == notice.get("tool_name")
        ):
            replacement = dict(notice)
            if "spend_session_id" in entry.payload:
                replacement["spend_session_id"] = entry.payload["spend_session_id"]
            return TranscriptEntry(id=entry.id, ts=entry.ts, type=entry.type, payload=replacement)
        if (
            notice.get("kind") == "tool_calls_arguments"
            and entry.payload.get("role") == "assistant"
            and isinstance(notice.get("tool_calls_arguments"), dict)
        ):
            args_map = notice["tool_calls_arguments"]
            payload = dict(entry.payload)
            raw_calls = payload.get("tool_calls")
            if isinstance(raw_calls, list):
                updated_calls: list[Any] = []
                for tc in raw_calls:
                    if (
                        isinstance(tc, dict)
                        and tc.get("id") in args_map
                        and isinstance(args_map[tc["id"]], dict)
                    ):
                        tc_copy = dict(tc)
                        tc_copy["arguments"] = dict(args_map[tc["id"]])
                        tc_copy.pop("raw_arguments", None)
                        updated_calls.append(tc_copy)
                    else:
                        updated_calls.append(tc)
                payload["tool_calls"] = updated_calls
            provider_payload = dict(payload.get("provider_payload") or {})
            provider_payload["tool_args_pruned"] = True
            # Drop now-invalidated native_replay so compact_file reclaims disk bytes.
            provider_payload.pop("native_replay", None)
            payload["provider_payload"] = provider_payload
            return TranscriptEntry(id=entry.id, ts=entry.ts, type=entry.type, payload=payload)
        return entry
    payload = dict(entry.payload)
    payload["content"] = [TextContent(text=notice).model_dump()]
    provider_payload = dict(payload.get("provider_payload") or {})
    provider_payload["pruned"] = True
    payload["provider_payload"] = provider_payload
    return TranscriptEntry(id=entry.id, ts=entry.ts, type=entry.type, payload=payload)


def _shrink_marked(entry: TranscriptEntry) -> TranscriptEntry:
    """``entry`` marked as sitting at or before a prune that has been folded away.

    :meth:`Transcript.compact_file` materializes the prune journal into the rows
    it targets and drops the journal entries, which is semantically invisible for
    replay — and was NOT invisible for the usage boundary, because a prune's
    POSITION is what says which readings predate the blanking. The target row is
    no substitute: it can be hundreds of entries older than the prune that
    blanked it.

    So the position is preserved as a flag on the last entry that sat at or
    before it. ``provider_payload`` rather than a new entry type, because a new
    type would have to be understood by every reader of the file including older
    builds, where an unknown key on a payload is ignored by construction.
    """
    payload = dict(entry.payload)
    provider_payload = dict(payload.get("provider_payload") or {})
    if provider_payload.get(SHRUNK_KEY):
        return entry
    provider_payload[SHRUNK_KEY] = True
    payload["provider_payload"] = provider_payload
    return replace(entry, payload=payload)


# ---------------------------------------------------------------------------
# Safe structural transcript folding (shared by compact_file & pre-compression)
# ---------------------------------------------------------------------------

#: ``tool.provider_payload.details`` keys preserved unconditionally when folding
#: pre-compaction tool rows. Covers every load-bearing reader audited across the
#: harness: money/profile receipts (:data:`_SKELETON_DETAIL_KEYS`), attachment
#: artifacts, ask gates, fault markers, bridge conversation taint, async job ids,
#: and lightweight structured op metadata. Only non-allowlisted keys whose
#: serialized JSON exceeds :data:`_FOLD_TOOL_DETAIL_MAX_BYTES` are dropped;
#: sibling ``provider_payload`` keys (``context_shrunk_here``, ``pruned``) are
#: always preserved.
_FOLD_PRESERVED_TOOL_DETAIL_KEYS: frozenset[str] = frozenset(_SKELETON_DETAIL_KEYS) | frozenset(
    {
        "artifacts",
        "ask_gate",
        "__fault",
        "conversation_id",
        "ask_id",
        "job_id",
        "video_job_id",
        "op",
        "path",
        "exit_code",
        "timed_out",
    }
)

#: Non-allowlisted pre-compaction ``tool.provider_payload.details`` values
#: strictly larger than 4 KiB (serialized JSON bytes) are dropped during folding.
_FOLD_TOOL_DETAIL_MAX_BYTES = 4 * 1024

#: Number of newest ``compaction`` entries kept 100% intact (giving a 1-compaction
#: ``/fork`` buffer at < 1 MB cost while reclaiming superseded snapcompact payloads).
_FOLD_KEEP_COMPACTIONS = 2


def _serialized_json_bytes(value: Any) -> int:
    """Serialized JSON byte length using the transcript's compact encoder."""
    return len(json.dumps(value, separators=(",", ":")).encode("utf-8"))


def _fold_compaction_entry(entry: TranscriptEntry) -> tuple[TranscriptEntry, bool]:
    """Strip superseded ``snapcompact`` / ``preserved_user_turns`` from a compaction row.

    Keeps ``id``, ``ts``, ``summary``, ``first_kept_entry_id``, ``carried_asks``,
    ``carried_decisions``, ``tokens_before``, ``trigger`` and any non-snapcompact
    ``preserve_data`` keys (such as ``attachments``) intact. Returns ``(entry, False)``
    when the row carries neither field.
    """
    if entry.type != ENTRY_COMPACTION:
        return entry, False
    payload = entry.payload
    has_turns = "preserved_user_turns" in payload
    preserve_data = payload.get("preserve_data")
    has_snap = isinstance(preserve_data, dict) and "snapcompact" in preserve_data
    if not has_turns and not has_snap:
        return entry, False
    new_payload = dict(payload)
    new_payload.pop("preserved_user_turns", None)
    if has_snap and isinstance(preserve_data, dict):
        new_pd = {k: v for k, v in preserve_data.items() if k != "snapcompact"}
        if new_pd:
            new_payload["preserve_data"] = new_pd
        else:
            new_payload.pop("preserve_data", None)
    return replace(entry, payload=new_payload), True


def _fold_pre_cut_message_entry(entry: TranscriptEntry) -> tuple[TranscriptEntry, bool]:
    """Fold provider ciphertext and oversized non-allowlisted tool details pre-cut.

    Only called on ``message`` entries strictly before ``context_cut_index``:
    - ``assistant``: pops ``provider_payload["native_replay"]`` (drops
      ``provider_payload`` if empty).
    - ``tool``: preserves all :data:`_FOLD_PRESERVED_TOOL_DETAIL_KEYS` and all
      sibling ``provider_payload`` keys (e.g. ``context_shrunk_here``, ``pruned``),
      dropping ONLY non-allowlisted ``details`` keys exceeding 4 KiB serialized JSON.
    """
    if entry.type != ENTRY_MESSAGE:
        return entry, False
    payload = entry.payload
    provider_payload = payload.get("provider_payload")
    if not isinstance(provider_payload, dict):
        return entry, False
    role = payload.get("role")
    if role == "assistant":
        if "native_replay" not in provider_payload:
            return entry, False
        new_pp = {k: v for k, v in provider_payload.items() if k != "native_replay"}
        new_payload = dict(payload)
        if new_pp:
            new_payload["provider_payload"] = new_pp
        else:
            new_payload.pop("provider_payload", None)
        return replace(entry, payload=new_payload), True
    if role == "tool":
        # Preserve Team Bridge tool results verbatim: ``bridge_egress.bridge_result_is_inbound``
        # derives inbound taint directly from ``details`` keys (such as ``members``,
        # ``content``, and ``text``), so stripping any >4 KiB key can flip taint in
        # either direction.
        if payload.get("tool_name") == "bridge":
            return entry, False
        details = provider_payload.get("details")
        if not isinstance(details, dict):
            return entry, False
        drop_keys = [
            key
            for key, val in details.items()
            if key not in _FOLD_PRESERVED_TOOL_DETAIL_KEYS
            and _serialized_json_bytes(val) > _FOLD_TOOL_DETAIL_MAX_BYTES
        ]
        if not drop_keys:
            return entry, False
        drop_set = set(drop_keys)
        new_details = {k: v for k, v in details.items() if k not in drop_set}
        new_pp = dict(provider_payload)
        if new_details:
            new_pp["details"] = new_details
        else:
            new_pp.pop("details", None)
        new_payload = dict(payload)
        if new_pp:
            new_payload["provider_payload"] = new_pp
        else:
            new_payload.pop("provider_payload", None)
        return replace(entry, payload=new_payload), True
    return entry, False


def _structural_fold_plan(entries: Sequence[TranscriptEntry]) -> tuple[int, set[int]]:
    """Compute ``(context_cut_index, superseded_compaction_indices)`` for folding."""
    cut_idx = context_cut_index(entries, quiet=True)
    compaction_indices = [i for i, e in enumerate(entries) if e.type == ENTRY_COMPACTION]
    if len(compaction_indices) > _FOLD_KEEP_COMPACTIONS:
        superseded_compactions = set(compaction_indices[:-_FOLD_KEEP_COMPACTIONS])
    else:
        superseded_compactions = set()
    return cut_idx, superseded_compactions


def _fold_structural_entry(
    index: int,
    entry: TranscriptEntry,
    *,
    cut_idx: int,
    superseded_compactions: set[int],
) -> tuple[TranscriptEntry, bool]:
    """Apply the safe structural fold rule to one entry at ``index``."""
    if index in superseded_compactions:
        return _fold_compaction_entry(entry)
    if index < cut_idx and entry.type == ENTRY_MESSAGE:
        return _fold_pre_cut_message_entry(entry)
    return entry, False


def fold_transcript_entries(
    entries: Sequence[TranscriptEntry],
    *,
    lossless: bool = False,
) -> tuple[list[TranscriptEntry], bool]:
    """Pure, testable transcript folding over a parsed entry sequence.

    Applies all four safe archive-folding rules:
    1. Keep the newest 2 ``compaction`` entries 100% intact.
    2. Strip ``preserve_data["snapcompact"]`` and ``preserved_user_turns`` from
       older superseded ``compaction`` entries.
    3. Strictly before ``context_cut_index``, strip ``assistant`` ``native_replay``
       and oversized (> 4 KiB) non-allowlisted ``tool.provider_payload.details`` keys.
    4. Collapse superseded :data:`_COLLAPSIBLE_CUSTOM_TYPES` and fold ``prune``
       entries using :meth:`Transcript.compact_file`'s exact boundary-mark semantics.

    When ``lossless=True`` (held sessions), returns ``(list(entries), False)``
    completely untouched.
    """
    if lossless:
        return list(entries), False
    prunes = collect_prunes(entries)
    cut_idx, superseded_compactions = _structural_fold_plan(entries)
    protected_anchor_ids = {
        str(e.payload["first_kept_entry_id"])
        for e in entries
        if e.type == ENTRY_COMPACTION and isinstance(e.payload.get("first_kept_entry_id"), str)
    }
    newest_by_type: dict[str, int] = {}
    for index, entry in enumerate(entries):
        if entry.type == ENTRY_CUSTOM:
            custom_type = entry.payload.get("custom_type")
            if custom_type in _COLLAPSIBLE_CUSTOM_TYPES:
                newest_by_type[custom_type] = index
    keep_custom = set(newest_by_type.values())
    superseded_customs = {
        index
        for index, entry in enumerate(entries)
        if entry.type == ENTRY_CUSTOM
        and entry.payload.get("custom_type") in _COLLAPSIBLE_CUSTOM_TYPES
        and index not in keep_custom
        and entry.id not in protected_anchor_ids
    }
    newest_prune = max(
        (index for index, entry in enumerate(entries) if entry.type == ENTRY_PRUNE),
        default=-1,
    )
    folded: list[TranscriptEntry] = []
    changed = False
    boundary = -1
    for index, entry in enumerate(entries):
        if entry.type == ENTRY_PRUNE:
            changed = True
            continue
        if index in superseded_customs:
            changed = True
            continue
        if entry.type == ENTRY_MESSAGE and entry.id in prunes:
            entry = _pruned_entry(entry, prunes[entry.id])
            changed = True
        entry, struct_changed = _fold_structural_entry(
            index,
            entry,
            cut_idx=cut_idx,
            superseded_compactions=superseded_compactions,
        )
        if struct_changed:
            changed = True
        folded.append(entry)
        if index <= newest_prune:
            boundary = len(folded) - 1
    if boundary >= 0:
        folded[boundary] = _shrink_marked(folded[boundary])
    return folded, changed


def fold_transcript_file_lines(
    source: Path,
    *,
    lossless: bool = False,
) -> tuple[bool, Iterator[bytes] | None]:
    """Two-pass streaming pre-compression folder over a plain ``transcript.jsonl``.

    Pass 1 scans lines with bounded RAM (discarding each parsed dict immediately)
    to decide whether ANY row is foldable. If nothing needs folding — or when
    ``lossless=True`` (operator holds) — returns ``(False, None)`` so the caller
    streams raw bytes verbatim without touching formatting or malformed rows.

    When folding IS needed, returns ``(True, byte_iterator)`` where Pass 2 streams
    untouched and malformed lines verbatim and re-serializes only modified rows,
    applying the exact same rules as :func:`fold_transcript_entries`.
    """
    if lossless:
        return False, None
    first_line_of: dict[str, int] = {}
    msg_lines_by_id: dict[str, list[int]] = {}
    compaction_rows: list[tuple[int, str | None, bool, bool]] = []
    prune_lines: set[int] = set()
    prunes: dict[str, str | dict[str, Any]] = {}
    newest_prune = -1
    custom_lines_by_type: dict[str, list[tuple[int, str]]] = {}
    pre_cut_bloat_lines: set[int] = set()
    parsed_lines: list[int] = []

    with source.open("rb") as fh:
        for line_idx, raw_line in enumerate(fh):
            if not raw_line.strip():
                continue
            entry = TranscriptEntry.from_json(
                raw_line.decode("utf-8", errors="replace"), warn_malformed=False
            )
            if entry is None:
                continue
            parsed_lines.append(line_idx)
            first_line_of.setdefault(entry.id, line_idx)
            if entry.type == ENTRY_COMPACTION:
                fk = entry.payload.get("first_kept_entry_id")
                fk_is_none = fk is None
                fk_str = fk if isinstance(fk, str) else None
                _, has_bloat = _fold_compaction_entry(entry)
                compaction_rows.append((line_idx, fk_str, fk_is_none, has_bloat))
            elif entry.type == ENTRY_PRUNE:
                prune_lines.add(line_idx)
                newest_prune = line_idx
                target = entry.payload.get("target")
                if target:
                    key = str(target)
                    value = entry.payload.get("replacement", str(entry.payload.get("notice", "")))
                    prunes[key] = _merge_prune_value(prunes.get(key), value)
            elif entry.type == ENTRY_CUSTOM:
                custom_type = entry.payload.get("custom_type")
                if isinstance(custom_type, str) and custom_type in _COLLAPSIBLE_CUSTOM_TYPES:
                    custom_lines_by_type.setdefault(custom_type, []).append((line_idx, entry.id))
            elif entry.type == ENTRY_MESSAGE:
                msg_lines_by_id.setdefault(entry.id, []).append(line_idx)
                _, has_msg_bloat = _fold_pre_cut_message_entry(entry)
                if has_msg_bloat:
                    pre_cut_bloat_lines.add(line_idx)

    # Compute compaction cut line identically to ``context_cut_index``:
    # ``first_kept_entry_id is None`` cuts after the compaction row, whereas a
    # malformed non-string value fails closed to 0 (matching full-history replay).
    if not compaction_rows:
        cut_idx = 0
    else:
        newest_comp_line, newest_fk, newest_fk_is_none, _ = compaction_rows[-1]
        if newest_fk_is_none:
            cut_idx = newest_comp_line + 1
        elif newest_fk is not None:
            cut_idx = first_line_of.get(newest_fk, 0)
        else:
            cut_idx = 0

    protected_anchor_ids = {fk for _, fk, _, _ in compaction_rows if fk is not None}
    if len(compaction_rows) > _FOLD_KEEP_COMPACTIONS:
        superseded_compactions = {
            idx for idx, _, _, has_bloat in compaction_rows[:-_FOLD_KEEP_COMPACTIONS] if has_bloat
        }
    else:
        superseded_compactions = set()

    superseded_customs = {
        idx
        for rows in custom_lines_by_type.values()
        for idx, entry_id in rows[:-1]
        if entry_id not in protected_anchor_ids
    }
    fold_pre_cut = {idx for idx in pre_cut_bloat_lines if idx < cut_idx}
    drop_lines = prune_lines | superseded_customs
    if not (drop_lines or superseded_compactions or fold_pre_cut):
        return False, None

    boundary_line = -1
    if newest_prune >= 0:
        boundary_line = max(
            (idx for idx in parsed_lines if idx <= newest_prune and idx not in drop_lines),
            default=-1,
        )
    prune_target_lines = {
        idx for target in prunes for idx in msg_lines_by_id.get(target, ()) if idx not in drop_lines
    }
    modify_lines = superseded_compactions | fold_pre_cut | prune_target_lines
    if boundary_line >= 0:
        modify_lines.add(boundary_line)

    def _stream() -> Iterator[bytes]:
        with source.open("rb") as fh:
            for line_idx, raw_line in enumerate(fh):
                if line_idx in drop_lines:
                    continue
                if line_idx not in modify_lines:
                    yield raw_line
                    continue
                entry = TranscriptEntry.from_json(
                    raw_line.decode("utf-8", errors="replace"), warn_malformed=False
                )
                if entry is None:
                    yield raw_line
                    continue
                if entry.type == ENTRY_MESSAGE and entry.id in prunes:
                    entry = _pruned_entry(entry, prunes[entry.id])
                if line_idx in superseded_compactions:
                    entry, _ = _fold_compaction_entry(entry)
                elif line_idx < cut_idx and entry.type == ENTRY_MESSAGE:
                    entry, _ = _fold_pre_cut_message_entry(entry)
                if line_idx == boundary_line:
                    entry = _shrink_marked(entry)
                yield (entry.to_json() + "\n").encode("utf-8")

    return True, _stream()


def _journal_injection_ids(entries: Sequence[TranscriptEntry]) -> set[str]:
    """Ids of message entries that were journalled from a harness aside.

    The read path's provenance signal. On the WRITE path the renderer stamps
    each injected message as it mints it, but a turn that only exists inside a
    stored compaction payload has no rendered message to carry a stamp — so
    provenance is recovered from the journal instead: a custom-kind message
    entry records the ``custom_type`` it came from, which is exactly the fact
    the stamp encodes. Verified against the real poisoned record: all 171
    stored turns resolve, 160 to an injection type and 11 to genuine user
    messages.

    Deliberately NOT a text- or shape-based test. Inferring provenance from
    what a message looks like after rendering is the original defect.
    """
    return {
        entry.id
        for entry in entries
        if entry.type == ENTRY_MESSAGE
        and entry.payload.get("kind") == CUSTOM_KIND_CUSTOM
        and entry.payload.get("custom_type")
    }


def _compaction_marker(entry: TranscriptEntry) -> CustomMessage:
    """The in-band row that says a compaction happened here.

    Shared by both replay modes so the marker a reader sees mid-transcript in
    audit mode is the same object shape the model's replay puts at its head —
    one renderer, one payload contract, no second definition to drift.
    """
    details: dict[str, Any] = {"summary": entry.payload.get("summary", "")}
    preserve_data = entry.payload.get("preserve_data")
    if preserve_data is not None:
        details["preserve_data"] = preserve_data
    return CustomMessage(
        id=entry.id,
        custom_type="compaction_summary",
        attribution="system",
        details=details,
    )


def _merge_prune_value(
    prev: str | dict[str, Any] | None,
    nxt: str | dict[str, Any],
) -> str | dict[str, Any]:
    """Merge sequential prune replacements targeting the same message.

    When both ``prev`` and ``nxt`` are ``tool_calls_arguments`` maps, combine
    their per-call-id argument dicts (later wins per call id) so disjoint
    sequential prunes on the same assistant message keep earlier compacted call
    ids instead of overwriting them. All other prune shapes remain last-wins.
    """
    if (
        isinstance(prev, dict)
        and isinstance(nxt, dict)
        and prev.get("kind") == "tool_calls_arguments"
        and nxt.get("kind") == "tool_calls_arguments"
        and isinstance(prev.get("tool_calls_arguments"), dict)
        and isinstance(nxt.get("tool_calls_arguments"), dict)
    ):
        merged = dict(nxt)
        merged["tool_calls_arguments"] = {
            **prev["tool_calls_arguments"],
            **nxt["tool_calls_arguments"],
        }
        return merged
    return nxt


def _collect_prunes_from_residue_zlib(residue_zlib: bytes) -> dict[str, str | dict[str, Any]]:
    """Extract prefix prunes from legacy compressed residue without pinning ``_residue_cache``."""
    import zlib

    if not residue_zlib:
        return {}
    raw_bytes = zlib.decompress(residue_zlib)
    # Fast byte check: compact JSON encodes ``ENTRY_PRUNE`` as ``"prune"``.
    # When no prune rows exist in the prefix, avoid parsing tens of thousands
    # of residue rows altogether.
    if f'"{ENTRY_PRUNE}"'.encode("utf-8") not in raw_bytes:
        return {}
    raw_list = json.loads(raw_bytes)
    if not isinstance(raw_list, list):
        return {}
    prunes: dict[str, str | dict[str, Any]] = {}
    for item in raw_list:
        if (
            isinstance(item, list)
            and len(item) == 4
            and item[2] == ENTRY_PRUNE
            and isinstance(item[3], dict)
        ):
            target = item[3].get("target")
            if not target:
                continue
            key = str(target)
            value = item[3].get("replacement", str(item[3].get("notice", "")))
            prunes[key] = _merge_prune_value(prunes.get(key), value)
    return prunes


def collect_prunes(entries: Sequence[TranscriptEntry]) -> dict[str, str | dict[str, Any]]:
    """Map pruned message id -> notice, over the WHOLE journal.

    Exported because :func:`audit_slice` must not re-derive this from its own
    window. A prune is always appended AFTER the row it targets (see
    :meth:`Transcript.append_prune`), so a prune for a row inside the slice can
    sit arbitrarily far past its end — deriving the map from the slice would
    silently replay pruned tool output the compaction pass already decided was
    dead weight, which is a privacy and a size regression at once. The scan is
    a ``type ==`` test over already-parsed objects, so it costs no rehydration.
    """
    prunes: dict[str, str | dict[str, Any]] = {}
    for entry in entries:
        if entry.type != ENTRY_PRUNE:
            continue
        target = entry.payload.get("target")
        if not target:
            continue
        key = str(target)
        value = entry.payload.get("replacement", str(entry.payload.get("notice", "")))
        prunes[key] = _merge_prune_value(prunes.get(key), value)
    return prunes


def usages_since_newest_shrink(entries: Sequence[TranscriptEntry]) -> list[dict[str, Any]]:
    """Every message entry's ``usage`` payload recorded AFTER the newest shrink,
    oldest first (all of them when nothing shrank).

    Append order is the only place the "after" in that sentence exists.
    :func:`replay_entries` cannot answer it: it puts the compaction marker at the
    HEAD of what it returns and the kept window after it, so the replayed list
    carries pre-pass readings ahead of post-pass ones with nothing to tell them
    apart. The entries know, because they are in the order they happened.

    Why the distinction is worth a function: a kept message still carries the
    ``usage`` it had before the pass shrank the context, and a host that seeds a
    status readout from one reports a context that no longer exists (measured at
    900k against a real 1.7k). But a session that compacted and then ran ten more
    turns has a perfectly good newest reading, and refusing that would be the
    opposite error. Entries after the marker are exactly the readings that
    survived the pass.

    PRUNING moves the boundary too, and it is the case that makes this more than
    a compaction concern. Blanking a tool result shrinks the live context exactly
    as a compaction pass does, but leaves no marker: the journal entry is folded
    away by :meth:`Transcript.compact_file` and the message rows survive
    untouched. Measured against the real pruner: a reading of 640_000 restored
    for a true context of 31_715, which a host installs as exact and hands to the
    compaction gate.

    So the boundary is POSITIONAL for both passes — the newest compaction marker
    or the newest pruned row, whichever is later — and that is not a stylistic
    choice. A filter that merely skipped pruned rows would be dead code: pruning
    only ever blanks ``role == "tool"`` messages (``compaction.pruning``) and
    ``usage`` is only ever set on the ASSISTANT message of a turn
    (``harness.loop``), so the two sets are disjoint by construction and no
    usage-carrying row is ever flagged. That version passed a test which pruned
    an assistant message — a state the production pruner cannot produce — and
    fixed nothing. What is wrong with a pre-prune reading is not the row it sits
    on, it is that it describes a context measured before the shrink, so position
    is the only thing that can express it.

    Both spellings of "pruned" are consulted for the same reason
    :meth:`Transcript.compact_file` exists: the journal entry before a fold, the
    ``provider_payload`` flag on the row afterwards.

    Module-level and parameterised on ``entries`` rather than left as a method
    because the COLD reader only ever holds the journal SUFFIX it read
    (:func:`read_replay_suffix`), never a ``Transcript`` — and it must apply the
    same boundary to it. Callers pass the suffix they already have; nothing here
    reads the filesystem.

    Returns the raw payload dicts rather than ``Usage`` objects: this module is
    the persistence layer and does not own the harness's models, and the caller
    is already parsing them.
    """
    return [dict(entry.payload["usage"]) for entry in usage_entries_since_newest_shrink(entries)]


def usage_entries_since_newest_shrink(entries: Sequence[TranscriptEntry]) -> list[TranscriptEntry]:
    """Keep the journal timestamp beside a seed; provider usage clocks are optional."""
    start = 0
    for index in range(len(entries) - 1, -1, -1):
        entry = entries[index]
        if entry.type in (ENTRY_COMPACTION, ENTRY_PRUNE):
            # A journal entry sits at the moment the shrink HAPPENED, which is
            # what the boundary must be drawn on — not at the row it targets.
            # The targeted tool result may be hundreds of entries older, and the
            # readings in between were all measured before the blanking and so
            # describe the pre-shrink context. Seen in the wild: one real
            # transcript on this machine has its newest prune at entry 88 with
            # its newest usage at 82, and taking the target's position instead
            # restored two stale readings.
            start = index + 1
            break
        if (entry.payload.get("provider_payload") or {}).get(SHRUNK_KEY) or (
            entry.type == ENTRY_MESSAGE
            and (entry.payload.get("provider_payload") or {}).get("pruned")
        ):
            # The FOLDED forms, newest-position-wins by virtue of the scan order.
            # Two of them, because two kinds of file exist:
            #
            # * ``SHRUNK_KEY`` is the mark `compact_file` leaves at the position
            #   the journal entry held (see `_shrink_marked`), so the boundary
            #   lands where the prune actually was. This is the accurate one and
            #   the only one written from now on.
            # * The ``pruned`` flag on the target row is the FALLBACK, for
            #   transcripts folded by a build that predates the mark. Those
            #   exist on disk already — `main` folds journals writing only this
            #   flag — and without it the scan would match nothing, fall through
            #   to the start of the file, and restore every reading in it.
            #
            #   It is the weaker signal: it marks WHICH row was blanked, not
            #   when, and the target sits EARLIER than the prune that blanked
            #   it. So the boundary lands too early and the window is too WIDE —
            #   it can still admit readings taken between the target and the
            #   prune, which is fewer stale figures than admitting the whole
            #   file but not zero. Exact only where the two coincide.
            #
            #   Kept anyway, because the alternative for those files is
            #   restoring everything, and improved only by the mark, which every
            #   fold from here writes.
            start = index + 1
            break
    return [
        entry
        for entry in entries[start:]
        if entry.type == ENTRY_MESSAGE and isinstance(entry.payload.get("usage"), dict)
    ]


def all_usage_rows(entries: Sequence[TranscriptEntry]) -> list[dict[str, Any]]:
    """Every message entry's ``usage`` payload, oldest first, UNCUT.

    Deliberately unbounded by the shrink boundary, and that is the whole point
    of the rebuild it feeds (design §2.2). The boundary exists because a context
    SIZE reading taken before a pass describes a context that no longer exists;
    money is not invalidated by a later rewrite of the context, so restricting
    the sum to survivors would delete spend that was really charged. Measured on
    one real session: every row in the file prices at $324.99, only the 262 rows
    inside the boundary at $36.99 — the boundary silently removes 8.8x of the
    bill. :meth:`Transcript.search_spend_rows` states the same rule for search
    money: "money already spent is not invalidated by a later rewrite of the
    context".

    Module-level and parameterised on ``entries`` for the same reason
    :func:`usages_since_newest_shrink` is: the rebuild reads a real transcript's
    own already-parsed entries, and nothing here touches the filesystem.
    """
    return [
        dict(entry.payload["usage"])
        for entry in entries
        if entry.type == ENTRY_MESSAGE and isinstance(entry.payload.get("usage"), dict)
    ]


#: How a journal reports that rows were DROPPED (not merely rewritten). Nothing
#: writes this today: see the note in ``Session._rebuild_spend``. It exists so the
#: rebuild's ``floor`` has one place to read a real loss from, rather than
#: inferring one from markers that provably remove no money (review R1-4).
LOST_USAGE_KEY = "lost_usage_rows"


def lost_money_rows(entries: Sequence[TranscriptEntry]) -> bool:
    """Whether the file POSITIVELY reports that a money-carrying row is gone.

    The rebuild's ``floor`` is this predicate and nothing else, and what it must
    NOT be is a marker count. This was ``journal_shrank``, which returned True
    for any ``compaction``/``prune`` entry or fold mark, and every writer in this
    module keeps its money when it rewrites:

    * ``_pruned_entry`` replaces ``payload["content"]`` and keeps the rest of the
      payload, so a pruned row's ``usage`` survives — and the only prune call
      site targets tool RESULTS, whose money is ``provider_payload.details
      .search_cost``, also outside ``content``;
    * ``compact_file`` drops prune ENTRIES and superseded collapsible customs
      (the roster, this record), never a message row;
    * the compaction boundary hides older rows from the CONTEXT replay
      (``usages_since_newest_shrink``) without removing them from the file —
      which is exactly why the rebuild must ignore that boundary (§2.2).

    So a marker is evidence of rewriting, not of loss, and marking 494 sessions
    ``≥`` for one spends the meaning the mark was rebuilt to carry (review R1-4).
    ``≥`` is for money the file cannot show, which after this change means calls
    the pricing could not size at all (``CostKnowledge.PARTIAL``).
    """
    for entry in entries:
        payload = entry.payload or {}
        if payload.get(LOST_USAGE_KEY) or (
            (payload.get("provider_payload") or {}).get(LOST_USAGE_KEY)
        ):
            return True
    return False


def context_cut_index(entries: Sequence[TranscriptEntry], *, quiet: bool = False) -> int:
    """Journal index where the CONTEXT replay begins — the compaction cut.

    Extracted so the audit phase starts exactly where the context phase starts,
    from ONE implementation of the rule. The audit chain hands this index to
    :func:`audit_slice` as its first ``end_index``: rows below it are what the
    context replay dropped, rows at and above it are what the model still sees,
    and the two phases therefore tile the journal with no gap and no overlap.
    A second copy of this scan would put a hole or a duplicate at that seam the
    first time either side was edited.

    ``quiet`` suppresses the unresolved-cut error, because the audit pager asks
    this question once per page and a corrupt journal would otherwise log on
    every scroll; the context replay still reports it once per replay.

    COMPACTION ROWS AT OR ABOVE THE CUT ARE DELIBERATELY NOT RENDERED, and the
    asymmetry is not a gap in the tiling. Review round 1 (R2) read the omission
    as unreachable markers; measured in RENDERED order on ``2f95e374dd22`` (61
    compaction rows, cut 1626) it is the opposite. Repeated compaction leaves
    several *superseded* compaction rows inside the kept suffix: each describes
    a boundary the latest compaction has already moved, so the seam it names no
    longer exists in the transcript the reader is looking at. Every compaction
    row BELOW the cut is emitted in place by the audit phase (55 of 55 there),
    and the latest one is emitted at the context head as the live seam — 56
    markers for 56 boundaries that still exist.

    Emitting the remaining 5 would make the marker copy FALSE at each of them.
    ``COMPACTION_MARKER_NOTICE`` claims the history above it is outside the
    model's context; those rows land 3-15 LIVE context rows below the seam, so
    each would sit above rows the agent can still see and assert the reverse —
    reintroducing the inversion D1 was raised to fix. The two suggested routes
    are worse than the symptom: emitting them from the CONTEXT phase breaks
    this PR's central regression guard (``mode="context"`` byte-identical to
    ``build_llm_history`` on 8/8 journals) and pushes the markers' 680 KB
    ``preserve_data`` blocks into the model's own context — measured at
    +3,380,677 bytes, roughly 845k tokens, on this one journal — while
    extending the audit window's first ``end_index`` past the cut re-delivers
    15 message rows the context page already sent.
    """
    compaction_index: int | None = None
    for i in range(len(entries) - 1, -1, -1):
        if entries[i].type == ENTRY_COMPACTION:
            compaction_index = i
            break
    if compaction_index is None:
        return 0
    first_kept_id = entries[compaction_index].payload.get("first_kept_entry_id")
    if first_kept_id is None:
        return compaction_index + 1
    for i in range(len(entries)):
        if entries[i].id == first_kept_id:
            return i
    if not quiet:
        logger.error(
            "first_kept_entry_id %s not found in transcript; replaying full history",
            first_kept_id,
        )
    return 0


def context_preserved_turn_ids(entries: Sequence[TranscriptEntry]) -> set[str]:
    """Ids the CONTEXT replay re-emits at its head from the latest compaction.

    Only the latest compaction's, because only that one's ``preserved_user_turns``
    are hoisted into the model's replay (see :func:`replay_entries`). They carry
    the ORIGINAL row ids, so a two-phase reading chain would deliver each of
    them twice: once hoisted by the context page, once in place by the audit
    page that replays the row it was copied from.

    Used by the audit PAGER to suppress its copy, and deliberately not by
    :func:`replay_entries` in audit mode \u2014 a standalone audit replay is not
    chained with a context replay, so suppressing there would drop a real row
    rather than de-duplicate one.
    """
    for i in range(len(entries) - 1, -1, -1):
        if entries[i].type == ENTRY_COMPACTION:
            if not entries[i].payload.get("preserved_user_turns"):
                return set()
            # Resolved through the SAME shed/cap filter the context replay
            # applies, never off the raw payload. The stored block is not what
            # gets emitted: ``replay_preserved_turns`` drops journalled
            # injections and enforces the cap, so on the reference journal
            # (``bda7b76d34e0``) the payload held 295 turns while the replay
            # emitted 149 rows — which dedupe to the 105 DISTINCT ids this
            # function returns. Those last two are different quantities and
            # are worth keeping apart: the emitted count is what the reader
            # sees, the id set is what suppression is matched against, and one
            # turn can be emitted under more than one row. Suppressing off the
            # raw payload instead would have matched 295 ids against those
            # 105, hiding 190 that no phase then delivered — measured, and
            # exactly the class of silent loss this whole change exists to
            # end. All of these figures track a live journal that keeps
            # growing, so treat them as an order-of-magnitude illustration of
            # the gap rather than a pin; what is invariant is that the payload
            # count EXCEEDS both the emitted count and the id set, which is
            # the whole reason this filter cannot be skipped.
            from local_operator.compaction.cutpoint import replay_preserved_turns

            return {
                str(turn.get("id"))
                for turn in replay_preserved_turns(
                    entries[i].payload,
                    injection_ids=_journal_injection_ids(entries),
                )
                if turn.get("id")
            }
    return set()


def _is_audit_message_row(entry: TranscriptEntry) -> bool:
    # Agent guidance is kept in the journal for model replay, but must not spend
    # one of the human audit pager's bounded message slots.
    return entry.type == ENTRY_MESSAGE and not is_internal_transcript_notice(
        entry.payload.get("custom_type")
    )


def first_message_index(entries: Sequence[TranscriptEntry]) -> int | None:
    """Index of the first audit message row, or ``None`` if there is none.

    The audit chain's termination test. Paging stops when a page's window
    reaches this index and NOT before — that is the whole point of the audit
    phase, so the test lives in one named function rather than as an inline
    ``start == 0`` that a later edit can quietly redefine.
    """
    for index, entry in enumerate(entries):
        if _is_audit_message_row(entry):
            return index
    return None


def audit_slice(
    entries: Sequence[TranscriptEntry],
    attachments: AttachmentStore | None,
    *,
    end_index: int,
    limit: int,
    prunes: dict[str, str | dict[str, Any]] | None = None,
) -> tuple[list[AgentMessage], list[int], int]:
    """Replay a bounded backward window of the FULL journal, for audit reading.

    Returns ``(messages, journal_indices, start_index)``. The per-row journal
    indices are returned rather than recomputed by the caller because the pager
    mints its next backward cursor from the index of the first row it actually
    KEPT after applying its byte budget — which is not necessarily the start of
    this window — and that index must be the same one this replay used or the
    chain skips or repeats rows at the page seam.

    Windowed rather than a full audit replay because the cost difference is the
    whole design: measured on the operator's 231 MB / 17,345-row journal, a
    naive full audit replay is 0.29 s and 47 MB of peak allocation per call,
    while this walks back ``limit`` message rows over the runtime's already
    resident ``_entries`` in under a millisecond. Reading the page off disk
    instead (``read_transcript_page``) measured ~1.03 s on the same journal.
    Serve audit pages from RAM the runtime already holds.

    ``prunes`` is passed in deliberately; see :func:`collect_prunes`.
    """
    entries = list(entries)
    end_index = max(0, min(end_index, len(entries)))
    if prunes is None:
        prunes = collect_prunes(entries)
    # Walk back until ``limit`` audit message rows are in hand. Non-message
    # entries and typed agent guidance do not determine the window's size.
    start = end_index
    counted = 0
    while start > 0 and counted < limit:
        start -= 1
        if _is_audit_message_row(entries[start]):
            counted += 1
    # Never BEGIN a window inside a tool group. A tool result row is rendered
    # on the card of the call above it, so a window whose first row is a result
    # renders a settled call as interrupted until some unrelated scroll happens
    # to fetch the call. The context replay avoids this by computing its group
    # boundaries over the whole history; a bounded window has to extend its own
    # left edge instead. Cheap: results sit immediately after their call, so
    # this walks a handful of rows.
    while start > 0 and start < end_index:
        row = entries[start]
        if row.type != ENTRY_MESSAGE or (
            _is_audit_message_row(row) and row.payload.get("role") != "tool"
        ):
            break
        start -= 1
    out: list[AgentMessage] = []
    indices: list[int] = []
    for offset in range(start, end_index):
        row = entries[offset]
        if row.type == ENTRY_MESSAGE and not _is_audit_message_row(row):
            continue
        message = _replay_row(row, attachments, prunes)
        if message is not None:
            out.append(message)
            indices.append(offset)
    return out, indices, start


def _replay_row(
    entry: TranscriptEntry,
    attachments: AttachmentStore | None,
    prunes: dict[str, str | dict[str, Any]],
) -> AgentMessage | None:
    """Rehydrate one journal row for either replay mode.

    Compaction rows become an in-place marker; message rows rehydrate and pick
    up their prune notice. Everything else is not conversation content.
    """
    if entry.type == ENTRY_COMPACTION:
        return _compaction_marker(entry)
    if entry.type != ENTRY_MESSAGE:
        return None
    message = _entry_to_message(entry, attachments)
    if message is None:
        return None
    notice = prunes.get(entry.id)
    if notice is not None and isinstance(message, Message):
        _apply_prune(message, notice)
    return message


def read_indexed_raw_rows(
    directory: Path,
    index: Any,
    ids: list[str],
    *,
    max_bytes: int = 512 * 1024,
    resolved_path: Path | None = None,
) -> dict[str, Any] | None:
    """PROTOTYPE bounded raw read, NOT an arbitrary settled-body projector.

    The same index's offsets and ordinals share a source witness. A complete
    line/identity check and FD/path recheck refuse rewrites while reading. An
    exact-source scan adds a full descriptor stamp; a persisted index only has
    its legacy signature. Neither makes these raw bodies a settled projection.
    None means source unavailable, never an absence partition.
    """
    if (
        not isinstance(ids, list)
        or len(ids) > 512
        or any(not isinstance(id_, str) or not 1 <= len(id_) <= 128 for id_ in ids)
    ):
        raise ValueError("bounded raw ids required")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("positive byte budget required")
    source = (index.sig.get("inode"), index.sig.get("size"), index.sig.get("mtime"))
    exact_source = getattr(index, "exact_source_stamp", None)
    if resolved_path is not None:
        # Its ranges must come from the resolved file itself, not the live index.
        path = resolved_path
    else:
        # Default callers hold ranges for the plain inode. An archive cannot
        # supply that witness, even if decoded to an identical cache copy.
        if compression.archive_path(directory) is not None:
            return None
        path = directory / TRANSCRIPT_FILENAME
    rows, missing, remaining, unavailable = [], [], [], []
    used = 0

    def witness(st: Any) -> tuple[int, int, float]:
        return st.st_ino, st.st_size, st.st_mtime

    try:
        with path.open("rb") as handle, _verify_page_source(handle, exact_source):
            if witness(os.fstat(handle.fileno())) != source:
                return None
            for id_ in dict.fromkeys(ids):
                span = index.journal_ranges.get(id_)
                if span is None:
                    missing.append(id_)
                    continue
                start, end = span
                if (
                    type(start) is not int
                    or type(end) is not int
                    or not 0 <= start < end <= source[1]
                ):
                    return None
                if end - start > max_bytes:
                    unavailable.append(id_)
                    continue
                if end - start > max_bytes - used:
                    remaining.append(id_)
                    continue
                handle.seek(start)
                raw = handle.read(end - start)
                if len(raw) != end - start or not raw.endswith(b"\n"):
                    return None
                entry = TranscriptEntry.from_json(raw.decode("utf-8"))
                if entry is None or entry.id != id_:
                    return None
                rows.append(entry)
                used += len(raw)
            if witness(os.fstat(handle.fileno())) != source or witness(path.stat()) != source:
                return None
    except (OSError, ValueError, UnicodeError):
        return None
    return {
        "rows": rows,
        "missing": missing,
        "remaining": remaining,
        "unavailable": unavailable,
        "bytes": used,
    }


def project_indexed_source_subset(
    directory: Path,
    index: Any,
    ids: list[str],
    *,
    expected_generation: str,
    through_id: str | None = None,
    raw_budget: int = 512 * 1024,
    encoded_budget: int | None = None,
) -> dict[str, Any] | None:
    """Bounded settled-body getter, NOT metadata bootstrap or viewport adoption.

    Structural inverses were built once in the SAME index. Complete ordinary
    call units and effective prune identities are discovered before one FD read;
    no whole-file replay, selected Transcript, payload cache or new domain.
    Unsupported/intrinsically huge units are terminal, aggregate debt has a
    SMALLER-ID retry. None is unavailable, never invented absence. Publication
    still needs the caller's session/view/body-owed fences. No public flag/DTO.
    """
    from bisect import bisect_right

    from local_operator.network.relay import (
        SESSION_HISTORY_REPLY_BUDGET_BYTES,
        session_history_reply_bytes,
    )
    from local_operator.session.transcript_index import source_projection_fact

    if (
        not isinstance(ids, list)
        or len(ids) > 512
        or any(not isinstance(id_, str) or not 1 <= len(id_) <= 128 for id_ in ids)
    ):
        raise ValueError("at most 512 raw ids of 1..128 characters required")
    if not expected_generation or expected_generation != index.journal_generation:
        return None
    if type(raw_budget) is not int or not 0 < raw_budget <= 512 * 1024:
        raise ValueError("raw budget must be 1..512 KiB")
    budget = SESSION_HISTORY_REPLY_BUDGET_BYTES if encoded_budget is None else encoded_budget
    if type(budget) is not int or not 0 < budget <= SESSION_HISTORY_REPLY_BUDGET_BYTES:
        raise ValueError("invalid encoded frame budget")
    original = list(dict.fromkeys(ids))
    requested = set(original)
    views = index.source_views
    if not views.origins_complete:
        return None
    cut = len(index.source_projection_facts) - 1
    if through_id is not None:
        if through_id not in views.by_id or through_id in views.duplicates:
            return None
        cut = views.by_id[through_id]["seq"]
    if bisect_right(views.unknown_identity_seqs, cut):
        return None
    compaction_at = bisect_right(views.compaction_seqs, cut) - 1
    low, preserved, governing_unknown = 0, frozenset(), False
    if compaction_at >= 0:
        governing = views.compactions[compaction_at]
        preserved = views.preserved_sets[governing["seq"]]
        kept = governing.get("first_kept_entry_id")
        if kept is None:
            low = governing["seq"] + 1
        elif kept not in views.by_id or kept in views.duplicates or views.by_id[kept]["seq"] > cut:
            governing_unknown = True
        else:
            low = views.by_id[kept]["seq"]
        governing_unknown |= bool(governing.get("flags"))
    global_unknown = governing_unknown or bool(bisect_right(views.global_unknown_seqs, cut))
    opaque_causal = bool(bisect_right(views.opaque_causal_seqs, cut))

    def eligible(key: str) -> bool:
        fact = views.by_id.get(key)
        return bool(
            1 <= len(key) <= 128
            and fact
            and key not in views.duplicates
            and key not in preserved
            and fact["seq"] <= cut
            and not (set(fact.get("flags", [])) - {"injection"})
            and fact["source_class"] in {"plain_message", "custom_message"}
        )

    def discover(root: str) -> tuple[set[str], set[str], int] | None:
        members, prune_ids, todo, discovered = set(), set(), [root], {root}
        while todo:
            key = todo.pop()
            if key in members:
                continue
            if not eligible(key):
                return None
            fact = views.by_id[key]
            members.add(key)
            calls = fact.get("call_ids", []) + (
                [fact["result_call_id"]] if fact.get("result_call_id") else []
            )
            if calls and opaque_causal:
                return None
            for call in calls:
                owners, results = views.owners.get(call, []), views.results.get(call, [])
                if len(owners) != 1 or not results or len(results) > 512:
                    return None
                peers = set(owners + results)
                if len(discovered | prune_ids | peers) > 512:
                    return None
                todo.extend(peers - discovered)
                discovered.update(peers)
            prunes = views.prunes.get(key, [])
            effective = bisect_right(views.prune_seqs.get(key, []), cut) - 1
            if effective >= 0:
                prune = prunes[effective]
                if (
                    prune["id"] in views.duplicates
                    or not 1 <= len(prune["id"]) <= 128
                    or prune.get("flags")
                ):
                    return None
                prune_ids.add(prune["id"])
            if len(discovered | prune_ids) > 512:
                return None
        keys = members | prune_ids
        member_seqs = [views.by_id[key]["seq"] for key in members]
        if member_seqs and min(member_seqs) < low <= max(member_seqs):
            return None
        size = sum(index.journal_ranges[key][1] - index.journal_ranges[key][0] for key in keys)
        return (members, prune_ids, size) if size <= raw_budget else None

    status = {key: "remaining" for key in original}
    units, covered = [], set()
    for key in original:
        if key not in views.by_id:
            status[key] = "missing"
        elif global_unknown:
            status[key] = "unavailable"
        elif key not in covered:
            unit = discover(key)
            if unit is None:
                status[key] = "unavailable"
            else:
                units.append(unit)
                covered.update(unit[0])
    # A giant/blocked earlier request cannot monopolize later small units.
    units.sort(key=lambda unit: (unit[2], min(unit[0])))
    selected, admitted, used = set(), [], 0
    for members, prunes, size in units:
        keys = members | prunes
        new = keys - selected
        extra = sum(index.journal_ranges[key][1] - index.journal_ranges[key][0] for key in new)
        if len(requested | selected | keys) > 512 or used + extra > raw_budget:
            continue
        admitted.append((members, prunes))
        selected.update(keys)
        used += extra
    raw = read_indexed_raw_rows(
        directory,
        index,
        sorted(selected, key=lambda key: index.journal_rows[key]),
        max_bytes=raw_budget,
    )
    if raw is None or raw["missing"] or raw["remaining"] or raw["unavailable"]:
        return None
    rows = {row.id: row for row in raw["rows"]}
    # The source-derived facts must also agree with the freshly read bodies.
    # Cache validation alone is not body/causal authority at admission.
    for key, row in rows.items():
        fresh_fact = source_projection_fact(
            {"id": key, "type": row.type, "payload": row.payload}, index.journal_rows[key]
        )
        if fresh_fact != views.by_id[key]:
            return None
    entries, companions, dependency_ids, coordinates = {}, {}, set(), {}

    def envelope(
        states: dict[str, str],
        bodies: dict[str, Any],
        deps: dict[str, Any],
        dep_ids: set[str],
        coords: dict[str, int],
    ) -> dict[str, Any]:
        return {
            "state": "ready",
            "journal_generation": index.journal_generation,
            "entries": sorted(bodies.values(), key=lambda body: body["journal_seq"]),
            "dependency_entries": sorted(deps.values(), key=lambda body: body["journal_seq"]),
            "source_dependency_ids": sorted(dep_ids),
            "journal_ordinals": coords,
            **{
                kind: [key for key in original if states[key] == kind]
                for kind in ("present", "missing", "unavailable", "remaining")
            },
        }

    for members, prunes in admitted:
        roots = members & requested
        notices = collect_prunes([rows[key] for key in prunes])
        bodies, safe = {}, True
        for key in sorted(members, key=lambda item: index.journal_rows[item]):
            row = rows[key]
            content = row.payload.get("content", [])
            if not isinstance(content, list) or any(
                isinstance(block, dict)
                and ATTACHMENT_KEY in block
                and block.get("kind") not in ATTACHMENT_KINDS
                for block in content
            ):
                safe = False
                break
            message = _replay_row(row, None, notices)
            if message is None:
                safe = False
                break
            bodies[key] = {
                "id": key,
                # The stored row's OWN entry time — the wire row's ``ts``.
                "ts": row.ts,
                "journal_seq": index.journal_rows[key],
                # Keep the writer's discriminator explicit beside the typed
                # body; a custom dump alone can parse as a default-user Message.
                "kind": (
                    CUSTOM_KIND_CUSTOM
                    if isinstance(message, CustomMessage)
                    else CUSTOM_KIND_MESSAGE
                ),
                "message": message.model_dump(mode="json"),
            }
        if not safe:
            status.update({key: "unavailable" for key in roots})
            continue
        unit_deps = (members - requested) | prunes
        unit_coords = {key: index.journal_rows[key] for key in members}
        isolated = {
            "state": "ready",
            "journal_generation": index.journal_generation,
            "entries": [bodies[key] for key in sorted(roots)],
            "dependency_entries": [bodies[key] for key in sorted(members - roots)],
            "source_dependency_ids": sorted((members | prunes) - roots),
            "journal_ordinals": unit_coords,
            "present": sorted(roots),
            "missing": [],
            "unavailable": [],
            "remaining": [],
        }
        # Same original partition is retained: metadata alone cannot be truncated.
        if session_history_reply_bytes(0, isolated) > budget:
            status.update({key: "unavailable" for key in roots})
            continue
        candidate_status = {**status, **{key: "present" for key in roots}}
        candidate_entries = {**entries, **{key: bodies[key] for key in roots}}
        candidate_companions = {**companions, **{key: bodies[key] for key in members - requested}}
        candidate_dependencies = dependency_ids | unit_deps
        candidate_coordinates = {**coordinates, **unit_coords}
        candidate = envelope(
            candidate_status,
            candidate_entries,
            candidate_companions,
            candidate_dependencies,
            candidate_coordinates,
        )
        if session_history_reply_bytes(0, candidate) <= budget:
            status, entries, companions = candidate_status, candidate_entries, candidate_companions
            dependency_ids, coordinates = candidate_dependencies, candidate_coordinates
    retry, retry_keys, retry_bytes = [], set(), 0
    for members, prunes, size in units:
        roots = {key for key in members & requested if status[key] == "remaining"}
        keys = members | prunes
        if roots and len(retry_keys | keys) <= 512 and retry_bytes + size <= raw_budget:
            retry.extend(sorted(roots))
            retry_keys.update(keys)
            retry_bytes += size
    result = envelope(status, entries, companions, dependency_ids, coordinates)
    result.update(
        retry_ids=list(dict.fromkeys(retry)),
        retry_smaller_batch=bool(retry) and set(retry) != requested,
        read_ids=list(rows),
        read_bytes=raw["bytes"],
    )
    try:
        st = (directory / "transcript.jsonl").stat()
    except OSError:
        return None
    if (st.st_ino, st.st_size, st.st_mtime) != (
        index.sig.get("inode"),
        index.sig.get("size"),
        index.sig.get("mtime"),
    ):
        return None
    return result if session_history_reply_bytes(0, result) <= budget else None


def replay_entries(
    entries: Sequence[TranscriptEntry],
    attachments: AttachmentStore | None,
    *,
    through_id: str | None = None,
    mode: Literal["context", "audit"] = "context",
    extra_injection_ids: Set[str] = frozenset(),
    extra_prunes: Mapping[str, str | dict[str, Any]] | None = None,
) -> list[AgentMessage]:
    """The replay semantics behind :meth:`Transcript.build_llm_history`.

    ``extra_injection_ids`` / ``extra_prunes`` carry what rows the caller did
    NOT pass would have contributed (a suffix-only transcript's dropped prefix):
    preserved user turns sit before the cut, so their provenance lives in those
    rows, and a prune row is applied by target id wherever it sits. Both
    default to nothing, which is the whole-file behaviour.

    A module function rather than a method so a caller that has read ONLY a
    suffix of the journal (:func:`read_replay_suffix`) replays it through the
    same code path as the whole-file parse, and equivalence between the two is
    a property of one function applied to two inputs rather than two
    implementations kept in step by hand.

    Two MODES, and the separation is load-bearing rather than tidy:

    * ``"context"`` answers *what may the model see* — the latest compaction
      wins and replay starts at its ``first_kept_entry_id``. This is the
      default and it is byte-for-byte what this function has always done;
      every existing caller keeps it, and compaction keeps bounding the model's
      context exactly as before.
    * ``"audit"`` answers *what did the conversation contain* — every message
      row from the journal's start, with a marker in place at each compaction.

    They were ONE function once, and that is precisely the defect this mode
    exists to fix: the display window built its pages from the context replay,
    so on a compacted session the reader could not address rows that were still
    on disk (measured: 97% of a 17,345-row journal unreachable). Do not
    re-merge them, and do not make either one call the other. A future change
    to what the model sees must not become a change to what the audit reader
    can reach, and the reverse would silently grow the model's context.

    Audit mode is strictly simpler than context mode, in two ways worth stating
    because both look like omissions:

    * ``preserved_user_turns`` are NOT re-injected. They are verbatim copies of
      user rows that already sit before the cut, and audit mode replays those
      rows — re-injecting would double every preserved turn AND do so under the
      original ids, which the TUI's mount-time id dedupe would then swallow,
      hiding a real row rather than showing a duplicate.
    * the ``first_kept_entry_id`` fallback is irrelevant: audit mode starts at
      index 0 unconditionally, so the silent-amnesia hazard that fallback
      guards against cannot arise here.
    """
    entries = list(entries)
    if through_id is not None:
        # Select the journal cut BEFORE compaction/prune interpretation.
        # Filtering materialized message IDs afterwards resurrects future
        # prunes and drops the compaction marker/preserved user turns.
        for index in range(len(entries) - 1, -1, -1):
            if entries[index].id == through_id:
                entries = entries[: index + 1]
                break
        else:
            raise ValueError("history cursor is no longer retained")
    if mode == "audit":
        prunes = collect_prunes(entries)
        audited: list[AgentMessage] = []
        for entry in entries:
            message = _replay_row(entry, attachments, prunes)
            if message is not None:
                audited.append(message)
        return audited
    compaction_index: int | None = None
    for i in range(len(entries) - 1, -1, -1):
        if entries[i].type == ENTRY_COMPACTION:
            compaction_index = i
            break
    # Bound on ALL paths, not inside a later gate: the replay block below
    # re-reads the record, and a loop-bound-only binding is both a type
    # checker complaint and a real foot-gun if the gates ever diverge.
    compaction = entries[compaction_index] if compaction_index is not None else None

    start = 0
    prefix: list[AgentMessage] = []
    # The record's stored resume card, when its pass ran in card mode (#3448).
    # Read off the RECORD, not the current settings: replay has no settings,
    # and the record is what knows whether a card exists to replay. Defensively
    # ignored beside a snapcompact archive — the writer never pairs them, and
    # the card has no equivalent for the archive's image frames.
    resume_card: Mapping[str, Any] | None = None
    if compaction is not None:
        stored_card = compaction.payload.get("resume_card")
        preserve = compaction.payload.get("preserve_data")
        if isinstance(stored_card, Mapping) and not (
            isinstance(preserve, Mapping) and preserve.get("snapcompact")
        ):
            resume_card = stored_card
    if compaction is not None:
        prefix.append(_compaction_marker(compaction))
        # User-authored turns that fell into the summarized partition are
        # re-injected VERBATIM right after the marker, so the user's own
        # words survive the pass byte for byte instead of being paraphrased
        # away (see :meth:`append_compaction`). They sit before the cut in
        # the transcript, so the contiguous ``first_kept_entry_id`` suffix
        # below never replays them — the marker payload is the only carrier
        # that reaches a resumed session. Reusing each turn's original id is
        # safe: those message entries live before ``start`` and are not
        # replayed, so there is no duplicate, and the guard that expires
        # stale asides keys on ``CustomMessage`` (a real ``user`` Message is
        # never mistaken for one).
        #
        # EXCEPT in card mode, deliberately: a card-mode record replays the
        # card INSTEAD of this block, so the verbatim-survival guarantee above
        # does not hold for it. That is the documented price of
        # ``compaction.resume_replay = "card"``, not a defect to repair here.
        preserved_turns = compaction.payload.get("preserved_user_turns") or ()
        if preserved_turns and resume_card is None:
            # Lazy import keeps this low-level store free of a hard compaction
            # dependency (the session imports compaction lazily for the same
            # reason). The flag marks these as already-compacted content so a
            # post-resume pass does not re-count them as fresh history.
            from local_operator.compaction.cutpoint import (
                preserved_turn_payload,
                replay_preserved_turns,
            )
            from local_operator.compaction.tokens import invalidate_message_cache

            # The READ path sheds and caps too, or a session already poisoned
            # on disk stays poisoned across a restart no matter what the write
            # path does — the stored block is re-injected verbatim, so the fix
            # has to reach the replay as well.
            #
            # Provenance is resolved against the JOURNAL, not guessed from the
            # text. An earlier revision skipped the filter here on the grounds
            # that "a stored turn has no rendered message to read a marker
            # off" and relied on the cap to evict injections "oldest-first,
            # and they are the oldest". That was wrong twice: injections are
            # typically the NEWEST (session_state arrives every turn), so
            # age-based eviction preferentially dropped the operator's own
            # constraints — and on the real fleet the cap reached only 12% of
            # stored injections at all, because most poisoned blocks sit below
            # the default. A stored turn does have an id, and the entry it
            # names records the ``custom_type`` it was rendered from, which is
            # a provenance lookup rather than a shape-based guess.
            preserved_turns = replay_preserved_turns(
                compaction.payload,
                injection_ids=_journal_injection_ids(entries) | set(extra_injection_ids),
            )

            for turn in preserved_turns:
                message = Message.user(str(turn.get("text", "")))
                turn_id = turn.get("id")
                if isinstance(turn_id, str) and turn_id:
                    message.id = turn_id
                    # Same reuse of an id for rebuilt (text-only) content as
                    # ``replayed_user_message``: drop the original's cached figure.
                    invalidate_message_cache(message)
                message.provider_payload = preserved_turn_payload(turn)
                prefix.append(message)
        # The carried tier — asks still waiting and the newest decisions — rides
        # BESIDE the verbatim block, never inside it. That block is token-capped
        # with oldest-first eviction, so a still-blocked question placed there
        # could be pushed out by newer chatter; this tier is count-bounded and
        # is rebuilt from live state on every pass. It is synthesized here from
        # the marker payload by the SAME renderer the live commit used, so a
        # resumed context matches the one it resumed from message for message.
        #
        # THE ONE DOCUMENTED EXCEPTION to that parity: a card-mode record
        # (``resume_card`` set, #3448). Its resumed context is
        # ``[marker, card, carried, *tail]`` while the live context after the
        # same pass is ``[marker, *preserved, carried, *kept]`` — the operator
        # opted into replaying a short card instead of the verbatim preserved
        # turns and the full kept window, so preserved user turns STOP surviving
        # a resume in that mode — one-way for the session: the next pass
        # harvests from this shortened context, so switching the setting back
        # to "full" afterwards cannot bring the dropped turns back. Rows
        # journalled AFTER the marker are not part of that price and always
        # replay verbatim (see the tail trim below). Do not "restore" the reprint here as a parity
        # fix; the default ("full") record carries no card and stays
        # byte-identical to the live context.
        if resume_card is not None:
            from local_operator.compaction.resume_card import render_resume_card

            card_message = render_resume_card(resume_card, compaction.payload.get("carried_asks"))
            if card_message is not None:
                prefix.append(card_message)
        from local_operator.compaction.carry import (
            CARRIED_ASKS_KEY,
            CARRIED_DECISIONS_KEY,
            render_carried_tier,
        )

        if compaction.payload.get(CARRIED_ASKS_KEY) or compaction.payload.get(
            CARRIED_DECISIONS_KEY
        ):
            carried = render_carried_tier(
                compaction.payload.get(CARRIED_ASKS_KEY),
                compaction.payload.get(CARRIED_DECISIONS_KEY),
            )
            if carried is not None:
                prefix.append(carried)
        # The first kept entry normally sits BEFORE the compaction marker
        # (messages are persisted as they happen; the marker comes last),
        # so the scan covers the whole transcript. If the id no longer
        # resolves (a dropped malformed line, a converter-minted id),
        # replaying from compaction_index + 1 would point PAST the kept
        # window and lose every message compaction promised to preserve.
        # Replaying too much is recoverable at the next compaction; silent
        # amnesia is not, so that case falls back to the full history with
        # an error. See :func:`context_cut_index`, which owns that rule.
        start = context_cut_index(entries)

    prunes = collect_prunes(entries)
    if extra_prunes:
        # Prefix prunes are older than every resident prune; merge resident
        # values over prefix values so sequential tool_calls_arguments prunes
        # combine disjoint call ids instead of overwriting earlier ones.
        merged_prunes: dict[str, str | dict[str, Any]] = dict(extra_prunes)
        for key, value in prunes.items():
            merged_prunes[key] = _merge_prune_value(merged_prunes.get(key), value)
        prunes = merged_prunes
    kept: list[AgentMessage] = []
    for entry in entries[start:]:
        if entry.type != ENTRY_MESSAGE:
            continue
        message = _entry_to_message(entry, attachments)
        if message is None:
            continue
        notice = prunes.get(entry.id)
        if notice is not None and isinstance(message, Message):
            _apply_prune(message, notice)
        kept.append(message)
    if compaction is not None:
        # A carried block is synthesized by every pass, never stored; filter a
        # stray copy out of the kept window so a build that once journalled one
        # cannot accumulate a second copy per resume (the elision-notice class
        # of defect, with the sign flipped: silent growth instead of a wrong
        # count).
        from local_operator.compaction.carry import is_carried_tier

        kept = [message for message in kept if not is_carried_tier(message)]
        # Reapply the epoch's capture-elision record to the KEPT window. The
        # live pass elided superseded captures from the projection it sent
        # and recorded their stable addresses (producer scope, stream,
        # revision) on the compaction payload; source rows and attachment
        # blobs stayed untouched, so replay elides EXACTLY those blocks.
        # Deliberately NOT a count re-derived here: a later turn can
        # retro-supersede a capture the pass protected, so re-deriving a
        # first-N over the resumed segment would drop a block the live
        # session kept and resurrect one it elided (reviewer round 1, C1).
        # A record without identities (every pre-elision record) changes
        # nothing here, and a malformed one degrades to no elision rather
        # than a guess.
        from local_operator.compaction.marker import capture_elision_identities

        identities = capture_elision_identities(compaction.payload)
        if identities:
            from local_operator.compaction.pruning import apply_capture_elisions

            projected, _elided = apply_capture_elisions(
                [message for message in kept if isinstance(message, Message)],
                identities=identities,
            )
            projected_iter = iter(projected)
            kept = [
                next(projected_iter) if isinstance(message, Message) else message
                for message in kept
            ]
    if resume_card is not None and compaction_index is not None:
        # Card mode keeps only the in-flight tail of the PASS-TIME kept window;
        # the card stands in for the rest. Only that window — rows journalled
        # BEFORE the marker — may be trimmed: the card was built at the commit
        # and cannot describe a row written after it, and such a row is in no
        # summary either, so trimming it would silently lose operator turns
        # from every resume and, once the next pass summarizes the truncated
        # context, for good (agent review R1 / QA Q1, round 1). Every
        # post-marker row therefore replays verbatim. Applied LAST so prunes
        # and capture elisions above see the same window the live session did.
        from local_operator.compaction.cutpoint import resume_tail_start
        from local_operator.compaction.resume_card import RESUME_CARD_TAIL_TOKENS

        pre_marker_ids = {
            entry.id for entry in entries[start:compaction_index] if entry.type == ENTRY_MESSAGE
        }
        window_end = 0
        while window_end < len(kept) and kept[window_end].id in pre_marker_ids:
            window_end += 1
        kept = kept[resume_tail_start(kept, RESUME_CARD_TAIL_TOKENS, end=window_end) :]
    return list(prefix) + kept


def resident_entries(transcript: Any) -> list[TranscriptEntry]:
    """The rows a boot/hot-path reader of RECENT history should walk.

    :meth:`Transcript.live_entries` (the resident suffix) when the object has
    it, else ``entries()`` — so host doubles and older embedders that only
    implement ``entries()`` keep working. Use for readers whose answer lies at
    or after the newest compaction's anchor (newest user row, current tool
    call, the compaction marker itself).
    """
    method: Callable[[], Iterable[TranscriptEntry]] | None = getattr(
        transcript, "live_entries", None
    )
    return list(method()) if callable(method) else list(transcript.entries())


def _entry_ts_ms(entry: Any) -> int:
    raw = getattr(entry, "ts", 0)
    if not raw:
        return 0
    return int(float(raw) * 1000)


def prefix_entries_newest_first(transcript: Any) -> Iterator[TranscriptEntry]:
    """Dropped prefix rows newest first, reading only as far back as walked."""
    if getattr(transcript, "has_prefix", False) is not True:
        return
    if isinstance(transcript, Transcript):
        yield from transcript._stream_prefix_rows(reversed(range(transcript.prefix_rows)))
    else:
        # Older embedders can expose a suffix but no indexed reader.
        yield from reversed(transcript.entries()[: transcript.prefix_rows])


def entries_newest_first(transcript: Any) -> Iterator[TranscriptEntry]:
    """Every row newest first, reading only as far back as the caller walks."""
    yield from reversed(resident_entries(transcript))
    yield from prefix_entries_newest_first(transcript)


def prefix_profile_trust_fold(transcript: Any) -> ProfileTrustFold | None:
    """:meth:`Transcript.prefix_profile_trust_fold` with a ``None`` default for doubles."""
    method: Callable[[], ProfileTrustFold | None] | None = getattr(
        transcript, "prefix_profile_trust_fold", None
    )
    return method() if callable(method) else None


def prefix_input_driver(transcript: Any) -> tuple[bool, str | None]:
    """Return ``(handled, driver)`` for a transcript's dropped prefix.

    Returns ``(True, driver)`` for :class:`Transcript` (via O(1) prefix fold or
    bounded older-v1 fallback with zero full materialisation), and
    ``(False, None)`` for duck-typed test doubles that lack the method.
    """
    method: Callable[[], str | None] | None = getattr(
        transcript, "resolve_prefix_input_driver", None
    )
    if callable(method):
        return (True, method())
    return (False, None)


def entries_since_ms(transcript: Any, cutoff_ms: int) -> list[TranscriptEntry]:
    """:meth:`Transcript.entries_since_ms` with a duck-typed fallback for doubles."""
    if isinstance(transcript, Transcript):
        return transcript.entries_since_ms(cutoff_ms)
    rows = resident_entries(transcript)
    if getattr(transcript, "has_prefix", False) is True and not any(
        0 < _entry_ts_ms(row) <= cutoff_ms for row in reversed(rows)
    ):
        return list(transcript.entries())
    return rows


def _is_user_entry(entry: TranscriptEntry) -> bool:
    payload = getattr(entry, "payload", None) or {}
    return getattr(entry, "type", None) == ENTRY_MESSAGE and payload.get("role") == "user"


def user_entries_newest_first(transcript: Any) -> Iterator[TranscriptEntry]:
    """Raw user turns, including notices; each routing policy filters its own."""
    if isinstance(transcript, Transcript):
        yield from filter(_is_user_entry, reversed(transcript.live_entries()))
        if transcript.has_prefix:
            yield from transcript._prefix_users_newest_first()
    else:
        yield from filter(_is_user_entry, entries_newest_first(transcript))


def newest_entry_by_id(transcript: Any, entry_id: str) -> TranscriptEntry | None:
    """Join a replay id to the newest durable occurrence, or none for synthetic ids."""
    if not isinstance(transcript, Transcript) or not transcript.has_prefix:
        return next((row for row in entries_newest_first(transcript) if row.id == entry_id), None)
    for row in reversed(transcript.live_entries()):
        if row.id == entry_id:
            return row
    prefix = transcript._prefix
    assert prefix is not None
    index = prefix.last_position(entry_id)
    if index is None:
        return None
    return transcript._read_prefix_rows(index, index + 1)[0]


def projection_entries(transcript: Any) -> list[TranscriptEntry]:
    """The rows a WHOLE-HISTORY projection reader should walk.

    :meth:`Transcript.history_projection` (prefix residue + suffix) when
    available: every prefix row of a keep-set custom type, every prune, every
    taint/flag source and a money skeleton of every money row — the inputs of
    folds over custom rows, receipts, taint latches and spend. Falls back to
    ``entries()`` for doubles. Not for readers needing message BODIES.
    """
    method: Callable[[], Iterable[TranscriptEntry]] | None = getattr(
        transcript, "history_projection", None
    )
    return list(method()) if callable(method) else list(transcript.entries())


def transcript_prefix_flag(transcript: Any, name: str) -> bool:
    """:meth:`Transcript.prefix_flag` with a False default for doubles."""
    method = getattr(transcript, "prefix_flag", None)
    try:
        return bool(method(name)) if callable(method) else False
    except Exception:  # noqa: BLE001 - a flag probe never fails a caller
        return False


def _admitted_command_id(entry: TranscriptEntry) -> str | None:
    """Extract an explicitly marked producer identity from a transcript row.

    Message IDs belong to the conversation namespace and can collide with
    seeded, imported, compacted, custom, or locally-authored rows. Only the
    transport marker proves that a producer command crossed the durable append
    boundary; released transcripts and malformed fragments have no marker and
    therefore cannot poison admission.
    """
    if entry.type != ENTRY_MESSAGE:
        return None
    payload = entry.payload
    # Producer provenance was introduced with an explicit kind marker. Treating
    # the legacy missing-kind default as producer-eligible lets imported rows
    # claim IDs merely by carrying an unknown extra envelope field.
    if payload.get("kind") != CUSTOM_KIND_MESSAGE:
        return None
    command_id = payload.get("producer_command_id")
    if not isinstance(command_id, str) or not command_id.strip():
        return None
    message = _entry_to_message(entry)
    if not isinstance(message, Message) or message.role != "user":
        return None
    return command_id


def session_entry_times(session: "Session", ids: Iterable[str]) -> dict[str, float]:
    """``{row id: epoch second}`` for ``ids`` of an IN-PROCESS session's transcript.

    The owner-side half of the transcript row clock (the verify fold's elapsed
    span). A viewer is served :meth:`AttachedSession.history_entry_times` — the
    owner's ``{entry id: ts}`` display-page join — but an in-process ``Session``
    has no such member: ``history_entry_times`` is declared on
    ``ViewerSessionProtocol`` alone, and implementing it on ``Session`` would
    make the class satisfy that viewer protocol (the split
    ``tests/unit/session/test_viewer_protocol.py`` pins). So the TUI asks
    through THIS helper, whose parameter is the CONCRETE ``Session``: pyright
    checks ``session.transcript`` against the real class (the documented
    read-only store property), and the host adds no duck-typed probe of its
    own. Rows the transcript never wrote are absent — the caller reads that as
    "unstated", never as a fabricated time.
    """
    transcript = session.transcript
    if transcript is None:
        return {}
    return transcript.entry_times_for(ids)


def _entry_to_message(
    entry: TranscriptEntry, attachments: AttachmentStore | None = None
) -> AgentMessage | None:
    """Rehydrate one message entry; malformed rows are dropped individually."""
    # Bookkeeping rows are not messages and must not be reported as a failed
    # parse. Custom host snapshots (``attention_started``, ``selected_model``,
    # ``system_prefix``, ``todo_snapshot``) and ``prune`` markers are read by
    # their own consumers (``latest_custom``, ``_apply_prune``) and simply are
    # not message payloads, so validating them here only ever produced the
    # same "dropping unparseable transcript message entry" warning a genuinely
    # corrupt MESSAGE row produces — several per resume, which buries the real
    # one during triage. Only a message row that fails to parse is a drop.
    if entry.type != ENTRY_MESSAGE:
        logger.debug("skipping non-message transcript entry %s (%s)", entry.id, entry.type)
        return None
    payload = dict(entry.payload)
    kind = payload.pop("kind", CUSTOM_KIND_MESSAGE)
    # Producer and spend identity belong to the transcript, never the Message
    # schema. Leaving it in makes strict Message decoding reject every valid
    # producer row as an unknown field during both replay and admission checks.
    payload.pop("producer_command_id", None)
    payload.pop("spend_session_id", None)
    # The entry id IS the message id for BOTH kinds — the writer passes
    # ``message.id`` as the entry id and the encoder omits it from the
    # payload, so a custom entry that read its id from the payload would come
    # back with a converter-minted uuid and break the ``first_kept_entry_id``
    # reference the transcript exists to keep stable.
    payload["id"] = entry.id
    if attachments is not None:
        _resolve_attachments(payload, attachments)
    try:
        if kind == CUSTOM_KIND_CUSTOM:
            return CustomMessage.model_validate(payload)
        # Healed on the way IN as well as kept off the disk on the way out:
        # rows written before the encoder guard (any build up to 0.73.2 stored
        # an image-only send as ``[{}, {attachment...}]``) are still on disk,
        # and this is the transcript's one row decoder — replay and the by-id
        # readers all call it — so repairing here heals the row for every
        # consumer of the transcript, not one wire serializer at a time.
        _replay_inline_ui_source(entry, payload)
        message = _without_blank_user_text(Message.model_validate(payload))
        if isinstance(message, Message) and message.role == "assistant":
            message._inline_ui_source_version = entry.inline_ui_source_version
        return message
    except Exception:
        logger.warning("dropping unparseable transcript message entry %s", entry.id)
        return None


def _apply_prune(message: Message, notice: str | dict[str, Any]) -> None:
    """Blank ``message`` the way ``compaction.pruning._blank`` blanked it live.

    Deliberately mirrors that function's shape (notice as the whole content,
    ``provider_payload["pruned"] = True`` layered over the existing payload)
    so a replayed message is indistinguishable from one the running session
    pruned — including for the pruning pass itself, which skips anything
    already flagged and would otherwise re-blank it every turn.
    """
    if isinstance(notice, dict):
        if (
            message.role == notice.get("role") == "tool"
            and message.tool_call_id == notice.get("tool_call_id")
            and message.tool_name == notice.get("tool_name")
        ):
            replacement = Message.model_validate({k: v for k, v in notice.items() if k != "kind"})
            message.content = replacement.content
            message.provider_payload = replacement.provider_payload
            message.is_error = replacement.is_error
            return
        if (
            notice.get("kind") == "tool_calls_arguments"
            and message.role == "assistant"
            and isinstance(notice.get("tool_calls_arguments"), dict)
        ):
            args_map = notice["tool_calls_arguments"]
            if message.tool_calls:
                message.tool_calls = [
                    (
                        call.model_copy(
                            update={"arguments": dict(args_map[call.id]), "raw_arguments": None}
                        )
                        if call.id in args_map and isinstance(args_map[call.id], dict)
                        else call
                    )
                    for call in message.tool_calls
                ]
            message.provider_payload = {
                **(message.provider_payload or {}),
                "tool_args_pruned": True,
            }
        return
    message.content = [TextContent(text=notice)]
    message.provider_payload = {**(message.provider_payload or {}), "pruned": True}
