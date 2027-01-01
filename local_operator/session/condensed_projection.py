"""Pure, host-free condensed transcript projection matching desktop semantics.

This module is the single Python source of truth for condensed session loading.
It implements the exact visibility, turn-run partitioning, cycle election,
segment collapse, internal-receipt-episode, quiet-group, media-ref extraction,
and language-neutral action-bucket summary rules of the desktop canonical model
(`turn-segments.ts`, `turn-collapse-model.ts`, `transcript-rows.ts`,
`trace-fold-model.ts`, `cross-session-visibility.ts`, `receipt-row-model.ts`,
`tool-row-model.ts`, `image-gen-card-model.ts`, `music-gen-tool.ts`).

WHY ONE PURE MODULE (no I/O, no FastAPI, no Pydantic, no locale strings):
- `transcript_index.py` runs :func:`project_run` during its existing single-pass
  and incremental scans to persist compact `CondensedRunSummary` records into
  the SQLite read-model companion.
- `condensed_reader.py` runs the exact same :func:`project_run` during bounded
  cold-streaming fallback and append-suffix hybrid reads, so indexed and cold
  paths cannot diverge.
- `tests/unit/session/test_condensed_projection_parity.py` differential-tests
  this module directly against 100% of `condense.parity.json` (all 120 cases ×
  5 permutations + latch) and `quiet-groups.parity.json` with zero skips and
  zero mismatches.

SAFETY INVARIANTS:
- Positive-collapse fail-safe: any unknown or unrecognized entry type or role
  is marked `unknown=True` and pinned visible verbatim in `entries`, never
  silently collapsed.
- Legacy inline-base64 media (no attachment digest) is never persisted into
  SQLite; rows carrying inline base64 payloads stay pinned visible verbatim in
  `entries`.
- Empty tool-call-only assistant rows paint nothing, so they are omitted from
  `rows`, but remain inside the collapsed segment's raw `[span_start_id..span_end_id]`
  range (and are emitted in `visible_seqs` whenever they own a visible tool row)
  so lazy expand and pinned tool cards always restore `argsByCall`.
"""

from __future__ import annotations

import math
import re
import unicodedata
from bisect import bisect_left, bisect_right

# ``Mapping``/``Sequence``/``Iterable`` come from ``collections.abc``, not
# ``typing``: every ``isinstance(..., Mapping)`` check below then takes the C
# ABC path instead of ``typing``'s Python-level ``__instancecheck__`` shim,
# which on the condensed read path (thousands of checks per page) measured
# ~10% of the read's CPU.
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Callable, Literal

# ---------------------------------------------------------------------------
# Constants mirroring desktop model sources
# ---------------------------------------------------------------------------

QUIET_TURN_TOOL = "no_reply"
CROSS_SESSION_TOOL_NAME = "send"

FOLD_MIN_ACTIONS = 3
FOLD_MIN_RECEIPTS = 2

CONTINUATION_CUSTOMS: frozenset[str] = frozenset(
    {
        "job_result",
        "hub_message",
        "team_bridge_message",
        "monitor_prompt",
    }
)

SILENT_CUSTOM_TYPES: frozenset[str] = frozenset(
    {
        "frontend_state_checkpoint_v1",
        "music_job_v1",
        "session_state",
        "hub_communication",
        "wake_schedule",
        "prune",
    }
)

IMAGE_GEN_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "generate_image",
        "generate_video",
        "generate_voiceover",
        "generate_sound_effect",
    }
)

MUSIC_GEN_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "generate_music",
        "modify_music",
    }
)

VIDEO_GEN_TOOL_NAMES: frozenset[str] = frozenset({"generate_video"})

_MONITOR_ALERT_KINDS: frozenset[str] = frozenset({"disabled", "stalled", "blind"})

BRIDGE_POST_OPS: frozenset[str] = frozenset(
    {
        "channel_post",
        "dm",
        "send",
        "reply",
    }
)

PARTIAL_DELIVERY_STATES: frozenset[str] = frozenset(
    {
        "mailbox",
        "unconfirmed",
        "inbox_only",
        "awaiting_acceptance",
    }
)

INTERRUPTED_FAULTS: frozenset[str] = frozenset({"skipped", "aborted"})

OP_ARG_KEYS: tuple[str, ...] = ("op", "action", "method")
TRUTHY_FLAG_SPELLINGS: frozenset[str] = frozenset({"true", "yes", "y", "t", "on", "1"})

_MCP_PREFIX = "mcp__"
_SENDER_FIELD_MAX_CHARS = 120
# Bounded per-segment intent normalization matching Desktop's `normalizeIntent`.
SEGMENT_INTENT_MAX_CHARS = 120
SEGMENT_MAX_INTENTS = 8
_WHITESPACE_RUN = re.compile(r"\s+")
_TRAILING_SEPARATORS = re.compile(r"[\\/]+$")
_PATH_SEPARATOR = re.compile(r"[\\/]")
_CONTROL_SEQUENCES = re.compile(
    r"(?:\x1b[\]PX^_]|[\x9d\x90\x98\x9e\x9f])(?:(?!\x07|\x1b\\|\x9c)[\s\S])*(?:\x07|\x1b\\|\x9c|$)"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*$"
    r"|\x1b[ -/]+[0-~]"
    r"|\x1b[@-Z\\-_]"
    r"|\x1b$"
    r"|[\x00-\x08\x0b-\x1f\x7f-\x9f]"
)

_PEER_ENVELOPE = re.compile(
    r"^<peer-session-message\s+((?:[^>\"']|\"[^\"]*\"|'[^']*')*)>"
    r"([\s\S]*?)</peer-session-message>\s*$"
)
_PEER_ENVELOPE_TAG = re.compile(r"</?peer-session-message(?:[^>\"']|\"[^\"]*\"|'[^']*')*>")
_UNPARSED_OPEN_TAG = re.compile(r"^<peer-session-message[^>]*>")
_PEER_ENVELOPE_ATTR = re.compile(r"([a-zA-Z_]+)\s*=\s*(?:'([^']*)'|\"([^\"]*)\"|([^\s>]+))")

_HUB_PREAMBLES: dict[str, str] = {
    (
        "This changes your instructions. Apply it from now on, " "and drop work it makes pointless."
    ): "steer",
    (
        "Answer it now with the `hub` tool — a short, direct reply — "
        "then carry on with what you were doing. "
        "Do not restructure your work around the question."
    ): "ask",
    (
        "This is a note, not a question. No reply is needed "
        "unless it changes what you should do."
    ): "note",
}
_HUB_LABEL = re.compile(r"\blabel=(['\"])(.*?)\1")
_HUB_JOB = re.compile(r"\bjob=(['\"])(.*?)\1")
_HUB_ENVELOPE = re.compile(r"^<(parent-message|subagent-message)\b[^>]*>\n([\s\S]*)\n</\1>$")
_MUSIC_DIGEST_RE = re.compile(r"^[a-f0-9]{32}$")
_MEDIA_JOB_ID_RE = re.compile(r"\A[a-zA-Z0-9_-]+\Z")
_VIDEO_CONTENT_TYPE_RE = re.compile(r"\Avideo/[a-z0-9.+-]+\Z", re.IGNORECASE)
_VIDEO_DIGEST_RE = re.compile(r"\A[a-f0-9]{32}\Z")

_COUNT_ORDER: tuple[str, ...] = (
    "class:files",
    "class:searches",
    "class:web",
    "kind:shell",
    "kind:python",
    "class:edits",
    "class:delegated",
    "kind:agent",
    "kind:team",
    "kind:hub",
)

_KIND_SORT: dict[str, str] = {
    "agent": "agent",
    "team": "team",
    "team_delete": "team deletion",
    "hub": "subagent",
    "secret": "secret",
    "project": "project",
    "project_delete": "project deletion",
    "wake": "wake",
    "jobs": "job check",
    "console": "console",
    "network": "network call",
    "browser": "browser action",
    "todo": "todo update",
    "send": "message",
    "ask": "question",
    "wait": "wait",
    "lsp": "code lookup",
    "web_read": "page",
    "list_variables": "variable lookup",
    "read_variable": "variable read",
    "sessions": "session",
}

# Bridge composite ops mirroring bridge-row-model.ts / harness/rows.py
_BRIDGE_KNOWN_OPS: frozenset[str] = frozenset(
    {
        "take_up",
        "ack",
        "send",
        "reply",
        "channels",
        "channel_create",
        "channel_post",
        "channel_history",
        "channel_thread",
        "react",
        "shared_history",
        "dm",
        "directory",
        "profile",
        "search",
    }
)


# ---------------------------------------------------------------------------
# Pure data shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeerSender:
    pid: str = ""
    conversation_name: str = ""
    cwd: str = ""
    session_id: str = ""
    model_label: str = ""


@dataclass(frozen=True)
class HubReceipt:
    body: str = ""
    envelope: str = ""
    direction: str = ""
    label: str = ""
    job_id: str = ""
    sender: PeerSender = field(default_factory=PeerSender)
    expects_reply: bool | None = None
    steer: bool | None = None
    actor: str = ""


@dataclass(frozen=True, slots=True)
class MediaRef:
    id: str
    mime_type: str
    attachment: str | None = None
    data: str | None = None
    kind: str | None = None  # "image" | "video" | "audio" | None
    width: int | None = None
    height: int | None = None
    size_bytes: int | None = None
    duration_s: float | None = None
    name: str | None = None
    source_url: str | None = None

    @property
    def is_picture(self) -> bool:
        return self.kind is None or self.kind == "image"

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "attachment": self.attachment,
            "mime_type": self.mime_type,
            "kind": self.kind,
            "width": self.width,
            "height": self.height,
            "size_bytes": self.size_bytes,
            "duration_s": self.duration_s,
            "name": self.name,
            "source_url": self.source_url,
        }


# SLOTS ON EVERY RECORD THIS MODULE KEEPS PER ROW OR PER SEGMENT, because one
# process holds tens of thousands of them for as long as a conversation is open.
# CPython shares instance-dict keys only up to 30 attributes; a wider record
# (this one, ``CondensedSegmentSummary``) pays a private ~1.5 KB dict EACH, which
# was 32 MB of an ~80 MB index on an 86 MB transcript (21,000 segments).
@dataclass(frozen=True, slots=True)
class CondenseRecord:
    """Host-free representation of one projected desktop TranscriptRecord.

    Timestamps (`ts`) are stored in **milliseconds epoch** internally so all
    parity comparisons against `quiet-groups.parity.json` and desktop models
    operate in the exact same unit; wire serializers convert to seconds epoch
    when emitting `CollapsedSegment`.
    """

    # user|assistant|tool|peer|wake|notice|custom|compaction|supplement|
    # ask_response|ask_timeout|diff_binding|unknown
    kind: str
    id: str
    ts: float = 0.0  # ms epoch
    # Journal linkage (optional for synthetic/parity records)
    entry_id: str = ""
    seq: int | None = None
    # Text / assistant fields
    text: str = ""
    inline_ui: bool = False
    streaming: bool = False
    calls_tools: bool = False
    stop_reason: str | None = None
    # Tool fields
    tool_name: str = ""
    tool_call_id: str = ""
    tool_op: str = ""
    intent: str | None = None
    phase: str = "done"  # done | running | composing | queued
    is_error: bool = False
    stopped: bool = False
    never_sent: bool = False
    not_run_reason: str | None = None
    not_run_kind: str | None = None
    delivery: str | None = None
    duration_s: float | None = None
    started_at: float | None = None  # ms epoch (optional, live/parity tool start)
    ended_at: float | None = None  # ms epoch (optional, live/parity tool end)
    is_music_job: bool = False
    is_video_job: bool = False
    is_image_gen: bool = False
    # True for non-error queued local or relayed `tool(name="ask")` calls that
    # anchor inline ask cards/responses and must split collapsed tool groups.
    is_queued_ask: bool = False
    # A folded thumbnail cannot carry the desktop's explicit apply action.
    is_background_proposal: bool = False
    # Custom / notice / receipt fields
    custom_type: str = ""
    level: str = "info"  # info | warning | error
    complete: bool = False
    body: str = ""
    sender: PeerSender | None = None
    receipt: HubReceipt | None = None
    bridge_sender: str = ""
    has_music_receipt: bool = False
    has_video_receipt: bool = False
    # True only for producer-typed monitor_prompt lifecycle alerts (disabled/stalled/blind).
    monitor_alert: bool = False
    # Media flags (attachment refs vs inline base64)
    has_media: bool = False
    has_inline_media: bool = False
    media_refs: tuple[MediaRef, ...] = ()
    # Fail-safe unknown entry marker (always pinned visible)
    unknown: bool = False
    # True when a tool row's body was dropped by TranscriptIndex size guard
    body_dropped: bool = False
    # Sparse execution-invocation boundary marker (true on the first paintable
    # work/trigger record of a new wake, scheduled task, peer, monitor, or job
    # invocation, derived from `attention_started`).
    invocation_start: bool = False


@dataclass(frozen=True)
class Row:
    record: CondenseRecord
    gap: Literal["turn", "item", "trace", "first"]
    closes_turn: bool


@dataclass(frozen=True)
class TurnSpan:
    opening_index: int
    end_index: int
    opening_user_index: int | None
    boundary: Literal["answer", "quiet", "marker", "end"]
    closing_answer_id: str | None
    quiet_close_id: str | None


@dataclass(frozen=True)
class TurnRun:
    key: str
    opens_with_user_row: bool
    opening_index: int
    end_index: int
    boundary: Literal["answer", "quiet", "marker", "end"]
    closing_answer_id: str | None
    quiet_close_id: str | None


@dataclass(frozen=True)
class TurnCycle:
    start: int
    close_index: int
    cls: Literal["response", "commentary"]
    why: Literal["user", "continuation", "post-terminal", "head-cut"]
    initiators: tuple[str, ...]


@dataclass(frozen=True)
class SegmentSpan:
    from_idx: int
    to_idx: int


@dataclass(frozen=True)
class RunPartition:
    cycles: list[TurnCycle]
    answer: TurnCycle | None
    segments: list[SegmentSpan]
    visible: frozenset[int]


@dataclass(frozen=True)
class CountUnit:
    key: str
    count: int


@dataclass(frozen=True, slots=True)
class ActionBucket:
    """Language-neutral `(name, op, count)` histogram entry."""

    name: str
    op: str | None
    count: int

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "op": self.op, "count": self.count}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ActionBucket:
        op = raw.get("op")
        return cls(
            name=str(raw.get("name") or ""),
            op=str(op) if isinstance(op, str) and op else None,
            count=int(raw.get("count") or 0),
        )


@dataclass(frozen=True)
class QuietGroupSender:
    label: str
    count: int

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "count": self.count}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> QuietGroupSender:
        return cls(label=str(raw.get("label") or ""), count=int(raw.get("count") or 0))


@dataclass(frozen=True)
class QuietGroup:
    key: str
    family: Literal["peer", "wake", "monitor", "job", "mixed"]
    count: int
    first_ts: float | None  # ms epoch in core model; converted to s on wire
    last_ts: float | None
    senders: tuple[QuietGroupSender, ...]
    actions: int
    failed: int
    open: bool
    row_ids: tuple[str, ...]
    reply_requested: int | None = None
    steered: int | None = None

    def to_parity_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "key": self.key,
            "family": self.family,
            "count": self.count,
            "firstTs": self.first_ts,
            "lastTs": self.last_ts,
            "senders": [s.to_dict() for s in self.senders],
            "actions": self.actions,
            "failed": self.failed,
            "open": self.open,
            "rowIds": list(self.row_ids),
        }
        if self.reply_requested:
            out["replyRequested"] = self.reply_requested
        if self.steered:
            out["steered"] = self.steered
        return out

    def to_wire_dict(self, *, ts_in_seconds: bool = True) -> dict[str, Any]:
        scale = 0.001 if ts_in_seconds else 1.0
        return {
            "key": self.key,
            "family": self.family,
            "count": self.count,
            "first_ts": (self.first_ts * scale) if self.first_ts is not None else None,
            "last_ts": (self.last_ts * scale) if self.last_ts is not None else None,
            "senders": [s.to_dict() for s in self.senders],
            "actions": self.actions,
            "failed": self.failed,
            "open": self.open,
            "reply_requested": self.reply_requested,
            "steered": self.steered,
        }


@dataclass(frozen=True)
class InternalEpisodeFacts:
    receipts: int
    first_ts: float | None  # ms epoch in core model
    live: bool
    unsettled: bool

    def to_wire_dict(self, *, ts_in_seconds: bool = True) -> dict[str, Any]:
        scale = 0.001 if ts_in_seconds else 1.0
        return {
            "receipts": self.receipts,
            "first_ts": (self.first_ts * scale) if self.first_ts is not None else None,
            "live": self.live,
            "unsettled": self.unsettled,
        }


@dataclass(frozen=True)
class TurnSummaryFacts:
    duration_s: float | None
    actions: int
    partial: bool
    failed: int
    first_failed_id: str | None
    count_units: tuple[CountUnit, ...]
    action_buckets: tuple[ActionBucket, ...]
    group: QuietGroup | None = None
    receipt_sender: str | None = None
    intents: tuple[str, ...] = ()
    latest_intent: str | None = None
    active_started_at_ms: float | None = None
    active_elapsed_base_s: float | None = None
    first_ts: float | None = None
    last_ts: float | None = None


@dataclass(frozen=True)
class SegmentPlan:
    key: str
    rows: tuple[Row, ...]
    first_id: str
    segment_ids: tuple[str, ...]
    gap: Literal["turn", "item", "trace", "first"]
    after_answer: bool
    label_kind: dict[str, str] | None
    internal: InternalEpisodeFacts | None
    completed: bool
    collapsed: bool
    stamp_ts: float | None
    facts: TurnSummaryFacts
    span: SegmentSpan
    is_split_tail: bool = False


@dataclass(frozen=True)
class RunCollapsePlan:
    key: str
    run: TurnRun
    collapses: bool
    record_ids: tuple[str, ...]
    hidden: tuple[Row, ...]
    gap: Literal["turn", "item", "trace", "first"]
    facts: TurnSummaryFacts
    answer_id: str | None
    stamp_ts: float | None
    segments: tuple[SegmentPlan, ...]


@dataclass(frozen=True)
class CollapsePlan:
    runs: tuple[RunCollapsePlan, ...]


@dataclass(frozen=True)
class FoldAction:
    name: str
    failed: bool
    duration_s: float | None = None
    op: str = ""
    running: bool = False
    executing: bool = False


@dataclass(frozen=True)
class FoldGroup:
    kind: Literal["row", "run"]
    id: str
    rows: tuple[Row, ...]
    count_units: tuple[CountUnit, ...] = ()
    failed_count: int = 0
    live: bool = False


# ---------------------------------------------------------------------------
# Sanitization, sender identity, tool naming & ops
# ---------------------------------------------------------------------------


def sender_field(value: Any) -> str:
    """Port of `receipt-row-model.ts::senderField`."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = _CONTROL_SEQUENCES.sub("", text)
    # Strip Unicode Cf (format) characters matching /\p{Cf}/gu
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    parts = [p for p in _WHITESPACE_RUN.split(text) if p]
    return " ".join(parts)[:_SENDER_FIELD_MAX_CHARS]


def peer_name(sender: PeerSender) -> tuple[str, bool]:
    if sender.conversation_name:
        return sender.conversation_name, True
    cwd = _TRAILING_SEPARATORS.sub("", sender.cwd)
    if cwd:
        parts = _PATH_SEPARATOR.split(cwd)
        base = parts[-1] if parts else ""
        if base:
            return f"{base}/", False
    if sender.session_id:
        return sender.session_id[:8], False
    return "", False


def peer_identity(sender: PeerSender) -> str:
    name, quoted = peer_name(sender)
    if name:
        return f'"{name}"' if quoted else name
    return f"pid {sender.pid}" if sender.pid else "another session"


def peer_fields(details: Mapping[str, Any]) -> tuple[str, PeerSender]:
    """Port of `receipt-row-model.ts::peerFields`."""
    raw_text = details.get("text")
    if raw_text is None:
        raw_text = details.get("detail")
    text = "" if raw_text is None else str(raw_text)
    stripped = text.strip()
    match = _PEER_ENVELOPE.match(stripped)
    attrs: dict[str, str] = {}
    if match:
        for attr in _PEER_ENVELOPE_ATTR.finditer(match.group(1)):
            attrs[attr.group(1)] = attr.group(2) or attr.group(3) or attr.group(4) or ""
    inner = match.group(2) if match else ""
    raw_body = details.get("body")
    body_str = "" if raw_body is None else str(raw_body).strip()
    chosen = body_str or inner or ("" if match else _UNPARSED_OPEN_TAG.sub("", stripped, count=1))
    body = _PEER_ENVELOPE_TAG.sub("", chosen).strip()
    raw_sender = details.get("sender")
    sender_map = raw_sender if isinstance(raw_sender, Mapping) else {}

    def _pick(from_sender: Any, from_env: str | None) -> str:
        return sender_field(from_sender) or sender_field(from_env)

    sender = PeerSender(
        pid=_pick(sender_map.get("pid"), attrs.get("from_pid")),
        conversation_name=_pick(sender_map.get("conversation_name"), attrs.get("conversation")),
        cwd=_pick(sender_map.get("cwd"), None),
        session_id=_pick(sender_map.get("session_id"), None),
        model_label=_pick(sender_map.get("model_label"), attrs.get("model")),
    )
    return body, sender


def hub_fields(details: Mapping[str, Any]) -> HubReceipt:
    """Port of `receipt-row-model.ts::hubFields`."""
    raw_text = details.get("text")
    envelope = raw_text if isinstance(raw_text, str) else ""
    matched = _HUB_ENVELOPE.match(envelope)
    parsed_body: str | None = matched.group(2) if matched else None
    separator = parsed_body.find("\n\n") if parsed_body is not None else -1
    raw_dir = details.get("direction")
    parent_envelope = bool(
        matched
        and matched.group(1) == "parent-message"
        and (raw_dir is None or raw_dir == "" or raw_dir == "to_child")
    )
    preamble = (
        _HUB_PREAMBLES.get((parsed_body or "")[:separator])
        if parent_envelope and separator >= 0
        else None
    )
    if matched and matched.group(1) == "parent-message" and preamble:
        parsed_body = (parsed_body or "")[separator + 2 :]
    if isinstance(raw_dir, str):
        direction = raw_dir
    elif matched and matched.group(1) == "subagent-message":
        direction = "to_parent"
    elif preamble:
        direction = "to_child"
    else:
        direction = ""

    raw_body = details.get("body")
    if isinstance(raw_body, str):
        body = raw_body
    elif parsed_body and parsed_body.strip():
        body = parsed_body
    else:
        body = envelope

    first_line = matched.group(0).split("\n", 1)[0] if matched else ""
    label_match = _HUB_LABEL.search(first_line) if matched else None
    job_match = _HUB_JOB.search(first_line) if matched else None
    label = sender_field(
        details.get("label")
        if details.get("label") is not None
        else (label_match.group(2) if label_match else None)
    )
    job_id = sender_field(
        details.get("job_id")
        if details.get("job_id") is not None
        else (job_match.group(2) if job_match else None)
    )
    _, sender = peer_fields(details)

    raw_reply = details.get("expects_reply")
    if isinstance(raw_reply, bool):
        expects_reply: bool | None = raw_reply
    elif "expects_reply" not in details and preamble:
        expects_reply = preamble == "ask"
    else:
        expects_reply = None

    raw_steer = details.get("steer")
    if isinstance(raw_steer, bool):
        steer: bool | None = raw_steer
    elif "steer" not in details and preamble:
        steer = preamble == "steer"
    else:
        steer = None

    raw_actor = details.get("actor")
    actor = raw_actor.strip() if isinstance(raw_actor, str) else ""

    return HubReceipt(
        body=body,
        envelope=envelope,
        direction=direction,
        label=label,
        job_id=job_id,
        sender=sender,
        expects_reply=expects_reply,
        steer=steer,
        actor=actor,
    )


def _bridge_sender_name(details: Mapping[str, Any]) -> str:
    """Extract a sanitized sender display name from a ``team_bridge_message`` details mapping."""
    bridge_receipt = details.get("bridge_receipt")
    if isinstance(bridge_receipt, Mapping):
        br_sender = bridge_receipt.get("sender")
        if isinstance(br_sender, Mapping):
            raw_name = br_sender.get("name")
            if isinstance(raw_name, str):
                name = sender_field(raw_name)
                if name:
                    return name
    raw_sender = details.get("sender")
    if isinstance(raw_sender, Mapping):
        for key in ("name", "conversation_name"):
            raw_val = raw_sender.get(key)
            if isinstance(raw_val, str):
                name = sender_field(raw_val)
                if name:
                    return name
    raw_label = details.get("label")
    return sender_field(raw_label) if isinstance(raw_label, str) else ""


def display_name(tool_name: str) -> str:
    """Port of `tool-row-model.ts::displayName`."""
    name = tool_name.strip()
    if not name.lower().startswith(_MCP_PREFIX):
        return name
    rest = name[len(_MCP_PREFIX) :]
    split = rest.find("_")
    if split <= 0:
        return rest or name
    return rest[split + 1 :] or rest


def tool_op(args: Mapping[str, Any] | None) -> str:
    """Port of `tool-row-model.ts::toolOp`."""
    if not isinstance(args, Mapping):
        return ""
    for key in OP_ARG_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            token = value.strip().lower()
            remove = args.get("remove")
            removes = (
                remove is True
                or (type(remove) is int and remove == 1)
                or (isinstance(remove, str) and remove.lower() in TRUTHY_FLAG_SPELLINGS)
            )
            if token == "milestone" and removes:
                return "milestone-remove"
            if token == "react" and removes:
                return "react-remove"
            if token == "ack":
                state = args.get("state")
                if isinstance(state, str):
                    st = state.strip().lower()
                    if st == "working":
                        return "ack-working"
                    if st == "done":
                        return "ack-done"
            return token
    return ""


def ledger_name(record: CondenseRecord) -> str:
    if record.kind == "tool":
        return display_name(record.tool_name)
    if record.kind in ("peer", "wake"):
        return display_name(record.kind)
    return ""


def is_partial_delivery(state: str | None) -> bool:
    return state in PARTIAL_DELIVERY_STATES


def is_interrupted_fault(fault: Any) -> bool:
    return fault in INTERRUPTED_FAULTS


def is_image_gen_tool(tool_name: str) -> bool:
    return tool_name in IMAGE_GEN_TOOL_NAMES


def is_music_gen_tool(tool_name: str) -> bool:
    return tool_name in MUSIC_GEN_TOOL_NAMES


def is_video_gen_tool(tool_name: str) -> bool:
    return tool_name in VIDEO_GEN_TOOL_NAMES


def _has_progress_details_discriminator(details: Any) -> bool:
    """Port of ``tool-row-model.ts::progressDetailsFrom`` discriminator gate.

    The desktop reducer only attaches ``record.details`` when the payload carries
    at least one progress-contract discriminator key, so ``ownsDetachedMusicJob``
    cannot trigger on rows that lack them.
    """
    if not isinstance(details, Mapping):
        return False
    if any(
        key in details for key in ("stage", "error_type", "billing_basis", "settled", "artifacts")
    ):
        return True
    total = details.get("total")
    item = details.get("item")
    return (
        isinstance(total, (int, float))
        and not isinstance(total, bool)
        and isinstance(item, (int, float))
        and not isinstance(item, bool)
    )


def music_job_id_of(details: Any) -> str | None:
    if not isinstance(details, Mapping) or details.get("material") != "music":
        return None
    job_id = details.get("job_id")
    return job_id if isinstance(job_id, str) and job_id else None


def is_music_receipt(details: Any) -> bool:
    return (
        isinstance(details, Mapping)
        and details.get("material") == "music"
        and isinstance(details.get("tracks"), list)
    )


def _music_receipt_media_refs(details: Mapping[str, Any]) -> list[MediaRef]:
    tracks = details.get("tracks")
    if not isinstance(tracks, list):
        return []
    artifacts = details.get("artifacts")
    art_list = (
        [a for a in artifacts if isinstance(a, Mapping)] if isinstance(artifacts, list) else []
    )
    refs: list[MediaRef] = []
    for track in tracks:
        if not isinstance(track, Mapping):
            continue
        tid = track.get("id")
        if not isinstance(tid, str) or not tid:
            continue
        for art in art_list:
            if art.get("track_id") != tid:
                continue
            digest = art.get("digest")
            if not isinstance(digest, str) or not _MUSIC_DIGEST_RE.match(digest):
                continue
            ct = art.get("content_type")
            refs.append(
                MediaRef(
                    id=f"music:{tid}:{art.get('artifact_id')}:{art.get('role')}",
                    attachment=digest,
                    data=None,
                    mime_type=ct if isinstance(ct, str) and ct else "audio/mpeg",
                    kind="audio",
                    size_bytes=_int_or_none(art.get("size_bytes")),
                    duration_s=_float_or_none(art.get("duration_s")),
                    name=art.get("name") if isinstance(art.get("name"), str) else None,
                )
            )
    return refs


def _media_job_id(value: Any) -> str | None:
    return value if isinstance(value, str) and _MEDIA_JOB_ID_RE.match(value) else None


def _video_digest(details: Mapping[str, Any]) -> str | None:
    digest = details.get("digest")
    if isinstance(digest, str) and _VIDEO_DIGEST_RE.match(digest):
        return digest
    digests = details.get("digests")
    if isinstance(digests, list):
        for item in digests:
            if isinstance(item, str) and _VIDEO_DIGEST_RE.match(item):
                return item
    return None


def is_video_receipt(details: Any) -> bool:
    """Port of Desktop ``transcript-reducer.ts::videoReceiptOf`` structural gate."""
    if not isinstance(details, Mapping):
        return False
    raw_job = details.get("job")
    job = _media_job_id(raw_job if raw_job is not None else details.get("job_id"))
    if (
        not job
        or not _media_job_id(details.get("job_id"))
        or not isinstance(details.get("content_type"), str)
        or not _VIDEO_CONTENT_TYPE_RE.match(details["content_type"])
        or (details.get("media_result") is not True and _media_job_id(raw_job) is None)
        or ("material" in details and details["material"] != "video")
    ):
        return False
    return True


def _video_receipt_media_refs(details: Mapping[str, Any]) -> list[MediaRef]:
    raw_job = details.get("job")
    job = _media_job_id(raw_job if raw_job is not None else details.get("job_id"))
    digest = _video_digest(details)
    ct = details.get("content_type")
    if not job or not digest or not isinstance(ct, str) or not _VIDEO_CONTENT_TYPE_RE.match(ct):
        return []
    raw_dur = details.get("duration_s")
    dur = (
        float(raw_dur)
        if isinstance(raw_dur, (int, float))
        and not isinstance(raw_dur, bool)
        and math.isfinite(raw_dur)
        and raw_dur > 0
        else None
    )
    return [
        MediaRef(
            id=f"video:{job}:{digest}",
            attachment=digest,
            data=None,
            kind="video",
            mime_type=ct,
            duration_s=dur,
        )
    ]


def _video_status_completed_receipt(details: Any) -> dict[str, Any] | None:
    """Port of Desktop ``tool-result-details.ts::videoStatusDetails`` + ``toolResultFacts``.

    Accepts both terminal status rereads (``state == "completed"``, ``job_id``)
    and direct cold polls (``state`` and ``job_id`` absent, ``job`` present),
    rejecting faulted or non-video payloads.
    """
    if (
        not isinstance(details, Mapping)
        or details.get("__fault")
        or ("material" in details and details["material"] != "video")
    ):
        return None
    direct = details.get("state") is None and details.get("job_id") is None
    job = _media_job_id(details.get("job") if direct else details.get("job_id"))
    if not job or (details.get("job") is not None and details.get("job") != job):
        return None
    if not direct and details.get("state") != "completed":
        return None
    ct = details.get("content_type")
    if not isinstance(ct, str) or not _VIDEO_CONTENT_TYPE_RE.match(ct):
        return None
    raw_dur = details.get("duration_s")
    dur = (
        float(raw_dur)
        if isinstance(raw_dur, (int, float))
        and not isinstance(raw_dur, bool)
        and math.isfinite(raw_dur)
        and raw_dur > 0
        else None
    )
    return {
        "job": job,
        "job_id": job,
        "content_type": ct,
        "digest": _video_digest(details),
        "duration_s": dur,
    }


def video_job_id_of(
    tool_name: str,
    *,
    phase: str,
    is_error: bool,
    stopped: bool,
    never_sent: bool,
    not_run_kind: str | None,
    not_run_reason: str | None,
    has_media: bool,
    details: Any,
) -> str | None:
    """Port of Desktop ``image-gen-card-model.ts::videoJobIdOf``.

    Matches only a settled, successful detached registration
    (``stage == "queued"`` without inline media or any fault).
    """
    if (
        not is_video_gen_tool(tool_name)
        or phase != "done"
        or is_error
        or stopped
        or never_sent
        or not_run_kind
        or not_run_reason
        or has_media
        or not isinstance(details, Mapping)
        or details.get("stage") != "queued"
        or details.get("__fault")
    ):
        return None
    return _media_job_id(details.get("job_id"))


def _float_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _is_image_block(block: Mapping[str, Any]) -> bool:
    if block.get("type") == "image":
        return True
    att = block.get("attachment")
    if isinstance(att, str) and att:
        return True
    data = block.get("data")
    return isinstance(data, str) and len(data) > 0


def _artifact_kind(block: Mapping[str, Any]) -> str | None:
    kind = block.get("kind")
    if kind not in ("image", "video", "audio"):
        return None
    if (
        isinstance(block.get("content_type"), str)
        or isinstance(block.get("attachment"), str)
        or isinstance(block.get("source_url"), str)
    ):
        return kind
    return None


def message_text(message: Mapping[str, Any] | None) -> str:
    """Port of `transcript-reducer.ts::messageText`."""
    if not isinstance(message, Mapping):
        return ""
    content = message.get("content")
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, Mapping):
            continue
        if _is_image_block(block) or _artifact_kind(block) is not None:
            continue
        btype = block.get("type")
        if btype is not None and btype != "text":
            continue
        text = block.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "".join(parts)


def extract_media_refs(
    message: Mapping[str, Any] | None, record_id: str
) -> tuple[list[MediaRef], bool]:
    """Port of `transcript-reducer.ts::extractImages`.

    Returns ``(refs, has_inline_base64)``. A block with inline ``data`` and NO
    ``attachment`` digest sets ``has_inline_base64 = True`` so callers keep the
    row verbatim in ``entries`` instead of serializing base64 bytes into SQLite.
    """
    if not isinstance(message, Mapping):
        return [], False
    content = message.get("content")
    if not isinstance(content, list):
        return [], False
    refs: list[MediaRef] = []
    has_inline = False
    for block in content:
        if not isinstance(block, Mapping):
            continue
        if block.get("type") == "document":
            continue
        kind = _artifact_kind(block)
        if kind is None and not _is_image_block(block):
            continue
        raw_data = block.get("data")
        data = raw_data if isinstance(raw_data, str) and raw_data else None
        raw_att = block.get("attachment")
        att = raw_att if isinstance(raw_att, str) and raw_att else None
        if data is not None and att is None:
            has_inline = True
        ct = block.get("content_type")
        mt = block.get("mime_type")
        mime_type = (
            ct
            if isinstance(ct, str) and ct
            else (mt if isinstance(mt, str) and mt else "image/png")
        )
        if kind is not None:
            refs.append(
                MediaRef(
                    id=f"{record_id}:{len(refs)}",
                    attachment=att,
                    data=data,
                    mime_type=mime_type,
                    kind=kind,
                    width=_int_or_none(block.get("width")),
                    height=_int_or_none(block.get("height")),
                    size_bytes=_int_or_none(block.get("size_bytes")),
                    duration_s=_float_or_none(block.get("duration_s")),
                    name=(
                        block.get("name")
                        if isinstance(block.get("name"), str) and block.get("name")
                        else None
                    ),
                    source_url=(
                        block.get("source_url")
                        if isinstance(block.get("source_url"), str) and block.get("source_url")
                        else None
                    ),
                )
            )
        else:
            refs.append(
                MediaRef(
                    id=f"{record_id}:{len(refs)}",
                    attachment=att,
                    data=data,
                    mime_type=mime_type,
                )
            )
    return refs, has_inline


# ---------------------------------------------------------------------------
# Core predicates (turn-segments.ts, transcript-rows.ts, turn-collapse-model.ts)
# ---------------------------------------------------------------------------


def is_quiet_turn_call(record: CondenseRecord) -> bool:
    return record.kind == "tool" and record.tool_name == QUIET_TURN_TOOL


def is_quiet_turn_close(record: CondenseRecord) -> bool:
    if not is_quiet_turn_call(record):
        return False
    if record.phase != "done":
        return False
    if record.is_error:
        return False
    if record.stopped:
        return False
    if record.never_sent:
        return False
    if record.not_run_reason is not None:
        return False
    if is_interrupted_fault(record.not_run_kind):
        return False
    return True


def trigger_of(record: CondenseRecord) -> str | None:
    if record.kind == "user":
        return "user"
    if record.kind == "peer":
        return "peer"
    if record.kind == "wake":
        return "wake"
    if record.kind == "custom":
        if record.custom_type == "team_bridge_message":
            return "peer"
        if record.custom_type in CONTINUATION_CUSTOMS:
            return record.custom_type
    return None


def reports_completed_thought(record: CondenseRecord) -> bool:
    return record.kind == "assistant" and not record.streaming and record.stop_reason == "stop"


def is_final_response(record: CondenseRecord) -> bool:
    return (
        record.kind == "assistant"
        and not record.streaming
        and not record.calls_tools
        and len(record.text) > 0
    )


def is_completion_marker(record: CondenseRecord) -> bool:
    return record.kind == "notice" and record.complete


def boundary_kind_of(record: CondenseRecord) -> Literal["compaction", "terminal"] | None:
    if record.kind == "compaction":
        return "compaction"
    if record.kind == "notice":
        return "terminal" if is_completion_marker(record) else None
    if record.kind == "custom":
        return "terminal" if record.level == "error" else None
    return None


def is_terminal_marker(record: CondenseRecord) -> bool:
    return boundary_kind_of(record) == "terminal"


def paints_something(record: CondenseRecord) -> bool:
    if record.kind != "assistant":
        return True
    return bool(record.text or record.inline_ui)


def is_statement_row(record: CondenseRecord) -> bool:
    return record.kind in ("notice", "compaction", "custom", "peer", "wake", "supplement")


def is_trace_like(record: CondenseRecord) -> bool:
    return record.kind in ("tool", "notice", "compaction", "custom", "peer", "wake")


def receipt_family_of(record: CondenseRecord) -> str | None:
    if record.kind == "peer":
        return "incoming"
    if record.kind == "wake":
        return "wake"
    if record.kind != "custom":
        return None
    if record.custom_type in ("hub_message", "team_bridge_message"):
        return "incoming"
    if record.custom_type == "job_result":
        return "job_result"
    if record.custom_type == "monitor_prompt":
        return "monitor_prompt"
    return None


def is_internal_receipt(record: CondenseRecord) -> bool:
    return receipt_family_of(record) is not None


def is_cross_session_record(record: CondenseRecord) -> bool:
    """Port of `cross-session-visibility.ts` hidden set."""
    return record.kind == "peer" or (
        record.kind == "tool" and record.tool_name == CROSS_SESSION_TOOL_NAME
    )


def visible_records(
    records: Sequence[CondenseRecord], hide_cross_session: bool
) -> list[CondenseRecord]:
    if not hide_cross_session:
        return list(records)
    return [r for r in records if not is_cross_session_record(r)]


def stays_visible_while_collapsed(record: CondenseRecord) -> bool:
    # Settled ask answers, deadline notices, and queued local/relayed `ask`
    # tool calls stay visible outside collapsed tool groups so the user always
    # sees questions inline where they were asked (splitting long tool runs at
    # each ask site instead of bunching responses at the bottom). Monitor
    # lifecycle alerts (disabled/stalled/blind) stay pinned inline so a watch
    # unable to report changes is never hidden behind a work bar. Mid-turn
    # context compaction rolls cleanly into its enclosing tool group instead of
    # splitting `[tool 1, compaction, tool 2]` into two groups. Standalone
    # post-answer compaction stays visible via `is_statement_row`, and quiet
    # groups explicitly keep compaction as a splitter below.
    if record.kind in ("ask_response", "ask_timeout"):
        return True
    if record.kind == "custom" and record.monitor_alert:
        return True
    if record.kind == "tool" and (record.is_queued_ask or record.is_background_proposal):
        return True
    return is_terminal_marker(record)


def is_failed_call(record: CondenseRecord) -> bool:
    if record.kind != "tool":
        return False
    if not record.is_error:
        return False
    if is_partial_delivery(record.delivery):
        return False
    if record.never_sent:
        return False
    if record.not_run_reason is not None:
        return False
    if record.stopped:
        return False
    if is_interrupted_fault(record.not_run_kind):
        return False
    return True


def owns_detached_music_job(record: CondenseRecord) -> bool:
    return record.kind == "tool" and is_music_gen_tool(record.tool_name) and record.is_music_job


def owns_detached_media_job(record: CondenseRecord) -> bool:
    """Port of Desktop ``turn-collapse-model.ts::ownsDetachedMediaJob``."""
    return record.kind == "tool" and (
        (is_music_gen_tool(record.tool_name) and record.is_music_job)
        or record.is_video_job
        or record.has_video_receipt
    )


def owns_material_artifact(record: CondenseRecord) -> bool:
    if record.kind == "supplement":
        return True
    if record.kind == "custom":
        if (
            record.has_media
            or bool(record.media_refs)
            or record.has_music_receipt
            or record.has_video_receipt
        ):
            return True
        return False
    if record.kind != "tool":
        return False
    if record.is_image_gen or is_image_gen_tool(record.tool_name):
        return True
    if owns_detached_media_job(record):
        return True
    # Non-picture media (video, audio) stays pinned inline because collapsed
    # tool-group thumbnail strips preview pictures only. Picture-only tool calls
    # (such as `read` inspecting an image) roll cleanly into the tool group.
    if record.media_refs:
        return any(not m.is_picture for m in record.media_refs)
    return False


def is_trace_foldable(record: CondenseRecord) -> bool:
    if record.kind != "tool" or record.is_background_proposal:
        return False
    if (
        is_music_gen_tool(record.tool_name) or is_video_gen_tool(record.tool_name)
    ) and record.phase != "done":
        return False
    return not is_quiet_turn_call(record) and not owns_detached_media_job(record)


def is_internal_episode_origin(record: CondenseRecord) -> bool:
    if record.kind in ("peer", "wake"):
        return True
    if record.kind == "notice":
        return (
            record.level == "info"
            and not record.complete
            and record.id.startswith("subagent:")
            and len(record.id) > len("subagent:")
        )
    if record.kind != "custom" or record.level == "error" or record.monitor_alert:
        return False
    trigger = trigger_of(record)
    if trigger is None or trigger == "user":
        return False
    if trigger == "hub_message":
        return (
            record.receipt is not None
            and record.receipt.direction in ("to_parent", "to_child")
            and record.receipt.expects_reply is False
            and record.receipt.steer is False
        )
    return True


def internal_episode_boundary(record: CondenseRecord) -> bool:
    if record.kind in ("user", "ask_response", "ask_timeout", "unknown"):
        return True
    if record.kind == "assistant":
        return record.text == "" or record.streaming
    if owns_material_artifact(record):
        return True
    if record.kind == "custom":
        if record.level == "error":
            return True
        # Non-error `hub_message` rows (including `expects_reply=True`,
        # `steer=True`, or legacy rows without `receipt`) roll up inside their
        # tool group instead of splitting a continuous tool run into alternating
        # bars and hub notices. Error-level session incidents remain pinned above.
        if record.custom_type == "hub_message":
            return False
        return not is_internal_episode_origin(record)
    if record.kind == "notice":
        return not is_internal_episode_origin(record)
    if record.kind == "tool":
        # Individual failed/stopped/never-sent/non-queued tool calls (including
        # errored, refused, withdrawn, or remote-resurfaced `ask` calls) roll up
        # inside their tool group rather than popping out and splitting one
        # continuous tool run. Queued local and relayed asks stay pinned inline
        # via `is_queued_ask`.
        return record.is_queued_ask
    return stays_visible_while_collapsed(record)


def internal_episode_pins(records: Sequence[CondenseRecord]) -> set[int]:
    """Return record indices pinned by internal-episode boundaries/artifacts."""
    pins: set[int] = set()
    receipt_context = False
    for i, record in enumerate(records):
        if is_internal_episode_origin(record):
            receipt_context = True
        if receipt_context and internal_episode_boundary(record):
            pins.add(i)
            receipt_context = False
        if record.kind == "user":
            receipt_context = False

    first_origin = -1
    for i, record in enumerate(records):
        if is_internal_episode_origin(record):
            first_origin = i
            break
    if first_origin >= 0:
        lower_bound = 0
        for i in range(first_origin - 1, -1, -1):
            before = records[i]
            if before.kind == "assistant" and not before.streaming:
                lower_bound = i + 1
                break
        for i in range(lower_bound, len(records)):
            if owns_material_artifact(records[i]):
                pins.add(i)
    return pins


def internal_episode_of(
    records: Sequence[CondenseRecord],
    span: SegmentSpan,
    *,
    head_loaded: bool,
    live: bool,
    unsettled: bool,
    human_pending: bool,
    older_rows_exist: bool,
    prior_settled_invocation: bool = False,
) -> InternalEpisodeFacts | None:
    if not is_internal_episode_origin(records[span.from_idx]):
        return None
    settled_before = (
        (not head_loaded) and older_rows_exist and unsettled
    ) or prior_settled_invocation
    for i in range(span.from_idx):
        before = records[i]
        if before.kind == "assistant" and not before.streaming:
            settled_before = True
            break
    receipts = 0
    quiet_close = False
    for i in range(span.from_idx, span.to_idx + 1):
        rec = records[i]
        if internal_episode_boundary(rec):
            return None
        if is_internal_episode_origin(rec):
            receipts += 1
        if is_quiet_turn_close(rec):
            quiet_close = True
    if human_pending and not quiet_close:
        return None
    if not settled_before and receipts < 2:
        return None
    return InternalEpisodeFacts(
        receipts=receipts,
        first_ts=records[span.from_idx].ts if head_loaded else None,
        live=live,
        unsettled=unsettled,
    )


# ---------------------------------------------------------------------------
# Cycles, Answer Election, Partitioning (turn-segments.ts)
# ---------------------------------------------------------------------------


def cycles_of(records: Sequence[CondenseRecord]) -> list[TurnCycle]:
    """Port of `turn-segments.ts::cyclesOf`."""
    n = len(records)
    is_close = [False] * n
    step_ahead = False
    for i in range(n - 1, -1, -1):
        rec = records[i]
        if trigger_of(rec) is not None:
            step_ahead = False
        elif rec.kind == "tool":
            if is_quiet_turn_close(rec):
                is_close[i] = True
            step_ahead = True
        elif (
            rec.kind == "assistant"
            and not rec.streaming
            and paints_something(rec)
            and not step_ahead
        ):
            is_close[i] = True

    cycles: list[TurnCycle] = []
    start = 0
    terminal_since_close = False
    for i in range(n):
        rec = records[i]
        if is_terminal_marker(rec):
            terminal_since_close = True
        if not is_close[i]:
            continue
        first_step_index = -1
        initiators: list[str] = []
        for j in range(start, i):
            trig = trigger_of(records[j])
            if first_step_index == -1 and records[j].kind == "tool":
                first_step_index = j
            if trig is not None and (first_step_index == -1 or trig == "user"):
                initiators.append(trig)
        previous = cycles[-1] if cycles else None
        cls: Literal["response", "commentary"]
        why: Literal["user", "continuation", "post-terminal", "head-cut"]
        if previous is None:
            cls = "response"
            why = "user" if "user" in initiators else "head-cut"
        elif "user" in initiators:
            cls = "response"
            why = "user"
        elif any(k in ("wake", "peer") for k in initiators) and terminal_since_close:
            cls = "commentary"
            why = "post-terminal"
        else:
            cls = previous.cls
            why = "continuation"
        cycles.append(
            TurnCycle(
                start=start,
                close_index=i,
                cls=cls,
                why=why,
                initiators=tuple(initiators),
            )
        )
        start = i + 1
        terminal_since_close = False
    return cycles


def elect_answer(
    records: Sequence[CondenseRecord], cycles: Sequence[TurnCycle]
) -> TurnCycle | None:
    """Port of `turn-segments.ts::electAnswer`."""
    last_close = cycles[-1].close_index if cycles else -1
    terminal_after_close = False
    for i in range(len(records) - 1, last_close, -1):
        if is_terminal_marker(records[i]):
            terminal_after_close = True
    for i in range(len(records) - 1, -1, -1):
        rec = records[i]
        if rec.kind == "user" or not paints_something(rec):
            continue
        if is_statement_row(rec):
            continue
        if rec.kind == "assistant" and not rec.streaming:
            break
        if rec.kind != "assistant" and terminal_after_close:
            break
        return None
    for i in range(len(cycles) - 1, -1, -1):
        if cycles[i].cls != "response":
            continue
        if is_quiet_turn_close(records[cycles[i].close_index]):
            return None
        return cycles[i]
    return None


def partition_run(
    records: Sequence[CondenseRecord],
    *,
    from_idx: int,
    pinned: Callable[[int, CondenseRecord], bool],
    mode: Literal["by-turn", "by-response"] = "by-turn",
) -> RunPartition:
    """Port of `turn-segments.ts::partitionRun`."""
    cycles = cycles_of(records)
    answer = elect_answer(records, cycles)
    visible: set[int] = set()
    for idx, rec in enumerate(records):
        if idx >= from_idx and pinned(idx, rec):
            visible.add(idx)
    if answer is not None:
        visible.add(answer.close_index)
        last_close = cycles[-1].close_index
        for i in range(len(records) - 1, last_close, -1):
            if not is_statement_row(records[i]):
                break
            visible.add(i)
    for cycle in cycles:
        if cycle.cls == "response" and not is_quiet_turn_close(records[cycle.close_index]):
            visible.add(cycle.close_index)
    if cycles:
        last_cycle = cycles[-1]
        if not is_quiet_turn_close(records[last_cycle.close_index]):
            visible.add(last_cycle.close_index)

    for idx, rec in enumerate(records):
        if idx < from_idx:
            continue
        if rec.kind == "user":
            visible.add(idx)
        elif rec.kind == "assistant" and paints_something(rec):
            # Keep every paintable assistant row (both streaming and settled,
            # whether or not it declared tool calls) visible in both `by-turn`
            # and `by-response` modes so helpful between-call text splits tool
            # groups rather than being swallowed. Empty tool-call-only assistant
            # rows (`not paints_something(rec)`) remain unpinned so consecutive
            # tool batches without prose still coalesce into one tool group.
            visible.add(idx)

    segments: list[SegmentSpan] = []
    open_from: int | None = None
    for i in range(from_idx, len(records)):
        if i in visible:
            if open_from is not None:
                segments.append(SegmentSpan(open_from, i - 1))
                open_from = None
        elif open_from is None:
            open_from = i
    if open_from is not None:
        segments.append(SegmentSpan(open_from, len(records) - 1))
    return RunPartition(
        cycles=cycles,
        answer=answer,
        segments=segments,
        visible=frozenset(visible),
    )


def segment_label_kind(
    records: Sequence[CondenseRecord],
    cycles: Sequence[TurnCycle],
    span: SegmentSpan,
    group: QuietGroup | None = None,
    *,
    span_local_only: bool = False,
) -> dict[str, str] | None:
    """Port of `turn-segments.ts::segmentLabelKind`."""
    for i in range(span.from_idx, span.to_idx + 1):
        if records[i].kind == "user":
            return {"kind": "steered"}
    if group is not None:
        return {"kind": "group", "family": group.family}
    opener: str | None = None
    if span_local_only:
        # Split invocation tail (`_split_spans_for_invocations`): derive the
        # opener strictly from triggers inside `[span.from_idx .. span.to_idx]`
        # before its first tool call, never inheriting a prior invocation's
        # cycle initiator or scanning behind `span.from_idx`.
        i = span.from_idx
        while i <= span.to_idx and records[i].kind != "tool":
            trig = trigger_of(records[i])
            if trig is not None:
                opener = trig
            i += 1
    else:
        cycle: TurnCycle | None = None
        for candidate in cycles:
            if candidate.start <= span.to_idx <= candidate.close_index:
                cycle = candidate
                break
        opener = cycle.initiators[-1] if (cycle and cycle.initiators) else None
        if cycle is None:
            prev_close = -1
            for candidate in cycles:
                if candidate.close_index < span.from_idx:
                    prev_close = candidate.close_index
            i = prev_close + 1
            while i <= span.to_idx and records[i].kind != "tool":
                trig = trigger_of(records[i])
                if trig is not None:
                    opener = trig
                i += 1
    if opener in ("wake", "monitor_prompt"):
        return {"kind": "wake"}
    if opener in ("peer", "hub_message"):
        return {"kind": "peer"}
    if opener == "job_result":
        return {"kind": "job"}
    for i in range(span.from_idx, span.to_idx + 1):
        if records[i].kind in ("ask_response", "ask_timeout"):
            return {"kind": "ask"}
    return None


def segment_is_completed(
    records: Sequence[CondenseRecord],
    cycles: Sequence[TurnCycle],
    span: SegmentSpan,
    answer_close_index: int | None,
    labelled: bool,
    quiet_close_index: int | None = None,
) -> bool:
    """Port of `turn-segments.ts::segmentIsCompleted`."""
    close_at = answer_close_index if answer_close_index is not None else quiet_close_index
    if close_at is None:
        return False
    after_close = span.from_idx > close_at
    if not after_close and not labelled and answer_close_index is not None:
        return False
    if not any(c.start <= span.to_idx <= c.close_index for c in cycles):
        return False
    last = records[span.to_idx]
    if last.kind == "assistant":
        settled = not last.streaming
    elif last.kind == "tool":
        settled = last.phase == "done"
    else:
        settled = False
    if not settled:
        return False
    nxt = records[span.to_idx + 1] if span.to_idx + 1 < len(records) else None
    return nxt is None or boundary_kind_of(nxt) != "terminal"


# ---------------------------------------------------------------------------
# Turn walking & row building (transcript-rows.ts)
# ---------------------------------------------------------------------------


def walk_turns(records: Sequence[CondenseRecord]) -> list[TurnSpan]:
    """Port of `transcript-rows.ts::walkTurns`."""
    spans: list[TurnSpan] = []
    open_idx: int | None = None
    open_user_idx: int | None = None
    last: CondenseRecord | None = None
    saw_terminal = False
    saw_quiet_close = False
    saw_work = False

    def settled_tail() -> bool:
        return (
            last is not None
            and last.kind == "assistant"
            and not last.streaming
            and not last.calls_tools
        )

    def nothing_has_run_yet() -> bool:
        return open_idx is not None and open_user_idx is None and not saw_work

    def closed() -> bool:
        return saw_terminal or saw_quiet_close or settled_tail() or nothing_has_run_yet()

    def flush(boundary: Literal["answer", "quiet", "marker", "end"], end_index: int) -> None:
        nonlocal open_idx, open_user_idx
        if open_idx is None:
            return
        slice_recs = records[open_idx : end_index + 1]
        cycles = cycles_of(slice_recs)
        answer = elect_answer(slice_recs, cycles)
        quiet_close_id: str | None = None
        for cycle in cycles:
            close_rec = slice_recs[cycle.close_index]
            if is_quiet_turn_close(close_rec):
                quiet_close_id = close_rec.id
        spans.append(
            TurnSpan(
                opening_index=open_idx,
                end_index=end_index,
                opening_user_index=open_user_idx,
                boundary=boundary,
                closing_answer_id=slice_recs[answer.close_index].id if answer is not None else None,
                quiet_close_id=quiet_close_id,
            )
        )
        open_idx = None
        open_user_idx = None

    def open_run(index: int, opening_user: int | None) -> None:
        nonlocal open_idx, open_user_idx, last, saw_terminal, saw_quiet_close, saw_work
        last = None
        saw_terminal = False
        saw_quiet_close = False
        saw_work = False
        open_idx = index
        open_user_idx = opening_user

    for index, rec in enumerate(records):
        if rec.kind == "user":
            if open_idx is None or closed():
                if open_idx is not None:
                    b: Literal["answer", "quiet", "marker"] = (
                        "answer" if settled_tail() else ("quiet" if saw_quiet_close else "marker")
                    )
                    flush(b, index - 1)
                open_run(index, index)
            continue
        if open_idx is None:
            open_run(index, None)
        if paints_something(rec) and not is_statement_row(rec):
            last = rec
        if is_terminal_marker(rec):
            saw_terminal = True
        if is_quiet_turn_close(rec):
            saw_quiet_close = True
        if rec.kind in ("tool", "assistant"):
            saw_work = True

    if records:
        flush("end", len(records) - 1)
    return spans


def closing_answer_ids(records: Sequence[CondenseRecord]) -> set[str]:
    return {
        span.closing_answer_id for span in walk_turns(records) if span.closing_answer_id is not None
    }


def build_rows(records: Sequence[CondenseRecord]) -> list[Row]:
    """Port of `transcript-rows.ts::buildRows`."""
    rows: list[Row] = []
    closing = closing_answer_ids(records)
    previous: CondenseRecord | None = None
    for rec in records:
        if not paints_something(rec):
            continue
        trace_like = is_trace_like(rec)
        prev_trace = previous is not None and is_trace_like(previous)
        gap: Literal["turn", "item", "trace", "first"] = "item"
        if previous is None:
            gap = "first"
        elif rec.kind == "user" or previous.kind == "user":
            gap = "turn"
        elif trace_like and prev_trace:
            gap = "trace"
        rows.append(Row(record=rec, gap=gap, closes_turn=rec.id in closing))
        if not is_quiet_turn_call(rec):
            previous = rec
    return rows


def runs_of(rows: Sequence[Row]) -> list[TurnRun]:
    """Port of `transcript-rows.ts::runsOf`."""
    records = [row.record for row in rows]
    out: list[TurnRun] = []
    for span in walk_turns(records):
        key = (
            span.closing_answer_id
            or span.quiet_close_id
            or (rows[span.end_index].record.id if 0 <= span.end_index < len(rows) else "")
        )
        out.append(
            TurnRun(
                key=key,
                opens_with_user_row=span.opening_user_index is not None,
                opening_index=span.opening_index,
                end_index=span.end_index,
                boundary=span.boundary,
                closing_answer_id=span.closing_answer_id,
                quiet_close_id=span.quiet_close_id,
            )
        )
    return out


def agent_turn_heads(rows: Sequence[Row]) -> set[str]:
    """Port of `transcript-rows.ts::agentTurnHeads`."""
    return _agent_turn_heads(rows, runs_of(rows))


def _agent_turn_heads(rows: Sequence[Row], runs: Iterable[TurnRun]) -> set[str]:
    heads: set[str] = set()

    def _renders(row: Row) -> bool:
        return row.record.kind == "assistant" or (
            row.record.kind == "tool" and not is_quiet_turn_call(row.record)
        )

    for span in runs:
        anchored = rows[span.opening_index].record.kind == "user" or span.opening_index == 0
        if not anchored:
            continue
        idx = span.opening_index
        while idx <= span.end_index and not _renders(rows[idx]):
            idx += 1
        if idx <= span.end_index:
            heads.add(rows[idx].record.id)
    return heads


# ---------------------------------------------------------------------------
# Quiet groups (turn-collapse-model.ts)
# ---------------------------------------------------------------------------


def _quiet_family_of(trigger: str) -> Literal["peer", "wake", "monitor", "job"] | None:
    if trigger in ("peer", "hub_message"):
        return "peer"
    if trigger == "wake":
        return "wake"
    if trigger == "monitor_prompt":
        return "monitor"
    if trigger == "job_result":
        return "job"
    return None


def _group_splitter_of(record: CondenseRecord) -> bool:
    if record.kind in ("user", "unknown"):
        return True
    if record.kind == "compaction":
        return True
    if stays_visible_while_collapsed(record):
        return True
    if owns_detached_media_job(record) or (record.kind == "custom" and record.has_video_receipt):
        return True
    return record.kind == "assistant" and paints_something(record)


def _is_quiet_group_trigger(record: CondenseRecord) -> bool:
    trig = trigger_of(record)
    return trig is not None and trig != "user"


def quiet_group_of_segment(
    records: Sequence[CondenseRecord],
    span: SegmentSpan,
    *,
    span_head_loaded: bool = True,
    open_tail: bool | None = None,
    closed_at_span_end: bool = False,
    opened_at_span_start: bool = False,
) -> QuietGroup | None:
    """Port of `turn-collapse-model.ts::quietGroupOfSegment`."""
    for i in range(span.from_idx, span.to_idx + 1):
        if _group_splitter_of(records[i]):
            return None
    if (
        not opened_at_span_start
        and span.from_idx > 0
        and not _group_splitter_of(records[span.from_idx - 1])
    ):
        return None
    if (
        not closed_at_span_end
        and span.to_idx + 1 < len(records)
        and not _group_splitter_of(records[span.to_idx + 1])
    ):
        return None

    triggers = [
        records[i]
        for i in range(span.from_idx, span.to_idx + 1)
        if _is_quiet_group_trigger(records[i])
    ]
    if len(triggers) < 2:
        return None

    first = triggers[0]
    last = triggers[-1]
    actions = 0
    failed = 0
    sender_counts: dict[str, int] = {}
    for i in range(span.from_idx, span.to_idx + 1):
        rec = records[i]
        if rec.kind == "tool" and not is_quiet_turn_call(rec):
            actions += 1
            if is_failed_call(rec):
                failed += 1
            continue
        if rec.kind == "peer":
            label = peer_identity(rec.sender or PeerSender())
            sender_counts[label] = sender_counts.get(label, 0) + 1

    family: Literal["peer", "wake", "monitor", "job"] | None = None
    mixed = False
    for trig_rec in triggers:
        trig = trigger_of(trig_rec)
        if trig is None:
            continue
        tf = _quiet_family_of(trig)
        if tf is None:
            continue
        if family is None:
            family = tf
        elif family != tf:
            mixed = True
    family_final: Literal["peer", "wake", "monitor", "job", "mixed"] = (
        "mixed" if mixed else (family or "mixed")
    )

    senders: list[QuietGroupSender] = []
    if family_final == "peer":
        ordered = list(sender_counts.items())
        order_idx = {label: idx for idx, (label, _) in enumerate(ordered)}
        ordered.sort(key=lambda item: (-item[1], order_idx[item[0]]))
        top = [QuietGroupSender(label=lbl, count=cnt) for lbl, cnt in ordered[:2]]
        if len(ordered) > 2:
            rest_count = sum(cnt for _, cnt in ordered[2:])
            top.append(QuietGroupSender(label=f"{len(ordered) - 2} more", count=rest_count))
        senders = top

    row_ids = tuple(records[i].id for i in range(span.from_idx, span.to_idx + 1))
    reply_requested = sum(
        1 for t in triggers if t.receipt is not None and t.receipt.expects_reply is True
    )
    steered = sum(1 for t in triggers if t.receipt is not None and t.receipt.steer is True)
    is_open = open_tail if open_tail is not None else (span.to_idx == len(records) - 1)
    return QuietGroup(
        key=f"qg:{records[span.from_idx].id}",
        family=family_final,
        count=len(triggers),
        first_ts=first.ts if span_head_loaded else None,
        last_ts=last.ts if span_head_loaded else None,
        senders=tuple(senders),
        actions=actions,
        failed=failed,
        open=is_open,
        row_ids=row_ids,
        reply_requested=reply_requested if reply_requested > 0 else None,
        steered=steered if steered > 0 else None,
    )


def quiet_groups_of(records: Sequence[CondenseRecord]) -> list[QuietGroup]:
    """Port of `turn-collapse-model.ts::quietGroupsOf`."""
    groups: list[QuietGroup] = []
    start = 0
    for i in range(len(records) + 1):
        if i < len(records) and not _group_splitter_of(records[i]):
            continue
        if i > start:
            group = quiet_group_of_segment(records, SegmentSpan(start, i - 1))
            if group is not None:
                groups.append(group)
        start = i + 1
    return groups


def quiet_group_clause_facts(group: QuietGroup, *, partial: bool = False) -> list[str]:
    """Port of `turn-collapse-model.ts::quietGroupClauseFacts`."""
    facts = [f"count:{group.count}+" if partial else f"count:{group.count}"]
    if group.actions:
        facts.append(f"actions:{group.actions}")
    if group.reply_requested:
        facts.append(f"reply_requested:{group.reply_requested}")
    if group.steered:
        facts.append(f"steered:{group.steered}")
    return facts


# ---------------------------------------------------------------------------
# Action classes, count units, action buckets, trace fold (trace-fold-model.ts)
# ---------------------------------------------------------------------------


def action_class(name: str) -> str | None:
    n = name.lower()
    if n in ("read", "grep", "glob", "ls", "list"):
        return "files"
    if n in ("search_the_web", "web_search", "search"):
        return "web"
    if n in ("bash", "exec", "shell", "run"):
        return "commands"
    if n in ("edit", "write", "multiedit"):
        return "edits"
    if n in ("task", "delegate"):
        return "delegated"
    if n in ("fetch", "web_fetch", "fetch_url"):
        return "searches"
    return None


def fold_count_segments(actions: Sequence[FoldAction]) -> list[CountUnit]:
    """Port of `trace-fold-model.ts::foldCountSegments` (keys & order)."""
    counts: dict[str, tuple[str, int]] = {}  # key -> (sort_label, count)

    def bump(key: str, sort_label: str) -> None:
        prev = counts.get(key)
        if prev is not None:
            counts[key] = (prev[0], prev[1] + 1)
        else:
            counts[key] = (sort_label, 1)

    for action in actions:
        n = action.name.lower()
        if n in ("bash", "exec", "shell", "run"):
            bump("kind:shell", "shell")
            continue
        if n == "eval":
            bump("kind:python", "python")
            continue
        cls = action_class(action.name)
        if cls == "files":
            bump("class:files", "file")
        elif cls == "searches":
            bump("class:searches", "search")
        elif cls == "web":
            bump("class:web", "web search")
        elif cls == "edits":
            bump("class:edits", "edit")
        elif cls == "delegated":
            bump("class:delegated", "task")
        elif n == "todo":
            if action.op.lower() == "view":
                bump("kind:todo:view", "todo read")
            else:
                bump("kind:todo", _KIND_SORT["todo"])
        elif n == "jobs":
            if action.op.lower() == "cancel":
                bump("kind:jobs:cancel", "job cancellation")
            else:
                bump("kind:jobs", _KIND_SORT["jobs"])
        elif n == "bridge":
            if action.op.lower() in BRIDGE_POST_OPS:
                bump("kind:bridge:post", "team message")
            else:
                bump("kind:bridge", "team action")
        else:
            sort_label = _KIND_SORT.get(n)
            if sort_label is not None:
                bump(f"kind:{n}", sort_label)
            else:
                dname = display_name(action.name)
                bump(f"name:{dname}", dname)

    ordered: list[CountUnit] = []
    seen_order = set(_COUNT_ORDER)
    for key in _COUNT_ORDER:
        hit = counts.get(key)
        if hit is not None:
            ordered.append(CountUnit(key=key, count=hit[1]))
    rest = [(k, v) for k, v in counts.items() if k not in seen_order]
    # Matches JS `b.count - a.count || a.kind.sort.localeCompare(b.kind.sort)`
    rest.sort(key=lambda item: (-item[1][1], item[1][0].lower(), item[1][0]))
    for key, (_, cnt) in rest:
        ordered.append(CountUnit(key=key, count=cnt))
    return ordered


def action_buckets_of(rows: Sequence[Row]) -> list[ActionBucket]:
    """Language-neutral `(raw_tool_name, op, count)` histogram in first-seen order."""
    buckets: dict[tuple[str, str | None], int] = {}
    for row in rows:
        rec = row.record
        if rec.kind != "tool" or is_quiet_turn_call(rec):
            continue
        op = rec.tool_op if rec.tool_op else None
        key = (rec.tool_name, op)
        buckets[key] = buckets.get(key, 0) + 1
    return [ActionBucket(name=name, op=op, count=count) for (name, op), count in buckets.items()]


def normalize_intent(value: Any) -> str | None:
    """Normalize a tool intent matching Desktop's ``normalizeIntent``.

    Sanitizes control sequences, collapses internal whitespace runs to single
    spaces, trims, strips trailing ``.``, ``…``, and ``:``, and caps at
    :data:`SEGMENT_INTENT_MAX_CHARS` (120) chars so persisted segment summaries
    stay small and deterministic. Returns ``None`` for non-strings or strings
    that become empty after normalization.
    """
    cleaned = _normalize_intent_text(value) if isinstance(value, str) else None
    return cleaned


@lru_cache(maxsize=8192)
def _normalize_intent_text(text: str) -> str | None:
    """Memoised body of :func:`normalize_intent` (pure in a ``str`` input).

    Hydrating a long session's index replays every persisted condensed segment,
    and each one re-normalises intents that were normalised before they were
    written (59,845 calls measured on the 296k-row session). The sanitizer is
    deterministic and its output is a short string, so a bounded cache turns the
    repeat into a dict hit without changing any result.
    """
    # Fast path for already-clean printable ASCII intents (persisted segments
    # were normalized on write): ``isascii() and isprintable()`` proves every
    # character is in ``0x20..0x7e`` (no controls, tabs, newlines, Unicode
    # whitespace, ``Cf`` format chars, or ellipsis), so checking boundaries and
    # double-spaces matches ``_sanitize_intent_value`` + trailing punct strip.
    if (
        type(text) is str
        and text
        and len(text) <= SEGMENT_INTENT_MAX_CHARS
        and text[0] != " "
        and text[-1] not in " .:"
        and "  " not in text
        and text.isascii()
        and text.isprintable()
    ):
        return text
    cleaned = _sanitize_intent_value(text)
    if not cleaned:
        return None
    cleaned = _strip_trailing_intent_punct(cleaned)
    if len(cleaned) > SEGMENT_INTENT_MAX_CHARS:
        # Re-strip trailing whitespace/punctuation exposed by the character cap.
        cleaned = _strip_trailing_intent_punct(cleaned[:SEGMENT_INTENT_MAX_CHARS])
    return cleaned or None


_TRAILING_INTENT_PUNCT_CHARS = ".\u2026:"


def _strip_trailing_intent_punct(text: str) -> str:
    """Drop trailing ``.``, ``…``, ``:`` and whitespace from an intent.

    The sanitizer already collapses every whitespace run to one ASCII space, so
    this is a character-strip from the end instead of a regex sub at the end of
    every intent, which was 90k regex calls per long-session index hydration.
    """
    end = len(text)
    while end:
        char = text[end - 1]
        if char in _TRAILING_INTENT_PUNCT_CHARS or char.isspace():
            end -= 1
            continue
        break
    return text[:end]


def _dedupe_normalized_intents(raw_items: Iterable[Any]) -> tuple[str, ...]:
    """Normalize, case-insensitively deduplicate (keeping first order), and cap intents."""
    if isinstance(raw_items, (list, tuple)):
        count = len(raw_items)
        if count == 0:
            return ()
        if count == 1:
            item0 = raw_items[0]
            if (
                type(item0) is str
                and item0
                and len(item0) <= SEGMENT_INTENT_MAX_CHARS
                and item0[0] != " "
                and item0[-1] not in " .:"
                and "  " not in item0
                and item0.isascii()
                and item0.isprintable()
            ):
                return (item0,)
            norm = normalize_intent(item0)
            return (norm,) if norm is not None else ()
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        is_clean_ascii = (
            type(item) is str
            and bool(item)
            and len(item) <= SEGMENT_INTENT_MAX_CHARS
            and item[0] != " "
            and item[-1] not in " .:"
            and "  " not in item
            and item.isascii()
            and item.isprintable()
        )
        norm: str | None = item if is_clean_ascii else normalize_intent(item)
        if norm is None:
            continue
        # For ASCII strings ``lower()`` and ``casefold()`` are identical, and
        # ``lower()`` avoids the full Unicode casefold table lookup.
        key = norm.lower() if is_clean_ascii else norm.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(norm)
        if len(out) >= SEGMENT_MAX_INTENTS:
            break
    return tuple(out)


def collect_segment_intents(
    rows: Sequence[Row],
    *,
    exclude_cross_session: bool = False,
) -> tuple[str, ...]:
    """Collect bounded, deduplicated normalized intents from non-quiet tool rows."""
    raw_intents: list[str] = []
    for row in rows:
        rec = row.record
        if rec.kind != "tool" or is_quiet_turn_call(rec):
            continue
        if exclude_cross_session and is_cross_session_record(rec):
            continue
        if rec.intent:
            raw_intents.append(rec.intent)
    return _dedupe_normalized_intents(raw_intents)


def worked_seconds_of(row: Row) -> float | None:
    return row.record.duration_s if row.record.kind == "tool" else None


def worked_seconds(rows: Sequence[Row]) -> float | None:
    total: float | None = None
    for row in rows:
        s = worked_seconds_of(row)
        if s is not None:
            total = (total or 0.0) + s
    return total


def trailing_receipt_stretch(rows: Sequence[Row]) -> int:
    stretch = 0
    for i in range(len(rows) - 1, -1, -1):
        if not is_internal_receipt(rows[i].record):
            break
        stretch += 1
    return stretch


def fold_runs(
    rows: Sequence[Row],
    *,
    live_turn: bool = False,
    latched_fold_ids: frozenset[str] | set[str] | None = None,
) -> list[FoldGroup]:
    """Port of `trace-fold-model.ts::foldRuns` (exact parity with `condense.parity.json`)."""
    groups: list[FoldGroup] = []
    run: list[Row] = []

    def flush() -> None:
        nonlocal run
        if not run:
            return
        actions: list[FoldAction] = []
        for r in run:
            if not is_trace_foldable(r.record):
                continue
            rec = r.record
            actions.append(
                FoldAction(
                    name=ledger_name(rec),
                    failed=is_failed_call(rec),
                    duration_s=worked_seconds_of(r),
                    op=rec.tool_op,
                    running=rec.phase != "done",
                    executing=rec.phase == "running",
                )
            )
        trailing = trailing_receipt_stretch(run)
        latched_here = bool(
            live_turn and latched_fold_ids and any(r.record.id in latched_fold_ids for r in run)
        )
        if len(actions) >= FOLD_MIN_ACTIONS or trailing >= FOLD_MIN_RECEIPTS or latched_here:
            units = tuple(fold_count_segments(actions)) if actions else ()
            groups.append(
                FoldGroup(
                    kind="run",
                    id=run[0].record.id,
                    rows=tuple(run),
                    count_units=units,
                    failed_count=sum(1 for a in actions if a.failed),
                    live=any(a.executing for a in actions),
                )
            )
        else:
            for r in run:
                groups.append(FoldGroup(kind="row", id=r.record.id, rows=(r,)))
        run = []

    for row in rows:
        if row.gap in ("turn", "first"):
            flush()
        if is_trace_foldable(row.record) or is_internal_receipt(row.record):
            run.append(row)
            continue
        flush()
        groups.append(FoldGroup(kind="row", id=row.record.id, rows=(row,)))
    flush()
    return groups


def latch_folded_runs(
    previous: Iterable[str],
    held: set[str] | frozenset[str],
    runs: Sequence[FoldGroup],
) -> set[str]:
    nxt = {id_ for id_ in previous if id_ in held}
    for group in runs:
        if group.kind == "run":
            for r in group.rows:
                nxt.add(r.record.id)
    return nxt


# ---------------------------------------------------------------------------
# Collapse planning (turn-collapse-model.ts)
# ---------------------------------------------------------------------------


def _segment_gap(
    first: Row, preceded_by_visible_row: bool
) -> Literal["turn", "item", "trace", "first"]:
    if preceded_by_visible_row and first.gap == "trace":
        return "item"
    return first.gap


def _positive_pid_label(pid: str) -> str:
    """Return ``"pid <N>"`` only for a positive integer PID, else ``""``."""
    raw = sender_field(pid)
    if not raw or not raw.isdigit():
        return ""
    value = int(raw)
    return f"pid {value}" if value > 0 else ""


def _single_receipt_sender_of(records: Sequence[CondenseRecord]) -> str | None:
    """Return the clean sender name for a single named peer/hub/bridge receipt.

    Matches Desktop's ``singleReceiptSenderOf`` so collapsed single-receipt
    segments can display ``Message from <sender>`` directly from server-side
    condensed history without waiting for raw row expansion.
    """
    found: str | None = None
    receipt_count = 0
    for rec in records:
        if rec.kind == "peer":
            receipt_count += 1
            if receipt_count > 1:
                return None
            sender = rec.sender or PeerSender()
            name, _quoted = peer_name(sender)
            if not name:
                if sender.model_label:
                    name = sender.model_label
                else:
                    name = _positive_pid_label(sender.pid)
            found = sender_field(name) or None
        elif rec.kind == "custom" and rec.custom_type == "hub_message":
            if rec.receipt is not None and rec.receipt.actor == "operator":
                return None
            receipt_count += 1
            if receipt_count > 1:
                return None
            receipt = rec.receipt
            if receipt is not None:
                label = sender_field(receipt.label)
                sender_name, _quoted = peer_name(receipt.sender)
                job_id = sender_field(receipt.job_id)
                found = label or sender_field(sender_name) or job_id or None
            else:
                found = None
        elif rec.kind == "custom" and rec.custom_type == "team_bridge_message":
            receipt_count += 1
            if receipt_count > 1:
                return None
            bridge_name = sender_field(rec.bridge_sender)
            if not bridge_name and rec.receipt is not None:
                bridge_name = sender_field(rec.receipt.label) or sender_field(
                    peer_name(rec.receipt.sender)[0]
                )
            if not bridge_name and rec.sender is not None:
                bridge_name = sender_field(peer_name(rec.sender)[0])
            found = bridge_name or None
        elif is_internal_episode_origin(rec) or _is_quiet_group_trigger(rec):
            receipt_count += 1
            if receipt_count > 1:
                return None
            found = None
    return found if receipt_count == 1 else None


def _latest_tool_intent(raw_items: Sequence[Any]) -> str | None:
    """Return the last non-empty normalized intent in ``raw_items``."""
    for item in reversed(raw_items):
        norm = normalize_intent(item)
        if norm is not None:
            return norm
    return None


def _facts_of(
    rows: Sequence[Row],
    *,
    partial: bool,
    head_loaded: bool,
    group: QuietGroup | None = None,
    active_turn_started_at_ms: float | None = None,
    live_invocation_start_offset: int | None = None,
) -> TurnSummaryFacts:
    tail_offset = (
        live_invocation_start_offset
        if (
            live_invocation_start_offset is not None
            and 0 < live_invocation_start_offset < len(rows)
        )
        else 0
    )
    span_first_ts: float | None = None
    span_last_ts: float | None = None
    for row in rows:
        start_ms = _record_start_ms(row.record)
        if start_ms > 0:
            span_first_ts = start_ms if span_first_ts is None else min(span_first_ts, start_ms)
        end_ms = _record_end_ms(row.record)
        if end_ms > 0:
            span_last_ts = end_ms if span_last_ts is None else max(span_last_ts, end_ms)

    # Preserve raw indices BEFORE excluding quiet `no_reply` calls so
    # `tail_offset` never shifts when quiet calls are filtered out.
    indexed_work_rows: list[tuple[int, Row]] = [
        (raw_idx, row)
        for raw_idx, row in enumerate(rows)
        if not (row.record.kind == "tool" and is_quiet_turn_call(row.record))
    ]
    work_rows = [row for _, row in indexed_work_rows]
    prior_work_rows = (
        [row for raw_idx, row in indexed_work_rows if raw_idx < tail_offset]
        if tail_offset > 0
        else []
    )
    actions: list[FoldAction] = []
    raw_intents: list[str | None] = []
    tail_intents: list[str | None] = []
    failed = 0
    first_failed_id: str | None = None
    earliest_tool_start: float | None = None
    earliest_row_ts: float | None = None
    tail_earliest_tool_start: float | None = None
    tail_earliest_row_ts: float | None = None
    for raw_idx, row in indexed_work_rows:
        in_tail = tail_offset == 0 or raw_idx >= tail_offset
        rec = row.record
        if math.isfinite(rec.ts) and rec.ts > 0:
            earliest_row_ts = rec.ts if earliest_row_ts is None else min(earliest_row_ts, rec.ts)
            if in_tail:
                tail_earliest_row_ts = (
                    rec.ts if tail_earliest_row_ts is None else min(tail_earliest_row_ts, rec.ts)
                )
        if rec.kind != "tool":
            continue
        derived_tool_start = _record_start_ms(rec)
        tool_start = derived_tool_start if derived_tool_start > 0 else None
        if tool_start is not None:
            earliest_tool_start = (
                tool_start if earliest_tool_start is None else min(earliest_tool_start, tool_start)
            )
            if in_tail:
                tail_earliest_tool_start = (
                    tool_start
                    if tail_earliest_tool_start is None
                    else min(tail_earliest_tool_start, tool_start)
                )
        raw_intents.append(rec.intent)
        if in_tail:
            tail_intents.append(rec.intent)
        failed_here = is_failed_call(rec)
        actions.append(
            FoldAction(
                name=ledger_name(rec),
                failed=failed_here,
                op=rec.tool_op,
            )
        )
        if failed_here:
            failed += 1
            if first_failed_id is None:
                first_failed_id = rec.id
    worked = worked_seconds(work_rows)
    duration_s = worked if (head_loaded and worked is not None and worked >= 1) else None
    prior_worked = worked_seconds(prior_work_rows) if tail_offset > 0 else None
    active_elapsed_base_s = (
        prior_worked
        if (tail_offset > 0 and head_loaded and prior_worked is not None and prior_worked > 0)
        else None
    )
    receipt_sender = (
        _single_receipt_sender_of([row.record for row in work_rows])
        if (not actions and group is None)
        else None
    )
    active_started_at_ms: float | None = None
    if head_loaded:
        raw_active_start = (
            (
                tail_earliest_tool_start
                if tail_earliest_tool_start is not None
                else tail_earliest_row_ts
            )
            if tail_offset > 0
            else (earliest_tool_start if earliest_tool_start is not None else earliest_row_ts)
        )
        floor = (
            active_turn_started_at_ms
            if (
                active_turn_started_at_ms is not None
                and math.isfinite(active_turn_started_at_ms)
                and active_turn_started_at_ms > 0
            )
            else None
        )
        if raw_active_start is None:
            # Never fall back to a prior lumped wake's timestamp when the live
            # tail has not stamped its first row yet.
            active_started_at_ms = floor if tail_offset > 0 else None
        elif floor is not None and raw_active_start < floor - _INVOCATION_FLOOR_SKEW_MS:
            active_started_at_ms = floor
        else:
            active_started_at_ms = raw_active_start
    return TurnSummaryFacts(
        duration_s=duration_s,
        actions=len(actions),
        partial=partial,
        failed=failed,
        first_failed_id=first_failed_id,
        count_units=tuple(fold_count_segments(actions)) if actions else (),
        action_buckets=tuple(action_buckets_of(work_rows)),
        group=group,
        receipt_sender=receipt_sender,
        intents=_dedupe_normalized_intents(raw_intents),
        latest_intent=(
            _latest_tool_intent(tail_intents)
            if tail_offset > 0
            else _latest_tool_intent(raw_intents)
        ),
        active_started_at_ms=active_started_at_ms,
        active_elapsed_base_s=active_elapsed_base_s,
        first_ts=span_first_ts if head_loaded else None,
        # Head-cutting hides the span's start (`first_ts`), never the loaded tail's
        # own end timestamp (`span_last_ts`); retaining `last_ts` preserves the
        # temporal anchor for adjacent separated wake bars while `group` / tooltip
        # bounds still guard on `head_loaded` / `partial`.
        last_ts=span_last_ts,
    )


def _settled_close_of(records: Sequence[CondenseRecord], cycles: Sequence[TurnCycle]) -> int:
    settled = -1
    for i in range(len(cycles) - 1, -1, -1):
        close = records[cycles[i].close_index]
        if close.kind == "assistant" and close.stop_reason == "toolUse":
            continue
        settled = cycles[i].close_index
        break
    for i in range(len(records) - 1, settled, -1):
        rec = records[i]
        if is_terminal_marker(rec) or (paints_something(rec) and reports_completed_thought(rec)):
            return i
    return settled


def _run_states_its_own_liveness(records: Sequence[CondenseRecord]) -> bool:
    for rec in records:
        if rec.kind == "assistant" and rec.streaming:
            return True
        if rec.kind == "tool" and rec.phase in ("running", "composing", "queued"):
            return True
    return False


#: Maximum idle gap between consecutive invocations to lump them into one
#: tool-group bar (5 minutes). Beyond 5m, live/answering/non-quiet invocations
#: separate cleanly so an hours-old wake never inflates a fresh wake's bar.
INVOCATION_LUMP_GAP_MS: float = 5 * 60 * 1000

#: Anti-chaining cluster span cap (15 minutes): consecutive close invocations
#: only lump into the current cluster while the next invocation starts within
#: 15m of the cluster's first invocation start.
INVOCATION_LUMP_MAX_SPAN_MS: float = 15 * 60 * 1000

_INVOCATION_FLOOR_SKEW_MS = 2_000.0
_TRIGGER_ADJACENCY_WINDOW_MS = 10_000.0


def _record_start_ms(record: CondenseRecord) -> float:
    """Honest start epoch-ms of ``record``, or ``0.0`` when absent/non-positive."""
    if record.kind == "tool":
        if (
            record.started_at is not None
            and math.isfinite(record.started_at)
            and record.started_at > 0
        ):
            return record.started_at
        if (
            record.ended_at is not None
            and math.isfinite(record.ended_at)
            and record.ended_at > 0
            and record.duration_s is not None
            and math.isfinite(record.duration_s)
            and record.duration_s >= 0
        ):
            derived = record.ended_at - round(record.duration_s * 1000)
            if derived > 0:
                return float(derived)
        if math.isfinite(record.ts) and record.ts > 0:
            if (
                record.duration_s is not None
                and math.isfinite(record.duration_s)
                and record.duration_s >= 0
            ):
                derived = record.ts - round(record.duration_s * 1000)
                if derived > 0:
                    return float(derived)
            return record.ts
        return 0.0
    return record.ts if (math.isfinite(record.ts) and record.ts > 0) else 0.0


def _record_end_ms(record: CondenseRecord) -> float:
    """Honest end epoch-ms of ``record``, or ``0.0`` when absent/non-positive."""
    if record.kind == "tool":
        if record.ended_at is not None and math.isfinite(record.ended_at) and record.ended_at > 0:
            return record.ended_at
        return record.ts if (math.isfinite(record.ts) and record.ts > 0) else 0.0
    return record.ts if (math.isfinite(record.ts) and record.ts > 0) else 0.0


def _span_start_ms(records: Sequence[CondenseRecord], span: SegmentSpan) -> float:
    earliest = 0.0
    for i in range(span.from_idx, span.to_idx + 1):
        ms = _record_start_ms(records[i])
        if ms > 0 and (earliest == 0.0 or ms < earliest):
            earliest = ms
    return earliest


def _span_end_ms(records: Sequence[CondenseRecord], span: SegmentSpan) -> float:
    latest = 0.0
    for i in range(span.from_idx, span.to_idx + 1):
        ms = _record_end_ms(records[i])
        if ms > latest:
            latest = ms
    return latest


def _are_invocations_close(
    prev_end_ms: float,
    next_start_ms: float,
    cluster_first_start_ms: float,
) -> bool:
    """Whether two consecutive invocation slices are close enough to lump.

    Fails closed when timestamps are missing, non-positive, or jump backward
    beyond ``_INVOCATION_FLOOR_SKEW_MS`` (e.g. NTP/clock rollback), and caps
    cluster span at :data:`INVOCATION_LUMP_MAX_SPAN_MS` to prevent indefinite
    chaining.
    """
    if (
        not math.isfinite(prev_end_ms)
        or not math.isfinite(next_start_ms)
        or prev_end_ms <= 0
        or next_start_ms <= 0
    ):
        return False
    if next_start_ms < prev_end_ms - _INVOCATION_FLOOR_SKEW_MS:
        return False
    if (
        math.isfinite(cluster_first_start_ms)
        and cluster_first_start_ms > 0
        and next_start_ms < cluster_first_start_ms - _INVOCATION_FLOOR_SKEW_MS
    ):
        return False
    idle_gap_ms = max(0.0, next_start_ms - prev_end_ms)
    total_span_ms = (
        max(0.0, next_start_ms - cluster_first_start_ms)
        if (math.isfinite(cluster_first_start_ms) and cluster_first_start_ms > 0)
        else idle_gap_ms
    )
    return idle_gap_ms <= INVOCATION_LUMP_GAP_MS and total_span_ms <= INVOCATION_LUMP_MAX_SPAN_MS


def is_invocation_start_candidate(record: CondenseRecord) -> bool:
    """Mirror of Desktop ``transcript-reducer.ts::isInvocationStartCandidate``."""
    if record.kind in ("wake", "peer", "tool"):
        return True
    if record.kind == "custom":
        if record.level == "error":
            return False
        if record.custom_type == "hub_message":
            return not (record.receipt is not None and record.receipt.actor == "operator")
        return record.custom_type in ("job_result", "monitor_prompt", "team_bridge_message")
    if record.kind == "assistant":
        return bool(record.text.strip() or record.inline_ui)
    return False


def is_invocation_user_clear(record: CondenseRecord) -> bool:
    """Whether ``record`` disarms a pending ``attention_started`` without stamping."""
    if record.kind == "user":
        return True
    return (
        record.kind == "custom"
        and record.custom_type == "hub_message"
        and record.receipt is not None
        and record.receipt.actor == "operator"
    )


def find_preceding_job_result_raw_index(
    raw_rows: Sequence[RawRunRow],
    *,
    max_back: int = 1,
) -> int | None:
    """Earliest contiguous preceding ``job_result`` :class:`RawRunRow` index.

    Bounded by ``max_back``. Skips non-record bookkeeping slots (``row.record is None``) so
    interleaved silent entries between ``job_result`` and ``attention_started(opener="job_result")``
    never hide the preceding ``job_result``.
    """
    if not raw_rows:
        return None
    limit = max(1, max_back)
    idx = len(raw_rows) - 1
    found: int | None = None
    steps = 0
    while idx >= 0 and steps < limit:
        rec = raw_rows[idx].record
        if rec is None:
            idx -= 1
            continue
        if not (
            rec.kind == "custom" and rec.custom_type == "job_result" and not rec.invocation_start
        ):
            break
        found = idx
        idx -= 1
        steps += 1
    return found


@dataclass(frozen=True)
class _SplitSpanItem:
    span: SegmentSpan
    is_split_prefix: bool
    is_split_tail: bool
    outer_appendable: bool
    outer_has_next_row: bool
    live_invocation_from: int | None = None


def _is_row_in_flight(record: CondenseRecord) -> bool:
    if record.kind == "tool":
        return record.phase in ("running", "composing", "queued")
    if record.kind == "assistant":
        return record.streaming
    return False


def _span_has_in_flight(records: Sequence[CondenseRecord], span: SegmentSpan) -> bool:
    for i in range(span.from_idx, span.to_idx + 1):
        rec = records[i]
        if (
            rec.kind == "tool"
            and rec.phase in ("running", "composing", "queued")
            and not is_quiet_turn_call(rec)
        ) or (rec.kind == "assistant" and rec.streaming):
            return True
    return False


def _has_substantive_content(
    records: Sequence[CondenseRecord],
    from_idx: int,
    to_idx: int,
) -> bool:
    """Whether ``records[from_idx..to_idx]`` contains real work or receipt content.

    Prevents splitting off a bare ``no_reply`` (done or running) or a non-trigger
    bookkeeping notice (e.g. ``session_mcp_unavailable``) into a phantom bar.
    """
    for i in range(from_idx, to_idx + 1):
        rec = records[i]
        if rec.kind == "tool" and not is_quiet_turn_call(rec):
            return True
        if _is_quiet_group_trigger(rec) or is_internal_episode_origin(rec):
            return True
        if rec.kind == "assistant" and paints_something(rec):
            return True
    return False


def _is_adjacent_trigger_ts(prev_ts: float, anchor_ms: float) -> bool:
    return (
        anchor_ms > 0
        and prev_ts > 0
        and (anchor_ms - prev_ts) <= _TRIGGER_ADJACENCY_WINDOW_MS
        and prev_ts <= anchor_ms + _INVOCATION_FLOOR_SKEW_MS
    )


def _step_back_across_adjacent_triggers(
    records: Sequence[CondenseRecord],
    boundary: int,
    min_idx: int,
    active_turn_started_at_ms: float | None,
) -> int:
    """Step an ``invocation_start`` on a work row back across adjacent triggers."""
    if boundary <= min_idx or records[boundary].kind not in ("tool", "assistant"):
        return boundary
    work_anchor_ms = records[boundary].ts
    turn_anchor_ms = active_turn_started_at_ms or 0.0
    nxt = boundary
    while nxt - 1 >= min_idx:
        prev = records[nxt - 1]
        if _is_quiet_group_trigger(prev) and (
            _is_adjacent_trigger_ts(prev.ts, work_anchor_ms)
            or _is_adjacent_trigger_ts(prev.ts, turn_anchor_ms)
        ):
            nxt -= 1
        else:
            break
    return nxt


def _split_spans_for_invocations(
    records: Sequence[CondenseRecord],
    spans: Sequence[SegmentSpan],
    *,
    is_newest_run: bool,
    live: bool,
    anchored: bool,
    live_from: int,
    active_turn: bool,
    active_turn_started_at_ms: float | None = None,
) -> list[_SplitSpanItem]:
    """3-stage invocation grouping and separation over ``partition_run`` spans.

    Port of Desktop ``turn-collapse-model.ts::splitSpansForInvocations``
    (leaving ``partition_run`` and ``quiet_groups_of`` intact):
    - Stage 1: extract atomic invocation slices from quiet boundaries,
      ``invocation_start`` markers, and (when no structural cut exists) the
      legacy ``active_turn_started_at_ms`` fallback, coalescing non-substantive
      slices so phantom ``no_reply`` bars never form.
    - Stage 2: lump consecutive slices close in wall-clock time
      (``<= INVOCATION_LUMP_GAP_MS`` idle gap and ``<= INVOCATION_LUMP_MAX_SPAN_MS``
      cluster span) while preserving multi-cluster settled ``QuietGroup``
      prefixes when a live/answered/terminated/non-quiet tail arrives within 5m
      and recording ``live_invocation_from`` so active clocks/intents stay honest.
    - Stage 3: fold settled quiet stretches into one ``QuietGroup`` bar (using
      pinned-boundary ``opened_at_span_start=True, closed_at_span_end=True``)
      and separate live, answered, terminated, or non-quiet tails cleanly behind
      their settled prefix.
    """
    result: list[_SplitSpanItem] = []
    valid_active_start = (
        active_turn_started_at_ms
        if (
            active_turn_started_at_ms is not None
            and math.isfinite(active_turn_started_at_ms)
            and active_turn_started_at_ms > 0
        )
        else None
    )

    def span_forms_quiet_group(sub_span: SegmentSpan) -> bool:
        return (
            quiet_group_of_segment(
                records,
                sub_span,
                opened_at_span_start=True,
                closed_at_span_end=True,
            )
            is not None
        )

    for span in spans:
        outer_appendable = span.to_idx == len(records) - 1 and is_newest_run
        outer_has_next_row = span.to_idx + 1 < len(records)

        # Stage 1: collect structural cuts inside (span.from_idx .. span.to_idx].
        quiet_cuts: list[int] = []
        cut_set: set[int] = set()
        for i in range(span.from_idx, span.to_idx):
            if is_quiet_turn_close(records[i]):
                cut = i + 1
                quiet_cuts.append(cut)
                cut_set.add(cut)

        inv_indices: list[int] = [
            i for i in range(span.from_idx + 1, span.to_idx + 1) if records[i].invocation_start
        ]
        last_inv_index = inv_indices[-1] if inv_indices else -1
        for inv_idx in inv_indices:
            prev_quiet_cut_or_span_from = span.from_idx
            for q_cut in reversed(quiet_cuts):
                if q_cut <= inv_idx:
                    prev_quiet_cut_or_span_from = q_cut
                    break
            stepped = _step_back_across_adjacent_triggers(
                records,
                inv_idx,
                prev_quiet_cut_or_span_from,
                valid_active_start if inv_idx == last_inv_index else None,
            )
            if stepped > span.from_idx:
                cut_set.add(stepped)

        # Legacy/old-core live fallback when no structural cut exists.
        if (
            not cut_set
            and is_newest_run
            and anchored
            and valid_active_start is not None
            and (span.to_idx == len(records) - 1 or _span_has_in_flight(records, span))
        ):
            floor_ms = valid_active_start - _INVOCATION_FLOOR_SKEW_MS
            has_prior = False
            has_live = False
            for i in range(span.from_idx, span.to_idx + 1):
                rec = records[i]
                if _is_row_in_flight(rec):
                    has_live = True
                else:
                    end_ms = _record_end_ms(rec)
                    if end_ms > 0 and end_ms < floor_ms:
                        has_prior = True
                    if rec.ts > 0 and rec.ts >= floor_ms:
                        has_live = True
            if has_prior and has_live:
                candidate = -1
                for b in range(span.from_idx + 1, span.to_idx + 1):
                    all_live = True
                    for k in range(b, span.to_idx + 1):
                        rec = records[k]
                        if _is_row_in_flight(rec):
                            continue
                        if rec.ts > 0 and rec.ts < floor_ms:
                            all_live = False
                            break
                    if all_live:
                        candidate = b
                        break
                if candidate > span.from_idx and records[candidate].kind in ("tool", "assistant"):
                    while candidate - 1 >= span.from_idx:
                        prev = records[candidate - 1]
                        if (
                            _is_quiet_group_trigger(prev)
                            and prev.ts > 0
                            and prev.ts >= floor_ms - _TRIGGER_ADJACENCY_WINDOW_MS
                        ):
                            candidate -= 1
                        else:
                            break
                if candidate > span.from_idx:
                    cut_set.add(candidate)

        sorted_cuts = sorted(b for b in cut_set if span.from_idx < b <= span.to_idx)
        if not sorted_cuts:
            result.append(
                _SplitSpanItem(
                    span=span,
                    is_split_prefix=False,
                    is_split_tail=False,
                    outer_appendable=outer_appendable,
                    outer_has_next_row=outer_has_next_row,
                )
            )
            continue

        # Build raw slices and coalesce non-substantive slices forward (leading)
        # or backward (middle/trailing) so phantom `no_reply` bars never form.
        raw_slices: list[SegmentSpan] = []
        slice_from = span.from_idx
        for cut in sorted_cuts:
            raw_slices.append(SegmentSpan(slice_from, cut - 1))
            slice_from = cut
        raw_slices.append(SegmentSpan(slice_from, span.to_idx))

        slices: list[SegmentSpan] = []
        pending_leading_from: int | None = None
        for raw_slice in raw_slices:
            if not _has_substantive_content(records, raw_slice.from_idx, raw_slice.to_idx):
                if slices:
                    slices[-1] = SegmentSpan(slices[-1].from_idx, raw_slice.to_idx)
                elif pending_leading_from is None:
                    pending_leading_from = raw_slice.from_idx
                continue
            merged_from = (
                pending_leading_from if pending_leading_from is not None else raw_slice.from_idx
            )
            pending_leading_from = None
            slices.append(SegmentSpan(merged_from, raw_slice.to_idx))

        if len(slices) <= 1:
            result.append(
                _SplitSpanItem(
                    span=span,
                    is_split_prefix=False,
                    is_split_tail=False,
                    outer_appendable=outer_appendable,
                    outer_has_next_row=outer_has_next_row,
                )
            )
            continue

        # Shared tail-separation predicates used in Stage 2 (D2 guard) and Stage 3.
        followed_by_visible_assistant = (
            span.to_idx + 1 < len(records)
            and records[span.to_idx + 1].kind == "assistant"
            and paints_something(records[span.to_idx + 1])
        )
        followed_by_terminal_marker = span.to_idx + 1 < len(records) and is_terminal_marker(
            records[span.to_idx + 1]
        )
        tail_closes_quietly = is_quiet_turn_close(records[span.to_idx])

        def is_tail_slice_live(sub_span: SegmentSpan) -> bool:
            in_live_region = anchored and span.to_idx >= max(live_from, sub_span.from_idx)
            return (
                is_newest_run
                and in_live_region
                and (
                    _span_has_in_flight(records, sub_span)
                    or ((live or active_turn) and span.to_idx == len(records) - 1)
                )
            )

        def span_has_non_quiet_tool_work(sub_span: SegmentSpan) -> bool:
            return any(
                records[i].kind == "tool" and not is_quiet_turn_call(records[i])
                for i in range(sub_span.from_idx, sub_span.to_idx + 1)
            )

        def slice_start_ms_for(sl: SegmentSpan, is_last_slice: bool) -> float:
            start = _span_start_ms(records, sl)
            if start > 0:
                return start
            if (
                is_last_slice
                and is_newest_run
                and anchored
                and valid_active_start is not None
                and (sl.to_idx == len(records) - 1 or _span_has_in_flight(records, sl))
            ):
                return valid_active_start
            return 0.0

        # Stage 2: merge time-proximate slices left-to-right into clusters.
        # Each cluster tuple is (span, first_start_ms, last_slice_from).
        clusters: list[tuple[SegmentSpan, float, int]] = []
        cur_from = slices[0].from_idx
        cur_to = slices[0].to_idx
        cur_first_start_ms = slice_start_ms_for(slices[0], False)
        cur_last_slice_from = slices[0].from_idx

        for k in range(1, len(slices)):
            next_slice = slices[k]
            is_last_slice = k == len(slices) - 1
            prev_end_ms = _span_end_ms(records, SegmentSpan(cur_from, cur_to))
            next_start_ms = slice_start_ms_for(next_slice, is_last_slice)
            # D2 guard: never steal the final settled receipt out of an existing
            # multi-cluster QuietGroup when a new live/answered/terminated/non-quiet
            # tail arrives within 5m.
            preserve_settled_quiet_prefix = (
                is_last_slice
                and len(clusters) >= 1
                and (
                    is_tail_slice_live(next_slice)
                    or followed_by_visible_assistant
                    or followed_by_terminal_marker
                    or (span_has_non_quiet_tool_work(next_slice) and not tail_closes_quietly)
                )
                and span_forms_quiet_group(SegmentSpan(span.from_idx, cur_to))
            )
            if not preserve_settled_quiet_prefix and _are_invocations_close(
                prev_end_ms, next_start_ms, cur_first_start_ms
            ):
                cur_to = next_slice.to_idx
                cur_last_slice_from = next_slice.from_idx
            else:
                clusters.append(
                    (SegmentSpan(cur_from, cur_to), cur_first_start_ms, cur_last_slice_from)
                )
                cur_from = next_slice.from_idx
                cur_to = next_slice.to_idx
                cur_first_start_ms = next_start_ms
                cur_last_slice_from = next_slice.from_idx
        clusters.append((SegmentSpan(cur_from, cur_to), cur_first_start_ms, cur_last_slice_from))

        if len(clusters) == 1:
            _, _, only_last_slice_from = clusters[0]
            result.append(
                _SplitSpanItem(
                    span=span,
                    is_split_prefix=False,
                    is_split_tail=False,
                    outer_appendable=outer_appendable,
                    outer_has_next_row=outer_has_next_row,
                    live_invocation_from=(
                        only_last_slice_from if only_last_slice_from > span.from_idx else None
                    ),
                )
            )
            continue

        # Stage 3: QuietGroup folding vs separation across time-separated clusters.
        tail_span, _, tail_last_slice_from = clusters[-1]
        tail_is_live_invocation = is_tail_slice_live(tail_span)
        tail_has_non_quiet_tool_work = span_has_non_quiet_tool_work(tail_span)

        # Stage 3a: settled quiet stretch.
        if (
            not tail_is_live_invocation
            and not followed_by_visible_assistant
            and not followed_by_terminal_marker
            and (not tail_has_non_quiet_tool_work or tail_closes_quietly)
        ):
            if span_forms_quiet_group(span):
                result.append(
                    _SplitSpanItem(
                        span=span,
                        is_split_prefix=False,
                        is_split_tail=False,
                        outer_appendable=outer_appendable,
                        outer_has_next_row=outer_has_next_row,
                    )
                )
            else:
                for k in range(len(clusters) - 1):
                    result.append(
                        _SplitSpanItem(
                            span=clusters[k][0],
                            is_split_prefix=True,
                            is_split_tail=(k > 0),
                            outer_appendable=outer_appendable,
                            outer_has_next_row=outer_has_next_row,
                        )
                    )
                result.append(
                    _SplitSpanItem(
                        span=tail_span,
                        is_split_prefix=False,
                        is_split_tail=True,
                        outer_appendable=False,
                        outer_has_next_row=outer_has_next_row,
                        live_invocation_from=(
                            tail_last_slice_from
                            if tail_last_slice_from > tail_span.from_idx
                            else None
                        ),
                    )
                )
            continue

        # Stage 3b: separated tail (live, answered, terminated, or non-quiet >5m
        # after prior work). Fold settled prefix when it forms a QuietGroup.
        prefix_count = len(clusters) - 1
        prefix_span = SegmentSpan(span.from_idx, clusters[prefix_count - 1][0].to_idx)
        if prefix_count == 1 or span_forms_quiet_group(prefix_span):
            result.append(
                _SplitSpanItem(
                    span=prefix_span,
                    is_split_prefix=True,
                    is_split_tail=False,
                    outer_appendable=outer_appendable,
                    outer_has_next_row=outer_has_next_row,
                )
            )
        else:
            idx = 0
            while idx < prefix_count:
                best_end = idx
                for end in range(prefix_count - 1, idx, -1):
                    if span_forms_quiet_group(
                        SegmentSpan(clusters[idx][0].from_idx, clusters[end][0].to_idx)
                    ):
                        best_end = end
                        break
                result.append(
                    _SplitSpanItem(
                        span=SegmentSpan(clusters[idx][0].from_idx, clusters[best_end][0].to_idx),
                        is_split_prefix=True,
                        is_split_tail=(idx > 0),
                        outer_appendable=outer_appendable,
                        outer_has_next_row=outer_has_next_row,
                    )
                )
                idx = best_end + 1

        result.append(
            _SplitSpanItem(
                span=tail_span,
                is_split_prefix=False,
                is_split_tail=True,
                outer_appendable=False,
                outer_has_next_row=outer_has_next_row,
                live_invocation_from=(
                    tail_last_slice_from if tail_last_slice_from > tail_span.from_idx else None
                ),
            )
        )
    return result


def _plan_run(
    rows: Sequence[Row],
    run: TurnRun,
    *,
    live: bool,
    mode: Literal["by-turn", "by-response"] = "by-turn",
    older_rows_exist: bool = False,
    pin_extra: Callable[[CondenseRecord], bool] | None = None,
    active_turn_started_at_ms: float | None = None,
) -> RunCollapsePlan:
    run_rows = rows[run.opening_index : run.end_index + 1]
    records = [row.record for row in run_rows]
    from_idx = 1 if run.opens_with_user_row else 0
    head_loaded_is_runs_own = run.opens_with_user_row
    ep_pins = internal_episode_pins(records)

    # Lone opening receipt safety rule: when a run opens directly on an
    # internal-origin receipt (no user row, no older rows above the window, no
    # settled closing answer, and strictly < 2 receipts before the first
    # boundary), pin that opening receipt inline so a failed job verdict or
    # opening peer request stays visible while any following tools condense
    # cleanly beneath it.
    opening_receipt_pin: int | None = None
    if (
        not run.opens_with_user_row
        and not older_rows_exist
        and run.closing_answer_id is None
        and run.quiet_close_id is None
        and records
        and is_internal_episode_origin(records[0])
    ):
        opening_receipts = 0
        for rec in records:
            if (
                stays_visible_while_collapsed(rec)
                or internal_episode_boundary(rec)
                or rec.kind == "user"
                or (rec.kind == "assistant" and not rec.streaming)
            ):
                break
            if is_internal_episode_origin(rec):
                opening_receipts += 1
        if opening_receipts < 2:
            opening_receipt_pin = 0

    def is_pinned(idx: int, rec: CondenseRecord) -> bool:
        if rec.unknown or rec.has_inline_media:
            return True
        if stays_visible_while_collapsed(rec):
            return True
        if idx in ep_pins:
            return True
        if opening_receipt_pin == idx:
            return True
        if owns_detached_media_job(rec) or (rec.kind == "custom" and rec.has_video_receipt):
            return True
        if (
            rec.kind == "tool"
            and (is_music_gen_tool(rec.tool_name) or is_video_gen_tool(rec.tool_name))
            and rec.phase != "done"
        ):
            return True
        if pin_extra is not None and pin_extra(rec):
            return True
        return False

    partition = partition_run(records, from_idx=from_idx, pinned=is_pinned, mode=mode)

    response_closes: set[int] = set()
    for cycle in partition.cycles:
        rec = records[cycle.close_index]
        if (
            cycle.cls == "response"
            and rec.kind == "assistant"
            and not rec.streaming
            and (rec.stop_reason is None or reports_completed_thought(rec))
        ):
            response_closes.add(cycle.close_index)

    human_pending_before: list[bool] = []
    human_pending = False
    for idx, rec in enumerate(records):
        human_pending_before.append(human_pending)
        if rec.kind == "user" or (
            rec.kind == "custom"
            and rec.receipt is not None
            and (rec.receipt.expects_reply is True or rec.receipt.steer is True)
        ):
            human_pending = True
        elif idx in response_closes or reports_completed_thought(rec) or is_quiet_turn_close(rec):
            human_pending = False

    answer_at = partition.answer.close_index if partition.answer is not None else None
    answer_id = records[answer_at].id if answer_at is not None else None

    quiet_close_at: int | None = None
    if run.quiet_close_id is not None:
        for idx, rec in enumerate(records):
            if rec.id == run.quiet_close_id:
                quiet_close_at = idx
                break

    anchored = live or _run_states_its_own_liveness(records)
    settled_at = _settled_close_of(records, partition.cycles) if anchored else -1
    live_from = (settled_at + 1) if anchored else -1

    is_tail_run = run.end_index == len(rows) - 1
    segment_items = _split_spans_for_invocations(
        records,
        partition.segments,
        is_newest_run=is_tail_run,
        live=live,
        anchored=anchored,
        live_from=live_from,
        active_turn=live,
        active_turn_started_at_ms=active_turn_started_at_ms if is_tail_run else None,
    )

    nearest = -1
    pre_answer_count = 0
    for i, item in enumerate(segment_items):
        if answer_at is None or item.span.to_idx < answer_at:
            nearest = i
            if not item.is_split_prefix:
                pre_answer_count += 1

    # Single-tier immediate condensing: every run with at least one hidden
    # segment is eligible to condense, even on a head-cut run whose closing
    # answer has been superseded by new live work. Head-cut duration honesty is
    # still enforced per segment via `head_loaded` / `partial`.
    collapsible = bool(segment_items)

    segments: list[SegmentPlan] = []
    for i, item in enumerate(segment_items):
        span = item.span
        is_split_prefix = item.is_split_prefix
        is_split_tail = item.is_split_tail
        seg_rows = tuple(run_rows[span.from_idx : span.to_idx + 1])
        after_answer = answer_at is not None and span.from_idx > answer_at
        head_loaded = not (span.from_idx == from_idx and not head_loaded_is_runs_own)

        ep_live = (
            (not is_split_prefix)
            and anchored
            and span.to_idx >= live_from
            and span.to_idx == len(records) - 1
            and is_tail_run
        )
        ep_unsettled = (not is_split_prefix) and anchored and span.to_idx >= live_from
        internal = internal_episode_of(
            records,
            span,
            head_loaded=head_loaded,
            live=ep_live,
            unsettled=ep_unsettled,
            human_pending=human_pending_before[span.from_idx],
            older_rows_exist=older_rows_exist,
            prior_settled_invocation=is_split_tail,
        )
        group = quiet_group_of_segment(
            records,
            span,
            span_head_loaded=head_loaded,
            open_tail=((not is_split_prefix) and span.to_idx == len(records) - 1 and is_tail_run),
            closed_at_span_end=True,
            opened_at_span_start=True,
        )
        appendable = (
            (not is_split_tail) and item.outer_appendable
            if is_split_prefix
            else (span.to_idx == len(run_rows) - 1 and is_tail_run)
        )
        if appendable:
            key = f"qg:{seg_rows[0].record.id}"
        elif after_answer or (
            is_split_prefix
            and ((not item.outer_has_next_row) or (is_split_tail and item.outer_appendable))
        ):
            key = f"seg:{seg_rows[0].record.id}"
        else:
            anchor_row = (
                run_rows[span.to_idx + 1] if span.to_idx + 1 < len(run_rows) else seg_rows[-1]
            )
            key = f"seg:{anchor_row.record.id}"

        label_kind = segment_label_kind(
            records,
            partition.cycles,
            span,
            group,
            span_local_only=is_split_tail,
        )
        if label_kind is None and internal is not None and records[span.from_idx].kind == "notice":
            label_kind = {"kind": "job"}

        receipt_count = sum(
            1
            for row in seg_rows
            if is_internal_episode_origin(row.record) or _is_quiet_group_trigger(row.record)
        )
        has_tool_row = any(
            row.record.kind == "tool" and not is_quiet_turn_call(row.record) for row in seg_rows
        )
        has_in_flight_tool = any(
            row.record.kind == "tool"
            and row.record.phase in ("running", "composing", "queued")
            and not is_quiet_turn_call(row.record)
            for row in seg_rows
        )
        is_active_tail_span = (
            (not is_split_prefix)
            and live
            and span.to_idx >= live_from
            and span.to_idx == len(run_rows) - 1
            and is_tail_run
        )
        active_here = (not is_split_prefix) and (
            (anchored and span.to_idx >= live_from and is_tail_run and has_in_flight_tool)
            or (is_active_tail_span and (has_tool_row or receipt_count > 0 or internal is not None))
        )
        live_invocation_start_offset = (
            item.live_invocation_from - span.from_idx
            if (
                active_here
                and item.live_invocation_from is not None
                and item.live_invocation_from > span.from_idx
            )
            else None
        )
        facts = _facts_of(
            seg_rows,
            partial=not head_loaded,
            head_loaded=head_loaded,
            group=group,
            active_turn_started_at_ms=(active_turn_started_at_ms if active_here else None),
            live_invocation_start_offset=live_invocation_start_offset,
        )
        has_settled_answer_before = is_split_tail or any(
            records[idx].kind == "assistant" and not records[idx].streaming
            for idx in range(span.from_idx)
        )
        is_lone_opening_receipt = (
            not has_tool_row
            and not has_settled_answer_before
            and 0 < receipt_count < 2
            and internal is None
            and group is None
        )
        fold_eligible = (collapsible or internal is not None) and not is_lone_opening_receipt
        has_nothing_to_show = (
            label_kind is None
            and internal is None
            and group is None
            and facts.actions == 0
            and facts.duration_s is None
            and not facts.intents
            and facts.receipt_sender is None
        )
        collapsed_here = fold_eligible and not has_nothing_to_show
        completed = (
            False
            if active_here
            else segment_is_completed(
                records,
                partition.cycles,
                span,
                answer_at,
                label_kind is not None,
                quiet_close_at,
            )
        )
        stamp_ts = (
            None
            if active_here
            else (
                records[answer_at].ts
                if (i == nearest and answer_at is not None and pre_answer_count == 1)
                else None
            )
        )
        segments.append(
            SegmentPlan(
                key=key,
                rows=seg_rows,
                first_id=seg_rows[0].record.id,
                segment_ids=tuple(r.record.id for r in seg_rows),
                gap=_segment_gap(seg_rows[0], span.from_idx > from_idx),
                after_answer=after_answer,
                label_kind=label_kind,
                internal=internal,
                completed=completed,
                collapsed=collapsed_here,
                stamp_ts=stamp_ts,
                facts=facts,
                span=span,
                is_split_tail=is_split_tail,
            )
        )

    turn_rows = run_rows if answer_at is None else run_rows[: answer_at + 1]
    turn_facts = _facts_of(
        turn_rows,
        partial=not head_loaded_is_runs_own,
        head_loaded=head_loaded_is_runs_own,
    )
    hidden = tuple(r for seg in segments for r in seg.rows)
    return RunCollapsePlan(
        key=run.key,
        run=run,
        collapses=any(seg.collapsed for seg in segments),
        record_ids=tuple(r.record.id for r in run_rows),
        hidden=hidden,
        gap=segments[0].gap if segments else "item",
        facts=turn_facts,
        answer_id=answer_id,
        stamp_ts=records[answer_at].ts if answer_at is not None else None,
        segments=tuple(segments),
    )


def collapse_plan(
    rows: Sequence[Row],
    *,
    live: bool = False,
    mode: Literal["by-turn", "by-response"] = "by-turn",
    older_rows_exist: bool = False,
    pin_extra: Callable[[CondenseRecord], bool] | None = None,
    active_turn_started_at_ms: float | None = None,
) -> CollapsePlan:
    """Port of `turn-collapse-model.ts::collapsePlan`."""
    runs = runs_of(rows)
    planned: list[RunCollapsePlan] = []
    for index, run in enumerate(runs):
        is_last = index == len(runs) - 1
        planned.append(
            _plan_run(
                rows,
                run,
                live=(is_last and live),
                mode=mode,
                older_rows_exist=older_rows_exist,
                pin_extra=pin_extra,
                active_turn_started_at_ms=(active_turn_started_at_ms if is_last else None),
            )
        )
    return CollapsePlan(runs=tuple(planned))


# ---------------------------------------------------------------------------
# Durable journal entry -> CondenseRecord (mirrors transcript-reducer.ts::durableRecord)
# ---------------------------------------------------------------------------


def _has_background_proposal(details: Mapping[str, Any], refs: Sequence[MediaRef]) -> bool:
    """Mirror desktop backgroundProposal on a settled, successful setting result.

    Keep the review action available on reopen. Image proposals still need
    their own attachment; visibility proposals never carry media.
    """
    if details.get("key") != "desktop.background":
        return False
    from local_operator.background_proposal import (
        VisibilityProposal,
        parse_background_proposal,
    )

    try:
        proposal = parse_background_proposal(details.get("background"))
    except ValueError:
        return False
    if isinstance(proposal, VisibilityProposal):
        return not refs
    return any(
        ref.kind == "image" and ref.attachment == proposal.attachment and not ref.data
        for ref in refs
    )


def _is_ask_gate_divert_details(details: Any) -> bool:
    if not isinstance(details, Mapping):
        return False
    gate = details.get("ask_gate")
    return isinstance(gate, Mapping) and bool(gate.get("hidden"))


_HARNESS_ROWS_FUNCS: tuple[Any, Any, Any, Any, Any] | None = None
_HUB_RECEIPT_FUNC: Any = None
_SANITIZE_INTENT_FUNC: Callable[[Any], str | None] | None = None


def _harness_row_funcs() -> tuple[Any, Any, Any, Any, Any]:
    global _HARNESS_ROWS_FUNCS
    if _HARNESS_ROWS_FUNCS is None:
        from local_operator.harness.rows import (
            is_binding_notice_row,
            is_harness_chrome,
            is_harness_injection,
            is_hidden_tool_row,
            is_internal_transcript_notice_row,
        )

        _HARNESS_ROWS_FUNCS = (
            is_binding_notice_row,
            is_hidden_tool_row,
            is_harness_chrome,
            is_harness_injection,
            is_internal_transcript_notice_row,
        )
    return _HARNESS_ROWS_FUNCS


def _is_harness_chrome_text(text: str) -> bool:
    if not text:
        return False
    _, _, is_harness_chrome, _, _ = _harness_row_funcs()
    return bool(is_harness_chrome(text))


def _is_harness_injected_payload(payload: Mapping[str, Any]) -> bool:
    _, _, _, is_harness_injection, _ = _harness_row_funcs()
    return bool(is_harness_injection(payload))


def _hub_receipt_marker_for(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    global _HUB_RECEIPT_FUNC
    if _HUB_RECEIPT_FUNC is None:
        from local_operator.harness.hub_receipts import hub_receipt_marker

        _HUB_RECEIPT_FUNC = hub_receipt_marker
    return _HUB_RECEIPT_FUNC(payload)


def _sanitize_intent_value(value: Any) -> str | None:
    global _SANITIZE_INTENT_FUNC
    if _SANITIZE_INTENT_FUNC is None:
        from local_operator.harness.intent import sanitize_intent

        _SANITIZE_INTENT_FUNC = sanitize_intent
    return _SANITIZE_INTENT_FUNC(value)


def _delivery_state_of(details: Mapping[str, Any]) -> str | None:
    delivery = details.get("delivery")
    if isinstance(delivery, Mapping):
        state = delivery.get("state")
        if isinstance(state, str) and state:
            return state
    return None


_ASK_NON_QUEUED_REFUSAL_KEYS: frozenset[str] = frozenset({"error", "refused", "__fault"})


def _is_queued_ask_details(details_map: Mapping[str, Any]) -> bool:
    """Whether a non-error durable ``ask`` tool row queued a local or relayed ask.

    Includes both local asks (``status == "queued"`` + ``ask_id``) and relayed
    asks (same shape plus ``relay``), plus legacy durable queued-ask rows that
    carry an ``ask_id`` without an explicit ``status`` or refusal keys.
    Refusals, non-queued statuses (e.g. ``withdrawn``, ``error``, remote
    ``resurfaced``/``pending`` without a local ``ask_id``), and empty details
    return ``False`` so failed or non-queued calls stay collapsed.
    """
    if not details_map:
        return False
    if any(details_map.get(key) for key in _ASK_NON_QUEUED_REFUSAL_KEYS):
        return False
    ask_id = str(details_map.get("ask_id") or "").strip()
    if not ask_id:
        return False
    status = details_map.get("status")
    if status is None or status == "":
        return True
    return str(status) == "queued"


def durable_record_from_entry(
    entry: Mapping[str, Any],
    *,
    seq: int | None = None,
    call_ops: Mapping[str, str] | None = None,
    call_intents: Mapping[str, str] | None = None,
    inline_ui_ids: set[str] | frozenset[str] | None = None,
    supplements: bool = True,
    diff_bindings: bool = False,
) -> CondenseRecord | None:
    """Project one raw or stripped desktop journal entry to a :class:`CondenseRecord`.

    Returns ``None`` for unpaintable / silent bookkeeping entries that desktop
    `durableRecord` drops. Unknown future entry types return a `CondenseRecord`
    with ``kind="unknown", unknown=True`` so positive-collapse fail-safe always
    emits them verbatim in `entries`.
    """
    rec = _durable_record_body_from_entry(
        entry,
        seq=seq,
        call_ops=call_ops,
        call_intents=call_intents,
        inline_ui_ids=inline_ui_ids,
        supplements=supplements,
        diff_bindings=diff_bindings,
    )
    if rec is None:
        return None
    raw_payload = entry.get("payload")
    wire_inv = entry.get("invocation_start") is True or (
        isinstance(raw_payload, Mapping) and raw_payload.get("invocation_start") is True
    )
    if wire_inv and not rec.invocation_start:
        return replace(rec, invocation_start=True)
    return rec


def _durable_record_body_from_entry(
    entry: Mapping[str, Any],
    *,
    seq: int | None = None,
    call_ops: Mapping[str, str] | None = None,
    call_intents: Mapping[str, str] | None = None,
    inline_ui_ids: set[str] | frozenset[str] | None = None,
    supplements: bool = True,
    diff_bindings: bool = False,
) -> CondenseRecord | None:
    is_binding_notice_row, is_hidden_tool_row, _, _, is_internal_transcript_notice_row = (
        _harness_row_funcs()
    )
    if (
        is_binding_notice_row(entry)
        or is_hidden_tool_row(entry)
        or is_internal_transcript_notice_row(entry)
    ):
        return None

    etype = str(entry.get("type") or "")
    entry_id = str(entry.get("id") or "")
    ts_s = _float_or_none(entry.get("ts")) or 0.0
    ts_ms = float(round(ts_s * 1000.0))
    raw_payload = entry.get("payload")
    payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}

    if etype == "compaction":
        return CondenseRecord(
            kind="compaction",
            id=entry_id,
            entry_id=entry_id,
            seq=seq,
            ts=ts_ms,
            text="Context compacted",
        )

    if etype == "custom":
        ctype = str(payload.get("custom_type") or "")
        details = payload.get("details")
        details_map: Mapping[str, Any] = details if isinstance(details, Mapping) else {}
        if ctype == "completion_attention":
            anchor = details_map.get("anchor")
            mkind = details_map.get("kind")
            if isinstance(anchor, str) and mkind in ("closed", "retired", "error", "interrupted"):
                lvl = "info" if mkind == "closed" else ("error" if mkind == "error" else "warning")
                return CondenseRecord(
                    kind="notice",
                    id=anchor,
                    entry_id=entry_id,
                    seq=seq,
                    ts=ts_ms,
                    text=str(mkind),
                    level=lvl,
                    complete=True,
                )
            return None
        if ctype == "supplement_v1":
            if not supplements:
                return None
            anchor = details_map.get("anchor")
            rec_id = f"supplement:{anchor}" if isinstance(anchor, str) and anchor else entry_id
            return CondenseRecord(
                kind="supplement",
                id=rec_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
            )
        if ctype == "tool_call_diff_binding_v1":
            if not diff_bindings:
                return None
            return CondenseRecord(
                kind="unknown",
                id=entry_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
                unknown=True,
            )
        # All other `type=="custom"` entries are dropped by `strip_entry` (open_frame.py).
        return None

    if etype == "prune":
        # Known non-paintable journal entry type; desktop durableRecord returns null.
        return None

    if etype != "message":
        # Positive-collapse fail-safe: unknown future entry type stays visible verbatim!
        return CondenseRecord(
            kind="unknown",
            id=entry_id,
            entry_id=entry_id,
            seq=seq,
            ts=ts_ms,
            unknown=True,
        )

    msg_kind = str(payload.get("kind") or "message")
    if msg_kind == "custom":
        ctype = str(payload.get("custom_type") or "")
        if ctype in SILENT_CUSTOM_TYPES or ctype == "nested_diff_binding_v1":
            return None
        details = payload.get("details")
        details_map = details if isinstance(details, Mapping) else {}
        if ctype == "compaction_refused":
            detail_s = str(details_map.get("detail") or "").strip() or "compaction did not run"
            lvl = "error" if detail_s.startswith("compaction failed") else "warning"
            return CondenseRecord(
                kind="notice",
                id=entry_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
                text=detail_s,
                level=lvl,
                complete=False,
            )
        if ctype == "hub_message":
            receipt = hub_fields(details_map)
            if not receipt.body.strip():
                return None
            media_src = payload if payload.get("content") else details_map
            refs, has_inline = extract_media_refs(media_src, entry_id)
            return CondenseRecord(
                kind="custom",
                id=entry_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
                custom_type=ctype,
                text=receipt.envelope or receipt.body,
                level="info",
                receipt=receipt,
                has_media=bool(refs),
                has_inline_media=has_inline,
                media_refs=tuple(refs),
            )
        if ctype == "peer_message":
            body, sender = peer_fields(details_map)
            return CondenseRecord(
                kind="peer",
                id=entry_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
                body=body,
                sender=sender,
            )
        if ctype == "wake_prompt":
            if details_map.get("wake_catchup") or details_map.get("hidden") is True:
                return None
            text = str(details_map.get("text") or "")
            if not text.strip():
                return None
            return CondenseRecord(
                kind="wake",
                id=entry_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
                text=text,
            )
        if ctype == "ask_response":
            return CondenseRecord(
                kind="ask_response",
                id=entry_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
            )
        if ctype == "ask_timeout":
            return CondenseRecord(
                kind="ask_timeout",
                id=entry_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
            )
        if ctype == "supplement_v1":
            anchor = details_map.get("anchor")
            rec_id = f"supplement:{anchor}" if isinstance(anchor, str) and anchor else entry_id
            return CondenseRecord(
                kind="supplement",
                id=rec_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
            )
        if ctype == "audio_settle_v1" and details_map.get("terminal") is True:
            # Terminal audio settlement renders a cost caption even when `detail` is empty.
            text = str(details_map.get("text") or details_map.get("detail") or "audio_settle_v1")
            music = False
            video = False
        else:
            raw_t = details_map.get("text")
            if raw_t is None:
                raw_t = details_map.get("detail")
            text = "" if raw_t is None else str(raw_t)
            music = ctype == "job_result" and is_music_receipt(details_map)
            video = ctype == "job_result" and not music and is_video_receipt(details_map)
            # Media receipts carry their own visible card even without prose.
            if not text.strip() and not music and not video:
                return None
        media_refs = (
            _music_receipt_media_refs(details_map)
            if music
            else _video_receipt_media_refs(details_map) if video else []
        )
        bridge_sender = _bridge_sender_name(details_map) if ctype == "team_bridge_message" else ""
        # Lifecycle alerts and routine deltas share `monitor_prompt`; rely strictly
        # on the producer's `details.kind`, never prose or opt-in `notify`.
        raw_kind = details_map.get("kind")
        monitor_alert = (
            ctype == "monitor_prompt"
            and isinstance(raw_kind, str)
            and raw_kind in _MONITOR_ALERT_KINDS
        )
        lvl = "error" if ctype == "session_incident" else "info"
        return CondenseRecord(
            kind="custom",
            id=entry_id,
            entry_id=entry_id,
            seq=seq,
            ts=ts_ms,
            custom_type=ctype,
            text=text,
            level=lvl,
            bridge_sender=bridge_sender,
            has_music_receipt=music,
            has_video_receipt=video,
            monitor_alert=monitor_alert,
            has_media=bool(media_refs),
            media_refs=tuple(media_refs),
        )

    role = str(payload.get("role") or "")
    if role == "user":
        hub = _hub_receipt_marker_for(payload)
        if hub is not None:
            receipt = hub_fields({**hub, "text": message_text(payload)})
            if receipt.body.strip():
                refs, has_inline = extract_media_refs(payload, entry_id)
                return CondenseRecord(
                    kind="custom",
                    id=entry_id,
                    entry_id=entry_id,
                    seq=seq,
                    ts=ts_ms,
                    custom_type="hub_message",
                    text=receipt.envelope or receipt.body,
                    level="info",
                    receipt=receipt,
                    has_media=bool(refs),
                    has_inline_media=has_inline,
                    media_refs=tuple(refs),
                )
        if _is_harness_injected_payload(payload):
            return None
        text = message_text(payload)
        if _is_harness_chrome_text(text):
            return None
        if text.startswith("Harness recovery notice:"):
            return CondenseRecord(
                kind="notice",
                id=entry_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
                text=text,
                level="warning",
                complete=False,
            )
        return CondenseRecord(
            kind="user",
            id=entry_id,
            entry_id=entry_id,
            seq=seq,
            ts=ts_ms,
            text=text,
        )

    if role == "assistant":
        raw_calls = payload.get("tool_calls")
        tool_calls = raw_calls if isinstance(raw_calls, list) else []
        text = message_text(payload)
        has_inline_ui = bool(inline_ui_ids and entry_id in inline_ui_ids)
        stop_reason_raw = payload.get("stop_reason")
        if not text and not has_inline_ui and tool_calls:
            stop_reason = str(stop_reason_raw) if stop_reason_raw is not None else "toolUse"
            return CondenseRecord(
                kind="assistant",
                id=entry_id,
                entry_id=entry_id,
                seq=seq,
                ts=ts_ms,
                text="",
                inline_ui=False,
                streaming=False,
                stop_reason=stop_reason,
                calls_tools=True,
            )
        return CondenseRecord(
            kind="assistant",
            id=entry_id,
            entry_id=entry_id,
            seq=seq,
            ts=ts_ms,
            text=text,
            inline_ui=has_inline_ui,
            streaming=False,
            calls_tools=len(tool_calls) > 0,
            stop_reason=str(stop_reason_raw) if isinstance(stop_reason_raw, str) else None,
        )

    if role == "tool":
        provider = payload.get("provider_payload")
        provider_map: Mapping[str, Any] = provider if isinstance(provider, Mapping) else {}
        details = provider_map.get("details")
        details_map = details if isinstance(details, Mapping) else {}
        if _is_ask_gate_divert_details(details_map):
            return None
        tool_call_id = str(payload.get("tool_call_id") or entry_id)
        rec_id = f"tool:{tool_call_id}"
        tool_name = str(payload.get("tool_name") or "")
        interrupted = is_interrupted_fault(details_map.get("__fault"))
        op = ""
        if call_ops is not None and tool_call_id in call_ops:
            op = call_ops[tool_call_id]
        else:
            raw_args = details_map.get("args")
            if isinstance(raw_args, Mapping):
                op = tool_op(raw_args)
        # Intent comes from the assistant tool_calls[].arguments["i"] pass (via
        # call_intents) or a direct payload["intent"] on the tool row. Never fall
        # back to details_map["args"]["i"]: any "i" that survived execution belongs
        # to a tool schema that genuinely owns an "i" parameter.
        raw_intent: Any = (
            call_intents[tool_call_id]
            if (call_intents is not None and tool_call_id in call_intents)
            else None
        )
        intent = _sanitize_intent_value(raw_intent) if raw_intent is not None else None
        if intent is None:
            intent = _sanitize_intent_value(payload.get("intent"))
        refs, has_inline = extract_media_refs(payload, rec_id)
        is_error = False if interrupted else bool(payload.get("is_error"))
        has_video_receipt = False
        if tool_name == "video_status" and not is_error and not interrupted:
            vs_receipt = _video_status_completed_receipt(details_map)
            if vs_receipt is not None:
                has_video_receipt = True
                if not refs:
                    refs = _video_receipt_media_refs(vs_receipt)
        fault_kind = details_map.get("__fault")
        is_video_job = (
            video_job_id_of(
                tool_name,
                phase="done",
                is_error=is_error,
                stopped=interrupted,
                never_sent=False,
                not_run_kind=fault_kind if isinstance(fault_kind, str) else None,
                not_run_reason=None,
                has_media=bool(refs),
                details=details_map,
            )
            is not None
        )
        is_queued_ask = (
            tool_name == "ask"
            and not is_error
            and not interrupted
            and _is_queued_ask_details(details_map)
        )
        return CondenseRecord(
            kind="tool",
            id=rec_id,
            entry_id=entry_id,
            seq=seq,
            ts=ts_ms,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            tool_op=op,
            intent=intent,
            phase="done",
            is_error=is_error,
            stopped=interrupted,
            delivery=_delivery_state_of(details_map),
            duration_s=_float_or_none(provider_map.get("duration_s")),
            is_music_job=(
                is_music_gen_tool(tool_name)
                and _has_progress_details_discriminator(details_map)
                and music_job_id_of(details_map) is not None
            ),
            is_video_job=is_video_job,
            is_image_gen=is_image_gen_tool(tool_name),
            is_queued_ask=is_queued_ask,
            is_background_proposal=(
                tool_name == "setting"
                and not is_error
                and not interrupted
                and _has_background_proposal(details_map, refs)
            ),
            has_video_receipt=has_video_receipt,
            has_media=bool(refs),
            has_inline_media=has_inline,
            media_refs=tuple(refs),
        )

    # Unknown message role -> positive-collapse fail-safe keeps it visible!
    return CondenseRecord(
        kind="unknown",
        id=entry_id,
        entry_id=entry_id,
        seq=seq,
        ts=ts_ms,
        unknown=True,
    )


# ---------------------------------------------------------------------------
# Compact persisted run summary (SQLite companion + cold streaming shared output)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CondensedSegmentSummary:
    """Compact, JSON-serializable summary of one collapsed segment within a run.

    Timestamps here are stored in **seconds epoch** (matching wire `CollapsedSegment`).
    """

    id: str  # "seg-span:<span_start_id>"
    run_key: str
    segment_key: str
    first_id: str  # first PAINTING record id (TurnSummary anchorRecordId)
    # Inclusive first raw journal entry id (incl. leading empty assistant tool_calls)
    span_start_id: str
    span_end_id: str  # inclusive last raw journal entry id
    first_seq: int | None
    last_seq: int | None
    first_ts: float  # seconds epoch
    last_ts: float  # seconds epoch
    row_count: int
    paintable_count: int
    saw_work: bool
    is_step: bool
    closes_quietly: bool
    quiet_close_id: str | None
    after_answer: bool
    completed: bool
    has_narration_rows: bool
    all_cross_session: bool
    label_kind: dict[str, str] | None
    action_count: int
    failed_count: int
    worked_seconds: float | None
    partial: bool
    complete: bool
    cross_session_action_count: int
    cross_session_worked_seconds: float | None
    action_buckets: tuple[ActionBucket, ...]
    group: dict[str, Any] | None  # wire-shaped CollapsedSegmentQuietGroup dict
    internal: dict[str, Any] | None
    media_seqs: tuple[int, ...]  # journal seqs inside this span carrying attachment media refs
    media_count: int  # picture ref count for FoldMedia strip
    stamp_ts: float | None  # seconds epoch
    carries_turn_head: bool
    has_cross_session: bool = False
    has_internal_origin: bool = False
    exits_receipt_context: bool = False
    intents: tuple[str, ...] = ()
    # Non-cross-session intent list computed only when ``cross_session_action_count > 0``
    # so ``_segment_to_wire(..., hide_cross_session=True)`` never leaks ``send`` intents.
    non_cross_session_intents: tuple[str, ...] | None = None
    # Clean sender display name when this collapsed segment holds strictly one named
    # peer, hub_message, or team_bridge_message receipt with zero tool actions.
    receipt_sender: str | None = None
    # Sparse execution-invocation boundary marker (serialized only when True) so
    # Desktop cold-open can detect server-split invocations across placeholders.
    invocation_start: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "run_key": self.run_key,
            "segment_key": self.segment_key,
            "first_id": self.first_id,
            "span_start_id": self.span_start_id,
            "span_end_id": self.span_end_id,
            "first_seq": self.first_seq,
            "last_seq": self.last_seq,
            "first_ts": self.first_ts,
            "last_ts": self.last_ts,
            "row_count": self.row_count,
            "paintable_count": self.paintable_count,
            "saw_work": self.saw_work,
            "is_step": self.is_step,
            "closes_quietly": self.closes_quietly,
            "quiet_close_id": self.quiet_close_id,
            "after_answer": self.after_answer,
            "completed": self.completed,
            "has_narration_rows": self.has_narration_rows,
            "all_cross_session": self.all_cross_session,
            "label_kind": self.label_kind,
            "action_count": self.action_count,
            "failed_count": self.failed_count,
            "worked_seconds": self.worked_seconds,
            "partial": self.partial,
            "complete": self.complete,
            "cross_session_action_count": self.cross_session_action_count,
            "cross_session_worked_seconds": self.cross_session_worked_seconds,
            "action_buckets": [b.to_dict() for b in self.action_buckets],
            "intents": list(self.intents),
            "group": self.group,
            "internal": self.internal,
            "media_seqs": list(self.media_seqs),
            "media_count": self.media_count,
            "stamp_ts": self.stamp_ts,
            "carries_turn_head": self.carries_turn_head,
            "has_cross_session": self.has_cross_session,
            "has_internal_origin": self.has_internal_origin,
            "exits_receipt_context": self.exits_receipt_context,
        }
        if self.non_cross_session_intents is not None:
            out["non_cross_session_intents"] = list(self.non_cross_session_intents)
        if self.receipt_sender is not None:
            out["receipt_sender"] = self.receipt_sender
        if self.invocation_start:
            out["invocation_start"] = True
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CondensedSegmentSummary:
        get = raw.get
        first_seq = get("first_seq")
        last_seq = get("last_seq")
        quiet_close_id = get("quiet_close_id")
        lk = get("label_kind")
        worked_seconds = get("worked_seconds")
        cross_worked = get("cross_session_worked_seconds")
        raw_buckets = get("action_buckets")
        grp = get("group")
        intr = get("internal")
        raw_media = get("media_seqs")
        stamp_ts = get("stamp_ts")
        raw_intents = get("intents")
        raw_non_cross_intents = get("non_cross_session_intents")
        raw_receipt_sender = get("receipt_sender")
        return cls(
            id=str(raw["id"]),
            run_key=str(raw["run_key"]),
            segment_key=str(raw["segment_key"]),
            first_id=str(raw["first_id"]),
            span_start_id=str(raw["span_start_id"]),
            span_end_id=str(raw["span_end_id"]),
            first_seq=int(first_seq) if first_seq is not None else None,
            last_seq=int(last_seq) if last_seq is not None else None,
            first_ts=float(raw["first_ts"]),
            last_ts=float(raw["last_ts"]),
            row_count=int(raw["row_count"]),
            paintable_count=int(raw["paintable_count"]),
            saw_work=bool(raw["saw_work"]),
            is_step=bool(raw["is_step"]),
            closes_quietly=bool(get("closes_quietly", False)),
            quiet_close_id=str(quiet_close_id) if quiet_close_id is not None else None,
            after_answer=bool(get("after_answer", False)),
            completed=bool(get("completed", False)),
            has_narration_rows=bool(get("has_narration_rows", False)),
            all_cross_session=bool(get("all_cross_session", False)),
            label_kind=(
                dict(lk)
                if (lk is not None and (type(lk) is dict or isinstance(lk, Mapping)))
                else None
            ),
            action_count=int(raw["action_count"]),
            failed_count=int(raw["failed_count"]),
            worked_seconds=float(worked_seconds) if worked_seconds is not None else None,
            partial=bool(get("partial", False)),
            complete=bool(get("complete", True)),
            cross_session_action_count=int(get("cross_session_action_count", 0)),
            cross_session_worked_seconds=float(cross_worked) if cross_worked is not None else None,
            action_buckets=(
                tuple(
                    [
                        ActionBucket(
                            name=str(b.get("name") or ""),
                            op=(
                                str(b_op)
                                if isinstance((b_op := b.get("op")), str) and b_op
                                else None
                            ),
                            count=int(b.get("count") or 0),
                        )
                        for b in raw_buckets
                        if type(b) is dict or isinstance(b, Mapping)
                    ]
                )
                if raw_buckets
                else ()
            ),
            group=(
                dict(grp)
                if (grp is not None and (type(grp) is dict or isinstance(grp, Mapping)))
                else None
            ),
            internal=(
                dict(intr)
                if (intr is not None and (type(intr) is dict or isinstance(intr, Mapping)))
                else None
            ),
            media_seqs=tuple(map(int, raw_media)) if raw_media else (),
            media_count=int(get("media_count", 0)),
            stamp_ts=float(stamp_ts) if stamp_ts is not None else None,
            carries_turn_head=bool(get("carries_turn_head", False)),
            has_cross_session=bool(get("has_cross_session", False)),
            has_internal_origin=bool(get("has_internal_origin", False)),
            exits_receipt_context=bool(get("exits_receipt_context", False)),
            intents=(
                _dedupe_normalized_intents(raw_intents)
                if raw_intents and isinstance(raw_intents, list)
                else ()
            ),
            non_cross_session_intents=(
                (_dedupe_normalized_intents(raw_non_cross_intents) if raw_non_cross_intents else ())
                if isinstance(raw_non_cross_intents, list)
                else None
            ),
            receipt_sender=(
                sender_field(raw_receipt_sender) or None
                if isinstance(raw_receipt_sender, str)
                else None
            ),
            invocation_start=bool(get("invocation_start", False)),
        )


@dataclass(frozen=True, slots=True)
class CondensedRunSummary:
    """Compact summary of one turn run stored in `index_read_model.condensed_runs`."""

    run_key: str
    first_seq: int
    last_seq: int
    first_id: str
    last_id: str
    opening_user_id: str
    closing_answer_id: str | None
    quiet_close_id: str | None
    settled: bool
    complete: bool
    has_narration_rows: bool
    visible_seqs_by_turn: tuple[int, ...]
    narration_seqs: tuple[int, ...]
    cross_session_visible_seqs: tuple[int, ...]
    segments_by_turn: tuple[CondensedSegmentSummary, ...]
    segments_by_response: tuple[CondensedSegmentSummary, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_key": self.run_key,
            "first_seq": self.first_seq,
            "last_seq": self.last_seq,
            "first_id": self.first_id,
            "last_id": self.last_id,
            "opening_user_id": self.opening_user_id,
            "closing_answer_id": self.closing_answer_id,
            "quiet_close_id": self.quiet_close_id,
            "settled": self.settled,
            "complete": self.complete,
            "has_narration_rows": self.has_narration_rows,
            "visible_seqs_by_turn": list(self.visible_seqs_by_turn),
            "narration_seqs": list(self.narration_seqs),
            "cross_session_visible_seqs": list(self.cross_session_visible_seqs),
            "segments_by_turn": [s.to_dict() for s in self.segments_by_turn],
            "segments_by_response": (
                [s.to_dict() for s in self.segments_by_response]
                if self.segments_by_response is not None
                else None
            ),
        }

    def to_payload(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_payload(cls, raw: Any) -> CondensedRunSummary | None:
        if type(raw) is not dict and not isinstance(raw, Mapping):
            return None
        try:
            return cls.from_dict(raw)
        except (KeyError, TypeError, ValueError):
            return None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CondensedRunSummary:
        get = raw.get
        closing_answer_id = get("closing_answer_id")
        quiet_close_id = get("quiet_close_id")
        raw_vis = get("visible_seqs_by_turn")
        raw_narr = get("narration_seqs")
        raw_cross = get("cross_session_visible_seqs")
        raw_turn = get("segments_by_turn")
        raw_resp = get("segments_by_response")
        seg_from_dict = CondensedSegmentSummary.from_dict
        return cls(
            run_key=str(raw["run_key"]),
            first_seq=int(raw["first_seq"]),
            last_seq=int(raw["last_seq"]),
            first_id=str(raw["first_id"]),
            last_id=str(raw["last_id"]),
            opening_user_id=str(get("opening_user_id") or ""),
            closing_answer_id=str(closing_answer_id) if closing_answer_id is not None else None,
            quiet_close_id=str(quiet_close_id) if quiet_close_id is not None else None,
            settled=bool(get("settled", True)),
            complete=bool(get("complete", True)),
            has_narration_rows=bool(get("has_narration_rows", False)),
            visible_seqs_by_turn=tuple(map(int, raw_vis)) if raw_vis else (),
            narration_seqs=tuple(map(int, raw_narr)) if raw_narr else (),
            cross_session_visible_seqs=tuple(map(int, raw_cross)) if raw_cross else (),
            segments_by_turn=(
                tuple(
                    [
                        seg_from_dict(s)
                        for s in raw_turn
                        if type(s) is dict or isinstance(s, Mapping)
                    ]
                )
                if raw_turn
                else ()
            ),
            segments_by_response=(
                tuple(
                    [
                        seg_from_dict(s)
                        for s in raw_resp
                        if type(s) is dict or isinstance(s, Mapping)
                    ]
                )
                if isinstance(raw_resp, list)
                else None
            ),
        )


# ---------------------------------------------------------------------------
# Retained-memory weight of one parsed run (process caches)
# ---------------------------------------------------------------------------
#
# The in-process caches that hold parsed condensed runs — the transcript
# index's ``condensed_runs``, ``index_read_model._CONDENSED_RUN_CACHE`` and
# ``condensed_reader._HIDE_CROSS_REPROJECT_CACHE`` — bound memory by a byte
# figure, so that figure has to follow the real Python object graph: it is the
# object count (a summary, its bucket tuple, each ActionBucket, its strings)
# that drives GC pause cost, not the serialized payload size. Before this
# existed, a run of ~3k segments weighed 512 "units" or its compressed JSON
# length (~300 KiB) while retaining ~6.5 MB of objects on the heap.
#
# Calibrated against a deep ``sys.getsizeof`` walk of a real 80 MB session
# (13,777 messages, 16 runs, 3,116 collapsed segments, 6,857 action buckets,
# 6.47 MB retained over 16 runs): the per-segment fit summed to 6.32 MB of
# 6.32 MB actual, median per-segment error 2.5%. Count-based instead of a
# graph walk because a session materialises thousands of segments on the open
# path: walking the graph cost 10-40 ms per store, this loops each segment's
# counts once (0.3 ms for 3.1k segments). Constants round UP at the margins —
# a cache budget must bound memory, never under-count it.
_CONDENSED_RUN_BASE_BYTES = 512
#: Per seq int in visible_seqs_by_turn / narration_seqs / cross_session_visible_seqs.
_CONDENSED_SEQ_BYTES = 36
#: One CondensedSegmentSummary: its slots object plus the strings/tuples every
#: segment carries (measured ~950 B before its buckets and intents).
_CONDENSED_SEGMENT_BASE_BYTES = 1024
#: One ActionBucket (56 B slots object + its own name/op strings + tuple slot).
_CONDENSED_SEGMENT_BUCKET_BYTES = 208
#: One normalized intent string + its tuple slot.
_CONDENSED_SEGMENT_INTENT_BYTES = 112
#: Per media seq int (journal seq inside the span).
_CONDENSED_SEGMENT_MEDIA_SEQ_BYTES = 8
#: Optional wire-shaped dicts a segment may carry. A quiet ``group`` dict has a
#: fixed shell plus one ``{label, count}`` dict per sender (a 60-sender group
#: weighed 24.7 KB against 10.1 KB flat-charged).
_CONDENSED_SEGMENT_GROUP_BYTES = 896
_CONDENSED_SEGMENT_GROUP_SENDER_BYTES = 256
_CONDENSED_SEGMENT_INTERNAL_BYTES = 288
_CONDENSED_SEGMENT_LABEL_KIND_BYTES = 224


def condensed_run_bytes(summary: CondensedRunSummary) -> int:
    """Approximate retained bytes of one parsed :class:`CondensedRunSummary`.

    Deliberately count-based (see the calibration note above): a generous
    over-estimate at the margins is the safe direction for a cache budget.
    """
    total = _CONDENSED_RUN_BASE_BYTES + _CONDENSED_SEQ_BYTES * (
        len(summary.visible_seqs_by_turn)
        + len(summary.narration_seqs)
        + len(summary.cross_session_visible_seqs)
    )
    for segments in (summary.segments_by_turn, summary.segments_by_response):
        if not segments:
            continue
        for seg in segments:
            total += (
                _CONDENSED_SEGMENT_BASE_BYTES
                + _CONDENSED_SEGMENT_BUCKET_BYTES * len(seg.action_buckets)
                + _CONDENSED_SEGMENT_INTENT_BYTES * len(seg.intents)
                + _CONDENSED_SEGMENT_INTENT_BYTES * len(seg.non_cross_session_intents or ())
                + _CONDENSED_SEGMENT_MEDIA_SEQ_BYTES * len(seg.media_seqs)
            )
            if seg.group is not None:
                total += _CONDENSED_SEGMENT_GROUP_BYTES
                senders = seg.group.get("senders")
                if isinstance(senders, (list, tuple)):
                    total += _CONDENSED_SEGMENT_GROUP_SENDER_BYTES * len(senders)
            if seg.internal is not None:
                total += _CONDENSED_SEGMENT_INTERNAL_BYTES
            if seg.label_kind is not None:
                total += _CONDENSED_SEGMENT_LABEL_KIND_BYTES
    return total


@dataclass(frozen=True, slots=True)
class RawRunRow:
    """One raw journal row belonging to a run, paired with its projected CondenseRecord."""

    seq: int
    entry_id: str
    ts_s: float
    record: CondenseRecord | None  # None for dropped/silent rows
    # Tool call ids declared on an assistant row (for preserving argsByCall on expand/visible tools)
    declared_call_ids: tuple[str, ...] = ()


def _segment_starts_invocation(seg: SegmentPlan) -> bool:
    """Whether ``seg`` begins a distinct non-user invocation for wire ``invocation_start``.

    Returns ``True`` when the segment was split as a newer invocation tail or
    carries ``invocation_start`` on its opening trigger/work row (skipping any
    leading non-substantive notice such as ``session_mcp_unavailable`` or a
    stepped-back wake/peer/job trigger before the stamped work row), while
    staying ``False`` on ordinary user turns so the wire field remains sparse.
    """
    if seg.is_split_tail:
        return True
    for row in seg.rows:
        rec = row.record
        if rec.invocation_start:
            return True
        if not _has_substantive_content((rec,), 0, 0):
            continue
        if _is_quiet_group_trigger(rec) or is_internal_episode_origin(rec):
            continue
        break
    return False


def _project_segments(
    *,
    run_plan: RunCollapsePlan,
    all_rows: Sequence[Row],
    raw_rows: Sequence[RawRunRow],
    raw_by_seq: Mapping[int, RawRunRow],
    call_owner_seq: Mapping[str, int],
    heads: set[str],
    complete: bool,
) -> tuple[list[int], list[CondensedSegmentSummary]]:
    """Build visible seqs and collapsed segment summaries for both display modes."""
    hidden_row_ids: set[str] = set()
    for seg in run_plan.segments:
        if seg.collapsed:
            hidden_row_ids.update(seg.segment_ids)

    visible_seqs: set[int] = set()
    for row in all_rows:
        if row.record.id not in hidden_row_ids:
            if row.record.seq is not None:
                visible_seqs.add(row.record.seq)
                # Preserve owning empty tool-call-only assistant row for any VISIBLE tool row
                # so the client's `argsByCall` stays populated for pinned tools (e.g. music/ask).
                if row.record.kind == "tool" and row.record.tool_call_id:
                    owner = call_owner_seq.get(row.record.tool_call_id)
                    if owner is not None:
                        visible_seqs.add(owner)

    # Also include any non-record raw rows? No: silent bookkeeping rows stay omitted.
    # Build mapping from painting row index in run_rows -> raw seq so we can compute
    # each collapsed segment's inclusive raw [span_start_id..span_end_id] including
    # leading empty tool-call-only assistant rows.
    run_rows = all_rows[run_plan.run.opening_index : run_plan.run.end_index + 1]
    raw_seqs_ordered = [r.seq for r in raw_rows]

    segments_out: list[CondensedSegmentSummary] = []
    for seg in run_plan.segments:
        if not seg.collapsed:
            continue
        p_first_rec = seg.rows[0].record
        p_last_rec = seg.rows[-1].record
        p_first_seq = p_first_rec.seq
        p_last_seq = p_last_rec.seq

        # Lower bound for leading empty assistant rows belonging to this segment:
        # strictly after the immediately preceding painting row in the run (if any).
        prev_paint_seq: int | None = None
        if seg.span.from_idx > 0:
            prev_paint_seq = run_rows[seg.span.from_idx - 1].record.seq

        span_start_seq = p_first_seq
        span_start_id = p_first_rec.entry_id or p_first_rec.id
        span_end_seq = p_last_seq
        span_end_id = p_last_rec.entry_id or p_last_rec.id

        if p_first_seq is not None and p_last_seq is not None:
            # Find any empty tool-call-only assistant row between prev_paint_seq and p_first_seq
            # (or declaring a call_id belonging to a tool inside this segment).
            seg_call_ids = {
                r.record.tool_call_id
                for r in seg.rows
                if r.record.kind == "tool" and r.record.tool_call_id
            }
            candidate_start = p_first_seq
            # Narration can split a single long run into hundreds of bars. Only
            # the gap after the preceding painted row can contain a leading
            # owner; walking from the start for every bar is quadratic.
            gap_start = (
                bisect_right(raw_seqs_ordered, prev_paint_seq) if prev_paint_seq is not None else 0
            )
            for pos in range(gap_start, bisect_left(raw_seqs_ordered, p_first_seq)):
                raw = raw_rows[pos]
                if (
                    raw.record is not None
                    and raw.record.kind == "assistant"
                    and not paints_something(raw.record)
                    and raw.record.calls_tools
                    # Skip owners already emitted verbatim in `visible_seqs` (e.g. a
                    # mixed parallel batch `assistant(tool_calls=[read, ask])` where the
                    # pinned `ask` keeps the assistant row visible for `argsByCall`) so
                    # the assistant row never overlaps `entries` and `collapsed_segments`.
                    and raw.seq not in visible_seqs
                ):
                    if not seg_call_ids or any(
                        cid in seg_call_ids for cid in raw.declared_call_ids
                    ):
                        candidate_start = min(candidate_start, raw.seq)
            span_start_seq = candidate_start
            start_raw = raw_by_seq.get(span_start_seq)
            if start_raw is not None:
                span_start_id = start_raw.entry_id
            end_raw = raw_by_seq.get(p_last_seq)
            if end_raw is not None:
                span_end_id = end_raw.entry_id
            # Count positions, not ordinal distance: bookkeeping rows can leave
            # holes in the chronological raw input to both index and reader.
            row_count = bisect_right(raw_seqs_ordered, p_last_seq) - bisect_left(
                raw_seqs_ordered, span_start_seq
            )
        else:
            row_count = len(seg.rows)

        saw_work = any(r.record.kind in ("tool", "assistant") for r in seg.rows)
        is_step = any(r.record.kind == "tool" for r in seg.rows)
        quiet_close_id: str | None = None
        for r in seg.rows:
            if is_quiet_turn_close(r.record):
                quiet_close_id = r.record.id
        closes_quietly = quiet_close_id is not None

        # Cross-session facts for hide_cross_session filtering.
        # Exclude non-painting quiet-close ``no_reply`` rows so a pure
        # cross-session quiet turn (``peer_message -> send -> no_reply``) sets
        # ``all_cross_session=True`` matching ``visibleRecords(records, true)``.
        non_quiet_rows = [r for r in seg.rows if not is_quiet_turn_close(r.record)]
        all_cross = bool(non_quiet_rows) and all(
            is_cross_session_record(r.record) for r in non_quiet_rows
        )
        has_cross = any(is_cross_session_record(r.record) for r in seg.rows)
        cross_actions = 0
        cross_worked_raw: float | None = None
        for r in seg.rows:
            if r.record.kind == "tool" and r.record.tool_name == CROSS_SESSION_TOOL_NAME:
                cross_actions += 1
                if r.record.duration_s is not None:
                    cross_worked_raw = (cross_worked_raw or 0.0) + r.record.duration_s
        cross_worked = (
            cross_worked_raw if (cross_worked_raw is not None and cross_worked_raw > 0) else None
        )

        # Store UNCLAMPED raw segment worked seconds (positive float or None) so
        # multi-segment runs (e.g. 0.4s + 2.7s in ``by-response`` or split by a
        # pinned row) preserve exact run-level totals while each individual bar
        # applies the >= 1s display threshold locally (B5).
        seg_work_rows = [
            r for r in seg.rows if not (r.record.kind == "tool" and is_quiet_turn_call(r.record))
        ]
        raw_worked = worked_seconds(seg_work_rows)
        seg_worked_seconds = raw_worked if (raw_worked is not None and raw_worked > 0) else None

        # Media attachment tracking for FoldMedia strip (pictures only on tools & incoming receipts)
        media_seqs: list[int] = []
        media_count = 0
        for r in seg.rows:
            rec = r.record
            if rec.kind != "tool" and not (
                rec.kind == "custom" and receipt_family_of(rec) == "incoming"
            ):
                continue
            pics = [m for m in rec.media_refs if m.is_picture and m.attachment]
            if pics:
                media_count += len(pics)
                if rec.seq is not None:
                    media_seqs.append(rec.seq)
            elif rec.has_media and not rec.media_refs and rec.seq is not None:
                # Lightweight indexed path where full MediaRef list wasn't kept in RAM
                media_seqs.append(rec.seq)
                media_count += 1

        seg_complete = complete and not any(r.record.body_dropped for r in seg.rows)
        carries_head = any(r.record.id in heads for r in seg.rows)

        # Track whether this segment carried an internal-episode origin and
        # whether it exits in ``receipt_context`` (exact ``internal_episode_pins``
        # state machine) so the UI can preserve boundary/artifact pinning on
        # rows following the placeholder even when ``internal`` is ``None``.
        has_internal_origin = False
        exits_receipt_context = False
        for r in seg.rows:
            rec = r.record
            if is_internal_episode_origin(rec):
                has_internal_origin = True
                exits_receipt_context = True
            if exits_receipt_context and internal_episode_boundary(rec):
                exits_receipt_context = False
            if rec.kind == "user":
                exits_receipt_context = False

        # The planner already normalized the non-quiet tools in exactly these
        # rows. Only a filtered view needs a separate intent list.
        non_cross_intents = (
            collect_segment_intents(seg.rows, exclude_cross_session=True)
            if cross_actions > 0
            else None
        )

        seg_last_ts = (
            (seg.facts.last_ts / 1000.0)
            if seg.facts.last_ts is not None
            else (p_last_rec.ts / 1000.0)
        )
        segments_out.append(
            CondensedSegmentSummary(
                id=f"seg-span:{span_start_id}",
                run_key=run_plan.key,
                segment_key=seg.key,
                first_id=seg.first_id,
                span_start_id=span_start_id,
                span_end_id=span_end_id,
                first_seq=span_start_seq,
                last_seq=span_end_seq,
                first_ts=p_first_rec.ts / 1000.0,
                last_ts=seg_last_ts,
                row_count=row_count,
                paintable_count=len(seg.rows),
                saw_work=saw_work,
                is_step=is_step,
                closes_quietly=closes_quietly,
                quiet_close_id=quiet_close_id,
                after_answer=seg.after_answer,
                completed=seg.completed,
                has_narration_rows=False,
                all_cross_session=all_cross,
                label_kind=dict(seg.label_kind) if seg.label_kind is not None else None,
                action_count=seg.facts.actions,
                failed_count=seg.facts.failed,
                worked_seconds=seg_worked_seconds,
                partial=seg.facts.partial or not seg_complete,
                complete=seg_complete,
                cross_session_action_count=cross_actions,
                cross_session_worked_seconds=cross_worked,
                action_buckets=seg.facts.action_buckets,
                group=(
                    seg.facts.group.to_wire_dict(ts_in_seconds=True)
                    if seg.facts.group is not None
                    else None
                ),
                internal=(
                    seg.internal.to_wire_dict(ts_in_seconds=True)
                    if seg.internal is not None
                    else None
                ),
                media_seqs=tuple(media_seqs),
                media_count=media_count,
                stamp_ts=(seg.stamp_ts / 1000.0) if seg.stamp_ts is not None else None,
                carries_turn_head=carries_head,
                has_cross_session=has_cross,
                has_internal_origin=has_internal_origin,
                exits_receipt_context=exits_receipt_context,
                intents=seg.facts.intents,
                non_cross_session_intents=non_cross_intents,
                receipt_sender=seg.facts.receipt_sender,
                invocation_start=_segment_starts_invocation(seg),
            )
        )

    return sorted(visible_seqs), segments_out


#: Maximum rows in a single unclosed run before ``project_run`` leaves it
#: uncollapsed (verbatim ``visible_seqs_by_turn``, ``settled=False``,
#: ``complete=False``). Ordinary turns hold tens to a few hundred rows; a
#: markerless or endlessly steered mega-run (e.g. 191k rows with no closing
#: assistant/terminal marker) otherwise forces ``collapse_plan`` to execute
#: millions of Python calls twice on every incremental append.
MAX_CONDENSED_SINGLE_RUN_ROWS = 16_384


def extend_uncollapsed_mega_run(
    previous: CondensedRunSummary,
    new_rows: Sequence[RawRunRow],
    *,
    run_key_override: str | None = None,
) -> CondensedRunSummary:
    """O(len(new_rows)) append-only extension of a mega-run summary.

    Produces the exact same :class:`CondensedRunSummary` as calling
    :func:`project_run` over the full concatenated ``raw_rows`` when
    ``len(raw_rows) > MAX_CONDENSED_SINGLE_RUN_ROWS``.
    """
    if not new_rows:
        return previous
    add_vis: list[int] = []
    add_cross: list[int] = []
    closing_answer_id = previous.closing_answer_id
    quiet_close_id = previous.quiet_close_id
    for raw in new_rows:
        rec = raw.record
        if rec is None:
            continue
        add_vis.append(raw.seq)
        if is_cross_session_record(rec):
            add_cross.append(raw.seq)
        if rec.kind == "assistant" and not rec.streaming and not rec.calls_tools and rec.text:
            closing_answer_id = rec.id
        if is_quiet_turn_close(rec):
            quiet_close_id = rec.id
    last_raw = new_rows[-1]
    return CondensedRunSummary(
        run_key=run_key_override or last_raw.entry_id,
        first_seq=previous.first_seq,
        last_seq=last_raw.seq,
        first_id=previous.first_id,
        last_id=last_raw.entry_id,
        opening_user_id=previous.opening_user_id,
        closing_answer_id=closing_answer_id,
        quiet_close_id=quiet_close_id,
        settled=False,
        complete=False,
        has_narration_rows=False,
        visible_seqs_by_turn=(
            previous.visible_seqs_by_turn + tuple(add_vis)
            if add_vis
            else previous.visible_seqs_by_turn
        ),
        narration_seqs=(),
        cross_session_visible_seqs=(
            previous.cross_session_visible_seqs + tuple(add_cross)
            if add_cross
            else previous.cross_session_visible_seqs
        ),
        segments_by_turn=(),
        segments_by_response=None,
    )


def project_run(
    raw_rows: Sequence[RawRunRow],
    *,
    settled: bool = True,
    is_tail_run: bool = False,
    older_rows_exist: bool = False,
    complete: bool = True,
    run_key_override: str | None = None,
) -> CondensedRunSummary | None:
    """Project ONE run's raw rows into a compact :class:`CondensedRunSummary`.

    When ``settled`` is False (an active / unsettled tail run), no segments are
    collapsed and every paintable row (plus owning empty tool-call-only
    assistant rows) stays in ``visible_seqs_by_turn`` so the active tail is
    served verbatim.
    """
    if not raw_rows:
        return None
    if len(raw_rows) > MAX_CONDENSED_SINGLE_RUN_ROWS:
        vis_list: list[int] = []
        cross_list: list[int] = []
        opening_uid = ""
        closing_answer_id: str | None = None
        quiet_close_id: str | None = None
        first_rec_seen = False
        for raw in raw_rows:
            rec = raw.record
            if rec is None:
                continue
            if not first_rec_seen:
                first_rec_seen = True
                if rec.kind == "user":
                    opening_uid = rec.id
            vis_list.append(raw.seq)
            if is_cross_session_record(rec):
                cross_list.append(raw.seq)
            if rec.kind == "assistant" and not rec.streaming and not rec.calls_tools and rec.text:
                closing_answer_id = rec.id
            if is_quiet_turn_close(rec):
                quiet_close_id = rec.id
        if not first_rec_seen:
            return None
        first_raw = raw_rows[0]
        last_raw = raw_rows[-1]
        return CondensedRunSummary(
            run_key=run_key_override or last_raw.entry_id,
            first_seq=first_raw.seq,
            last_seq=last_raw.seq,
            first_id=first_raw.entry_id,
            last_id=last_raw.entry_id,
            opening_user_id=opening_uid,
            closing_answer_id=closing_answer_id,
            quiet_close_id=quiet_close_id,
            settled=False,
            complete=False,
            has_narration_rows=False,
            visible_seqs_by_turn=tuple(vis_list),
            narration_seqs=(),
            cross_session_visible_seqs=tuple(cross_list),
            segments_by_turn=(),
            segments_by_response=None,
        )
    records = [r.record for r in raw_rows if r.record is not None]
    if not records:
        return None

    rows = build_rows(records)
    first_raw = raw_rows[0]
    last_raw = raw_rows[-1]
    if not rows:
        # Run held only unpaintable rows (e.g. empty assistant tool_calls without results yet)
        vis = [r.seq for r in raw_rows if r.record is not None]
        return CondensedRunSummary(
            run_key=run_key_override or last_raw.entry_id,
            first_seq=first_raw.seq,
            last_seq=last_raw.seq,
            first_id=first_raw.entry_id,
            last_id=last_raw.entry_id,
            opening_user_id="",
            closing_answer_id=None,
            quiet_close_id=None,
            settled=settled,
            complete=complete,
            has_narration_rows=False,
            visible_seqs_by_turn=tuple(vis),
            narration_seqs=(),
            cross_session_visible_seqs=(),
            segments_by_turn=(),
            segments_by_response=None,
        )

    if not settled:
        vis_seqs: set[int] = set()
        cross_vis: list[int] = []
        for raw in raw_rows:
            if raw.record is not None:
                vis_seqs.add(raw.seq)
                if is_cross_session_record(raw.record):
                    cross_vis.append(raw.seq)
        # An active run is served verbatim. runs_of already elects the answer
        # on the same painted rows as partition_run; planning all the bars just
        # to discard them repeats the costliest work on a long active tail.
        tail = runs_of(rows)[-1]
        opening_uid = rows[tail.opening_index].record.id if tail.opens_with_user_row else ""
        return CondensedRunSummary(
            run_key=run_key_override or tail.key,
            first_seq=first_raw.seq,
            last_seq=last_raw.seq,
            first_id=first_raw.entry_id,
            last_id=last_raw.entry_id,
            opening_user_id=opening_uid,
            closing_answer_id=tail.closing_answer_id,
            quiet_close_id=tail.quiet_close_id,
            settled=False,
            complete=complete,
            has_narration_rows=False,
            visible_seqs_by_turn=tuple(sorted(vis_seqs)),
            narration_seqs=(),
            cross_session_visible_seqs=tuple(cross_vis),
            segments_by_turn=(),
            segments_by_response=None,
        )

    # Since #4719, partition_run pins every paintable assistant row in BOTH
    # modes. There are no response-only narration rows. Planning twice used to
    # repeat the same work for every settled run on both cold pages and full
    # index scans. Keep the existing compact encoding (no response override);
    # readers still honor distinct segments in already persisted summaries.
    plan_turn = collapse_plan(rows, live=False, mode="by-turn", older_rows_exist=older_rows_exist)
    # Reuse the plan's painted run boundaries rather than walking turns and
    # electing the same answers again to locate the first rendered agent rows.
    heads = _agent_turn_heads(rows, (rp.run for rp in plan_turn.runs))
    raw_by_seq = {r.seq: r for r in raw_rows}
    call_owner_seq: dict[str, int] = {}
    for raw in raw_rows:
        for cid in raw.declared_call_ids:
            call_owner_seq[cid] = raw.seq

    vis_turn_all: set[int] = set()
    segs_turn_all: list[CondensedSegmentSummary] = []
    for rp in plan_turn.runs:
        v_seqs, s_list = _project_segments(
            run_plan=rp,
            all_rows=rows,
            raw_rows=raw_rows,
            raw_by_seq=raw_by_seq,
            call_owner_seq=call_owner_seq,
            heads=heads,
            complete=complete,
        )
        vis_turn_all.update(v_seqs)
        segs_turn_all.extend(s_list)

    # Track visible cross-session seqs so hide_cross_session=1 can omit them in O(1)
    cross_vis_seqs = sorted(
        row.record.seq
        for row in rows
        if row.record.seq is not None
        and row.record.seq in vis_turn_all
        and is_cross_session_record(row.record)
    )

    primary_run = plan_turn.runs[-1]
    opening_uid = (
        rows[plan_turn.runs[0].run.opening_index].record.id
        if plan_turn.runs[0].run.opens_with_user_row
        else ""
    )
    # Note: for non-tail runs, `appendable` is False in full transcript context,
    # whereas running `collapse_plan` on one isolated run sees `run.end_index == len(rows) - 1`.
    # When `not is_tail_run`, normalize any tail segment key from `qg:` back to `seg:` unless
    # `after_answer` is False and there's no following row? Wait — in `turn-collapse-model.ts`:
    #   const appendable = span.to === runRows.length - 1 && run.endIndex === rows.length - 1;
    # For a non-tail run, `run.endIndex < rows.length - 1`, so `appendable` is ALWAYS False!
    # Therefore if `not is_tail_run`, fix `segment_key` and `group.open` for any trailing segment!
    if not is_tail_run:
        segs_turn_all = _finalize_non_tail_segments(segs_turn_all, rows, plan_turn.runs)

    return CondensedRunSummary(
        run_key=run_key_override or primary_run.key,
        first_seq=first_raw.seq,
        last_seq=last_raw.seq,
        first_id=first_raw.entry_id,
        last_id=last_raw.entry_id,
        opening_user_id=opening_uid,
        closing_answer_id=primary_run.answer_id,
        quiet_close_id=primary_run.run.quiet_close_id,
        settled=True,
        complete=complete,
        has_narration_rows=False,
        visible_seqs_by_turn=tuple(sorted(vis_turn_all)),
        narration_seqs=(),
        cross_session_visible_seqs=tuple(cross_vis_seqs),
        segments_by_turn=tuple(segs_turn_all),
        segments_by_response=None,
    )


def _finalize_non_tail_segments(
    segments: list[CondensedSegmentSummary],
    all_rows: Sequence[Row],
    run_plans: Sequence[RunCollapsePlan],
) -> list[CondensedSegmentSummary]:
    """Ensure non-tail runs match full-transcript `appendable=False` & `group.open=False`."""
    if not segments:
        return segments
    # Map segment first_id -> SegmentPlan for exact key derivation
    seg_by_first: dict[str, tuple[RunCollapsePlan, SegmentPlan]] = {}
    for rp in run_plans:
        for sp in rp.segments:
            if sp.collapsed:
                seg_by_first[sp.first_id] = (rp, sp)

    out: list[CondensedSegmentSummary] = []
    for seg in segments:
        grp = seg.group
        if grp is not None and grp.get("open"):
            grp = {**grp, "open": False}
        new_key = seg.segment_key
        if new_key.startswith("qg:"):
            hit = seg_by_first.get(seg.first_id)
            if hit is not None:
                rp, sp = hit
                run_rows = all_rows[rp.run.opening_index : rp.run.end_index + 1]
                if sp.after_answer:
                    new_key = f"seg:{sp.rows[0].record.id}"
                else:
                    anchor_row = (
                        run_rows[sp.span.to_idx + 1]
                        if sp.span.to_idx + 1 < len(run_rows)
                        else sp.rows[-1]
                    )
                    new_key = f"seg:{anchor_row.record.id}"
        if new_key != seg.segment_key or grp is not seg.group:
            out.append(replace(seg, segment_key=new_key, group=grp))
        else:
            out.append(seg)
    return out
