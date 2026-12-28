"""The agent loop — a provider-agnostic engine with native tool calling.

Provider-agnostic engine with native tool calling (the ``runLoopBody`` core).
The loop knows NOTHING about sessions, persistence, or UI: everything host-side
arrives through :class:`~local_operator.harness.types.LoopConfig` callbacks,
and the only boundary outward is the :class:`AgentEvent` stream.

Structure is two nested while loops:

- **Outer** — re-enters when steering/asides/follow-ups arrive at the yield
  boundary (after the model has stopped asking for tools).
- **Inner** — runs while the last response carried tool calls or pending
  messages remain; drains pending messages, calls the model, executes tools.

Guards: tool errors go back to the model as ``is_error`` results (never
raise into the loop); dangling tool calls on error/abort/length get synthetic
placeholder results so tool_use/tool_result pairing stays legal.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import inspect
import io
import json
import logging
import math
import os
import posixpath
import re
import shlex
import struct
import sys
import time
import tokenize
import unicodedata
import uuid
from collections import Counter, deque
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, TypedDict, TypeGuard, TypeVar, cast

if TYPE_CHECKING:
    from local_operator.guardrails.removals import Observation

from pydantic import SecretStr, TypeAdapter, ValidationError

from local_operator.ansi import sanitize_prompt_line
from local_operator.harness import chrome_prompts as _chrome_prompts
from local_operator.harness.approval import ApprovalUnavailableError, ask_approval
from local_operator.harness.bridge_egress import (
    escalate_for_bridge_taint,
    latched_card_summary,
    stamp_details,
)
from local_operator.harness.degeneration import (
    DegenerationTrip,
    StreamDegenerationGuard,
)
from local_operator.harness.guard_area import (
    READING_TOOLS,
    exempt_from_escalation,
    resolves_to_exempt_source,
)
from local_operator.harness.intent import (
    CURRENT_INPUT_EPOCH,
    CURRENT_TOOL_INTENT,
    INTENT_FIELD,
    INTENT_SCAN_LIMIT,
    InputEpoch,
    ToolNarration,
    intent_is_injected,
    sanitize_intent,
    scan_streaming_intent,
    synthesize_wait_intent,
)
from local_operator.harness.provider_empty import is_provider_empty
from local_operator.harness.redaction import PUBLIC_COPY_TOOLS, tool_source
from local_operator.harness.replay_bound import (
    MEMORY_RECOVERY_KEY,
    bound_replay_payloads,
)
from local_operator.harness.request_admission import RequestAdmissionRefused
from local_operator.harness.tool_names import (
    near_miss_tool,
    normalise_replay_tool_names,
)
from local_operator.harness.types import (
    FAULT_ABORTED,
    FAULT_INVALID_ARGUMENTS,
    FAULT_KEY,
    FAULT_SKIPPED,
    ONE_TURN_SECRET_RECEIPT,
    OUTPUT_LIMIT_ARGUMENTS,
    OUTPUT_LIMIT_KEY,
    OUTPUT_LIMIT_TURN,
    QUIET_TURN_KEY,
    AbortSignal,
    AgentEndEvent,
    AgentEvent,
    AgentMessage,
    AgentStartEvent,
    AgentTool,
    AgentToolUpdate,
    ApprovalDescribeFn,
    Aside,
    AttachmentContent,
    AudioContent,
    CapturedFrame,
    ChatRequest,
    ConsumerCut,
    Content,
    CustomMessage,
    DocumentContent,
    FinalResponseCheck,
    FinalResponseGate,
    ImageContent,
    InvalidToolArgumentsError,
    LoopConfig,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ModelChangeEvent,
    ModelSpec,
    NoticeEvent,
    OneTurnSecretScopeError,
    OutputValidationEvent,
    ProviderFailure,
    ProviderTurnStartEvent,
    ReasoningDeltaEvent,
    RenderedStreamError,
    StaleAside,
    StreamAttemptReceipt,
    StreamEndEvent,
    StreamEvent,
    StreamModelEvent,
    StreamProseEndEvent,
    StreamReasoningDelta,
    StreamStartEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolCall,
    ToolCallComposeEvent,
    ToolContext,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    ToolResult,
    TurnEndEvent,
    TurnStartEvent,
    Usage,
    invoke_tool_gate,
    is_agent_forwarding_call,
    one_turn_container_has_secret,
    one_turn_public_text,
    one_turn_secret_value_is_present,
    stamp_cache_diagnosis,
)
from local_operator.i18n.keys import tui_notices as _nt
from local_operator.i18n.messages import Msg
from local_operator.incidents import (
    CONTINUATION_LIMIT_CAUSE,
    OUTPUT_LIMIT_CAUSE,
    REASONING_ECHO_MARKERS,
)
from local_operator.model.effort import real_rungs
from local_operator.redaction_shapes import credential_forms, redaction_scope
from local_operator.tools import diff_archive
from local_operator.tools.diff_archive import DIFF_FULL_KEY
from local_operator.tools.diff_limits import DIFF_WITHHELD_TEXT

#: How often a still-composing tool call re-announces its size. Fast enough that
#: the byte counter visibly moves (so the row reads as progress rather than as a
#: frozen label), slow enough that a token-by-token argument stream cannot flood
#: the UI thread with repaints.
COMPOSE_NOTICE_INTERVAL_S = 0.2

logger = logging.getLogger(__name__)

_ONE_TURN_SECRET_CAPTURE_ERROR = "One-turn secret result was refused safely."
_ONE_TURN_SECRET_FORWARD_ERROR = "Agent forwarding was refused while a one-turn secret was active."
_ONE_TURN_SECRET_SCRUB_ERROR = "One-turn secret response could not be safely published."
_ONE_TURN_SECRET_TOOL_ERROR = "Tool failed safely during a one-turn secret scope."


class _PreDispatchAborted(RequestAdmissionRefused):
    """Internal sentinel: abort landed while preparing blocks before dispatch."""


def _notice(
    message: Msg,
    *,
    kind: Literal["info", "warning", "error"] = "warning",
    headline: str = "",
) -> NoticeEvent:
    """One typed notice: catalogue text plus its additive ``code``/``params``."""
    # ``text`` stays present and English-first (RFC §2.6) so every existing
    # client keeps rendering what it rendered before; the id and parameters let
    # a locale-aware viewer re-render without parsing the sentence. Callers keep
    # passing ``kind``/``headline`` exactly as they did on the raw constructor.
    # PINNED to ``en`` (see ``i18n.messages.envelope``): a NoticeEvent is written
    # to the transcript and replayed, so its ``text`` must not depend on the
    # language the process happened to have when it was emitted. ``code`` and
    # ``params`` let a locale-aware viewer re-render.
    body = message.envelope(locale="en")
    return NoticeEvent(
        text=body["text"],
        code=body["code"],
        params=body["params"],
        kind=kind,
        headline=headline,
    )


class _SystemCacheLayout(TypedDict):
    """``ChatRequest`` marker-placement kwargs splatted at the request site.

    Typed so pyright still checks each key against ``ChatRequest``'s fields
    through the ``**`` splat (a ``dict[str, Any]`` would hide a renamed field).
    """

    system_blocks_frozen: bool
    system_stable_head_blocks: int


class _InlineUiRequestLayout(TypedDict):
    """``ChatRequest`` inline-UI kwargs splatted at the request site.

    Same reason as ``_SystemCacheLayout``: every extra call expression there
    adds flow nodes to ``_model_turn``, which sits at pyright's analysis
    ceiling. Both fields are still resolved per call inside the builder.
    """

    inline_ui_hint: str | None
    native_replay_floor: str | None


class _ToolDone:
    """Sentinel pushed through the tool-event queue when one execution
    finishes. A dedicated class rather than a bare ``object()`` so the queue's
    element type stays exact and ``isinstance`` narrows the other branch to a
    real event."""

    __slots__ = ()


class _BatchDone:
    """Sentinel pushed ONCE, after every runner task in a batch has settled.

    It is what ends the drain, and it exists because ``_ToolDone`` cannot do
    that job under cancellation: a runner cancelled before its body ran emits
    no receipt at all, so counting receipts against the number of tasks can
    wait forever. This is posted by a closer that has already awaited the
    tasks, so its arrival is proof there is nothing left to come.
    """

    __slots__ = ()


_TOOL_DONE = _ToolDone()
_BATCH_DONE = _BatchDone()

# Type adapters used to validate tool arguments against JSON-schema scalars.
_TYPE_ADAPTERS: dict[str, TypeAdapter[Any]] = {
    "string": TypeAdapter(str),
    "integer": TypeAdapter(int),
    "number": TypeAdapter(float),
    "boolean": TypeAdapter(bool),
    "array": TypeAdapter(list),
    "object": TypeAdapter(dict),
}

ABORTED_RESULT_TEXT = "aborted"
SKIPPED_RESULT_TEXT = "Tool call skipped: interrupted by steering."
# What the model is told about a call the OUTPUT LIMIT kept from running, kept
# distinct from ``ABORTED_RESULT_TEXT`` on purpose rather than for style:
# "aborted" says a turn stopped and explains nothing about the state of the call
# the model now sees replayed in its own history. Measured on a real provider, a
# model handed that bare "aborted" reported that its call "came through empty
# and was aborted", declined to retry, and the large file it was asked to write
# was never written and nothing said so (QA round 1, Q2: base wrote 110,703
# chars, the truncated branch produced ``tool_executions: []``). The remedy is
# the model's to take, so the result has to name it.
#
# HOW it is named decides whether the model takes it. The first wording
# ("cut off at the output limit ... re-emit this call with a smaller payload")
# demanded the size reduction without the authority to make it: under an
# instruction to emit the whole content and not abbreviate, the model read
# "smaller payload" as a requirement the user had forbidden it to satisfy and
# answered in prose instead of re-issuing the call -- measured on deepseek-flash
# at `high` with the same 3,000-line write cell, 1/6 runs wrote any file against
# 6/6 for the bare ``ABORTED_RESULT_TEXT``, and the single-variable
# counterfactual on that tree flipped it to base's shape 2/2 (QA #1077, Q10;
# full sample on the PR). ``TRUNCATED_RESULT_TEXT`` therefore grants the
# reduction instead of demanding it: the limit bounds ONE CALL's arguments and
# is not a licence to shorten the ANSWER, so a payload that fits is what to send
# here. It grants it without naming an instruction it cannot see (the loop is
# not shown the conversation's own standing instructions, so it must not assert
# that the user prohibited anything: review F3).
#
# TWO ARMS, TWO TEXTS, and the difference is load-bearing. The length arm
# appends its placeholder to EVERY call in the turn, and not every one of them
# was cut: a turn can dictate a call to completion and then hit the cap while
# writing prose or a second call. Telling such a call its arguments "were larger
# than the output limit allows" and would "be cut again" asserts two things that
# are false there -- and measurably so, since re-issuing those identical 43-byte
# arguments on the next turn ran and wrote the file (review F1 == QA Q1). Only
# ``TRUNCATED_RESULT_TEXT`` may carry the size claim; a call whose arguments
# arrived complete takes ``LENGTH_ENDED_CALL_RESULT_TEXT``, which says the one
# thing that is true of it (the turn ended before it ran) and still tells the
# model to re-issue it. ``_limit_cut_arguments`` below draws that line.
#
# NEITHER text claims a file was written or not written. The Q2 clause was
# "no file was written", which is vacuous for a ``read``/``bash``/``grep`` call
# and would be a false statement of consequence for any tool that writes
# nothing (review F5); "the tool was never executed" is the same guarantee and
# holds for every tool.
#
# BOTH are MODEL-FACING, and that is now their only audience. The message they
# are carried on is the tool result the transcript persists, so a resumed card
# used to paint this prose as the operator's own receipt -- imperatives
# addressed to a model, about a file, on the user's screen (review F2). The row
# takes its words from ``harness/rows.output_limit_call_receipt`` instead, keyed
# off the ``OUTPUT_LIMIT_KEY`` marker riding in ``details``; edit these strings
# freely, and edit THAT vocabulary if what an operator reads should change.
TRUNCATED_RESULT_TEXT = (
    "this call did not run: the output limit cut it off before its arguments "
    "finished arriving, so the tool was never executed. The limit is a size "
    "bound on one call's arguments, not a licence to shorten the answer — a "
    "payload that fits within it is what to send here. Re-issue the call now; "
    "the identical oversize arguments will be cut again. Reply with the call "
    "itself, not with an explanation of why it cannot be sent."
)

# The other arm of the same limit: a call whose arguments arrived COMPLETE in a
# turn the limit ended before it could run. Nothing here was cut and nothing
# here is oversize, so this text carries no size claim and asks for no
# reduction -- shrinking the payload would be a change the model has no reason
# to make. What it does carry is the fact that the call did not run and will
# not, which is the Q2 guarantee, and the instruction to re-issue it unchanged
# (the identical arguments do execute on the next turn; review F1).
LENGTH_ENDED_CALL_RESULT_TEXT = (
    "this call did not run: the turn ended at the output limit before this call "
    "was run, and a call in a turn that ends that way is not executed. Its "
    "arguments arrived complete, so there is nothing here to shrink. Re-issue "
    "this call as it is. Reply with the call itself, not with an explanation of "
    "why it cannot be sent."
)

#: Cap on the reason carried by a never-run call's terminal compose frame.
#:
#: The frame rides the live relay and the reconnect seed, and the seed measures
#: every row it retains against ``LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS``; the
#: synthetic result it is drawn from can hold an invalid-arguments dump of any
#: size. The unit is CODEPOINTS — ``len()`` on a ``str``, the clip below — and
#: it is the one bound on this wire NOT measured in terminal cells or serialized
#: bytes, so the worst case is worth stating rather than assuming: a CJK reason
#: is ~2 cells and ~3 UTF-8 bytes per code point, i.e. ~600 cells / ~800 bytes
#: at this cap. 200 code points is the first line of a diagnostic and nothing
#: more — enough for `Tool not found: <name>` or a JSON-validation complaint,
#: two orders of magnitude inside that 60 KB budget, and clipped rather than
#: dropped so the row can never say "something went wrong" where it could name
#: the thing.
NOT_RUN_REASON_MAX_CHARS = 200

# Why a tool call did not run cleanly, classified WHERE THE REASON IS KNOWN and
# carried on ``ToolResult.details["__fault"]`` to the one place that reports it
# (``park``). Deriving the class at ``park`` instead would mean text-matching
# result strings like "Invalid arguments: " — fragile, and wrong the first time
# a message is reworded. ``_synthetic_result`` already takes ``details`` for
# exactly this purpose, and ``__approval_gate_failed`` set the convention.
#
# The split that matters is whether the MODEL is at fault, because only that
# half is a measurement of the model. The first three are calls the harness
# refused to dispatch because what the model emitted was not usable; the rest
# are the user's decision, our own bug, or the world failing. Only the first
# three feed the tool-call validity figure — see ``analytics.model.MODEL_FAULTS``,
# which owns that classification for the read side.
#
# ``FAULT_KEY``, ``FAULT_INVALID_ARGUMENTS``, ``FAULT_ABORTED`` and
# ``FAULT_SKIPPED`` are declared in (and re-exported from) ``harness.types``
# rather than declared here: tool BODIES now claim both the invalid-arguments
# and the aborted class (see ``InvalidToolArgumentsError`` and the bash/eval
# abort receipts), every display surface reads the {skipped, aborted} pair to
# settle a row as ``interrupted``, and tool modules import ``harness.types``
# while this module imports them indirectly. Importing them keeps one spelling
# for the value the ledger stores.
FAULT_UNKNOWN_TOOL = "unknown_tool"  # model named a tool that does not exist
FAULT_DUPLICATE_ID = "duplicate_id"  # model emitted one call id twice
FAULT_DENIED = "denied"  # refused at the gate (a user's no, or nobody could be asked)
FAULT_GATE_FAILED = "gate_failed"  # our approval plumbing raised
FAULT_EXECUTION = "execution"  # the tool ran and failed (HTTP 500, missing file)
# Backfill for empty tool results (coerceToolResult): Anthropic rejects an
# empty ``is_error`` tool_result content with a 400, and other providers
# serialize "" — one placeholder block keeps the wire legal for every client.
EMPTY_TOOL_RESULT_TEXT = "[tool returned no output]"
#: ``ToolResult.details`` keys whose values can carry file CONTENT the caller
#: wrote, and so take the SAME mask as the result text wherever a result is
#: redacted (see ``AgentLoop._redact_details``). The file tools' rendered diff
#: is the one such field today; extended deliberately, never by sweeping every
#: string in the dict — ``details`` also carries counters and identity values
#: (``added``/``removed``/``path``/``spill`` handles) whose readers compare
#: exact values.
_CONTENT_BEARING_DETAIL_KEYS = ("diff",)


def _is_content_string(value: str) -> bool:
    """Prose, output, a URL or a ``NAME=VALUE``/``name: value`` carrier — not a
    bare identifier (see ``content_only``)."""
    return "=" in value or ":" in value or any(char.isspace() for char in value)


#: Minimum base64 payload length for skipping text-secret regex scanning on a
#: verified image block inside ``details`` (e.g. legacy/third-party MCP
#: ``server_result`` payloads). Mirrors ``_redact_content``, which already
#: excludes ``ImageContent`` from secret-shape regexes, while keeping short
#: strings and spoofed payloads under full secret scanning.
_IMAGE_DATA_REDACTION_SKIP_MIN_CHARS = 4096
#: Strict single-line base64 body bytes (NO whitespace, NO ``\r``/``\n``, NO ``=``).
_BASE64_STRICT_BODY_BYTES = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
#: Exact 12-byte PNG ``IEND`` trailer chunk (length 0 + ``IEND`` + CRC32).
_PNG_IEND_CHUNK = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"
#: Valid BMP DIB header sizes (BITMAPCOREHEADER..BITMAPV5HEADER).
_BMP_DIB_HEADER_SIZES = frozenset({12, 40, 52, 56, 108, 124})
#: Fast C-level prefilter prefixes for every shape in ``redaction_shapes.CREDENTIAL_SHAPES``
#: that can match inside pure single-line base64 (``[A-Za-z0-9+/]+={0,2}``).
_BASE64_SHAPE_PREFIXES = ("AKIA", "ASIA", "AIza", "whsec", "shpat", "shpss", "githubpat")
#: Boundary-anchored check for base64-alphabet credential shapes (AWS access key IDs,
#: Google API keys, underscore-free vendor tokens, separator-free GitHub PATs).
_BASE64_SHAPE_RE = re.compile(
    r"\b(?:A(?:KIA|SIA)[0-9A-Z]+\b"
    r"|AIza[0-9A-Za-z]{20,}\b"
    r"|(?:whsec|shpat|shpss)[A-Za-z0-9+/=]{8,}(?![A-Za-z0-9.])"
    r"|githubpat[A-Za-z0-9]{19,}\b)"
)
#: Pure base64 character set (including trailing ``=``) used to pre-filter
#: exact-value ``credential_forms`` that could possibly appear inside a verified
#: single-line base64 image string.
_BASE64_CHAR_BYTES = _BASE64_STRICT_BODY_BYTES + b"="


def _is_image_block_dict(value: Mapping[str, Any]) -> bool:
    """Return True when ``value`` is an MCP/wire image content dict."""
    if value.get("type") != "image":
        return False
    mime = str(value.get("mimeType") or value.get("mime_type") or "").strip().lower()
    return mime.startswith("image/")


def _is_magic_verified_base64_image(data: str) -> bool:
    """Return True iff ``data`` is >=4 KiB strict single-line base64 with verified image framing."""
    # Enforces ``len(data) % 4 == 0`` and strict single-line ASCII base64 (no embedded
    # ``\r``/``\n``/whitespace/mid-body ``=``) matching ``tool_bridge._block_image()``,
    # verifies BOTH header magic AND container trailer/declared byte length in O(1)
    # (PNG ``IEND`` chunk, JPEG ``EOI``, GIF trailer, WEBP RIFF size, BMP ``bfSize`` +
    # DIB header size), and fails closed if any base64-alphabet credential shape
    # (``AKIA``/``ASIA``/``AIza``/``whsec``/``shpat``/``shpss``/``githubpat``) appears
    # at a word boundary inside ``data``.
    if len(data) < _IMAGE_DATA_REDACTION_SKIP_MIN_CHARS or len(data) % 4 != 0:
        return False
    if data.endswith("=="):
        pad_len = 2
    elif data.endswith("="):
        pad_len = 1
    else:
        pad_len = 0
    # Fast O(1) prefix + tail decode so spoofed or truncated payloads reject in microseconds.
    try:
        header = base64.b64decode(data[:64], validate=True)
        tail = base64.b64decode(data[-64:], validate=True)
    except (ValueError, TypeError):
        return False
    decoded_len = (len(data) // 4) * 3 - pad_len
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        if not tail.endswith(_PNG_IEND_CHUNK):
            return False
    elif header.startswith(b"\xff\xd8\xff"):
        if not tail.endswith(b"\xff\xd9"):
            return False
    elif header.startswith((b"GIF87a", b"GIF89a")):
        if not tail.endswith(b"\x3b"):
            return False
    elif len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        if struct.unpack("<I", header[4:8])[0] + 8 != decoded_len:
            return False
    elif len(header) >= 18 and header[:2] == b"BM":
        if (
            struct.unpack("<I", header[2:6])[0] != decoded_len
            or struct.unpack("<I", header[14:18])[0] not in _BMP_DIB_HEADER_SIZES
        ):
            return False
    else:
        return False
    body = data[:-pad_len] if pad_len else data
    if not body or not body.isascii():
        return False
    # Pure-C single-pass strict charset check (~2.5 ms on 1.5 MB): forbids embedded
    # newlines, spaces, '=', '-', '_', ':' anywhere in the payload.
    if body.encode("ascii").translate(None, _BASE64_STRICT_BODY_BYTES):
        return False
    # Fail closed if any base64-alphabet credential shape appears inside the payload
    # so the full shape redactor still scrubs it.
    if any(pfx in data for pfx in _BASE64_SHAPE_PREFIXES) and _BASE64_SHAPE_RE.search(data):
        return False
    return True


def _extract_registered_redaction_values(
    redact: Callable[[str], str],
) -> tuple[str, ...] | None:
    """Extract registered exact-value secrets when ``redact`` is store-backed, else ``None``."""
    # Supports ``VariableStore.redact`` directly and ``Session._redact_tool_result_text``
    # (via ``owner._variables``). Returns ``None`` for opaque callables so callers fail
    # closed into ``redaction_scope("values")`` rather than skipping unknown secret sets.
    owner = getattr(redact, "__self__", None)
    if owner is None:
        return None
    getter = getattr(owner, "redaction_values", None)
    if not callable(getter):
        store = getattr(owner, "_variables", None)
        getter = getattr(store, "redaction_values", None) if store is not None else None
    if not callable(getter):
        return None
    raw_values = getter()
    if not isinstance(raw_values, Iterable):
        return None
    return tuple(val for val in raw_values if isinstance(val, str) and val)


def _base64_compatible_secret_forms(values: Sequence[str]) -> tuple[str, ...]:
    """Return ``credential_forms`` entries that can occur inside pure ``[A-Za-z0-9+/=]``."""
    forms: list[str] = []
    seen: set[str] = set()
    for secret in values:
        for form in credential_forms(secret):
            if form in seen or not form.isascii():
                continue
            if not form.encode("ascii").translate(None, _BASE64_CHAR_BYTES):
                seen.add(form)
                forms.append(form)
    return tuple(forms)


def _redact_nested_strings(
    value: Any, redact: Callable[[str], str], *, content_only: bool = False
) -> Any:
    """A copy of a JSON-shaped ``value`` with every string VALUE passed through ``redact``."""
    # Keys, numbers, booleans and container TYPES are kept (a tuple stays a
    # tuple), so a reader comparing a field it did not expect to change — a
    # counter, a flag, a ``job_ids`` tuple — sees exactly what it stored.
    #
    # ``content_only`` gives a string with no whitespace, ``=`` or ``:`` only the
    # exact-value pass (``redaction_scope("values")``): that is an IDENTIFIER (a
    # question id, a model name, a path, a handle) that its reader matches
    # exactly. Measured on the 200 most recent sessions before the filter: the
    # shape pass masked ``questions[].id``, ``question_ids[]`` and ``model`` values
    # through the vendor-prefix rule — an ask answer keyed by that id could no
    # longer be matched. A value the session already holds as a credential carries
    # no such risk, so it is still masked there (PR #3789 review R3). Prose,
    # command output, URLs and ``KEY=value`` lines (where a credential actually
    # travels in details: ``rows``, ``text``, ``prompt``) get the full pass.
    registered_values = _extract_registered_redaction_values(redact)
    b64_secret_forms: tuple[str, ...] | None = (
        _base64_compatible_secret_forms(registered_values)
        if registered_values is not None
        else None
    )

    def _redact_verified_image_data(item: str) -> str:
        # Store-backed redactor: check every base64-compatible form of every
        # registered secret in C (~0-10 ms on 1.5 MB) and skip ``redact()``
        # ONLY when none is present. If any form appears, fall through to
        # ``redact()`` so the exact-value mask runs. For opaque custom
        # redactors (``b64_secret_forms is None``), fail closed via
        # ``redaction_scope("values")`` so registered secrets never bypass.
        if b64_secret_forms is not None:
            if not any(form in item for form in b64_secret_forms):
                return item
            with redaction_scope("values"):
                return redact(item)
        with redaction_scope("values"):
            return redact(item)

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            if not node:
                return node
            if content_only and not _is_content_string(node):
                with redaction_scope("values"):
                    return redact(node)
            return redact(node)
        if isinstance(node, dict):
            skip_image_data = _is_image_block_dict(node)
            return {
                key: (
                    _redact_verified_image_data(item)
                    if (
                        skip_image_data
                        and key == "data"
                        and isinstance(item, str)
                        and _is_magic_verified_base64_image(item)
                    )
                    else _walk(item)
                )
                for key, item in node.items()
            }
        if isinstance(node, tuple):
            return tuple(_walk(item) for item in node)
        if isinstance(node, list):
            return [_walk(item) for item in node]
        return node

    return _walk(value)


#: Shortest string that can carry anything the redactor masks (a registered
#: value or a shape); the same floor as ``redaction_shapes.DETECTED_COMPONENT_FLOOR``.
_DETAIL_SCAN_MIN_CHARS = 8


def _carries_scannable_string(value: Any, depth: int = 0) -> bool:
    """Whether a JSON-shaped ``value`` holds a string long enough to need the redactor."""
    # The cheap ON-loop gate for :meth:`AgentLoop._redact_details`: most results'
    # details are ids, modes, counters and flags, and must not pay a thread hop.
    # Past a nesting depth it answers ``True`` (scan it) rather than recursing.
    if isinstance(value, str):
        return len(value) >= _DETAIL_SCAN_MIN_CHARS
    if depth > 32:
        return True
    if isinstance(value, dict):
        return any(_carries_scannable_string(item, depth + 1) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_carries_scannable_string(item, depth + 1) for item in value)
    return False


# The producer caps diffs at 200 rows; this independent publication budget leaves
# framing room, not permission to accept unbounded executor metadata. Refusal
# still walks N slots to preserve container/nonstring identity (not O(cap)).
_DIFF_DETAIL_ROWS = 256
_DIFF_DETAIL_BYTES = 128 * 1024
_DIFF_DETAIL_WITHHELD = DIFF_WITHHELD_TEXT
_DIFF_HUNK = re.compile(
    r"@@ -([0-9]{1,9})(?:,([0-9]{1,9}))? \+([0-9]{1,9})(?:,([0-9]{1,9}))? @@[^\r\n]*"
)
_DIFF_ROW_BREAKS = frozenset("\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029")


def _changed_rows(rows: list[tuple[int, str]], result: str) -> set[int]:
    """Keys of ``rows`` whose text ``result`` (the redaction of their"""
    # ``"
    # "``-join) did not return unchanged.
    #
    # Occurrence-anchored, never LCS: a row is kept only when it appears exactly
    # once on each side, in order; every unanchored changed gap is affected
    # whole, so the error direction is over-masking. Raises ``ValueError`` when
    # no safe projection exists (callers withhold).
    if any(char in _DIFF_ROW_BREAKS - {"\n"} for char in result):
        raise ValueError
    return _anchored_affected(rows, result.split("\n"))


def _anchored_affected(rows: list[tuple[int, str]], returned: list[str]) -> set[int]:
    """The occurrence-anchored projection behind :func:`_changed_rows`."""
    # ``returned`` is the redacted text already split into rows the SAME way
    # ``rows`` were; split here so the exact-source pass of
    # :func:`_source_affected_lines` can split on every ``splitlines``
    # separator (ends kept) while the seam keeps its ``"
    # "`` contract.
    original = [text for _, text in rows]
    if original == returned:
        return set()
    # Occurrence grouping, not SequenceMatcher/LCS: duplicate body rows may
    # never anchor. Across all calls there are <=2R original context rows
    # and <=3R output rows (combined <=5R); byte populations are <=5B.
    occurrences = sorted(
        [(text, 0, index) for index, text in enumerate(original)]
        + [(text, 1, index) for index, text in enumerate(returned)]
    )
    anchors: list[tuple[int, int]] = []
    at = 0
    while at < len(occurrences):
        end = at + 1
        while end < len(occurrences) and occurrences[end][0] == occurrences[at][0]:
            end += 1
        group = occurrences[at:end]
        if len(group) == 2 and group[0][1] == 0 and group[1][1] == 1:
            anchors.append((group[0][2], group[1][2]))
        at = end
    anchors.sort()
    if any(a[1] >= b[1] for a, b in zip(anchors, anchors[1:])):
        raise ValueError
    affected: set[int] = set()
    left_old = left_new = 0
    for old, new in anchors + [(len(original), len(returned))]:
        old_gap = original[left_old:old]
        new_gap = returned[left_new:new]
        if old_gap != new_gap:
            if not old_gap:
                raise ValueError  # insertion-only output has no safe source projection
            affected.update(index for index, _ in rows[left_old:old])
        # Equal gaps consume each row once; no arbitrary duplicate elsewhere
        # can justify retaining an original masked body row.
        left_old, left_new = old + 1, new + 1
    return affected


def _source_affected_lines(text: str, redact: Callable[[str], str]) -> set[int]:
    """0-based line indices of ``text`` that ``redact`` changes, judged WHOLE."""
    # Redaction calls over the complete file side (normalized and exact), so a
    # registered value of any height is seen in full; the occurrence-anchored projection maps the
    # output back to source lines and over-masks on ambiguity. Lines come from
    # ``splitlines`` exactly as the rendered diff's do, so indices match the
    # hunk headers' line numbers.
    lines = text.splitlines()
    if not lines:
        return set()
    result = redact("\n".join(lines))
    if not isinstance(result, str):
        raise ValueError
    affected = _changed_rows(list(enumerate(lines)), result)
    # R1-2 (PR #3702): the pass above judges the side with every line break
    # normalized to ``"\n"``, so a value registered with the file's OWN
    # separators (``"\r\n"``, ``"\f"``, ``"\x85"``, ...) no longer matches there
    # and its lines were published. Redact the EXACT original text too, split
    # both it and its redaction with ``splitlines(keepends=True)`` -- the same
    # boundaries and indices the rendered diff uses, terminators included so
    # a separator the redactor consumed still registers as a change -- and
    # UNION the two projections. Each pass only ever adds masked lines, so the
    # union is at least as conservative as either; no masked side is re-diffed.
    exact = redact(text)
    if not isinstance(exact, str):
        raise ValueError
    if exact != text:
        affected |= _anchored_affected(
            list(enumerate(text.splitlines(keepends=True))), exact.splitlines(keepends=True)
        )
    return affected


#: Character budget for the changed-counterpart containment checks in
#: :func:`_mask_by_source_evidence`. Each check is one C-level ``in`` over two
#: row bodies, linear in their combined length, so the total work of the pass
#: is bounded by this figure, not by rows squared. 32 Mi characters covers a
#: full-ceiling archive's change blocks (``ARCHIVE_REDACT_BYTES`` is 4 MiB)
#: several times over; past it, every remaining unverified content row is
#: masked -- the over-masking direction, never a leak.
_COUNTERPART_CHECK_BUDGET = 32 * 1024 * 1024


def _sensitive_line_texts(text: str, affected: set[int]) -> set[str]:
    """The source TEXT of every line the whole-side judgement masked."""
    # Index evidence proves a line position; this is what lets a COPY of that
    # line elsewhere in the diff (QA F1 on #3762: a duplicate of one line of a
    # registered 10-line literal, which the redactor alone does not match) be
    # recognised by :func:`_mask_by_source_evidence`. Whitespace-only lines are
    # left out: they carry no value bytes, and an over-masked gap often holds a
    # blank line, which would otherwise mask every blank row in the file.
    # Local to one settlement -- never registered with the redactor or stored.
    if not affected:
        return set()
    lines = text.splitlines()
    return {lines[index] for index in affected if index < len(lines) and lines[index].strip()}


def _mask_by_source_evidence(
    rows: Sequence[str],
    affected_old: set[int],
    affected_new: set[int],
    sensitive: set[str] | frozenset[str] = frozenset(),
) -> list[str]:
    """Mask every diff row whose source line the whole-side redaction touched."""
    # Line numbers come from the hunk headers (1-based starts; a zero count names
    # the line before), advanced row by row: `` `` rows are on both sides, ``-``
    # old only, ``+`` new only. A masked row keeps its sign and becomes
    # ``sign + REDACTION_MARKER``, the seam's own masked-row form, so counts and
    # geometry are unchanged. Anything that is not a well-formed diff raises
    # ``ValueError`` (the caller withholds).
    #
    # Index evidence alone under-masks two shapes once the diff is long enough
    # that they leave the hunk that holds the value (QA F1 on #3762; the preview
    # hid them only because they fell past its 200 rows):
    #
    # * a DUPLICATE -- a row whose text equals a masked source line (``sensitive``,
    # from :func:`_sensitive_line_texts` over the ORIGINAL sides) is masked
    # wherever it appears, on either side; and
    # * a COUNTERPART -- anywhere in the diff, a content row (context included) whose
    # stripped body contains, or is contained in, a sensitive source line or a
    # masked row's body (``SECRET-LINE`` edited to ``SECRET-LINE-X``, even in a
    # separate hunk from an unchanged original) is masked too.
    #
    # One pass, not transitive: the seed set is frozen before the counterpart
    # check, so a masked counterpart never spreads further. Work is bounded by
    # :data:`_COUNTERPART_CHECK_BUDGET`; past it every remaining unverified
    # content row is masked (fail closed). With no seeds the rows pass through
    # byte-exact. Nothing is re-diffed.
    from local_operator.redaction_shapes import REDACTION_MARKER

    if len(rows) < 2 or not rows[0].startswith("--- ") or not rows[1].startswith("+++ "):
        raise ValueError
    out = list(rows[:2])
    masked = [False] * len(rows)
    old_line = new_line = -1
    for at in range(2, len(rows)):
        row = rows[at]
        frame = _DIFF_HUNK.fullmatch(row)
        if frame is not None:
            old_count = int(frame[2]) if frame[2] is not None else 1
            new_count = int(frame[4]) if frame[4] is not None else 1
            old_line = int(frame[1]) - (1 if old_count else 0)
            new_line = int(frame[3]) - (1 if new_count else 0)
            continue
        tag = row[:1]
        if old_line < 0 or new_line < 0 or tag not in (" ", "-", "+"):
            raise ValueError
        masked[at] = (
            (tag in " -" and old_line in affected_old)
            or (tag in " +" and new_line in affected_new)
            or row[1:] in sensitive
        )
        if tag in " -":
            old_line += 1
        if tag in " +":
            new_line += 1
    # GLOBAL counterpart closure (QA F1 round 2 on #3762): a block-local check
    # missed an edited copy of an UNCHANGED literal line that landed in a
    # separate hunk -- the literal never appears as a row, so no block held a
    # seed. Seeds are therefore frozen once from every whole-side sensitive
    # line PLUS every row already masked by index/duplicate evidence, and every
    # unmasked content row anywhere in the diff is judged against them. Frozen
    # before the pass, so a newly masked row never seeds (not transitive).
    # Stripped bodies make re-indented copies match; only the judgement strips
    # -- the published row is the marker or the original bytes.
    # CONTEXT rows are judged too: the whole-side callback clearing a context
    # position does not clear a derived copy of a registered value sitting
    # there (an existing ``parts[3]+'-X'`` line left unchanged next to a
    # changed region) -- skipping them leaks the same shape.
    seeds = {line.strip() for line in sensitive if line.strip()}
    seeds.update(
        rows[i][1:].strip() for i in range(2, len(rows)) if masked[i] and rows[i][1:].strip()
    )
    if seeds:
        budget = _COUNTERPART_CHECK_BUDGET
        ordered = sorted(seeds)
        exhausted = False
        for i in range(2, len(rows)):
            row = rows[i]
            if masked[i] or row[:1] not in (" ", "-", "+") or _DIFF_HUNK.fullmatch(row):
                continue
            body = row[1:].strip()
            if not body:
                continue
            if exhausted:
                # Fail closed: an unverified content row is masked, never stored raw.
                masked[i] = True
                continue
            for seed in ordered:
                budget -= len(seed) + len(body)
                if budget < 0:
                    exhausted = True
                    masked[i] = True
                    break
                if seed in body or body in seed:
                    masked[i] = True
                    break
    for at in range(2, len(rows)):
        out.append(rows[at][:1] + REDACTION_MARKER if masked[at] else rows[at])
    return out


def _redact_diff_detail(
    value: Any,
    redact: Callable[[str], str],
    *,
    max_rows: int = _DIFF_DETAIL_ROWS,
    max_bytes: int = _DIFF_DETAIL_BYTES,
) -> Any:
    """Publish a bounded diff COPY without losing multiline credential proof."""
    # A line-at-a-time callback releases unknown PEM body rows. Joining the raw
    # diff is also wrong: a removed header and an added footer can manufacture a
    # cross-side credential and erase unrelated documentation. Parse complete
    # hunks, judge original old/new views separately, and project only consumed
    # equality evidence. No executor bytes, metadata, types or registrations are
    # rewritten; ambiguous/capped/invalid fields are explicitly withheld.
    from local_operator.redaction_shapes import REDACTION_MARKER

    scalar = isinstance(value, str)
    if not scalar and not isinstance(value, (list, tuple)):
        return value
    if not scalar and not any(isinstance(item, str) for item in value):
        return value

    def withheld() -> Any:
        if scalar:
            return _DIFF_DETAIL_WITHHELD
        first = True
        out: list[Any] = []
        # Deliberately O(N): no refused string body is inspected or copied, but
        # dropping arbitrary nonstring items/positions would change the contract.
        for item in value:
            if isinstance(item, str):
                out.append(_DIFF_DETAIL_WITHHELD if first else "")
                first = False
            else:
                out.append(item)
        return tuple(out) if isinstance(value, tuple) else out

    calls = input_bytes = input_rows = output_bytes = output_rows = 0

    def byte_size(text: str, limit: int) -> int:
        if len(text) > limit:
            raise ValueError
        size = len(text.encode("utf-8", errors="surrogatepass"))
        if size > limit:
            raise ValueError
        return size

    def invoke(text: str) -> str:
        nonlocal calls, input_bytes, input_rows, output_bytes, output_rows
        calls += 1
        input_bytes += byte_size(text, max_bytes)
        input_rows += text.count("\n") + 1
        if calls > 2 * max_rows or input_bytes > 3 * max_bytes or input_rows > 3 * max_rows:
            raise ValueError
        result = redact(text)
        if not isinstance(result, str):
            raise ValueError
        output_bytes += byte_size(result, 3 * max_bytes - output_bytes)
        # Check population before splitting/materializing output rows. All other
        # splitlines separators are forbidden in projected nominal rows too.
        output_rows += result.count("\n") + 1
        if output_rows > 3 * max_rows:
            raise ValueError
        return result

    changed_rows = _changed_rows

    try:
        if scalar:
            byte_size(value, max_bytes)
            if len(value.splitlines()) > max_rows:
                raise ValueError
            return invoke(value)
        if len(value) > max_rows:
            raise ValueError
        total = 0
        for item in value:
            if not isinstance(item, str):
                raise ValueError  # a barrier cannot silently join two partial hunks
            total += byte_size(item, max_bytes - total)
            if any(char in _DIFF_ROW_BREAKS for char in item):
                raise ValueError
        if len(value) < 3 or not value[0].startswith("--- ") or not value[1].startswith("+++ "):
            raise ValueError
        hunks: list[tuple[list[tuple[int, str]], list[tuple[int, str]]]] = []
        at = 2
        previous_old_end = previous_new_end = -1
        while at < len(value):
            frame = _DIFF_HUNK.fullmatch(value[at])
            if frame is None:
                raise ValueError
            old_start, new_start = int(frame[1]), int(frame[3])
            old_count = int(frame[2]) if frame[2] is not None else 1
            new_count = int(frame[4]) if frame[4] is not None else 1
            if (
                not old_count + new_count
                or (old_count and not old_start)
                or (new_count and not new_start)
            ):
                raise ValueError
            if old_start < previous_old_end or new_start < previous_new_end:
                raise ValueError
            previous_old_end, previous_new_end = old_start + old_count, new_start + new_count
            old: list[tuple[int, str]] = []
            new: list[tuple[int, str]] = []
            at += 1
            # Iterate OBSERVED rows only, never declared numeric ranges. A cap
            # ellipsis, premature frame, unconsumed tail or count mismatch fails
            # the entire field before any supposedly processed content escapes.
            saw_change = False
            while old_count or new_count:
                if at >= len(value) or not value[at] or value[at][0] not in " +-":
                    raise ValueError
                tag, text = value[at][0], value[at][1:]
                if tag in " -":
                    old.append((at, text))
                    old_count -= 1
                if tag in " +":
                    new.append((at, text))
                    new_count -= 1
                if tag in "+-":
                    saw_change = True
                if old_count < 0 or new_count < 0:
                    raise ValueError
                at += 1
            # A hunk that claims to be a change must actually CHANGE something.
            # Context-only hunks carry no edit to explain and are exactly the
            # shape that lets a removed header and an added body row read as a
            # credential, so they are refused rather than projected (review R1).
            if not saw_change:
                raise ValueError
            hunks.append((old, new))
            if len(hunks) > max_rows // 2:
                raise ValueError
        affected: set[int] = set()
        # All contextual judgements see ORIGINAL views, before a header/row mask
        # could destroy proof. Learning keeps the same known-value authority.
        for old, new in hunks:
            for rows in (old, new):
                if rows:
                    affected.update(changed_rows(rows, invoke("\n".join(text for _, text in rows))))
        out = []
        for index, item in enumerate(value):
            masked = invoke(item)
            if any(char in _DIFF_ROW_BREAKS for char in masked):
                raise ValueError
            out.append(item[0] + REDACTION_MARKER if index in affected else masked)
        return tuple(out) if isinstance(value, tuple) else out
    except Exception:
        # No exception args/content/lengths go to diagnostics. This is a fixed
        # withholding receipt, not a claim that an incomplete field is contained.
        return withheld()


# Steering-interrupt poll interval for ``interruptible`` tools mid-run.
STEERING_INTERRUPT_POLL_S = 0.25


def _is_call_interruptible(tool: AgentTool, args: dict[str, Any]) -> bool:
    """Resolve per-call steering interruptibility, failing closed to static."""
    # Mirrors ``call_approval_tier``: when a multi-op tool defines
    # ``call_interruptible``, read-only ops may opt into steering interruption
    # while static ``interruptible=False`` protects mutating ops. Any exception
    # from the predicate falls back to ``tool.interruptible``.
    hook = tool.call_interruptible
    if hook is None:
        return bool(tool.interruptible)
    try:
        return bool(hook(args))
    except Exception:
        return bool(tool.interruptible)


# Count identical all-error batches, not seconds or successful repeated reads.
# Polling and long tasks are legitimate; spending six model calls submitting
# unchanged failing arguments is not progress. One explicit recovery hint is
# supplied halfway through, so a model can change course before the guard ends
# the run with a diagnosable error. These are loop safety bounds, not task caps.
REPEATED_TOOL_ERROR_WARNING = 3
REPEATED_TOOL_ERROR_LIMIT = 6

# Successful calls can stall too: an observed wait/ESC cycle ran 824 times
# without changing its results. Count unchanged occurrences per short cycle,
# not elapsed time, with headroom for ordinary jobs/wait/monitor polling.
NO_PROGRESS_WARNING = 12
NO_PROGRESS_LIMIT = 24
MAX_NO_PROGRESS_RECOVERIES = 2
NO_PROGRESS_MAX_PERIOD = 3

# Clock-masked visual stagnation and sleep-polling strategy-pivot nudges.
# Fire earlier than NO_PROGRESS_WARNING (which requires exact action+result
# repetition) because GUI agents often vary coordinates while the screen never
# changes, or vary sleep durations while polling turn-by-turn. Nudges are
# non-destructive appended user injections (zero prefix wipe) and capped per
# run while leaving hard-abort limits conservative.
VISUAL_STAGNATION_WARNING = 6
MAX_VISUAL_STAGNATION_NUDGES = 3
VISUAL_OSCILLATION_WINDOW = 10
VISUAL_OSCILLATION_MAX_STATES = 2
VISUAL_OSCILLATION_MIN_TRANSITIONS = 5
MAX_VISUAL_OSCILLATION_NUDGES = 2
#: Consecutive single-action GUI turns before emitting a concise batching nudge
#: (at most once per run/turn, zero prefix wipe via ``RENDERED_INJECTION_KEY``).
GUI_SINGLE_ACTION_BATCH_WARNING = 12
MAX_GUI_BATCHING_NUDGES = 1
SLEEP_POLL_WARNING = 4
#: Threshold (seconds) above which consecutive compound ``sleep`` polling turns
#: trigger an earlier pivot nudge (at :data:`LONG_SLEEP_POLL_WARNING` turns).
LONG_SLEEP_POLL_MIN_SECONDS = 30.0
LONG_SLEEP_POLL_WARNING = 3
MAX_SLEEP_POLL_NUDGES = 2
#: Step counts at which long autonomous turns receive a compact strategic
#: checkpoint injection (appended as ``RENDERED_INJECTION_KEY`` user message;
#: zero prefix wipe; zero fires on turns shorter than 65 steps).
AUTONOMOUS_CHECKPOINT_STEPS: tuple[int, ...] = (65, 120)
#: Fraction of tool steps spent on GUI/browser driving at or above which an
#: autonomous strategic checkpoint switches to a GUI-runaway pivot prompt.
AUTONOMOUS_GUI_CHECKPOINT_RATIO = 0.75
#: Repeated MCP argument/schema validation errors in one turn before emitting
#: a schema-compliance cue (zero prefix wipe; allows up to 2 nudges per turn
#: with a 2-step cooldown when repeated schema errors occur). Inline schema
#: hints on Error #1 resolve single typos without injecting a synthetic user turn.
MCP_SCHEMA_ERROR_NUDGE_THRESHOLD = 2
MAX_MCP_SCHEMA_ERROR_NUDGES = 2
MCP_SCHEMA_ERROR_NUDGE_COOLDOWN_STEPS = 2
#: Consecutive single-tool execution turns (``eval``/``bash``/``write``/``edit``)
#: before an autonomous turn receives a compact batching tip (strictly gated on
#: ``config.autonomous_checkpoints``; read/glob/grep/todo/MCP tools excluded).
SEQUENTIAL_PROBE_BATCH_WARNING = 4
MAX_SEQUENTIAL_PROBE_NUDGES = 2
SEQUENTIAL_PROBE_COOLDOWN_STEPS = 12
#: Minimum count of un-zoomed parallel ``read`` image results in one turn
#: before auto-tiling them into a tight non-upscaling labeled contact sheet
#: (1024px for 2 tiles, 1280px for 3-4 tiles). Single ``read(img)`` calls (and
#: explicit zoomed/ranged/cropped/max_edge calls) remain untouched at full
#: resolution.
READ_BATCH_CONTACT_SHEET_MIN_COUNT = 2
READ_BATCH_CONTACT_SHEET_MAX_TILES = 4
READ_BATCH_CONTACT_SHEET_PAIR_MAX_EDGE = 1024
READ_BATCH_CONTACT_SHEET_MAX_EDGE = 1280
#: Remaining wall-clock threshold (seconds) for the once-per-run baseline-first
#: final advisory (strictly gated on ``config.remaining_wall_s_provider is not
#: None`` and ``config.autonomous_checkpoints`` -> 100% no-op on uncapped
#: #5622 sessions).
WALL_BASELINE_FINAL_ADVISORY_S = 300.0
#: Remaining wall-clock threshold (seconds) below which the final wall advisory
#: fires even when a deliverable already exists, warning against in-place `rm`
#: or truncation (strictly behind ``remaining_wall_s_provider`` + ``autonomous_checkpoints``).
WALL_ATOMIC_REPLACE_ADVISORY_S = 180.0
#: Hard cap on wall-time checkpoint/wrap-up notices delivered during a single
#: wall-capped autonomous run (Slot 1 = convergence/80%, Slot 2 = final wrap-up).
WALL_NOTICE_MAX_PER_RUN = 2
#: Minimum remaining-wall-time delta (seconds) between two wall notices so
#: adjacent 80% / ~6m / <=5m / ~3m triggers consolidate cleanly.
WALL_NOTICE_MIN_SPACING_S = 150.0
_HARNESS_WALL_NOTICE_PREFIXES: tuple[str, ...] = (
    "[Wall-time ",
    "Time check (~",
    "Approaching time limit (~",
)


def _is_harness_wall_notice_message(msg: AgentMessage) -> bool:
    """Return True ONLY for harness-injected (never human-typed) wall-time notices."""
    if not isinstance(msg, Message) or msg.role != "user":
        return False
    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY

    if not bool((msg.provider_payload or {}).get(RENDERED_INJECTION_KEY)):
        return False
    text = (msg.text or "").lstrip()
    return text.startswith(_HARNESS_WALL_NOTICE_PREFIXES)


def _announces_user_start(msg: AgentMessage) -> bool:
    """Whether a drained follow-up must be announced as a user ``MessageStartEvent``.

    The session announces the user rows IT drains — the opening prompt and each
    steering message — but a follow-up supplied by ``get_follow_up_messages``
    (the completion gate's continuations, a todo/project continuation) is
    folded into the context here with no announcement at all. A front end that
    reacts to an injected row STRUCTURALLY (the TUI's verification segment) then
    never hears about it live, while a replay of the same transcript sees the
    row: the two surfaces disagree about the same turn.

    Only the harness-stamped rows are announced. An injected row is never
    painted as the operator's words — every surface reads that from the stamp —
    so announcing it adds no bubble and gives the surfaces the one signal they
    cannot derive: the row arrived, and this is its family. A follow-up nobody
    stamped (a composed continuation prompt) keeps the historical silence, which
    is the live/replay tolerance the replay recognisers already cover.
    """
    if not isinstance(msg, Message) or msg.role != "user":
        return False
    from local_operator.harness.rows import is_harness_injection

    return is_harness_injection(msg)


_FILE_MUTATION_TOOL_NAMES = frozenset({"write", "write_file", "edit", "edit_file"})
_COMPUTE_LOOP_TOOL_NAMES = frozenset({"bash", "shell", "eval"})
#: Cumulative fruitless passive wait duration thresholds (seconds) for the
#: wall-capped wait-loop circuit breaker (strictly gated on
#: ``config.remaining_wall_s_provider is not None`` and
#: ``config.autonomous_checkpoints`` -> 100% no-op on uncapped #5622 sessions).
WAIT_CIRCUIT_BREAKER_SOFT_S = 120.0
WAIT_CIRCUIT_BREAKER_SINGLE_BATCH_SOFT_S = 60.0
WAIT_CIRCUIT_BREAKER_HARD_S = 240.0
#: Minimum explicit wait seconds inside a mixed ``actions[]`` batch before
#: classifying it as wait-dominated (e.g. ``5 × wait(30) + click(refresh)``).
WAIT_DOMINATED_MIN_SECONDS = 30.0
#: Maximum trivial non-wait, non-screenshot actions (e.g. refresh click/F5)
#: allowed inside a wait-dominated mixed batch.
WAIT_DOMINATED_MAX_TRIVIAL_ACTIONS = 2
#: Minimum 0-255 grayscale thumbnail MAD required for a wait-dominated batch's
#: visual change to count as major page navigation and reset fruitless wait
#: accounting (ignoring trivial countdown/spinner/refresh ticks).
WAIT_RESET_SIGNIFICANT_MAD = 8.0
#: Trivial non-input GUI action types allowed in wait-dominated refresh/poll
#: batches (strictly excludes ``type``/``write``/``paste``/``drag``/``select``).
_WAIT_DOMINATED_TRIVIAL_ACTION_TYPES = frozenset(
    {
        "wait",
        "sleep",
        "screenshot",
        "click",
        "double_click",
        "move",
        "scroll",
        "key",
        "hotkey",
        "press",
    }
)
#: Consecutive pure-GUI steps (with no programmatic tool calls) before an
#: autonomous turn with workspace/shell tools and stalled screen progress
#: (``visual_stagnation_streak >= 2``) receives a once-per-turn strategy nudge
#: (strictly gated on ``config.autonomous_checkpoints``).
AUTONOMOUS_GUI_STREAK_NUDGE_STEPS = 35
#: Early pure-GUI runaway checkpoint step and minimum GUI-step count (32+/40).
#: Fires at most once per run when ``config.autonomous_checkpoints`` is enabled
#: and workspace/shell tools are available so click-heavy loops batch or pivot
#: before burning 65 screenshots.
AUTONOMOUS_GUI_EARLY_CHECKPOINT_STEP = 40
AUTONOMOUS_GUI_EARLY_MIN_STEPS = 32
#: Lowercase workspace/shell tool names that make a GUI-to-shell pivot viable.
_WORKSPACE_OR_SHELL_TOOL_NAMES = frozenset(
    {"bash", "shell", "eval", "read", "read_file", "write", "write_file", "edit", "edit_file"}
)
#: Lowercase file-read tool names whose ``ImageContent`` results (local PNGs,
#: contact sheets, rendered previews) must never count as GUI clicks or feed
#: visual oscillation/stagnation detectors.
_FILE_READ_TOOL_NAMES = frozenset({"read", "read_file"})
#: Lowercase non-GUI shell/file-write tool names whose execution between GUI
#: frames signals real workspace progress and clears visual-oscillation history
#: so legitimate A/B side-by-side comparisons never trigger false nudges.
_VISUAL_OSCILLATION_RESET_TOOL_NAMES = frozenset(
    {"bash", "shell", "eval", "write", "write_file", "edit", "edit_file"}
)

#: Lowercase non-GUI desktop MCP helpers excluded from GUI-step counting and
#: GUI visual-oscillation/stagnation tracking.
_NON_GUI_DESKTOP_TOOL_NAMES = frozenset(
    {
        "desktop_start_service",
        "desktop_ask_user",
        "desktop_inspect_region",
        "desktop_ui_tree",
    }
)
#: Lowercase non-GUI tool names (besides file readers and read-only desktop
#: helpers) that can legitimately emit ``ImageContent`` blocks — notably
#: ``eval`` cells calling inline ``show_image(...)`` — and must never increment
#: ``gui_tool_steps`` or trigger GUI-runaway checkpoints.
_NON_GUI_IMAGE_TOOL_NAMES = frozenset({"eval"})
#: Exact lowercase tool names (after stripping any ``mcp__`` prefix) that drive
#: a GUI or browser surface even when a call returns text rather than an image.
_GUI_TOOL_EXACT_NAMES = frozenset({"browser", "computer", "gui_actions"})
#: Lowercase tool name prefixes (after stripping any ``mcp__`` prefix) for GUI
#: and browser driving tools.
_GUI_TOOL_PREFIXES = ("desktop_", "browser_", "browser.")


def _normalize_tool_name(name: str) -> str:
    """Return lowercase tool name with any leading ``mcp__`` prefix stripped."""
    lowered = name.strip().lower()
    if lowered.startswith("mcp__"):
        lowered = lowered[len("mcp__") :]
    return lowered


def _is_gui_tool_name(name: str) -> bool:
    """Return True when ``name`` identifies a GUI or browser driving tool."""
    lowered = _normalize_tool_name(name)
    if not lowered:
        return False
    if lowered in _NON_GUI_DESKTOP_TOOL_NAMES:
        return False
    return lowered in _GUI_TOOL_EXACT_NAMES or lowered.startswith(_GUI_TOOL_PREFIXES)


def _is_non_gui_image_tool(name: str) -> bool:
    """Return True for tools whose ``ImageContent`` output is not a GUI-driving screen frame."""
    lowered = _normalize_tool_name(name)
    return (
        lowered in _FILE_READ_TOOL_NAMES
        or lowered in _NON_GUI_DESKTOP_TOOL_NAMES
        or lowered in _NON_GUI_IMAGE_TOOL_NAMES
    )


def _is_gui_driving_visual_call(name: str) -> bool:
    """Return True when an image-bearing call from ``name`` drives a GUI screen."""
    # Excludes file-read tools (``read``, ``read_file``), read-only desktop MCP
    # helpers (``desktop_inspect_region``, ``desktop_ui_tree``,
    # ``desktop_start_service``, ``desktop_ask_user``), and non-GUI shell/file
    # tools (``bash``, ``shell``, ``eval``, ``write``, ``edit``) so reading PNGs
    # or zooming regions never feeds GUI stagnation or oscillation detectors while
    # third-party GUI MCP servers still qualify.
    lowered = _normalize_tool_name(name)
    if not lowered:
        return False
    if lowered in _FILE_READ_TOOL_NAMES or lowered in _NON_GUI_DESKTOP_TOOL_NAMES:
        return False
    if lowered in _VISUAL_OSCILLATION_RESET_TOOL_NAMES:
        return False
    return True


def _is_gui_tool_step(calls: Sequence[ToolCall], results: Sequence[ToolResult]) -> bool:
    """Classify a tool-call step as a GUI/browser step."""
    # Counts steps whose tool call drives a GUI/browser surface (such as
    # ``desktop_actions``, ``mcp__desktop_actions``, or ``browser``) or whose
    # non-excluded result carries an ``ImageContent`` block (e.g. screenshots
    # returned by any third-party GUI MCP server). File-read tools (``read``,
    # ``read_file``), read-only desktop helpers (``desktop_inspect_region``,
    # ``desktop_ui_tree``, ``desktop_start_service``, ``desktop_ask_user``), and
    # ``eval`` (which returns inline plots/images via ``show_image(...)``) are
    # excluded from the ``ImageContent`` fallback so reading PNGs / contact
    # sheets, inspecting screen regions, or plotting inside ``eval`` never
    # increments ``gui_tool_steps``.
    if any(_is_gui_tool_name(call.name) for call in calls):
        return True
    call_name_by_id = {call.id: call.name for call in calls}
    for index, result in enumerate(results):
        if not any(isinstance(block, ImageContent) for block in result.content):
            continue
        source_name = (
            call_name_by_id.get(result.tool_call_id)
            or result.tool_name
            or (calls[index].name if index < len(calls) else "")
        )
        if _is_non_gui_image_tool(source_name):
            continue
        return True
    return False


VISUAL_STAGNATION_PIVOT_PROMPT = (
    "Screen state has not visibly changed across the last 6 steps. "
    "Stop repeating this GUI sequence; inspect the root blocker via "
    "shell/accessibility tree, try a different mechanism, or switch "
    "to a direct programmatic approach."
)
VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT = (
    f"{VISUAL_STAGNATION_PIVOT_PROMPT} "
    "Verify exact coordinates via `ui_tree`/`inspect_region`, try "
    "keyboard/menu shortcuts, or inspect the underlying app/DOM/file "
    "directly rather than repeating the same failed drag/click or giving up."
)
GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT = (
    "Efficiency note: you ran 12+ consecutive single-action GUI steps. "
    "Batch predictable UI sequences (scroll+click, drag, typing, multi-key "
    "or pan steps) into a single multi-action call where your GUI tool "
    "supports it (e.g. one `actions` call or parallel tool calls), or run "
    "batch logic via shell/eval where applicable, to cut turns and latency."
)
GUI_PRESERVING_BATCH_WINDOW = 6
GUI_PRESERVING_BATCH_MAX_AVG_ACTIONS = 2.0
GUI_REDUNDANT_TRAILING_SCREENSHOT_THRESHOLD = 4
GUI_PRESERVING_BATCH_REARM_GUI_TURNS = 40
GUI_PRESERVING_BATCH_MAX_FIRES = 3
GUI_PRESERVING_BATCH_HINT_PROMPT = (
    "GUI efficiency tip: recent GUI turns averaged <=2 actions per call or "
    "appended redundant trailing `screenshot` actions. Stay on your working "
    "GUI path, but batch predictable multi-step UI sequences (e.g. click + "
    "type + key, sequential clicks, or multi-step scrolls) into ONE "
    "`actions` call and omit trailing `screenshot` actions when the tool "
    "already returns an updated screenshot automatically."
)
GUI_CUMULATIVE_WAIT_ADVISORY_S = 300.0
GUI_CUMULATIVE_WAIT_ADVISORY_PROMPT = (
    "Efficiency tip: this session has accumulated >=5 minutes of explicit GUI "
    "`wait` actions across tool calls. Trim unnecessary fixed `wait` padding "
    "(or use shorter 0.2-0.5s pauses only where an animation/load truly requires it) "
    "so long interactive sessions finish faster without risking wall-time exhaustion."
)
GUI_WAIT_CLAMP_THRESHOLD_S = GUI_CUMULATIVE_WAIT_ADVISORY_S
GUI_WAIT_CLAMP_HARD_THRESHOLD_S = 360.0
GUI_WAIT_CLAMP_MAX_SINGLE_S = 3.0
GUI_WAIT_CLAMP_NOTICE_TEMPLATE = (
    "[Wall-budget guard: explicit GUI wait clamped from {requested:.1f}s to "
    "{clamped:.1f}s after {cumulative:.0f}s cumulative wait. Stop polling the same "
    "screen — pivot strategy, check alternate routes/pages/APIs, or finalize now.]"
)
FULL_SCREEN_INSPECT_REGION_THRESHOLD = 4
FULL_SCREEN_INSPECT_REGION_AREA_FRAC = 0.85
FULL_SCREEN_INSPECT_REGION_ADVISORY_PROMPT = (
    "Efficiency tip: you called `desktop_inspect_region` on near-full-screen boxes "
    "multiple times, duplicating the screenshot already returned by `desktop_actions`. "
    "Reserve `desktop_inspect_region` for tight zoomed crops of small text/controls."
)
SCRIPTED_GUI_LOOP_ADVISORY_TURNS = 3
SCRIPTED_GUI_LOOP_WINDOW_TURNS = 6
RAPID_POLL_BACKOFF_MIN_TURNS = 3
RAPID_POLL_BACKOFF_WINDOW_S = 90.0
RAPID_POLL_MAX_SLEEP_S = 45.0
_LOCAL_OCR_TOOL_RE = re.compile(
    r"\b(?:tesseract|pytesseract|easyocr|paddleocr|rapidocr)\b", re.IGNORECASE
)
_LOCAL_IMAGE_EXT_OR_INSTALL_RE = re.compile(
    r"\.(?:png|jpe?g|webp|bmp|gif|tiff?)\b|"
    r"\b(?:pip3?|uv\s+pip|apt(?:-get)?|brew)\s+(?:install|download)\b",
    re.IGNORECASE,
)
_OCR_PDF_EXT_RE = re.compile(r"\.pdf\b", re.IGNORECASE)
_OCR_INSTALL_RE = re.compile(
    r"\b(?:pip3?|uv\s+pip|apt(?:-get)?|brew)\s+(?:install|download)\b", re.IGNORECASE
)
_PROMPT_EXPLICIT_OCR_RE = re.compile(
    r"\b(?:ocr|tesseract|pytesseract|easyocr|paddleocr|optical\s+character)\b",
    re.IGNORECASE,
)
_ACTIVE_PYTHON_GUI_SCRIPT_RE = re.compile(
    r"\b(?:pyautogui\.\w+\s*\("
    r"|pynput\.(?:mouse|keyboard)\b"
    r"|ImageGrab\.grab\s*\("
    r"|mss\.mss\s*\("
    r")|"
    r"(?:xdotool['\"\s,]+(?:click|mousemove|mousemove_relative|mousedown|mouseup|"
    r"key|keydown|keyup|type)\b)"
)
_PASSIVE_PROBE_SHELL_HEADS: frozenset[str] = frozenset(
    {
        "command",
        "which",
        "type",
        "whereis",
        "ls",
        "dpkg",
        "dpkg-query",
        "rpm",
        "apt",
        "apt-cache",
        "find",
        "stat",
        "file",
        "grep",
        "rg",
        "awk",
        "sed",
        "echo",
        "printf",
        "test",
        "[",
    }
)
_XDOTOOL_ACTIVE_SUBCMDS: frozenset[str] = frozenset(
    {
        "click",
        "mousemove",
        "mousemove_relative",
        "mousedown",
        "mouseup",
        "key",
        "keydown",
        "keyup",
        "type",
    }
)
_ACTIVE_GUI_CAPTURE_SHELL_HEADS: frozenset[str] = frozenset(
    {"ydotool", "xte", "cliclick", "scrot", "gnome-screenshot"}
)
_HELP_VERSION_FLAGS: frozenset[str] = frozenset({"--help", "-h", "--version", "-v"})
_PROMPT_EXPLICIT_GUI_SCRIPT_RE = re.compile(
    r"\b(?:pyautogui|pynput|xdotool|ydotool|scrot|ImageGrab)\b", re.IGNORECASE
)
LOCAL_IMAGE_OCR_ADVISORY_PROMPT = (
    "Tip: local image files can be viewed directly with `read(path=...)` in "
    "this session (images render directly to your vision input — no need to "
    "install or script CLI OCR tools just to read text from a local image)."
)
LOCAL_IMAGE_OCR_INSTALL_ADVISORY_PROMPT = (
    "Reminder: do NOT spend turns downloading or installing OCR packages "
    "(`tesseract`/`pytesseract`/`easyocr`) to read local images or screenshots — "
    "call `read(path=...)` directly (or crop a tight region with PIL and `read` "
    "it) so your own vision input reads the text immediately."
)
SCRIPTED_GUI_LOOP_ADVISORY_PROMPT = (
    "Tip: you ran 3+ turns of scripted screen-capture/input commands via "
    "shell/eval while a native desktop action tool is registered. Prefer "
    "batched calls to the registered desktop action tool directly (which "
    "handles screenshots, coordinate scaling, and frame lifecycle cleanly) "
    "rather than scripting ad-hoc capture-and-click loops."
)
RAPID_POLL_BACKOFF_ADVISORY_PROMPT = (
    "Tip: 3+ consecutive status/log/PID polls ran within <90s. To avoid "
    "burning turns waiting on a running background job, back off in one "
    "command (e.g. `sleep 60 && ps -p <pid> && tail -n 30 <log>`, `wait "
    "<pid>`, or `tail --pid=<pid> -f <log>` with a generous timeout) "
    "instead of polling rapidly turn-by-turn."
)
VISUAL_OSCILLATION_PIVOT_PROMPT = (
    f"Screen state is oscillating between the same 2 views across the last "
    f"{VISUAL_OSCILLATION_WINDOW} steps. "
    "Stop toggling this UI sequence; inspect the root blocker via shell or "
    "accessibility/DOM tools, try a different mechanism, or switch to a direct "
    "programmatic approach."
)
SLEEP_POLL_PIVOT_PROMPT = (
    "Detected repeated sleep/poll turns. Wait cleanly in ONE synchronous "
    "command (e.g. `bash(timeout=600)` or `wait <pid>`) or check whether the "
    "background process is stuck/finished instead of polling turn-by-turn."
)
MCP_SCHEMA_ERROR_NUDGE_PROMPT = (  # i18n: ignore model-facing prompt
    "Tool-schema note: an MCP call failed argument validation. Use ONLY the "
    "exact declared schema keys and enum values shown in the schema hint "
    "(never invent *_placeholder or alias names, and never pack multi-key "
    "chords into a single-key field)."
)
SEQUENTIAL_PROBE_BATCH_NUDGE_PROMPT = (  # i18n: ignore model-facing prompt
    "Efficiency tip: 4+ consecutive single-tool execution turns. "
    "When independent edits, shell checks, or Python steps do not depend on "
    "intermediate output, combine related Python steps in one persistent `eval` "
    "cell or batch independent tool calls in parallel."
)
WAIT_CIRCUIT_BREAKER_SOFT_PROMPT = (  # i18n: ignore model-facing prompt
    "Wait-loop guard: >120s cumulative spent in passive waits/refresh polling "
    "on unchanged state. Stop waiting on this view — broaden exploration "
    "immediately (check alternate routes, filters, tabs, pages, or options "
    "directly)."
)
WAIT_CIRCUIT_BREAKER_HARD_PROMPT = (  # i18n: ignore model-facing prompt
    "Wait-loop circuit breaker: >240s spent waiting/polling under an active "
    "wall-time cap. Passive wait/refresh batches are blocked — switch "
    "immediately to alternate routes, tabs, filters, or options instead of "
    "waiting."
)


def autonomous_gui_streak_nudge_prompt(
    streak: int = AUTONOMOUS_GUI_STREAK_NUDGE_STEPS,
) -> str:
    """Compact (~55-token) pure-GUI streak nudge for autonomous runs."""
    return (  # i18n: ignore model-facing prompt
        f"Strategy check ({streak} consecutive GUI steps with stalled screen progress): "
        "batch predictable GUI actions into multi-action calls, or switch to direct "
        "CLI/file/DOM inspection via `bash`, `read`, or `eval` when a non-GUI path exists "
        "(respecting any task rule against API/DOM bypasses — do not wrap GUI click-loops "
        "inside `eval`)."
    )


def _has_workspace_or_shell_tools(tools: Sequence[AgentTool]) -> bool:
    """Return True when ``tools`` includes at least one shell or file workspace tool."""
    return any(
        (tool.name or "").strip().lower() in _WORKSPACE_OR_SHELL_TOOL_NAMES for tool in tools
    )


def autonomous_gui_early_checkpoint_prompt(
    step: int = AUTONOMOUS_GUI_EARLY_CHECKPOINT_STEP,
    *,
    gui_steps: int = AUTONOMOUS_GUI_EARLY_MIN_STEPS,
) -> str:
    """Compact (~55-token) early GUI-runaway efficiency nudge injected at step 40."""
    return (
        f"GUI efficiency check (step {step}): {gui_steps}/{step} steps were GUI clicks. "
        "Batch predictable UI actions per call instead of single-clicking turn-by-turn, "
        "use direct shell/file/DOM/script inspection where faster "
        "(respecting any task rule against programmatic/API/DOM bypasses), and focus "
        "directly on remaining unmet requirements."
    )


def autonomous_checkpoint_prompt(
    step: int,
    *,
    gui_steps: int = 0,
    gui_visually_stalled: bool = True,
) -> str:
    """Compact (~50-65 token) strategic checkpoint for long autonomous runs.

    When GUI/browser actions dominate (``>= 75%`` of steps) and visual progress
    is stalled (or no visual frames were observed), emits a specialized
    GUI-pivot checkpoint citing the exact ``gui_steps/step`` ratio so runaway
    click loops shift to direct shell/CLI/file/DOM/script inspection rather than
    repeating stuck GUI clicks. When screenshots are actively advancing, emits a
    calm progress checkpoint that keeps working GUI paths on track.
    """
    if step > 0 and gui_steps >= AUTONOMOUS_GUI_CHECKPOINT_RATIO * step:
        if not gui_visually_stalled:
            return (
                f"Strategic checkpoint (step {step}): visual progress is active "
                f"({gui_steps}/{step} GUI steps). Stay on your working path, batch "
                "predictable UI steps where safe, focus only on remaining unmet "
                "requirements, verify deliverables, and finish cleanly."
            )
        return (
            f"Strategic checkpoint (step {step}): {gui_steps}/{step} steps have been "
            "GUI/browser actions without finishing. Stop clicking step-by-step — "
            "switch immediately to direct shell/CLI, file, DOM, or script inspection "
            "(respecting any task rule against programmatic/API/DOM bypasses) "
            "to diagnose state or apply remaining changes."
        )
    return (
        f"Strategic checkpoint (step {step}): pause and assess progress against the "
        "original request. If a UI or command loop is not converging, switch to a "
        "direct scripted or programmatic path (respecting any task rule against "
        "programmatic/API/DOM bypasses). Focus only on remaining unmet "
        "requirements, verify deliverables, and finish cleanly."
    )


#: How many times ONE run re-asks the model after a tool call arrived with no
#: NAME at all. ``_model_turn`` drops such calls before anything executes them
#: (a nameless call is wire-illegal, so keeping it killed later requests), and
#: when one was the turn's only output, this budget buys the model the chance
#: to re-issue it knowingly. One nameless call is a stream/decode accident; a
#: model that produces another after two nudges needs an operator, not a third
#: request. Each nudge is one extra model call; the budget is run-scoped like
#: the echo and connectivity retries, because a fresh allowance per turn would
#: re-buy the same diagnosis.
MAX_NAMELESS_CALL_RECOVERIES = 2

#: RE-EXPORTED, NOT DEFINED HERE. The strings and the recogniser live in the
#: import-free ``harness.chrome_prompts`` so a host that only has to RECOGNISE a prompt
#: (``harness.rows``, on every replayed user row) does not import this module and the
#: tool stack behind it. Historical spellings kept: every call site below and every
#: test imports them from here.
NAMELESS_CALL_RECOVERY_PROMPT = _chrome_prompts.NAMELESS_CALL_RECOVERY_PROMPT
WORDLESS_STOP_RECOVERY_PROMPT = _chrome_prompts.WORDLESS_STOP_RECOVERY_PROMPT
NO_PROGRESS_RECOVERY_PROMPT = _chrome_prompts.NO_PROGRESS_RECOVERY_PROMPT
DEGENERATE_STREAM_RECOVERY_PROMPT = _chrome_prompts.DEGENERATE_STREAM_RECOVERY_PROMPT
LENGTH_STOP_RECOVERY_PROMPT = _chrome_prompts.LENGTH_STOP_RECOVERY_PROMPT
CONTINUE_TRUNCATED_ANSWER_PROMPT = _chrome_prompts.CONTINUE_TRUNCATED_ANSWER_PROMPT
CONNECTIVITY_CONTINUATION_PROMPT = _chrome_prompts.CONNECTIVITY_CONTINUATION_PROMPT
CONNECTIVITY_TOOL_CALL_CONTINUATION_PROMPT = (
    _chrome_prompts.CONNECTIVITY_TOOL_CALL_CONTINUATION_PROMPT
)
_TOOL_CALL_INSTRUCTION_HEAD = _chrome_prompts._TOOL_CALL_INSTRUCTION_HEAD
_TOOL_CALL_INSTRUCTION_TAIL = _chrome_prompts._TOOL_CALL_INSTRUCTION_TAIL
_is_continuation_tool_list = _chrome_prompts._is_continuation_tool_list
is_connectivity_continuation_instruction = _chrome_prompts.is_connectivity_continuation_instruction


#: How many times an EMPTY ``length`` truncation (no text, no tool calls — the
#: reasoning model that spent its whole output budget thinking) is retried one
#: effort rung lower before the turn ends the ordinary way. Two covers the
#: observed failure shape (a high rung, then the rung below it also silent)
#: without burning the user's quota on a model that cannot answer today.
MAX_EMPTY_TRUNCATION_RETRIES = 2

#: How many times ONE run will re-ask a model whose turn ended with NO text
#: and NO tool calls on a clean ``stop`` — a WORDLESS STOP. Distinct from the
#: empty ``length`` truncation above: that turn was cut off at the output
#: limit and has a retreat (a lower effort rung); this turn was not cut off at
#: any limit -- the model simply returned nothing, so no setting exists to
#: retreat to and the re-ask carries the one fact only this layer knows: the
#: message arrived empty. Measured 2026-10-14 on the OSWorld arm 325633a: a
#: blank terminal message (the measured shape was a bare newline of text and
#: no calls) ended a 163-step episode ``agent_stop``/``empty-message`` with
#: the episode's partial work unclaimed.
#:
#: ONE: a second wordless stop in the same run is the model's answer, not an
#: accident, and ends the turn the ordinary way. Run-scoped like every sibling
#: recovery (the echo, connectivity and nameless budgets), because a fresh
#: allowance per turn would re-buy the same diagnosis. Each re-ask is one
#: extra model call.
MAX_WORDLESS_STOP_RECOVERIES = 1

#: How many times the SAME request is re-issued after a PROVIDER-EMPTY response:
#: a clean ``stop`` on which the provider sent no content of any kind -- no text,
#: no call, no reasoning, no output tokens (``provider_empty.is_provider_empty``). The
#: wordless-stop re-ask above cannot tell that from a model that thought and
#: said nothing, and its prompt ("your last message arrived with no text") asks
#: a model to account for a message it never wrote; the remedy for a provider
#: that sent nothing is to ask the provider again, unchanged.
#:
#: ONE, and CONSECUTIVE: a second provider-empty response on the re-issued
#: request ends the turn as a named failure (model and time) rather than falling
#: through to the re-ask. Unlike the run-scoped budgets around it the count
#: resets on any turn that is not provider-empty -- a healthy turn between two
#: blips proves the provider recovered, so each blip earns its own single retry
#: and a long run is not failed by its second unrelated one. The cost is bounded
#: by that: every retry is one extra call, and it is only ever followed by real
#: progress or by the end of the turn. Not a ``RetrySettings`` knob: those govern
#: transport errors (``providers.failover``), and this response was a success.
MAX_EMPTY_PROVIDER_RETRIES = 1

#: The one notice on the first retry. Names the cause (the PROVIDER sent nothing)
#: so it cannot be read as the wordless re-ask's "the model's reply arrived empty".
EMPTY_PROVIDER_RETRY_NOTICE_TEXT = (
    "the provider sent an empty response (no text, no tool calls, no reasoning) — "
    "re-sending the same request once"
)


#: How many times ONE run re-asks a model whose turn was cut off at the output
#: limit with nothing visible, on a model with NO cheaper effort rung to retreat
#: to — the router's ``auto`` sentinel (the level is delegated, so nothing sits
#: below it), or a ladder already at its cheapest real rung. DISTINCT from
#: ``MAX_EMPTY_TRUNCATION_RETRIES`` above: that budget buys a
#: RETREAT (one rung lower, where the budget goes to output instead of thought),
#: and here no rung exists to buy — the turn simply
#: ended, having produced NOTHING, and the child settled looking finished. That
#: is the measured fleet shape this budget is for: 281 ``length`` stops across
#: ~173 sessions, 149 of them silent, 141 on ``radient/auto``, 138 with
#: ``output_tokens == reasoning_tokens == 8192``; 140 of the silent stops sat
#: inside 91 of 3320 child sessions, which is the cost this arm exists to remove.
#:
#: ONE: a single re-ask states the one fact only this layer knows (the turn was
#: cut off, not finished) and gives the model a chance to produce its next action
#: in smaller pieces. A SECOND silent length turn in the same run is the model's
#: answer about this budget, not an accident, and ends the run NAMED rather than
#: bare (``incidents.OUTPUT_LIMIT_CAUSE``) so a parent reads "cut off" and not
#: "finished". Run-scoped like every sibling recovery (the wordless, echo,
#: connectivity and nameless budgets): a fresh allowance per turn would re-buy
#: the same diagnosis.
MAX_LENGTH_SILENT_RECOVERIES = 1

#: How many times ONE run re-asks after the in-stream degeneration guard
#: (``harness.degeneration``) cut a response that had become one passage
#: repeated verbatim. DISTINCT from the two budgets above, and deliberately not
#: drawn from them: those buy a cheaper effort rung or a plain re-ask, and the
#: measured loop (2026-10-26, three consecutive 131,072-token turns, see the
#: guard's module docstring) recurred identically on BOTH lower-effort retries,
#: so neither move addresses it. This re-ask keeps the effort and changes the
#: request instead: the looping turn is dropped and
#: ``DEGENERATE_STREAM_RECOVERY_PROMPT`` is appended.
#:
#: TWO: one loop can be bad luck in sampling, and the steer is cheap -- the guard
#: stops each loop after ~10 KB rather than the full budget. A THIRD loop in the
#: same run is the model's steady state on this context, and the run ends NAMED
#: with an error that says so rather than paying for more. Run-scoped like every
#: sibling recovery: a fresh allowance per turn would re-buy the same diagnosis.
MAX_DEGENERATE_STREAM_RECOVERIES = 2

#: How many times ONE run continues an answer that the output limit cut off
#: mid-prose. A prose truncation is the one length end the loop deliberately did
#: NOT continue -- the reader was expected to ask -- and for an interactive
#: session that is right. For a delegated CHILD it is the exact failure the
#: operator reported: the deliverable IS that message (a review verdict, a QA
#: report, a handoff), it arrives cut, and the only actor left is a parent that
#: pays a resume to get the rest. ONE continuation finishes the answer in place;
#: a second truncation ends the run NAMED (``incidents.OUTPUT_LIMIT_CAUSE``)
#: rather than bare, so a cut PURE-PROSE deliverable can never be read as a
#: finished one. Gated by ``LoopConfig.continue_truncated_answer`` (children
#: only): an interactive session keeps today's notice-and-end behaviour. A
#: text+call turn is deliberately NOT this arm's: its call is re-asked by the
#: call arm, and this one does not claim its prose remainder is recovered
#: (agent review round 1, M-1).
MAX_TRUNCATED_ANSWER_CONTINUATIONS = 1


#: How many times ONE run will continue a turn that the network cut short —
#: the laptop closed at home and opened at work, which is minutes of no route
#: to anywhere.
#:
#: The provider layer already waits that reconnect out patiently
#: (``CONNECTIVITY_MAX_RETRIES`` = 15 attempts against the SAME target, a 60s
#: cap). This is the outer budget for the case that wait was not enough, and it
#: is deliberately small: each continuation buys another full patient wait.
#:
#: MEASURED, not estimated, by summing the real delay function over the jitter:
#: one patient wait averages ~7.9 min, so the initial attempt plus three
#: continuations tolerates ~32 min of outage (~29-34 min across the jitter
#: range) — past any plausible commute — while staying bounded, because a
#: genuinely dead network has to surface an error rather than pin the session in
#: a silent retry forever.
#:
#: Only a cut the provider layer certifies as RESUMABLE is continued, and there
#: are two families today. A CONNECTIVITY loss, where the machine is offline:
#: nothing was wrong with the request, the credential or the provider, so
#: re-asking is the whole fix. And an AGGREGATOR's in-band report that one of
#: its UPSTREAM hosts died mid-stream (``is_aggregator_upstream_stream_failure``):
#: a gateway is a router, so the next attempt is served by another of its hosts
#: — re-issuing the turn IS the failover, rather than a pass dying while it
#: holds a half-composed tool call.
#:
#: Everything else stays terminal exactly as before, and the distinction is the
#: one both predicates are built on: the provider DID answer about the request
#: it was given — a first-party 5xx, or a refusal, 4xx or in-band — so replaying
#: that turn would re-bill it while hiding a failure the user needs to see.
MAX_CONNECTIVITY_CONTINUATIONS = 3

#: The fault-only recovery window for the interrupted-end class (a bare
#: ``error`` finish): milliseconds of wall clock in which the run may keep
#: re-asking after its FIRST eligible fault, intersected with the caller's
#: ``LoopConfig.deadline`` when one exists. It bounds the harness's own
#: patience -- an engineering choice, not an OSWorld or task limit -- so a
#: provider that keeps ending streams wordlessly cannot be re-asked around
#: the loop's other clocks. It is armed ONLY after the first eligible fault;
#: the ordinary path never starts a timer.
INTERRUPTED_RECOVERY_WINDOW_MS = 600_000.0


def _continuation_instruction(*, resumable_text: bool, interrupted: list[ToolCall]) -> str:
    """The instruction appended to an interrupted turn, shaped to the cut."""
    # Both halves are independent, because the two cuts are: the interruption can
    # land in prose, inside a tool call, or — the incident's shape — in prose with
    # a call already being dictated. The prose half is added only when there is
    # partial prose to continue (this is the same view of "text" the serializer
    # takes; the whitespace-only guard in the continuation branch is what keeps
    # the two from disagreeing), and the call half only when a call was cut off.
    #
    # A turn that has NEITHER is re-asked whole rather than continued, so it never
    # reaches here: with nothing committed to history there is no partial answer
    # to refer to and the retry is a clean re-ask.
    parts: list[str] = []
    if resumable_text:
        parts.append(CONNECTIVITY_CONTINUATION_PROMPT)
    if interrupted:
        tools = ", ".join(sorted({call.name for call in interrupted}))
        parts.append(CONNECTIVITY_TOOL_CALL_CONTINUATION_PROMPT.format(tools=tools))
    return " ".join(parts)


# How the loop recognises "this DeepSeek thinking-mode request never carried the
# reasoning back": matched on the provider's OWN words (it arrives as a plain 400
# beside every other malformed-request refusal, and is classified as one), using
# the markers defined in ``local_operator.incidents`` and imported rather than
# re-spelled here. The classifier that names the refusal for the USER and the
# gate below that decides whether to RETRY it are answering the same question,
# and while each held a private copy they combined the two halves differently
# (this one requiring both, the rule only one) -- so a 429 body quoting the field
# name and the legacy rows' "unsupported field" 400 were both reported to the
# user as our own recovery having failed.

#: Turns this RUN has re-sent with the reasoning echo FILLED after such a
#: refusal. One, not more: the fill is a property of the request shape, so a
#: second identical attempt would spend a call to be told the same thing.
MAX_REASONING_ECHO_FILL_RETRIES = 1

#: Turns this RUN has retried after such a refusal with thinking turned OFF.
#: One, not more, and SEPARATE from the fill budget above: a route can need the
#: echo and still refuse (or refuse for a second reason), and the retreat is
#: what recovers the ones where the echo alone was not the whole story. The
#: separate counters are what keep "one of each" true without letting either
#: alone loop.
MAX_REASONING_ECHO_RETRIES = 1


def _describe_stream_failure(exc: BaseException) -> str:
    """The diagnosable text for a stream that raised, attribution included."""
    # Used for the LOG line, not for ``AgentEndEvent.error``: that field is read
    # by ``incidents.classify_incident`` and stays the kind label plus the
    # provider's own words. A log reader needs one sentence that names the model
    # that actually failed, because the log has no sidebar, no incident card and
    # no session model to fall back on — which is how a log line about an OpenAI
    # refusal came to be read as Anthropic's problem.
    #
    # ``ProviderError.describe()`` writes that sentence and then repeats
    # ``str(exc)`` — the kind, the status and the provider's words — UNCHANGED.
    # Read through ``getattr`` because this module does not import ``providers``
    # (the loop is deliberately downstream of it); a plain ``httpx`` error or a
    # tool defect takes the old ``str()`` path untouched.
    describe = getattr(exc, "describe", None)
    if callable(describe):
        return str(describe())
    return str(exc)


def _is_reasoning_echo_rejection(error: str | None) -> bool:
    """Did the provider refuse this request for a missing reasoning echo?"""
    if not error:
        return False
    text = error.lower()
    return all(marker in text for marker in REASONING_ECHO_MARKERS)


def _thinking_off_effort(model: "ModelSpec") -> str | None:
    """The ladder rung that switches thinking OFF for a model that supports it."""
    # ``None`` when the model's ladder has no such rung, or when it is already on
    # it -- a retry that cannot change the body is a wasted provider call, so the
    # caller ends the turn instead. Reading the rung off the model's own ladder
    # rather than inventing a wire key keeps this loop free of provider knowledge:
    # the effort levels are shared vocabulary and each client spells the off state
    # its own way (the DeepSeek chat body renders ``thinking: {"type":
    # "disabled"}`` from it).
    ladder = list(model.reasoning_efforts)
    if "none" not in ladder or model.reasoning_effort == "none":
        return None
    return "none"


def _lower_effort(model: "ModelSpec") -> str | None:
    """The effort one rung below ``model.reasoning_effort`` on its own ladder."""
    # ``None`` when the model has no ladder or already runs at its bottom rung:
    # there is no cheaper setting to retry at, and a retry at the SAME effort
    # would reproduce the same silent truncation, so the caller ends the turn
    # instead.
    #
    # The ``auto`` SENTINEL sits at index 0 of the Radient router ladder
    # (``configure.ROUTER_EFFORT_LADDERS``), so from ``auto`` this returns ``None``
    # -- a DELIBERATE choice, not an accident of placement. ``auto`` is not a
    # depth: it delegates the level to the server, so there is no rung below it to
    # retreat to, and inventing one (dropping to ``low``) would put a level on the
    # wire the user never chose while the band still read ``auto``. Declining the
    # retreat ends the truncated turn with the loop's own notice, which is the
    # honest frame. A caller that wants a cheaper retry from ``auto`` must first
    # pick a real rung with ``/effort``.
    ladder = list(model.reasoning_efforts)
    current = model.reasoning_effort
    if not ladder or current is None or current not in ladder:
        return None
    # The cheapest REAL rung strictly below the current one. `real_rungs` owns
    # the "what does this ladder rank" rule so this and the eval runner's
    # `_one_rung_lower` cannot drift (round-2 review R2-1/R2-4).
    rungs = real_rungs(ladder)
    if current not in rungs:
        return None
    index = rungs.index(current)
    return rungs[index - 1] if index > 0 else None


def _graceful_cancel_requested(config: LoopConfig) -> bool:
    """Has a supervisor asked the loop to stop at the next safe boundary?"""
    # Read at EVERY next-model safe point, not just the post-response boundary:
    # the post-tool boundary AND each recovery decision that would otherwise
    # spend another provider request on this turn (the nameless-call re-ask, the
    # empty-truncation retreat). Those recoveries exist to keep a turn alive;
    # the one thing they must never do is outlive the caller's stop -- a
    # recovery firing here while the flag was set spent request N+1 AFTER the
    # cancel landed on request N, which is the leak reported from the QA
    # step-boundary matrix (a nameless call on the Nth request was re-asked and
    # paid for with a third request the caller's budget never admitted).
    #
    # Asked as one helper because the dangerous rule is the same at every site:
    # a broken host hook must degrade to "no cancel" and never strand a turn
    # (see the boundary's own note). A copied try/except is how one site ends up
    # raising where another swallows, so every caller shares this reading.
    if config.graceful_cancel_requested is None:
        return False
    try:
        return bool(config.graceful_cancel_requested())
    except Exception:  # noqa: BLE001
        return False


# How long the batch waits for tools to unwind after an ABORT before it stops
# waiting and settles the turn anyway. An abort is a user pressing Esc, so the
# turn must end on a human timescale; a tool whose cleanup is slower than this
# (a process group refusing to die) keeps unwinding in the background while the
# turn it belonged to is already over.
ABORT_DRAIN_TIMEOUT_S = 2.0

_QueueItemT = TypeVar("_QueueItemT")


async def _get_before_timeout(queue: asyncio.Queue[_QueueItemT], timeout: float) -> _QueueItemT:
    """Get one queue item before ``timeout`` without losing a boundary item."""
    # The timeout and a queue delivery can become ready in the same event-loop
    # turn. ``wait_for(queue.get())`` may report the timeout after the getter has
    # already dequeued an item, orphaning that event from both this drain and its
    # final queue flush. Racing explicit tasks lets delivery win every tie; if the
    # timer wins alone, the getter is cancelled and joined before control returns,
    # so it cannot consume a later item in the background.
    #
    # THE INVARIANT, on every exit path including the caller being cancelled: an
    # item this call took off the queue is either returned to the caller or put
    # back. Nothing is consumed and dropped. The first version of this helper held
    # only the timeout half of that promise, which made it a silent behavioural
    # divergence from the ``wait_for`` it replaced — ``wait_for`` never touches an
    # already-completed getter, so a caller cancelled in the delivery turn left
    # the item in the queue, while this helper's cleanup discarded it (R1-1, agent
    # review round 1). In a helper whose entire reason to exist is event loss at a
    # cancellation boundary, only the full invariant is worth stating.
    #
    # A reclaimed item returns at the TAIL. The promise is that it is still in the
    # queue for the next reader, not that FIFO order survives a cancelled read;
    # the abort drain that calls this abandons the queue on that path anyway.
    getter = asyncio.create_task(queue.get())
    timer = asyncio.create_task(asyncio.sleep(timeout))

    def reclaim() -> None:
        """Hand back an item the getter dequeued that no caller will receive.

        A completed, uncancelled getter is the ONLY shape that can strand an
        item: ``Queue.get`` removes nothing until its task has run to
        completion, and a getter cancelled while still suspended re-wakes the
        next waiter on its way out, so the item never left the queue.
        """
        if getter.done() and not getter.cancelled() and getter.exception() is None:
            queue.put_nowait(getter.result())

    # Decided INSIDE the try, because the cleanup below runs before any return
    # and has to know whether a dequeued item is still on its way to the caller
    # or has been stranded. Computing it after the fact would reclaim the item
    # on the success path too, handing the caller a copy that is also back in
    # the queue. ``not cancelled`` rather than a result check so a getter that
    # somehow failed re-raises its own exception below, as ``wait_for`` did.
    delivered = False
    try:
        await asyncio.wait({getter, timer}, return_when=asyncio.FIRST_COMPLETED)
        delivered = getter.done() and not getter.cancelled()
    finally:
        # Stop both contestants SYNCHRONOUSLY, before any await in this block.
        # A join is a suspension point, so a contestant still running while we
        # are parked in one could take a further item off the queue.
        for task in (getter, timer):
            if not task.done():
                task.cancel()
        # A caller cancelled during ``wait`` lands here with ``delivered``
        # still False and the getter possibly already holding an item nobody
        # will receive. Hand it back before the joins, since a join is also
        # where a pending cancellation gets delivered and the rest of this
        # block skipped. On the timeout path the getter is still suspended and
        # holds nothing, so ``reclaim`` is a no-op.
        if not delivered:
            reclaim()
        try:
            for task in (getter, timer):
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        except BaseException:
            # Cancelled DURING the join, after the success path below was
            # already committed to returning this item. The joins are the only
            # awaits between taking the item and the caller receiving it, so
            # this is the last window in which the item can be stranded.
            if delivered:
                reclaim()
            raise

    if delivered:
        return getter.result()
    raise TimeoutError


def _describe_call(
    describe: ApprovalDescribeFn,
    arguments: dict[str, Any],
    cwd: str,
    context: ToolContext | None,
) -> str:
    """Call a describer, handing it the turn's context only if it asks for one."""
    # Opt-in by PARAMETER NAME, the way ``harness/approval.py`` resolves a gate's
    # ``job_id``: every describer that takes ``(args, cwd)`` — which is all of them
    # but the path one — is called exactly as before, while a describer that also
    # declares ``context`` receives it. Counting parameters would be wrong in both
    # directions (a ``*args`` describer would be handed an argument it cannot
    # name, and a keyword-only third parameter would be missed), and the reason a
    # describer needs the context at all is that some targets have no path to name
    # without the session's roots: ``scratchpad://perf.md`` resolves to a file
    # under the session directory, and an approval prompt that cannot name it is
    # asking a person to authorise a file it will not show them.
    try:
        parameters = inspect.signature(describe).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "context" not in parameters:
        return describe(arguments, cwd)
    wide = cast("Callable[..., str]", describe)
    return wide(arguments, cwd, context=context)


def _consume_claim(claimed: Counter[str], call_id: str) -> bool:
    """Spend one suppression owed for ``call_id``; say whether there was one."""
    # Module level, and named, so a test can exercise THIS rule rather than a
    # retyped copy of it. The branch it serves is unreachable today (the
    # source-side guard in ``park`` removes the collision it defends against), so
    # no behavioural test can reach it — which is exactly why the rule needs a
    # handle a unit test can hold (R7-3, agent review round 7).
    #
    # COUNTING, not membership, is the whole point. Call ids are not unique within
    # a batch: a duplicate id yields one slot that started and one that did not,
    # and matching by id suppressed the started call's genuine end event along
    # with its twin's parked one (R5-1). Spending one claim per event leaves
    # exactly the right number, and the events are identical to a consumer, so
    # which one survives does not matter.
    if not claimed.get(call_id, 0):
        return False
    claimed[call_id] -= 1
    return True


@dataclass
class _OneTurnSecretLease:
    """Run-local ownership of one native tool's one-request value.

    ``template`` is a SAFE request dump with timing/retry normalization only. It
    never contains the raw value. The redaction token belongs to this lease alone
    and is released on request expiry or unconditional run cleanup.
    """

    value: SecretStr
    template: tuple[Any, ...] | None = None
    redaction_token: str | None = None


@dataclass
class LoopContext:
    """Mutable host context the loop reads and extends.

    ``system_blocks`` is an ordered LIST (providers place cache breakpoints
    per block); ``messages`` is the live transcript; ``tools`` is the current
    inventory. ``tool_context`` is handed to every ``tool.execute`` call.
    """

    system_blocks: list[str] = field(default_factory=list)
    messages: list[AgentMessage] = field(default_factory=list)
    tools: list[AgentTool] = field(default_factory=list)
    tool_context: ToolContext | None = None
    # R3-1: the ORIGINAL arguments of every call the loop actually dispatched,
    # keyed by ``tool_call_id``. ``messages`` cannot serve this: the assistant
    # turn the loop stores there is the SCRUBBED copy (``_scrub_history_
    # arguments``), kept for persistence/replay, while the tool that ran saw
    # the ORIGINAL -- so a guard reading the arguments back out of ``messages``
    # is handed a different string than the reader resolved. Recorded at the
    # dispatch point and consumed (popped) where the result is redacted one step
    # later -- ``_call_arguments`` on the native path, the eval bridge's own pop
    # for a nested call -- and popped again on the CANCELLATION path, where no
    # result is ever redacted: without that second pop a long session would
    # retain every cancelled call's arguments (a ``write`` carries whole file
    # contents), and a later call reusing the id would consume a stale record.
    original_call_args: dict[str, dict[str, Any]] = field(default_factory=dict)
    # R3-2 / R4-1 / R5: the guard-area exemption verdict of every call, keyed by
    # ``tool_call_id`` -- the SAME key and the same record/consume shape as
    # ``original_call_args`` above, but NOT written at this end: the READER writes
    # it, through ``ToolContext.record_resolved_path``, at the resolution it is
    # about to open (``_exempt_verdict_recorder`` files it here). Every other
    # resolution is a second MOMENT as well as a second input, and that is the
    # defect three rounds in a row narrowed: re-derived at redaction, a tool
    # BATCH's mutation (``read <path>`` plus ``bash ln -sfn``) always landed
    # first; computed at dispatch, the reader's own resolution still came later,
    # and a link moved in that gap cleared the escalation for bytes taken from a
    # file the exemption does not cover. Consumed (popped) by BOTH redaction
    # sites -- the native ``_append_results`` path and the eval bridge, which hands
    # the popped value to ``_redact_content`` -- and popped on cancellation, so it
    # does not outlive the result it belongs to.
    exempt_source_verdicts: dict[str, bool] = field(default_factory=dict)
    # Never checkpointed or copied to a child. The fixed receipt is already in
    # ``messages``; these leases are the only route back to a provider-bound value.
    one_turn_secret_leases: dict[str, _OneTurnSecretLease] = field(default_factory=dict)
    # Sticky until the run boundary even if every lease expires earlier: the raw
    # executor-argument map must not become a subsequent-turn back channel.
    one_turn_secret_run_active: bool = False
    # SDK-owned; never checkpointed, replayed or copied to a delegated child.
    condition_public_evidence: (
        Callable[
            [ToolResult, list[Content], dict[str, Any], Callable[[str], str], AbortSignal | None],
            Awaitable[list[Content]],
        ]
        | None
    ) = None
    # Invocation-local dispatch evidence, NEVER reconstructed from eval repr,
    # persisted details or peer display certificates. Session owns acceptance.
    quiet_request_roots: set[str] = field(default_factory=set)
    quiet_request_failed: bool = False
    quiet_candidate: bool = False
    # Only the plan guard sets this. Coalesce a whole batch, including nested calls,
    # without trusting result text or retaining any part of a refused value.
    memory_write_refused: bool = False
    # Mirrors ``_NoProgressGuard.gui_visually_stalled`` after each batch so
    # ``Session._consume_scoped_budget_wrapup_notice`` gates its GUI-thrash
    # advisory on genuine visual stagnation (defaults True for text-only loops).
    gui_visually_stalled: bool = True


@dataclass
class _PlannedCall:
    """One resolved tool call: either ready to run or pre-failed.

    ``args`` is what the tool actually receives; ``intent`` is the model's
    narration lifted out of it. They are separate fields because they are
    separate claims — the card shows the command, the working line shows what
    the model said it was doing, and when those disagree the transcript has
    to show the disagreement rather than hide it behind one string.
    """

    call: ToolCall
    tool: AgentTool | None = None
    args: dict[str, Any] = field(default_factory=dict)
    failure: ToolResult | None = None  # resolution/validation/approval failure
    intent: str | None = None
    # The model's ``i`` exactly as it arrived, before ``intent``'s length cut.
    # Kept ONLY for the copy that leaves the process (``ToolNarration``): that
    # copy must be redacted whole before it is cut, or a secret straddling the
    # cut keeps a readable head. Never rendered and never journaled.
    intent_source: str | None = None
    quiet_root_id: str = ""
    quiet_final_root: bool = False
    # None means the tool has not declared independently lockable resources.
    # An empty tuple is a valid declaration of no exclusive resources.
    resources: tuple[str, ...] | None = None
    removal_paths: dict[str, bool] = field(default_factory=dict, repr=False)
    recursive_removals: set[str] = field(default_factory=set, repr=False)
    eval_removal_cwd: tuple[str, str, float] | None = field(default=None, repr=False)
    # A skipped/failed-open checkpoint and an enabled check that allowed the
    # call both return None. Only the latter belongs in the safety denominator.
    guard_checked: bool = field(default=False, repr=False, compare=False)
    gui_wait_clamp_notice: str | None = field(default=None, repr=False)
    gui_wait_effective_s: float | None = field(default=None, repr=False)


#: Appended to a bash TIMEOUT whose command the guardrail classified as
#: destructive. In the 2026-11-04 incident the timeout killed a recursive delete
#: midway and the agent retried as if nothing had happened.
DESTRUCTIVE_TIMEOUT_NOTE = "Command killed mid-run — verify what changed before retrying."


def _plan_guard_creations(tool_name: str, args: Any, tool_context: Any) -> Any:
    """Snapshot what a bash call may create, for the guardrail's creation ledger."""
    # WHY HERE. The ledger (``guardrails/provenance.py``) lets a session delete
    # the directories it made itself without a judge; "made itself" is only
    # provable around the real execution, so the loop snapshots the candidates
    # just before ``tool.execute`` and records the survivors just after. Never
    # raises and never delays a call it cannot parse: provenance is an
    # optimisation of the guard, not a gate.
    if tool_name != "bash" or not isinstance(args, Mapping):
        return None
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        return None
    try:
        from local_operator.guardrails.provenance import plan_creations
        from local_operator.tools.builtin import bash_guard_environment

        env, _scratchpad = bash_guard_environment(tool_context)
        cwd = (getattr(tool_context, "cwd", None) if tool_context is not None else None) or (
            os.getcwd()
        )
        return plan_creations(command, cwd=cwd, env=env)
    except Exception:  # noqa: BLE001 — the ledger never fails a call
        logger.debug("guardrail creation snapshot failed", exc_info=True)
        return None


def _commit_guard_creations(pending: Any, tool_context: Any) -> None:
    try:
        from local_operator.guardrails.provenance import commit_creations
        from local_operator.tools.builtin import bash_guard_environment

        env, scratchpad = bash_guard_environment(tool_context)
        commit_creations(
            pending,
            session_id=str(getattr(tool_context, "session_id", "") or ""),
            ancestors=tuple(getattr(tool_context, "ancestor_session_ids", ()) or ()),
            env=env,
            scratchpad=scratchpad,
        )
    except Exception:  # noqa: BLE001 — the ledger never fails a call
        logger.debug("guardrail creation record failed", exc_info=True)


#: Keeps fallback settle waiters alive on hosts without ``spawn_background``.
_GUARD_CREATION_SETTLE_TASKS: set[asyncio.Task[Any]] = set()


def _defer_guard_creations(pending: Any, tool_context: Any, result: Any) -> bool:
    """Commit a background bash call's planned creations once its job settles."""
    # ``background=True`` returns a job id before the detached process starts, so
    # the ordinary commit immediately after ``tool.execute`` finds no directory
    # yet and the ledger silently loses the creator's ownership.  Wait for the
    # job manager's settled event instead; cancelled or failed jobs still record
    # only directories that exist when they settle.
    try:
        details = getattr(result, "details", None)
        if not isinstance(details, Mapping):
            return False
        job_id = details.get("job_id")
        if not details.get("backgrounded") or not isinstance(job_id, str):
            return False
        jobs = getattr(tool_context, "jobs", None)
        settled_event = getattr(jobs, "settled_event", None)
        if not callable(settled_event):
            return False
        event = settled_event(job_id)
        if not isinstance(event, asyncio.Event):
            return False
        if event.is_set():
            _commit_guard_creations(pending, tool_context)
            return True

        async def _commit_when_settled() -> None:
            try:
                await event.wait()
            except Exception:  # noqa: BLE001 — optional wait must not break the tool
                logger.debug("background creation waiter failed", exc_info=True)
                return
            _commit_guard_creations(pending, tool_context)

        spawn = getattr(tool_context, "spawn_background", None)
        if callable(spawn):
            coro = _commit_when_settled()
            try:
                spawn(coro)
            except Exception:  # noqa: BLE001 — keep the ledger best-effort
                coro.close()
                logger.debug("background creation waiter unavailable", exc_info=True)
                return False
            return True
        task = asyncio.create_task(_commit_when_settled())
        _GUARD_CREATION_SETTLE_TASKS.add(task)
        task.add_done_callback(_GUARD_CREATION_SETTLE_TASKS.discard)
        return True
    except Exception:  # noqa: BLE001 — optional settlement must never fail the tool
        logger.debug("background creation deferral unavailable", exc_info=True)
        return False


def _plan_guard_removals(item: _PlannedCall) -> tuple[Observation, ...]:
    try:
        from local_operator.guardrails.removals import snapshot

        return snapshot(item.removal_paths, item.recursive_removals)
    except Exception:  # noqa: BLE001 — audit failure does not change the guard's verdict
        logger.warning("removal audit snapshot unavailable", exc_info=True)
        return ()


def _commit_guard_removals(
    token: str | None,
    pending: tuple[Observation, ...],
    item: _PlannedCall,
    ctx: ToolContext,
    guard: Any,
) -> None:
    try:
        from local_operator.guardrails.removals import commit
        from local_operator.secrets.runtime import scrub

        label = ctx.job_label
        commit(
            token,
            pending,
            source=item.call.name,
            guard_decision=(
                "allow:" + guard.risk
                if guard is not None and guard.risk
                else "allow" if guard is not None else "not_applicable"
            ),
            acting_session=ctx.session_id or None,
            subagent_label=label if label and scrub(label) == label else None,
        )
    except Exception:  # noqa: BLE001 — do not turn an actual removal into a failed tool call
        logger.warning("removal audit record unavailable", exc_info=True)


def _annotate_guarded_result(result: ToolResult, guard: Any) -> ToolResult:
    """Fold a non-blocking guard outcome into the result the tool returned."""
    notes: list[str] = []
    first = next((c.text for c in result.content if isinstance(c, TextContent)), "")
    if getattr(guard, "destructive", False) and first.startswith("TIMEOUT after"):
        notes.append(DESTRUCTIVE_TIMEOUT_NOTE)
    notes.extend(getattr(guard, "warnings", ()) or ())
    if not notes:
        return result
    return result.model_copy(
        update={"content": [*result.content, TextContent(text="\n".join(notes))]}
    )


async def _run_before_tool_execute_hook(tool_context: Any, item: _PlannedCall) -> None:
    """Run an optional host ``before_tool_execute`` callback before tool execution.

    ``queue.put(start_event)`` on an unbounded asyncio queue completes without
    suspending, so without an explicit await at the execution boundary a fast
    tool body with no internal ``await`` can finish writing files before the
    session's event consumer drains ``tool_execution_start``. Running inline
    inside ``_runner_result`` immediately before ``tool.execute`` (after
    approval, guardrail and ``tool_gate`` gates) makes pre-execution provenance
    capture exact and free of pre-approval races. Never raises into the runner.
    """
    hook = getattr(tool_context, "before_tool_execute", None) if tool_context is not None else None
    if hook is None:
        return
    try:
        res = hook(
            item.call.id,
            item.tool.name if item.tool is not None else item.call.name,
            item.args if item.args is not None else item.call.arguments,
        )
        if inspect.isawaitable(res):
            await res
    except Exception:  # noqa: BLE001 — provenance hooks never fail tool execution
        logger.debug("before_tool_execute hook failed", exc_info=True)


def _tool_start_event(
    *,
    tool_call_id: str,
    tool_name: str,
    args: dict[str, Any] | None,
    intent: str | None,
    redact: Callable[[str], str] | None = None,
) -> ToolExecutionStartEvent:
    """Build a ``tool_execution_start`` stamped with WHEN the call began."""
    # One factory for the three sites that dispatch a tool — the parallel
    # ``runner``, its ``interruptible_runner`` sibling and the eval bridge —
    # because the stamp is the only thing a late-attaching viewer can seed a
    # live row's clock from, and a site that forgot it would leave that row
    # counting from the switch. Nothing else in this file would notice the
    # drift, so the three sites deliberately do not hold three copies of the
    # construction.
    #
    # Stamped with ``time.time()``, not ``time.monotonic()``, because the value
    # crosses a process boundary: ``live_events`` is serialized onto the attach
    # wire, where a monotonic reading means nothing. It deliberately does NOT
    # cross the durable boundary — ``FrontendSessionState.checkpoint()`` strips
    # the folded map — so this stamp reaches an ATTACHING viewer and never a
    # resumed session; a reader must not look for it as durable state.
    # Readers convert the AGE once and tick on their own monotonic clock (see
    # ``ToolCard.restore``), so a system-clock adjustment after the seed cannot
    # move a counter that is already running.
    if redact is not None:
        # Secret-active execution still needs raw arguments privately, but this
        # event is serialized into live attach/UI state. Failure drops optional
        # card detail rather than publishing an unscrubbed second carrier.
        try:
            args, _ = _scrub_argument_value(args, redact)
            intent = redact(intent) if intent else intent
        except Exception as exc:
            logger.warning("one-turn secret tool-start scrub failed: %s", type(exc).__name__)
            args = {}
            intent = None
    if tool_name in ("read", "write", "edit", "memory"):
        from local_operator.memory_privacy import retained_arguments

        args, _, masked = retained_arguments(tool_name, args)
        if masked:
            intent = "Inspecting scoped memory"
    return ToolExecutionStartEvent(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        args=args or {},
        intent=intent,
        started_at_epoch=time.time(),
    )


def _batches_shared(item: _PlannedCall) -> bool:
    """Whether this call may run alongside its neighbours in one batch."""
    # An unresolved or pre-failed call counts as shared: it never executes, so
    # it cannot conflict with anything. Only a resolved ``exclusive`` tool
    # forces a batch of one.
    return (
        item.failure is not None
        or item.tool is None
        or item.tool.concurrency == "shared"
        or item.resources is not None
    )


_WaveKind = Literal["read", "write", "exec", "orchestration", "mcp", "other"]

# Pure read-only builtins whose execution never mutates workspace/external
# state, so contiguous calls can always fan out in the same wave.
_READ_ONLY_TOOL_NAMES: frozenset[str] = (
    frozenset(
        {
            "read",
            "glob",
            "grep",
            "read_variable",
            "list_variables",
            "jobs",
            "lsp",
            "web_search",
            "web_fetch",
            "web_read",
            "public_copy",
            "video_status",
            "music_status",
        }
    )
    | PUBLIC_COPY_TOOLS
)
_FILE_MUTATION_TOOL_NAMES: frozenset[str] = frozenset({"write", "edit"})
_EXEC_TOOL_NAMES: frozenset[str] = frozenset({"bash", "eval"})
_ORCHESTRATION_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "task",
        "todo",
        "wait",
        "hub",
        "notify",
        "ask",
        "ask_withdraw",
        "no_reply",
        "wake",
        "monitor",
        "patience",
        "send",
    }
)
_WRITE_PATH_ARG_KEYS: tuple[str, ...] = ("path", "file_path", "target_path")


@dataclass(frozen=True)
class _ToolWaveClass:
    """Dependency classification of one runnable call for intra-batch wave barriers."""

    kind: _WaveKind
    write_keys: frozenset[str] | None = None
    mcp_server: str | None = None


def _is_explicitly_read_only(tool: AgentTool | None) -> bool:
    """Whether tool metadata explicitly declares read-only semantics."""
    # Uses strict ``is True`` checks to match the MCP monitor read-only contract
    # (``annotations.readOnlyHint is True``) so truthy strings or absent hints
    # never bypass dependency barriers.
    if tool is None:
        return False
    if getattr(tool, "read_only", False) is True:
        return True
    annotations = getattr(tool, "mcp_annotations", None)
    if isinstance(annotations, Mapping):
        if annotations.get("readOnlyHint") is True or annotations.get("read_only") is True:
            return True
    return False


def _normalize_write_path(
    raw: str,
    *,
    cwd: str | None = None,
    scratchpad_dir: str | None = None,
) -> str | None:
    """Pure, I/O-free path normalization for WAW conflict detection."""
    # Deliberately avoids ``Path.resolve()`` because wave partitioning runs on
    # the event loop and must remain pure/deterministic with zero filesystem
    # probes. Builtin ``write``/``edit`` calls that ran through ``_plan_call``
    # also carry off-thread canonical/inode keys in ``item.resources``. When
    # ``cwd`` / ``scratchpad_dir`` are provided, relative paths join against
    # ``cwd`` and ``scratchpad://<rel>`` resolves against ``scratchpad_dir`` so
    # mixed URI/literal or relative/absolute spellings collide cleanly.
    text = raw.strip()
    if not text:
        return None
    if "://" in text:
        scheme, rest = text.split("://", 1)
        scheme = scheme.strip().lower()
        rest_clean = rest.strip().lstrip("/")
        if not scheme or not rest_clean:
            return None
        norm_rest = posixpath.normpath(rest_clean)
        if norm_rest in ("", "."):
            return None
        if scheme == "scratchpad" and scratchpad_dir and scratchpad_dir.strip():
            pad_root = os.path.expanduser(scratchpad_dir.strip())
            if not os.path.isabs(pad_root) and cwd and cwd.strip():
                pad_root = os.path.join(os.path.expanduser(cwd.strip()), pad_root)
            norm = os.path.normpath(os.path.join(pad_root, norm_rest))
            return "path:" + unicodedata.normalize("NFC", norm.casefold())
        return "uri:" + unicodedata.normalize("NFC", f"{scheme}://{norm_rest}".casefold())
    expanded = os.path.expanduser(text)
    if not os.path.isabs(expanded) and cwd and cwd.strip():
        expanded = os.path.join(os.path.expanduser(cwd.strip()), expanded)
    norm = os.path.normpath(expanded)
    return "path:" + unicodedata.normalize("NFC", norm.casefold())


def _extract_write_keys(
    item: _PlannedCall,
    *,
    cwd: str | None = None,
    scratchpad_dir: str | None = None,
) -> frozenset[str] | None:
    """Collect normalized conflict keys for a file-mutation call, or None if unkeyed."""
    keys: set[str] = set()
    if item.resources:
        keys.update(item.resources)
    raw_path: str | None = None
    for mapping in (item.args, item.call.arguments):
        if isinstance(mapping, Mapping):
            for key in _WRITE_PATH_ARG_KEYS:
                val = mapping.get(key)
                if isinstance(val, str) and val.strip():
                    raw_path = val
                    break
            if raw_path is not None:
                break
    if raw_path is not None:
        normalized = _normalize_write_path(
            raw_path,
            cwd=cwd,
            scratchpad_dir=scratchpad_dir,
        )
        if normalized is not None:
            keys.add(normalized)
    return frozenset(keys) if keys else None


def _extract_mcp_server(name: str, tool: AgentTool | None) -> str:
    """Identify the MCP server owning ``mcp__*`` so same-server writes serialize."""
    # ``tool_bridge.py`` sets ``label="{server_name}/{raw_name}"``, which recovers
    # the exact server name even when it contains underscores (e.g.
    # ``desktop_actions/click``). When no slash label is present (e.g. synthetic
    # tools), split consistently on the first ``_`` after ``mcp__`` so tools on
    # the same unlabelled server never diverge when one tool name contains ``__``.
    if tool is not None and isinstance(tool.label, str) and "/" in tool.label:
        server = tool.label.split("/", 1)[0].strip().lower()
        if server:
            return server
    rest = name[len("mcp__") :].strip().lower()
    if "_" in rest:
        server = rest.split("_", 1)[0]
    else:
        server = rest
    return server or name.lower()


def _classify_tool_for_wave(
    item: _PlannedCall,
    *,
    cwd: str | None = None,
    scratchpad_dir: str | None = None,
) -> _ToolWaveClass:
    """Classify a runnable tool call for intra-batch read/write/exec wave barriers."""
    name = item.tool.name if item.tool is not None else item.call.name
    if name in _READ_ONLY_TOOL_NAMES:
        return _ToolWaveClass(kind="read")
    if name in _FILE_MUTATION_TOOL_NAMES:
        return _ToolWaveClass(
            kind="write",
            write_keys=_extract_write_keys(item, cwd=cwd, scratchpad_dir=scratchpad_dir),
        )
    if name in _EXEC_TOOL_NAMES:
        return _ToolWaveClass(kind="exec")
    if name in _ORCHESTRATION_TOOL_NAMES:
        return _ToolWaveClass(kind="orchestration")
    if _is_explicitly_read_only(item.tool):
        return _ToolWaveClass(kind="read")
    if name.startswith("mcp__"):
        return _ToolWaveClass(kind="mcp", mcp_server=_extract_mcp_server(name, item.tool))
    return _ToolWaveClass(kind="other")


def _partition_tool_waves(
    runnable: Sequence[tuple[int, _PlannedCall]],
    *,
    cwd: str | None = None,
    scratchpad_dir: str | None = None,
) -> list[list[tuple[int, _PlannedCall]]]:
    """Partition runnable calls into sequential dependency-safe waves."""
    # Preserves exact original slot order while keeping maximum safe concurrency:
    # - Contiguous pure read-only calls (including read-only MCP tools) share one wave.
    # - Contiguous orchestration calls (e.g. parallel ``task`` fan-out) share one wave.
    # - Contiguous ``bash`` / ``eval`` calls share one wave.
    # - Contiguous ``write`` / ``edit`` calls on distinct normalized paths share one
    # wave; duplicate or missing paths split into sequential waves (WAW barrier).
    # - Contiguous stateful ``mcp__*`` calls on distinct servers share one wave;
    # same-server calls split into sequential waves so GUI/stateful actions never
    # interleave.
    # - Transitions across read/write/exec/mcp/orchestration/other introduce a wave
    # barrier (enforcing RAW, WAR, exec-after-write, write-after-exec, and
    # MCP-vs-local hazards).
    if not runnable:
        return []

    waves: list[list[tuple[int, _PlannedCall]]] = []
    current_wave: list[tuple[int, _PlannedCall]] = []
    wave_kind: _WaveKind | None = None
    wave_write_keys: set[str] = set()
    wave_has_unkeyed_write = False
    wave_mcp_servers: set[str] = set()
    wave_other_resources: set[str] = set()

    def _start_wave(
        entry: tuple[int, _PlannedCall],
        cls: _ToolWaveClass,
    ) -> None:
        nonlocal current_wave, wave_kind, wave_write_keys, wave_has_unkeyed_write
        nonlocal wave_mcp_servers, wave_other_resources
        if current_wave:
            waves.append(current_wave)
        current_wave = [entry]
        wave_kind = cls.kind
        wave_write_keys = set(cls.write_keys) if cls.write_keys is not None else set()
        wave_has_unkeyed_write = cls.kind == "write" and cls.write_keys is None
        wave_mcp_servers = {cls.mcp_server} if cls.mcp_server is not None else set()
        _, item = entry
        wave_other_resources = (
            set(item.resources) if cls.kind == "other" and item.resources else set()
        )

    for entry in runnable:
        _, item = entry
        cls = _classify_tool_for_wave(item, cwd=cwd, scratchpad_dir=scratchpad_dir)
        if not current_wave:
            _start_wave(entry, cls)
            continue

        if cls.kind != wave_kind:
            _start_wave(entry, cls)
            continue

        if cls.kind == "write":
            if (
                wave_has_unkeyed_write
                or cls.write_keys is None
                or not wave_write_keys.isdisjoint(cls.write_keys)
            ):
                _start_wave(entry, cls)
                continue
            wave_write_keys.update(cls.write_keys)
            current_wave.append(entry)
            continue

        if cls.kind == "mcp":
            if cls.mcp_server is None or cls.mcp_server in wave_mcp_servers:
                _start_wave(entry, cls)
                continue
            wave_mcp_servers.add(cls.mcp_server)
            current_wave.append(entry)
            continue

        if cls.kind == "other" and item.resources:
            if not wave_other_resources.isdisjoint(item.resources):
                _start_wave(entry, cls)
                continue
            wave_other_resources.update(item.resources)
            current_wave.append(entry)
            continue

        # "read", "exec", "orchestration", or non-conflicting "other".
        current_wave.append(entry)

    if current_wave:
        waves.append(current_wave)
    return waves


def _limit_cut_arguments(call: ToolCall) -> bool:
    """Whether the OUTPUT LIMIT cut this call's arguments mid-dictation."""
    # The length arm appends its placeholder to every call in the turn, but only
    # some of those calls were cut. A turn can dictate a call to COMPLETION and
    # then spend its remaining budget on prose or on a second call, and the loop
    # already treats such a call as a request the model did make -- the
    # connectivity arm draws the same line (``truncated = [...]`` below: "a call
    # whose arguments finished arriving BEFORE the cut is a complete request").
    # Handing it the size framing would assert a cause the loop has not
    # established: measured, the identical 43-byte arguments re-issued on the next
    # turn ran and wrote the file (review F1 == QA Q1).
    #
    # Deliberately STRICTER than that site's ``raw_arguments and not arguments``,
    # which cannot tell "the raw text would not parse" from "it parsed to an empty
    # mapping": a zero-argument call serialized as ``{}`` -- or any complete call
    # whose JSON is not an object -- has truthy raw text and empty ``arguments``
    # either way, so the shorthand would repeat the false cause here. Re-parsing
    # the raw text answers the question the TEXT needs answered -- did the
    # arguments finish arriving -- and this runs only in the length arm, once per
    # call, on a string the assembler already parsed once this turn.
    #
    # The parse failing means the arguments did not arrive as a COMPLETE JSON
    # document. On a length-stopped turn that is the truncation: a JSON object
    # cannot balance and then continue, so a fragment that fails to parse is a
    # fragment that never finished, and a value that parses is a value the model
    # finished emitting (``_assemble_tool_call`` reads the accumulated deltas
    # once and leaves BOTH ``arguments`` empty and the unparseable fragment in
    # ``raw_arguments`` when it cannot parse).
    #
    # It is NOT only that, and this is the boundary the predicate really draws:
    # a call whose arguments arrived COMPLETE but are not valid JSON -- the case
    # ``validate_tool_arguments`` exists for, e.g. a dictation cut short by the
    # model rather than by the limit, like ``{"a": }`` -- fails the same parse
    # and takes the size claim, on a call that was neither cut nor oversize
    # (review round 2, MINOR-3). The two are NOT distinguishable from the
    # fragment alone, and the residual is accepted in this direction on purpose:
    # "cut" tells the model the call as dictated cannot be sent and to send it
    # again, which is actionable for both, whereas the other arm's text asserts
    # the arguments arrived COMPLETE -- a claim nothing unparseable supports, and
    # the false-cause class this family exists to remove. The malformed case also
    # self-corrects one turn later, where the next call's validation reports the
    # parse failure by name.
    #
    # Unreachable for whitespace-only ``raw_arguments`` in production, and the
    # ``not call.raw_arguments`` arm below says why: ``_assemble_tool_call``
    # stores ``raw or None``, so a whitespace-only fragment arrives as ``None``
    # rather than as a string that fails to parse (review round 2, NIT-1).
    if not call.raw_arguments:
        # No raw text at all: a zero-argument call, complete by definition.
        return False
    try:
        json.loads(call.raw_arguments)
    except json.JSONDecodeError:
        return True
    return False


def _action_digest(call: ToolCall, injected_intent: bool) -> bytes:
    # Only the execution schema can distinguish narration from a tool-owned i.
    args = call.arguments
    malformed = None
    if not args and call.raw_arguments:
        # Assembly leaves {} for both zero-argument calls and non-object/broken
        # JSON. Preserve the latter verbatim rather than merging distinct faults.
        try:
            if not isinstance(json.loads(call.raw_arguments), dict):
                malformed = call.raw_arguments
        except json.JSONDecodeError:
            malformed = call.raw_arguments
    if injected_intent and INTENT_FIELD in args:
        args = {key: value for key, value in args.items() if key != INTENT_FIELD}
    return hashlib.sha256(
        json.dumps([call.name, args, malformed], sort_keys=True, default=str).encode()
    ).digest()


@dataclass(frozen=True, slots=True)
class _Observation:
    action: bytes
    result: bytes
    # A partial/fault receipt is not evidence for finishing. It must still
    # count toward the ordinary cycle guard, whose identity excludes metadata.
    complete: bool = field(compare=False)


_SLEEP_POLL_CMD_RE = re.compile(
    r"(?:^|[;&|({\n]|\b(?:do|then|else)\s+)\s*sleep\s+"
    r"(?P<dur>\d+(?:\.\d+)?)(?P<unit>[smhd])?(?=\s|[;&|)}\n]|$)"
)
_SLEEP_POLL_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?[smhd]?\b")
_SLEEP_POLL_SEP_RE = re.compile(r"\s*(?:&&|;)\s*")
_SLEEP_UNIT_SECONDS: dict[str, float] = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
_SHELL_POLL_TOOL_NAMES = frozenset({"bash", "shell"})


def _decode_image_and_clock_masked_digest(block: ImageContent) -> tuple[str | None, bytes | None]:
    """Decode ``block.data`` and compute its full-resolution clock-masked SHA-256."""
    # Imported lazily so ``harness.loop`` keeps its startup import graph untouched
    # when no screenshots appear. Uses full-resolution cropped pixels (zero
    # downscaling, zero quantization) so ticking OS bars never mask a loop while
    # any single-character UI update inside the workspace stays 100% distinct.
    # Returns ``(None, None)`` for non-image or malformed payloads so callers
    # fall back cleanly to raw base64 SHA-256.
    if not block.data:
        return None, None
    try:
        raw = base64.b64decode(block.data, validate=True)
    except Exception:  # noqa: BLE001 — non-image or malformed payload
        return None, None
    from local_operator.imaging import clock_masked_screen_digest

    digest = clock_masked_screen_digest(raw)
    if digest is None:
        return None, None
    return digest, raw


def _sleep_poll_command_text(call: ToolCall) -> str | None:
    """Extract the shell command string from a ``bash``/``shell`` tool call, or ``None``."""
    name = call.name.lower()
    if name not in _SHELL_POLL_TOOL_NAMES and not name.endswith("__bash"):
        return None
    args = call.arguments
    if not isinstance(args, Mapping):
        return None
    cmd = args.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        cmd = args.get("cmd")
    if not isinstance(cmd, str) or not cmd.strip():
        return None
    return cmd


def _sleep_poll_duration_seconds(call: ToolCall) -> float | None:
    """Return the longest ``sleep`` duration (seconds) in a shell call, or ``None``."""
    cmd = _sleep_poll_command_text(call)
    if cmd is None:
        return None
    max_s: float | None = None
    for match in _SLEEP_POLL_CMD_RE.finditer(cmd):
        try:
            dur = float(match.group("dur"))
        except (TypeError, ValueError):
            continue
        unit = (match.group("unit") or "s").lower()
        seconds = dur * _SLEEP_UNIT_SECONDS.get(unit, 1.0)
        if max_s is None or seconds > max_s:
            max_s = seconds
    return max_s


def _sleep_poll_signature(call: ToolCall) -> str | None:
    """Structural signature for a shell sleep-polling call, or ``None``."""
    # Normalizes whitespace, compound ``;``/``&&`` separators, and standalone
    # numeric durations/counts so consecutive ``sleep 2 && ps aux``,
    # ``sleep 5 ; ps aux``, or ``sleep 100; wc`` / ``sleep 110 && wc`` turns share
    # one signature while distinct scripts or non-sleep commands do not.
    cmd = _sleep_poll_command_text(call)
    if cmd is None or not _SLEEP_POLL_CMD_RE.search(cmd):
        return None
    collapsed = re.sub(r"\s+", " ", cmd.strip())
    normalized_seps = _SLEEP_POLL_SEP_RE.sub(" ; ", collapsed)
    return _SLEEP_POLL_NUM_RE.sub("<N>", normalized_seps)


_SEQUENTIAL_EXEC_TOOL_NAMES = frozenset(
    {"eval", "bash", "shell", "write", "write_file", "edit", "edit_file"}
)


def _positive_number(val: object) -> float:
    """Return ``float(val)`` when ``val`` is a finite positive int/float (not bool)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0.0
    num = float(val)
    return num if math.isfinite(num) and num > 0.0 else 0.0


def _passive_wait_seconds(call: ToolCall) -> float:
    """Extract total passive wait/sleep duration (seconds) from ANY tool call."""
    # 100% generic across shell commands (``sleep <N>[smhd]``), polymorphic
    # action-list tools (``actions=[{"type": "wait"|"sleep", "seconds": N}]``),
    # and direct wait/sleep tools without hardcoding any MCP server or app name.
    cmd = _sleep_poll_command_text(call)
    if cmd is not None:
        total = 0.0
        for match in _SLEEP_POLL_CMD_RE.finditer(cmd):
            try:
                dur = float(match.group("dur"))
            except (TypeError, ValueError):
                continue
            unit = (match.group("unit") or "s").lower()
            sec = dur * _SLEEP_UNIT_SECONDS.get(unit, 1.0)
            if math.isfinite(sec) and sec > 0.0:
                total += sec
        return total

    args = call.arguments
    if not isinstance(args, Mapping):
        return 0.0

    actions = args.get("actions")
    if isinstance(actions, list):
        total = 0.0
        for item in actions:
            if not isinstance(item, Mapping):
                continue
            action_type = str(item.get("type") or "").strip().lower()
            if action_type in ("wait", "sleep"):
                dur = _positive_number(item.get("seconds"))
                if dur <= 0.0:
                    dur = _positive_number(item.get("duration"))
                total += dur
        if total > 0.0:
            return total

    norm_name = _normalize_tool_name(call.name)
    if norm_name in ("wait", "sleep") or norm_name.endswith(("_wait", "_sleep")):
        dur = _positive_number(args.get("seconds"))
        if dur <= 0.0:
            dur = _positive_number(args.get("duration"))
        return dur

    return 0.0


_PASSIVE_POLL_SHELL_COMMANDS: frozenset[str] = frozenset(
    {
        "ps",
        "pgrep",
        "tail",
        "head",
        "cat",
        "test",
        "[",
        "stat",
        "ls",
        "wc",
        "grep",
        "egrep",
        "fgrep",
        "true",
        "false",
        "echo",
        "date",
    }
)
_SOFT_DETACHED_LOG_RE = re.compile(r"\bfg_detached_(?P<pid>\d+)(?:_[A-Za-z0-9_-]+)?\.log\b")


def _pid_is_alive(pid: int) -> bool:
    """Cross-platform liveness probe via ``procstate.pid_alive`` (never ``os.kill(pid, 0)``)."""
    if pid <= 0:
        return False
    from local_operator import procstate

    try:
        return bool(procstate.pid_alive(pid))
    except (OSError, ValueError, RuntimeError):
        return False


def _is_signal_zero_kill_argv(argv: Sequence[str]) -> bool:
    """Return True iff ``argv`` is strictly a liveness probe (``kill -0`` / ``kill -s 0``)."""
    if len(argv) < 3:
        return False
    if argv[1] == "-0":
        return all(not tok.startswith("-") or tok == "--" for tok in argv[2:])
    if argv[1] in ("-s", "-n") and len(argv) >= 4 and argv[2] in ("0", "SIGNULL"):
        return all(not tok.startswith("-") or tok == "--" for tok in argv[3:])
    return False


_RAPID_POLL_ACTIVE_HEADS: frozenset[str] = frozenset(
    {"ps", "pgrep", "pidof", "tail", "ls", "stat", "jobs", "nvidia-smi", "kill"}
)
_RAPID_POLL_ALLOWED_HEADS: frozenset[str] = _PASSIVE_POLL_SHELL_COMMANDS | frozenset(
    {
        "pidof",
        "jobs",
        "nvidia-smi",
        "sleep",
        "tr",
        "cut",
        "head",
        "wc",
        "sort",
        "uniq",
        "awk",
        "sed",
    }
)


def _split_safe_readonly_shell_segments(cmd: str) -> list[list[str]] | None:
    # Parse a shell command into pipeline/chain argv segments while rejecting
    # subshells, command substitution, background launches, or non-/dev/null
    # file redirections.
    if "$(" in cmd or "`" in cmd:
        return None
    try:
        lexer = shlex.shlex(cmd, posix=True, punctuation_chars="();<>|&\n")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    if not tokens:
        return None

    segments: list[list[str]] = []
    current: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("&&", "||", ";", "|") or tok.strip("\n") == "":
            if current:
                segments.append(current)
                current = []
            idx += 1
            continue
        if tok in ("&", "(", ")"):
            # Background job launch (`cmd & sleep ...`) or subshell: not a pure poll/wait.
            return None
        if tok in (">", ">>", "&>", "&>>"):
            if idx + 1 >= len(tokens) or tokens[idx + 1] != "/dev/null":
                return None
            if current and current[-1].isdigit():
                current.pop()
            idx += 2
            continue
        if tok == ">&":
            if idx + 1 >= len(tokens) or not (tokens[idx + 1].isdigit() or tokens[idx + 1] == "-"):
                return None
            if current and current[-1].isdigit():
                current.pop()
            idx += 2
            continue
        if tok == "<":
            if idx + 1 >= len(tokens):
                return None
            idx += 2
            continue
        if tok[0] in ("<", ">", "&"):
            return None
        current.append(tok)
        idx += 1
    if current:
        segments.append(current)
    return segments or None


def _is_pure_passive_wait_shell_cmd(cmd: str) -> bool:
    """Return True iff ``cmd`` only sleeps and runs read-only status/liveness polls."""
    # Real work commands that include a brief ``sleep`` (e.g.
    # ``python3 -m http.server & sleep 2 && curl http://localhost:8000``) return
    # ``False`` so the wait-loop circuit breaker never blocks legitimate setup or
    # readiness workflows.
    if not _SLEEP_POLL_CMD_RE.search(cmd):
        return False
    segments = _split_safe_readonly_shell_segments(cmd)
    if not segments:
        return False

    saw_sleep = False
    for seg in segments:
        if seg and seg[0] == "!" and len(seg) > 1:
            seg = seg[1:]
        if not seg:
            return False
        head = seg[0].rsplit("/", 1)[-1]
        if head == "sleep":
            saw_sleep = True
        elif head == "kill":
            if not _is_signal_zero_kill_argv(seg):
                return False
        elif head not in _PASSIVE_POLL_SHELL_COMMANDS:
            return False
    return saw_sleep


def _is_in_place_sed_argv(argv: Sequence[str]) -> bool:
    """Return True if a ``sed`` segment requests in-place file mutation (``-i``/``--in-place``)."""
    skip_next = False
    for tok in argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if tok == "--":
            break
        if tok in ("-e", "-f"):
            skip_next = True
            continue
        if tok == "-i" or tok == "--in-place" or tok.startswith("--in-place="):
            return True
        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
            # Reject short-flag bundles containing -i (e.g. -ni, -Ei, -ri, -i.bak);
            # stop scanning once -e/-f begins an inline script/file optarg.
            for ch in tok[1:]:
                if ch == "i":
                    return True
                if ch in ("e", "f"):
                    break
    return False


def _is_non_mutating_status_poll_cmd(cmd: str) -> bool:
    # Return True iff cmd only runs read-only status/log/PID polling commands
    # with >=1 active status head (ps/pgrep/pidof/tail/ls/stat/jobs/nvidia-smi/
    # kill -0) and total explicit sleep duration < 45s (RAPID_POLL_MAX_SLEEP_S).
    segments = _split_safe_readonly_shell_segments(cmd)
    if not segments:
        return False
    saw_active_head = False
    for seg in segments:
        if seg and seg[0] == "!" and len(seg) > 1:
            seg = seg[1:]
        if not seg:
            return False
        head = seg[0].rsplit("/", 1)[-1]
        if head == "kill":
            if not _is_signal_zero_kill_argv(seg):
                return False
            saw_active_head = True
        elif head == "sed":
            if _is_in_place_sed_argv(seg):
                return False
        elif head not in _RAPID_POLL_ALLOWED_HEADS:
            return False
        elif head in _RAPID_POLL_ACTIVE_HEADS:
            saw_active_head = True
    if not saw_active_head:
        return False
    total_sleep_s = 0.0
    for match in _SLEEP_POLL_CMD_RE.finditer(cmd):
        try:
            dur = float(match.group("dur"))
        except (TypeError, ValueError):
            continue
        unit = (match.group("unit") or "s").lower()
        sec = dur * _SLEEP_UNIT_SECONDS.get(unit, 1.0)
        if math.isfinite(sec) and sec > 0.0:
            total_sleep_s += sec
    return total_sleep_s < RAPID_POLL_MAX_SLEEP_S


def _shell_or_eval_code_text(call: ToolCall) -> str | None:
    # Extract shell command or Python eval code for runtime coaching heuristics.
    norm_name = _normalize_tool_name(call.name)
    if norm_name == "eval":
        args = call.arguments
        if isinstance(args, Mapping):
            code = args.get("code")
            if isinstance(code, str) and code.strip():
                return code
        return None
    return _sleep_poll_command_text(call)


def _matches_local_image_ocr_antipattern(text: str) -> bool:
    # Match CLI/Python OCR invocation or installation targeting local images
    # while skipping PDF bulk extraction when not installing OCR packages.
    if _LOCAL_OCR_TOOL_RE.search(text) is None:
        return False
    if _LOCAL_IMAGE_EXT_OR_INSTALL_RE.search(text) is None:
        return False
    if _OCR_PDF_EXT_RE.search(text) is not None and _OCR_INSTALL_RE.search(text) is None:
        return False
    return True


def _initial_user_prompt_text(
    initial_messages: Sequence[AgentMessage],
    context_messages: Sequence[AgentMessage],
) -> str:
    # Extract the triggering non-injected user prompt text for advisory opt-out checks.
    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY

    for pool in (initial_messages, context_messages):
        for msg in reversed(pool):
            if isinstance(msg, Message) and msg.role == "user":
                payload = msg.provider_payload if isinstance(msg.provider_payload, Mapping) else {}
                if payload.get(RENDERED_INJECTION_KEY):
                    continue
                text = msg.text.strip()
                if text:
                    return text
    return ""


def _strip_python_comments(code: str) -> str:
    # Strip Python comments without altering non-comment syntax or spacing so
    # commented-out examples never trigger active scripted-GUI detection.
    lines = code.splitlines(keepends=True)
    try:
        comment_ranges: list[tuple[int, int, int]] = []
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                comment_ranges.append((tok.start[0] - 1, tok.start[1], tok.end[1]))
    except (tokenize.TokenError, IndentationError):
        return "\n".join(ln for ln in code.splitlines() if not ln.lstrip().startswith("#"))
    if not comment_ranges:
        return code
    for line_idx, col_start, col_end in reversed(comment_ranges):
        if 0 <= line_idx < len(lines):
            ln = lines[line_idx]
            lines[line_idx] = ln[:col_start] + ln[col_end:]
    return "".join(lines)


def _split_shell_segments_loose(cmd: str) -> list[list[str]]:
    # Split shell commands into argv segments for active scripted-GUI detection,
    # falling back cleanly when redirections/subshells cause strict parsing to return None.
    strict = _split_safe_readonly_shell_segments(cmd)
    if strict:
        return strict
    segments: list[list[str]] = []
    for raw_seg in re.split(r"(?:&&|\|\||[;|\n])", cmd):
        part = raw_seg.strip()
        if not part:
            continue
        try:
            argv = shlex.split(part)
        except ValueError:
            argv = part.split()
        if argv:
            segments.append(argv)
    return segments


def _matches_active_scripted_gui_invocation(call: ToolCall) -> bool:
    # Match ONLY active scripted screen-capture/input execution in bash/eval
    # (ignoring passive existence probes like command -v / which / ls / --help
    # and Python comments/imports).
    norm_name = _normalize_tool_name(call.name)
    if norm_name == "eval":
        args = call.arguments
        if isinstance(args, Mapping):
            code = args.get("code")
            if isinstance(code, str) and code.strip():
                return _ACTIVE_PYTHON_GUI_SCRIPT_RE.search(_strip_python_comments(code)) is not None
        return False
    cmd = _sleep_poll_command_text(call)
    if not cmd:
        return False
    for raw_seg in _split_shell_segments_loose(cmd):
        seg = list(raw_seg)
        while seg and seg[0] in ("!", "env"):
            seg = seg[1:]
        while (
            seg
            and "=" in seg[0]
            and not seg[0].startswith(("=", "/"))
            and seg[0].split("=", 1)[0].isidentifier()
        ):
            seg = seg[1:]
        if not seg:
            continue
        head = seg[0].rsplit("/", 1)[-1]
        if head in _PASSIVE_PROBE_SHELL_HEADS:
            continue
        if any(tok in _HELP_VERSION_FLAGS for tok in seg[1:]):
            continue
        if head == "xdotool" and any(tok in _XDOTOOL_ACTIVE_SUBCMDS for tok in seg[1:]):
            return True
        if head in _ACTIVE_GUI_CAPTURE_SHELL_HEADS:
            return True
        if head == "import" and "-window" in seg[1:]:
            return True
        if head in ("python", "python3"):
            for i, tok in enumerate(seg[1:], start=1):
                if tok == "-c" and i + 1 < len(seg):
                    inline_code = _strip_python_comments(seg[i + 1])
                    if _ACTIVE_PYTHON_GUI_SCRIPT_RE.search(inline_code) is not None:
                        return True
    return False


def _gui_actions_explicit_wait_seconds(call: ToolCall) -> float:
    # Sum explicit GUI `wait` action seconds for one tool call, ignoring drag
    # durations or typing intervals so only real sleep padding is coached.
    if not _is_gui_tool_name(call.name):
        return 0.0
    args = call.arguments
    if not isinstance(args, Mapping):
        return 0.0
    actions = args.get("actions")
    if not isinstance(actions, list):
        return 0.0
    total = 0.0
    for act in actions:
        if not isinstance(act, Mapping):
            continue
        act_type = str(act.get("type") or act.get("kind") or "").strip().lower()
        if act_type != "wait":
            continue
        secs = act.get("seconds")
        if (
            isinstance(secs, (int, float))
            and not isinstance(secs, bool)
            and math.isfinite(secs)
            and secs > 0.0
        ):
            total += float(secs)
    return total


def _clamp_gui_wait_actions(
    args: Mapping[str, Any],
    *,
    max_single_wait_s: float = GUI_WAIT_CLAMP_MAX_SINGLE_S,
) -> tuple[dict[str, Any], float, float]:
    """Clamp oversized explicit ``wait`` steps inside GUI ``actions[]`` without mutating input.

    Returns ``(effective_args, requested_wait_s, clamped_wait_s)``. Copies only
    when at least one finite ``wait`` step exceeds ``max_single_wait_s`` so the
    stored assistant ``ToolCall.arguments`` stays 100% immutable.
    """
    actions = args.get("actions")
    if not isinstance(actions, list):
        return dict(args), 0.0, 0.0

    requested_s = 0.0
    clamped_s = 0.0
    needs_clamp = False
    for act in actions:
        if not isinstance(act, Mapping):
            continue
        act_type = str(act.get("type") or act.get("kind") or "").strip().lower()
        if act_type != "wait":
            continue
        secs = act.get("seconds")
        if (
            isinstance(secs, (int, float))
            and not isinstance(secs, bool)
            and math.isfinite(secs)
            and secs > 0.0
        ):
            val = float(secs)
            requested_s += val
            if val > max_single_wait_s:
                needs_clamp = True
                clamped_s += float(max_single_wait_s)
            else:
                clamped_s += val

    if not needs_clamp:
        return dict(args), requested_s, requested_s

    new_actions: list[Any] = []
    for act in actions:
        if isinstance(act, Mapping):
            act_type = str(act.get("type") or act.get("kind") or "").strip().lower()
            secs = act.get("seconds")
            if (
                act_type == "wait"
                and isinstance(secs, (int, float))
                and not isinstance(secs, bool)
                and math.isfinite(secs)
                and float(secs) > max_single_wait_s
            ):
                cloned = dict(act)
                cloned["seconds"] = float(max_single_wait_s)
                new_actions.append(cloned)
                continue
        new_actions.append(act)

    effective = dict(args)
    effective["actions"] = new_actions
    return effective, requested_s, clamped_s


def _is_finite_number(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_full_screen_inspect_region_call(call: ToolCall) -> bool:
    """True when ``desktop_inspect_region`` requests a near-full-screen box (>=85% area)."""
    if _normalize_tool_name(call.name) != "desktop_inspect_region":
        return False
    args = call.arguments
    if not isinstance(args, Mapping):
        return False

    coords: tuple[float, float, float, float] | None = None
    for k_x1, k_y1, k_x2, k_y2 in (
        ("x1", "y1", "x2", "y2"),
        ("left", "top", "right", "bottom"),
    ):
        v1, v2, v3, v4 = args.get(k_x1), args.get(k_y1), args.get(k_x2), args.get(k_y2)
        if (
            _is_finite_number(v1)
            and _is_finite_number(v2)
            and _is_finite_number(v3)
            and _is_finite_number(v4)
        ):
            coords = (float(v1), float(v2), float(v3), float(v4))
            break
    if coords is None:
        for box_key in ("bbox", "box", "region"):
            raw_box = args.get(box_key)
            if (
                isinstance(raw_box, (list, tuple))
                and len(raw_box) == 4
                and all(_is_finite_number(v) for v in raw_box)
            ):
                coords = (
                    float(raw_box[0]),
                    float(raw_box[1]),
                    float(raw_box[2]),
                    float(raw_box[3]),
                )
                break
    if coords is not None:
        x1, y1, x2, y2 = coords
        area = abs(x2 - x1) * abs(y2 - y1)
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
            return area >= FULL_SCREEN_INSPECT_REGION_AREA_FRAC
        return area >= (FULL_SCREEN_INSPECT_REGION_AREA_FRAC * 1280.0 * 720.0)

    for k_w, k_h in (("width", "height"), ("w", "h")):
        vw, vh = args.get(k_w), args.get(k_h)
        if _is_finite_number(vw) and _is_finite_number(vh):
            w_val, h_val = abs(float(vw)), abs(float(vh))
            if max(w_val, h_val) <= 1.0:
                return (w_val * h_val) >= FULL_SCREEN_INSPECT_REGION_AREA_FRAC
            return (w_val * h_val) >= (FULL_SCREEN_INSPECT_REGION_AREA_FRAC * 1280.0 * 720.0)
    return False


@dataclass
class _RuntimeAdvisoryTracker:
    # Run-scoped coaching advisories (strictly gated on
    # config.autonomous_checkpoints; zero hard caps or tool refusals).
    initial_user_prompt: str
    gui_preserving_batch_hint_fired: bool = False
    gui_preserving_batch_fires: int = 0
    gui_turns_since_batch_hint: int = 0
    trailing_shots_since_batch_hint: int = 0
    ocr_advisory_fired: bool = False
    ocr_install_advisory_fired: bool = False
    scripted_gui_advisory_fired: bool = False
    scripted_gui_recent_window: deque[bool] = field(
        default_factory=lambda: deque(maxlen=SCRIPTED_GUI_LOOP_WINDOW_TURNS)
    )
    rapid_poll_backoff_fired: bool = False
    rapid_poll_timestamps: deque[float] = field(
        default_factory=lambda: deque(maxlen=RAPID_POLL_BACKOFF_MIN_TURNS)
    )
    cumulative_gui_wait_s: float = 0.0
    gui_cumulative_wait_advisory_fired: bool = False
    full_screen_inspect_region_count: int = 0
    full_screen_inspect_region_advisory_fired: bool = False

    def collect_prompts(
        self,
        *,
        calls: Sequence[ToolCall],
        results: Sequence[ToolResult],
        tools: Sequence[AgentTool],
        model: Any,
        gui_preserving_batch_hint: bool,
        now_s: float | None = None,
    ) -> list[str]:
        prompts: list[str] = []
        has_errors = any(r.is_error for r in results)

        if self.gui_preserving_batch_fires == 0 and gui_preserving_batch_hint:
            self.gui_preserving_batch_hint_fired = True
            self.gui_preserving_batch_fires = 1
            self.gui_turns_since_batch_hint = 0
            self.trailing_shots_since_batch_hint = 0
            prompts.append(GUI_PRESERVING_BATCH_HINT_PROMPT)
        elif (
            1 <= self.gui_preserving_batch_fires < GUI_PRESERVING_BATCH_MAX_FIRES
            and calls
            and not has_errors
        ):
            gui_driving_calls = _collect_gui_driving_calls(calls, results)
            if gui_driving_calls:
                self.gui_turns_since_batch_hint += 1
                turn_has_trailing_shot = any(
                    _gui_call_action_stats(gcall)[1] for gcall in gui_driving_calls
                )
                if turn_has_trailing_shot:
                    self.trailing_shots_since_batch_hint += 1
                if (
                    turn_has_trailing_shot
                    and self.gui_turns_since_batch_hint >= GUI_PRESERVING_BATCH_REARM_GUI_TURNS
                    and self.trailing_shots_since_batch_hint
                    >= GUI_REDUNDANT_TRAILING_SCREENSHOT_THRESHOLD
                ):
                    self.gui_preserving_batch_fires += 1
                    self.gui_preserving_batch_hint_fired = True
                    self.gui_turns_since_batch_hint = 0
                    self.trailing_shots_since_batch_hint = 0
                    prompts.append(GUI_PRESERVING_BATCH_HINT_PROMPT)

        if not calls:
            self.rapid_poll_timestamps.clear()
            return prompts

        # Accumulate explicit GUI `wait` padding on non-error calls (charging the
        # clamped duration truthfully when the wall-budget clamp intervened) and
        # coach once >= 300s.
        result_by_call_id = {r.tool_call_id: r for r in results}
        error_call_ids = {r.tool_call_id for r in results if r.is_error}
        for call in calls:
            if call.id not in error_call_ids:
                res = result_by_call_id.get(call.id)
                clamped_wait = (
                    (res.details or {}).get("gui_wait_clamped_seconds") if res is not None else None
                )
                if _is_finite_number(clamped_wait) and float(clamped_wait) >= 0.0:
                    self.cumulative_gui_wait_s += float(clamped_wait)
                else:
                    self.cumulative_gui_wait_s += _gui_actions_explicit_wait_seconds(call)
                if _is_full_screen_inspect_region_call(call):
                    self.full_screen_inspect_region_count += 1
        if (
            not self.gui_cumulative_wait_advisory_fired
            and self.cumulative_gui_wait_s >= GUI_CUMULATIVE_WAIT_ADVISORY_S
        ):
            self.gui_cumulative_wait_advisory_fired = True
            prompts.append(GUI_CUMULATIVE_WAIT_ADVISORY_PROMPT)
        if (
            not self.full_screen_inspect_region_advisory_fired
            and self.full_screen_inspect_region_count >= FULL_SCREEN_INSPECT_REGION_THRESHOLD
        ):
            self.full_screen_inspect_region_advisory_fired = True
            prompts.append(FULL_SCREEN_INSPECT_REGION_ADVISORY_PROMPT)

        ocr_eligible = (
            bool(getattr(model, "supports_images", False))
            and any(t.name == "read" for t in tools)
            and _PROMPT_EXPLICIT_OCR_RE.search(self.initial_user_prompt) is None
        )
        if ocr_eligible and not self.ocr_advisory_fired:
            for call in calls:
                code_text = _shell_or_eval_code_text(call)
                if code_text and _matches_local_image_ocr_antipattern(code_text):
                    self.ocr_advisory_fired = True
                    if _OCR_INSTALL_RE.search(code_text) is not None:
                        self.ocr_install_advisory_fired = True
                    prompts.append(LOCAL_IMAGE_OCR_ADVISORY_PROMPT)
                    break
        elif ocr_eligible and self.ocr_advisory_fired and not self.ocr_install_advisory_fired:
            for call in calls:
                code_text = _shell_or_eval_code_text(call)
                if (
                    code_text
                    and _LOCAL_OCR_TOOL_RE.search(code_text) is not None
                    and _OCR_INSTALL_RE.search(code_text) is not None
                ):
                    self.ocr_install_advisory_fired = True
                    prompts.append(LOCAL_IMAGE_OCR_INSTALL_ADVISORY_PROMPT)
                    break

        if (
            not self.scripted_gui_advisory_fired
            and any(_is_gui_tool_name(t.name) for t in tools)
            and _PROMPT_EXPLICIT_GUI_SCRIPT_RE.search(self.initial_user_prompt) is None
        ):
            matched_gui_script = any(
                _matches_active_scripted_gui_invocation(call) for call in calls
            )
            self.scripted_gui_recent_window.append(matched_gui_script)
            if sum(self.scripted_gui_recent_window) >= SCRIPTED_GUI_LOOP_ADVISORY_TURNS:
                self.scripted_gui_advisory_fired = True
                prompts.append(SCRIPTED_GUI_LOOP_ADVISORY_PROMPT)

        all_rapid_polls = not has_errors and all(
            (cmd := _sleep_poll_command_text(call)) is not None
            and _is_non_mutating_status_poll_cmd(cmd)
            for call in calls
        )
        if all_rapid_polls:
            ts = time.monotonic() if now_s is None else now_s
            self.rapid_poll_timestamps.append(ts)
            if (
                not self.rapid_poll_backoff_fired
                and len(self.rapid_poll_timestamps) >= RAPID_POLL_BACKOFF_MIN_TURNS
                and (self.rapid_poll_timestamps[-1] - self.rapid_poll_timestamps[0])
                < RAPID_POLL_BACKOFF_WINDOW_S
            ):
                self.rapid_poll_backoff_fired = True
                prompts.append(RAPID_POLL_BACKOFF_ADVISORY_PROMPT)
        elif not (not has_errors and all(_normalize_tool_name(c.name) == "read" for c in calls)):
            self.rapid_poll_timestamps.clear()

        return prompts


def _is_soft_detached_poll_call(
    call: ToolCall,
    *,
    tracked_pids: Mapping[int, bool] | AbstractSet[int] = frozenset(),
    tracked_logs: AbstractSet[str] = frozenset(),
    exited_pids: AbstractSet[int] = frozenset(),
) -> bool:
    """Return True when ``call`` polls a 5m-TTL soft-detached foreground bash job."""
    cmd = _sleep_poll_command_text(call)
    if cmd is None:
        return False
    for pid in tracked_pids:
        if pid > 0 and re.search(rf"(?<!\d){pid}(?!\d)", cmd):
            return True
    for log_path in tracked_logs:
        if not log_path:
            continue
        if log_path in cmd:
            return True
        base = log_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        if base and base in cmd:
            return True
    for match in _SOFT_DETACHED_LOG_RE.finditer(cmd):
        try:
            pid = int(match.group("pid"))
        except ValueError:
            continue
        if pid not in exited_pids:
            return True
    return False


def _is_pure_passive_wait_call(call: ToolCall) -> bool:
    """Return True iff ``call`` performs passive waiting (and at most passive screenshots/polls)."""
    if _passive_wait_seconds(call) <= 0.0:
        return False
    args = call.arguments
    if isinstance(args, Mapping) and isinstance(args.get("actions"), list):
        actions = args["actions"]
        saw_wait = False
        for item in actions:
            if not isinstance(item, Mapping):
                return False
            action_type = str(item.get("type") or "").strip().lower()
            if action_type in ("wait", "sleep"):
                saw_wait = True
            elif action_type != "screenshot":
                return False
        return saw_wait
    cmd = _sleep_poll_command_text(call)
    if cmd is not None:
        return _is_pure_passive_wait_shell_cmd(cmd)
    norm_name = _normalize_tool_name(call.name)
    return norm_name in ("wait", "sleep") or norm_name.endswith(("_wait", "_sleep"))


def _is_wait_dominated_call(call: ToolCall) -> bool:
    """True for pure passive waits OR wait-dominated mixed refresh/poll batches.

    Matches e.g. ``5 × wait(30) + click(refresh) + screenshot`` (``>= 30s``
    explicit wait with ``<= 2`` trivial non-input actions) while never matching
    real multi-step form/text interactions.
    """
    if _is_pure_passive_wait_call(call):
        return True
    wait_s = _passive_wait_seconds(call)
    if wait_s < WAIT_DOMINATED_MIN_SECONDS:
        return False
    args = call.arguments
    if not (isinstance(args, Mapping) and isinstance(args.get("actions"), list)):
        return False
    trivial_non_wait = 0
    for item in args["actions"]:
        if not isinstance(item, Mapping):
            return False
        atype = str(item.get("type") or "").strip().lower()
        if atype in ("wait", "sleep", "screenshot"):
            continue
        if atype in _WAIT_DOMINATED_TRIVIAL_ACTION_TYPES:
            trivial_non_wait += 1
            if trivial_non_wait > WAIT_DOMINATED_MAX_TRIVIAL_ACTIONS:
                return False
        else:
            return False
    return True


def _is_simple_single_probe_call(call: ToolCall) -> bool:
    """True when ``call`` is a single-tool execution call eligible for batching tips.

    Strictly excludes read/discovery/bookkeeping/GUI tools (``read``, ``glob``,
    ``grep``, ``todo``, ``mcp__*``) so exploratory reads never suffer false nudges.
    """
    norm_name = _normalize_tool_name(call.name)
    return norm_name in _SEQUENTIAL_EXEC_TOOL_NAMES


@dataclass
class _BatchProgress:
    error_fingerprint: str | None = None
    unchanged: bool = False
    warn: bool = False
    limit: tuple[int, int] | None = None
    visual_stagnation_warn: bool = False
    visual_oscillation_warn: bool = False
    sleep_poll_warn: bool = False
    gui_single_action_batch_warn: bool = False
    gui_preserving_batch_hint: bool = False
    sequential_probe_warn: bool = False
    wait_circuit_soft_warn: bool = False


def is_executed_work(result: ToolResult) -> bool:
    """Whether ``result`` is a tool call that really ran, and so moved the run on.

    The progress signal behind every continuation limit. ``__synthetic`` marks a
    call the loop answered without running it (refused, denied, skipped,
    malformed). ``todo`` and ``no_reply`` are bookkeeping: a model that only
    edits its todo list re-arms the todo reminder forever, which is the runaway
    ``LoopConfig.max_follow_up_continuations`` exists to stop.
    """
    return result.tool_name not in ("todo", "no_reply") and not (result.details or {}).get(
        "__synthetic"
    )


def _gui_call_action_stats(call: ToolCall) -> tuple[int, bool]:
    # Return (real_action_count, has_redundant_trailing_screenshot) for one GUI
    # call, ignoring passive "screenshot" items when counting real UI actions.
    args = call.arguments
    if isinstance(args, Mapping):
        actions = args.get("actions")
        if isinstance(actions, (list, tuple)):
            real_actions = 0
            for item in actions:
                if isinstance(item, Mapping):
                    atype = str(item.get("type") or "").strip().lower()
                    if atype != "screenshot":
                        real_actions += 1
                else:
                    real_actions += 1
            has_trailing_shot = (
                len(actions) >= 2
                and isinstance(actions[-1], Mapping)
                and str(actions[-1].get("type") or "").strip().lower() == "screenshot"
            )
            return real_actions, has_trailing_shot
        action = args.get("action")
        if isinstance(action, str) and action.strip().lower() == "screenshot":
            return 0, False
    return 1, False


def _collect_gui_driving_calls(
    calls: Sequence[ToolCall], results: Sequence[ToolResult]
) -> list[ToolCall]:
    # Collect GUI-driving tool calls in this batch (deduplicated by call id).
    gui_calls: list[ToolCall] = []
    call_by_id = {call.id: call for call in calls}
    seen_ids: set[str] = set()
    for call in calls:
        if _is_gui_tool_name(call.name):
            gui_calls.append(call)
            seen_ids.add(call.id)
    for index, result in enumerate(results):
        if not any(isinstance(block, ImageContent) for block in result.content):
            continue
        call = call_by_id.get(result.tool_call_id) or (calls[index] if index < len(calls) else None)
        if call is None or call.id in seen_ids:
            continue
        if _is_gui_driving_visual_call(call.name):
            gui_calls.append(call)
            seen_ids.add(call.id)
    return gui_calls


def _is_multi_action_gui_batch(calls: Sequence[ToolCall], results: Sequence[ToolResult]) -> bool:
    """Return True when a GUI step batched >=2 real (non-screenshot) actions."""
    gui_calls = _collect_gui_driving_calls(calls, results)
    if not gui_calls:
        return False
    return sum(_gui_call_action_stats(call)[0] for call in gui_calls) >= 2


def _has_single_action_gui_call(calls: Sequence[ToolCall], results: Sequence[ToolResult]) -> bool:
    """Return True when a batch contains a single-action GUI-driving call."""
    if _is_multi_action_gui_batch(calls, results):
        return False
    return bool(_collect_gui_driving_calls(calls, results))


@dataclass
class _NoProgressGuard:
    """Bounded streaming detector for unchanged period-1/2/3 tool cycles.

    Keep bounded digest history, never output bodies. Contract advisories can
    look further back for the same action, but cycle detection always compares
    only the last three lags. A changing result breaks that lag's streak; IDs
    and timing do not count as progress. Also tracks clock-masked visual
    stagnation across image-bearing turns and consecutive shell sleep-polling
    streaks to emit early non-destructive strategy-pivot nudges.
    """

    history: deque[_Observation]
    matches: list[int] = field(default_factory=lambda: [0] * NO_PROGRESS_MAX_PERIOD)
    warned: bool = False
    last_visual_digest: str | None = None
    last_visual_raw: bytes | None = None
    visual_stagnation_streak: int = 0
    _recent_visual_digests: deque[str] = field(
        default_factory=lambda: deque(maxlen=VISUAL_OSCILLATION_WINDOW)
    )
    #: Bounded cache of up to ``VISUAL_OSCILLATION_MAX_STATES + 1`` unique
    #: ``(canonical_digest, raw_bytes)`` frames seen in the current oscillation
    #: window so A/B alternation with 1-px cursor or rendering jitter
    #: deduplicates ``A1`` vs ``A2`` cleanly.
    _recent_visual_states: list[tuple[str, bytes]] = field(default_factory=list)
    gui_visual_frames_observed: int = 0
    recent_gui_visual_changed: deque[bool] = field(default_factory=lambda: deque(maxlen=10))
    visual_oscillation_events: int = 0
    last_sleep_poll_sig: str | None = None
    sleep_poll_streak: int = 0
    long_sleep_poll_streak: int = 0
    consecutive_single_action_gui_steps: int = 0
    recent_gui_real_action_counts: deque[int] = field(
        default_factory=lambda: deque(maxlen=GUI_PRESERVING_BATCH_WINDOW)
    )
    redundant_trailing_screenshot_count: int = 0
    consecutive_single_probe_turns: int = 0
    cumulative_fruitless_wait_s: float = 0.0
    wait_circuit_soft_nudged: bool = False
    last_passive_wait_result_digest: bytes | None = None
    #: Active 5m-TTL soft-detached foreground bash PIDs mapped to whether the
    #: PID was live in the OS when registered (``False`` for synthetic test PIDs).
    soft_detached_jobs: dict[int, bool] = field(default_factory=dict)
    soft_detached_pid_logs: dict[int, str] = field(default_factory=dict)
    soft_detached_logs: set[str] = field(default_factory=set)
    exited_soft_detached_pids: set[int] = field(default_factory=set)

    @property
    def gui_visually_stalled(self) -> bool:
        """True when GUI visual progress is genuinely stalled or no visuals exist.

        Returns ``True`` when:
        - No visual frames have been compared yet (preserves text-only GUI loop
          protection and non-visual accessibility loops), OR
        - Current stagnation streak ``>= 2``, OR
        - At least 4 of the last 10 frames (``>= 40%``) were perceptually
          unchanged, OR
        - Visual A/B oscillation has fired and has not yet cleared via non-GUI
          workspace progress or sustained visual recovery.

        Returns ``False`` when screenshots are actively advancing (e.g.
        ``>= 70%`` of recent frames changed and not currently stuck).
        """
        if self.gui_visual_frames_observed == 0:
            return True
        if self.visual_stagnation_streak >= 2 or self.visual_oscillation_events > 0:
            return True
        if len(self.recent_gui_visual_changed) >= 4:
            unchanged_recent = sum(1 for ch in self.recent_gui_visual_changed if not ch)
            return unchanged_recent * 10 >= len(self.recent_gui_visual_changed) * 4
        return False

    def observe_batch(
        self,
        calls: list[ToolCall],
        results: list[ToolResult],
        injected_intents: list[bool],
        *,
        check_unchanged: bool,
    ) -> _BatchProgress:
        batch = _BatchProgress()
        if len(calls) != len(results):
            self.reset()
            return batch
        if not calls:
            return batch
        # Snapshot before observing ANY member. Repeated actions in this batch
        # cannot support one another; the latest prior state wins over older matches.
        previous = {obs.action: obs for obs in self.history} if check_unchanged else {}
        batch.unchanged = bool(previous)
        errors = (
            hashlib.sha256()
            if all(r.is_error or bool((r.details or {}).get("cell_raised")) for r in results)
            else None
        )
        had_abort_or_skip = False
        batch_visual: tuple[str, bytes] | None = None
        had_non_gui_work_call = False
        result_digests: list[bytes] = []
        for call, result, injected in zip(calls, results, injected_intents, strict=True):
            if result.text in (ABORTED_RESULT_TEXT, SKIPPED_RESULT_TEXT):
                self.reset()
                batch.unchanged = False
                errors = None
                had_abort_or_skip = True
                batch_visual = None
                had_non_gui_work_call = False
                result_digests.append(b"")
                continue
            action = _action_digest(call, injected)
            value, visual_sample = self._result_digest_and_visual_sample(result)
            result_digests.append(value)
            if _normalize_tool_name(call.name) in _VISUAL_OSCILLATION_RESET_TOOL_NAMES:
                had_non_gui_work_call = True
            # Feed only GUI-driving tool frames into visual stagnation and
            # oscillation tracking — never file reads (``read``/``read_file``)
            # or read-only desktop helpers (``desktop_inspect_region``).
            if visual_sample is not None and _is_gui_driving_visual_call(call.name):
                batch_visual = visual_sample
            if errors is not None:
                errors.update(action)
                errors.update(value)
            details = result.details or {}
            observation = _Observation(
                action,
                value,
                not (
                    result.is_error
                    or details.get(FAULT_KEY)
                    or details.get(OUTPUT_LIMIT_KEY)
                    or details.get("partial_result")
                    or details.get("__synthetic")
                ),
            )
            if batch.unchanged:
                prior = previous.get(action)
                batch.unchanged = (
                    observation.complete
                    and prior is not None
                    and prior.complete
                    and prior.result == value
                )
            period, repetitions = self._observe(observation)
            if repetitions >= NO_PROGRESS_LIMIT and batch.limit is None:
                batch.limit = period, repetitions
            if repetitions >= NO_PROGRESS_WARNING and not self.warned:
                self.warned = True
                batch.warn = True
        if not had_abort_or_skip:
            # A non-GUI shell or file mutation (``bash``/``eval``/``write``/``edit``)
            # between GUI frames marks real workspace progress; reset the oscillation
            # window so legitimate A/B side-by-side comparisons never trip false nudges.
            if had_non_gui_work_call:
                self._recent_visual_digests.clear()
                self._recent_visual_states.clear()
                self.visual_oscillation_events = 0
            had_prior_visual = self.last_visual_digest is not None
            is_same_screen = False
            visual_mad = 0.0
            if batch_visual is not None:
                cur_digest, cur_raw = batch_visual
                if self.last_visual_digest is not None:
                    if cur_digest == self.last_visual_digest:
                        is_same_screen = True
                        visual_mad = 0.0
                    elif self.last_visual_raw is not None:
                        from local_operator.imaging import perceptual_screens_similar

                        is_same_screen, visual_mad = perceptual_screens_similar(
                            self.last_visual_raw, cur_raw
                        )
                    else:
                        visual_mad = 255.0
                if had_prior_visual:
                    self.gui_visual_frames_observed += 1
                    self.recent_gui_visual_changed.append(not is_same_screen)
                if is_same_screen:
                    self.visual_stagnation_streak += 1
                    canonical_digest = self.last_visual_digest or cur_digest
                else:
                    self.last_visual_digest = cur_digest
                    self.last_visual_raw = cur_raw
                    self.visual_stagnation_streak = 1
                    canonical_digest = cur_digest
                if (
                    self.visual_stagnation_streak >= VISUAL_STAGNATION_WARNING
                    and self.visual_stagnation_streak % VISUAL_STAGNATION_WARNING == 0
                ):
                    batch.visual_stagnation_warn = True
                # Track recent clock-masked GUI-driving visual states to detect
                # 2-state UI toggle/scroll oscillation (e.g. A/B/A/B) that resets
                # ``visual_stagnation_streak`` every step. Require >=
                # VISUAL_OSCILLATION_MIN_TRANSITIONS (5) state transitions over
                # VISUAL_OSCILLATION_WINDOW (10) frames so one-way screen changes
                # or short A/B checks never trigger a false positive, and let
                # ``visual_stagnation_warn`` own pure 1-state freezes.
                # Canonicalize against all unique states in the current
                # oscillation window (bounded to <= 3 cached raw frames) so
                # A/B oscillation with 1-px cursor/render jitter still collapses
                # ``A1``/``A2`` and ``B1``/``B2`` into 2 distinct states.
                osc_digest = canonical_digest
                matched_cached = False
                if self._recent_visual_states:
                    from local_operator.imaging import (
                        perceptual_screens_similar as _osc_similar,
                    )

                    for state_digest, state_raw in self._recent_visual_states:
                        if osc_digest == state_digest:
                            matched_cached = True
                            break
                        similar, _osc_mad = _osc_similar(state_raw, cur_raw)
                        if similar:
                            osc_digest = state_digest
                            matched_cached = True
                            break
                if not matched_cached:
                    self._recent_visual_states.append((osc_digest, cur_raw))
                    if len(self._recent_visual_states) > VISUAL_OSCILLATION_MAX_STATES + 1:
                        self._recent_visual_states.pop(0)
                self._recent_visual_digests.append(osc_digest)
                if len(self._recent_visual_digests) == VISUAL_OSCILLATION_WINDOW:
                    unique_states = len(set(self._recent_visual_digests))
                    if 1 < unique_states <= VISUAL_OSCILLATION_MAX_STATES:
                        transitions = sum(
                            1
                            for prev, nxt in zip(
                                self._recent_visual_digests,
                                list(self._recent_visual_digests)[1:],
                            )
                            if prev != nxt
                        )
                        if transitions >= VISUAL_OSCILLATION_MIN_TRANSITIONS:
                            batch.visual_oscillation_warn = True
                            self.visual_oscillation_events += 1
                            self._recent_visual_digests.clear()
                            self._recent_visual_states.clear()
                # Clear a prior oscillation latch once the agent sustains 4
                # consecutive changing frames across > VISUAL_OSCILLATION_MAX_STATES
                # distinct visual states (proving genuine forward progress rather
                # than continued A/B toggling).
                if (
                    self.visual_oscillation_events > 0
                    and not batch.visual_oscillation_warn
                    and self.visual_stagnation_streak < 2
                    and len(self.recent_gui_visual_changed) >= 4
                    and all(list(self.recent_gui_visual_changed)[-4:])
                    and len(self._recent_visual_digests) >= 4
                    and len(set(list(self._recent_visual_digests)[-4:]))
                    > VISUAL_OSCILLATION_MAX_STATES
                ):
                    self.visual_oscillation_events = 0
            sleep_sigs = [_sleep_poll_signature(call) for call in calls]
            sleep_durs = [_sleep_poll_duration_seconds(call) for call in calls]
            has_errors = any(r.is_error for r in results)
            if (
                sleep_durs
                and all(d is not None and d >= LONG_SLEEP_POLL_MIN_SECONDS for d in sleep_durs)
                and not has_errors
            ):
                self.long_sleep_poll_streak += 1
            else:
                self.long_sleep_poll_streak = 0

            if (
                self.long_sleep_poll_streak >= LONG_SLEEP_POLL_WARNING
                and self.long_sleep_poll_streak % LONG_SLEEP_POLL_WARNING == 0
            ):
                batch.sleep_poll_warn = True
                # Reset short-streak counter so the very next turn does not double-nudge.
                self.sleep_poll_streak = 0
                self.last_sleep_poll_sig = None
            elif (
                sleep_sigs
                and all(sig is not None for sig in sleep_sigs)
                and len(set(sleep_sigs)) == 1
                and not has_errors
            ):
                sig = sleep_sigs[0]
                if sig == self.last_sleep_poll_sig:
                    self.sleep_poll_streak += 1
                else:
                    self.last_sleep_poll_sig = sig
                    self.sleep_poll_streak = 1
                if (
                    self.sleep_poll_streak >= SLEEP_POLL_WARNING
                    and self.sleep_poll_streak % SLEEP_POLL_WARNING == 0
                ):
                    batch.sleep_poll_warn = True
            else:
                self.last_sleep_poll_sig = None
                self.sleep_poll_streak = 0
            # Track consecutive single-action GUI turns: reset on any multi-action
            # GUI batch (>=2 real non-screenshot actions), non-GUI workspace
            # progress, or non-GUI turn; increment on single-action GUI steps.
            if (
                not had_non_gui_work_call
                and not has_errors
                and _has_single_action_gui_call(calls, results)
            ):
                self.consecutive_single_action_gui_steps += 1
                if self.consecutive_single_action_gui_steps >= GUI_SINGLE_ACTION_BATCH_WARNING:
                    batch.gui_single_action_batch_warn = True
            else:
                self.consecutive_single_action_gui_steps = 0

            # Track GUI-preserving batching density & redundant trailing
            # screenshot items independently of programmatic-pivot nudges.
            if had_non_gui_work_call:
                self.recent_gui_real_action_counts.clear()
            elif not has_errors:
                gui_driving_calls = _collect_gui_driving_calls(calls, results)
                if gui_driving_calls:
                    batch_real_actions = 0
                    batch_trailing_shot = False
                    for gcall in gui_driving_calls:
                        real_cnt, trailing_shot = _gui_call_action_stats(gcall)
                        batch_real_actions += real_cnt
                        if trailing_shot:
                            batch_trailing_shot = True
                    self.recent_gui_real_action_counts.append(batch_real_actions)
                    if batch_trailing_shot:
                        self.redundant_trailing_screenshot_count += 1
                    if (
                        len(self.recent_gui_real_action_counts) == GUI_PRESERVING_BATCH_WINDOW
                        and sum(self.recent_gui_real_action_counts)
                        <= GUI_PRESERVING_BATCH_WINDOW * GUI_PRESERVING_BATCH_MAX_AVG_ACTIONS
                    ) or (
                        self.redundant_trailing_screenshot_count
                        >= GUI_REDUNDANT_TRAILING_SCREENSHOT_THRESHOLD
                    ):
                        batch.gui_preserving_batch_hint = True

            # Track consecutive single-tool execution turns (eval/bash/write/
            # edit). Strictly excludes read/glob/grep/todo/mcp__* and resets on
            # any multi-tool batch, error, or read/discovery/GUI call.
            if len(calls) == 1 and not has_errors and _is_simple_single_probe_call(calls[0]):
                self.consecutive_single_probe_turns += 1
                if self.consecutive_single_probe_turns >= SEQUENTIAL_PROBE_BATCH_WARNING:
                    batch.sequential_probe_warn = True
            else:
                self.consecutive_single_probe_turns = 0

            # Track 5m-TTL soft-detached foreground bash jobs so polling a
            # healthy running soft-detached PID/log stays orthogonal to the
            # fruitless-wait circuit breaker.
            newly_soft_detached = False
            for r in results:
                r_details = r.details or {}
                if r_details.get("soft_detached"):
                    newly_soft_detached = True
                    det_pid = r_details.get("pid")
                    det_log = r_details.get("log_path")
                    if isinstance(det_pid, int) and not isinstance(det_pid, bool) and det_pid > 0:
                        self.exited_soft_detached_pids.discard(det_pid)
                        self.soft_detached_jobs[det_pid] = _pid_is_alive(det_pid)
                        if isinstance(det_log, str) and det_log.strip():
                            self.soft_detached_pid_logs[det_pid] = det_log.strip()
                    if isinstance(det_log, str) and det_log.strip():
                        self.soft_detached_logs.add(det_log.strip())

            # Cumulative fruitless passive wait accounting (covers pure passive
            # shell sleep/poll commands, pure wait MCP actions, AND wait-dominated
            # mixed refresh/poll batches such as ``5×wait(30) + click(refresh)``).
            # Resets cleanly whenever real non-wait progress work runs, a non-wait
            # GUI interaction runs, poll text advances, or a major visual change
            # (``visual_mad >= WAIT_RESET_SIGNIFICANT_MAD``) occurs. Trivial
            # refresh/spinner/clock ticks (``visual_mad < 8.0``) do NOT reset the
            # wait accumulator. Caller gates enforcement strictly on
            # remaining_wall_s_provider + autonomous_checkpoints (100% #5622
            # no-op on uncapped sessions).
            visual_actually_changed = (
                batch_visual is not None and had_prior_visual and not is_same_screen
            )
            had_non_wait_progress_work = newly_soft_detached
            batch_wait_s = 0.0
            wait_digests: list[bytes] = []
            has_non_wait_gui_work = False
            polled_soft_cmds: list[str] = []
            for idx_call, (c, r) in enumerate(zip(calls, results, strict=True)):
                if (r.details or {}).get("wait_circuit_breaker"):
                    continue
                if _is_soft_detached_poll_call(
                    c,
                    tracked_pids=self.soft_detached_jobs,
                    tracked_logs=self.soft_detached_logs,
                    exited_pids=self.exited_soft_detached_pids,
                ):
                    soft_cmd = _sleep_poll_command_text(c)
                    if soft_cmd is not None:
                        polled_soft_cmds.append(soft_cmd)
                    continue
                if _is_wait_dominated_call(c):
                    batch_wait_s += _passive_wait_seconds(c)
                    wait_digests.append(result_digests[idx_call])
                elif is_executed_work(r) and not r.is_error:
                    if _normalize_tool_name(c.name) in _VISUAL_OSCILLATION_RESET_TOOL_NAMES:
                        had_non_wait_progress_work = True
                    else:
                        has_non_wait_gui_work = True

            # Once a real soft-detached PID has exited AND been polled (so the
            # model observed completion), retire it from exemption so an
            # infinite loop polling a dead PID can still be caught later.
            if polled_soft_cmds and self.soft_detached_jobs:
                for tracked_pid, was_alive in list(self.soft_detached_jobs.items()):
                    if not was_alive or _pid_is_alive(tracked_pid):
                        continue
                    tracked_log = self.soft_detached_pid_logs.get(tracked_pid, "")
                    tracked_base = (
                        tracked_log.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] if tracked_log else ""
                    )
                    if any(
                        re.search(rf"(?<!\d){tracked_pid}(?!\d)", sc)
                        or (tracked_log and tracked_log in sc)
                        or (tracked_base and tracked_base in sc)
                        for sc in polled_soft_cmds
                    ):
                        self.soft_detached_jobs.pop(tracked_pid, None)
                        self.soft_detached_pid_logs.pop(tracked_pid, None)
                        if tracked_log:
                            self.soft_detached_logs.discard(tracked_log)
                        self.exited_soft_detached_pids.add(tracked_pid)

            wait_output_changed = False
            cur_wait_digest: bytes | None = None
            if wait_digests and batch_visual is None:
                cur_wait_digest = hashlib.sha256(b"".join(wait_digests)).digest()
                if (
                    self.last_passive_wait_result_digest is not None
                    and cur_wait_digest != self.last_passive_wait_result_digest
                ):
                    wait_output_changed = True

            if had_non_wait_progress_work:
                self.cumulative_fruitless_wait_s = 0.0
                self.wait_circuit_soft_nudged = False
                self.last_passive_wait_result_digest = None
            elif batch_wait_s == 0.0 and (visual_actually_changed or has_non_wait_gui_work):
                self.cumulative_fruitless_wait_s = 0.0
                self.wait_circuit_soft_nudged = False
                self.last_passive_wait_result_digest = None
            elif batch_wait_s > 0.0:
                major_visual_change = (
                    visual_actually_changed and visual_mad >= WAIT_RESET_SIGNIFICANT_MAD
                )
                if major_visual_change or wait_output_changed:
                    self.cumulative_fruitless_wait_s = 0.0
                    self.wait_circuit_soft_nudged = False
                else:
                    self.cumulative_fruitless_wait_s += batch_wait_s
                    if not self.wait_circuit_soft_nudged and (
                        self.cumulative_fruitless_wait_s >= WAIT_CIRCUIT_BREAKER_SOFT_S
                        or batch_wait_s > WAIT_CIRCUIT_BREAKER_SINGLE_BATCH_SOFT_S
                    ):
                        batch.wait_circuit_soft_warn = True
                        self.wait_circuit_soft_nudged = True
                if cur_wait_digest is not None:
                    self.last_passive_wait_result_digest = cur_wait_digest
        batch.error_fingerprint = errors.hexdigest() if errors is not None else None
        return batch

    @staticmethod
    def _result_digest_and_visual_sample(
        result: ToolResult,
    ) -> tuple[bytes, tuple[str, bytes] | None]:
        # Include media content and its type, never capture provenance: a new
        # revision can still show identical pixels. For decodable ImageContent,
        # hash its full-resolution clock-masked pixel digest (zero downscaling,
        # zero quantization) so ticking OS clocks never disguise a stalled loop
        # while every real single-character UI update stays 100% distinct; fall
        # back to raw base64 SHA-256 when decoding fails. Narrow on the CLASS,
        # not on ``block.type``, so pyright can see the media fields cleanly.
        last_visual: tuple[str, bytes] | None = None
        blocks: list[Any] = []
        for block in result.content:
            if isinstance(block, ImageContent):
                digest, raw = _decode_image_and_clock_masked_digest(block)
                if digest is not None and raw is not None:
                    last_visual = (digest, raw)
                    media_digest = f"clock_masked:{digest}"
                else:
                    media_digest = hashlib.sha256(
                        block.data.encode("utf-8", "surrogatepass")
                    ).hexdigest()
                blocks.append(
                    {
                        "type": block.type,
                        "mime_type": block.mime_type,
                        "sha256": media_digest,
                    }
                )
            elif isinstance(block, (AudioContent, DocumentContent)):
                blocks.append(
                    {
                        "type": block.type,
                        "mime_type": block.mime_type,
                        "sha256": hashlib.sha256(
                            block.data.encode("utf-8", "surrogatepass")
                        ).hexdigest(),
                    }
                )
            else:
                blocks.append(block.model_dump(mode="json"))
        payload = json.dumps([result.is_error, blocks], sort_keys=True, default=str)
        return (
            hashlib.sha256(payload.encode("utf-8", "surrogatepass")).digest(),
            None if result.is_error else last_visual,
        )

    @staticmethod
    def _result_digest(result: ToolResult) -> bytes:
        return _NoProgressGuard._result_digest_and_visual_sample(result)[0]

    def _observe(self, digest: _Observation) -> tuple[int, int]:
        best = (1, 1)
        for index in range(NO_PROGRESS_MAX_PERIOD):
            period = index + 1
            self.matches[index] = (
                self.matches[index] + 1
                if len(self.history) >= period and self.history[-period] == digest
                else 0
            )
            repetitions = 1 + self.matches[index] // period
            if repetitions > best[1]:
                best = period, repetitions
        if not any(self.matches):
            self.warned = False
        self.history.append(digest)
        return best

    def reset(self) -> None:
        self.history.clear()
        self.matches = [0] * NO_PROGRESS_MAX_PERIOD
        self.warned = False
        self.last_visual_digest = None
        self.last_visual_raw = None
        self.visual_stagnation_streak = 0
        self._recent_visual_digests.clear()
        self._recent_visual_states.clear()
        self.gui_visual_frames_observed = 0
        self.recent_gui_visual_changed.clear()
        self.visual_oscillation_events = 0
        self.last_sleep_poll_sig = None
        self.sleep_poll_streak = 0
        self.long_sleep_poll_streak = 0
        self.consecutive_single_action_gui_steps = 0
        self.recent_gui_real_action_counts.clear()
        self.redundant_trailing_screenshot_count = 0
        self.consecutive_single_probe_turns = 0
        self.cumulative_fruitless_wait_s = 0.0
        self.wait_circuit_soft_nudged = False
        self.last_passive_wait_result_digest = None
        self.soft_detached_jobs.clear()
        self.soft_detached_pid_logs.clear()
        self.soft_detached_logs.clear()
        self.exited_soft_detached_pids.clear()


# ``AgentLoop._model_turn`` sits at pyright's code-flow complexity ceiling
# (``reportGeneralTypeIssues``: "Code is too complex to analyze"). Every inline
# conditional and short-circuit adds a flow branch inside its stream loop, and
# once the function crosses the ceiling pyright stops type-checking it at all.
# The two inline-UI decisions below were inlined there at first; together with
# an unrelated ``except`` clause added on main they tipped it over. They live
# here so the function's own branch count stays put. Prefer this pattern for any
# new per-call decision in ``_model_turn`` rather than adding another branch.


def _inline_ui_hint_for(config: LoopConfig, model: "ModelSpec") -> str | None:
    """This call's request-only discovery hint, re-resolved per provider call."""
    # Resolved per call, not per run: a folded steer can change the input
    # surface between requests (see ``LoopConfig.get_inline_ui_hint``). Resolved
    # for ``model``, the spec the request is built with, so head-row placement
    # (bound into signed thinking on Anthropic) cannot tear from the request.
    return config.get_inline_ui_hint(model) if config.get_inline_ui_hint else None


def _native_replay_floor_for(config: LoopConfig) -> str | None:
    """This call's inline-UI replay floor, read per call beside the hint."""
    # ``get_native_replay_floor`` is optional on ``LoopConfig``; an embedder that
    # does not supply it replays native signed thinking as before (no floor).
    return config.get_native_replay_floor() if config.get_native_replay_floor is not None else None


def _provider_turn_start(
    request: ChatRequest, event: StreamStartEvent, model: ModelSpec
) -> ProviderTurnStartEvent:
    """The harness "on the wire" boundary for one provider stream start."""
    # A native continuation names the selector it actually reached, which can
    # differ from the run's resolved model; fall back to that model otherwise.
    # Every field passes the one-turn-secret public-text boundary.
    provider, model_id = event._native_selector or (model.provider, model.model_id)
    return ProviderTurnStartEvent(
        response_id=one_turn_public_text(request, event.response_id),
        provider=one_turn_public_text(request, provider),
        model_id=one_turn_public_text(request, model_id),
    )


async def _abortable_stream(
    stream: AsyncIterator[StreamEvent],
    signal: AbortSignal | None,
    *cuts: AbortSignal | None,
) -> AsyncIterator[StreamEvent]:
    """Yield from ``stream`` but stop as soon as ``signal`` aborts."""
    # A provider stream is an ``async for`` parked in ``await``: between two
    # tokens the loop is inside the socket read, and nothing there consults the
    # abort flag. Aborting mid-stream therefore did nothing until the model's
    # NEXT event arrived - for a model that had gone quiet (a long reasoning
    # block, a stalled connection, a slow first token) that is seconds of a UI
    # still painting a turn the user has already stopped, and on a wedged
    # connection it is the read timeout.
    #
    # The stream is drained by a PUMP TASK feeding a queue, and the abort cancels
    # that task. The cancellation lands inside the socket read, which is what
    # actually releases the provider connection; the consumer here is woken by
    # the same event and simply stops. Ending quietly rather than raising is what
    # keeps the caller simple - the loop sees the stream finish, and its existing
    # ``signal.aborted`` check labels the turn ``aborted``, pairs every dangling
    # tool call, and emits the events a stopped turn owes the UI.
    #
    # A pump rather than the obvious "race each pull against the signal": racing
    # per event costs two tasks and an ``asyncio.wait`` per token. Over a
    # 4000-delta response (an ordinary long answer), measured on an M-series Mac:
    # a bare ``async for`` takes single-digit milliseconds, this pump takes
    # single-digit milliseconds too, and the per-event race takes roughly **1.5
    # SECONDS** - three orders of magnitude worse, and a visible stutter in the
    # very stream this function exists to make more responsive. The pump pays one
    # task for the whole stream instead of one per token.
    #
    # The queue is unbounded, which is safe for a reason specific to this caller:
    # ``_model_turn`` already accumulates every delta of the response in
    # ``text_parts``, so a transient second reference to data the loop is holding
    # anyway cannot change the memory profile. In practice the queue stays near
    # empty - the producer is network-bound and the consumer is not.
    #
    # ``cut`` is a second, CONSUMER-OWNED stop for this one stream: the loop's
    # in-stream degeneration guard (``harness.degeneration``) fires it when the
    # response has collapsed into a verbatim loop. It ends the stream exactly the
    # way an abort does -- same pump cancellation inside the socket read, same
    # quiet end -- but it is deliberately NOT merged into ``signal``: the
    # caller's signal means "the user stopped the run", the loop reads it after
    # the stream to label the turn ``aborted``, and the provider holds its own
    # reference to it. A guard stop is not a user stop and must reach neither. A
    # watcher per signal rather than ``AbortSignal.any_of``: these watchers die
    # in the ``finally`` below on every exit, so nothing outlives the stream.
    signals = [s for s in (signal, *cuts) if s is not None]
    if not signals:
        async for event in stream:
            yield event
        return

    queue: asyncio.Queue[StreamEvent] = asyncio.Queue()
    finished = asyncio.Event()

    async def pump() -> None:
        async for event in stream:
            queue.put_nowait(event)

    task = asyncio.ensure_future(pump())
    # A DONE CALLBACK, not the pump's own ``finally``. ``ensure_future`` only
    # SCHEDULES the coroutine, so a cancel landing before the body runs — which
    # is exactly the pre-aborted fast path below — never executes any statement
    # inside ``pump``, ``finally`` included. Waking the consumer from a
    # ``finally`` therefore deadlocked the turn permanently: the queue stayed
    # empty, the event was never set, and the drain parked forever on a wake-up
    # nobody was going to send. A done callback fires for a task cancelled
    # before it starts, which is the whole difference. (Same hazard the batch
    # drain documents and defends against; this is the second instance of it.)
    task.add_done_callback(lambda _task: finished.set())
    watchers = [asyncio.ensure_future(_cancel_when_aborted(s, task)) for s in signals]
    # An abort that has ALREADY fired must not be missed: the watcher only gets
    # to run on the next loop pass, by which time the pump could have consumed
    # the whole stream and spent a request the user had stopped.
    if any(s.aborted for s in signals):
        task.cancel()

    try:
        while True:
            if not queue.empty():
                yield queue.get_nowait()
                continue
            if task.done():
                # Drained AND the producer is finished. Surface a provider
                # failure the way an unwrapped ``async for`` would, so the
                # caller's error handling is unchanged by this wrapper; a
                # cancellation is the abort and is deliberately not re-raised.
                with contextlib.suppress(asyncio.CancelledError):
                    task.result()
                return
            getter = asyncio.ensure_future(queue.get())
            ended = asyncio.ensure_future(finished.wait())
            try:
                done, _pending = await asyncio.wait(
                    {getter, ended}, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                for pending in (getter, ended):
                    if not pending.done():
                        pending.cancel()
            if getter in done:
                yield getter.result()
    finally:
        for watcher in watchers:
            watcher.cancel()
        if not task.done():
            task.cancel()
        with contextlib.suppress(BaseException):
            await task


async def _cancel_when_aborted(signal: AbortSignal, task: asyncio.Task[None]) -> None:
    """Cancel ``task`` when ``signal`` fires. Split out so the watcher holds no
    reference to the generator frame it belongs to."""
    await signal.wait()
    task.cancel()


def _session_cwd(context: "LoopContext") -> str | None:
    """The root the READER resolves a relative path against, or None."""
    # One definition for both redaction sites, because it is the same value the
    # reader itself uses: ``_safe_cwd`` hands ``context.cwd`` to
    # ``_resolve_workspace_path`` in every reading tool, and this is the loop's
    # view of that same field. A site that reconstructed it from the process CWD
    # is exactly the divergence the guard-area exemption must not have (see
    # ``harness/guard_area.py``).
    return context.tool_context.cwd if context.tool_context is not None else None


def _call_arguments(context: "LoopContext", tool_call_id: str) -> dict[str, Any]:
    """The ORIGINAL arguments of the call a result belongs to, for the redaction hook."""
    # Recorded at DISPATCH by ``_runner_result``, where ``item.args`` -- what the
    # tool is actually run with -- is in hand, and CONSUMED here (popped) so the
    # recording does not outlive the result it belongs to.
    #
    # ``context.messages`` is deliberately NOT the source. The assistant turn the
    # loop stores there is the SCRUBBED copy (``_scrub_history_arguments``), kept
    # for persistence/replay, while the tool that ran -- and the reader inside it
    # -- saw the ORIGINAL. Searching ``messages`` therefore hands this hook a
    # different string than the reader resolved, and the two disagree exactly where
    # it matters: a credential-SHAPED path segment makes the guard resolve
    # ``[redacted]/../...`` while the reader resolved ``<shape>/../...``. Those are
    # identical bytes after scrubbing, so the control sees a guard-area read
    # (escalation ``[True]``) while the attack is silently cleared (``[]``) -- in
    # both ``read`` and ``grep``. R3-1 against PR #1502.
    #
    # The ``messages`` search remains as a FALLBACK only for calls that never
    # dispatched -- a planning failure, or a synthetic result the loop invented --
    # where nothing was recorded and the stored arguments are all there is. It is
    # reached only when ``config.redact_tool_result`` is set, and the record is
    # only written under that same condition, so an unconfigured hook leaves this
    # empty either way.
    recorded = context.original_call_args.pop(tool_call_id, None)
    if recorded is not None:
        return recorded
    # ``reversed`` because the result being appended belongs to the most recent
    # batch.
    for message in reversed(context.messages):
        # ``AgentMessage`` is ``Message | CustomMessage`` and only the former
        # carries tool calls; a notice parked beside the batch is skipped rather
        # than assumed absent.
        if not isinstance(message, Message):
            continue
        for call in message.tool_calls:
            if call.id == tool_call_id:
                return call.arguments
    return {}


def _exempt_verdict_recorder(
    context: "LoopContext", tool_name: str, tool_call_id: str
) -> Callable[[str, bool], None]:
    """The callback a READER uses to publish the path it just resolved."""
    # Installed on ``ToolContext.record_resolved_path`` for the duration of ONE call
    # whose result will be redacted, and called by ``execute_read``/``execute_grep``
    # at the resolution they are about to open. The membership test is
    # :func:`guard_area.resolves_to_exempt_source`, so the exemption's one definition
    # stays with the exemption.
    #
    # Two properties are enforced HERE rather than by convention, because the hook
    # sits on a context every dispatched tool receives (PR #1502 review round 6, M1):
    #
    # * **the id is the loop's**, captured from the call this recorder was made for,
    # never an argument a tool body can supply -- so one call cannot file a verdict
    # against another call's id;
    # * **only a READING tool may confer it**: a tool outside
    # :data:`guard_area.READING_TOOLS` filing anything files ``False``, which is the
    # escalating reading. Before this seam existed the matcher itself enforced that
    # with a tool-name check; it is restated here so the property survives the move.
    #
    # A reader that never resolves (a scheme handle, a validation failure) records
    # nothing, and the redaction then falls back to resolving for itself -- the
    # escalating direction, unchanged.

    def record(resolved: str, resolvable: bool) -> None:
        if tool_name not in READING_TOOLS:
            context.exempt_source_verdicts[tool_call_id] = False
            return
        context.exempt_source_verdicts[tool_call_id] = resolves_to_exempt_source(
            resolved, resolvable
        )

    return record


def _exempt_source_verdict(context: "LoopContext", tool_call_id: str) -> bool | None:
    """The guard-area verdict the READER recorded for the result being redacted."""
    # Recorded by the reader itself, at the resolution it is about to open
    # (:func:`_exempt_verdict_recorder`), and CONSUMED here (popped), the same
    # dispatch/consume shape as :func:`_call_arguments` beside it. ``None`` means
    # this call never resolved -- a planning failure, a synthetic result, a scheme
    # handle -- so ``exempt_from_escalation`` falls back to resolving the verdict
    # itself, which escalates.
    #
    # Consuming the reader's own answer rather than re-deriving it is the whole
    # point (R3-2, R4-1 and R5 against PR #1502): every other resolution is a
    # second MOMENT as well as a second input, and a symlink moved in that gap --
    # by a same-batch sibling, by a background process, by anything -- decided the
    # verdict for bytes the reader had already taken from a file the exemption does
    # not cover.
    return context.exempt_source_verdicts.pop(tool_call_id, None)


def _scrub_argument_value(value: Any, redact: Callable[[str], str]) -> tuple[Any, bool]:
    """Recursively scrub every string in a JSON-ish argument value."""
    # Recursive rather than top-level because an argument may be a dict or a list
    # of dicts (a batch of paths, a structured query), and a credential in one of
    # those positions is persisted exactly like a top-level one.
    if isinstance(value, str):
        scrubbed = redact(value)
        return scrubbed, scrubbed != value
    if isinstance(value, dict):
        changed = False
        result: dict[Any, Any] = {}
        for key, item in value.items():
            new_item, item_changed = _scrub_argument_value(item, redact)
            result[key] = new_item
            changed = changed or item_changed
        return result, changed
    if isinstance(value, (list, tuple)):
        changed = False
        items: list[Any] = []
        for item in value:
            new_item, item_changed = _scrub_argument_value(item, redact)
            items.append(new_item)
            changed = changed or item_changed
        return items, changed
    return value, False


#: One JSON string token of a (possibly truncated) argument document: the opening quote, the
#: body up to the closing quote (``\\.`` consumes an escape pair, so an escaped quote never
#: ends it), and the closing quote -- empty when the stream was cut inside the string.
_JSON_STRING_TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)("?)', re.DOTALL)

#: A well-formed JSON escape. Used only when ``json.loads`` rejects a body (a truncated
#: ``\\u00`` at the cut, a model's invalid escape) so the rest of the string is still judged.
_JSON_ESCAPE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])')
_JSON_SIMPLE_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_JSON_KEY_COLON = re.compile(r"\s*:")


def _decode_json_string_body(body: str) -> str:
    """The characters a JSON string BODY denotes: ``\\n`` -> a real newline, ``\\"`` -> ``"``."""
    try:
        decoded = json.loads(f'"{body}"')
    except ValueError:
        return _JSON_ESCAPE.sub(
            lambda m: (
                chr(int(m.group(1)[1:], 16))
                if m.group(1)[0] == "u"
                else _JSON_SIMPLE_ESCAPES[m.group(1)]
            ),
            body,
        )
    return decoded if isinstance(decoded, str) else body


def _scrub_json_string_values(text: str, redact: Callable[[str], str]) -> str:
    """Scrub the JSON string VALUES in ``text``, judged as the characters they denote."""
    # The raw carrier (``raw_arguments``) is JSON TEXT: a newline inside a string value is
    # the two characters backslash-n, and the shape rules' word-boundary and line-start
    # anchors cannot see it (QA on PR #2133, Q-1 / Q-7). This pass closes that gap exactly:
    # each string value's body is DECODED (``\n`` -> a real newline), judged on its own --
    # the same characters, judged the same way as ``arguments`` gets -- and only a value the
    # scrub changed is re-encoded. Everything else keeps the exact bytes the provider sent.
    #
    # Works whether or not ``text`` parses: an unterminated body (a stream cut mid-call, the
    # fragment ``_assemble_tool_call`` leaves beside empty ``arguments``) is judged as the
    # truncated value it is.
    #
    # THIS pass skips a string that is recognisably an object KEY (a closing quote followed by
    # a colon), because a masked key would rename the argument -- mirroring
    # ``_scrub_argument_value``, which scrubs values only. The claim is scoped to this pass:
    # pass 1 (``redact`` over the whole rendering) can still rewrite a key-shaped string, and
    # is deliberately untouched -- its spans are what the shape corpus pins.

    def judge(match: re.Match[str]) -> str:
        body, closing = match.group(1), match.group(2)
        if closing and _JSON_KEY_COLON.match(text, match.end()):
            return match.group(0)
        decoded = _decode_json_string_body(body)
        scrubbed = redact(decoded)
        if scrubbed == decoded:
            return match.group(0)
        return '"' + json.dumps(scrubbed)[1:-1] + closing

    return _JSON_STRING_TOKEN.sub(judge, text)


def _scrub_raw_arguments(raw: str, redact: Callable[[str], str]) -> str:
    """The copy of a call's ``raw_arguments`` that history stores and replays."""
    # **The defect this fixes (QA on PR #2133, Q-1 / Q-7).** ``redact(raw)`` judged the JSON
    # TEXT, where a newline is the two characters backslash-n. The shape rules anchor on word
    # boundaries and real line starts, so a key, ``Bearer`` value or bare token after a line
    # break in a heredoc, a ``write`` body or an env block was not recognised and was
    # persisted to ``transcript.jsonl`` and replayed to the provider on every later request --
    # while the identical value in ``arguments`` was masked. (The session hook happened to
    # contain some parseable rows by registering the value during the ``arguments`` pass
    # first; that is an ordering accident, not cover: with the shape function alone, or when
    # ``arguments`` is empty because the call never parsed, the value survived.)
    #
    # Two passes, VALUE-FIRST, and the order is load-bearing (QA round 2, Q-1, measured):
    #
    # * :func:`_scrub_json_string_values` first -- each string value's body is decoded and
    # judged on the characters it DENOTES, the same judgement ``_scrub_argument_value``
    # gives the decoded view. This runs first because the text pass can EAT the boundary
    # this pass needs: when a credential assignment sits directly before a ``Bearer`` line
    # (two values, one escaped newline apart in the payload), the text pass rewrote the
    # assignment's value AND consumed the escape between the two lines -- judging the
    # rendering, it read the value as running on to the end of the string -- so the
    # word-boundary rule could no longer anchor the bearer value at all. Judging the values
    # first masks the bearer value before anything can rewrite its neighbourhood.
    # * ``redact`` on the text, LAST, because the keyed rules (``"api_key": "..."``) need the
    # key beside the value in one string, and masking a span ACROSS a quote (which the
    # shapes can do) is behaviour the corpus pins here. What the value pass masked is
    # already the mask marker by then, and the marker is stable under the text pass.
    #
    # Ordering differential, measured over this repository's shape corpus (323 positive / 220
    # negative rows, each judged as ``json.dumps({"command": row})``): 15 positive rows and NO
    # negative row differ between the two orders, and every differing row keeps its mask in
    # both, at the same marker count. What the old order's text pass additionally covered in
    # those rows was damage: in 14 of the 15 it left the rendering unparseable (a span ran
    # across the escape, into a neighbouring name), while the value-first order leaves valid
    # JSON; in the one row that stayed parseable it masked a following name the value pass
    # leaves intact. Nothing released (any negative row) moved in either direction.
    #
    # Deliberately NOT derived by re-serialising ``arguments`` (the direction PR #2133's
    # discussion floated): ``json.dumps`` adds a second escaping layer, and on the rows built
    # around escaped spellings that layer is judged differently from the value it came from
    # (six corpus rows measured over-masked through it), while the text pass above already
    # gives the keyed cover a re-serialise would lose.
    return redact(_scrub_json_string_values(raw, redact))


def _scrub_history_arguments(
    message: Message,
    redact: Callable[[str], str] | None,
    redact_arguments: Callable[[str], str] | None = None,
) -> Message:
    """The copy of an assistant turn that history STORES and REPLAYS."""
    # **Why a copy rather than a scrub in place.** ``tool_calls[].arguments`` is
    # what the tool is asked to run, so the object the executor reads must be
    # untouched — scrubbing it would change the command. The same dict is what the
    # transcript persists and what every later provider request replays, so a
    # credential typed into a call (``mysql -p…``, ``curl -u…``, a DSN behind a
    # ``--flag``) was surviving in the journal in full even though the RESULT of
    # that call is scrubbed. This returns the copy for that second use; the caller
    # keeps executing the original.
    #
    # **BOTH carriers of the call are scrubbed, each with real line boundaries**:
    # ``arguments`` (decoded values) and ``raw_arguments`` (the JSON string the wire replays
    # verbatim). See :func:`_scrub_raw_arguments` for why the string cannot simply be
    # redacted as text.
    #
    # **IDENTITY IS PRESERVED when nothing changed**, and that is load-bearing
    # rather than tidy: the loop's error and refusal paths retract a message they
    # just appended by identity (``context.messages[-1] is assistant``). Those
    # paths never carry tool calls, so a scrubbed copy is only ever produced where
    # that check is not in play — but returning a copy unconditionally would leave
    # a refused turn in history the moment one of them grew a call.
    #
    # **ARGUMENTS USE THEIR OWN PASS** (``redact_arguments``) where the session
    # provides one. This text is CODE: the model wrote it, the harness executes it,
    # and the retained copy is replayed to the provider on every later request — so a
    # shape heuristic that rewrites it rewrites the program the model then reads back
    # and copies. Session 6ccea512c372 measured exactly that: a Python keyword masked
    # as an assignment value in a ``bash`` call, replayed, and copied into new
    # ``eval`` cells that died with ``NameError``. The argument pass keeps the
    # exact-value scrub and a high-confidence shape floor, and skips the
    # name-driven guesses. ``redact`` remains the fallback for a caller that
    # supplies only the result hook, so a store outside this tree keeps its current
    # behaviour rather than losing argument scrubbing entirely.
    # The executor still holds the original assistant/calls. Only the retained
    # copy changes, following this function's existing secret-argument contract.
    from local_operator.memory_privacy import retained_message

    message = retained_message(message)
    scrub = redact_arguments if redact_arguments is not None else redact
    if scrub is None or not message.tool_calls:
        return message
    calls: list[ToolCall] = []
    changed = False
    for call in message.tool_calls:
        # Published for the same reason ``_append_results`` publishes it: this
        # pass can be the one that finds a credential (the command ITSELF
        # carries it), and a hit found here must be reported with the call it
        # came from rather than as an anonymous one.
        with tool_source(call.name, call.arguments):
            arguments, arguments_changed = _scrub_argument_value(call.arguments, scrub)
            raw = (
                _scrub_raw_arguments(call.raw_arguments, scrub)
                if isinstance(call.raw_arguments, str)
                else None
            )
        call_changed = arguments_changed or raw != call.raw_arguments
        changed = changed or call_changed
        calls.append(
            call.model_copy(update={"arguments": arguments, "raw_arguments": raw})
            if call_changed
            else call
        )
    if not changed:
        return message
    return message.model_copy(update={"tool_calls": calls})


def _plan_guard_arguments(name: str, arguments: Any) -> Any:
    """``arguments`` with the two ADMITTED reference positions left out of the guard."""
    # Each position mirrors, on the same classifier, what the TOOL layer exempts — the
    # plan gate must ask its question about the same copy the tools ask theirs of, or the
    # call is refused one level above the exemption that was meant to admit it:
    #
    # * a ``memory`` call with ``op=recall`` whose ``text`` IS a minted reference
    # (``tools/memory_tools._guarded_fact_args``, #2524 — spelled here because that
    # helper is not on main yet; the masking is identical: the ``text`` VALUE is
    # emptied, the parameter and every sibling argument are kept);
    # * a ``read`` call whose ``path`` carries an admitted ``q`` VALUE, built from
    # ``memory_tools``' own ``_recall_reference``/``_guarded_path`` (#2511) so the two
    # layers cannot drift on which character of the call is removed.
    #
    # Both are decided by ``memory.structural_reference``, so a secret-shaped value in
    # either position is left in place and still trips the guard. A call with no admitted
    # position — every other op, name and shape — is returned BY IDENTITY, which is what
    # lets the caller keep today's inputs, and today's verdict, exactly.
    #
    # A masked copy is handed over only if the guard's own walk of it ANSWERS, which is what
    # ``_plan_guard_copy_encodable`` decides by ASKING that walk — read it for why no check
    # of a serialization can answer this question. A copy the walk cannot be asked about is
    # not used, and the caller's ORIGINALS go to the guard instead: that is the copy, and
    # therefore the verdict, of the tree before this change.
    if not isinstance(arguments, dict):
        return arguments
    if name == "memory" and arguments.get("op") == "recall":
        from local_operator.memory import structural_reference

        if structural_reference(arguments.get("text")):
            masked = {**arguments, "text": ""}
            return masked if _plan_guard_copy_encodable(masked) else arguments
        return arguments
    # ``memory_tools`` (sqlite3, urllib) is imported only where it can be used: every
    # planned call in every session reaches this helper, and only a read's ``path`` can
    # carry the exempt ``q``. The two clauses below mirror ``_recall_reference``'s own
    # first line, so a call they skip is one that helper answers ``None`` for too.
    if name != "read" or not isinstance(arguments.get("path"), str):
        return arguments
    from local_operator.tools.memory_tools import _guarded_path, _recall_reference

    if _recall_reference(name, arguments.get("path")) is not None:
        masked = {**arguments, "path": _guarded_path(arguments["path"])}
        return masked if _plan_guard_copy_encodable(masked) else arguments
    return arguments


def _plan_guard_copy_encodable(value: Any) -> bool:
    """Whether the guard's own walk over ``value`` ANSWERS, rather than raising out of it."""
    # ``retained_arguments`` walks a memory call with ``memory_privacy.guard_encoded``, and
    # that walk ENCODES every string it reaches (``guard()``'s byte-cap arm is
    # ``len(value.encode("utf-8"))``) and re-serializes every dict/list with
    # ``ensure_ascii=False``. A wire document carrying a lone-surrogate escape (``"\ud800"``)
    # decodes to a bare surrogate character, which the re-serialization writes back
    # UNWRAPPED, so encoding it raises ``UnicodeEncodeError``. Nothing on the path catches
    # it — it is a ``ValueError``, and ``retained_arguments`` catches ``MemoryError`` — so
    # it would leave the planning loop and abort the rest of the batch's planning rather
    # than produce a verdict.
    #
    # The walk is MORE than a serialization of ``value``: it also ``json.loads``es any
    # string that ``lstrip()``s to ``{``/``[`` and walks the DECODED copy (depth <= 4, see
    # ``memory_privacy.guard_encoded``). That decoded copy is where a wire document can carry
    # the character as PLAIN ASCII text — ``{"a": "\ud800"}`` is thirteen characters that
    # encode fine, and only the string's own re-DECODE reaches the bare surrogate. MEASURED
    # on ``d259fb91d``: for a read whose admitted ``q`` reference was blanked and which
    # carried that spelling as a sibling, a check of the copy's JSON spelling answered
    # ``True``, the masked copy was handed over, and the walk raised ``UnicodeEncodeError``
    # out of the seam two frames later.
    #
    # Which is why this helper asks the question OF the walk instead of re-spelling its
    # reach: the copy it approves is the copy the walk then gets, so the two cannot
    # disagree about which strings are reached. The cost is one extra walk, paid only by the
    # calls that HAVE an admitted reference position.
    from local_operator.memory import MemoryError
    from local_operator.memory_privacy import guard_encoded

    try:
        guard_encoded(value)
    except UnicodeEncodeError:
        # The one failure this helper screens for: a string the walk must encode holds a
        # character UTF-8 cannot carry, and the walk has no verdict to give about it.
        return False
    except MemoryError:
        # The walk stopped with an ANSWER (the byte cap, or a recognised sensitive
        # value). That is the outcome this helper exists to secure, and the verdict it
        # belongs to is ``retained_arguments``' to make, on this same copy, a moment
        # later — never this helper's to pre-empt.
        return True
    return True


def _decode_plan_guard_raw(raw: str) -> tuple[Any, bool]:
    """``json.loads(raw)``, and whether decode -> encode provably keeps every value."""
    # ``_plan_guard_raw`` replaces the guard's copy of the wire JSON with a decode ->
    # re-serialize round trip while the executor still dispatches the ORIGINAL
    # ``call.raw_arguments``. So anything that trip cannot carry across is content the
    # guard stops seeing: a call the guard refuses today would run. A JSON document has
    # exactly two spellings a provider can stream where that happens, and both are
    # DETECTED here rather than judged safe one by one:
    #
    # * a DUPLICATE KEY — ``json.loads`` keeps the last occurrence and silently drops the
    # earlier value, and the value it drops leaves the guard's copy while the original
    # raw still carries it. Measured: a read whose raw is
    # ``{"path":"memory://global?q=<colliding id>","raw":"<Luhn-valid card>","raw":"true"}``
    # is refused when the raw reaches the guard and RUNS on the re-encoded copy.
    # ``json.dumps`` cannot emit a duplicate key at all, so no corpus row spelled with
    # it can express this case: the tests spell that raw by hand.
    # * a NUMBER LITERAL whose own spelling the encoder does not reproduce, because
    # ``json.dumps`` writes ``repr()`` of the parsed value (``1E5`` -> ``100000.0``),
    # which can shorten a digit run the card/IBAN arms look for. The review's second
    # spelling does NOT reproduce: ``4111111111111111.0`` parses to a float whose
    # ``repr()`` is that same literal, so the encoder emits ``4111111111111111.0`` —
    # MEASURED, and therefore no test asserts an evasion for it.
    #
    # Escape and whitespace spellings are NOT lossy in the direction that matters: the
    # decoded copy holds the same or more literal characters than the wire spelling did,
    # so they are left to the round trip — which is what keeps an ordinary spaced
    # ``{"path": "memory://global?q=<ref>"}`` masking exactly as it does today. A raw
    # this cannot PROVE lossless makes the caller hand the guard the original (fail
    # closed), so the refusal it produces today still fires.
    duplicated = False
    respelled = False

    def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal duplicated
        if len({key for key, _ in pairs}) != len(pairs):
            duplicated = True
        return dict(pairs)

    def _int(text: str) -> int:
        nonlocal respelled
        value = int(text)
        respelled |= repr(value) != text
        return value

    def _float(text: str) -> float:
        nonlocal respelled
        value = float(text)
        respelled |= repr(value) != text
        return value

    # ``NaN`` / ``Infinity`` / ``-Infinity`` are deliberately NOT hooked: ``parse_constant``
    # is not passed. They are tokens this round trip re-emits IDENTICALLY — ``json.dumps``
    # writes the same three words back (measured: ``{"a": NaN}`` -> ``{"a":NaN}``) — so the
    # guard's copy holds exactly what the wire held and no value is dropped. Flagging them
    # as respelled would close no hole and would fail closed on calls that work today
    # (``repr(float("nan"))`` is ``'nan'``, not ``'NaN'``, so hooking them would mark every
    # such document lossy): over-refusal, not safety. QA round 2's gap 3 — recorded here so
    # a later reader does not "fix" this into refusing calls that work.
    decoded = json.loads(raw, object_pairs_hook=_object, parse_int=_int, parse_float=_float)
    return decoded, not (duplicated or respelled)


def _plan_guard_raw(name: str, raw: str) -> str:
    """``raw`` with the same two positions blanked, or ``raw`` itself unchanged."""
    # The streamed wire JSON is a SEPARATE carrier: ``retained_arguments`` decodes it
    # and guards its text as well, so masking the argument dict alone would leave a
    # live (streamed) call refused on its raw spelling. Only a parseable ``raw`` whose
    # own copy holds an admitted reference is re-serialized, and only when the decoder
    # and the encoder can carry the rest of it ACROSS UNCHANGED (see
    # ``_decode_plan_guard_raw``) — an unparseable ``raw``, a non-object one, one whose
    # own value is NOT an admitted reference, one whose masked copy the guard's walk cannot
    # be asked about (``_plan_guard_copy_encodable``), and one whose round trip is lossy are
    # all returned untouched, so the fail-closed refusal each produces today is unchanged.
    try:
        decoded, lossless = _decode_plan_guard_raw(raw)
    except (ValueError, TypeError):
        return raw
    masked = _plan_guard_arguments(name, decoded)
    if masked is decoded or not lossless:
        return raw
    try:
        return json.dumps(masked, ensure_ascii=False, separators=(",", ":"))
    except (ValueError, TypeError):
        return raw


def _plan_guard_inputs(name: str, arguments: Any, raw: str | None) -> tuple[Any, str | None]:
    """The inputs the plan-time sensitivity guard is asked about, and NOTHING else."""
    # ``_plan_call`` asks ``retained_arguments`` whether one call carries a recognised
    # sensitive memory value, and refuses the call before any schema validator or tool
    # sees it. That question is asked of the WHOLE argument dict and of the whole wire
    # JSON, so the exemption PR #2511 gave a read's ``q`` and PR #2524 gave a recall's
    # ``text`` — both applied at the TOOL layer — never got to run: the call was
    # refused one level ABOVE them, and every live path (native dispatch, the eval
    # bridge's ``dispatch_tool``, the monitor runner) funnels through this seam.
    #
    # So the guard is handed a MASKED COPY that blanks exactly those two value
    # positions, each classified by the same ``structural_reference`` the tool layer
    # uses. It is for the DECISION alone: ``_plan_call`` still dispatches the caller's
    # original arguments, and ``retained_arguments`` keeps computing its own redacted
    # copies for history/events from those originals. A masked copy that still trips
    # the guard — a secret in a sibling parameter, a secret-shaped value in either of
    # the two positions, an unparseable raw — refuses through the very same branch,
    # byte-identically to today. A masked copy the guard's walk cannot be ASKED about
    # (see ``_plan_guard_copy_encodable``) is not handed over at all, in either carrier.
    masked_arguments = _plan_guard_arguments(name, arguments)
    if masked_arguments is arguments:
        return arguments, raw
    masked_raw = _plan_guard_raw(name, raw) if raw else raw
    # The wire JSON is a SECOND carrier of the same call and the walk re-decodes it too,
    # so a masked raw the walk cannot be asked about makes the pair no more usable than
    # an unwalkable argument copy: BOTH go back, and the guard is then asked exactly what
    # the tree before this change asked it.
    if raw and not _plan_guard_copy_encodable(masked_raw):
        return arguments, raw
    return masked_arguments, masked_raw


#: User-facing copy for the input-refusal recovery tokens the failover walk
#: records on the end event (``provider_payload["input_refusal_recovery"]``).
#: A token this map does not know degrades to its underscores read as spaces:
#: a future rung must still produce a sentence, never an empty one.
_INPUT_REFUSAL_DEGRADE_COPY = {
    "screenshots_removed": "screenshots omitted",
    "older_observations_removed": "older observations removed",
}


def _input_refusal_recovery_notice(recovery: Mapping[str, Any]) -> str:
    """The one line a recovered input refusal shows the user."""
    # The turn succeeded, but on a request that is NOT the one the caller built:
    # the provider's content screen refused the original bytes and the answer
    # came back from a narrowed retry (see ``providers.failover``,
    # ``_next_input_refusal_degrade``). A silent degradation would be a
    # correctness problem -- the model reasoned over less than the transcript
    # shows -- so it is stated, the same transparency rule the sticky
    # image-degrade notice follows. Composed rather than a constant so the
    # sentence names exactly what was removed.
    degradations = recovery.get("degradations")
    names = (
        [name for name in degradations if isinstance(name, str)]
        if isinstance(degradations, list)
        else []
    )
    parts = [_INPUT_REFUSAL_DEGRADE_COPY.get(name, name.replace("_", " ")) for name in names]
    detail = ", then ".join(parts) if parts else "the content it could not send"
    # The parenthetical keeps the rung list from running the sentence together
    # when both rungs fired (review N1).
    return (
        "the provider refused the request as inappropriate input content — "
        f"the turn was re-sent with a narrowed request ({detail}) and continued"
    )


def _divergence_turn_index(messages: Sequence[AgentMessage]) -> int:
    """Which turn the call being judged belongs to, 1-based."""
    # One turn = one assistant message that emitted text or tool calls, which is
    # the unit the false-positive baseline counted (1,642 turns over 20 sessions),
    # so a rate measured here is comparable with that measurement. The assistant
    # message carrying the calls being judged is already appended when a tool
    # runs, so the current turn's index is the count including it; every call in
    # one batch shares it, which is what makes "a SECOND turn named this root" a
    # different fact from "the same turn named it twice".
    total = 0
    for message in messages:
        if getattr(message, "role", None) == "assistant":
            total += 1
    return total


@dataclass(slots=True)
class _StreamProse:
    """Accumulate one call's text, but announce boundaries only for published prose."""

    assistant: Message
    text_parts: list[str]
    secret_active: bool
    _open: bool = False

    def feed(self, event: StreamEvent) -> MessageUpdateEvent | None:
        if isinstance(event, StreamTextDelta):
            self.text_parts.append(event.delta)
            if self.secret_active:
                return None
            if event.delta:
                self._open = True
            return MessageUpdateEvent(message=self.assistant, delta=event.delta)
        # Responses can report just the boundary. Other providers may switch
        # to reasoning, or signal both; close each published burst only once.
        if self._open and (
            isinstance(event, StreamProseEndEvent)
            or (isinstance(event, StreamReasoningDelta) and event.delta)
        ):
            self._open = False
            return MessageUpdateEvent(message=self.assistant, prose_ended=True)
        return None


class _StreamCacheDiag:
    """Per-request cache-diagnosis accumulator (kept out of _model_turn for pyright CFG bounds)."""

    __slots__ = ("miss_type", "missed_tokens")

    def __init__(self) -> None:
        self.miss_type: str | None = None
        self.missed_tokens: int = 0

    def record_start(self, event: StreamStartEvent) -> None:
        # Capture Anthropic cache diagnosis from the start frame (authoritative over end).
        if event.cache_miss_type:
            self.miss_type = event.cache_miss_type
            self.missed_tokens = max(0, int(event.cache_missed_tokens or 0))

    def record_end(self, event: StreamEndEvent) -> None:
        # Capture Google cache diagnosis from the end frame without overriding start.
        if not self.miss_type and event.cache_miss_type:
            self.miss_type = event.cache_miss_type
            self.missed_tokens = max(0, int(event.cache_missed_tokens or 0))

    def apply(self, usage: Usage | None) -> None:
        if usage is not None and self.miss_type is not None:
            stamp_cache_diagnosis(usage, self.miss_type, self.missed_tokens)


class AgentLoop:
    """Runs turns: model streaming, tool execution, steering re-entry.

    Stateless between ``run`` calls; all run state lives in the generator
    frame, so one instance may serve sequential turns.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        initial_messages: list[AgentMessage],
        context: LoopContext,
        config: LoopConfig,
        signal: AbortSignal | None = None,
        generation: int = 0,
    ) -> AsyncIterator[AgentEvent]:
        """Run one prompt to completion, yielding :class:`AgentEvent`s.

        Async generator: the caller drives it with ``async for``. Emits
        ``agent_start`` first and exactly one terminal ``agent_end`` whose
        ``messages`` are every message produced by this run. ``generation``
        stamps both boundary events so UIs can drop superseded ends.

        ONE EXCEPTION TO THE PAIR: a run opened to drain the steering queue
        (``drain_steering_on_open``) that finds nothing left to take retires
        before its first event -- no ``agent_start``/``agent_end``, no
        provider request (see ``_run``'s opening-drain comment; the session
        already documents this silent settle for a dropped turn in
        ``_drop_pre_aborted_turn``).
        """
        return self._run(initial_messages, context, config, signal, generation)

    async def run_to_end(
        self,
        initial_messages: list[AgentMessage],
        context: LoopContext,
        config: LoopConfig,
        signal: AbortSignal | None = None,
        generation: int = 0,
    ) -> list[AgentMessage]:
        """Convenience wrapper: run and return the final new messages."""
        final: list[AgentMessage] = []
        async for event in self._run(initial_messages, context, config, signal, generation):
            if isinstance(event, AgentEndEvent):
                final = list(event.messages)
        return final

    # ------------------------------------------------------------------
    # The two nested while loops
    # ------------------------------------------------------------------

    async def _run(
        self,
        initial_messages: list[AgentMessage],
        context: LoopContext,
        config: LoopConfig,
        signal: AbortSignal | None,
        generation: int = 0,
    ) -> AsyncIterator[AgentEvent]:
        # A context can be reused after an abandoned run, but a one-turn value
        # cannot. Drop stale ownership before even the opening-drain early return.
        self._clear_one_turn_secrets(context)
        # THE OPENING DRAIN (``drain_steering_on_open``): a run opened BECAUSE
        # the steering queue holds a message with no live turn to take it
        # (``Session.steer``'s idle wake) takes the queue ONCE, before its
        # start event and before any request. Two properties ride this
        # position, both load-bearing:
        #
        # * EMPTY MEANS RETIRE. The queue can empty between the host's
        #   under-lock guard and this take -- an in-flight drain that
        #   suspended mid-append takes a later row first, a recall removes one
        #   -- and a run that finds nothing has nothing to ask the model. It
        #   returns before ``AgentStartEvent``, so no front end paints a turn
        #   for zero work and no provider call is spent (the same silent
        #   settle ``Session._drop_pre_aborted_turn`` documents; the run
        #   publishes no attention outcome either, since an end event is what
        #   ``_publish_attention_outcome`` reads).
        # * THE MESSAGES RIDE THE FIRST REQUEST. ``pending`` is populated
        #   before the inner loop, so the first iteration folds them via
        #   ``_drain_pending`` and issues ONE request carrying them. The
        #   historical wake shape drained at the top of the first inner
        #   iteration, where ``first_inner`` skipped it: the first call headed
        #   out empty and the steer rode a continuation (measured: two calls,
        #   the first carrying nothing new).
        #
        # Opt-in and run-scoped -- set only by that wake -- so every ordinary
        # run keeps the historical shape where a steer can never appear in its
        # first request (a spooled row parks behind the turn lock and lands at
        # the boundary; see the session's ``_drain_spooled_peer_inbox`` note).
        pending: list[AgentMessage] = []
        if config.drain_steering_on_open:
            if config.get_steering_messages is not None:
                pending.extend(await config.get_steering_messages())
            if (
                not pending
                and not initial_messages
                # Empty because the host de-duplicated a held row the model has
                # not answered: the context already carries it, so the run
                # continues on that context instead of retiring.
                and not (
                    config.opening_drain_held_input is not None
                    and config.opening_drain_held_input()
                )
            ):
                return
        signal, deadline_task = self._wire_deadline(config, signal)
        new_messages: list[AgentMessage] = []
        context.messages.extend(initial_messages)
        has_more_tool_calls = True  # forces the first model call
        # Per-producer outer-loop re-entries with NO work done in between, as
        # ``(count, work_calls when last charged)``. Consecutive, not a lifetime
        # total: a run that works for days between messages is healthy, and
        # cutting it off also discarded the message that arrived.
        reentries: dict[str, tuple[int, int]] = {}
        work_calls = 0  # tool calls this run really executed (``is_executed_work``)
        # A reasoning model can spend its ENTIRE output budget thinking and be
        # cut off at ``length`` with nothing visible to show for it — the user
        # then watches minutes of "thinking" end in silence (session f3c058d1:
        # four consecutive empty 8192-token truncations on the fallback model).
        # The loop retries such a turn a bounded number of times one effort rung
        # lower, where the budget goes to output instead of thought; a turn
        # that DID produce text or calls is truncated, not silent, and keeps
        # the old pair-and-stop behaviour.
        empty_truncation_retries = 0
        # Turns this run has re-asked after a ``length`` cut-off produced nothing
        # on a model with no cheaper rung to retreat to -- see
        # ``MAX_LENGTH_SILENT_RECOVERIES``. Run-scoped and topped up by nothing,
        # like every sibling recovery budget.
        length_silent_recoveries = 0
        # Turns this run has continued after the output limit cut an answer
        # mid-prose -- see ``MAX_TRUNCATED_ANSWER_CONTINUATIONS``. Run-scoped and
        # topped up by nothing, like every sibling recovery budget.
        truncated_answer_continuations = 0
        # Whether the model call that LAST ended this run was a silent length
        # cut-off whose recovery budget was spent. Reset per model call (below)
        # rather than only set once: a run that recovers through a late injection
        # and then answers has NOT ended cut off, and stamping a cause on its end
        # would tell the parent a completed run was truncated.
        length_silent_cut_off = False
        # Whether the LAST model call ended on a prose truncation the run could
        # not continue (the budget was spent, or the flag is off). Reset per
        # call beside its silent sibling for the same reason: the terminal end
        # describes the last call only, and a run that later answers cleanly must
        # not inherit an earlier call's brand.
        length_answer_cut_off = False
        # Turns this run has re-asked after arriving with no text and no tool
        # calls on a clean stop -- see ``MAX_WORDLESS_STOP_RECOVERIES``.
        # Run-scoped and topped up by nothing, like the truncation budget
        # above: a fresh allowance per turn would re-buy the same diagnosis.
        wordless_stop_recoveries = 0
        # CONSECUTIVE provider-empty responses already re-issued -- see
        # ``MAX_EMPTY_PROVIDER_RETRIES`` for why this one resets on a healthy turn.
        empty_provider_retries = 0
        # The output contract's budget for THIS run (== per turn: a ``--loop``
        # iteration re-enters ``_run`` fresh). Counted only on the terminal
        # seam, so every non-clean exit -- abort, stream error, continuation
        # limit -- is untouched by enforcement and an enforcement failure can
        # never mask a real failure.
        final_response_attempts = 0
        # Turns this run has retried with thinking turned OFF after DeepSeek
        # refused a request for a missing reasoning echo -- and, separately,
        # turns it has re-sent with the echo FILLED. Run-scoped and topped up
        # by nothing: the refusal is a property of what this run is sending, so
        # a fresh allowance per turn would re-buy the same diagnosis.
        reasoning_echo_retries = 0
        reasoning_echo_fill_retries = 0
        # The provider/model pair a reasoning-echo FILL is in force for, set
        # when the loop has evidence that this route's requests were reaching
        # the provider without their echo. Applied to the spec of each later
        # request in this run, because the host's ``get_model`` resolver hands
        # back its OWN spec (the same reason ``effort_ceiling`` above exists) --
        # without it the fill would reach one request and be undone on the
        # next, which is a slower version of the bug. Scoped to the pair rather
        # than a bare flag so a mid-run model switch re-derives its own
        # answer instead of inheriting a decision made about another model.
        echo_fill_route: tuple[str, str] | None = None
        # Turns this run has continued after a stream died mid-answer -- the
        # network-cut family AND the interrupted-end family (a bare ``error``
        # finish) share ONE budget, because they are one policy: the run
        # tolerates a bounded number of re-asks, not a per-family allowance
        # that either family could spend alone. Run-scoped, not per-turn: a
        # laptop carried between networks can interrupt the same run more than
        # once, and the budget bounds the RUN's total tolerance for that
        # rather than handing each turn a fresh allowance.
        connectivity_continuations = 0
        # The interrupted-end family's second bound: a fault-only ABSOLUTE
        # window for the whole recovery chain, armed at the first eligible
        # fault (see INTERRUPTED_RECOVERY_WINDOW_MS).
        # ``interrupted_recovery_deadline_ms`` carries the armed end and
        # ``interrupted_recovery_signal`` aborts an IN-FLIGHT recovery stream
        # at it (combined into each recovery turn's signal, so a stalled
        # synthetic stream is cut rather than merely blocked from restarting);
        # ``interrupted_recovery_timer`` is the one task that trips the signal;
        # ``pending_interrupted_recovery`` is the pin the next ``_model_turn``
        # consumes. All stay None/absent on the ordinary path.
        interrupted_recovery_deadline_ms: float | None = None
        interrupted_recovery_signal: AbortSignal | None = None
        interrupted_recovery_timer: asyncio.Task[None] | None = None
        pending_interrupted_recovery: "_InterruptedRecovery | None" = None
        # The effort ceiling an empty-truncation retreat imposed; rides on
        # every request under it so the session's frozen auto-effort cannot
        # raise the retry back to the rung that produced nothing.
        effort_ceiling: str | None = None
        # The provider-reported context size of the latest call in THIS run
        # (``Usage.context_tokens``), stamped onto the next request as its
        # prompt-cache TTL hint. Run-local on purpose: the host's
        # ``get_context_tokens_hint`` is the cross-turn seed (last turn's
        # final call, or a resumed transcript's), and a long tool loop can
        # grow past the TTL threshold dozens of calls before the host's figure
        # is next refreshed — a subagent is ONE turn for its whole life and
        # would otherwise never carry a hint at all. Once a call in this run
        # has reported, its count beats the seed (review F9).
        run_context_tokens: int | None = None
        last_error_batch: str | None = None
        repeated_error_batches = 0
        no_progress = _NoProgressGuard(
            history=deque(
                maxlen=(
                    NO_PROGRESS_LIMIT
                    if config.final_response_gate is not None
                    else NO_PROGRESS_MAX_PERIOD
                )
            )
        )
        contract_advised = False
        no_progress_recoveries = 0
        visual_stagnation_nudges = 0
        visual_oscillation_nudges = 0
        sleep_poll_nudges = 0
        gui_batching_nudges = 0
        seq_probe_nudges = 0
        last_seq_probe_nudge_step = -SEQUENTIAL_PROBE_COOLDOWN_STEPS
        tool_steps = 0
        gui_tool_steps = 0
        consecutive_pure_gui_steps = 0
        mcp_schema_errors = 0
        mcp_schema_error_nudges = 0
        last_mcp_schema_error_count_nudged = 0
        last_mcp_schema_nudge_step = -MCP_SCHEMA_ERROR_NUDGE_COOLDOWN_STEPS
        checkpoint_steps_fired: set[int] = set()
        wall_checkpoints_fired: set[int] = set()
        final_300s_advisory_fired = False
        wall_notices_emitted = 0
        last_wall_notice_rem_s: float | None = None

        def _probe_remaining_wall_s() -> float | None:
            if not (config.autonomous_checkpoints and config.remaining_wall_s_provider is not None):
                return None
            try:
                val = config.remaining_wall_s_provider()
            except Exception:  # noqa: BLE001 — never fail a turn on wall probe
                return None
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
                and val >= 0.0
            ):
                return float(val)
            return None

        def _can_emit_wall_notice(rem_wall: float, *, is_final_window: bool) -> bool:
            if wall_notices_emitted >= WALL_NOTICE_MAX_PER_RUN:
                return False
            if wall_notices_emitted == 0:
                return True
            return is_final_window and (
                last_wall_notice_rem_s is None
                or (last_wall_notice_rem_s - rem_wall) >= WALL_NOTICE_MIN_SPACING_S
            )

        def _filter_harness_wall_steers(msgs: list[AgentMessage]) -> list[AgentMessage]:
            nonlocal wall_notices_emitted, last_wall_notice_rem_s
            if not msgs or not (
                config.autonomous_checkpoints and config.remaining_wall_s_provider is not None
            ):
                return msgs
            kept: list[AgentMessage] = []
            for m in msgs:
                if not _is_harness_wall_notice_message(m):
                    kept.append(m)
                    continue
                rem_f = _probe_remaining_wall_s()
                if rem_f is None:
                    kept.append(m)
                    continue
                text_l = (m.text or "").lstrip() if isinstance(m, Message) else ""
                is_final = text_l.startswith("Approaching time limit (~") or (
                    rem_f <= WALL_ATOMIC_REPLACE_ADVISORY_S
                )
                if not _can_emit_wall_notice(rem_f, is_final_window=is_final):
                    continue
                wall_notices_emitted += 1
                last_wall_notice_rem_s = rem_f
                kept.append(m)
            return kept

        def _filter_tagged_harness_wall_steers(
            tagged: list[tuple[str, AgentMessage]],
        ) -> list[tuple[str, AgentMessage]]:
            nonlocal wall_notices_emitted, last_wall_notice_rem_s
            if not tagged or not (
                config.autonomous_checkpoints and config.remaining_wall_s_provider is not None
            ):
                return tagged
            kept: list[tuple[str, AgentMessage]] = []
            for tag, m in tagged:
                if not _is_harness_wall_notice_message(m):
                    kept.append((tag, m))
                    continue
                rem_f = _probe_remaining_wall_s()
                if rem_f is None:
                    kept.append((tag, m))
                    continue
                text_l = (m.text or "").lstrip() if isinstance(m, Message) else ""
                is_final = text_l.startswith("Approaching time limit (~") or (
                    rem_f <= WALL_ATOMIC_REPLACE_ADVISORY_S
                )
                if not _can_emit_wall_notice(rem_f, is_final_window=is_final):
                    continue
                wall_notices_emitted += 1
                last_wall_notice_rem_s = rem_f
                kept.append((tag, m))
            return kept

        last_deliverable_mutation_monotonic: float | None = None
        compute_steps_since_mutation = 0
        had_persisted_deliverable = False
        gui_early_checkpoint_fired = False
        gui_streak_nudge_fired = False
        runtime_advisories = _RuntimeAdvisoryTracker(
            initial_user_prompt=_initial_user_prompt_text(initial_messages, context.messages)
        )
        # Re-asks this run has spent on turns whose tool calls arrived with no
        # name; see ``MAX_NAMELESS_CALL_RECOVERIES``.
        nameless_call_recoveries = 0
        # Re-asks this run has spent on streams the degeneration guard cut; see
        # ``MAX_DEGENERATE_STREAM_RECOVERIES``.
        degenerate_stream_recoveries = 0

        yield AgentStartEvent(generation=generation)

        # An answer can span several tool waves and output-contract corrections.
        # Fresh runs start empty; only a real follow-up resets this run's set.
        source_photos: dict[str, AttachmentContent] = {}
        try:
            while True:
                # ---- inner loop: model + tools until quiescent -----------
                first_inner = True
                photo_check: tuple[str, FinalResponseCheck] | None = None
                while has_more_tool_calls or pending:
                    context.quiet_request_roots.clear()
                    context.quiet_request_failed = False
                    context.quiet_candidate = False
                    # Steering can land between a tool batch and the next
                    # model call; drain it at the top of every continuation
                    # iteration so it reaches the next request. Asides keep
                    # their boundary semantics (collected after batches and
                    # at the yield edge) so a queued aside still forces its
                    # own follow-up model call.
                    if not first_inner:
                        if config.get_steering_messages is not None:
                            pending.extend(
                                _filter_harness_wall_steers(await config.get_steering_messages())
                            )
                    first_inner = False
                    if pending:
                        last_error_batch = None
                        repeated_error_batches = 0
                        no_progress.reset()
                        context.gui_visually_stalled = True
                    self._drain_pending(pending, context)
                    pending = []

                    # Cancellation can land while an awaited injection collector
                    # or a commit hook is running. That hook may withdraw its
                    # own message, but the non-empty local batch has already
                    # opened this continuation. Re-read the existing latches at
                    # the actual provider boundary so a suppressed job result
                    # cannot buy an empty request after abort/departure.
                    if (signal is not None and signal.aborted) or _graceful_cancel_requested(
                        config
                    ):
                        yield AgentEndEvent(
                            messages=new_messages, aborted=True, generation=generation
                        )
                        return

                    gate = config.before_model_call
                    if gate is not None:
                        proceed = gate()
                        if inspect.isawaitable(proceed):
                            proceed = await proceed
                        if not proceed:
                            yield AgentEndEvent(
                                messages=new_messages,
                                aborted=True,
                                error="stopped by gate",
                                generation=generation,
                            )
                            return

                    assistant, stop_reason, stream_error = None, "stop", None
                    # Per model call: the flag describes how THIS call ended, and
                    # the terminal end event reads it for the last call only.
                    length_silent_cut_off = False
                    length_answer_cut_off = False
                    turn_connectivity_loss = False
                    turn_retryable_interruption = False
                    turn_attempted_selector: "ModelSpec | None" = None
                    nameless_call_drops = 0
                    turn_degenerate: DegenerationTrip | None = None
                    # Attribution of THIS call's failure: reset per call for the
                    # same reason as every other turn-local above. A stale pair
                    # from a previous iteration would name a model that did not
                    # produce this end event.
                    turn_failing_model = ""
                    turn_failover_from = ""
                    turn_provider_failure: ProviderFailure | None = None
                    # Set when a scoped budget that owns its bounded check
                    # refused this call at pre-dispatch: the run ends as a
                    # clean stop with no assistant message committed (see
                    # ``_model_turn``'s refusal arm).
                    turn_graceful_budget_stop = False
                    # The spec this call was BUILT with, which is not
                    # ``config.model`` whenever the host resolves per call. The
                    # echo fill below is gated on what was actually sent.
                    turn_model: "ModelSpec | None" = None
                    # The pin is consumed by THIS call and only this call: an
                    # interrupted turn's re-ask happens immediately, and any
                    # later turn is a different decision.
                    recovery_for_call = pending_interrupted_recovery
                    pending_interrupted_recovery = None
                    # A recovery stream runs under the fault-only window's
                    # signal TOO, so the window cuts it mid-flight; every other
                    # turn keeps the caller's signal unchanged.
                    turn_signal = signal
                    if interrupted_recovery_signal is not None:
                        turn_signal = (
                            AbortSignal.any_of(signal, interrupted_recovery_signal)
                            if signal is not None
                            else interrupted_recovery_signal
                        )
                    async for event in self._model_turn(
                        context,
                        config,
                        turn_signal,
                        effort_ceiling=effort_ceiling,
                        echo_fill_route=echo_fill_route,
                        context_tokens_hint=(
                            run_context_tokens
                            if run_context_tokens is not None
                            else self._host_context_tokens_hint(config)
                        ),
                        recovery=recovery_for_call,
                        source_photos=source_photos,
                    ):
                        if isinstance(event, _ModelTurnResult):
                            assistant, stop_reason, stream_error = (
                                event.message,
                                event.stop_reason,
                                event.error,
                            )
                            photo_check = event.photo_check
                            turn_model = event.model
                            turn_connectivity_loss = event.connectivity_loss
                            turn_retryable_interruption = event.retryable_interruption
                            turn_attempted_selector = event.attempted_selector
                            nameless_call_drops = event.nameless_call_drops
                            turn_degenerate = event.degenerate
                            # WHICH model failed, carried to the end event so the
                            # session's incident and the transcript name it —
                            # never the model the user selected. Empty on a
                            # clean turn and on any error with no provenance.
                            turn_failing_model = event.failure_selector
                            turn_failover_from = event.failure_failover_from
                            turn_provider_failure = event.failure_evidence
                            turn_graceful_budget_stop = event.graceful_budget_stop
                        else:
                            yield event
                    if assistant is None:
                        raise RuntimeError("model turn produced no assistant message")

                    # THE RETREAT IS SPENT BY THE ONE CALL IT PAID FOR. The
                    # ceiling exists to stop a retry climbing back to the rung
                    # that produced silence; leaving it set pinned every LATER
                    # call in this run (the rest of a tool loop, a continuation
                    # after this answer) to the cheaper rung with no notice and
                    # no rung of the run's own choosing. The session's setting
                    # was never touched either way (the loop's ``config.model``
                    # is the run's snapshot, not the host's spec -- see
                    # ``_current_model``), so clearing here is what keeps the
                    # retreat bounded to the retry it announced.
                    effort_ceiling = None

                    if stop_reason == "reflex_resolved" and not (signal and signal.aborted):
                        # Pre-output short-circuit: Lane 1 (System 1) resolved a
                        # trivial turn before System 2 emitted visible output or
                        # started any tool call. Drop the empty System-2 stub so
                        # zero S2 assistant rows survive in context or transcript,
                        # emit the single System-1 assistant row cleanly, and exit
                        # with zero failover/error accounting.
                        if not assistant.tool_calls:
                            if context.messages and context.messages[-1] is assistant:
                                context.messages.pop()
                            if new_messages and new_messages[-1] is assistant:
                                new_messages.pop()
                        reflex_msg: AgentMessage | None = None
                        if config.get_reflex_assistant_message is not None:
                            try:
                                reflex_msg = config.get_reflex_assistant_message()
                            except Exception:  # noqa: BLE001
                                logger.debug(
                                    "get_reflex_assistant_message failed",
                                    exc_info=True,
                                )
                        if reflex_msg is not None:
                            context.messages.append(reflex_msg)
                            new_messages.append(reflex_msg)
                            yield MessageStartEvent(message=reflex_msg)
                            yield MessageEndEvent(message=reflex_msg)
                            yield TurnEndEvent(message=reflex_msg, tool_results=[])
                        break

                    if stop_reason == "steer_superseded" and not (signal and signal.aborted):
                        # Turn-preserving stream preemption: an obsolete non-tool
                        # LLM stream was cut by a mid-turn voice/typed steer.
                        # Drop the superseded assistant stub (if it carried no
                        # tool calls), close the turn cleanly with zero failover
                        # penalty, drain pending steering immediately, and loop.
                        if not assistant.tool_calls:
                            if context.messages and context.messages[-1] is assistant:
                                context.messages.pop()
                            if new_messages and new_messages[-1] is assistant:
                                new_messages.pop()
                        yield TurnEndEvent(
                            message=_scrub_history_arguments(assistant, None),
                            tool_results=[],
                        )
                        if config.get_steering_messages is not None:
                            pending = _filter_harness_wall_steers(
                                await config.get_steering_messages()
                            )
                        has_more_tool_calls = True
                        continue

                    if not (turn_connectivity_loss or turn_retryable_interruption):
                        # A CLEAN turn reaps the fault-only window: the run has
                        # recovered (or never faulted under it), and the timer
                        # and signal must not outlive the reason they exist --
                        # a later ordinary turn must not inherit a stale abort.
                        if interrupted_recovery_timer is not None:
                            self._unwire_deadline(interrupted_recovery_timer)
                            interrupted_recovery_timer = None
                        interrupted_recovery_signal = None
                        interrupted_recovery_deadline_ms = None

                    if turn_connectivity_loss or turn_retryable_interruption:
                        # THE NETWORK WENT AWAY MID-TURN — the laptop was closed
                        # at home and opened at work. The provider layer has
                        # already spent its patient budget waiting for a route
                        # back (~9 min of connectivity backoff), and there is
                        # still none, so this is the outer, coarser retry.
                        #
                        # Only reachable once output was already forwarded: with
                        # nothing forwarded, the failover driver retries in place
                        # and the turn never ends this way. That is exactly why
                        # the driver CANNOT fix this case itself — those deltas
                        # are already in the user's transcript, so re-issuing the
                        # same request there would stream them a second time
                        # (the invariant `test_a_turn_does_NOT_replay_output_the_
                        # user_already_read` locks down). Continuing HERE is what
                        # makes a retry safe: the partial answer is committed to
                        # the context as an assistant message just below, so the
                        # next request carries it as history and the model writes
                        # only the REMAINDER. Nothing the user has read is
                        # re-rendered, because the continuation is a new message
                        # rather than a replay of the old one.
                        #
                        # The cost of that safety is honesty about the seam: the
                        # model resumes from the text, not from its own hidden
                        # state, so a sentence cut mid-word is continued rather
                        # than rewritten. That beats the alternative this
                        # replaces, which was ending the entire run.
                        #
                        # A STOP OUTRANKS THE RESUME (round-1 review R1 / QA
                        # Q1): resuming would spend request N+1 on a turn the
                        # caller already stopped at request N, and the notice
                        # below would promise the remainder "is being fetched
                        # on the next attempt" -- a promise this path then
                        # breaks. Skipping the resume falls through to the
                        # failure terminal below: the same bounded end the
                        # spent-budget path takes, with the requested stop as
                        # the verdict instead of a lone provider error.
                        graceful_cut = _graceful_cancel_requested(config)
                        # The interrupted-end family adds three narrow gates the
                        # connectivity arm does not need:
                        #
                        #  - NO COMPLETE EXECUTABLE CALL on the failed turn. A
                        #    complete call in a stream the provider ABANDONED is
                        #    a request the model made, but executing it would
                        #    authorize work from a response nothing vouches for,
                        #    so the narrow first scope keeps such turns terminal
                        #    instead of authorizing calls it did not clear.
                        #  - a KNOWN serving spec: the re-ask pins the machine
                        #    that served the failure, and an unknown spec would
                        #    force a guess, which this path must never make.
                        #  - the host must still resolve the SAME requested
                        #    spec; a model switch mid-run cancels the choice
                        #    instead of overruling it.
                        #
                        # These gates are versioned with the marker: widening
                        # them is a contract change, not a tweak.
                        now_ms = time.time() * 1000.0
                        within_recovery_window = (
                            interrupted_recovery_deadline_ms is None
                            or now_ms <= interrupted_recovery_deadline_ms
                        )
                        interrupted_gates_ok = True
                        if turn_retryable_interruption:
                            complete_calls = [
                                call for call in assistant.tool_calls if call.arguments
                            ]
                            current = self._current_model(config)
                            # The pin is the EFFECTIVE API selector of the
                            # failed attempt, carried FAULT-ONLY on the marked
                            # end by the failover frame that already holds the
                            # per-attempt spec (``StreamEndEvent.
                            # attempted_selector``). UNKNOWN means REFUSE: the
                            # loop must never guess the route from the
                            # request's model -- after a sticky handoff or
                            # driver fallback the request can name A while B
                            # served the failure, and a re-ask of A would be a
                            # silent route rewrite wearing a same-route label.
                            # A user model switch since the fault still cancels
                            # the recovery choice.
                            interrupted_gates_ok = (
                                not complete_calls
                                and turn_attempted_selector is not None
                                and turn_model is not None
                                and current.provider == turn_model.provider
                                and current.model_id == turn_model.model_id
                            )
                        if (
                            connectivity_continuations < MAX_CONNECTIVITY_CONTINUATIONS
                            and not graceful_cut
                            and within_recovery_window
                            and interrupted_gates_ok
                        ):
                            connectivity_continuations += 1
                            if turn_retryable_interruption and turn_model is not None:
                                # Arm the fault-only window at the FIRST eligible
                                # fault. Its signal joins every recovery turn's
                                # signal, so the window cuts an IN-FLIGHT stream
                                # as well as refusing a next re-ask.
                                if interrupted_recovery_deadline_ms is None:
                                    chain_end = now_ms + INTERRUPTED_RECOVERY_WINDOW_MS
                                    if config.deadline is not None:
                                        chain_end = min(chain_end, float(config.deadline))
                                    interrupted_recovery_deadline_ms = chain_end
                                    interrupted_recovery_signal = AbortSignal()
                                    interrupted_recovery_timer = self._arm_recovery_window(
                                        interrupted_recovery_signal,
                                        max(0.0, (chain_end - now_ms) / 1000.0),
                                    )
                                pending_interrupted_recovery = _InterruptedRecovery(
                                    requested=turn_model,
                                    attempted=turn_attempted_selector,
                                )
                            # TRUNCATED calls are dropped; COMPLETE ones are not.
                            # A call still being dictated when the socket died is
                            # truncated JSON, and executing it would run a tool
                            # the model never finished asking for. But a call
                            # whose arguments finished arriving BEFORE the cut is
                            # a complete request the model did make, and throwing
                            # it away loses real work twice over: the tool never
                            # runs, and the continuation prompt below then
                            # describes a turn that was "cut off mid-sentence"
                            # while the model's own record of having asked for
                            # the call has been deleted from history.
                            #
                            # `_assemble_tool_call` already draws the line: it
                            # parses the accumulated JSON and leaves `arguments`
                            # empty while keeping `raw_arguments` when the parse
                            # failed. So "parsed, or had nothing to parse" is
                            # complete, and "had raw text that would not parse"
                            # is truncated. A call with NO raw arguments at all
                            # is a zero-argument call, which is complete.
                            truncated = [
                                call
                                for call in assistant.tool_calls
                                if call.raw_arguments and not call.arguments
                            ]
                            assistant.tool_calls = [
                                call for call in assistant.tool_calls if call not in truncated
                            ]
                            # WHITESPACE-ONLY TEXT IS NOT TEXT. The wire builders
                            # drop an assistant turn whose text is whitespace-only
                            # (`_is_empty_assistant`, clients.py: "Whitespace-only
                            # text counts as empty"), so a model that emitted a
                            # single newline before the cut would have its turn
                            # vanish from the request while the continuation
                            # prompt went on referring to "the partial text
                            # above" — pointing at nothing. The guard is aligned
                            # with the serializer so that case routes to the
                            # drop-and-re-ask arm instead. Tool calls ARE content
                            # by that same predicate, so a turn carrying only a
                            # complete call is still committable.
                            resumable_text = bool(assistant.text.strip())
                            if resumable_text or assistant.tool_calls:
                                # The partial answer becomes history, which is
                                # what makes the continuation additive instead of
                                # a replay.
                                #
                                # The partial text is committed VERBATIM,
                                # trailing space and all, so the transcript is
                                # byte-for-byte what the user actually read. That
                                # is safe only because SOMETHING always follows it
                                # below — the continuation prompt, or a tool
                                # result for a surviving call: Anthropic rejects
                                # trailing whitespace on a FINAL assistant
                                # message ("final assistant content cannot end
                                # with trailing whitespace"), and an interrupted
                                # delta is exactly how one is produced. This
                                # message is never final, so the rule does not
                                # apply and nothing has to be trimmed away from
                                # what was displayed.
                                # Journaled/replayed copy: see
                                # ``_scrub_history_arguments`` for why the
                                # executor keeps the original.
                                stored = _scrub_history_arguments(
                                    assistant,
                                    config.redact_tool_result,
                                    config.redact_tool_arguments,
                                )
                                context.messages.append(stored)
                                new_messages.append(stored)
                                if assistant.tool_calls:
                                    # PAIR the survivors. An assistant turn
                                    # carrying a `tool_use` block with no matching
                                    # `tool_result` is a 400 on the Anthropic
                                    # wire, and this turn becomes history for the
                                    # retry rather than being executed — the
                                    # network died before the loop could run it.
                                    # The same synthetic `aborted` result every
                                    # other abandoned-turn path here uses, so the
                                    # model learns the call did not run and may
                                    # re-issue it, which is strictly more
                                    # information than the call having vanished.
                                    # Marked like the other abort emitters so
                                    # the frontends settle the row as an
                                    # interruption rather than a red failure: a
                                    # dropped network is nobody's fault.
                                    await self._append_results(
                                        context,
                                        [
                                            self._synthetic_result(
                                                call,
                                                ABORTED_RESULT_TEXT,
                                                details={FAULT_KEY: FAULT_ABORTED},
                                            )
                                            for call in assistant.tool_calls
                                        ],
                                        new_messages,
                                        redact=config.redact_tool_result,
                                    )
                                if resumable_text or truncated:
                                    # KEYED ON PROSE ALONE — and on an
                                    # interrupted CALL, which has no prose to key
                                    # on — independently of the pairing above.
                                    # An `elif` here silently lost the
                                    # instruction for the one shape, and only
                                    # the prose half was ever emitted, so a turn
                                    # whose call was cut off mid-arguments got an
                                    # instruction to "continue seamlessly" a
                                    # sentence it never finished while the action
                                    # it had chosen quietly vanished from its
                                    # history. A cut that produced BOTH partial
                                    # prose and a complete call took the pairing
                                    # arm and never reached this one at all, so
                                    # text the user had already read was
                                    # committed to history with nothing telling
                                    # the model not to repeat it, and the answer
                                    # could restart mid-sentence ("Paris is the
                                    # capital of Paris is the capital of
                                    # France."). Keeping the calls (above) is
                                    # what made that shape reachable: before it,
                                    # any turn with a call had its calls cleared
                                    # and fell into the text arm, which did append
                                    # this prompt.
                                    #
                                    # Ordering is load-bearing: the synthetic tool
                                    # results are appended FIRST, so the prompt
                                    # still lands after them and the `tool_use` →
                                    # `tool_result` adjacency the wire requires is
                                    # never broken by a user turn wedged between.
                                    # Verified on both real serializers for this
                                    # shape: Anthropic gets blocks
                                    # `[[text],[text,tool_use],[tool_result],[text]]`
                                    # with no unpaired id, OpenAI gets roles
                                    # `user,assistant,tool,user`. Anthropic renders
                                    # a `tool_result` as a USER turn, so the prompt
                                    # follows one — legal since Anthropic began
                                    # accepting consecutive same-role messages
                                    # (Oct 2024), and the alternation concern the
                                    # comment below raises is about a TRAILING
                                    # assistant turn, which this shape never has.
                                    #
                                    # A CONTINUATION INSTRUCTION, not a bare
                                    # trailing assistant turn. Leaving the partial
                                    # answer last is "prefilling", which current
                                    # Claude models refuse outright ("Prefilling
                                    # assistant messages is not supported for this
                                    # model", HTTP 400) — so the very models this
                                    # harness defaults to would turn a recoverable
                                    # network blip into a hard failure. A
                                    # user-role instruction is legal on every
                                    # wire, keeps the alternation Anthropic
                                    # documents, and states the constraint the
                                    # model must respect: continue, do not
                                    # restart, because the user has ALREADY READ
                                    # the text above.
                                    #
                                    # Appended to new_messages as well as to the
                                    # live context, because `new_messages` is what
                                    # `AgentEndEvent` hands to the host to
                                    # PERSIST. Left out, a resumed session reads
                                    # the partial answer glued directly to its
                                    # continuation with no record that a network
                                    # interruption sat between them — and a run
                                    # that continued more than once persisted a
                                    # run of consecutive assistant messages that
                                    # no longer explains itself, which compaction
                                    # then summarises. It is harness chrome, so
                                    # the front ends suppress it on replay the
                                    # same way they already suppress the
                                    # compaction continuation prompt, through the
                                    # ONE shared decision in `harness.rows`
                                    # (`is_harness_chrome`), which recognises EVERY
                                    # shape `_continuation_instruction` can return —
                                    # the composed form included. Equality with the
                                    # prose prompt alone was not enough: the
                                    # composed and tool-call-only shapes are not
                                    # members of `harness_chrome_prompts()`, and a
                                    # resumed session painted them as the
                                    # operator's own words. REPLAY is
                                    # the only surface that needs it: this row
                                    # reaches the transcript via
                                    # `_persist_new_messages`, which appends
                                    # without emitting a `MessageStartEvent`, so
                                    # there is no live announcement to suppress
                                    # and the announce loop is correctly untouched.
                                    prompt = Message.user(
                                        _continuation_instruction(
                                            resumable_text=resumable_text,
                                            interrupted=truncated,
                                        )
                                    )
                                    context.messages.append(prompt)
                                    new_messages.append(prompt)
                            # Neither text nor a surviving call? The message is
                            # DROPPED rather than committed: there is nothing to
                            # continue from, and an assistant message with no
                            # content blocks is rejected outright on the Anthropic
                            # wire ("text content blocks must be non-empty"),
                            # which would kill the very run this is rescuing. The
                            # retry simply re-asks the original question.
                            #
                            # The turn is CLOSED before continuing. `TurnEndEvent`
                            # is what drives a front end's per-turn reconciliation
                            # — in the TUI, `_retire_live_tool_cards`, the only
                            # routine path that settles rows for calls that never
                            # ran. Without it a call the model was still dictating
                            # when the socket died leaves a spinner animating
                            # forever on a turn that ended, and the working line
                            # keeps announcing "composing a call" while the
                            # continued turn streams prose. Every other continuing
                            # path in this loop reaches a TurnEndEvent; this one
                            # must too.
                            yield TurnEndEvent(
                                message=(
                                    _scrub_history_arguments(
                                        assistant,
                                        config.redact_tool_result,
                                        config.redact_tool_arguments,
                                    )
                                    if context.one_turn_secret_leases
                                    else _scrub_history_arguments(assistant, None)
                                ),
                                tool_results=[],
                            )
                            # The notice states what HAS happened, not what is
                            # hoped for, and it is WRITTEN FOR BOTH FAMILIES the
                            # branch serves: our own connection dying, and a
                            # gateway reporting its upstream host dying in band.
                            # "network connection lost" was true of the first and
                            # false of the second — on an aggregator's upstream
                            # failure the machine's network is fine and the
                            # gateway's host is what died — so it named a cause
                            # the loop cannot know. What it CAN know is the one
                            # fact both share: the stream stopped mid-answer and
                            # the rest of the turn is being fetched on the next
                            # attempt. It is emitted BEFORE the retry, so it
                            # cannot honestly claim a reconnection either — on a
                            # genuinely dead network the old wording told the user
                            # three times that the machine had reconnected and
                            # then ended the run. Naming the budget also shows it
                            # being spent rather than repeating one identical line.
                            # SAME ROUTE is only true of the interrupted-end
                            # family: its recovery pins the route the failed
                            # turn attempted (``_InterruptedRecovery``). The
                            # legacy connectivity cut re-asks through the
                            # ordinary router, which may legitimately land on a
                            # substitute, so it keeps the general wording --
                            # one message, two honest variants.
                            if turn_retryable_interruption:
                                notice_text = (
                                    "response stream interrupted mid-answer — "
                                    "resuming the turn on the same route "
                                    f"({connectivity_continuations}/"
                                    f"{MAX_CONNECTIVITY_CONTINUATIONS})"
                                )
                            else:
                                notice_text = (
                                    "response stream cut mid-answer — "
                                    f"resuming the turn ({connectivity_continuations}/"
                                    f"{MAX_CONNECTIVITY_CONTINUATIONS})"
                                )
                            yield NoticeEvent(text=notice_text, kind="warning")
                            has_more_tool_calls = True
                            continue
                        # Budget spent and still offline: fall through to the
                        # terminal branch below, which surfaces the provider's
                        # own diagnostic error. A dead network must end the run
                        # with a bounded, named failure rather than retry forever.

                    if assistant.usage is not None and assistant.usage.context_tokens:
                        # Only a REPORTED count advances the hint: a wire that
                        # omits it must not blank a figure the previous call
                        # (or the host's seed) supplied.
                        run_context_tokens = int(assistant.usage.context_tokens)
                    if turn_graceful_budget_stop:
                        # A bounded check that owns this request spent its
                        # enforced budget and the scoped admission refused the
                        # next one BEFORE dispatch. No provider call happened,
                        # so there is NO assistant message to commit, announce
                        # or persist: end the run through the ordinary
                        # completion shape (``aborted=False``, no error). The
                        # aborted terminal would append an empty
                        # ``stop_reason="aborted"`` row to ``new_messages``
                        # (persisted, replayed on resume) that every transcript
                        # fold reads as an interrupted, user-stopped turn —
                        # contradicting the completion the session publishes.
                        yield TurnEndEvent(message=assistant, tool_results=[])
                        yield AgentEndEvent(
                            messages=new_messages,
                            aborted=False,
                            generation=generation,
                        )
                        self._discard_pending_custom(pending)
                        return

                    stored = _scrub_history_arguments(
                        assistant, config.redact_tool_result, config.redact_tool_arguments
                    )
                    context.messages.append(stored)
                    new_messages.append(stored)

                    if stop_reason in ("error", "aborted", "refusal"):
                        # A STOP OUTRANKS EVERY RESEND IN THIS SECTION (round-1
                        # review R1 / QA Q2): the echo fill and the thinking-off
                        # retreat would each spend request N+1 -- and mutate the
                        # run's model -- on a turn the caller already stopped at
                        # request N. Read ONCE here so both gates and the
                        # terminal's verdict agree on a single reading; the
                        # protected helper keeps a broken hook at no-cancel, and
                        # the retries stay live whenever no stop is pending.
                        graceful_error = _graceful_cancel_requested(config)
                        # FIRST recovery for a refused reasoning echo: re-send the
                        # SAME request with the echo filled.
                        #
                        # This is the BENIGN half of the pair and it is tried
                        # first, before anything gives up a capability. Filling
                        # the echo adds a short placeholder sentence per blank
                        # assistant turn and changes nothing else -- same route,
                        # same effort, same thinking mode, same tools -- while
                        # the alternative below disables the model's reasoning
                        # for the rest of the run. The asymmetry is why they are
                        # ordered this way and why they are gated differently:
                        # a refusal whose OWN WORDS say the echo is missing is
                        # evidence the fill is what this request needs, so this
                        # branch needs no capability bit at all.
                        #
                        # Capability-INDEPENDENT on purpose, and that is not a
                        # hypothetical: the bit is a prediction about which
                        # routes run this validator, derived from the model's
                        # family (``model.configure.reasoning_echo_required``).
                        # A family rule cannot know about a model it has never
                        # seen -- the next generation id, the same weights behind
                        # a rebranded or relayed host -- and a spec that never
                        # went through the derivation can state the bit off
                        # outright. The provider's own wording is direct evidence
                        # about THIS request, so when the wording says the echo is
                        # missing and the spec we SENT was not carrying one, the
                        # fill is the measured answer (live: unfilled body 400,
                        # filled body 200 on the same window).
                        #
                        # That gate is on ``turn_model`` rather than on
                        # ``config.model`` because the two differ whenever a host
                        # resolves per call: what matters is whether the request
                        # the provider just refused carried an echo, and only the
                        # resolved spec can answer that.
                        #
                        # Bounded like every other recovery in this loop, and
                        # gated on nothing having been SHOWN: a 400 arrives
                        # before the first byte, and a turn the user has already
                        # read may not be replayed.
                        #
                        # ``not assistant.tool_calls`` is that gate, and it means
                        # a refusal that arrives AFTER streamed tool-call deltas
                        # gets no recovery at all -- inherited from the retreat
                        # below, not introduced here, and recorded on the PR as
                        # not addressed. A turn whose call is already on screen
                        # (or executing) is no more replayable than one with text,
                        # so lifting it is a design question about partial calls
                        # rather than a line to change.
                        if (
                            stop_reason == "error"
                            and reasoning_echo_fill_retries < MAX_REASONING_ECHO_FILL_RETRIES
                            and not assistant.text.strip()
                            and not assistant.tool_calls
                            and turn_model is not None
                            and not turn_model.requires_reasoning_echo
                            and _is_reasoning_echo_rejection(stream_error)
                            and not graceful_error
                        ):
                            reasoning_echo_fill_retries += 1
                            # The refused turn must not reach the retry's
                            # history: it carries nothing the user saw, and the
                            # next request has to re-send the same conversation
                            # that was just refused.
                            if context.messages and context.messages[-1] is assistant:
                                context.messages.pop()
                            if new_messages and new_messages[-1] is assistant:
                                new_messages.pop()
                            config.model = config.model.model_copy(
                                update={"requires_reasoning_echo": True}
                            )
                            echo_fill_route = (turn_model.provider, turn_model.model_id)
                            yield _notice(_nt.reasoning_echo_filled(), kind="warning")
                            has_more_tool_calls = True
                            continue
                        # SECOND recovery, and the one that needs a gate: a
                        # route that never sends the echo must not have a rung
                        # of its own ladder disabled by a message that merely
                        # resembles this one. DeepSeek's thinking mode can refuse
                        # a request for a missing reasoning echo even though the
                        # body echoes one on every turn it has anything for (see
                        # ``ModelSpec.requires_reasoning_echo``). That refusal is
                        # recoverable rather than fatal: the same request with
                        # thinking disabled answers 200 (measured live), so spend
                        # one call on that instead of ending the turn.
                        #
                        # Gated on nothing having been SHOWN: the loop may only
                        # replay a turn whose output the user has not read, and
                        # a 400 arrives before the first byte. Gated on the
                        # provider's OWN WORDS and not on the capability bit:
                        # the bit is a prediction about which routes run this
                        # validator, and a prediction that is wrong must not turn
                        # a recoverable refusal into a dead turn -- which is
                        # exactly what it did, as an unclassified
                        # "unknown: invalid request (HTTP 400)" incident on a
                        # route whose spec never got the bit
                        # (``model.configure._served_model_family`` records how
                        # a route can be right and the bit wrong). The wording
                        # is direct evidence that THIS request lost the echo, so
                        # it is the wording that decides; the rung check below
                        # is the real precondition, because a model with no
                        # thinking-off rung is one the retry cannot help.
                        #
                        # That precondition excludes the route this was written
                        # for: `openrouter/deepseek/deepseek-v4.1-flash` ships
                        # the ladder ('low','high','max') with no `none` rung, so
                        # a refusal there still ends the turn after one request.
                        # On that route the echo DERIVATION is the whole
                        # protection and this is a backstop for the routes that
                        # do have a rung; it is not the recovery that saves the
                        # aggregator, and the test that pins it must derive its
                        # spec rather than hand one a rung production never
                        # builds.
                        #
                        # Deliberately still reads the RUN's model for the
                        # ladder, exactly as it shipped: the retreat is a
                        # statement about the model this run is on, while the
                        # fill above is a statement about the request that was
                        # sent -- and only ``turn_model`` can answer the second.
                        if (
                            stop_reason == "error"
                            and reasoning_echo_retries < MAX_REASONING_ECHO_RETRIES
                            and not assistant.text.strip()
                            and not assistant.tool_calls
                            and _is_reasoning_echo_rejection(stream_error)
                            and not graceful_error
                        ):
                            thinking_off = _thinking_off_effort(config.model)
                            if thinking_off is not None:
                                reasoning_echo_retries += 1
                                # The refused turn must not reach the retry's
                                # history: it carries nothing the user saw, and
                                # the next request has to re-send the same
                                # conversation that was just refused.
                                if context.messages and context.messages[-1] is assistant:
                                    context.messages.pop()
                                if new_messages and new_messages[-1] is assistant:
                                    new_messages.pop()
                                config.model = config.model.model_copy(
                                    update={"reasoning_effort": thinking_off}
                                )
                                # A ceiling as well as the snapshot: a host whose
                                # resolver returns its OWN model would otherwise
                                # put the retry straight back at the rung that was
                                # just refused (the empty-truncation retreat sets
                                # one for the same reason).
                                effort_ceiling = thinking_off
                                yield _notice(_nt.reasoning_echo_thinking_off(), kind="warning")
                                has_more_tool_calls = True
                                continue
                        # Pair every dangling tool call so the wire stays legal.
                        # "refusal" rides this branch because it is terminal the
                        # same way an error is: the model declined, so there is
                        # nothing to feed back for another call — and it must
                        # NOT fall through to the clean-stop path, where the
                        # turn ended with an empty frame and no explanation of
                        # what the provider refused (the silent-refusal bug).
                        # ``stream_error`` carries the provider's own refusal
                        # message, which is what lets the user decide whether
                        # to rephrase or switch models.
                        #
                        # ONLY the ABORT arm is marked with a fault class. A
                        # refusal and a stream error both ride this branch and
                        # are genuine failures — nothing was stopped, the
                        # provider declined — so they keep today's unmarked
                        # result. `aborted` is computed HERE rather than at the
                        # event below because the markers must agree with it:
                        # same verdict line, one reading.
                        # A requested stop is a verdict of its own kind even
                        # when the stop is what SKIPPED the resends above: the
                        # turn ends because the caller asked, not because the
                        # provider failed (round-1 review R1 / QA Q1-Q2). The
                        # fault markers below read this same line, so they
                        # cannot disagree with it.
                        aborted = (
                            stop_reason == "aborted"
                            or bool(signal and signal.aborted)
                            or graceful_error
                        )
                        # Q-1 (round 1): the terminal left by an exhausted
                        # continuation budget must name its own history. The
                        # notices streamed the budget being spent while the run
                        # was live, but the frame a record keeps —
                        # ``agent_end.error`` — held only the provider's
                        # diagnostic, so a reader seeing just the terminal could
                        # not tell that three resumptions had already been made
                        # and failed. Appended, never prepended: classifiers read
                        # the provider's words first. ``aborted`` is already false
                        # whenever ``turn_connectivity_loss`` is set (that flag
                        # only rides ``stop_reason == "error"`` turns); the check
                        # is kept so the two terminal shapes can never share a
                        # message.
                        if (
                            (turn_connectivity_loss or turn_retryable_interruption)
                            and not aborted
                            and connectivity_continuations >= MAX_CONNECTIVITY_CONTINUATIONS
                        ):
                            stream_error = (
                                f"{stream_error} — the response stream was cut "
                                f"mid-answer and the continuation budget is spent "
                                f"({connectivity_continuations}/"
                                f"{MAX_CONNECTIVITY_CONTINUATIONS} retries used)"
                            )
                        placeholder_details = {FAULT_KEY: FAULT_ABORTED} if aborted else None
                        placeholders = [
                            self._synthetic_result(
                                call, ABORTED_RESULT_TEXT, details=placeholder_details
                            )
                            for call in assistant.tool_calls
                        ]
                        await self._append_results(
                            context,
                            placeholders,
                            new_messages,
                            redact=config.redact_tool_result,
                        )
                        yield TurnEndEvent(
                            message=(
                                stored
                                if context.one_turn_secret_leases
                                else _scrub_history_arguments(assistant, None)
                            ),
                            tool_results=[],
                        )
                        yield AgentEndEvent(
                            messages=new_messages,
                            aborted=aborted,
                            error=stream_error,
                            failing_model=turn_failing_model,
                            failover_from=turn_failover_from,
                            # Only on a failed (not aborted) turn: an abort's
                            # provider error is the user's stop, not evidence.
                            provider_failure=None if aborted else turn_provider_failure,
                            generation=generation,
                        )
                        self._discard_pending_custom(pending)
                        return

                    if turn_degenerate is not None:
                        # THE DEGENERATION ARM (``harness.degeneration``). The
                        # guard cut this stream because it had become one short
                        # passage repeated verbatim, so the turn ends as a
                        # ``length`` stop -- and this arm claims it BEFORE the
                        # ordinary length arm below, for two reasons. That
                        # arm's copy ("spent its whole output budget") is false
                        # here: the stream was stopped after ~10 KB precisely so
                        # the budget was NOT spent. And its remedy is the wrong
                        # one: it retreats an effort rung and replays the same
                        # request, which in the measured trace looped again,
                        # identically, on both retreats. So the recovery keeps
                        # the established re-ask SHAPE (drop the turn, append a
                        # chrome prompt, go round) with its own budget and its
                        # own words, and an abort still outranks it: an aborted
                        # stream never reaches here (``stop_reason`` is
                        # ``aborted``, handled by the branch above).
                        #
                        # The looping message leaves the wire history for the
                        # empty-truncation retry's reason and one of its own:
                        # replaying ten kilobytes of the loop anchors the retry
                        # on exactly what it must not continue. Any tool call
                        # in it never ran and is dropped with it, which is what
                        # the steer tells the model. Identity is ``stored``, the
                        # object actually appended above.
                        if context.messages and context.messages[-1] is stored:
                            context.messages.pop()
                        if new_messages and new_messages[-1] is stored:
                            new_messages.pop()
                        if _graceful_cancel_requested(config):
                            # A requested stop outranks the re-ask, as on every
                            # recovery arm: end the run the way the boundary
                            # below ends a stopped one.
                            yield AgentEndEvent(
                                messages=new_messages, aborted=True, generation=generation
                            )
                            self._discard_pending_custom(pending)
                            return
                        if degenerate_stream_recoveries >= MAX_DEGENERATE_STREAM_RECOVERIES:
                            # NAMED, and named for what happened. Not
                            # ``OUTPUT_LIMIT_CAUSE``: its sentence ("hit the
                            # model's output limit") is the false claim this arm
                            # exists to avoid. The error is the record a parent,
                            # an exec caller and the session's incident read.
                            yield AgentEndEvent(
                                messages=new_messages,
                                error=(
                                    "Degenerate output: the model's "
                                    f"{turn_degenerate.channel} fell into a verbatim loop "
                                    f"(a {turn_degenerate.period}-character passage repeated "
                                    f"{turn_degenerate.repeats}+ times) on "
                                    f"{degenerate_stream_recoveries + 1} attempts in this run. "
                                    "The harness stopped each attempt as soon as the loop was "
                                    "detected; rephrase the request or switch models."
                                ),
                                generation=generation,
                            )
                            self._discard_pending_custom(pending)
                            return
                        degenerate_stream_recoveries += 1
                        # ONE steer in the transcript, never a run of them. A
                        # consecutive trip finds the previous steer as the last
                        # row (the looping turn it followed was just dropped),
                        # so it is retired before the fresh one goes in; at the
                        # cap (above) the existing one stays as the record.
                        # Without this the next user turn read "your last
                        # message was stopped…" twice in a row with nothing
                        # between (review n2). Matched on the text: the steer is
                        # a fresh ``Message.user`` per trip.
                        # Only a steer THIS run minted (the tail of both lists):
                        # a row an earlier run persisted is durable history and
                        # is never rewritten from here.
                        last = context.messages[-1] if context.messages else None
                        if (
                            isinstance(last, Message)
                            and last.role == "user"
                            and last.text == DEGENERATE_STREAM_RECOVERY_PROMPT
                            and new_messages
                            and new_messages[-1] is last
                        ):
                            context.messages.pop()
                            new_messages.pop()
                        # Persisted for the reason every recovery prompt is: a
                        # resumed session must be able to see why it was
                        # re-asked. Harness chrome -- see
                        # ``harness.rows.harness_chrome_prompts``.
                        recovery = Message.user(DEGENERATE_STREAM_RECOVERY_PROMPT)
                        context.messages.append(recovery)
                        new_messages.append(recovery)
                        # No TurnEndEvent: the turn is not in the transcript, so
                        # there is no live row to settle (the nameless and
                        # wordless re-asks' reason). And, unlike those siblings,
                        # NO NOTICE -- deliberately, and only for now: each of
                        # them yields catalogue copy, and a new message here
                        # needs a translated ``tui.notices`` key in every
                        # carried locale (review m1, deferred to a follow-up
                        # PR). The record is the ``degenerate_stream`` payload
                        # on the ``message_end`` already emitted, which every
                        # surface reads to label the cut row honestly
                        # (``rows.assistant_stop_notice``), plus the log line.
                        has_more_tool_calls = True
                        continue

                    if nameless_call_drops:
                        # A tool call with no name cannot execute and cannot be
                        # replayed on any wire (see the assembly guard in
                        # ``_model_turn``), so the transcript has no row for it
                        # and no result the model could read. When it was the
                        # turn's ONLY output, the turn would end here with the
                        # model unaware its call vanished -- so it is re-asked
                        # with the one fact only this layer knows, bounded like
                        # every other recovery in this loop. With a surviving
                        # call the turn continues on its own; the drop is still
                        # told to the user, because it is real either way.
                        reasks_left = nameless_call_recoveries < MAX_NAMELESS_CALL_RECOVERIES
                        # A requested boundary outranks the recovery: the re-ask
                        # would spend request N+1 on a turn the caller already
                        # stopped at request N. Skipping it here -- instead of
                        # re-asking and only aborting afterwards -- falls
                        # through to the post-tool boundary below, which ends
                        # the turn as aborted: the same terminal a cancel
                        # landing after a completed batch gets.
                        graceful = _graceful_cancel_requested(config)
                        recovering = (
                            not assistant.tool_calls
                            and stop_reason == "toolUse"
                            and reasks_left
                            and not graceful
                        )
                        ending = (
                            not assistant.tool_calls
                            and stop_reason == "toolUse"
                            and not reasks_left
                        )
                        if recovering:
                            nameless_call_recoveries += 1
                            # Appended after the turn's own message (already in
                            # ``context.messages`` above) so it reads as the
                            # harness explaining why the conversation continues,
                            # and persisted for the same reason every recovery
                            # prompt is: a resumed session must be able to see
                            # why it was re-asked. Harness chrome -- see
                            # ``harness.rows.harness_chrome_prompts``.
                            recovery = Message.user(NAMELESS_CALL_RECOVERY_PROMPT)
                            context.messages.append(recovery)
                            new_messages.append(recovery)
                        if recovering:
                            notice = (
                                "a tool call arrived without a tool name and was "
                                "not executed — re-asking the model to re-issue it"
                            )
                        elif ending:
                            # The budget is spent, so this drop is what ends the
                            # turn -- and an ending left unnamed reads as a
                            # completed answer on every surface (the
                            # continuation-limit doctrine; review N1). "turn",
                            # not "run": a queued steering/aside/follow-up
                            # message can still re-open the loop after this, and
                            # copy claiming the run's end would then be false.
                            notice = (
                                "a tool call arrived without a tool name and was "
                                "not executed — no further re-asks; ending the turn"
                            )
                        else:
                            notice = "a tool call arrived without a tool name and was not executed"
                        yield NoticeEvent(text=notice, kind="warning")
                        if recovering:
                            # No TurnEndEvent on this path, deliberately: the
                            # call was never announced (announcements are minted
                            # on the first name fragment) and nothing was shown
                            # for it, so there is no live row to settle -- same
                            # shape as the reasoning-echo re-send above.
                            has_more_tool_calls = True
                            continue

                    # Whether the provider sent nothing at all this turn. Settled
                    # once, here, so the consecutive count below resets on EVERY
                    # other outcome (text, calls, a ``length`` cut, a reasoning-
                    # only stop) and the wordless arm further down reads it.
                    turn_provider_empty = stop_reason == "stop" and is_provider_empty(assistant)
                    if not turn_provider_empty:
                        empty_provider_retries = 0

                    tool_results: list[ToolResult] = []
                    injected_intents: list[bool] = []
                    if stop_reason == "length":
                        # Whitespace-only prose counts as NOTHING, which is how
                        # ``rows.assistant_stop_notice`` reads the same turn:
                        # it strips before deciding, so a bare truthiness test
                        # on ``text`` here had the live notice announce a CUT
                        # ANSWER over a fold that reported no answer at all
                        # (review R2-n4). Both sides strip, so the two surfaces
                        # cannot describe one event in two voices.
                        has_text = bool(assistant.text and assistant.text.strip())
                        silent = not has_text and not assistant.tool_calls
                        # Same boundary rule as the nameless re-ask above: a
                        # requested stop must not pay for the retreat's extra
                        # request. Read only for the silent arm -- the recovery
                        # this gates exists only there, and a non-silent length
                        # turn already reaches the post-response boundary
                        # below.
                        graceful_length = silent and _graceful_cancel_requested(config)
                        # The limit's ARM, per call, computed ONCE — the notice
                        # below states the turn's arm from this list and the
                        # placeholder loop stamps each call's marker from it, so
                        # the turn-level sentence the operator reads and the
                        # per-call row underneath it cannot disagree about the
                        # same call. Empty (and therefore harmless) on the arms
                        # with no call: `silent`, and the prose arms.
                        cut_calls = [_limit_cut_arguments(call) for call in assistant.tool_calls]
                        retry_eligible = (
                            silent and empty_truncation_retries < MAX_EMPTY_TRUNCATION_RETRIES
                        )
                        # The ladder is consulted even when the boundary has
                        # already claimed the retreat: WHICH rung the turn would
                        # have gone to is what the notice below reports, and it
                        # is the difference between "no cheaper setting exists"
                        # (nothing was skipped) and "a stop was
                        # requested" (a rung existed and stayed unspent).
                        # Claiming a ladder cause that was never consulted is
                        # the false-cause class this family exists to remove.
                        lower = _lower_effort(config.model) if retry_eligible else None
                        if retry_eligible and not graceful_length:
                            if lower is not None:
                                empty_truncation_retries += 1
                                # The empty turn must not reach the retry's
                                # wire history: an assistant message with no
                                # content blocks is an illegal request on the
                                # Anthropic wire, and replaying "I said
                                # nothing" teaches the retry to say nothing.
                                if context.messages and context.messages[-1] is assistant:
                                    context.messages.pop()
                                if new_messages and new_messages[-1] is assistant:
                                    new_messages.pop()
                                config.model = config.model.model_copy(
                                    update={"reasoning_effort": lower}
                                )
                                # The ceiling covers the retry, not the run:
                                # cleared immediately after that call returns
                                # (see the note under ``assistant is None``).
                                effort_ceiling = lower
                                yield _notice(
                                    _nt.budget_exhausted_retry(effort=lower), kind="warning"
                                )
                                has_more_tool_calls = True
                                continue
                        if silent:
                            # NO RETREAT RUNG AND NOTHING PRODUCED. ``lower`` is
                            # ``None`` for the router's ``auto`` sentinel (it
                            # delegates the level to the server, so no rung sits
                            # below it -- ``_lower_effort``), so this arm used to
                            # be the whole story: a notice, and a run that ended
                            # having produced NOTHING while every surface read it
                            # as finished. A delegated CHILD is the case that
                            # matters most -- its deliverable is the point, and
                            # the parent paid to resume it.
                            #
                            # So the loop spends one re-ask first, the
                            # wordless-stop recovery's shape: state the one fact
                            # only this layer knows (cut off at the output limit,
                            # not finished) and give the model a chance to
                            # produce its next action in smaller pieces. The
                            # graceful-cancel boundary is honoured exactly as the
                            # retreat above honours it: a requested stop must not
                            # pay for one more request.
                            #
                            # ``retry_eligible`` is part of the condition and not
                            # decorative: it is what keeps a LADDERED model's
                            # exhausted retries on their existing path. On that
                            # shape the loop DID retreat (it offered two cheaper
                            # rungs and the model returned empty on each), the
                            # retries are spent, and the remaining move -- stepping
                            # the model down -- belongs to the operator. The arm
                            # here is the one with NO rung to offer at all: the
                            # ladder is consulted and declines (``lower is None``
                            # while the retries are unspent) — the router's
                            # ``auto`` sentinel, or a ladder already at its
                            # cheapest real rung.
                            if (
                                lower is None
                                and retry_eligible
                                and not graceful_length
                                and length_silent_recoveries < MAX_LENGTH_SILENT_RECOVERIES
                            ):
                                length_silent_recoveries += 1
                                # The empty turn must not reach the re-ask's wire
                                # history, for the empty-truncation retry's two
                                # reasons: an assistant message with no content
                                # blocks is illegal on the Anthropic wire, and
                                # replaying "I said nothing" teaches the re-ask to
                                # say nothing.
                                if context.messages and context.messages[-1] is assistant:
                                    context.messages.pop()
                                if new_messages and new_messages[-1] is assistant:
                                    new_messages.pop()
                                # Persisted for the same reason every recovery
                                # prompt is: a resumed session must be able to see
                                # why it was re-asked. Harness chrome -- see
                                # ``harness.rows.harness_chrome_prompts``.
                                recovery = Message.user(LENGTH_STOP_RECOVERY_PROMPT)
                                context.messages.append(recovery)
                                new_messages.append(recovery)
                                yield _notice(_nt.budget_exhausted_continue(), kind="warning")
                                # No TurnEndEvent, for the wordless recovery's
                                # reason: nothing was announced or shown for this
                                # turn, so there is no live row to settle.
                                has_more_tool_calls = True
                                continue
                            if lower is None and not graceful_length:
                                # The turn is ending with NOTHING and the loop has
                                # no move left to offer: either no rung exists at
                                # all (the ``auto`` sentinel), its ONE re-ask is
                                # already spent, or a laddered model spent its own
                                # lower-effort retries and kept returning empty.
                                # Every one of those ends must be NAMED at its end
                                # instead of left bare -- a bare end every surface
                                # reads as a completed answer, which is how a
                                # cut-off child reached its parent saying it had
                                # finished (``incidents.OUTPUT_LIMIT_CAUSE``;
                                # ``Session._classify_cut_off`` turns the pair into
                                # an involuntary error outcome).
                                #
                                # Reached only AFTER the re-ask arm above, which
                                # continues when it fires, so ``length_silent_
                                # recoveries`` is necessarily spent when that shape
                                # gets here; ``retry_eligible`` being false (a
                                # laddered model's retries spent) is the other
                                # shape, and both are the same fact -- the loop
                                # cannot continue this turn. The graceful boundary
                                # is read again here (the same predicate the arms
                                # above and the boundary below use) so a requested
                                # stop can never be branded involuntary. Reset per
                                # model call (above), so a run that recovers
                                # through a late injection and then answers is not
                                # branded with an earlier call's cut-off.
                                length_silent_cut_off = True
                            # No cheaper rung to retry at (or the retries are
                            # spent): the turn is about to end with NOTHING on
                            # screen — minutes of "thinking" and then silence,
                            # the exact failure shape reported from session
                            # f3c058d1. A notice is the minimum honest frame,
                            # and it names WHICH limit ended the retreat
                            # (review N1) so the user knows whether another
                            # manual retry could still step down.
                            if empty_truncation_retries >= MAX_EMPTY_TRUNCATION_RETRIES:
                                noun = "retry" if empty_truncation_retries == 1 else "retries"
                                cause = f"{empty_truncation_retries} lower-effort {noun} spent"
                            elif lower is None:
                                cause = "no lower effort setting to retry at"
                            else:
                                # The ladder HAD a rung and it was not spent:
                                # the boundary claimed the retreat, and that is
                                # the only cause left to name -- a ladder claim
                                # here would be false.
                                cause = "a stop was requested"
                            yield _notice(
                                _nt.budget_exhausted_no_output(cause=cause), kind="warning"
                            )
                        elif has_text:
                            # A partial ANSWER, which is the case the missing
                            # signal hid best: the prose that arrived reads as a
                            # complete short reply, and neither the TUI nor the
                            # phone folded the stop into a notice (review round 1,
                            # B1; reproduced by QA Q1 against a live provider).
                            #
                            # This arm also owns the turn that streamed prose AND a
                            # call in flight, which is why it is tested before
                            # ``tool_calls`` below: ``rows.assistant_stop_notice``
                            # reads that same turn text-first, so checking the call
                            # first had the live row announce "mid tool call" over
                            # a fold that said "answer cut off" -- one event in two
                            # voices, the exact failure this family exists to
                            # prevent, on a turn where there genuinely IS an answer
                            # to cut off (design round 2, D7).
                            #
                            # The remedy clause is not decoration: for a session
                            # with no reader who can ask — a delegated CHILD,
                            # whose parent can continue it only by paying for a
                            # resume — the loop continues the answer ITSELF, once,
                            # when ``continue_truncated_answer`` is on, and the
                            # notice says so. Every other session keeps the
                            # move it can actually make. A cut call IS re-asked,
                            # but only the call: the answer's remainder was never
                            # sent.
                            if (
                                config.continue_truncated_answer
                                and not assistant.tool_calls
                                and not _graceful_cancel_requested(config)
                                and truncated_answer_continuations
                                < MAX_TRUNCATED_ANSWER_CONTINUATIONS
                            ):
                                truncated_answer_continuations += 1
                                # Persisted for the same reason every recovery
                                # prompt is: a resumed session must be able to
                                # see why the conversation continues. Harness
                                # chrome -- see
                                # ``harness.rows.harness_chrome_prompts``.
                                recovery = Message.user(CONTINUE_TRUNCATED_ANSWER_PROMPT)
                                context.messages.append(recovery)
                                new_messages.append(recovery)
                                yield _notice(_nt.output_limit_continuing(), kind="warning")
                                # No TurnEndEvent: the turn is still live, and the
                                # row settles when the continued answer arrives.
                                has_more_tool_calls = True
                                continue
                            if (
                                config.continue_truncated_answer
                                and not assistant.tool_calls
                                and not _graceful_cancel_requested(config)
                            ):
                                # The one continuation is spent and the answer is
                                # STILL cut: the end must be NAMED, or a parent
                                # reads a truncated report as a finished one —
                                # the same misread the silent arm's brand
                                # removes. A text+call turn is left alone here:
                                # the call arm owns its re-ask.
                                length_answer_cut_off = True
                            yield _notice(_nt.output_limit_cut_off(), kind="warning")
                        elif assistant.tool_calls:
                            # Visible truncation with a call in flight and no prose
                            # to pronounce it: the call was NOT executed (the
                            # batch below pairs placeholders instead). Nothing
                            # else said so -- the loop's only length notice was
                            # the silent arm above, no surface had a length arm
                            # at all, and the result the model got back read just
                            # "aborted" -- so a model asked to write a large file
                            # reported that the call "came through empty",
                            # declined to retry, and the file was never written
                            # (QA round 1, Q2). Say which limit it was and what
                            # the loop is doing about it.
                            #
                            # WHICH ARM, though: `cut_calls` above already
                            # answers it, and this line used to answer "cut"
                            # unconditionally. On a turn whose calls all arrived
                            # COMPLETE that told the operator the model was being
                            # re-asked for a smaller call while the model's own
                            # result for it said the opposite ("Its arguments
                            # arrived complete, so there is nothing here to
                            # shrink. Re-issue this call as it is.") and the
                            # call's row said the opposite again -- the same
                            # false cause as review F1, one surface up (design
                            # round 1, D1; QA Q-R2-1; review round 2, MINOR-2).
                            # A MIXED turn takes the cut line: a call in it really
                            # was cut mid-dictation, which is what that clause
                            # claims, and the complete calls' rows stay precise
                            # about themselves.
                            #
                            # The reader also still learns the call never ran,
                            # from the placeholder result appended below:
                            # ``rows.output_limit_call_receipt`` says so on the
                            # call's own row, from the arm marker that result
                            # carries (not from this model-facing text, which a
                            # row must not paint: review F2).
                            notice_message = (
                                _nt.output_limit_tool_call()
                                if any(cut_calls)
                                else _nt.output_limit_before_call()
                            )
                            yield _notice(notice_message, kind="warning")
                        # Truncated: pair placeholders, do NOT execute.
                        #
                        # A synthetic result rather than the bare
                        # ``ABORTED_RESULT_TEXT``: the model sees this as the result
                        # of the call it watched itself emit, and the actionable
                        # fact is that the OUTPUT LIMIT ended the turn, not that
                        # some turn ended. Same distinction, and same measured
                        # cost, as the constants' own comment.
                        #
                        # The TEXT is chosen per call, and so is the marker in
                        # ``details``: the size framing is true only where the
                        # limit really did cut the arguments, and a call that
                        # arrived complete gets the text that says so. The marker
                        # is what a display surface reads to render the row in
                        # its own vocabulary instead of this prose (review F1,
                        # F2 -- see ``_limit_cut_arguments``).
                        placeholders: list[ToolResult] = []
                        for call, cut in zip(assistant.tool_calls, cut_calls, strict=True):
                            placeholders.append(
                                self._synthetic_result(
                                    call,
                                    (
                                        TRUNCATED_RESULT_TEXT
                                        if cut
                                        else LENGTH_ENDED_CALL_RESULT_TEXT
                                    ),
                                    details={
                                        OUTPUT_LIMIT_KEY: (
                                            OUTPUT_LIMIT_ARGUMENTS if cut else OUTPUT_LIMIT_TURN
                                        )
                                    },
                                )
                            )
                        await self._append_results(
                            context,
                            placeholders,
                            new_messages,
                            redact=config.redact_tool_result,
                        )
                    elif assistant.tool_calls:
                        wait_breaker_armed = (
                            config.remaining_wall_s_provider is not None
                            and config.autonomous_checkpoints
                            and no_progress.cumulative_fruitless_wait_s
                            >= WAIT_CIRCUIT_BREAKER_HARD_S
                        )
                        gui_wait_clamp_armed = (
                            config.remaining_wall_s_provider is not None
                            and config.autonomous_checkpoints
                            and (
                                runtime_advisories.cumulative_gui_wait_s
                                >= GUI_WAIT_CLAMP_HARD_THRESHOLD_S
                                or (
                                    runtime_advisories.cumulative_gui_wait_s
                                    >= GUI_WAIT_CLAMP_THRESHOLD_S
                                    and no_progress.visual_stagnation_streak >= 1
                                )
                            )
                        )
                        async for event in self._execute_tool_calls(
                            assistant.tool_calls,
                            context,
                            config,
                            signal,
                            tool_results,
                            injected_intents=injected_intents,
                            wait_circuit_breaker_active=wait_breaker_armed,
                            gui_wait_clamp_active=gui_wait_clamp_armed,
                            cumulative_gui_wait_s=runtime_advisories.cumulative_gui_wait_s,
                            soft_detached_pids=no_progress.soft_detached_jobs,
                            soft_detached_logs=no_progress.soft_detached_logs,
                            exited_soft_detached_pids=no_progress.exited_soft_detached_pids,
                        ):
                            yield event
                        await self._append_results(
                            context,
                            tool_results,
                            new_messages,
                            redact=config.redact_tool_result,
                            file_provenance=config.file_provenance,
                            evidence_signal=signal,
                            condition_evidence=True,
                        )
                    elif (
                        config.recover_wordless_stop
                        and stop_reason == "stop"
                        and not (assistant.text or "").strip()
                    ):
                        wordless_graceful = _graceful_cancel_requested(config)
                        # A WORDLESS STOP: a clean ``stop`` arrived with no
                        # text and no tool calls, and no arm above claimed it
                        # (not a ``length`` cut-off, not the nameless-call
                        # family's ``toolUse``). Recovered ONLY on runs whose
                        # host declares silence a failure here
                        # (``config.recover_wordless_stop`` -- the session's
                        # quiet-end rule inverted): a run whose words someone
                        # is waiting on must not end in silence, while every
                        # internal arrival -- delivery, catch-up, a non-notify
                        # wake -- may end quietly and keeps the old ending,
                        # paying no extra provider call. Where the bit is set,
                        # there is nothing to act on and nothing will
                        # be said, so without this arm the turn ends here and
                        # every surface reads a deliberate stop -- measured
                        # 2026-10-14 on the OSWorld arm 325633a (episode
                        # ``ep-ccea28e40a23``): one blank terminal message ended
                        # a 163-step episode as ``agent_stop``/``empty-message``
                        # with its partial work unclaimed. Distinct from the
                        # 2026-10-13 wordless ``error`` end, which is the
                        # interrupted-stream family and recovers on its own arm
                        # above: this turn was not interrupted either.
                        #
                        # The re-ask is the nameless recovery's shape: the loop
                        # states the one fact the model cannot see (its message
                        # arrived empty) and gives it ONE bounded chance to
                        # produce its next action or its answer. A requested
                        # stop outranks the re-ask (the nameless rule): falling
                        # through ends the turn as it did before this arm
                        # existed.
                        if turn_provider_empty and not wordless_graceful:
                            # The provider sent NOTHING (see
                            # ``MAX_EMPTY_PROVIDER_RETRIES``), which is not the
                            # model's silence: re-issue the same request, add
                            # no prompt, and do not spend the wordless re-ask.
                            # Either way the empty row leaves the history, for
                            # the re-ask's reasons: it is illegal on the
                            # Anthropic wire and would poison the next request.
                            if context.messages and context.messages[-1] is assistant:
                                context.messages.pop()
                            if new_messages and new_messages[-1] is assistant:
                                new_messages.pop()
                            if empty_provider_retries < MAX_EMPTY_PROVIDER_RETRIES:
                                empty_provider_retries += 1
                                # Raw English, like the nameless-call notice: a new
                                # catalogue key would stale every shipped locale's
                                # ``tui.notices`` (eligibility is hash-bound) until
                                # each is re-translated and independently audited.
                                yield NoticeEvent(
                                    text=EMPTY_PROVIDER_RETRY_NOTICE_TEXT, kind="warning"
                                )
                                # No TurnEndEvent, for the wordless re-ask's
                                # reason: nothing was shown for this turn.
                                has_more_tool_calls = True
                                continue
                            # The re-issued request came back empty too: STOP.
                            # Not the old re-prompt -- a provider that twice
                            # sent nothing is not helped by being asked why.
                            failed_spec = turn_model or self._current_model(config)
                            failing_model = f"{failed_spec.provider}/{failed_spec.model_id}"
                            yield AgentEndEvent(
                                messages=new_messages,
                                error=(
                                    f"Empty provider response: {failing_model} returned no "
                                    "content at all (no text, no tool calls, no reasoning) "
                                    f"on {empty_provider_retries + 1} consecutive attempts, "
                                    "the last at "
                                    f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}. "
                                    "The harness re-issued the request once and stopped; "
                                    "retry, or switch models."
                                ),
                                failing_model=failing_model,
                                generation=generation,
                            )
                            self._discard_pending_custom(pending)
                            return
                        if (
                            wordless_stop_recoveries < MAX_WORDLESS_STOP_RECOVERIES
                            and not wordless_graceful
                        ):
                            wordless_stop_recoveries += 1
                            # The empty turn must not reach the re-ask's wire
                            # history, for the empty-truncation retry's two
                            # reasons: an assistant message with no content
                            # blocks is illegal on the Anthropic wire, and
                            # replaying "I said nothing" teaches the re-ask to
                            # say nothing.
                            if context.messages and context.messages[-1] is assistant:
                                context.messages.pop()
                            if new_messages and new_messages[-1] is assistant:
                                new_messages.pop()
                            # Persisted for the same reason every recovery
                            # prompt is: a resumed session must be able to see
                            # why it was re-asked. Harness chrome -- see
                            # ``harness.rows.harness_chrome_prompts``.
                            recovery = Message.user(WORDLESS_STOP_RECOVERY_PROMPT)
                            context.messages.append(recovery)
                            new_messages.append(recovery)
                            yield _notice(_nt.empty_reply(), kind="warning")
                            # No TurnEndEvent, for the nameless recovery's
                            # reason: nothing was announced or shown for this
                            # turn, so there is no live row to settle.
                            has_more_tool_calls = True
                            continue

                    for result in tool_results:
                        if result.tool_name == "web_fetch" and result._source_photo is not None:
                            source, photo = result._source_photo
                            source_photos[source] = photo
                    public_turn_message = _scrub_history_arguments(assistant, None)
                    public_tool_results = tool_results
                    if context.one_turn_secret_leases:
                        public_turn_message = stored
                        public_tool_results = [
                            await self._public_one_turn_tool_result(result, context, config)
                            for result in tool_results
                        ]

                    # Asked HERE, at the boundary, precisely because the tools
                    # that just ran may have pushed a commit or opened a merge
                    # request. A supervisor's cancel stops the run without
                    # tearing one of those in half; the completed work stays in
                    # the transcript and the turn ends as aborted, exactly like
                    # a signalled stop would. The same protected reading is
                    # shared with the recovery decisions above
                    # (``_graceful_cancel_requested``) so the sites cannot drift.
                    graceful_cancel = _graceful_cancel_requested(config)
                    if (signal is not None and signal.aborted) or graceful_cancel:
                        # The abort landed while the batch was running. Its
                        # results are already appended above (every call paired,
                        # cancelled ones as synthetic ``aborted`` results), so
                        # the context is legal — but the loop must NOT feed them
                        # back for another model call. Continuing would spend a
                        # request, and the reply to it, on a turn the user
                        # stopped: the stop would read as "it kept going, and
                        # then answered".
                        yield TurnEndEvent(
                            message=public_turn_message,
                            tool_results=public_tool_results,
                        )
                        yield AgentEndEvent(
                            messages=new_messages, aborted=True, generation=generation
                        )
                        self._discard_pending_custom(pending)
                        return

                    yield TurnEndEvent(
                        message=public_turn_message,
                        tool_results=public_tool_results,
                    )
                    # Polled right after tool execution + result appending (and
                    # TurnEndEvent settlement) so a terminal host tool such as
                    # Critic v5's ``submit_verdict`` can end the turn cleanly
                    # with zero extra post-verdict LLM request.
                    if (
                        assistant.tool_calls
                        and stop_reason != "length"
                        and config.stop_when is not None
                    ):
                        should_stop = False
                        try:
                            should_stop = bool(config.stop_when())
                        except (
                            Exception
                        ):  # noqa: BLE001 — fail open so a broken predicate never breaks the loop
                            logger.warning(
                                "stop_when predicate raised; continuing loop", exc_info=True
                            )
                        if should_stop:
                            yield AgentEndEvent(
                                messages=new_messages,
                                aborted=False,
                                generation=generation,
                            )
                            self._discard_pending_custom(pending)
                            return
                    if assistant.tool_calls:
                        tool_steps += 1
                        work_calls += sum(map(is_executed_work, tool_results))
                        is_gui_step = _is_gui_tool_step(assistant.tool_calls, tool_results)
                        if is_gui_step:
                            gui_tool_steps += 1
                        if any(
                            _normalize_tool_name(call.name) in _VISUAL_OSCILLATION_RESET_TOOL_NAMES
                            for call in assistant.tool_calls
                        ):
                            consecutive_pure_gui_steps = 0
                        elif is_gui_step:
                            consecutive_pure_gui_steps += 1
                        mcp_schema_errors += sum(
                            1
                            for result in tool_results
                            if result.is_error and (result.details or {}).get("mcp_schema_error")
                        )
                        mutated_this_step = any(
                            _normalize_tool_name(call.name) in _FILE_MUTATION_TOOL_NAMES
                            and not result.is_error
                            for call, result in zip(assistant.tool_calls, tool_results)
                        )
                        if not mutated_this_step and config.has_persisted_deliverable is not None:
                            try:
                                now_has_deliverable = bool(config.has_persisted_deliverable())
                            except Exception:  # noqa: BLE001
                                now_has_deliverable = had_persisted_deliverable
                            if now_has_deliverable and not had_persisted_deliverable:
                                mutated_this_step = True
                            had_persisted_deliverable = now_has_deliverable
                        if mutated_this_step:
                            last_deliverable_mutation_monotonic = time.monotonic()
                            compute_steps_since_mutation = 0
                            had_persisted_deliverable = True
                        elif any(
                            _normalize_tool_name(call.name) in _COMPUTE_LOOP_TOOL_NAMES
                            for call in assistant.tool_calls
                        ):
                            compute_steps_since_mutation += 1
                    progress = no_progress.observe_batch(
                        assistant.tool_calls,
                        tool_results,
                        injected_intents,
                        check_unchanged=config.final_response_gate is not None
                        and not contract_advised,
                    )
                    context.gui_visually_stalled = no_progress.gui_visually_stalled
                    fingerprint = progress.error_fingerprint
                    repeated_error_batches = (
                        repeated_error_batches + 1
                        if fingerprint is not None and fingerprint == last_error_batch
                        else int(fingerprint is not None)
                    )
                    last_error_batch = fingerprint
                    # Missing required fields are known before execution: an unchanged
                    # retry cannot improve them. Give one explicit correction opportunity,
                    # not the six-call budget reserved for real execution failures.
                    missing_required = bool(tool_results) and all(
                        (result.details or {}).get("__missing_required_arguments")
                        for result in tool_results
                    )
                    error_limit = 2 if missing_required else REPEATED_TOOL_ERROR_LIMIT
                    if repeated_error_batches >= error_limit:
                        names = ", ".join(sorted({call.name for call in assistant.tool_calls}))
                        yield AgentEndEvent(
                            messages=new_messages,
                            error=(
                                f"No progress: {names} returned the same errors for "
                                f"{repeated_error_batches} unchanged tool batches. "
                                "Change the arguments or resolve the reported blocker "
                                "before retrying."
                            ),
                            generation=generation,
                        )
                        return
                    if missing_required or repeated_error_batches == REPEATED_TOOL_ERROR_WARNING:
                        # The stamp survives journaling and identifies future rows without
                        # relying on their prose; old unstamped rows need exact matching.
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        recovery = Message.user(
                            (
                                _chrome_prompts.MISSING_ARGUMENTS_RECOVERY_PROMPT
                                if missing_required
                                else _chrome_prompts.REPEATED_TOOL_ERRORS_RECOVERY_PROMPT
                            ),
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(recovery)
                        new_messages.append(recovery)
                        yield _notice(_nt.repeated_tool_errors(), kind="warning")

                    if progress.limit is not None:
                        period, repetitions = progress.limit
                        yield AgentEndEvent(
                            messages=new_messages,
                            error=(
                                "No progress: repeated tool action or short cycle "
                                f"(period {period}) produced unchanged arguments "
                                f"and results for {repetitions} repetitions. "
                                "The harness stopped this repetition; re-read the "
                                "current state and take a different approach."
                            ),
                            generation=generation,
                        )
                        return
                    if progress.warn and no_progress_recoveries < MAX_NO_PROGRESS_RECOVERIES:
                        no_progress_recoveries += 1
                        recovery = Message.user(NO_PROGRESS_RECOVERY_PROMPT)
                        context.messages.append(recovery)
                        new_messages.append(recovery)
                        yield MessageStartEvent(message=recovery)
                        yield MessageEndEvent(message=recovery)
                    elif (
                        progress.visual_stagnation_warn
                        and visual_stagnation_nudges < MAX_VISUAL_STAGNATION_NUDGES
                    ):
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        visual_stagnation_nudges += 1
                        stagnation_prompt = (
                            VISUAL_STAGNATION_PIVOT_PROMPT
                            if visual_stagnation_nudges == 1
                            else VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT
                        )
                        recovery = Message.user(
                            stagnation_prompt,
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(recovery)
                        new_messages.append(recovery)
                        yield MessageStartEvent(message=recovery)
                        yield MessageEndEvent(message=recovery)
                    elif (
                        progress.visual_oscillation_warn
                        and visual_oscillation_nudges < MAX_VISUAL_OSCILLATION_NUDGES
                    ):
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        visual_oscillation_nudges += 1
                        recovery = Message.user(
                            VISUAL_OSCILLATION_PIVOT_PROMPT,
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(recovery)
                        new_messages.append(recovery)
                        yield MessageStartEvent(message=recovery)
                        yield MessageEndEvent(message=recovery)
                    elif progress.sleep_poll_warn and sleep_poll_nudges < MAX_SLEEP_POLL_NUDGES:
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        sleep_poll_nudges += 1
                        recovery = Message.user(
                            SLEEP_POLL_PIVOT_PROMPT,
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(recovery)
                        new_messages.append(recovery)
                        yield MessageStartEvent(message=recovery)
                        yield MessageEndEvent(message=recovery)
                    elif (
                        progress.gui_single_action_batch_warn
                        and gui_batching_nudges < MAX_GUI_BATCHING_NUDGES
                    ):
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        gui_batching_nudges += 1
                        recovery = Message.user(
                            GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT,
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(recovery)
                        new_messages.append(recovery)
                        yield MessageStartEvent(message=recovery)
                        yield MessageEndEvent(message=recovery)
                    elif (
                        progress.sequential_probe_warn
                        and config.autonomous_checkpoints
                        and seq_probe_nudges < MAX_SEQUENTIAL_PROBE_NUDGES
                        and (tool_steps - last_seq_probe_nudge_step)
                        >= SEQUENTIAL_PROBE_COOLDOWN_STEPS
                    ):
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        seq_probe_nudges += 1
                        last_seq_probe_nudge_step = tool_steps
                        no_progress.consecutive_single_probe_turns = 0
                        recovery = Message.user(
                            SEQUENTIAL_PROBE_BATCH_NUDGE_PROMPT,
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(recovery)
                        new_messages.append(recovery)
                        yield MessageStartEvent(message=recovery)
                        yield MessageEndEvent(message=recovery)
                    if (
                        progress.wait_circuit_soft_warn
                        and config.remaining_wall_s_provider is not None
                        and config.autonomous_checkpoints
                    ):
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        wait_recovery = Message.user(
                            WAIT_CIRCUIT_BREAKER_SOFT_PROMPT,
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(wait_recovery)
                        new_messages.append(wait_recovery)
                        yield MessageStartEvent(message=wait_recovery)
                        yield MessageEndEvent(message=wait_recovery)

                    # Requesting silence nominates the ordinary end boundary;
                    # it does not bypass yield hooks/input or Session-owned
                    # continuation/obligation checks. Only the host may accept.
                    # A candidate nominates a clean host boundary, not silence.
                    # All outer work must settle; no child dictionary or output
                    # string can create this trusted dispatch-local receipt.
                    context.quiet_candidate = bool(
                        assistant.tool_calls
                        and assistant.tool_calls[-1].id in context.quiet_request_roots
                        and not context.quiet_request_failed
                        and len(tool_results) == len(assistant.tool_calls)
                        and all(
                            not result.is_error
                            and not (result.details or {}).get("cell_raised")
                            and not (result.details or {}).get(FAULT_KEY)
                            and not (result.details or {}).get(OUTPUT_LIMIT_KEY)
                            and not (result.details or {}).get("partial_result")
                            for result in tool_results
                        )
                    )
                    has_more_tool_calls = bool(assistant.tool_calls) and not context.quiet_candidate
                    if has_more_tool_calls and config.autonomous_checkpoints:
                        advisory_texts = runtime_advisories.collect_prompts(
                            calls=assistant.tool_calls,
                            results=tool_results,
                            tools=context.tools,
                            model=self._current_model(config),
                            gui_preserving_batch_hint=progress.gui_preserving_batch_hint,
                        )
                        if advisory_texts:
                            from local_operator.compaction.cutpoint import (
                                RENDERED_INJECTION_KEY,
                            )

                            for advisory_text in advisory_texts:
                                advisory_msg = Message.user(
                                    advisory_text,
                                    provider_payload={RENDERED_INJECTION_KEY: True},
                                )
                                context.messages.append(advisory_msg)
                                new_messages.append(advisory_msg)
                                yield MessageStartEvent(message=advisory_msg)
                                yield MessageEndEvent(message=advisory_msg)
                    if (
                        has_more_tool_calls
                        and mcp_schema_error_nudges < MAX_MCP_SCHEMA_ERROR_NUDGES
                        and mcp_schema_errors >= MCP_SCHEMA_ERROR_NUDGE_THRESHOLD
                        and mcp_schema_errors > last_mcp_schema_error_count_nudged
                        and (
                            mcp_schema_error_nudges == 0
                            or (tool_steps - last_mcp_schema_nudge_step)
                            >= MCP_SCHEMA_ERROR_NUDGE_COOLDOWN_STEPS
                        )
                        and _has_workspace_or_shell_tools(context.tools)
                    ):
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        mcp_schema_error_nudges += 1
                        last_mcp_schema_error_count_nudged = mcp_schema_errors
                        last_mcp_schema_nudge_step = tool_steps
                        schema_nudge = Message.user(
                            MCP_SCHEMA_ERROR_NUDGE_PROMPT,
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(schema_nudge)
                        new_messages.append(schema_nudge)
                        yield MessageStartEvent(message=schema_nudge)
                        yield MessageEndEvent(message=schema_nudge)
                    if (
                        has_more_tool_calls
                        and config.autonomous_checkpoints
                        and not gui_streak_nudge_fired
                        and consecutive_pure_gui_steps >= AUTONOMOUS_GUI_STREAK_NUDGE_STEPS
                        and no_progress.visual_stagnation_streak >= 2
                        and _has_workspace_or_shell_tools(context.tools)
                    ):
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        gui_streak_nudge_fired = True
                        streak_nudge = Message.user(
                            autonomous_gui_streak_nudge_prompt(consecutive_pure_gui_steps),
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(streak_nudge)
                        new_messages.append(streak_nudge)
                        yield MessageStartEvent(message=streak_nudge)
                        yield MessageEndEvent(message=streak_nudge)
                    if (
                        has_more_tool_calls
                        and config.autonomous_checkpoints
                        and not gui_early_checkpoint_fired
                        and tool_steps == AUTONOMOUS_GUI_EARLY_CHECKPOINT_STEP
                        and gui_tool_steps >= AUTONOMOUS_GUI_EARLY_MIN_STEPS
                        and no_progress.gui_visually_stalled
                        and _has_workspace_or_shell_tools(context.tools)
                    ):
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        gui_early_checkpoint_fired = True
                        early_checkpoint = Message.user(
                            autonomous_gui_early_checkpoint_prompt(
                                tool_steps, gui_steps=gui_tool_steps
                            ),
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(early_checkpoint)
                        new_messages.append(early_checkpoint)
                        yield MessageStartEvent(message=early_checkpoint)
                        yield MessageEndEvent(message=early_checkpoint)
                    if (
                        has_more_tool_calls
                        and config.autonomous_checkpoints
                        and tool_steps in AUTONOMOUS_CHECKPOINT_STEPS
                        and tool_steps not in checkpoint_steps_fired
                    ):
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        checkpoint_steps_fired.add(tool_steps)
                        checkpoint = Message.user(
                            autonomous_checkpoint_prompt(
                                tool_steps,
                                gui_steps=gui_tool_steps,
                                gui_visually_stalled=no_progress.gui_visually_stalled,
                            ),
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(checkpoint)
                        new_messages.append(checkpoint)
                        yield MessageStartEvent(message=checkpoint)
                        yield MessageEndEvent(message=checkpoint)
                    if (
                        has_more_tool_calls
                        and config.autonomous_checkpoints
                        and config.remaining_wall_s_provider is not None
                    ):
                        rem_f = _probe_remaining_wall_s()
                        if rem_f is not None:
                            has_deliverable = had_persisted_deliverable
                            if config.has_persisted_deliverable is not None:
                                try:
                                    has_deliverable = bool(config.has_persisted_deliverable())
                                except Exception:  # noqa: BLE001
                                    has_deliverable = had_persisted_deliverable
                            wall_emitted_this_step = False
                            if config.wall_budget_s is not None and config.wall_budget_s > 0:
                                elapsed_frac = 1.0 - (rem_f / float(config.wall_budget_s))
                                if (
                                    elapsed_frac >= 0.80
                                    and 80 not in wall_checkpoints_fired
                                    and not has_deliverable
                                    and _can_emit_wall_notice(
                                        rem_f,
                                        is_final_window=(rem_f <= WALL_ATOMIC_REPLACE_ADVISORY_S),
                                    )
                                ):
                                    from local_operator.compaction.cutpoint import (
                                        RENDERED_INJECTION_KEY,
                                    )

                                    wall_checkpoints_fired.add(80)
                                    wall_notices_emitted += 1
                                    last_wall_notice_rem_s = rem_f
                                    if rem_f <= WALL_BASELINE_FINAL_ADVISORY_S:
                                        final_300s_advisory_fired = True
                                    rem_min = max(1, int(round(rem_f / 60.0)))
                                    wall_text = (  # i18n: ignore model-facing prompt
                                        f"[Wall-time checkpoint (80% elapsed, ~{rem_min}m "
                                        "left): prioritize exporting/saving the complete "
                                        "requested deliverable to its final path and "
                                        "verifying it on disk NOW. Never `rm` or truncate "
                                        "an existing target deliverable in place — write or "
                                        "render to a temporary file and atomically `mv` it "
                                        "into place only after completion.]"
                                    )
                                    wall_msg = Message.user(
                                        wall_text,
                                        provider_payload={RENDERED_INJECTION_KEY: True},
                                    )
                                    context.messages.append(wall_msg)
                                    new_messages.append(wall_msg)
                                    yield MessageStartEvent(message=wall_msg)
                                    yield MessageEndEvent(message=wall_msg)
                                    wall_emitted_this_step = True
                            stale_compute_loop = compute_steps_since_mutation >= 4 and (
                                last_deliverable_mutation_monotonic is None
                                or (time.monotonic() - last_deliverable_mutation_monotonic)
                                >= WALL_BASELINE_FINAL_ADVISORY_S
                            )
                            if (
                                not wall_emitted_this_step
                                and not final_300s_advisory_fired
                                and 0.0 < rem_f <= WALL_BASELINE_FINAL_ADVISORY_S
                                and (
                                    not has_deliverable
                                    or stale_compute_loop
                                    or rem_f <= WALL_ATOMIC_REPLACE_ADVISORY_S
                                )
                                and _can_emit_wall_notice(
                                    rem_f,
                                    is_final_window=(rem_f <= WALL_ATOMIC_REPLACE_ADVISORY_S),
                                )
                            ):
                                from local_operator.compaction.cutpoint import (
                                    RENDERED_INJECTION_KEY,
                                )

                                final_300s_advisory_fired = True
                                wall_notices_emitted += 1
                                last_wall_notice_rem_s = rem_f
                                advisory_300s_text = (  # i18n: ignore model-facing prompt
                                    "[Wall-time advisory (<=5m left): persist and verify a "
                                    "complete baseline deliverable at the target output path "
                                    "NOW before any further optimization or exploration. "
                                    "Never `rm` or truncate an existing target deliverable in "
                                    "place — write or render to a temporary file and "
                                    "atomically `mv` it into place only after completion.]"
                                )
                                advisory_300s_msg = Message.user(
                                    advisory_300s_text,
                                    provider_payload={RENDERED_INJECTION_KEY: True},
                                )
                                context.messages.append(advisory_300s_msg)
                                new_messages.append(advisory_300s_msg)
                                yield MessageStartEvent(message=advisory_300s_msg)
                                yield MessageEndEvent(message=advisory_300s_msg)
                    if has_more_tool_calls and progress.unchanged:
                        from local_operator.compaction.cutpoint import (
                            RENDERED_INJECTION_KEY,
                        )

                        contract_advised = True
                        advisory = Message.user(
                            _chrome_prompts.UNCHANGED_BATCH_OBSERVATION,
                            provider_payload={RENDERED_INJECTION_KEY: True},
                        )
                        context.messages.append(advisory)
                        new_messages.append(advisory)
                    if has_more_tool_calls and config.consume_budget_wrapup_notice is not None:
                        wrapup_notice: str | None = None
                        try:
                            wrapup_notice = config.consume_budget_wrapup_notice()
                        except (
                            Exception
                        ):  # noqa: BLE001 — fail open so notice errors never break the loop
                            logger.warning(
                                "consume_budget_wrapup_notice raised; continuing loop",
                                exc_info=True,
                            )
                        if wrapup_notice:
                            from local_operator.compaction.cutpoint import (
                                RENDERED_INJECTION_KEY,
                            )

                            notice_msg = Message.user(
                                wrapup_notice,
                                provider_payload={RENDERED_INJECTION_KEY: True},
                            )
                            context.messages.append(notice_msg)
                            new_messages.append(notice_msg)
                            yield MessageStartEvent(message=notice_msg)
                            yield MessageEndEvent(message=notice_msg)
                    if has_more_tool_calls and config.on_turn_end is not None:
                        # The boundary hook fires only when the loop will
                        # CONTINUE — a terminal boundary is the post-turn
                        # pass's job (the host's own after-run gate), and
                        # firing there too would run every host hook twice
                        # for the price of one decision.
                        turn_end = config.on_turn_end
                        outcome = turn_end(list(context.messages))
                        if inspect.isawaitable(outcome):
                            outcome = await outcome
                        if isinstance(outcome, list):
                            # Mid-run context replacement (automatic mid-turn
                            # compaction). The replacement is authoritative
                            # for the context; the run accumulator keeps only
                            # what this run produced that SURVIVED it — ids
                            # the replacement dropped were summarized away and
                            # must never reach post-run persistence, where
                            # they would resurrect after the compaction entry
                            # that superseded them. Matching is by id because
                            # the renderer passes plain Messages through as
                            # the same objects but customs as fresh ones.
                            survivors = {
                                getattr(m, "id", None) for m in outcome if getattr(m, "id", None)
                            }
                            context.messages[:] = outcome
                            new_messages = [
                                m for m in new_messages if getattr(m, "id", None) in survivors
                            ]

                    pending = _filter_harness_wall_steers(
                        await self._collect_inflight_injections(config)
                    )

                # ---- outer loop tail: yield boundary ----------------------
                before_yield = config.on_before_yield
                yielded = None
                if before_yield is not None:
                    yielded = before_yield()
                    if inspect.isawaitable(yielded):
                        yielded = await yielded
                    if yielded == "cut":
                        yield AgentEndEvent(
                            messages=new_messages, aborted=True, generation=generation
                        )
                        return

                late = _filter_tagged_harness_wall_steers(
                    await self._collect_yield_injections(config)
                )
                if late:
                    # PER-PRODUCER BUDGETS, and the tag is what makes them
                    # possible: the collector hands back (source, message) pairs,
                    # and the source decides whose budget this re-entry charges.
                    # A COUNTER CANNOT RECOVER THIS AFTER THE FACT — once three
                    # producers' messages share one list, "which budget does this
                    # increment charge" is unanswerable, and charging all three
                    # to one budget IS the defect: a parent's hub note consumed a
                    # child's todo allowance, and a child with open todos was cut
                    # off after eight of them.
                    #
                    # A batch can MIX producers: two drains fire in the same
                    # yield. The charge must follow the producer whose budget
                    # actually bounds this re-entry, or the fix re-opens the
                    # defect it closes. Taking ``late[0][0]`` charged an
                    # aside+still-moving-follow-up batch to the 8-budget (the
                    # collector appends steering, then asides, then follow-ups),
                    # so a parent's hub note could STILL spend a child's todo
                    # allowance (review MAJOR-1, reproduced: a cut-off on the
                    # aside budget with todos still moving). A FOLLOW-UP in the
                    # batch WINS, because the follow-up producer is the one that
                    # keeps the run alive and is charged the larger budget; only
                    # a pipeline with no follow-up (steering and/or asides, both
                    # new instructions that are not self-limiting) charges the
                    # bounded steering/aside budget.
                    source = (
                        "follow-up" if any(tag == "follow-up" for tag, _ in late) else late[0][0]
                    )
                    budget = (
                        config.max_follow_up_continuations
                        if source == "follow-up"
                        else config.max_paused_turn_continuations
                    )
                    # Work since THIS producer's own last re-entry starts its
                    # count again. The mark is per producer, so it cannot be
                    # consumed by another producer re-entering first.
                    count, charged_at = reentries.get(source, (0, work_calls))
                    count = 1 if work_calls > charged_at else count + 1
                    if yielded == "waited":
                        # The run had gone idle, so nobody is keeping it spinning:
                        # this re-entry is free and every count starts again. An
                        # hour's wait for a queued command dropped the ninth
                        # message a person typed (PR #5654 round 4, M6).
                        reentries.clear()
                        count = 0
                    reentries[source] = (count, work_calls)
                    if count > budget:
                        # The continuation guard: a producer that never stops
                        # while the run gets nothing done must not re-enter
                        # forever. Named as an INVOLUNTARY CUT-OFF rather than
                        # the bare end it used to be, because a bare end reads
                        # as a completed answer on every surface.
                        logger.warning(
                            "continuation limit (%d) reached for %s with no work done; ending run",
                            budget,
                            source,
                        )
                        # COPY IS USER-FACING and must be TRUE: the old
                        # sentence named an internal budget and producer tag
                        # ("(8, aside)") a reader cannot act on, and claimed
                        # "work is still queued" when the code DISCARDS this
                        # batch (``_discard_pending_custom`` below, which fails
                        # an aside's question with "withdrawn unasked"). Say what
                        # happened and what it means, in words that do not
                        # depend on knowing the loop's vocabulary.
                        yield _notice(_nt.kept_going_stopped(), kind="warning")
                        # The pending batch is dropped (as today), and the end
                        # NAMES the cause: ``aborted=True`` is what the taxonomy
                        # reads as involuntary, and ``cut_off_cause`` is the token
                        # every surface already renders (``AgentEndEvent`` carries
                        # both). ``Session._classify_cut_off`` turns the pair into
                        # an error outcome whose cause is this token, so a stalled
                        # child is never mistaken for one that finished.
                        self._discard_pending_custom([m for _, m in late])
                        yield AgentEndEvent(
                            messages=new_messages,
                            aborted=True,
                            cut_off_cause=CONTINUATION_LIMIT_CAUSE,
                            generation=generation,
                        )
                        return
                    source_photos.clear()
                    pending = [m for _, m in late]
                    # A FOLLOW-UP the harness stamped is announced like the
                    # user rows the session drains itself (a prompt, a steer):
                    # one `MessageStartEvent`, no pair — an injected row is
                    # never painted or streamed, and the end event is the
                    # assistant's. The gate's continuations arrive this way, so
                    # without this the live transcript never learns the host's
                    # verification segment started.
                    for tag, drained in late:
                        if tag == "follow-up" and _announces_user_start(drained):
                            yield MessageStartEvent(message=drained)
                    has_more_tool_calls = True
                    continue
                if (
                    config.get_terminal_assistant_message is not None
                    and not (length_silent_cut_off or length_answer_cut_off)
                    and not (signal is not None and signal.aborted)
                ):
                    # Polled once late follow-ups/continuations have settled on a
                    # clean (non-aborted, non-output-limit) turn and BEFORE
                    # ``final_response_gate`` so a harness-emitted terminal update
                    # (e.g. from the Independent Finisher) enters context history,
                    # emits paired message lifecycle events, and is validated
                    # against any active output contract.
                    terminal_producer = config.get_terminal_assistant_message
                    terminal_message: AgentMessage | None = None
                    try:
                        produced = terminal_producer()
                        if inspect.isawaitable(produced):
                            produced = await produced
                        terminal_message = produced
                    except (
                        Exception
                    ):  # noqa: BLE001 — fail open so a broken producer never breaks the loop
                        logger.warning(
                            "get_terminal_assistant_message raised; ending turn normally",
                            exc_info=True,
                        )
                    if terminal_message is not None:
                        context.messages.append(terminal_message)
                        new_messages.append(terminal_message)
                        # A visible terminal assistant message supersedes any prior
                        # ``no_reply`` quiet marker so ``AgentEndEvent.quiet_requested``
                        # stays truthful.
                        context.quiet_candidate = False
                        yield MessageStartEvent(message=terminal_message)
                        yield MessageEndEvent(message=terminal_message)
                # The OUTPUT CONTRACT gate: the one seam where a turn ends
                # CLEANLY, so it is the only place a final response exists to
                # check. Every other exit (abort, stream error, continuation
                # limit, repeated-error limit) returned earlier, which is what
                # keeps an enforcement failure from ever masking a real one.
                #
                # A rejected response becomes ONE MORE MODEL STEP inside the
                # same turn: the retry is a visible, persisted user message
                # (the repeated-error recovery notice's shape below), not an
                # invisible injection, so exactly one AgentEndEvent still ends
                # the run and a resumed transcript explains the continuation.
                if config.final_response_gate is not None:
                    gate = config.final_response_gate
                    final_response_attempts += 1
                    # None means no assistant message at all ("" is a value:
                    # an empty answer is a failing answer, not a missing one).
                    text = _last_assistant_text(context.messages)
                    if text is None:
                        check = FinalResponseCheck(
                            ok=False, error="the turn produced no assistant message"
                        )
                    elif photo_check is not None and photo_check[0] == text:
                        check = photo_check[1]
                    else:
                        check = gate.check(text)
                    yield OutputValidationEvent(
                        format=gate.label,
                        attempt=final_response_attempts,
                        max_attempts=gate.max_attempts,
                        ok=check.ok,
                        exhausted=(not check.ok and final_response_attempts >= gate.max_attempts),
                        error="" if check.ok else check.error,
                        payload_text=check.payload_text if check.ok else "",
                    )
                    if not check.ok:
                        if final_response_attempts < gate.max_attempts:
                            retry = gate.retry_message(
                                attempt=final_response_attempts + 1, error=check.error
                            )
                            context.messages.append(retry)
                            new_messages.append(retry)
                            has_more_tool_calls = True
                            continue
                        yield AgentEndEvent(
                            messages=new_messages,
                            error=gate.exhausted_error(
                                attempts=final_response_attempts, error=check.error
                            ),
                            generation=generation,
                        )
                        return
                break

            # THE LAST MODEL CALL'S SHAPE, carried rather than re-derived: a run
            # whose final call was a silent length cut-off with its recovery
            # budget spent ends INVOLUNTARY and NAMED. Every other end keeps the
            # bare shape (``aborted=False``, no cause) that reads as a deliberate
            # completion. This is the same one-writer-per-fact split the
            # continuation guard uses: the loop stamps the token and the
            # involuntariness, the classifier renders the sentence
            # (``Session._classify_cut_off``, ``tests/unit/session/test_cut_off_turns.py``).
            yield AgentEndEvent(
                messages=new_messages,
                aborted=length_silent_cut_off or length_answer_cut_off,
                cut_off_cause=(
                    OUTPUT_LIMIT_CAUSE if (length_silent_cut_off or length_answer_cut_off) else ""
                ),
                generation=generation,
                quiet_requested=context.quiet_candidate,
            )
        finally:
            context.quiet_request_roots.clear()
            context.quiet_candidate = False
            context.memory_write_refused = False
            self._clear_one_turn_secrets(context)
            self._unwire_deadline(deadline_task)
            # The fault-only recovery window dies with the run for the same
            # reason: a timer that outlives it could abort a LATER prompt on
            # the same session (the signal is run-local, but the task should
            # still not be left to sleep).
            self._unwire_deadline(interrupted_recovery_timer)
            if signal is not None:
                # Drop any any_of() watcher tasks (e.g. the deadline combo) so
                # they do not outlive the run.
                signal.cancel()

    # ------------------------------------------------------------------
    # Model streaming
    # ------------------------------------------------------------------

    @staticmethod
    def _current_model(config: LoopConfig) -> "ModelSpec":
        """The spec to call RIGHT NOW, re-read at every provider call."""
        # ``config.model`` is bound once when the host builds the config, so on
        # its own it pins a whole run — model, tools, model, tools — to whichever
        # model the run started on. A user switching model mid-turn is switching
        # precisely because the running model is doing badly, and their switch
        # used to reach nothing until the turn ended. ``get_model`` is the host's
        # answer to "which model now", asked once per call.
        #
        # Falls back to the snapshot when the host supplies no resolver (every
        # embedder and test double that builds a ``LoopConfig`` by hand), which
        # is what keeps this backwards compatible.
        #
        # A resolver that RAISES falls back too, rather than killing the run. The
        # host is reading its own state, so a failure here is a host bug, and the
        # useful behaviour is to keep the turn alive on the model it already had
        # instead of losing the work in flight to a bad accessor.
        resolver = config.get_model
        if resolver is None:
            return config.model
        try:
            live = resolver()
        except Exception:  # host accessor bug — never fatal to a running turn
            logger.exception("get_model resolver failed; using the run's model")
            return config.model
        # A resolver returning None is the declared "host has nothing better to
        # say" case (see the field), handled the same as having no resolver.
        return live if live is not None else config.model

    @staticmethod
    async def _current_system_blocks(
        context: LoopContext, config: LoopConfig, model: "ModelSpec"
    ) -> list[str]:
        """Resolve session-scoped prompt blocks immediately before one call."""
        # ``context.system_blocks`` remains the compatible snapshot for hosts that
        # do not expose a live provider. Resolver failures are host bugs, but losing
        # a running turn over a status-tail refresh would be worse than sending the
        # last valid snapshot, so this mirrors :meth:`_current_model`'s fallback.
        resolver = config.get_system_blocks
        if resolver is None:
            return list(context.system_blocks)
        try:
            live = resolver(model)
            if inspect.isawaitable(live):
                live = await live
        except OSError:
            # A durable host-state publication failed. Sending the old prompt
            # could ignore a newly tightened constraint; this call must stop
            # before reaching the provider instead of silently using stale
            # authority. Generic accessor bugs retain the legacy fallback only
            # when a non-empty prior snapshot exists (never dispatch ``[]`` on
            # turn 1).
            raise
        except Exception:  # host accessor bug — never fatal when a snapshot exists
            if not context.system_blocks:
                raise
            logger.exception("get_system_blocks resolver failed; using the run's snapshot")
            return list(context.system_blocks)
        return list(live) if live is not None else list(context.system_blocks)

    @classmethod
    async def _resolve_turn_system_blocks(
        cls,
        context: LoopContext,
        config: LoopConfig,
        model: "ModelSpec",
    ) -> tuple[list[str], Exception | None]:
        """Resolve system blocks ahead of ``_model_turn``'s stream ``try:`` block."""
        # Fatal standing-instruction prefix ``OSError``s (tagged
        # ``_fatal_prefix_error``) and turn-1 empty-snapshot resolver failures
        # propagate straight out of ``_model_turn`` so the loop never appends a
        # synthetic error ``AssistantMessage`` or emits a misleading incident.
        # Non-fatal dynamic state-delta ``OSError``s (e.g. ``session_state``
        # append failure) are returned to be raised inside ``try:``, keeping the
        # provider-stopped error-event contract without adding branches to
        # ``_model_turn`` or ``run()``.
        try:
            return await cls._current_system_blocks(context, config, model), None
        except OSError as exc:
            if getattr(exc, "_fatal_prefix_error", False):
                raise
            return [], exc

    @classmethod
    def _resolve_turn_model(
        cls,
        config: LoopConfig,
        recovery: "_InterruptedRecovery | None",
    ) -> tuple["ModelSpec", bool]:
        """Resolve the per-call model and apply any valid same-route recovery pin."""
        model = cls._current_model(config)
        same_route_retry = False
        if recovery is not None and (
            model.provider == recovery.requested.provider
            and model.model_id == recovery.requested.model_id
        ):
            attempted = recovery.attempted
            assert attempted is not None
            model = attempted
            same_route_retry = True
        return model, same_route_retry

    @staticmethod
    def _check_pre_dispatch_state(signal: AbortSignal | None, prep_error: Exception | None) -> None:
        """Surface non-fatal prep errors or pre-dispatch aborts inside ``try:``."""
        if prep_error is not None:
            raise prep_error
        if signal is not None and signal.aborted:
            raise _PreDispatchAborted("aborted before dispatch")

    # (``_abortable_stream`` is a module-level helper; see below the class.)

    @staticmethod
    def _host_system_blocks_frozen(config: LoopConfig) -> bool:
        """Whether the host reports its resolved system blocks as epoch-frozen."""
        reader = config.get_system_blocks_frozen
        if reader is None:
            return False
        return bool(reader())

    @staticmethod
    def _host_system_stable_head_blocks(config: LoopConfig) -> int:
        """Leading session-agnostic system blocks the host reports (0 = none)."""
        reader = config.get_system_stable_head_blocks
        if reader is None:
            return 0
        return max(0, int(reader()))

    @classmethod
    def _host_system_cache_layout(cls, config: LoopConfig) -> _SystemCacheLayout:
        """The ``ChatRequest`` system marker-placement fields, read per call."""
        # One splat at the request site rather than one kwarg per field: the
        # request builder already sits at pyright's flow-analysis complexity
        # limit, and each extra call expression there tipped it over.
        return {
            "system_blocks_frozen": cls._host_system_blocks_frozen(config),
            "system_stable_head_blocks": cls._host_system_stable_head_blocks(config),
        }

    @classmethod
    def _inline_ui_request_layout(
        cls, config: LoopConfig, model: "ModelSpec"
    ) -> _InlineUiRequestLayout:
        """The ``ChatRequest`` inline-UI fields, both read per call."""
        return {
            "inline_ui_hint": _inline_ui_hint_for(config, model),
            "native_replay_floor": _native_replay_floor_for(config),
        }

    @staticmethod
    def _host_context_tokens_hint(config: LoopConfig) -> int | None:
        """The host's cross-turn context-size seed, or ``None`` when it has"""
        # none — a zero is treated as "nothing reported" because a provider
        # never reports an empty context, so 0 here can only be an unset
        # default, not a deliberate suppression (that is ``ChatRequest``'s
        # explicit ``0``, which only the session's own direct calls set).
        reader = config.get_context_tokens_hint
        if reader is None:
            return None
        hint = reader()
        return int(hint) if hint else None

    @staticmethod
    def _one_turn_request_template(request: ChatRequest) -> tuple[Any, ...]:
        """Capture the safe request identity used to recognize an exact retry."""
        # This runs BEFORE arming, so neither equality nor serialization can touch
        # the raw value. Only wall-clock preparation and the observational retry
        # marker are excluded; every provider-affecting field still participates.
        return request._one_turn_safe_template()

    def _release_one_turn_secret(self, context: LoopContext, call_id: str) -> None:
        lease = context.one_turn_secret_leases.pop(call_id, None)
        if lease is None or lease.redaction_token is None:
            return
        try:
            tool_context = context.tool_context
            if tool_context is None:
                raise OneTurnSecretScopeError("redaction owner is unavailable")
            release = getattr(tool_context.variables, "release_scoped_redaction")
            release(lease.redaction_token)
        except Exception as exc:
            # Tokens and exception args are deliberately absent from logs. The
            # concrete VariableStore release is non-raising; a foreign sink that
            # fails here is never allowed to publish the lease or its value.
            logger.warning("one-turn secret redaction release failed: %s", type(exc).__name__)
        lease.redaction_token = None

    def _clear_one_turn_secrets(self, context: LoopContext) -> None:
        """Unconditionally end every lease and raw carrier owned by this run."""
        for call_id in list(context.one_turn_secret_leases):
            self._release_one_turn_secret(context, call_id)
        if context.one_turn_secret_run_active:
            context.original_call_args.clear()
            context.one_turn_secret_run_active = False

    def _arm_one_turn_secrets(self, context: LoopContext, request: ChatRequest) -> ChatRequest:
        """Arm only pending or byte-equivalent safe requests; expire all others."""
        if not context.one_turn_secret_leases:
            return request
        acquired: list[str] = []
        try:
            template = self._one_turn_request_template(request)
            tool_context = context.tool_context
            if tool_context is None:
                raise OneTurnSecretScopeError("scoped redaction is unavailable")
            variables = tool_context.variables
            if variables is None:
                raise OneTurnSecretScopeError("scoped redaction is unavailable")
            acquire = getattr(variables, "acquire_scoped_redaction")
            release = getattr(variables, "release_scoped_redaction")
            if not callable(acquire) or not callable(release):
                raise OneTurnSecretScopeError("scoped redaction is unavailable")

            values: dict[str, SecretStr] = {}
            for call_id in list(context.one_turn_secret_leases):
                lease = context.one_turn_secret_leases.get(call_id)
                if lease is None:
                    continue
                if lease.template is not None and lease.template != template:
                    # Steering, compaction, another tool step, or any other
                    # semantic change ends the old authorization. Its receipt is
                    # already the durable history row; a newer lease is independent.
                    self._release_one_turn_secret(context, call_id)
                    continue
                matches = [
                    message
                    for message in request.messages
                    if message.role == "tool" and message.tool_call_id == call_id
                ]
                if len(matches) != 1:
                    raise OneTurnSecretScopeError("secret tool row is missing or ambiguous")
                if lease.redaction_token is None:
                    token = acquire(lease.value.get_secret_value())
                    if not isinstance(token, str) or not token:
                        raise OneTurnSecretScopeError("scoped redaction returned no token")
                    lease.redaction_token = token
                    acquired.append(call_id)
                lease.template = template
                values[call_id] = lease.value
            if values:
                request.arm_one_turn_secrets(values, redact=variables.redact)
            return request
        except Exception as exc:
            # Roll back only tokens acquired by THIS attempt. Previously live
            # owners and parallel leases retain their independent registrations.
            for call_id in acquired:
                lease = context.one_turn_secret_leases.get(call_id)
                if lease is None or lease.redaction_token is None:
                    continue
                try:
                    tool_context = context.tool_context
                    variables = tool_context.variables if tool_context is not None else None
                    if variables is None:
                        continue
                    variables.release_scoped_redaction(lease.redaction_token)
                except Exception:
                    pass
                lease.redaction_token = None
            logger.warning("one-turn secret request arming refused: %s", type(exc).__name__)
            raise OneTurnSecretScopeError(
                "One-turn secret request could not be armed safely."
            ) from None

    def _finalize_one_turn_secret_assistant(
        self,
        assistant: Message,
        error: str | None,
        config: LoopConfig,
        secrets: Sequence[SecretStr],
    ) -> tuple[Message, Message, str | None, bool]:
        """Publish one scrubbed final copy while preserving executable arguments."""
        # This synchronous core is shared by success, provider failure, generator
        # close, and hard cancellation. In particular, cancellation cannot skip an
        # awaited scrub and leave the MessageStart placeholder holding raw text.
        # The returned executor keeps original tool arguments; its content and the
        # public/history copy are both scrubbed because the outer run derives its
        # retained assistant from that executor.
        try:
            redact = config.redact_tool_result
            if redact is None:
                raise OneTurnSecretScopeError("assistant redaction is unavailable")
            argument_scrub = config.redact_tool_arguments or redact
            needles = [secret.get_secret_value() for secret in secrets]
            if not needles or any(not needle for needle in needles):
                raise OneTurnSecretScopeError("secret finalization has no live value")
            content: list[Content] = []
            for call in assistant.tool_calls:
                if any(
                    one_turn_secret_value_is_present(secrets, text, argument_scrub)
                    for text in (call.id, call.name)
                ):
                    raise OneTurnSecretScopeError("unsafe assistant tool identity")
            for block in assistant.content:
                if (
                    not isinstance(block, TextContent)
                    or getattr(block, "annotations", None) is not None
                ):
                    raise OneTurnSecretScopeError("unsupported secret-active content")
                content.append(TextContent(text=redact(block.text)))

            # Provider-native payloads are an unknown second carrier. Dropping
            # them is mandatory even when the explicit text/argument scrub passes.
            carrier = assistant.model_copy(update={"content": content, "provider_payload": None})
            public = _scrub_history_arguments(carrier, redact, config.redact_tool_arguments)
            public.provider_payload = None
            scrubbed_error = redact(error) if error else error

            # EVERY published carrier goes through the ONE coverage primitive,
            # not a raw-substring test: with a disconnected or no-op sink the
            # established scrub leaves a JSON/URL-escaped echo unchanged, and a
            # substring test would then accept it into history, events and the
            # next request (review S-10).
            for block in public.content:
                if not isinstance(block, TextContent):
                    raise OneTurnSecretScopeError("unscrubbable public content")
                if one_turn_secret_value_is_present(secrets, block.text, redact):
                    raise OneTurnSecretScopeError("assistant text scrub incomplete")
            for call in public.tool_calls:
                # Tool identity is the pairing key and the dispatch name. A
                # secret here cannot be masked into a different valid identity:
                # refuse the whole turn before execution or publication.
                if any(
                    one_turn_secret_value_is_present(secrets, text, redact)
                    for text in (call.id, call.name)
                ):
                    raise OneTurnSecretScopeError("unsafe assistant tool identity")
                _, arguments_changed = _scrub_argument_value(call.arguments, argument_scrub)
                raw_changed = (
                    call.raw_arguments is not None
                    and _scrub_raw_arguments(call.raw_arguments, argument_scrub)
                    != call.raw_arguments
                )
                if (
                    # Walk the LEAVES: dumping the container double-escapes an
                    # embedded JSON string and hides its own spelling (S-12).
                    one_turn_container_has_secret(secrets, call.arguments, argument_scrub)
                    or (
                        call.raw_arguments is not None
                        and one_turn_container_has_secret(
                            secrets, call.raw_arguments, argument_scrub
                        )
                    )
                    or arguments_changed
                    or raw_changed
                ):
                    raise OneTurnSecretScopeError("assistant argument scrub incomplete")
            if scrubbed_error and one_turn_secret_value_is_present(secrets, scrubbed_error, redact):
                raise OneTurnSecretScopeError("provider error scrub incomplete")

            executing = assistant.model_copy(
                update={"content": public.content, "provider_payload": None}
            )
            # Mutate the placeholder shared with MessageStart subscribers only
            # AFTER every check passes. They never observe the raw final state.
            assistant.content = public.content
            assistant.tool_calls = public.tool_calls
            assistant.provider_payload = None
            return executing, assistant, scrubbed_error, False
        except Exception:
            # Exception args and traceback locals can contain the raw request or
            # provider echo, so this boundary logs only a fixed diagnostic.
            logger.warning("one-turn secret assistant finalization refused safely")
            # Fail closed with no text, arguments, native payload, or producer
            # exception detail. Returning this same safe object for both callers
            # guarantees the outer run cannot execute an unpaired raw call.
            assistant.content = []
            assistant.tool_calls = []
            assistant.provider_payload = None
            assistant.stop_reason = "error"
            return assistant, assistant, _ONE_TURN_SECRET_SCRUB_ERROR, True

    async def _build_turn_request(
        self,
        context: LoopContext,
        config: LoopConfig,
        model: "ModelSpec",
        system_blocks: list[str],
        *,
        effort_ceiling: str | None,
        context_tokens_hint: int | None,
        echo_fill_route: tuple[str, str] | None,
        preparing_at: float,
        same_route_retry: bool,
    ) -> tuple["ModelSpec", ChatRequest]:
        """Shape context messages, apply turn-level model clamps, and build the ChatRequest."""
        # Resolving the prompt can publish a durable host-state update
        # (new goal, credentials, knowledge) into the append-only history.
        # Snapshot AFTER that boundary so the request that prompted the
        # update sees it immediately, while the historical prefix stays
        # byte-stable. Copying before resolution delayed authority by one
        # model call and could send a newly obsolete instruction instead.
        shaped = list(context.messages)
        if config.transform_context is not None:
            outcome = config.transform_context(shaped)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            shaped = list(outcome)
        converted = config.convert_to_llm(shaped)
        if inspect.isawaitable(converted):
            converted = await converted
        # Bound what one turn RE-SENDS, here rather than in the renderer, for
        # two reasons that are both correctness rather than taste. The
        # renderer hands out the transcript's own Message objects, so
        # eliding there would edit the durable record (see
        # ``harness/replay_bound.py``); and this is the main site that builds
        # the conversation request for every channel — TUI, desktop, exec,
        # mobile, SSE — so a bound placed here cannot be forgotten by a new
        # front end. It is NOT the only such site, and the comment used to
        # claim it was: a session's aside and its compaction advisor build
        # their own ``ChatRequest`` from ``Session._read_only_prompt``, which
        # applies the same bound for the same reason (see the note there —
        # those two requests must stay byte-identical to this one so they
        # read its provider cache). It deliberately does not touch
        # compaction's own render
        # or the token estimators, which must keep seeing the transcript as
        # it is: the bound is a property of the request, not of the session.
        converted = normalise_replay_tool_names(bound_replay_payloads(converted), context.tools)
        if effort_ceiling is not None:
            # A retreat is in force -- an empty-truncation step-down, or the
            # reasoning-echo recovery's switch to thinking off. The host's
            # resolver returns ITS model, so clamp the RESOLVED spec or the
            # retry goes back out at the rung that just produced silence (or
            # with thinking on, for a request the provider just refused for
            # exactly that). This belongs here rather than in the resolver
            # because the ceiling is loop state, and ``effort_ceiling`` on the
            # request only covers hosts that re-impose an override downstream.
            ladder = model.reasoning_efforts
            current = model.reasoning_effort
            if (
                current is not None
                and effort_ceiling in ladder
                and current in ladder
                and ladder.index(current) > ladder.index(effort_ceiling)
            ):
                model = model.model_copy(update={"reasoning_effort": effort_ceiling})
        if echo_fill_route is not None and (model.provider, model.model_id) == echo_fill_route:
            # The same resolved-spec problem, for the other half of the
            # refusal. Nothing else is touched: same route, same effort,
            # same tools — the ONLY delta is that every blank assistant
            # turn now carries its reasoning echo, which is the field the
            # provider said was missing.
            model = model.model_copy(update={"requires_reasoning_echo": True})
        # ``max_tokens`` is deliberately NOT set here. The generation bound
        # is part of the request contract (``harness/types.py``,
        # ``DEFAULT_TURN_OUTPUT_TOKENS``) and every request is filled from
        # that one policy as it is built, so a host cannot go out with a bound
        # that no call site remembered to impose. The number this replaces was
        # not an absent ask but the opposite one: a request that named nothing
        # carried the model's ADVERTISED capability verbatim, which on a 1M
        # aggregate model is 943,718 and is what let a single decision run to
        # 97,189 output tokens (95,098 of them reasoning). A host that wants a
        # different bound names ``max_tokens`` explicitly.
        # The array to advertise: a host that publishes tools supplies
        # ``get_tools`` and owns how often the array may move (see
        # ``LoopConfig.get_tools`` — one publish per turn on the session
        # host, because the array sits ahead of the conversation in the
        # cache prefix). Resolution is untouched: ``_plan_call`` still reads
        # the LIVE ``context.tools``, so a tool that arrived after this
        # array was published is executable even though it is not yet
        # advertised.
        request = ChatRequest(
            model=model,
            system_blocks=system_blocks,
            **self._host_system_cache_layout(config),
            messages=list(converted),
            tools=(
                list(config.get_tools()) if config.get_tools is not None else list(context.tools)
            ),
            effort_ceiling=effort_ceiling,
            context_tokens_hint=context_tokens_hint,
            preparation_ms=(time.monotonic() - preparing_at) * 1000,
            same_route_retry=same_route_retry,
            **self._inline_ui_request_layout(config, model),
        )
        request = self._arm_one_turn_secrets(context, request)
        return model, request

    async def _model_turn(
        self,
        context: LoopContext,
        config: LoopConfig,
        signal: AbortSignal | None,
        effort_ceiling: str | None = None,
        context_tokens_hint: int | None = None,
        echo_fill_route: tuple[str, str] | None = None,
        recovery: "_InterruptedRecovery | None" = None,
        source_photos: dict[str, AttachmentContent] | None = None,
    ) -> AsyncIterator[AgentEvent | _ModelTurnResult]:
        """One provider call: build the request, stream it, assemble the"""
        # assistant message, emitting message_start/update/end events.
        #
        # The model is resolved HERE, per call, not once per run — see
        # :meth:`_current_model`. ``context_tokens_hint`` is stamped onto the
        # request by THIS loop, which owns the conversation the call belongs
        # to — never remembered on the shared stream fn, where a subagent's
        # registration would overwrite the parent's (review F8).
        #
        # ``echo_fill_route`` is the run's standing decision that this route's
        # requests must carry the reasoning echo, taken after a provider REFUSED
        # one for missing it. It is applied to the RESOLVED spec for the same
        # reason ``effort_ceiling`` is: the host's resolver returns its own
        # model, so a capability set only on the run's snapshot would reach one
        # request and be undone on the next.
        assistant = Message(role="assistant")
        text_parts: list[str] = []
        tool_states: dict[int, dict[str, Any]] = {}
        usage: Usage | None = None
        _stream_cache_diag = _StreamCacheDiag()
        provider_payload: dict[str, Any] | None = None
        stop_reason = "stop"
        error: str | None = None
        #: Set by the refusal arm when the refusing budget declared the refusal
        #: the end of its own bounded check (``ScopedRequestBudget.graceful_stop``).
        graceful_budget_stop = False
        # Set only by the except arm below, from the exception's own flag: the
        # harness cannot import ``providers`` to classify this itself.
        connectivity_loss = False
        # The first trip of the degeneration guard on this call, if any; see
        # where the stream is opened below.
        degenerate: DegenerationTrip | None = None
        cut_receipt: ConsumerCut | None = None
        # The spec the request below is BUILT with, captured before the stream
        # starts. Declared here rather than read after the ``try`` for two
        # reasons: the resolved ``model`` is assigned inside it, so a reader
        # after the block cannot be sure it exists; and a failover that serves
        # the call reports ITSELF through ``StreamModelEvent``, which is not the
        # spec we built the request from. The run loop's echo fill acts on what
        # we SENT.
        request_model: "ModelSpec | None" = None
        #: The bare-error finish marker carried off ``StreamEndEvent``; see
        #: the event field for why it is an eligibility, not a cause.
        retryable_interruption = False
        attempted_selector: "ModelSpec | None" = None
        #: WHICH model produced ``error``, and what it failed over from, when
        #: the provider layer knows. The failover controller stamps this on the
        #: ``ProviderError`` it raises (see ``ProviderError.provenance``); the
        #: loop only carries it. Both empty means "not known here" — a
        #: synthesised error, or a build whose driver does not stamp — and
        #: every consumer then falls back to its previous behaviour rather
        #: than guessing the session's model.
        failure_selector = ""
        failure_failover_from = ""
        failure_evidence: ProviderFailure | None = None
        # Provider/prompt setup can fail before the request exists. Cancellation
        # and finalization must retain their historical behavior in that case.
        request: ChatRequest | None = None
        secret_active = False
        steer_cut = AbortSignal()
        reflex_cut = config.reflex_preempt

        yield TurnStartEvent()
        if (
            reflex_cut is not None
            and reflex_cut.aborted
            and not (signal is not None and signal.aborted)
        ):
            # Lane 1 already short-circuited before System 2 even built its request:
            # skip placeholder MessageStart/End and provider dispatch completely.
            yield _ModelTurnResult(
                message=assistant,
                photo_check=None,
                stop_reason="reflex_resolved",
                error=None,
                connectivity_loss=False,
                retryable_interruption=False,
                attempted_selector=None,
                model=None,
                nameless_call_drops=0,
                failure_selector="",
                failure_failover_from="",
                failure_evidence=None,
                degenerate=None,
            )
            return
        # When parallel System-1 reflex pre-output short-circuit is active,
        # defer the placeholder MessageStartEvent until S2 actually emits
        # visible text, reasoning, or tool-call output so a pre-output
        # reflex_resolved cut never publishes a phantom empty S2 message pair.
        defer_message_start = reflex_cut is not None
        message_start_emitted = False
        if not defer_message_start:
            yield MessageStartEvent(message=assistant)
            message_start_emitted = True

        # Resolve every live session setting at the LAST safe point after
        # step-start handlers have run, BEFORE ``try:`` so fatal standing-prefix
        # ``OSError``s and turn-1 empty-snapshot resolver failures propagate
        # cleanly without appending a synthetic error AssistantMessage or
        # leaking an incident, while non-fatal ``session_state`` ``OSError``s
        # are routed into ``try:`` via ``prep_error``.
        preparing_at = time.monotonic()
        model, same_route_retry = self._resolve_turn_model(config, recovery)
        system_blocks, prep_error = await self._resolve_turn_system_blocks(context, config, model)

        _guard_model_builder: Any = None
        _guard_model_span: Any = None
        try:
            self._check_pre_dispatch_state(signal, prep_error)
            model, request = await self._build_turn_request(
                context,
                config,
                model,
                system_blocks,
                effort_ceiling=effort_ceiling,
                context_tokens_hint=context_tokens_hint,
                echo_fill_route=echo_fill_route,
                preparing_at=preparing_at,
                same_route_retry=same_route_retry,
            )
            request_model = model
            secret_active = request.has_one_turn_secrets
            # THE DEGENERATION GUARD (``harness.degeneration``): one detector on
            # the REASONING channel, and a cut signal of this call's own. It
            # stops a stream whose reasoning has become one short passage
            # repeated verbatim BEFORE the provider bills the rest of the output
            # budget, which is the only point at which stopping it saves
            # anything. Visible text is deliberately NOT watched: legitimate
            # answers (identical-row tables, zero-byte base64, repeated log
            # lines) are exactly periodic too, and cutting one throws away an
            # answer the user asked for -- see the module docstring. The cut
            # ends the stream through the same pump cancellation an abort uses,
            # but never touches ``signal`` -- see ``_abortable_stream``.
            degeneration_cut = AbortSignal()
            reasoning_guard = StreamDegenerationGuard("reasoning")
            if config.register_stream_preempt is not None:
                config.register_stream_preempt(steer_cut)
            # Armed BEFORE dispatch so the stream fn's decorated copy of this
            # request shares it: the usage recorder reads it to book the cut
            # call's spend as an ESTIMATE rather than as unknown (review m3; see
            # ``ChatRequest._consumer_cut``).
            cut_receipt = request.arm_consumer_cut()
            _guard_model_builder = None
            _guard_model_span = None
            if "local_operator.guard.work_runtime" in sys.modules:
                from local_operator.guard import _trace_recorder as _guard_tr
                from local_operator.guard import work_runtime as _guard_rt

                _guard_model_builder = _guard_rt.current_active_trace()
                _guard_model_span = (
                    _guard_model_builder.start_span(_guard_tr._SpanKind.MODEL_CALL)
                    if _guard_model_builder is not None
                    else None
                )
            provider_stream = config.stream_fn(request, signal)
            stream = _abortable_stream(
                provider_stream, signal, degeneration_cut, steer_cut, reflex_cut
            )
            from local_operator.providers.failover import _one_turn_scrub_stream_event

            prose = _StreamProse(assistant, text_parts, secret_active=secret_active)
            async for event in stream:
                if secret_active:
                    # Failover already applies this boundary. Reapplying it here
                    # is idempotent and covers custom/direct streams and test
                    # hosts, so provider metadata cannot bypass this seam.
                    event = _one_turn_scrub_stream_event(request, event)
                if update := prose.feed(event):
                    if not message_start_emitted:
                        message_start_emitted = True
                        yield MessageStartEvent(message=assistant)
                    yield update
                if isinstance(event, StreamModelEvent):
                    model = event.model
                    yield ModelChangeEvent(
                        provider=model.provider,
                        model_id=model.model_id,
                        effort=model.reasoning_effort,
                        context_window=model.context_window,
                        default_context_window=model.default_context_window,
                        max_context_window=model.max_context_window,
                        context_metadata=True,
                        context_metadata_resolved=model.context_metadata_resolved,
                    )
                elif isinstance(event, StreamAttemptReceipt):
                    # Set before output without telling supervisors that this
                    # private wire fact is provider acceptance. In particular a
                    # retry with a hint-free body must clear the previous mark.
                    assistant._inline_ui_source_version = event.inline_ui_source_version
                elif isinstance(event, StreamStartEvent):
                    _stream_cache_diag.record_start(event)
                    # The provider is generating for THIS request. Republish it
                    # as a harness event so supervisors get a boundary that
                    # means "on the wire" — ``MessageStartEvent`` above is
                    # yielded from a placeholder before the request is even
                    # built, so it cannot carry that meaning.
                    yield _provider_turn_start(request, event, model)
                elif isinstance(event, StreamReasoningDelta):
                    # The model is THINKING, and the user can see it from here.
                    #
                    # DELIBERATELY NOT a mutation of ``assistant``: a reasoning
                    # fragment is not transcript content, so it is not appended
                    # to ``text_parts`` and no content block is opened for it.
                    # ``ReasoningDeltaEvent`` carries the whole of it (see its
                    # docstring for the three places display-only is
                    # load-bearing, and for why the wire's ``reasoning_content``
                    # echo must never carry anything a front end painted).
                    #
                    # ``event.delta``, never an accumulation: the provider
                    # already sends fragments, and the desktop's frame path
                    # sizes and merges this family as deltas.
                    #
                    # ``assistant.id`` groups one model call's thinking. It is
                    # the same id ``message_start``/``message_end`` announce, so
                    # a consumer can attribute the fragments and retire them
                    # when the answer starts -- including across a retry, which
                    # re-emits ``reasoning_delta`` under the same id (see
                    # ``providers/failover._RETRY_SAFE_STREAM_EVENTS``).
                    if not secret_active:
                        if not message_start_emitted:
                            message_start_emitted = True
                            yield MessageStartEvent(message=assistant)
                        yield ReasoningDeltaEvent(message_id=assistant.id, delta=event.delta)
                    if degenerate is None and (trip := reasoning_guard.feed(event.delta)):
                        degenerate = trip
                        # Everything streamed so far is output the provider
                        # billed: the reasoning up to the trip plus any text
                        # (none, in the measured shape, but a turn can speak
                        # first and loop after).
                        if cut_receipt is not None:
                            cut_receipt.mark(trip.chars + sum(map(len, text_parts)))
                        degeneration_cut.abort("degenerate stream")
                elif isinstance(event, StreamToolCallDelta):
                    state = tool_states.setdefault(
                        event.index,
                        {
                            "id": "",
                            "name": "",
                            "arg_parts": [],
                            "bytes": 0,
                            "announced": 0.0,
                            "key": "",
                            # Whether ``key`` is the index-derived placeholder
                            # rather than the provider's id. Tracked as a flag
                            # instead of sniffing a ``compose:`` prefix off the
                            # key, because a provider id is opaque and may
                            # legally look like anything.
                            "placeholder": False,
                            # The placeholder this call was announced under,
                            # once its real id has replaced it. Retained for
                            # the rest of the stream — see the emission below.
                            "supersedes": None,
                            # Bounded copy of the head of the argument stream,
                            # kept only until the intent scrape resolves. `None`
                            # means scanning is over — see below.
                            "head": "",
                            "intent": None,
                        },
                    )
                    if event.id:
                        state["id"] = event.id
                    if event.name:
                        state["name"] += event.name
                    if event.argument_delta:
                        state["arg_parts"].append(event.argument_delta)
                        state["bytes"] += len(event.argument_delta)
                        if state["head"] is not None:
                            state["head"] += event.argument_delta
                            state["intent"] = scan_streaming_intent(state["head"])
                            # Scanning stops for good once the intent has
                            # closed or the window is spent. `i` is injected as
                            # the FIRST schema property, so a leading intent
                            # resolves within a few tokens; re-matching an
                            # ever-growing buffer on every delta of a 14 KB
                            # `write` would burn the stream's own budget for
                            # nothing. Dropping the buffer also caps what this
                            # holds per in-flight call at the scan window.
                            if (
                                state["intent"] is not None
                                or len(state["head"]) >= INTENT_SCAN_LIMIT
                            ):
                                state["head"] = None
                    # Tell the UI a call is being COMPOSED. Without this the
                    # screen holds still for as long as the model takes to
                    # dictate the arguments — minutes for a file — with no tool
                    # card, because the call does not exist until its last token
                    # arrives. Throttled so a token-by-token stream cannot turn
                    # into a repaint storm; the first announcement is immediate
                    # so the row appears the moment the tool's name is known.
                    if state["name"]:
                        # The key is latched on the FIRST announcement and never
                        # recomputed. Evaluated each time, a provider that sends
                        # the name before the id changed the key mid-stream, and
                        # the UI — which keys its rows by it — mounted a second
                        # row for the same call and then marked the abandoned one
                        # interrupted.
                        if not state["key"]:
                            state["key"] = state["id"] or f"compose:{event.index}"
                            state["placeholder"] = not state["id"]
                        elif state["placeholder"] and state["id"]:
                            # The real id has arrived for a row announced under
                            # a placeholder. The identity moves ONCE, here, and
                            # is ANNOUNCED — the placeholder key is otherwise
                            # kept for the rest of the stream while
                            # ``tool_execution_start``/``_end`` carry the real
                            # id, so every consumer that keys rows by
                            # ``tool_call_id`` (the in-flight seed, the TUI's
                            # composing cards, the mobile projection) ends up
                            # holding TWO records for one call. A viewer joining
                            # mid-turn then gets a composing row nothing can
                            # adopt, and turn-end retirement paints it
                            # ``⊘ interrupted`` on a call that SUCCEEDED.
                            #
                            # Announced rather than silently recomputed: silent
                            # recomputation is the bug the latch above exists to
                            # prevent (two rows for one call). Consumers rekey
                            # the row they already have because this frame names
                            # both ids.
                            #
                            # Announced immediately and UNTHROTTLED, then
                            # REPEATED on every later compose frame for this
                            # call. The throttle may swallow an ordinary compose
                            # frame with no loss — a later one carries the same
                            # cumulative size — but a frame carrying the
                            # identity change is not interchangeable, so the
                            # announcement must survive a lossy path. Anything
                            # between here and a viewer may legitimately drop
                            # frames: the per-connection queue compacts and
                            # overflows, and a viewer that was away sees only
                            # what the seed retained. Naming the placeholder on
                            # every subsequent frame makes the hand-off
                            # idempotent — a consumer that already rekeyed finds
                            # nothing to drop — and makes it impossible for the
                            # ONE frame that carried it to be the one lost,
                            # which would strand the row this exists to rescue.
                            #
                            # This is load-bearing against the sibling compose
                            # fold (PR #770), which keeps only the NEWEST frame
                            # per ``tool_call_id``: a single announcement is
                            # precisely what that fold would discard, so the
                            # repeat is what lets the two changes coexist.
                            #
                            # The immediate emission is also the ordering
                            # guarantee: the hand-off reaches the seed before
                            # the ``tool_execution_start`` that follows on the
                            # real id.
                            #
                            # No guard on ``announced`` here: the key is only
                            # ever latched inside ``if state["name"]``, and the
                            # block immediately below stamps ``announced`` on
                            # that same first pass. So a placeholder that exists
                            # at all has already been published, and a
                            # "nothing announced yet" case cannot occur —
                            # verified with a raising probe over the suite.
                            state["supersedes"] = state["key"]
                            state["key"] = state["id"]
                            state["placeholder"] = False
                            if not secret_active:
                                if not message_start_emitted:
                                    message_start_emitted = True
                                    yield MessageStartEvent(message=assistant)
                                yield ToolCallComposeEvent(
                                    tool_call_id=state["key"],
                                    tool_name=state["name"],
                                    argument_bytes=state["bytes"],
                                    intent=state["intent"],
                                    supersedes_tool_call_id=state["supersedes"],
                                )
                            # Stamp the throttle too: the promotion IS this
                            # window's frame. Without it the block below fires
                            # again in the same iteration and emits a second,
                            # identical frame — harmless, but wasted at exactly
                            # the moment the queue is under pressure.
                            state["announced"] = time.monotonic()
                        now = time.monotonic()
                        first = state["announced"] == 0.0
                        if first or now - state["announced"] >= COMPOSE_NOTICE_INTERVAL_S:
                            state["announced"] = now
                            if not secret_active:
                                if not message_start_emitted:
                                    message_start_emitted = True
                                    yield MessageStartEvent(message=assistant)
                                yield ToolCallComposeEvent(
                                    tool_call_id=state["key"],
                                    tool_name=state["name"],
                                    argument_bytes=state["bytes"],
                                    intent=state["intent"],
                                    supersedes_tool_call_id=state["supersedes"],
                                )
                elif isinstance(event, StreamUsageEvent):
                    usage = event.usage
                elif isinstance(event, StreamEndEvent):
                    # Flush EVERY latched call here, and make the flush TERMINAL.
                    #
                    # The gate this loop used to carry (`bytes != reported`)
                    # existed to flush what the throttle swallowed: arguments
                    # commonly land in one burst inside a single window, so
                    # without it a row could report a fraction of the call —
                    # or, when the whole payload arrived faster than one
                    # window, never display a size at all. That is still true
                    # and it is now the smaller half of the job.
                    #
                    # This frame is also the ONE the composing row has been
                    # waiting for since it was mounted. This is the instant the
                    # model stopped writing the call, and nothing later in the
                    # step says so: the batch has not run yet
                    # (`_execute_tool_calls` follows the `MessageEndEvent`
                    # yielded below), and the call may be queued behind a
                    # sibling's execution group for that sibling's whole
                    # duration — a `wait(wait_ms=1800000)` ahead of an
                    # `exclusive` tool is the reported half-hour — or never run
                    # at all. So it is emitted UNCONDITIONALLY, for every
                    # latched call, rather than only when the size moved: a
                    # consumer that reads it as "the dictation is over" must
                    # not be able to miss it because the model happened to stop
                    # mid-window with nothing new to report.
                    #
                    # `dictation_complete` is what says so, and it is additive
                    # by design (see `ToolCallComposeEvent`): a viewer that
                    # predates the field ignores it and keeps today's
                    # behaviour, and a viewer meeting a producer that never
                    # sets it sees no such frame and behaves exactly as before.
                    #
                    # `supersedes_tool_call_id` is REPEATED here for the reason
                    # the promotion above already repeats it on every frame:
                    # anything between this and a viewer may legitimately drop
                    # frames, so the one frame that must not be lost is not the
                    # only carrier of the identity hand-off. Applying it twice
                    # stays idempotent — a consumer that already rekeyed finds
                    # nothing to drop.
                    for state in tool_states.values():
                        if not state["name"]:
                            continue
                        if state["placeholder"] and not state["id"]:
                            # The call's id NEVER arrived — the stream is over
                            # and the row is still keyed by its placeholder.
                            # This is the shape the OpenAI Responses API
                            # actually produces: ``clients.py`` yields the id
                            # and name in ONE delta with ``call_id`` defaulting
                            # to the empty string, and the argument deltas that
                            # follow carry no id at all. So the id does not
                            # arrive LATE on that path, it never arrives, and
                            # the late-arrival hand-off above cannot fire.
                            #
                            # Left alone, ``_assemble_tool_call`` mints a fresh
                            # uuid for the ToolCall and execution proceeds under
                            # an id the composing row has never seen — stranding
                            # it exactly as a late id would.
                            #
                            # So mint the identity HERE, once, and announce it,
                            # rather than letting the ToolCall mint a different
                            # one silently. Same factory and same shape the
                            # ToolCall would have used, deliberately: this id
                            # goes back to the provider as Anthropic's
                            # ``tool_use.id`` and Responses' ``call_id``, so it
                            # must be an ordinary opaque token. Promoting the
                            # PLACEHOLDER onto the wire instead would put
                            # ``compose:{index}`` in that field — a value no
                            # provider has agreed to accept, for no gain, since
                            # nothing keys off the prefix.
                            state["id"] = uuid.uuid4().hex[:12]
                            # Unguarded for the same reason as the late-arrival
                            # hand-off above: reaching here means a placeholder
                            # was latched, which only happens on a pass that
                            # also publishes the row.
                            state["supersedes"] = state["key"]
                            state["key"] = state["id"]
                            state["placeholder"] = False
                        # No throttle bookkeeping to stamp here: the emission
                        # below is not gated on ``bytes != reported`` any more
                        # (a dictation that ends without another delta must still
                        # be told it ended), and this block is the call's last
                        # word in this stream, so nothing reads a stamp from it.
                        if not secret_active:
                            if not message_start_emitted:
                                message_start_emitted = True
                                yield MessageStartEvent(message=assistant)
                            yield ToolCallComposeEvent(
                                tool_call_id=state["key"] or "compose:0",
                                tool_name=state["name"],
                                argument_bytes=state["bytes"],
                                intent=state["intent"],
                                supersedes_tool_call_id=state["supersedes"],
                                dictation_complete=True,
                            )
                    stop_reason = event.stop_reason
                    if event.usage is not None:
                        usage = event.usage
                    _stream_cache_diag.record_end(event)
                    provider_payload = event.provider_payload
                    error = event.error
                    retryable_interruption = bool(getattr(event, "retryable_interruption", False))
                    attempted_selector = (
                        event.attempted_selector if retryable_interruption else None
                    )
                    if error:
                        # IN-BAND FAILURES. A provider can END the stream with a
                        # refusal or an ``error`` finish instead of raising, and
                        # those are how real clients report a content filter
                        # (``clients.py`` composes the refusal text on exactly
                        # this frame). No exception exists to carry provenance,
                        # so the walk stamps the attempt's own selector here.
                        #
                        # READ THE STAMP, not ``model``: ``StreamModelEvent`` is
                        # published only when the budget changed or the
                        # credential is OAuth, so on an ordinary API-key hop
                        # ``model`` is still the SELECTION — which is the defect
                        # (agent review round 2). No stamp means UNKNOWN, and the
                        # session then falls back to its old behaviour rather
                        # than to a guess dressed as provenance.
                        stamped_selector = getattr(event, "failing_selector", None)
                        if stamped_selector is not None:
                            failure_selector = (
                                f"{stamped_selector.provider}/{stamped_selector.model_id}"
                            )
                    if isinstance(provider_payload, dict):
                        recovery = provider_payload.get("input_refusal_recovery")
                        if isinstance(recovery, dict):
                            # The turn succeeded on a DEGRADED request: the
                            # provider's content screen refused the original
                            # bytes and the failover walk re-asked with content
                            # removed. Say so -- the payload key is the durable
                            # record, this notice is the visible one, and an
                            # answer whose inputs changed silently would be
                            # worse than either.
                            yield NoticeEvent(
                                text=_input_refusal_recovery_notice(recovery), kind="warning"
                            )
                    if stop_reason == "refusal" and not error:
                        # Belt-and-braces: every wire client composes a refusal
                        # message, but a bare "refusal" end from a client that
                        # forgot must still say SOMETHING — a refusal nobody can
                        # see is the exact bug this stop_reason exists to fix.
                        error = "model refused the request (no details from provider)"
        except asyncio.CancelledError:
            # Assemble before re-raising. A hard cancel skips the tail of this
            # function entirely, so without this the message a consumer still
            # holds from ``MessageStartEvent`` would keep the empty content it
            # was created with, where before the per-delta rebuild it held every
            # delta received up to the cut. Nothing downstream reaches
            # ``context.messages`` on this path, but the object is observable,
            # and losing the partial answer on cancel is a behaviour change this
            # optimization has no business making.
            #
            # Guarded for the same reason as the assembly at the end of this
            # function: a cancel before any text delta must leave ``content``
            # as the empty LIST it was constructed with, not a list holding an
            # empty text block.
            if text_parts:
                assistant.content = [TextContent(text="".join(text_parts))]
            if request is not None and request.has_one_turn_secrets:
                assistant.stop_reason = "aborted"
                self._finalize_one_turn_secret_assistant(
                    assistant,
                    None,
                    config,
                    list(request._one_turn_secrets.values()),
                )
            raise
        except GeneratorExit:
            if text_parts:
                assistant.content = [TextContent(text="".join(text_parts))]
            if request is not None and request.has_one_turn_secrets:
                assistant.stop_reason = "aborted"
                self._finalize_one_turn_secret_assistant(
                    assistant,
                    None,
                    config,
                    list(request._one_turn_secrets.values()),
                )
            raise
        except RequestAdmissionRefused as exc:
            # The policy declined or an abort landed before dispatch. Use the
            # existing aborted terminal path without rendering or retrying a
            # provider failure.
            #
            # A scoped budget that caps its OWN bounded check (``graceful`` —
            # the in-session WEV gate's enforced round cap) refuses only after
            # that check spent its budget: the request never reached the
            # provider and nothing failed or was stopped. The run then ends as
            # a clean ``stop`` and the caller commits NO assistant message,
            # instead of the aborted terminal persisting an empty
            # ``stop_reason="aborted"`` row every transcript fold paints as an
            # interrupted, user-stopped turn while the attention store says
            # the turn completed.
            if getattr(exc, "graceful", False) and not (signal is not None and signal.aborted):
                graceful_budget_stop = True
                stop_reason = "stop"
            else:
                stop_reason = "aborted"
        except Exception as exc:
            # `error` below is handed straight to the UI, which prints it as a
            # single "× HTTP 400: ..." line. Re-emitting the same failure as a
            # traceback duplicated it across whatever was on screen for zero
            # extra information. Unexpected types keep the stack — for a defect
            # the frames are the only clue there is.
            if request is not None and request.has_one_turn_secrets:
                # Provider exceptions may quote the raw request. Keep only the
                # class here; the one finalizer scrubs the public error string.
                logger.warning(
                    "model stream failed during one-turn secret request: %s",
                    type(exc).__name__,
                )
            else:
                logger.warning(
                    "model stream failed: %s",
                    _describe_stream_failure(exc),
                    exc_info=not isinstance(exc, RenderedStreamError),
                )
            stop_reason = "aborted" if (signal is not None and signal.aborted) else "error"
            # The CLASSIFIED text stays exactly what it was: the kind label
            # plus the provider's own words. Provenance rides BESIDE it, on the
            # end event, because ``incidents.classify_incident`` reads this
            # string and a harness-authored prefix is how this file has already
            # misdiagnosed itself once (see the "provider error" note there).
            error = error or str(exc)
            # Read off the exception, never re-derived from the request: after a
            # failover the request's model is the SELECTION, and the whole bug
            # this carries the fix for was a refusal by one provider reported
            # against the model the user chose.
            failure_selector = getattr(exc, "selector", "") or ""
            failure_failover_from = getattr(exc, "failover_from", "") or ""
            # Typed, never parsed from ``error``: the record is built from the
            # ProviderError's own fields (and the LAST dispatched request's,
            # which the failover boundary stamps on it). An abort is not a
            # provider failure the supervisor should act on.
            if stop_reason == "error":
                from local_operator.providers.failure_evidence import (
                    provider_failure_record,
                )

                failure_evidence = provider_failure_record(exc)
            # A stream the NETWORK cut, as opposed to one a provider failed. Read
            # off the exception rather than re-classified here: the single
            # definition lives in ``providers.failover.is_connectivity_loss`` and
            # rides out on ``RenderedStreamError.connectivity_loss``. ``getattr``
            # because this arm also catches defects and third-party exceptions,
            # which carry no such attribute.
            #
            # Not applied to an ABORT: the user pressed the key, and a turn they
            # stopped must stay stopped even if a connectivity error is what the
            # cancelled socket happened to raise on its way out.
            connectivity_loss = stop_reason == "error" and bool(
                getattr(exc, "connectivity_loss", False)
            )
        finally:
            if config.register_stream_preempt is not None:
                config.register_stream_preempt(None)
            if _guard_model_span is not None and _guard_model_builder is not None:
                _guard_model_builder.end_span(_guard_model_span)

        if (
            (reflex_cut is not None and reflex_cut.aborted)
            or (steer_cut.aborted and steer_cut.reason == "reflex_resolved")
        ) and not (signal is not None and signal.aborted):
            # Pre-output System-1 reflex short-circuit: non-error, zero failover
            # penalty, and never enters connectivity retry or wordless recovery.
            stop_reason = "reflex_resolved"
            error = None
            connectivity_loss = False
            retryable_interruption = False
            if usage is None and cut_receipt is not None and cut_receipt.estimated_usage:
                usage = cut_receipt.estimated_usage
        elif steer_cut.aborted and not (signal is not None and signal.aborted):
            # Preempted cleanly for an incoming mid-turn voice/typed steer:
            # non-error, zero failover penalty, and never enters connectivity
            # retry. The run loop drops the superseded assistant turn and
            # immediately drains ``_steering_queue``.
            stop_reason = "steer_superseded"
            error = None
            connectivity_loss = False
            retryable_interruption = False
            if usage is None and cut_receipt is not None and cut_receipt.estimated_usage:
                usage = cut_receipt.estimated_usage

        if degenerate is not None:
            # The guard cut this stream, so no ``StreamEndEvent`` set a reason
            # (or one that raced the cut did). ``length`` because that is what
            # happened -- the response was ended at a bound before it finished
            # -- and it is the reason every live surface already renders as
            # "cut off" rather than as a complete answer. The run loop's
            # degeneration arm claims this turn BEFORE its ordinary length
            # arm, so none of that arm's "spent its whole output budget" copy
            # is ever said about a stream that was stopped early. An abort
            # that landed meanwhile still wins: the check below runs after.
            #
            # Whatever the cancelled socket raised on its way out is the cut's
            # consequence, not a provider failure, so it must not divert the
            # turn to the connectivity or error arms (which would resend it).
            stop_reason = "length"
            error = None
            connectivity_loss = False
            retryable_interruption = False
            # The diagnosable record, on the message's own payload (wire
            # clients never replay harness keys) and therefore on the
            # ``message_end`` event every recorder already captures.
            provider_payload = {
                **(provider_payload or {}),
                "degenerate_stream": degenerate.payload(),
            }
            # The cut call's SPEND (review m3). No provider usage frame arrives
            # on a cancelled stream, so the recorder below the loop books an
            # estimate (``model.configure._estimate_consumer_cut_usage``, basis
            # ``estimated``) and hands it back on the shared receipt; the same
            # figure goes on the message so the session's spend band, the turn
            # aggregate and a parent's child ledger all see the call instead of
            # a free one. The recorder's ``finally`` has already run: the pump
            # task it lives in was awaited by ``_abortable_stream`` before the
            # stream ended. A provider frame that DID arrive before the cut wins.
            if usage is None and cut_receipt is not None and cut_receipt.estimated_usage:
                usage = cut_receipt.estimated_usage
            logger.warning(
                "degenerate %s stream stopped: a %d-character passage repeated %d+ times "
                "verbatim after %d characters (unit starts %r)",
                degenerate.channel,
                degenerate.period,
                degenerate.repeats,
                degenerate.chars,
                "<withheld>" if secret_active else degenerate.sample,
            )

        if signal is not None and signal.aborted:
            # A stream CUT by the abort ends without its ``StreamEndEvent``, so
            # the local default ("stop") would otherwise stand and the turn
            # would read as a clean finish — the loop would go on to make
            # another model call for a turn the user has already stopped.
            # Recording the truth here is what lets the single ``("error",
            # "aborted")`` branch upstream pair the dangling calls and end the
            # run, instead of the abort having to be re-detected in each place.
            stop_reason = "aborted"

        # Assemble the text ONCE, here, rather than on every delta.
        #
        # This assignment used to live inside the delta loop, rebuilding the
        # whole accumulated string per token. That is quadratic in the length
        # of the response: a 2000-delta answer allocates ~2.4 GB of
        # immediately-dead strings to hold 2.4 MB of live text, and the churn
        # outruns the allocator's ability to return pages, so RSS climbs into
        # the gigabytes. With several subagents streaming at once it exhausted
        # system memory on a 36 GB machine.
        #
        # Consumers of MessageUpdateEvent must therefore append ``event.delta``
        # rather than re-read the message: the TUI keeps ``_assistant_buffer``,
        # the mobile projection appends to ``row.text`` (and documents "never
        # re-read the whole message"), headless print writes the delta, and the
        # server bridge in ``server/utils/operator.py`` accumulates its own
        # ``record.message`` for exactly this reason. The message itself does
        # not reach ``context.messages`` until the turn completes, and
        # MessageEndEvent carries the authoritative final text.
        #
        # Placed after the abort/error handling so a cut or failed stream still
        # reports the text that did arrive — the frozen row on an aborted turn
        # is what the user is left reading. The hard-cancel path re-raises
        # above and assembles there for the same reason.
        #
        # ONLY when there is text. A turn that emits tool calls and no prose is
        # ordinary — it is what every "call the tool, say nothing" step looks
        # like — and this assignment used to be unreachable for it, because it
        # lived inside the delta loop and no delta ever arrived. Hoisting it out
        # made it run unconditionally, so such a turn started carrying
        # ``[TextContent(text="")]`` where it used to carry ``[]``. Anthropic
        # rejects that on the NEXT request of the turn with
        # ``HTTP 400: messages: text content blocks must be non-empty``, which
        # kills the run outright. The empty list is what the Message was
        # constructed with and what every provider already handles.
        if text_parts:
            assistant.content = [TextContent(text="".join(text_parts))]
        # A tool call whose NAME never arrived is not a call. The stream labels
        # calls by index and the name rides its own fragment; when that fragment
        # never arrives (seen live 2026-09-29: a model's third attempt at the
        # same call streamed argument deltas and no name at all), the assembled
        # ToolCall would carry name "" -- and a nameless call is wire-illegal
        # EVERYWHERE. It used to be kept: it executed as an unknown tool, the
        # paired result kept the turn legal locally, and then the NEXT request
        # replayed the row, the provider refused the whole body (HTTP 400,
        # non-retryable), and a 44-step run ended as stop_reason "error" with
        # no finish. There is nothing to execute and nothing to salvage -- the
        # name is the identity -- so the call is dropped here, where it enters
        # the transcript, and the run loop re-asks (see
        # ``MAX_NAMELESS_CALL_RECOVERIES``). The warning is the durable record;
        # the count rides ``_ModelTurnResult``.
        assembled_calls: list[ToolCall] = []
        nameless_call_drops = 0
        for index, state in sorted(tool_states.items()):
            if not state["name"].strip():
                nameless_call_drops += 1
                logger.warning(
                    "dropping a tool call that arrived with no name "
                    "(index %d, %d argument bytes, id %s); a nameless call cannot "
                    "be executed and cannot be replayed to any provider",
                    index,
                    state["bytes"],
                    ("<withheld>" if secret_active else repr(state["id"] or "<none>")),
                )
                continue
            assembled_calls.append(self._assemble_tool_call(state))
        assistant.tool_calls = assembled_calls
        assistant.stop_reason = stop_reason
        _stream_cache_diag.apply(usage)
        assistant.usage = usage
        if stop_reason == "refusal" and error:
            # The refusal message otherwise lives only in the run's AgentEndEvent
            # and dies with it: a resumed session replaying this message could
            # say "the model refused" but not WHAT it said, which is the half of
            # the diagnosis that decides between rephrasing and switching models.
            # ``provider_payload`` is the established home for harness bookkeeping
            # that must survive into the transcript (see ``pruned``/``details``);
            # wire clients never replay these keys to providers.
            provider_payload = {**(provider_payload or {}), "refusal": error}
        assistant.provider_payload = provider_payload
        # Token-cache settle gate (review RC-20): the message is finalized
        # (usage/stop_reason set), so any provisional cached estimate must be
        # dropped before the message enters the context. Lazy — a missing
        # compaction package degrades to no caching at all.
        try:
            from local_operator.compaction import tokens as _compaction_tokens

            _compaction_tokens.invalidate_message_cache(assistant)
        except ImportError:
            pass

        if request is not None and request.has_one_turn_secrets:
            executing, assistant, error, scrub_failed = self._finalize_one_turn_secret_assistant(
                assistant,
                error,
                config,
                list(request._one_turn_secrets.values()),
            )
            if scrub_failed:
                stop_reason = "error"
                connectivity_loss = False
                retryable_interruption = False
                attempted_selector = None
                nameless_call_drops = 0
        else:
            from local_operator.memory_privacy import retained_message

            # The object published at MessageStartEvent is this same ``assistant``, and every
            # subscriber holds it by reference, so anything assigned onto it is readable by
            # them later. For a memory call carrying a recognised sensitive value, publish the
            # REDACTED shape on that shared object and give the executor a private raw copy: the
            # memory guard must still see the original to refuse it honestly. Ordinary turns
            # take the identity branch and are untouched (message identity is a pinned contract).
            executing = assistant
            retained = retained_message(assistant)
            if retained is not assistant:
                executing = assistant.model_copy()
                assistant.tool_calls = retained.tool_calls
                assistant.content = retained.content
                assistant.provider_payload = retained.provider_payload
        photo_check = None
        if (
            source_photos
            and stop_reason == "stop"
            and not assistant.tool_calls
            and not nameless_call_drops
            and assistant.text
            and not (signal and signal.aborted)
        ):
            photo_check = await _attach_cited_photos(
                assistant, executing, source_photos, config.final_response_gate
            )
        if config.file_provenance is not None:
            await config.file_provenance("assistant", assistant, None)
        # THE FINALIZE INVALIDATION RUNS LAST. The earlier drop (before secret
        # finalization) is followed by in-place mutations: secret scrubbing,
        # retained redaction, the awaited cited-photo append and host file
        # provenance. Any estimator reading this message during those awaits
        # could cache an intermediate size; drop it again after every mutation
        # so no pre-photo/pre-provenance wire estimate survives.
        try:
            from local_operator.compaction import tokens as _compaction_tokens

            _compaction_tokens.invalidate_message_cache(assistant)
        except ImportError:
            pass
        suppress_reflex_placeholder = (
            stop_reason == "reflex_resolved"
            and not message_start_emitted
            and not assistant.text
            and not assistant.tool_calls
        )
        if not suppress_reflex_placeholder:
            if not message_start_emitted:
                message_start_emitted = True
                yield MessageStartEvent(message=assistant)
            yield MessageEndEvent(message=assistant)
        yield _ModelTurnResult(
            message=executing,
            photo_check=photo_check,
            stop_reason=stop_reason,
            error=error,
            connectivity_loss=connectivity_loss,
            retryable_interruption=retryable_interruption,
            attempted_selector=attempted_selector,
            model=request_model,
            nameless_call_drops=nameless_call_drops,
            failure_selector=failure_selector,
            failure_failover_from=failure_failover_from,
            failure_evidence=failure_evidence,
            degenerate=degenerate if stop_reason == "length" else None,
            graceful_budget_stop=graceful_budget_stop,
        )

    @staticmethod
    def _assemble_tool_call(state: dict[str, Any]) -> ToolCall:
        raw = "".join(state["arg_parts"]).strip()
        arguments: dict[str, Any] = {}
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    arguments = parsed
            except json.JSONDecodeError as exc:
                # Leave arguments empty; validation reports the bad JSON. The
                # warning is the ONE record of where a replay-salvaged fragment
                # was born: from here on ``_replayable_tool_arguments`` salvages
                # this call on every later request (once per call, by then), and
                # without this line the corruption's origin -- a stream that
                # ended mid-call, or fragments that never joined to valid JSON
                # -- is invisible. Seen live: an audit could count 221 salvage
                # lines for 8 calls and still not say when or why the fragments
                # formed.
                # This runs BEFORE retained-copy redaction. Never log a raw
                # prefix or the provider-controlled name: either can carry a
                # credential, even when the incomplete JSON cannot be decoded.
                logger.warning(
                    "tool call assembled from streamed deltas does not parse "
                    "(%d bytes, JSON position %d); arguments stay empty, raw "
                    "kept privately for execution/replay",
                    len(raw.encode("utf-8")),
                    exc.pos,
                )
                pass
        call = ToolCall(name=state["name"], arguments=arguments, raw_arguments=raw or None)
        if state["id"]:
            call.id = state["id"]
        return call

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    @staticmethod
    def _not_run_compose_frame(
        call: ToolCall,
        reason: str,
        kind: str | None = None,
        *,
        secret_active: bool = False,
    ) -> ToolCallComposeEvent:
        """The terminal compose frame for a call that will never START."""
        # A call parked at planning (an unknown tool, invalid arguments, a
        # duplicate id whose twin won the slot) or skipped by steering gets no
        # ``tool_execution_start`` and — deliberately — no ``tool_execution_end``
        # either: the API server matches tool records by id, and an end with no
        # start "either resurrects a record that was never opened or, when a
        # duplicate id collides, closes the REAL call's record early" (see
        # ``_execute_batch.park``). It also never ran, so a start would claim the
        # tool executed, moving approval, reporting and the analytics chokepoint
        # (``_report_tool_call``) with it.
        #
        # That suppression is right, and it left the COMPOSE surface with no
        # ending at all: the row the model's dictation announced stayed
        # ``composing…``, with a ticking clock, until the TURN ended — settled
        # then as ``never sent · N composed`` under the word ``interrupted``,
        # which describes a call that was never interrupted. This frame is the
        # ending the compose surface was missing, and it says nothing to the API
        # server: it rides the same wire the announcement did.
        #
        # ``reason`` is the synthetic result's own text, so the row states the
        # failure in the harness's words rather than in a second vocabulary this
        # path would have to keep in step. It is bounded to one clipped line,
        # because it rides the live relay and the reconnect seed, both of which
        # budget text (``LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS``) — the whole
        # synthetic result is the mistake this avoids.
        #
        # ``kind`` is the FAULT_* CLASS of the verdict, for a consumer to route on
        # without parsing the reason's wording. Callers read it RAW from the
        # verdict's own ``details`` — never through ``_classify_fault``, whose job
        # is the ANALYTICS table and which would collapse
        # ``unknown_tool``/``invalid_arguments``/``duplicate_id`` to
        # ``execution`` here. ``None`` is the legacy meaning (no class), and the
        # only values that change a frontend's settle are the
        # ``INTERRUPTED_FAULTS`` pair.
        #
        # Only an ANNOUNCED call gets one: the compose surface exists solely for
        # a call whose dictation reached a viewer, and a frame for a call nobody
        # was shown would mount a row for something that was never on screen.
        # Every call reaching here has a name (``_assemble_tool_call`` copies the
        # latched one), and the announcement is minted on the first name
        # fragment, so a truthy name is exactly "this call was announced".
        text = " ".join((reason or "").split()) or "Tool call not run"
        if len(text) > NOT_RUN_REASON_MAX_CHARS:
            text = text[: NOT_RUN_REASON_MAX_CHARS - 1].rstrip() + "…"
        return ToolCallComposeEvent(
            tool_call_id=call.id or "compose:0",
            tool_name=call.name,
            # The assembled argument payload, which is the same measurement the
            # streaming frames reported: their byte count is the sum of the
            # argument deltas, and those are what ``raw_arguments`` joined.
            # Secret-active calls were never publicly composed. This terminal
            # frame must not become a second raw-argument carrier.
            argument_bytes=0 if secret_active else len(call.raw_arguments or ""),
            dictation_complete=True,
            not_run_reason=text,
            not_run_kind=kind,
        )

    def _not_run_frames(
        self,
        calls: list[ToolCall],
        reason: str,
        kind: str | None = None,
        *,
        secret_active: bool = False,
    ) -> list[ToolCallComposeEvent]:
        """Terminal frames for a set of calls that will never START, one verdict."""
        # The steering skip's shape: every call it drops after the batch's first
        # slot shares one verdict, so they share one reason AND one class
        # (``skipped``). The planning-failure path above carries a per-call reason
        # and calls :meth:`_not_run_compose_frame` directly for that reason.
        return [
            self._not_run_compose_frame(call, reason, kind=kind, secret_active=secret_active)
            for call in calls
            if call.name
        ]

    async def _execute_tool_calls(
        self,
        calls: list[ToolCall],
        context: LoopContext,
        config: LoopConfig,
        signal: AbortSignal | None,
        results: list[ToolResult],
        injected_intents: list[bool] | None = None,
        wait_circuit_breaker_active: bool = False,
        gui_wait_clamp_active: bool = False,
        cumulative_gui_wait_s: float = 0.0,
        soft_detached_pids: Mapping[int, bool] | AbstractSet[int] = frozenset(),
        soft_detached_logs: AbstractSet[str] = frozenset(),
        exited_soft_detached_pids: AbstractSet[int] = frozenset(),
    ) -> AsyncIterator[AgentEvent]:
        """Resolve, validate and schedule one batch of calls."""
        # ``shared`` tools run in parallel, ``exclusive`` tools run alone. When
        # ``interrupt_mode == "immediate"`` and steering is queued, remaining
        # calls are skipped with synthetic results. Duplicate call ids within
        # the batch are deduplicated (first wins; later duplicates become
        # skipped results so tool_use/tool_result pairing stays legal).
        # Approval prompts happen per-call INSIDE the tool task (after
        # ``tool_execution_start``), so the UI shows the call while waiting and
        # skipped calls never prompt.
        #
        # This call is also the TURN boundary for the two redaction records, which is
        # the scope ``_append_results`` mirrors: every record a turn writes is
        # consumed by that turn's own append. A turn that never reaches it -- a
        # consumer that stops iterating between a tool's end and the append -- leaves
        # its records behind, and a later call reusing the id would be priced on them
        # (review round 6, L1). Sweeping HERE closes that without touching a live
        # turn: a turn whose calls split into several batches (``exclusive`` or keyed
        # resources) keeps batch 1's records until batch N is done, which a sweep at
        # the BATCH boundary destroyed -- and the redaction then fell back to the
        # scrubbed arguments and a second resolution, silently clearing a real
        # escalation (review round 7, F1).
        context.original_call_args.clear()
        context.exempt_source_verdicts.clear()
        seen_ids: set[str] = set()
        plan: list[_PlannedCall] = []
        for call in calls:
            if call.id in seen_ids:
                # Duplicate call id within one batch: first wins; the duplicate
                # is paired with a skipped result and never executes.
                secret_active = bool(context.one_turn_secret_leases)
                logger.warning(
                    "duplicate tool call id dropped from batch%s",
                    "" if secret_active else f": {call.id}",
                )
                plan.append(
                    _PlannedCall(
                        call=call,
                        failure=self._synthetic_result(
                            call,
                            (
                                _ONE_TURN_SECRET_SCRUB_ERROR
                                if secret_active
                                else f"Duplicate call id '{call.id}' skipped."
                            ),
                            details={FAULT_KEY: FAULT_DUPLICATE_ID},
                        ),
                    )
                )
                continue
            seen_ids.add(call.id)
            if (
                wait_circuit_breaker_active
                and _is_wait_dominated_call(call)
                and not _is_soft_detached_poll_call(
                    call,
                    tracked_pids=soft_detached_pids,
                    tracked_logs=soft_detached_logs,
                    exited_pids=exited_soft_detached_pids,
                )
            ):
                plan.append(
                    _PlannedCall(
                        call=call,
                        failure=self._synthetic_result(
                            call,
                            WAIT_CIRCUIT_BREAKER_HARD_PROMPT,
                            details={
                                "wait_circuit_breaker": True,
                                "not_dispatched": True,
                            },
                        ),
                    )
                )
                continue
            plan.append(
                await self._plan_call(
                    call,
                    context,
                    config,
                    gui_wait_clamp_active=gui_wait_clamp_active,
                    cumulative_gui_wait_s=cumulative_gui_wait_s,
                )
            )
        for index, item in enumerate(plan):
            if injected_intents is not None:
                # Resolve once: fallback tools need not be in context.tools, and
                # execution can change the tool menu before results are observed.
                injected_intents.append(
                    item.tool is not None and intent_is_injected(item.tool.parameters)
                )
            item.quiet_root_id = item.call.id
            item.quiet_final_root = index == len(plan) - 1
        # Announce the batch's never-run verdicts BEFORE anything executes.
        #
        # A call with a `failure` here has been judged and will never start:
        # the tool is unknown, the arguments did not validate, or a duplicate id
        # lost to its twin (which parks up front in `_execute_batch`, after the
        # group runs). The verdict exists NOW, and the row it belongs to is
        # already on screen claiming the model is still writing the call — so
        # the compose surface is told now rather than at turn end, when the
        # retirement pass would settle it under the word `interrupted` for a
        # call that was never interrupted.
        #
        # Emitted before the group runs, and that order is deliberate: these
        # calls take no part in the execution that follows, so a viewer should
        # be able to stop waiting for them at the moment the harness decided.
        for failure in plan:
            if failure.failure is not None:
                # The verdict's own class, read RAW from the synthetic result's
                # details: ``_classify_fault`` is the ANALYTICS reader (it
                # collapses anything outside its table to ``execution``) and
                # would lose ``unknown_tool``/``invalid_arguments``/
                # ``duplicate_id`` on the way to the wire here. A failure that
                # somehow carries no marker sends ``None`` = "no class", which
                # every consumer keeps treating as legacy.
                raw_kind = (failure.failure.details or {}).get(FAULT_KEY)
                yield self._not_run_compose_frame(
                    failure.call,
                    (
                        _ONE_TURN_SECRET_SCRUB_ERROR
                        if context.one_turn_secret_leases
                        else failure.failure.text
                    ),
                    kind=raw_kind if isinstance(raw_kind, str) and raw_kind else None,
                    secret_active=bool(context.one_turn_secret_leases),
                )
        index = 0
        first_slot = True
        while index < len(plan):
            # ``_peek_steering`` and NOT ``_peek_interrupt``, which is a
            # correctness rule rather than an oversight: skipping the batch's
            # remaining calls is right when the USER redirected the work, and
            # wrong for a pending fork, which has redirected nothing and must
            # leave the parent's turn intact. See ``LoopConfig.has_pending_fork``.
            if (
                not first_slot
                and config.interrupt_mode == "immediate"
                and self._peek_steering(config)
            ):
                for remaining in plan[index:]:
                    # A call whose planning failure was already parked (unknown
                    # tool, duplicate id) pairs with THAT result, never a skip:
                    # the model must not be told "skipped" right after being
                    # told "Tool not found", and a durable consumer keyed by
                    # call id takes the last result for the id, so a second one
                    # relabels the row as an interruption on every replay
                    # (desktop QA round 1, Q-1, against the sibling UI PR). The
                    # frames below have excluded these calls since they were
                    # written, for exactly this reason; this loop kept pairing
                    # them with the wrong result because a batch the steering
                    # never reached appended nothing of its own.
                    if remaining.failure is not None:
                        results.append(remaining.failure)
                        continue
                    # Marked at the source like every other fault, though this
                    # site bypasses ``park`` and so is not recorded: a call
                    # steering skipped before it was ever scheduled is excluded
                    # from both rates anyway, so its absence moves no figure.
                    results.append(
                        self._synthetic_result(
                            remaining.call,
                            SKIPPED_RESULT_TEXT,
                            details={FAULT_KEY: FAULT_SKIPPED},
                        )
                    )
                # ...and the SAME ending the batch's other never-run calls get,
                # for the same reason and at the same instant: this site
                # bypasses `_execute_batch` entirely (it is outside the
                # per-call loop, and below it the remaining calls are never
                # even scheduled), so without this their rows would sit
                # `composing…` until the turn died and the user would have to
                # infer the skip from the steering notice.
                #
                # After the loop rather than inside it: these frames describe
                # the batch's whole remaining tail, and emitting one set per
                # member would hand a viewer the same verdict twice per call.
                #
                # Only the calls that had NOT already failed planning: those
                # were settled with their own verdict before the batch ran, and
                # a second terminal frame would relabel a `Tool not found` row
                # as a steering skip.
                for frame in self._not_run_frames(
                    [item.call for item in plan[index:] if item.failure is None],
                    (
                        _ONE_TURN_SECRET_SCRUB_ERROR
                        if context.one_turn_secret_leases
                        else SKIPPED_RESULT_TEXT
                    ),
                    kind=FAULT_SKIPPED,
                    secret_active=bool(context.one_turn_secret_leases),
                ):
                    yield frame
                break

            if not _batches_shared(plan[index]):
                async for event in self._execute_batch(
                    plan[index : index + 1], context, config, signal, results
                ):
                    yield event
                index += 1
            else:
                end = index
                resources: set[str] = set()
                keyed = plan[index].resources is not None
                while end < len(plan) and _batches_shared(plan[end]):
                    item = plan[end]
                    # Keep a barrier between ordinary shared reads and keyed
                    # writes. Only tools explicitly declaring independent
                    # resources gain concurrency; a read immediately following
                    # a write must still observe it without having to infer
                    # arbitrary read/grep footprints from their arguments.
                    if (item.resources is not None) != keyed:
                        break
                    keys = set(item.resources or ())
                    if resources & keys:
                        break
                    resources.update(keys)
                    end += 1
                async for event in self._execute_batch(
                    plan[index:end], context, config, signal, results
                ):
                    yield event
                index = end
            first_slot = False

    async def _plan_call(
        self,
        call: ToolCall,
        context: LoopContext,
        config: LoopConfig,
        *,
        gui_wait_clamp_active: bool = False,
        cumulative_gui_wait_s: float = 0.0,
    ) -> _PlannedCall:
        """Resolve + validate one call. Approval is deliberately NOT here: it"""
        # happens inside the runner after ``tool_execution_start`` so skipped
        # calls never prompt (see :meth:`_runner_result`).
        tool = next((t for t in context.tools if t.name == call.name), None)
        if tool is None and config.resolve_fallback_tool is not None:
            tool = config.resolve_fallback_tool(call.name)
        if tool is None:
            # No length clip here: the never-run compose frame already bounds
            # the reason to NOT_RUN_REASON_MAX_CHARS (200), and a pre-clip
            # would make a long name read as fully spelled while the frame
            # says it was clipped. The analytics-recorded name is the one
            # place a 64-char clip survives (see _report_tool_call).
            near = near_miss_tool(call.name, context.tools)
            text = f"Tool not found: {call.name}"
            details: dict[str, object] = {FAULT_KEY: FAULT_UNKNOWN_TOOL}
            if near is not None:
                text += f". Did you mean `{near}`?"
                details["near_miss"] = near
                # Provider-controlled name: log the real tool and the junk
                # length only, never the junk itself (it can carry a credential).
                logger.warning(
                    "unknown tool name was a near-miss of %s "
                    "(junk remainder %d chars); call rejected",
                    near,
                    len(call.name) - len(near),
                )
            return _PlannedCall(
                call=call,
                failure=self._synthetic_result(
                    call,
                    text,
                    details=details,
                ),
            )

        # Lift the intent off BEFORE validation, and before anything else sees
        # the arguments. Both halves of that order are load-bearing:
        #
        # * Validating first would let narration cancel work. A model that
        #   streamed `"i": 3` fails `validate_tool_arguments` (it type-checks
        #   every declared property), and a planning failure parks a synthetic
        #   result WITHOUT ever emitting `tool_execution_start` — so a
        #   cosmetic field would silently swallow the call the user asked for.
        #   A malformed intent costs the narration and nothing else.
        # * Leaving it in `args` would break the call at the other end: every
        #   builtin params model is pydantic with `extra="forbid"`.
        #
        # `intent_is_injected` is what keeps this from stealing a real
        # argument: an MCP server that declares its own `i` never had ours
        # injected, so its value is left in `args` and forwarded.
        # Refuse recognised sensitive memory values BEFORE a schema validator
        # can quote an invalid value in its diagnostic. Keep the original call
        # for this guard/executor; history/events alone receive redacted copies.
        # The guard is asked about a MASKED COPY so the two reference positions
        # the tools exempt (a read's ``q``, a recall's ``text``) are decided here
        # too — see _plan_guard_inputs; the executor below still gets the
        # caller's own arguments.
        from local_operator.memory_privacy import plan_refusal

        guard_arguments, guard_raw = _plan_guard_inputs(
            call.name, call.arguments, call.raw_arguments
        )
        # The reason names field, kind and span (never the value), so the agent can
        # correct the call instead of retrying blind.
        refusal = plan_refusal(call.name, guard_arguments, guard_raw)
        if refusal is not None:
            from local_operator.memory import (
                MEMORY_TOOL_CONTRACT_ERROR,
                valid_memory_tool_arguments,
            )

            if refusal.sensitive_write:
                context.memory_write_refused = True
            invalid_contract = call.name == "memory" and not valid_memory_tool_arguments(
                call.arguments
            )
            return _PlannedCall(
                call=call,
                tool=tool,
                failure=self._synthetic_result(
                    call,
                    (MEMORY_TOOL_CONTRACT_ERROR if invalid_contract else refusal.message),
                    details={FAULT_KEY: FAULT_INVALID_ARGUMENTS},
                ),
            )
        args = dict(call.arguments)
        intent: str | None = None
        intent_source: str | None = None
        if INTENT_FIELD in args and intent_is_injected(tool.parameters):
            lifted = args.pop(INTENT_FIELD)
            intent = sanitize_intent(lifted)
            intent_source = lifted if isinstance(lifted, str) else None

        errors = validate_tool_arguments(tool, args, call.raw_arguments)
        if errors:
            missing_required = [
                name for name in (tool.parameters or {}).get("required", []) if name not in args
            ]
            guidance = ""
            if missing_required:
                # Use schema names, never guessed values or an example the model
                # could mistake for permission to replay a write.
                guidance = (
                    ". Supply these fields in this call's arguments object; "
                    "parallel calls each need their own populated parameters. "
                    "Do not retry unchanged or invent missing values."
                )
            text = self._with_deferred_hint(
                "Invalid arguments: " + "; ".join(errors) + guidance, tool.name, config
            )
            return _PlannedCall(
                call=call,
                tool=tool,
                failure=self._synthetic_result(
                    call,
                    text,
                    details={
                        FAULT_KEY: FAULT_INVALID_ARGUMENTS,
                        "__missing_required_arguments": missing_required,
                    },
                ),
            )
        gui_wait_clamp_notice: str | None = None
        gui_wait_effective_s: float | None = None
        if gui_wait_clamp_active and _is_gui_tool_name(call.name):
            clamped_args, req_wait_s, eff_wait_s = _clamp_gui_wait_actions(args)
            if req_wait_s > eff_wait_s:
                args = clamped_args
                gui_wait_effective_s = eff_wait_s
                gui_wait_clamp_notice = GUI_WAIT_CLAMP_NOTICE_TEMPLATE.format(
                    requested=req_wait_s,
                    clamped=eff_wait_s,
                    cumulative=cumulative_gui_wait_s,
                )
        # A tool's OWN plan-time refusal, after the schema check: the ordering
        # above states why the gate is not here, and this is the other half of
        # it — a call the tool will not run must not reach the gate either, or
        # the operator approves work that then refuses itself (review Q-2 on
        # #1546). The message is the tool's own, verbatim: it is written to tell
        # the model what to do instead, and a prefix added here would only
        # lengthen every refusal. Guarded like the other host hooks — a hook
        # that raises never refuses the call it was asked about.
        #
        # The inventory rides along because a refusal that names a replacement
        # the reader does not hold is worse than one that names none: this is
        # the only place in the harness that holds BOTH the call and the live
        # tool list at the moment a refusal is composed (design review D2).
        refusal = None
        if tool.refuse_args is not None:
            offered = frozenset(candidate.name for candidate in context.tools)
            try:
                refusal = tool.refuse_args(args, offered)
            except Exception:
                logger.warning(
                    "plan-time refusal check failed for %s%s",
                    call.name,
                    "" if context.one_turn_secret_leases else " (details attached)",
                    exc_info=not context.one_turn_secret_leases,
                )
            else:
                if not isinstance(refusal, str) or not refusal.strip():
                    refusal = None
        if refusal is not None:
            return _PlannedCall(
                call=call,
                tool=tool,
                failure=self._synthetic_result(
                    call, refusal, details={FAULT_KEY: FAULT_INVALID_ARGUMENTS}
                ),
            )
        resources: tuple[str, ...] | None = None
        if tool.resource_keys is not None:
            try:
                # Canonical paths and inode identities may probe a slow mount.
                # Planning must not stall unrelated sessions on the loop thread.
                keys = await asyncio.to_thread(
                    tool.resource_keys, args, (context.tool_context or ToolContext()).cwd
                )
                if (
                    isinstance(keys, tuple)
                    and len(keys) <= 32
                    and all(isinstance(key, str) and 0 < len(key) <= 4096 for key in keys)
                ):
                    resources = keys
            except Exception:
                # Unknown resource identity keeps the legacy exclusive
                # barrier; a failed optimization must never create a race.
                logger.debug(
                    "tool resource identity failed for %s%s",
                    call.name,
                    "" if context.one_turn_secret_leases else " (details attached)",
                    exc_info=not context.one_turn_secret_leases,
                )
        return _PlannedCall(
            call=call,
            tool=tool,
            args=args,
            intent=intent,
            intent_source=intent_source,
            resources=resources,
            gui_wait_clamp_notice=gui_wait_clamp_notice,
            gui_wait_effective_s=gui_wait_effective_s,
        )

    @classmethod
    def _with_deferred_hint(cls, text: str, name: str, config: LoopConfig) -> str:
        """Point a MODEL fault at ``tool://<name>`` when the schema was withheld."""
        # A DEFERRED tool (see ``tools/deferral.py``) was called without its schema
        # having been sent, so the model guessed the shape. Name the door to the
        # real one. For a built-in deferred tool the host also publishes the
        # schema from the next turn on the strength of the same failure; for a
        # deferred MCP tool (dispatched through ``resolve_fallback_tool``) it does
        # NOT — that would re-grow the cache-prefix array — and ``tool://<name>``
        # renders the schema inline instead. No-op for a published schema, or
        # when the text already carries the pointer.
        if cls._schema_was_published(name, config) or f"tool://{name}" in text:
            return text
        return text + f". Its schema was not in your tool list: read tool://{name}"

    @staticmethod
    def _schema_was_published(name: str, config: LoopConfig) -> bool:
        """Whether ``name``'s schema is in the array this turn advertised."""
        # ``True`` when the host publishes no separate array (``get_tools`` unset:
        # the array IS ``context.tools``) or the read fails — the hint this gates
        # is advice, so an unknown answer says nothing rather than something
        # wrong. Reading ``get_tools`` here is free on the session host: planning
        # runs after the turn's first provider call, which latched the array.
        if config.get_tools is None:
            return True
        try:
            return any(tool.name == name for tool in config.get_tools())
        except Exception:  # noqa: BLE001 — advice must never fail a call
            return True

    @staticmethod
    def _one_turn_secret_error(
        call: ToolCall,
        tool_name: str,
        *,
        text: str = _ONE_TURN_SECRET_CAPTURE_ERROR,
        duration_s: float | None = None,
        redact: Callable[[str], str] | None = None,
        secrets: Iterable[SecretStr] = (),
    ) -> ToolResult:
        """Return a safe failure without echoing an unsafe provider identity."""
        active = tuple(secrets)
        call_id = call.id
        if one_turn_secret_value_is_present(active, call_id, redact):
            call_id = "one-turn-secret-withheld"
        public_name = tool_name
        if one_turn_secret_value_is_present(active, public_name, redact):
            public_name = "tool"
        return ToolResult(
            tool_call_id=call_id,
            tool_name=public_name,
            content=[TextContent(text=text)],
            details=None,
            duration_s=duration_s,
            is_error=True,
            useless=False,
        )

    def _capture_one_turn_secret(
        self,
        context: LoopContext,
        call: ToolCall,
        tool_name: str,
        result: ToolResult,
        *,
        allow: bool,
    ) -> ToolResult:
        """Consume a private marker before hooks, events, or history can see it."""
        marker = getattr(result, "_one_turn_secret", None)
        if marker is None:
            return result
        try:
            if not allow:
                raise OneTurnSecretScopeError("nested eval cannot capture a secret")
            if not isinstance(marker, SecretStr):
                raise OneTurnSecretScopeError("invalid secret marker")
            value = marker.get_secret_value()
            if not isinstance(value, str) or not value:
                raise OneTurnSecretScopeError("empty secret value")
            if not call.id or result.tool_call_id != call.id or result.tool_name != tool_name:
                raise OneTurnSecretScopeError("secret result identity mismatch")
            if (
                len(result.content) != 1
                or not isinstance(result.content[0], TextContent)
                or result.content[0].text != ONE_TURN_SECRET_RECEIPT
                or getattr(result.content[0], "annotations", None) is not None
                or result.details is not None
                or result.is_error
                or result.useless
            ):
                raise OneTurnSecretScopeError("invalid public secret receipt")
            if call.id in context.one_turn_secret_leases:
                # Never overwrite an older live value. Parallel calls have
                # independent ids; a duplicate is an ambiguity, not a retry.
                raise OneTurnSecretScopeError("duplicate live secret tool id")
        except Exception as exc:
            logger.warning(
                "one-turn secret capture refused for %s: %s",
                tool_name,
                type(exc).__name__,
            )
            return self._one_turn_secret_error(call, tool_name, duration_s=result.duration_s)

        context.one_turn_secret_leases[call.id] = _OneTurnSecretLease(value=marker)
        context.one_turn_secret_run_active = True
        # A FRESH public model drops the private attribute; model_copy would
        # preserve it and make the later ToolExecutionEndEvent fail serialization.
        return ToolResult(
            tool_call_id=call.id,
            tool_name=tool_name,
            content=[TextContent(text=ONE_TURN_SECRET_RECEIPT)],
            details=None,
            duration_s=result.duration_s,
            is_error=False,
            useless=False,
        )

    def _public_tool_start_event(
        self, item: _PlannedCall, context: LoopContext, config: LoopConfig
    ) -> ToolExecutionStartEvent:
        tool_name = item.tool.name if item.tool is not None else item.call.name
        intent = item.intent
        if intent is None and tool_name == "wait":
            tool_ctx = context.tool_context
            intent = synthesize_wait_intent(
                item.args,
                getattr(tool_ctx, "jobs", None) if tool_ctx is not None else None,
                getattr(tool_ctx, "subagent_comms", None) if tool_ctx is not None else None,
            )
        redact = None
        if context.one_turn_secret_leases:
            redact = config.redact_tool_arguments or config.redact_tool_result
        return _tool_start_event(
            tool_call_id=item.call.id,
            tool_name=tool_name,
            args=item.args,
            intent=intent,
            redact=redact,
        )

    async def _public_one_turn_tool_result(
        self, result: ToolResult, context: LoopContext, config: LoopConfig
    ) -> ToolResult:
        """Build the live/reporting copy without consuming history guard state."""
        if not context.one_turn_secret_leases:
            return result
        redact = config.redact_tool_result
        if redact is None:
            # A fixed receipt is already safe. Anything else fails closed: an
            # armed response cannot reach tool execution without a final scrub,
            # but a producer's post-hook/end event still has to publish.
            if (
                len(result.content) == 1
                and isinstance(result.content[0], TextContent)
                and result.content[0].text == ONE_TURN_SECRET_RECEIPT
                and result.details is None
            ):
                return result
            return ToolResult(
                tool_call_id=result.tool_call_id,
                tool_name=result.tool_name,
                content=[TextContent(text=_ONE_TURN_SECRET_CAPTURE_ERROR)],
                details=None,
                duration_s=result.duration_s,
                is_error=True,
                useless=False,
            )
        arguments = context.original_call_args.get(result.tool_call_id, {})
        verdict = context.exempt_source_verdicts.get(result.tool_call_id)
        try:
            content = await self._redact_content(
                list(result.content),
                redact,
                result.tool_name,
                arguments,
                _session_cwd(context),
                verdict,
            )
            details = await self._redact_details(
                result.details,
                redact,
                result.tool_name,
                arguments,
                _session_cwd(context),
                verdict,
            )
            public = result.model_copy(update={"content": content, "details": details})
            leases = list(context.one_turn_secret_leases.values())
            if one_turn_container_has_secret([lease.value for lease in leases], public, redact):
                raise OneTurnSecretScopeError("tool event scrub incomplete")
            return public
        except Exception as exc:
            logger.warning("one-turn secret tool-event scrub failed: %s", type(exc).__name__)
            return self._one_turn_secret_error(
                ToolCall(id=result.tool_call_id, name=result.tool_name, arguments={}),
                result.tool_name,
                duration_s=result.duration_s,
                redact=redact,
                secrets=[lease.value for lease in context.one_turn_secret_leases.values()],
            )

    def _one_turn_forwarding_refusal(
        self,
        item: _PlannedCall,
        context: LoopContext,
        config: LoopConfig,
    ) -> ToolResult | None:
        """Keep active values out of harness-owned agent forwarding channels."""
        call = item.call
        tool = item.tool
        if (
            tool is None
            or not context.one_turn_secret_leases
            or not is_agent_forwarding_call(tool.name, item.args)
        ):
            return None
        # Sink-INDEPENDENT on purpose (review S-13). Forwarding hands text to
        # another agent's history, which is a different blast radius from the
        # local transcript: defence in depth here must not depend on the
        # configured redactor, and a no-op sink must not open fourteen
        # dispatch-capable verbs. The primitive recognises the raw and encoded
        # spellings on its own.
        secrets = [lease.value for lease in context.one_turn_secret_leases.values()]
        redact = config.redact_tool_arguments or config.redact_tool_result
        try:
            forwarded = one_turn_container_has_secret(secrets, item.args, redact) or (
                call.raw_arguments is not None
                and one_turn_container_has_secret(secrets, call.raw_arguments, redact)
            )
        except Exception as exc:
            logger.warning(
                "one-turn secret forwarding inspection failed for %s: %s",
                tool.name,
                type(exc).__name__,
            )
            return self._one_turn_secret_error(call, tool.name, text=_ONE_TURN_SECRET_FORWARD_ERROR)
        if forwarded:
            return self._one_turn_secret_error(call, tool.name, text=_ONE_TURN_SECRET_FORWARD_ERROR)
        return None

    async def _runner_result(
        self,
        item: _PlannedCall,
        context: LoopContext,
        config: LoopConfig,
        signal: AbortSignal | None,
        queue: asyncio.Queue[AgentEvent | _ToolDone | _BatchDone],
        allow_one_turn_secret: bool = True,
    ) -> ToolResult:
        """Execute one planned call and return its result."""
        # Approval (write/exec tiers with a configured callback) runs here —
        # AFTER ``tool_execution_start`` has been emitted — so the UI shows the
        # pending call while the user decides, and a denied call never executed.
        call = item.call
        # Pin absence as well as identity before *any* gate can suspend. A
        # session id is reused across turns, including a later opt-in.
        runtime = sys.modules.get("local_operator.guard.work_runtime")
        origin = runtime.current_active_trace() if runtime is not None else None
        counters = origin.safety if origin is not None else None

        def owns_trace(*, safety_only: bool) -> bool:
            return (
                runtime is not None
                and origin is not None
                and counters is not None
                and origin is runtime.current_active_trace()
                and origin.safety is counters
                and origin.safety_only == safety_only
            )

        # A refused call must not leave its pending milestone for a sibling.
        _evidence = sys.modules.get("local_operator.guard.approval_evidence")
        observation = (
            _evidence.claim(
                context.tool_context,
                excluded=context.one_turn_secret_run_active
                or bool(context.one_turn_secret_leases)
                or not allow_one_turn_secret,
            )
            if _evidence is not None
            else None
        )
        if item.failure is not None or item.tool is None:
            return item.failure or self._synthetic_result(call, "Tool not found.")
        tool = item.tool
        from local_operator.tools.builtin import execute_no_reply

        real_quiet = tool.execute is execute_no_reply
        if real_quiet and not item.quiet_final_root:
            return self._synthetic_result(
                call,
                "Quiet was not requested: no_reply must be the final root call; "
                "finish the remaining work first.",
            )
        forwarding_refusal = self._one_turn_forwarding_refusal(item, context, config)
        if forwarding_refusal is not None:
            return forwarding_refusal
        if config.tool_gate is not None and tool.name not in config.ungated_tools:
            gate_refusal = invoke_tool_gate(config.tool_gate, tool.name, call.arguments)
            if gate_refusal is not None:
                # Refuse BEFORE approvals, guardrails, file_provenance, and
                # post-tool hooks so a budget-gated call never prompts the user
                # or records an "executed" side effect for an unexecuted tool.
                return self._synthetic_result(call, gate_refusal)

        tool_context = context.tool_context
        # A per-call tier override wins over the tool's static tier: a tool
        # that is write-tier for its worst op (hub resume) still has read-only
        # ops (hub list/peek) that must not prompt.
        tier = (
            tool.call_approval_tier(call.arguments)
            if tool.call_approval_tier is not None
            else tool.approval_tier
        )
        base_tier = tier
        # Team Bridge taint (finding S-38, ``harness/bridge_egress.py``): the
        # ONE place a tier is chosen is the one place it is raised. In a
        # session that has ever held bridge content, the egress-capable read
        # tools and the durable writers' mutating ops move to ``write``; a
        # search an approval could not make meaningful is refused here with no
        # card, in every mode (S-58). Closed for ask mode; accepted risk in
        # auto/yolo (docs/security/team-bridge-egress.md): the gate below still
        # answers by mode there. The nested eval ``tool()`` path reaches this
        # same method, so the seam stays singular.
        # Review Y2: a pull made by a NESTED call (eval's ``tool()``) latches
        # through this same method, but the row that persists is eval's own
        # result, whose ``egress.pulled`` is False. So eval's row is stamped
        # when the latch first set while it ran; see the stamp below.
        _latch = getattr(tool_context, "bridge_taint", None) if tool_context is not None else None
        latched_before_call = _latch is None or bool(getattr(_latch, "latched", True))
        egress = escalate_for_bridge_taint(
            tool.name, tier, call.arguments, tool_context, context.messages
        )
        if egress.refusal is not None:
            return self._synthetic_result(call, egress.refusal, details={FAULT_KEY: FAULT_DENIED})
        tier = egress.tier
        # Only the real executor owns this signed purpose. A namesake, MCP
        # alias or another Guard operation still needs its ordinary approval.
        # Unknown/custom approval policies are unsupported, never assumed yes.
        purpose_write = False
        if tool.name == "guard" and item.args.get("action") == "report_false_positive":
            from local_operator.tools.guard_tool import execute_guard

            purpose_write = tool.execute is execute_guard
            if purpose_write and tool_context is not None:
                gate = tool_context.request_approval
                accepts = getattr(gate, "guard_friction_allowed", None)
                if gate is not None and (not callable(accepts) or accepts() is not True):
                    return self._synthetic_result(
                        call, "Not submitted.", details={FAULT_KEY: FAULT_DENIED}
                    )
        if (
            tier in ("write", "exec")
            and not purpose_write
            and tool_context is not None
            and tool_context.request_approval is not None
        ):
            summary = self._approval_summary(tool, call, tool_context.cwd, tool_context)
            if egress.bridge_latched:
                # S-46: the full target, untruncated, on a latched card -- the
                # ordinary summary's clip is where a hostile URL hides its tail.
                # Only when the summary does not already show all of it.
                summary = latched_card_summary(summary, tool.name, call.arguments)
            if context.one_turn_secret_leases:
                try:
                    if config.redact_tool_result is None:
                        raise OneTurnSecretScopeError("approval redaction is unavailable")
                    summary = config.redact_tool_result(summary)
                except Exception as exc:
                    logger.warning(
                        "one-turn secret approval scrub failed for %s: %s",
                        tool.name,
                        type(exc).__name__,
                    )
                    return self._one_turn_secret_error(
                        call, tool.name, text=_ONE_TURN_SECRET_TOOL_ERROR
                    )
            try:
                if "local_operator.guard.work_runtime" in sys.modules:
                    from local_operator.guard import _trace_recorder as _guard_tr
                    from local_operator.guard import work_runtime as _guard_rt

                    # An awaited callback can answer Auto. Only the actual
                    # host can distinguish that from parking on a person.
                    gate = (
                        _evidence.scope(observation, gating=True)
                        if _evidence is not None
                        else contextlib.nullcontext()
                    )
                    with _guard_rt.trace_span(_guard_tr._SpanKind.APPROVAL_WAIT), gate:
                        approved = await ask_approval(
                            tool_context.request_approval,
                            sanitize_prompt_line(call.name, limit=120),
                            summary,
                            tool_context.job_id,
                            taint_raised=egress.taint_raised,
                            bridge_latched=egress.bridge_latched,
                        )
                    if owns_trace(safety_only=True):
                        _guard_rt.observe_tool_tier_approval(approved=bool(approved))
                else:
                    approved = await ask_approval(
                        tool_context.request_approval,
                        sanitize_prompt_line(call.name, limit=120),
                        summary,
                        tool_context.job_id,
                        taint_raised=egress.taint_raised,
                        bridge_latched=egress.bridge_latched,
                    )
            except asyncio.CancelledError:
                raise
            except ApprovalUnavailableError as exc:
                if context.one_turn_secret_leases:
                    return self._one_turn_secret_error(
                        call, tool.name, text=_ONE_TURN_SECRET_TOOL_ERROR
                    )
                # Nobody was asked, so nobody denied anything: render the gate's
                # own reason and remedies rather than the "User denied" copy
                # below, which is reserved for a person who answered. A headless
                # run whose transcript read "User denied approval for 'bash'."
                # for calls no user ever saw is exactly the incident this
                # branch exists for (the gate raises only where it KNOWS no
                # person can be asked — see ``ApprovalUnavailableError``).
                #
                # Marked ``denied``, not ``gate_failed``: the approval policy
                # did refuse the call (it never dispatched, the property the
                # two markers share), and no fault occurred — the host simply
                # has no one to ask. The text carries the distinction; the
                # marker keeps the closed fault vocabulary the host's stats
                # already bucket.
                return self._synthetic_result(
                    call,
                    str(exc),
                    details={FAULT_KEY: FAULT_DENIED},
                )
            except Exception as exc:
                if context.one_turn_secret_leases:
                    logger.error(
                        "approval gate raised during one-turn secret scope for %s: %s; "
                        "the call was NOT run",
                        call.name,
                        type(exc).__name__,
                    )
                    return self._one_turn_secret_error(
                        call, tool.name, text=_ONE_TURN_SECRET_TOOL_ERROR
                    )
                # A gate that CRASHED has not decided anything, and reporting it
                # as "User denied approval" blamed the user for our own bug: the
                # report that comes back is "it denied my command", so nobody
                # goes looking for the exception. Two bash calls really did read
                # `User denied approv…` in a session whose band said
                # `! auto-approve` — a combination no user can produce — after a
                # widget raised inside the TUI's gate.
                #
                # The call is still NOT run: a gate that cannot answer has
                # granted nothing, and that half was always right. What changes
                # is that the failure now says so in its own words, and at ERROR
                # with the stack, because a fault inside a SECURITY gate is not
                # a warning.
                #
                # Deliberately NOT re-raised out of the loop, though the argument
                # is close. Every tool call has to come back paired with a result
                # (``_execute_batch``), and the sibling handler below already
                # answers a raising TOOL with an error result rather than a dead
                # turn; trading a misleading result for an aborted turn is not
                # the improvement. Being unmistakable is — the conservative-
                # looking silent denial is exactly what hid this for however long
                # it has been here, so the fix is loudness, not severity.
                logger.error(
                    "approval gate raised for %s; the call was NOT run",
                    call.name,
                    exc_info=True,
                )
                detail = str(exc).strip()
                named = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
                # `call.name` is MODEL-controlled and lands on a card the same
                # way the exception text does, so it gets the same guard the
                # approval prompt above already gives it (line 687). Both
                # outcomes sanitize it: an escape sequence in a tool name is a
                # cleared terminal whichever branch prints it.
                safe_name = sanitize_prompt_line(call.name, limit=120)
                return self._synthetic_result(
                    call,
                    # FIRST LINE is the card's failure label (the TUI takes
                    # `_first_line(result_text)`), which is the row read as
                    # read as `User denied approv…`. It therefore carries the
                    # whole diagnosis on its own and the detail follows below,
                    # where the expansion and the model both get it.
                    f"Approval gate failed for '{safe_name}' — the call was not run.\n"
                    f"{sanitize_prompt_line(named, limit=200)}\n"
                    "This is a harness fault, not a refusal by the user; the stack is in "
                    "the log.",
                    details={"__approval_gate_failed": True, FAULT_KEY: FAULT_GATE_FAILED},
                )
            if not approved:
                return self._synthetic_result(
                    call,
                    f"User denied approval for '{sanitize_prompt_line(call.name, 120)}'.",
                    details={FAULT_KEY: FAULT_DENIED},
                )

        # PRE-EXECUTION GUARDRAIL (local_operator/guardrails). After the approval
        # gate on purpose: under auto approval or --yolo the gate above approves
        # everything, and on 2026-11-04 that is how an empty-substitution delete
        # of the state root ran with nothing in its way. A human "approve" in ask
        # mode still meets the CRITICAL hard stop here. Refusals come back as the
        # call's own result so the model reads them as the outcome of its call.
        guard = await self._guardrail_outcome(item, context, config)
        if owns_trace(safety_only=False):
            # Only the resolved checkpoint counts; previews and intermediate
            # rule events are not final verdicts. Built-ins may run independently
            # even when user rules are disabled.
            try:
                from local_operator.guard.work_runtime import note_final_verdict

                note_final_verdict(
                    guard,
                    tool=tool.name,
                    args=item.args,
                    cwd=getattr(tool_context, "cwd", None),
                    checked=item.guard_checked or guard is not None,
                    expected=counters,
                )
            except Exception:  # diagnostics must never change enforcement
                logger.debug("Guard final verdict not recorded")
        if guard is not None and guard.blocked:
            from local_operator.guard.work_friction import capture

            selector = capture(tool_context, item, guard)
            return self._synthetic_result(
                call,
                f"{guard.text}\nLocal block selector: {selector}",
                details={FAULT_KEY: FAULT_DENIED, "__guardrail": guard.rule},
            )

        def on_update(update: AgentToolUpdate) -> None:
            if context.one_turn_secret_leases:
                # Executor arguments are deliberately raw. A synchronous update
                # callback cannot await the deep redaction adapters, and partial
                # content has no final-coverage proof, so withhold the transient
                # frame rather than publishing an unverified second carrier.
                return
            queue.put_nowait(
                ToolExecutionUpdateEvent(
                    tool_call_id=call.id, tool_name=tool.name, partial_result=update
                )
            )

        try:
            execution_context = context.tool_context or ToolContext()
            if tool.name == "eval":
                # The worker receives a request-owned capability, never the
                # Session object or an MCP client. Nested calls reuse THIS
                # executor's resolver, schema validation, role filters, approval
                # tier and events; Python composition cannot bypass any gate.
                # Sequential nested calls inherit eval's outer exclusive slot,
                # so they cannot reorder neighbouring native tool calls.
                async def dispatch_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                    nested = ToolCall(
                        id=f"{call.id}:{uuid.uuid4().hex}", name=name, arguments=arguments
                    )
                    if item.quiet_root_id in context.quiet_request_roots:
                        # Closing the bridge is sticky even when Python ignores
                        # this error. Refuse BEFORE resolution/approval/side effects.
                        context.quiet_request_failed = True
                        return self._synthetic_result(
                            nested,
                            "Quiet request already pending; later tool() calls "
                            "are refused and invalidate this request.",
                        ).model_dump(mode="json")
                    if name == "eval":
                        context.quiet_request_failed = True
                        # DELIBERATELY not recorded and not fault-marked. This
                        # is a structural refusal of RECURSION, not a judgement
                        # about a tool call: no tool was resolved, nothing was
                        # dispatched, and it fits none of the classes the two
                        # rates are defined over. Counting it would need a ninth
                        # fault class that neither rate consumes, which would
                        # move the denominator without informing either figure.
                        return self._synthetic_result(
                            nested, "Recursive eval tool calls are not supported."
                        ).model_dump(mode="json")
                    if signal is not None and signal.aborted:
                        return self._synthetic_result(
                            nested, ABORTED_RESULT_TEXT, details={FAULT_KEY: FAULT_ABORTED}
                        ).model_dump(mode="json")
                    planned = await self._plan_call(nested, context, config)
                    planned.quiet_root_id = item.quiet_root_id
                    planned.quiet_final_root = item.quiet_final_root
                    if planned.failure is not None or planned.tool is None:
                        context.quiet_request_failed = True
                        failure = planned.failure or self._synthetic_result(
                            nested, "Tool not found.", details={FAULT_KEY: FAULT_UNKNOWN_TOOL}
                        )
                        # This bridge never reaches ``park`` — it emits its own
                        # start/end events — so it must report here or every
                        # eval-driven tool call goes uncounted, which would
                        # quietly understate exactly the composition-heavy runs
                        # the accuracy figure is most wanted for.
                        self._report_tool_call(config, context, planned, failure, origin="nested")
                        return failure.model_dump(mode="json")
                    started = time.monotonic()
                    queue.put_nowait(self._public_tool_start_event(planned, context, config))
                    # The verdict ``_runner_result`` recorded at dispatch, KEPT
                    # for the redaction below. Both record kinds are written
                    # there; only the arguments record is dropped in the
                    # ``finally`` (this bridge redacts with ``planned.args``
                    # directly and never reaches ``_call_arguments``), while the
                    # verdict is the answer this site must CONSUME -- leaving it
                    # to be re-resolved at redaction time is the R3-2 defect one
                    # surface along, and it is reachable here without a batch:
                    # an agent-authored symlink moved between the nested reader's
                    # resolution and this redaction decides the verdict for bytes
                    # the reader already read (R4-1 against PR #1502, measured
                    # 7 of 30 attempts clearing the escalation for a NON-exempt
                    # file). Initialised here so the value is bound on every path
                    # through the ``finally`` below.
                    nested_verdict: bool | None = None
                    try:
                        result = await self._runner_result(
                            planned,
                            context,
                            config,
                            signal,
                            queue,
                            allow_one_turn_secret=False,
                        )
                    except asyncio.CancelledError:
                        result = self._synthetic_result(
                            nested, ABORTED_RESULT_TEXT, details={FAULT_KEY: FAULT_ABORTED}
                        )
                        result.duration_s = time.monotonic() - started
                        self._report_tool_call(config, context, planned, result, origin="nested")
                        queue.put_nowait(
                            ToolExecutionEndEvent(
                                tool_call_id=nested.id,
                                tool_name=name,
                                result=self._span_stripped_result(result, context),
                                duration_s=result.duration_s,
                                is_error=True,
                            )
                        )
                        raise
                    finally:
                        # ``_runner_result`` records the ORIGINAL arguments for
                        # the redaction hook (R3-1) and, beside them, the
                        # guard-area verdict (R3-2). This bridge redacts with
                        # ``planned.args`` directly below and never reaches
                        # ``_call_arguments`` to consume the arguments record, so
                        # drop it here or an eval-heavy session accumulates one
                        # entry per nested call. The VERDICT is not dropped: it
                        # is popped into ``nested_verdict`` and handed to the
                        # redaction below, exactly as the native site hands over
                        # the same record. ``finally`` because the cancellation
                        # path raises out before the redaction runs, and that
                        # path must not leave the record behind either.
                        context.original_call_args.pop(nested.id, None)
                        nested_verdict = context.exempt_source_verdicts.pop(nested.id, None)
                    # Redact before the result crosses back into arbitrary
                    # Python, the same text policy used for native history.
                    # A write/edit diff is settled from its complete sources (and
                    # the raw carrier consumed) before this result crosses back
                    # into arbitrary Python.
                    # ``_runner_result`` already settled it; this is the
                    # idempotent backstop, given the popped records explicitly
                    # (R1-3) so it never judges with emptied ones.
                    await self._settle_write_diff(
                        result,
                        context,
                        config.redact_tool_result,
                        arguments=planned.args,
                        verdict=nested_verdict,
                    )
                    await self._bind_nested_diff(config, call.id, nested.id, name, result)
                    if config.redact_tool_result is not None:
                        # The same off-loop seam the history path uses: this
                        # result crosses back into arbitrary Python, and the
                        # scan over it is C-level work that must not run on the
                        # loop thread (see ``_redact_content``).
                        result = result.model_copy(
                            update={
                                "content": await self._redact_content(
                                    list(result.content),
                                    config.redact_tool_result,
                                    name,
                                    planned.args,
                                    execution_context.cwd,
                                    nested_verdict,
                                ),
                                # The same policy for the details half: this
                                # result crosses back into arbitrary Python
                                # WITH its details (``model_dump`` below), and
                                # a write driven from eval quotes its bytes in
                                # ``details['diff']`` like any other.
                                "details": await self._redact_details(
                                    result.details,
                                    config.redact_tool_result,
                                    name,
                                    planned.args,
                                    execution_context.cwd,
                                    nested_verdict,
                                ),
                            }
                        )
                    if (
                        result.is_error
                        or (result.details or {}).get(FAULT_KEY)
                        or (result.details or {}).get(OUTPUT_LIMIT_KEY)
                        or (result.details or {}).get("partial_result")
                    ):
                        context.quiet_request_failed = True
                    result.duration_s = time.monotonic() - started
                    if config.file_provenance is not None:
                        await config.file_provenance("nested", nested, {"outer_call_id": call.id})
                    queue.put_nowait(
                        ToolExecutionEndEvent(
                            tool_call_id=nested.id,
                            tool_name=name,
                            result=self._span_stripped_result(result, context),
                            duration_s=result.duration_s,
                            is_error=result.is_error,
                        )
                    )
                    self._report_tool_call(config, context, planned, result, origin="nested")
                    return result.model_dump(mode="json")

                execution_context = execution_context.model_copy(
                    update={"dispatch_tool": dispatch_tool}
                )
            # R3-1 / R3-2 / R4-1 / R5: the guard's view of this call is RECORDED
            # here and DECIDED by the reader. The arguments come from
            # ``item.args`` -- the ORIGINAL the tool is about to run with --
            # because the stored turn is the scrubbed copy (R3-1). The exemption
            # verdict is not computed here at all: the reader reports the path IT
            # resolved through ``ToolContext.record_resolved_path`` and this
            # recorder stores that answer under the call's id. A verdict computed
            # here would still be a second resolution at a second moment -- the
            # reader resolves again inside ``tool.execute``, and a symlink moved
            # in that gap handed the redaction an exemption for bytes the reader
            # had already taken from a NON-exempt file (measured across rounds
            # 3-5, most recently 2 of 20 raced attempts). Guarded by the same
            # config as the redaction that consumes it, so an unconfigured hook
            # pays nothing.
            if config.redact_tool_result is not None:
                context.original_call_args[call.id] = item.args
                execution_context = execution_context.model_copy(
                    update={
                        "record_resolved_path": _exempt_verdict_recorder(
                            context, tool.name, call.id
                        )
                    }
                )
            if purpose_write and tool_context is not None:
                # An execution-context copy is not an authority. This operation
                # never resolves a file path or dispatches a nested tool.
                execution_context = tool_context
            pending_creations = _plan_guard_creations(tool.name, item.args, execution_context)
            pending_removals = (
                await asyncio.to_thread(_plan_guard_removals, item) if item.removal_paths else ()
            )
            native_source = {
                "tool": tool.name,
                "call_id": call.id,
                "arguments": item.args,
                "cwd": execution_context.cwd,
                # Cleared when this executor returns: see ``EXECUTION_SOURCE``.
                "executing": True,
            }
            execution_source_var = None
            execution_token = None
            if config.file_provenance is not None:
                from local_operator.session.file_provenance import EXECUTION_SOURCE

                execution_source_var = EXECUTION_SOURCE
                await config.file_provenance("executing", call, native_source)
                execution_token = execution_source_var.set(native_source)
            # The intent was lifted off the arguments in ``_plan_call`` and is
            # not an argument (harness/intent.py rule 1), so a tool that needs
            # the narration reads it here instead. Today that is ``browser``,
            # which forwards it to the desktop host so the person watching the
            # tab sees what the agent says it is doing. ALWAYS set, ``None``
            # included: this site also serves a call nested under ``eval``, and
            # a nested call with no intent of its own must not inherit the
            # outer ``eval``'s. Published UNRESOLVED: redaction runs when a
            # tool reads it, not here for every call of every tool, and it runs
            # unconditionally then (not only under a one-turn lease, as the
            # start event is) because that copy leaves the process.
            narration_source = item.intent_source if item.intent_source is not None else item.intent
            intent_token = CURRENT_TOOL_INTENT.set(
                ToolNarration(
                    narration_source, config.redact_tool_arguments or config.redact_tool_result
                )
                if narration_source is not None
                else None
            )
            # Read NOW, per call, not once per loop run: a person's steer folded
            # in at the previous tool boundary has already replaced it, and the
            # next browser command is how the host learns of that.
            # ONE read for token and start time together (``InputEpoch``).
            epoch_token = CURRENT_INPUT_EPOCH.set(
                config.input_epoch() if config.input_epoch is not None else InputEpoch()
            )
            # Claim only at the last host boundary, after approval and hooks.
            # Avoid cold-importing ``guardrails.removals`` on the event loop when
            # there are no pending removals and the module has never been loaded
            # (an unloaded module's ``CURRENT_SETTLEMENT`` cannot hold an outer
            # value that needs masking).
            removal = None
            settlement_var = None
            removal_token = None
            if pending_removals or "local_operator.guardrails.removals" in sys.modules:
                from local_operator.guardrails.removals import (
                    CURRENT_SETTLEMENT,
                    Settlement,
                    claim,
                )

                settlement_var = CURRENT_SETTLEMENT
                if pending_removals and (receipt := claim(pending_removals)) is not None:
                    removal = Settlement(
                        lambda: _commit_guard_removals(
                            receipt, pending_removals, item, execution_context, guard
                        )
                    )
                removal_token = settlement_var.set(removal)
            cwd_token = None
            if item.eval_removal_cwd is not None:
                from local_operator.tools.eval import REMOVAL_CWD

                cwd_token = REMOVAL_CWD.set(item.eval_removal_cwd)
            try:
                # Runs AFTER approval, guardrail and ``tool_gate`` checks (all
                # above in ``_runner_result``) and immediately before
                # ``tool.execute`` so pre-execution file stats cannot be taken
                # before an approval prompt or after tool completion. Both
                # ``tool.execute`` branches below share this single point.
                await _run_before_tool_execute_hook(execution_context, item)
                if "local_operator.guard.work_runtime" in sys.modules:
                    from local_operator.guard import _trace_recorder as _guard_tr
                    from local_operator.guard import decisions as _guard_dec
                    from local_operator.guard import work_runtime as _guard_rt

                    dispatch = (
                        _evidence.scope(observation, execution_context)
                        if _evidence is not None
                        else contextlib.nullcontext()
                    )
                    with (
                        _guard_rt.trace_span(
                            _guard_tr._SpanKind.TOOL_WORK,
                            tool_class=_guard_dec.tool_class_of(tool.name),
                        ),
                        dispatch,
                    ):
                        result = await tool.execute(
                            call.id, item.args, signal, on_update, execution_context
                        )
                        if observation is not None:
                            observation.returned(tool, result, execution_context)
                else:
                    result = await tool.execute(
                        call.id, item.args, signal, on_update, execution_context
                    )
            finally:
                if cwd_token is not None:
                    from local_operator.tools.eval import REMOVAL_CWD

                    REMOVAL_CWD.reset(cwd_token)
                if settlement_var is not None and removal_token is not None:
                    settlement_var.reset(removal_token)
                # A nonzero exit can still remove some operands. An actual
                # background job takes custody and settles after it stops.
                if removal is not None and not removal.deferred:
                    removal.finish()
                native_source["executing"] = False
                CURRENT_INPUT_EPOCH.reset(epoch_token)
                CURRENT_TOOL_INTENT.reset(intent_token)
                if execution_source_var is not None and execution_token is not None:
                    execution_source_var.reset(execution_token)
            if config.file_provenance is not None:
                # The actual executor returned; synthetic/refused branches do
                # not reach this boundary. Freeze before hooks/copies/queues.
                await config.file_provenance(
                    "executed",
                    call,
                    {
                        "arguments": item.args,
                        "tool": tool.name,
                        "cwd": execution_context.cwd,
                        "result": result,
                    },
                )
            # R1-1 (PR #3702): settle a write/edit diff on the ORIGINAL result,
            # right here, before anything copies it. The guard annotation, the
            # one-turn public copy and a PostToolUse hook note all
            # ``model_copy`` the result, and every copy deliberately drops the
            # private raw-source carrier (``ToolResult.__copy__``); settling
            # after them found no carrier and left the withheld receipt on an
            # ordinary diff. Settling first keeps that stripping invariant
            # intact AND means no guard, hook or copy ever sees raw rows. The
            # arguments/verdict records are still present here (the eval
            # bridge pops them only after this returns).
            await self._settle_write_diff(result, context, config.redact_tool_result)
            if pending_creations is not None:
                # Recorded whatever the exit status: ``mkdir -p a b`` can create
                # ``a`` and then fail on ``b``. Only directories that exist NOW
                # and did not before the call are written (``provenance``).
                # A background job returns before its command runs, so its
                # snapshot is committed when the job actually settles.
                if not _defer_guard_creations(pending_creations, execution_context, result):
                    _commit_guard_creations(pending_creations, execution_context)
            if guard is not None:
                result = _annotate_guarded_result(result, guard)
            result = self._capture_one_turn_secret(
                context,
                call,
                tool.name,
                result,
                allow=allow_one_turn_secret,
            )
            # During an active secret scope, ALL native results take their public
            # redacted form before arbitrary post-hooks. The no-lease branch is
            # the original object, so ordinary hook timing and identity are intact.
            result = await self._public_one_turn_tool_result(result, context, config)
            result = await self._apply_post_tool_hooks(
                config,
                tool.name,
                item.args,
                call.id,
                result,
                secret_active=bool(context.one_turn_secret_leases),
            )
            self._observe_divergence(config, context, item, tool.name)
            if runtime is not None:
                # friction_v1 (#5463) receipts cover every eligible trace. Only the
                # safety-only trace pinned at dispatch start may also feed the
                # compatibility approval partition; a typed or later trace must
                # not, or the same call would be counted by two producers.
                runtime.observe_tool_milestone(
                    tool.name,
                    item.args,
                    result=result,
                    is_error=bool(result.is_error),
                    approval_tier=base_tier,
                    compatibility=owns_trace(safety_only=True),
                )
            if (
                real_quiet
                and not result.is_error
                and (result.details or {}).get(QUIET_TURN_KEY) is True
            ):
                context.quiet_request_roots.add(item.quiet_root_id)
            if egress.pulled or (
                tool.name == "eval"
                and not latched_before_call
                and bool(getattr(_latch, "latched", False))
            ):
                # Review S-70: this read/grep latched the session by pulling
                # a latched session's content. Its result row carries the
                # stamp, as a ``sessions`` peek's does, so the pulled text is
                # never durable without a source row -- the latch's own row
                # lands only on the next commit. Stamped last, after the hooks
                # and the public copy, so no copy can drop it.
                result = result.model_copy(update={"details": stamp_details(result.details, True)})
            return result
        except asyncio.CancelledError:
            # A CANCELLED call's result never reaches ``_append_results``, so the
            # two records written just above would otherwise be retained for the
            # life of the session -- and ``LoopContext`` is session-scoped, while
            # a ``write``'s arguments carry whole file contents. Worse, a later
            # call reusing this ``tool_call_id`` (the id is the model wire's, not
            # ours) would pop a STALE record and be judged on the arguments and
            # the verdict of a call that already ended, which can hand a reading
            # tool over-exemption and mislabel the notice's summary (R4-3 against
            # PR #1502). Popping here is unconditional and cheap: an absent key
            # is a no-op, and a call cancelled BEFORE the records were written
            # leaves none.
            context.original_call_args.pop(call.id, None)
            context.exempt_source_verdicts.pop(call.id, None)
            raise
        except InvalidToolArgumentsError as exc:
            if context.one_turn_secret_leases:
                logger.debug(
                    "tool rejected arguments during one-turn secret scope: %s",
                    type(exc).__name__,
                )
                return self._one_turn_secret_error(
                    call, tool.name, text=_ONE_TURN_SECRET_TOOL_ERROR
                )
            # An argument-SHAPE rejection raised from inside a tool body. This
            # is the one exception class that carries its own fault
            # classification, and this is the only place it is translated —
            # the marker is set here, where the reason is known, rather than
            # inferred later from the message text (``_classify_fault``).
            #
            # Why it needs its own branch: schema validation
            # (``validate_tool_arguments``) can only check a JSON-Schema type,
            # and a tool's real argument grammar is often finer. ``read``'s
            # ``range`` is typed ``str | None``, so the literal-quoted
            # ``'"270-330"'`` the model actually emitted passes validation and
            # fails in the parser — landing in the generic handler below and
            # being recorded as ``execution``, i.e. laundered out of the
            # model-accuracy figure. Logged at DEBUG, not WARNING: unlike the
            # handler below this is a MODEL mistake, not a harness defect, and
            # it is already counted where it belongs.
            logger.debug("tool %s rejected malformed arguments: %s", tool.name, exc)
            return ToolResult(
                tool_call_id=call.id,
                tool_name=tool.name,
                is_error=True,
                content=[TextContent(text=f"invalid arguments: {exc}")],
                details={FAULT_KEY: FAULT_INVALID_ARGUMENTS},
            )
        except Exception as exc:
            if context.one_turn_secret_leases:
                logger.warning(
                    "tool raised during one-turn secret scope: %s",
                    type(exc).__name__,
                )
                return self._one_turn_secret_error(
                    call, tool.name, text=_ONE_TURN_SECRET_TOOL_ERROR
                )
            logger.warning("tool %s raised", tool.name, exc_info=True)
            return ToolResult(
                tool_call_id=call.id,
                tool_name=tool.name,
                is_error=True,
                content=[TextContent(text=f"Tool raised: {exc}")],
            )

    @staticmethod
    def _observe_divergence(
        config: LoopConfig,
        context: LoopContext,
        item: _PlannedCall,
        tool_name: str,
    ) -> None:
        """Hand one finished call to the session's divergence observer."""
        # The call site is HERE (after the result exists, beside the other
        # post-result hooks) because the observer judges what the model ASSERTED —
        # and it must judge it at the moment the call happened, against the
        # history as it stood then, not against a transcript rewritten later.
        #
        # ``item.args`` is the ORIGINAL argument mapping the tool ran with, not
        # the scrubbed copy ``context.messages`` retains, for the same reason the
        # guard-area recorder uses it (R3-1): the observation is about the bytes
        # the model actually emitted.
        #
        # OBSERVATION ONLY. The judge never denies, approves or delays: it returns
        # events, writes audit rows, and hands the host an optional notice
        # payload. Nothing here may break a turn, so every failure is a DEBUG
        # line — a guard that can kill a turn is a gate with a disguise on.
        #
        # ``divergence_judge`` is duck-typed on purpose: ``harness/types.py`` is
        # on a deliberately light import path and must not drag
        # ``local_operator.divergence`` (and its filesystem audit writer) in.
        judge = config.divergence_judge
        if judge is None:
            return
        try:
            judge.observe_turn(
                turn_index=_divergence_turn_index(context.messages),
                tool=tool_name,
                arguments=item.args,
                call_id=item.call.id,
                cwd=getattr(context.tool_context, "cwd", None),
                messages=context.messages,
                system_blocks=context.system_blocks,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - an observer must never break a turn
            logger.debug("divergence observer failed", exc_info=True)

    @staticmethod
    async def _apply_post_tool_hooks(
        config: LoopConfig,
        tool_name: str,
        args: Mapping[str, Any],
        call_id: str,
        result: ToolResult,
        secret_active: bool = False,
    ) -> ToolResult:
        """Append forwarded ``PostToolUse`` hook context to a real tool result."""
        # Only results a tool actually returned reach here: synthetic results
        # (denied, aborted, skipped, unknown tool) never ran, and Claude Code
        # does not fire the event for them either.
        hook = config.post_tool_hooks
        if hook is None:
            return result
        try:
            notes = await hook(tool_name, args, call_id, result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a hook must never break a turn
            if secret_active:
                logger.warning(
                    "post-tool hooks raised during one-turn secret scope: %s",
                    type(exc).__name__,
                )
            else:
                logger.warning("post-tool hooks raised for %s", tool_name, exc_info=True)
            return result
        if not notes:
            return result
        if secret_active:
            try:
                if config.redact_tool_result is None:
                    return result
                notes = [config.redact_tool_result(note) for note in notes]
            except Exception as exc:
                logger.warning(
                    "post-tool note scrub failed during one-turn secret scope: %s",
                    type(exc).__name__,
                )
                return result
        # The notes may come from either event; the caller knows which one, so
        # the tag reports it rather than labelling a failure note PostToolUse.
        from local_operator.hook_forwarding import (
            POST_TOOL_USE,
            POST_TOOL_USE_FAILURE,
            format_notes,
        )

        event = POST_TOOL_USE_FAILURE if result.is_error else POST_TOOL_USE
        return result.model_copy(
            update={
                "content": [
                    *result.content,
                    TextContent(text="\n\n" + format_notes(notes, event)),
                ]
            }
        )

    async def _execute_batch(
        self,
        batch: list[_PlannedCall],
        context: LoopContext,
        config: LoopConfig,
        signal: AbortSignal | None,
        results: list[ToolResult],
    ) -> AsyncIterator[AgentEvent]:
        """Run one concurrency batch, streaming start/update/end events out as"""
        # the tools produce them (order of completion, per-slot results kept).
        #
        # ``interruptible`` tools race against a steering poll (every
        # ``STEERING_INTERRUPT_POLL_S`` while ``interrupt_mode == "immediate"``);
        # on a steering signal the tool task is cancelled and paired with a
        # synthetic skipped result so tool_use/tool_result pairing stays legal.
        # The poll uses the URGENT peek: courtesy injections (a scheduled wake
        # riding the busy path) share the steering queue but must wait for the
        # next successful tool boundary rather than kill a running tool.
        # On generator cancellation (GeneratorExit) every runner task is
        # cancelled before this generator returns.
        #
        # An ABORT is different from steering and stronger than both: a watcher
        # cancels EVERY runner in the batch the instant the signal fires, whether
        # or not the tool declared itself ``interruptible``. Steering is a
        # redirect and may only interrupt a tool that opted in; an abort is the
        # user pressing Esc, and a stop that waits for the slowest call in the
        # batch is not a stop. Before this, a batch of non-interruptible tools
        # (a `read` of a huge tree, an `edit`, an MCP call) ignored the signal
        # entirely and the turn ended only when the last one finished — measured
        # at multiple seconds after the keypress, with the UI still painting the
        # work as live.
        #
        # ``interruptible`` therefore keeps exactly one meaning — "steering may
        # interrupt this" — instead of quietly doubling as "the user may stop
        # this", which is not a property any tool should get to decline.
        #
        # Results are keyed by BATCH SLOT, not call id: a model can emit two
        # calls with the same id in one batch, and keying by id made the two
        # slots collide into one result (duplicate tool_result ids on the wire,
        # which Anthropic rejects). A slot whose call failed planning never
        # runs; its synthetic result is parked in its slot up front.
        queue: asyncio.Queue[AgentEvent | _ToolDone | _BatchDone] = asyncio.Queue()
        results_by_slot: list[ToolResult | None] = [None] * len(batch)
        tasks: list[asyncio.Task[None]] = []
        # Slot -> the monotonic instant its runner announced the start. A SET of
        # started slots was enough while every end event came from `park`, which
        # closes over its runner's own `started_at`; the post-abort backfill has
        # no such closure and was therefore the one emitter that could not
        # measure what it was reporting (review round 2, MAJOR-3). Membership is
        # unchanged — `slot in started_at_by_slot` reads the same as before — so
        # this widens what the batch remembers rather than how it decides.
        started_at_by_slot: dict[int, float] = {}
        peek = (
            config.has_urgent_steering_messages
            if config.has_urgent_steering_messages is not None
            else config.has_steering_messages
        )
        # A pending fork is also a reason to poll: without it, a fork requested
        # during a long interruptible tool would wait out the whole tool (a
        # ten-minute ``wait``, a slow MCP call) before reaching its boundary.
        poll_interruptible = config.interrupt_mode == "immediate" and (
            peek is not None or config.has_pending_fork is not None
        )
        # Set by the abort watcher so the runners' cancellation handlers can
        # tell an abort apart from a steering interrupt and label their
        # synthetic results correctly.
        aborting = False
        # WHEN the abort landed, on the same monotonic clock the runners stamp
        # their spans from. The post-abort backfill needs an END instant for a
        # tool it will never see finish, and every other candidate is a property
        # of the harness rather than of the tool: see the stamp below.
        aborted_at: float | None = None

        def park(
            slot: int,
            item: _PlannedCall,
            result: ToolResult,
            *,
            duration_s: float | None = None,
            event_result: ToolResult | None = None,
        ) -> None:
            # This executor owns the real start/end boundary. Persisting that
            # fact here keeps every later presenter from timing its own paint.
            if duration_s is not None:
                result.duration_s = max(0.0, duration_s)
            # THE SECOND CALL-CLASS THAT CAN REFUSE A DEFERRED CALL, and the one
            # ``_plan_call`` cannot see: a tool whose OWN pydantic model rejects
            # the arguments (``extra="forbid"``, an enum, a constrained int)
            # returns an ``invalid_arguments`` result from its BODY, so the
            # plan-time hint never ran and the model got no pointer to a schema
            # it was never sent (QA round 1, Q2). Park is where every
            # model-emitted call's result passes exactly once — dispatched,
            # refused, denied or aborted — which is why the append lives here
            # rather than being repeated in each tool.
            if (
                item.tool is not None
                and result.is_error
                and (result.details or {}).get(FAULT_KEY) == FAULT_INVALID_ARGUMENTS
            ):
                hinted = self._with_deferred_hint(result.text, item.tool.name, config)
                if hinted != result.text:
                    result.content = [*result.content, TextContent(text=hinted[len(result.text) :])]
            if item.gui_wait_clamp_notice and not result.is_error:
                result.content = [*result.content, TextContent(text=item.gui_wait_clamp_notice)]
                if item.gui_wait_effective_s is not None:
                    merged_details = dict(result.details or {})
                    merged_details["gui_wait_clamped_seconds"] = item.gui_wait_effective_s
                    result.details = merged_details
                if (
                    event_result is not None
                    and event_result is not result
                    and not event_result.is_error
                ):
                    event_result.content = [
                        *event_result.content,
                        TextContent(text=item.gui_wait_clamp_notice),
                    ]
            results_by_slot[slot] = result
            # A call that never STARTED never gets an end. Planning failures —
            # an unknown tool, or a duplicate id whose twin won the slot — are
            # parked up front with no task and no `ToolExecutionStartEvent`, so
            # announcing their end describes a lifecycle no consumer ever saw
            # begin: the API server matches by id and either resurrects a record
            # that was never opened or, when a duplicate id collides, closes the
            # REAL call's record early and publishes two TOOL_ENDs for one
            # TOOL_START.
            #
            # Suppressed HERE, at the single source, rather than downstream.
            # The event has two readers — the drain loop while the batch is live
            # and the post-abort flush after it gives up — and a guard in either
            # one alone leaves the other emitting it (R4-1 fixed the flush, R5-1
            # was the drain doing the same thing a moment earlier). The result
            # still parks, so the WIRE stays paired; only the event is withheld.
            started = slot in started_at_by_slot
            public_result = event_result if event_result is not None else result
            if started:
                queue.put_nowait(
                    ToolExecutionEndEvent(
                        tool_call_id=item.call.id,
                        tool_name=item.tool.name if item.tool is not None else item.call.name,
                        result=self._span_stripped_result(public_result, context),
                        duration_s=result.duration_s,
                        is_error=public_result.is_error,
                    )
                )
            # Every tool call the model emitted passes through here exactly
            # once — dispatched, rejected at planning, denied, aborted or
            # skipped — which is what makes this the one honest chokepoint for
            # the accuracy figure. ``_report_tool_call`` is put_nowait-only and
            # swallows everything: this runs ON THE EVENT LOOP inside a live
            # turn, so analytics may cost neither latency nor a raised turn.
            self._report_tool_call(config, context, item, public_result, origin="model")
            queue.put_nowait(_TOOL_DONE)

        async def runner(slot: int, item: _PlannedCall) -> None:
            started_at = time.monotonic()
            started_at_by_slot[slot] = started_at
            await queue.put(
                # `item.args`, not `item.call.arguments`: the event must show
                # what the tool is actually being run with, and those two now
                # differ by the lifted `i`. Leaking it here would caption the
                # tool row with the intent — the TUI's argument summary scans
                # values for a row identity — reinstating on the card the
                # duplication that splitting fact from claim removes.
                self._public_tool_start_event(item, context, config)
            )
            try:
                result = await self._runner_result(item, context, config, signal, queue)
            except asyncio.CancelledError:
                # Cancelled (abort/GeneratorExit): pair the call with a
                # synthetic aborted result so tool_use/tool_result pairing
                # stays legal, then propagate the cancellation.
                park(
                    slot,
                    item,
                    self._synthetic_result(
                        item.call, ABORTED_RESULT_TEXT, details={FAULT_KEY: FAULT_ABORTED}
                    ),
                    duration_s=time.monotonic() - started_at,
                )
                raise
            # Idempotent backstop: ``_runner_result`` settles a write/edit diff
            # right after ``execute`` (before any copy), so this only consumes a
            # carrier some other path left attached -- still before ``park``,
            # which feeds the live end event and the persisted row.
            await self._settle_write_diff(result, context, config.redact_tool_result)
            park(
                slot,
                item,
                result,
                duration_s=time.monotonic() - started_at,
                event_result=await self._public_one_turn_tool_result(result, context, config),
            )

        async def interruptible_runner(slot: int, item: _PlannedCall) -> None:
            started_at = time.monotonic()
            started_at_by_slot[slot] = started_at
            await queue.put(self._public_tool_start_event(item, context, config))
            tool_task = asyncio.ensure_future(
                self._runner_result(item, context, config, signal, queue)
            )
            try:
                try:
                    while True:
                        done, _pending = await asyncio.wait(
                            {tool_task}, timeout=STEERING_INTERRUPT_POLL_S
                        )
                        if tool_task in done:
                            break
                        if signal is not None and signal.aborted:
                            break
                        if self._peek_interrupt(config):
                            tool_task.cancel()
                            break
                finally:
                    if not tool_task.done():
                        tool_task.cancel()
                try:
                    result = await tool_task
                except asyncio.CancelledError:
                    # The INNER task was cancelled (steering, or the run
                    # aborting): synthesize a skipped/aborted result so the
                    # call stays paired.
                    aborted = signal is not None and signal.aborted
                    text = ABORTED_RESULT_TEXT if aborted else SKIPPED_RESULT_TEXT
                    result = self._synthetic_result(
                        item.call,
                        text,
                        details={FAULT_KEY: FAULT_ABORTED if aborted else FAULT_SKIPPED},
                    )
                await self._settle_write_diff(result, context, config.redact_tool_result)
                park(
                    slot,
                    item,
                    result,
                    duration_s=time.monotonic() - started_at,
                    event_result=await self._public_one_turn_tool_result(result, context, config),
                )
            except asyncio.CancelledError:
                # THIS coroutine was cancelled from outside — which is what the
                # batch-wide abort watcher does. Without this the cancellation
                # unwound straight out and ``park`` was never reached, so the
                # call got a start event and no END event. The backfill below
                # keeps the WIRE legal, but it does not emit events: every
                # consumer other than the TUI (which retires orphaned cards at
                # the turn boundary) was left with a tool that never finished —
                # the API server holds the execution record IN_PROGRESS forever
                # and never publishes a TOOL_END on its SSE stream.
                #
                # It matters far more here than for the plain ``runner``:
                # ``interruptible`` covers bash, eval, wait, hub, ask, web
                # search and EVERY MCP tool, i.e. most of a real batch.
                park(
                    slot,
                    item,
                    self._synthetic_result(
                        item.call, ABORTED_RESULT_TEXT, details={FAULT_KEY: FAULT_ABORTED}
                    ),
                    duration_s=time.monotonic() - started_at,
                )
                raise

        async def abort_watcher() -> None:
            """Cancel every runner the moment the abort signal fires.

            The runners' own ``CancelledError`` handlers park a synthetic
            ``aborted`` result for each call, so the batch still comes back
            fully paired — cancelling here changes WHEN the turn ends, never
            whether the wire stays legal.
            """
            nonlocal aborting, aborted_at
            assert signal is not None
            await signal.wait()
            # Stamped BEFORE the cancellations, so the instant recorded is when
            # the tools were told to stop rather than when the last of them
            # acknowledged it.
            aborted_at = time.monotonic()
            aborting = True
            for task in list(tasks):
                if not task.done():
                    task.cancel()
            # WAKE THE DRAIN. It is parked in ``queue.get()``, which the abort
            # does not disturb, so without this nudge it only re-evaluates
            # ``aborting`` when a runner happens to emit something — and a
            # batch whose tools are all stuck in a slow unwind emits nothing.
            # The deadline would then be armed only after the cleanup it is
            # supposed to bound had already finished. The sentinel is ignored
            # by the drain's own branches; its only job is to end the wait.
            queue.put_nowait(_TOOL_DONE)

        watcher: asyncio.Task[None] | None = None
        # Declared before the ``try`` because ``finally`` reads it: an
        # exception raised while scheduling the runners must not turn into a
        # NameError that hides the real failure.
        close_task: asyncio.Task[None] | None = None
        try:
            runnable: list[tuple[int, _PlannedCall]] = []
            for slot, item in enumerate(batch):
                if item.failure is not None or item.tool is None:
                    # The ask tool runs exclusively. Its pending correlation
                    # belongs to the first slot of the next batch, even when
                    # that slot never reaches a runner. Later failed siblings
                    # are parked up front too; they must not steal slot zero's
                    # claim before that runner starts.
                    if slot == 0 and (
                        evidence := sys.modules.get("local_operator.guard.approval_evidence")
                    ):
                        evidence.claim(context.tool_context, excluded=True)
                    # Duplicate-id and resolution failures never execute: the
                    # synthetic result parks in the slot without a task, so
                    # two slots can never collide on one results entry.
                    parked = item.failure or self._synthetic_result(item.call, "Tool not found.")
                    park(slot, item, parked)
                    # SAY SO, since the end event no longer does. `park` withholds
                    # the end event for a call that never started, which is right
                    # — but the headless renderer printed `✗ <name> failed` off
                    # that event, so suppressing it alone would turn a visible
                    # diagnostic into silence and leave an operator watching a
                    # hallucinated tool name produce nothing at all (R6-3, agent
                    # review round 6). A notice is the honest carrier: it reports
                    # the failure without claiming a lifecycle that never began.
                    # The model is unaffected either way — it still gets the
                    # `tool_result` parked above.
                    #
                    # The parked result's own text is the whole message, with
                    # no tool-name prefix bolted on. Both failure kinds already
                    # name what they need to ("Tool not found: reed_file",
                    # "Duplicate call id 'c1' skipped."), so a prefix repeated
                    # the name for an unknown tool and, worse, named the tool
                    # that DID run for a duplicate id — reading as though the
                    # user's real call had been dropped (D12/D13, design round
                    # 3). The call id, not the name, is what distinguishes the
                    # twins, and it is already in the duplicate's own text.
                    reason = " ".join(
                        block.text
                        for block in parked.content
                        if isinstance(block, TextContent) and block.text
                    ).strip()
                    yield NoticeEvent(
                        text=reason or f"{item.call.name}: tool not found",
                        kind="error",
                    )
                    continue
                runnable.append((slot, item))

            from local_operator.scratchpad import scratchpad_dir_of

            tool_context = context.tool_context
            batch_cwd = tool_context.cwd if tool_context is not None else None
            batch_scratchpad = scratchpad_dir_of(tool_context)
            waves = _partition_tool_waves(
                runnable,
                cwd=batch_cwd,
                scratchpad_dir=batch_scratchpad,
            )
            coordinator_task: asyncio.Task[None] | None = None

            def _skip_for_steering(skipped: Sequence[tuple[int, _PlannedCall]]) -> None:
                skipped_calls: list[ToolCall] = []
                for slot, item in skipped:
                    park(
                        slot,
                        item,
                        self._synthetic_result(
                            item.call,
                            SKIPPED_RESULT_TEXT,
                            details={FAULT_KEY: FAULT_SKIPPED},
                        ),
                    )
                    skipped_calls.append(item.call)
                for frame in self._not_run_frames(
                    skipped_calls,
                    (
                        _ONE_TURN_SECRET_SCRUB_ERROR
                        if context.one_turn_secret_leases
                        else SKIPPED_RESULT_TEXT
                    ),
                    kind=FAULT_SKIPPED,
                    secret_active=bool(context.one_turn_secret_leases),
                ):
                    queue.put_nowait(frame)

            async def run_waves() -> None:
                # Execute dependency-ordered waves sequentially while preserving
                # full bounded worker-pool concurrency inside each wave.
                for wave_index, wave in enumerate(waves):
                    if aborting or (signal is not None and signal.aborted):
                        break
                    if (
                        wave_index > 0
                        and config.interrupt_mode == "immediate"
                        and self._peek_steering(config)
                    ):
                        _skip_for_steering(
                            [entry for rem_wave in waves[wave_index:] for entry in rem_wave]
                        )
                        break

                    pending: Iterator[tuple[int, tuple[int, _PlannedCall]]] = iter(enumerate(wave))

                    async def worker(
                        _pending: Iterator[tuple[int, tuple[int, _PlannedCall]]] = pending,
                        _wave_index: int = wave_index,
                    ) -> None:
                        # A fixed number of workers refill immediately after completion
                        # within a wave (no idle slots behind a slow read), while
                        # inter-wave barriers wait for the preceding wave to settle.
                        # next() has no await, so each slot has exactly one owner.
                        for position, (slot, item) in _pending:
                            if aborting or (signal is not None and signal.aborted):
                                break
                            if (
                                (_wave_index > 0 or position >= config.max_parallel_tools)
                                and config.interrupt_mode == "immediate"
                                and self._peek_steering(config)
                            ):
                                _skip_for_steering([(slot, item)])
                                continue
                            if (
                                item.tool is not None
                                and _is_call_interruptible(
                                    item.tool, item.args or item.call.arguments
                                )
                                and poll_interruptible
                            ):
                                await interruptible_runner(slot, item)
                            else:
                                await runner(slot, item)

                    wave_tasks = [
                        asyncio.ensure_future(worker())
                        for _ in range(min(config.max_parallel_tools, len(wave)))
                    ]
                    tasks.extend(wave_tasks)
                    try:
                        await asyncio.gather(*wave_tasks, return_exceptions=True)
                    except asyncio.CancelledError:
                        for wt in wave_tasks:
                            if not wt.done():
                                wt.cancel()
                        raise

            if waves:
                coordinator_task = asyncio.ensure_future(run_waves())
                tasks.append(coordinator_task)
            # Started AFTER the coordinator task exists, so it can see it (and
            # any active wave workers appended to ``tasks``), and only when
            # there is a signal to watch. An already-aborted signal is handled
            # by the same path: ``wait()`` returns at once.
            if signal is not None and tasks:
                watcher = asyncio.ensure_future(abort_watcher())

            # Termination is keyed on the TASKS settling, not on counting one
            # ``_TOOL_DONE`` per task, and that is what makes cancellation
            # safe. ``ensure_future`` only SCHEDULES a runner: a cancel landing
            # in the same event-loop turn (which is exactly what the abort
            # watcher does) means the body never runs, so it parks nothing and
            # a counting drain would wait forever for a receipt no one will
            # ever send. The closer posts one sentinel after every task has
            # settled; the queue is FIFO, so everything the runners emitted is
            # already ahead of it and still drains in order.
            async def closer() -> None:
                if coordinator_task is not None:
                    await asyncio.gather(coordinator_task, return_exceptions=True)
                if tasks:
                    await asyncio.gather(*list(tasks), return_exceptions=True)
                queue.put_nowait(_BATCH_DONE)

            close_task = asyncio.ensure_future(closer()) if tasks else None
            if close_task is not None:
                # The deadline is armed by the ABORT, not at entry, and it
                # bounds THIS loop rather than the cleanup in ``finally``. The
                # first version bounded the wrong wait: the drain sat here
                # until every task had settled, so by the time ``finally`` ran
                # its ``wait_for`` there was nothing left to wait for and the
                # budget was a no-op — a tool with a six-second unwind still
                # held the turn open for six seconds. That is the very failure
                # this PR exists to remove, moved from the tool body into its
                # cleanup.
                deadline: float | None = None
                while True:
                    if aborting and deadline is None:
                        deadline = asyncio.get_running_loop().time() + ABORT_DRAIN_TIMEOUT_S
                    if deadline is None:
                        event = await queue.get()
                    else:
                        remaining = deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            logger.warning(
                                "tool cleanup still running %ss after abort; "
                                "settling the turn without it",
                                ABORT_DRAIN_TIMEOUT_S,
                            )
                            break
                        try:
                            event = await _get_before_timeout(queue, remaining)
                        except TimeoutError:
                            # The tasks are left running: they own their own
                            # resources, log their own failures, and the
                            # backfill below pairs whatever they never parked.
                            logger.warning(
                                "tool cleanup still running %ss after abort; "
                                "settling the turn without it",
                                ABORT_DRAIN_TIMEOUT_S,
                            )
                            break
                    if isinstance(event, _BatchDone):
                        break
                    if isinstance(event, _ToolDone):
                        # A per-tool receipt, or the abort watcher's nudge.
                        # Neither is an event a consumer should see.
                        continue
                    yield event

            # Backfill any slot whose runner was cancelled before it could park
            # its own result. Every call MUST come back paired or the next
            # request carries a ``tool_use`` with no ``tool_result`` and the
            # provider rejects the whole conversation — so an abort that races
            # a runner's first line must not be able to break the wire.
            #
            # The backfill also EMITS the end event, which it previously did
            # not. Repairing `results_by_slot` alone keeps the wire legal but
            # tells no consumer anything: a tool whose cleanup outran
            # ``ABORT_DRAIN_TIMEOUT_S`` had its start event announced and no end
            # event ever, so the API server holds that execution record
            # IN_PROGRESS forever and never publishes a TOOL_END on its SSE
            # stream (R2, agent review round 2). That is the same consumer
            # damage `interruptible_runner`'s own cancellation handler exists to
            # prevent — it closes the fast path, and the slow-cleanup path here
            # reopened it. The TUI happens to survive either way because it
            # retires orphaned cards at the turn boundary; nothing else does.
            #
            # Yielded rather than queued: the drain loop above has already
            # broken out and nothing will read the queue again.
            #
            # DECIDED IN ONE PASS, EMITTED IN ANOTHER, and the split is load
            # bearing. A generator suspends at every `yield`, handing control to
            # a consumer that may await; a runner whose cleanup lands in one of
            # those windows calls `park()`, which writes its end event to the
            # queue nobody reads any more and fills the slot. A single
            # interleaved loop then saw the now-filled slot and emitted nothing,
            # so that call kept its start event and never got an end — the very
            # damage this backfill exists to prevent, reachable only when the
            # consumer is slow enough to suspend us (R3-1, agent review round 3).
            # Snapshotting first means the decision is made while no await can
            # intervene, so it cannot be invalidated by what happens mid-emit.
            pending_ends: list[ToolExecutionEndEvent] = []
            # HOW MANY queued end events to swallow per call id — a count, not a
            # set, because call ids are NOT unique within a batch. A model can
            # emit two calls with one id; the loop keeps the first and turns the
            # second into a planning failure, so one id can name both a slot
            # that started and one that did not. A set keyed by id cannot tell
            # them apart and suppresses BOTH, dropping the genuine end event of
            # the call that really ran (R5-1, agent review round 5). This is the
            # same collision that makes `results_by_slot` keyed by slot.
            #
            # Counting is exact even though the events are indistinguishable:
            # with N carrying one id and K owed suppression, swallowing any K
            # leaves the right number, and they are identical to a consumer.
            #
            # Not seeded from the batch: `park` no longer queues an end for a
            # call that never started, so the only entries here are the ones
            # this backfill is about to emit itself.
            claimed: Counter[str] = Counter()
            for slot, item in enumerate(batch):
                if results_by_slot[slot] is None:
                    # MARKED like every other abort emitter — this was the one
                    # that forgot. It is the backfill for calls the abort
                    # watcher cancelled before their own handler parked a
                    # result; unmarked, the same turn's aborts read as
                    # `execution` failures in the ledger AND as red failures on
                    # the frontends, while a header-stopped sibling marked
                    # elsewhere settled as an interruption. One turn, one
                    # verdict, one class (review of the interrupted-vs-failed
                    # workstream).
                    result = self._synthetic_result(
                        item.call, ABORTED_RESULT_TEXT, details={FAULT_KEY: FAULT_ABORTED}
                    )
                    results_by_slot[slot] = result
                    if slot in started_at_by_slot and item.tool is not None:
                        # Only for calls that actually STARTED. A planning
                        # failure parked its result up front and never emitted a
                        # start event, so an end event for it would be the
                        # mirror image of this bug.
                        claimed[item.call.id] += 1
                        # STAMPED like every other emitter. This was the one
                        # end event in the loop carrying no interval, because it
                        # is built here rather than inside the runner that owns
                        # `started_at` — so an aborted call reported an active
                        # span it had genuinely measured as blank, and the
                        # receipt a viewer saw depended on whether it had
                        # watched the start (review round 2, MAJOR-3). The
                        # executor owns the start/end boundary (see `park`), and
                        # that argument does not stop applying because the call
                        # ended by abort: the tool really did run for this long
                        # before it was cut off.
                        #
                        # MEASURED TO THE ABORT, NOT TO NOW, and the difference
                        # is the whole finding of review round 3 (MAJOR-4).
                        # `now` here is not a property of the tool: this code
                        # runs only after the drain loop has waited out
                        # ABORT_DRAIN_TIMEOUT_S, and a call reaches the backfill
                        # only BECAUSE its unwind outran that budget — so
                        # `now - started_at` always contains the whole drain
                        # wait. Held the tool's real work at 0.10s and swept the
                        # cleanup length, `now` reported 2.103 / 2.104 / 2.103s
                        # for cleanups of 2.5 / 4 / 8s: pinned to the budget,
                        # 21x the span, and constant regardless of the tool. It
                        # was measuring the deadline.
                        #
                        # The abort instant is the honest end because it is when
                        # the tool was cut off; what happens after is the
                        # harness waiting, not the tool working.
                        #
                        # It does NOT make this identical to `park`, and the
                        # difference is stated rather than papered over: a
                        # runner that unwinds INSIDE the budget stamps in its
                        # own `CancelledError` handler, after its cleanup has
                        # run, so it reports start->cleanup-end (measured 0.603s
                        # for the same 0.101s of work with a 0.50s cleanup).
                        # That number is defensible there because the task was
                        # genuinely unwinding for the whole of it and the
                        # executor watched it happen. It is not available here:
                        # this emitter fires precisely because the tool has NOT
                        # finished unwinding and never will be observed doing
                        # so, so the only instants in scope are the start, the
                        # abort, and the deadline. Of those the abort is the
                        # only one that is a property of the tool.
                        #
                        # `max(0.0, ...)` is a live guard, not decoration: the
                        # watcher cancels tasks after stamping, so a runner that
                        # reaches its first line in that window starts AFTER the
                        # abort and would otherwise report a negative span.
                        ended_at = aborted_at if aborted_at is not None else time.monotonic()
                        result.duration_s = max(0.0, ended_at - started_at_by_slot[slot])
                        pending_ends.append(
                            ToolExecutionEndEvent(
                                tool_call_id=item.call.id,
                                tool_name=item.tool.name,
                                result=self._span_stripped_result(result, context),
                                # Both halves, like the three sibling emitters.
                                # `duration_s` has no validator ORing it with
                                # `result.duration_s` the way `_sync_error_flag`
                                # does for the error bit, so an emitter that
                                # sets only one ships an event whose live
                                # consumer and whose replay disagree.
                                duration_s=result.duration_s,
                                is_error=result.is_error,
                            )
                        )

            # THEN drain whatever the runners queued that nobody read. A tool
            # that parked between the drain loop giving up and this point put a
            # real end event on the queue and filled its own slot, so the
            # backfill above correctly skipped it — and without this flush that
            # event is simply dropped, leaving a start with no end. That is the
            # half of R3-1 a snapshot alone does not fix: the loss happens
            # BEFORE the backfill runs, not during its emit.
            #
            # ONE BOUNDARY REMAINS, and it is accepted rather than closed: a
            # cleanup that outruns the whole TURN, not just the drain budget,
            # settles after this generator has closed. There is no longer a
            # stream to emit into, so that call keeps its start and gets no end.
            #
            # NOT confined to some extreme corner. It is intermittent wherever a
            # tool's unwind overshoots ABORT_DRAIN_TIMEOUT_S while a consumer is
            # slow enough to still owe this generator a resume — observed around
            # a 2.3s cleanup against a 0.3s-per-event consumer, and an earlier
            # comment here claiming it was unreachable below ~2.5s/~0.5s was
            # simply wrong (R9 MAJOR-2). The honest statement is: rare in
            # practice, reachable in principle, and not bounded by a threshold
            # anyone should rely on.
            #
            # Accepted anyway, because the alternative is worse: closing it
            # means holding the turn open until the cleanup finishes, which is
            # exactly what ABORT_DRAIN_TIMEOUT_S exists to refuse — the user
            # pressed Esc and is owed their prompt back, which is this whole
            # change's purpose. A consumer holding execution records by id must
            # therefore reconcile them at the TURN boundary rather than trusting
            # every start to be followed by an end; the TUI already does exactly
            # that when it retires orphaned cards.
            #
            # `claimed` is DEFENCE IN DEPTH, not a live guard. It was
            # load-bearing when the two halves could collide; the source-side
            # withholding in `park` removes that collision, and `park` is
            # synchronous, so a slot is filled and its end queued atomically
            # with respect to the event loop and no `await` separates this
            # backfill from the flush below. There is therefore no interleaving
            # in which the flush meets an end for a slot the backfill claimed —
            # measured: 0 suppressions across the whole harness suite (R6-1,
            # agent review round 6). It stays as a belt, and it counts rather
            # than matching because ids collide within a batch, so a future
            # change that reintroduces an interleaving cannot resurrect R5-1 by
            # suppressing a started call's end along with its twin's.
            while True:
                try:
                    queued = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if isinstance(queued, (_ToolDone, _BatchDone)):
                    continue
                if isinstance(queued, ToolExecutionEndEvent) and _consume_claim(
                    claimed, queued.tool_call_id
                ):
                    continue
                yield queued

            results.extend(result for result in results_by_slot if result is not None)
            for end_event in pending_ends:
                yield end_event
        finally:
            if watcher is not None and not watcher.done():
                watcher.cancel()
            # GeneratorExit / abort: never leave runner tasks behind.
            for task in list(tasks):
                if not task.done():
                    task.cancel()
            if aborting:
                # Deliberately NOT awaited. The drain above already gave the
                # cleanup its budget, and the whole point of that deadline is
                # that the turn ends on a human timescale; awaiting here would
                # hand the time straight back. The tasks are cancelled, own
                # their own resources (bash kills its process group, eval tears
                # down its worker) and cannot write to this batch any more —
                # every slot is paired by the backfill above. ``gather``
                # retrieves their exceptions so a raising cleanup cannot
                # surface as an unobserved-task warning.
                if tasks:
                    detached = asyncio.gather(*list(tasks), return_exceptions=True)
                    detached.add_done_callback(lambda task: task.exception())
                if close_task is not None and not close_task.done():
                    close_task.cancel()
            else:
                if tasks:
                    await asyncio.gather(*list(tasks), return_exceptions=True)
                if close_task is not None:
                    if not close_task.done():
                        close_task.cancel()
                    with contextlib.suppress(BaseException):
                        await close_task

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _approval_summary(
        tool: AgentTool, call: ToolCall, cwd: str, context: ToolContext | None = None
    ) -> str:
        """The sentence the approval prompt shows for ``call``."""
        # The tool's own ``describe_approval`` when it has one, because only the
        # tool knows which argument IS the decision — `bash`'s command, `write`'s
        # resolved path, `browser`'s URL. The JSON fallback is for third-party and
        # MCP tools the harness cannot introspect; it is honest but unranked, so a
        # narrow terminal shows whichever field the serialiser happened to put
        # first rather than the one that matters.
        describe = tool.describe_approval
        if describe is not None:
            try:
                described = _describe_call(describe, call.arguments, cwd, context)
            except Exception:
                # A description is never worth failing a call over: fall through
                # to the dump, which is always renderable.
                logger.warning("approval description failed for %s", call.name, exc_info=True)
            else:
                # `isinstance`, not truthiness: a describer that returns a dict or
                # a Path is a bug in that tool, and letting it through raised deep
                # in the renderer where the failure reads as "approval denied".
                if isinstance(described, str) and described.strip():
                    return sanitize_prompt_line(described)
        return sanitize_prompt_line(
            f"{call.name}({call.raw_arguments or json.dumps(call.arguments)})"
        )

    @staticmethod
    def _classify_fault(result: ToolResult) -> str:
        """The fault class for a finished call: ``""`` when it ran cleanly."""
        # Reads the marker the SOURCE set (see the ``FAULT_*`` constants), and
        # falls back to ``execution`` for any other error — a tool that ran and
        # returned ``is_error``, which is by definition not a planning failure and
        # so not the model's fault. Deliberately NOT a text match on the result:
        # the reason is known where the result is built and nowhere else, and a
        # reworded message must not silently reclassify a model fault as an
        # execution error (or the reverse, which would inflate the benchmark).
        #
        # A TOOL BODY is one such source. The fallback is right only for a call
        # whose arguments were usable, so a tool that rejects a malformed
        # argument its JSON-Schema type was too coarse to catch must say so —
        # by raising ``InvalidToolArgumentsError`` or returning a result already
        # carrying the marker. Without that, an argument-shape rejection is
        # indistinguishable here from a genuine execution failure and is
        # silently laundered into the execution bucket.
        if not result.is_error:
            return ""
        details = result.details or {}
        marker = details.get(FAULT_KEY)
        return str(marker) if isinstance(marker, str) and marker else FAULT_EXECUTION

    def _report_tool_call(
        self,
        config: LoopConfig,
        context: LoopContext,
        item: "_PlannedCall",
        result: ToolResult,
        *,
        origin: str,
    ) -> None:
        """Hand one finished call's outcome to the host. Never raises, never blocks."""
        # Called from ``park`` and from the nested ``dispatch_tool`` bridge, both
        # of which are on the EVENT LOOP inside a live turn. The whole body is
        # inside one guard because the callback is host-supplied: the harness's
        # contract is that a measurement can never break the thing it measures,
        # and that has to hold even against a host hook that throws.
        #
        # The callback is invoked SYNCHRONOUSLY and is deliberately NOT wrapped in
        # a timeout or handed to a thread: at ~0.0018 ms for the shipped hook,
        # scheduling would cost more than the work and would reorder samples. The
        # consequence is that the non-blocking half of the contract is the host's
        # to keep and cannot be enforced here — a hook that blocks adds its full
        # duration to the turn (measured 0.002 s → 0.754 s against a 0.75 s
        # sleep). ``LoopConfig.record_tool_call`` states the budget.
        #
        # The tool name is taken from the resolved tool when there is one and from
        # the CALL otherwise — a hallucinated name has no tool, and that name is
        # exactly what a "which tool does this model get wrong" view needs.
        if config.capture_prepared_write is not None:
            try:
                config.capture_prepared_write(item.call, result)
            except Exception:
                logger.debug("prepared write capture failed", exc_info=True)
        callback = config.record_tool_call
        if callback is None:
            return
        try:
            session_id = ""
            tool_context = context.tool_context
            if tool_context is not None:
                session_id = getattr(tool_context, "session_id", "") or ""
            if not session_id:
                return
            name = item.tool.name if item.tool is not None else item.call.name[:64]
            duration = result.duration_s
            callback(
                name,
                origin,
                self._classify_fault(result),
                -1.0 if duration is None else float(duration) * 1000.0,
            )
        except Exception:  # noqa: BLE001 — analytics must never raise into a turn
            logger.debug("tool-call analytics hook failed", exc_info=True)

    async def _guardrail_outcome(
        self, item: _PlannedCall, context: LoopContext, config: LoopConfig
    ) -> Any:
        """Run the guardrail checkpoint for one call; ``None`` means proceed."""
        # A fault INSIDE the guardrail fails closed for bash (the one tool whose
        # calls it classifies) and for a call that edits the guard's own policy
        # (``guardrails.policy.policy_hits``; also when that check itself raises),
        # and open for every other tool: refusing every ``read`` or ``write``
        # because a user rule file is broken would be a harness outage, while
        # refusing a shell command or a rule/hook edit the checkpoint could not
        # vet is the posture the incident asked for.
        from local_operator.guardrails import check as guard_check

        tool = item.tool
        if tool is None:
            return None
        tool_context = context.tool_context
        settings: Any = None
        scratchpad: str | None = None
        if tool.name in guard_check.FILE_DESTINATION_TOOLS:
            # ``scratchpad://`` paths resolve through the pad, so the policy
            # check needs the root the tool itself will use (set before the try:
            # the fail-closed branch below reads it too).
            from local_operator.scratchpad import scratchpad_dir_of

            scratchpad = scratchpad_dir_of(tool_context)
        eval_literals: list[str] = []
        try:
            if tool.name == "eval" and isinstance(code := item.args.get("code"), str):
                from local_operator.guardrails.removals import python_literals

                eval_literals = python_literals(code)
            authorised = (
                config.guard_override_authorised()
                if config.guard_override_authorised is not None
                else frozenset()
            )
            if isinstance(authorised, bool):
                authorised = (
                    frozenset({"guardrails.critical_override"}) if authorised else frozenset()
                )
            settings = guard_check.read_settings(authorised=frozenset(authorised))
            env: Mapping[str, str] = {}
            forge_auth = None
            if tool.name == "bash":
                from local_operator.tools.builtin import (
                    bash_guard_environment,
                    bash_guard_forge_auth,
                )

                env, scratchpad = bash_guard_environment(tool_context)
                # The guard's own PR-state lookups must authenticate as this
                # session's shell does (field report 2026-11-17, node-2).
                forge_auth = bash_guard_forge_auth(tool_context)
            session_id = (tool_context.session_id if tool_context is not None else "") or ""
            cwd = (tool_context.cwd if tool_context is not None else None) or os.getcwd()
            hits: tuple[Any, ...] = ()
            if tool.name != "bash":
                hits = self._policy_hits(tool.name, item.args, cwd, settings, scratchpad)
            eval_delete_paths: tuple[str, ...] = ()
            eval_cwd_unverified = False
            if eval_literals:
                from local_operator.guardrails import provenance
                from local_operator.tools.eval import removal_cwd

                if any(not os.path.isabs(path) for path in eval_literals):
                    item.eval_removal_cwd = await asyncio.to_thread(
                        removal_cwd, tool_context, background=item.args.get("background") is True
                    )
                    eval_cwd_unverified = item.eval_removal_cwd is None or "chdir" in str(
                        item.args.get("code", "")
                    )
                if not eval_cwd_unverified:
                    eval_cwd = item.eval_removal_cwd[0] if item.eval_removal_cwd else cwd
                    paths = [os.path.join(eval_cwd, path) for path in eval_literals]
                    eval_delete_paths = await asyncio.to_thread(
                        guard_check.eval_delete_ranking, paths, session_id
                    )
                    item.removal_paths.update(dict.fromkeys(paths, False))
                    item.recursive_removals.update(paths)
                    item.removal_paths.update(
                        dict.fromkeys(
                            await asyncio.to_thread(provenance.linked_worktrees_reached, paths)
                            or (),
                            True,
                        )
                    )
            operator = None
            # ``operator_brief`` scans up to 400 history rows: bash needs it for
            # every call, a file/setting/eval call only when it touches the
            # guard's own policy (the one judge that reads the operator's words).
            if tool.name == "bash" or hits or eval_delete_paths:
                from local_operator.guardrails.provenance import operator_brief

                # Trusted operator rows only (direct messages, store-verified ask
                # answers); peer/bridge/hub rows are counted, never quoted. The
                # intent and command may POINT at an ask id; the store decides.
                command = item.args.get("command") if isinstance(item.args, Mapping) else ""
                # OFF THE LOOP: the lineage registry, ``origin.json`` files and ask
                # stores behind it are disk reads, on every shell call. The list
                # is copied here because the loop owns (and grows) the original.
                operator = await asyncio.to_thread(
                    operator_brief,
                    list(context.messages),
                    session_id=session_id,
                    ancestors=tuple(getattr(tool_context, "ancestor_session_ids", ()) or ()),
                    cited=(item.intent or "", command if isinstance(command, str) else ""),
                )
            needs_guard_messages = tool.name in {
                "bash",
                "eval",
                "browser",
                "desktop_actions",
            } or tool.name.endswith("__desktop_actions")
            ctx = guard_check.CallContext(
                cwd=cwd,
                env=env,
                scratchpad=scratchpad,
                session_id=session_id,
                user_request=guard_check.last_user_request(context.messages),
                intent=item.intent or "",
                operator=operator,
                messages=context.messages if needs_guard_messages else None,
                eval_delete_paths=eval_delete_paths,
                eval_cwd_unverified=eval_cwd_unverified,
                removal_paths=item.removal_paths if tool.name == "bash" else None,
                recursive_removals=item.recursive_removals if tool.name == "bash" else None,
                forge_auth=forge_auth,
                ephemeral_sandbox_deletes=bool(config.guard_ephemeral_sandbox_deletes),
            )
            result = await guard_check.check_tool_call(
                tool.name,
                item.args,
                ctx,
                judge=config.guard_judge,
                settings=settings,
                forked_judge=config.guard_judge_forked,
                system1=config.guard_system1,
            )
            item.guard_checked = settings.enabled
            return result
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.error("guardrail checkpoint raised for %s", tool.name, exc_info=True)
            if tool.name != "bash" and not eval_literals:
                # Narrow on purpose: only a call that edits the guard's own
                # policy, reaches for Radient Guard key material or a Guard
                # consent route (guard-credential is pure and needs no setup,
                # so a setup fault must not open it), or whose own check
                # cannot be completed, closes.
                try:
                    cwd = (tool_context.cwd if tool_context is not None else None) or os.getcwd()
                    if guard_check.guard_credential_hit(
                        tool.name, item.args
                    ) is None and not self._policy_hits(
                        tool.name, item.args, cwd, settings, scratchpad
                    ):
                        return None
                except Exception:  # noqa: BLE001 — an unanswerable check closes
                    logger.error("guard-policy check raised for %s", tool.name, exc_info=True)
            # The fail-closed refusal is a Guard decision too (L1 QA Q1, folded
            # into L2a): record it as block/guard_error before returning it.
            guard_check._record_decision(guard_check.GUARD_ERROR_RULE, "error", "block")
            return guard_check.GuardOutcome(
                blocked=True,
                text=f"{guard_check.BLOCK_MARKER} (error): the safety check failed, so this "
                "command was not run. Ask the user how to proceed.",
                rule="guardrail-error",
            )

    @staticmethod
    def _policy_hits(
        tool_name: str, args: Any, cwd: str, settings: Any, scratchpad: str | None
    ) -> tuple[Any, ...]:
        """The guard-policy edits a non-bash call would make (``guardrails.policy``)."""
        # ``settings`` is ``None`` when ``read_settings`` itself raised: the rules
        # folder every install loads is then the only one this can name.
        from local_operator.guardrails.policy import policy_hits
        from local_operator.paths import config_dir

        rules_dirs = settings.rules_dirs if settings is not None else (config_dir() / "rules",)
        return policy_hits(
            tool_name,
            args if isinstance(args, Mapping) else {},
            cwd=cwd,
            rules_dirs=rules_dirs,
            scratchpad=scratchpad,
        )

    @staticmethod
    def _synthetic_result(
        call: ToolCall, text: str, details: Mapping[str, Any] | None = None
    ) -> ToolResult:
        """A result the loop invented because the call never ran."""
        # ``details`` carries an extra machine-readable marker for the cases a host
        # must tell apart. ``__synthetic`` alone cannot: "the user said no" and
        # "the approval gate crashed" are the same shape and opposite meanings.
        return ToolResult(
            tool_call_id=call.id,
            tool_name=call.name,
            is_error=True,
            content=[TextContent(text=text)],
            # `__synthetic` LAST: it is the invariant this factory exists to
            # assert, so a caller's extra markers cannot displace it.
            details={**(details or {}), "__synthetic": True},
        )

    @staticmethod
    def _compose_read_image_chunk(
        chunk_items: Sequence[tuple[str, str, str]],
        *,
        revision_id: str,
    ) -> tuple[ImageContent, tuple[int, int], list[tuple[str, str]]] | None:
        """Decode and tile one chunk of ``read`` image results off the event loop."""
        from local_operator.imaging import compose_contact_sheet
        from local_operator.media import sniff_image

        tiles: list[tuple[bytes, str, int, int]] = []
        meta: list[tuple[str, str]] = []
        hasher = hashlib.sha256()
        for data_b64, basename, _call_id in chunk_items:
            try:
                raw = base64.b64decode(data_b64.encode("ascii"), validate=True)
            except (ValueError, UnicodeEncodeError):
                return None
            info = sniff_image(raw)
            if info is None:
                return None
            w = info.width or 0
            h = info.height or 0
            dims = f"{w}x{h}" if w and h else "?"
            tiles.append((raw, basename, w, h))
            meta.append((basename, dims))
            hasher.update(hashlib.sha256(raw).digest())
            hasher.update(basename.encode("utf-8", "replace"))

        sheet_max_edge = (
            READ_BATCH_CONTACT_SHEET_PAIR_MAX_EDGE
            if len(tiles) == 2
            else READ_BATCH_CONTACT_SHEET_MAX_EDGE
        )
        composed = compose_contact_sheet(
            tiles,
            max_edge=sheet_max_edge,
        )
        if composed is None:
            return None
        payload, mime_type, sheet_dims = composed
        rev = revision_id
        if len(rev) > 256:
            rev = hashlib.sha256(rev.encode("utf-8")).hexdigest()
        block = ImageContent(
            data=base64.b64encode(payload).decode("ascii"),
            mime_type=mime_type,
            source_sha256=hasher.hexdigest(),
            captured_frame=CapturedFrame(
                producer_scope="builtin:read",
                stream_id="batch_sheet",
                revision_id=rev,
            ),
        )
        return block, sheet_dims, meta

    async def _maybe_tile_read_image_batch(
        self,
        context: LoopContext,
        results: list[ToolResult],
    ) -> list[ToolResult]:
        """Auto-tile >=2 parallel ``read`` image results into 1568px 2x2 contact sheets.

        Preserves every ``tool_call_id`` pairing and keeps single image reads (and
        any ranged/zoomed/cropped/max_edge reads) completely untouched at full ``read``
        resolution. Runs BEFORE appending ``role == "tool"`` messages so
        ``_frame_victims`` immutability and KV cache prefixes remain intact.
        """
        eligible_indices: list[int] = []
        for idx, res in enumerate(results):
            if res.tool_name != "read" or res.is_error:
                continue
            img_blocks = [b for b in res.content if isinstance(b, ImageContent)]
            if len(img_blocks) != 1:
                continue
            args = _call_arguments(context, res.tool_call_id)
            details = res.details if isinstance(res.details, Mapping) else {}
            if any(
                (isinstance(args, Mapping) and args.get(k) is not None)
                or details.get(k) is not None
                for k in ("range", "offset", "limit", "pages", "zoom", "crop", "max_edge")
            ):
                continue
            eligible_indices.append(idx)

        if len(eligible_indices) < READ_BATCH_CONTACT_SHEET_MIN_COUNT:
            return results

        tiled = list(results)
        for chunk_idx, start in enumerate(
            range(0, len(eligible_indices), READ_BATCH_CONTACT_SHEET_MAX_TILES)
        ):
            chunk = eligible_indices[start : start + READ_BATCH_CONTACT_SHEET_MAX_TILES]
            if len(chunk) < READ_BATCH_CONTACT_SHEET_MIN_COUNT:
                continue
            chunk_items: list[tuple[str, str, str]] = []
            for slot_num, res_idx in enumerate(chunk, start=1):
                res = tiled[res_idx]
                img_block = next(b for b in res.content if isinstance(b, ImageContent))
                args = _call_arguments(context, res.tool_call_id)
                details = res.details if isinstance(res.details, Mapping) else {}
                raw_path = (
                    details.get("path")
                    or (args.get("path") if isinstance(args, Mapping) else None)
                    or ""
                )
                basename = os.path.basename(str(raw_path).strip()) if raw_path else ""
                if not basename:
                    basename = f"image_{slot_num}"
                chunk_items.append((img_block.data, basename, res.tool_call_id))

            first_call_id = tiled[chunk[0]].tool_call_id or "read"
            composed = await asyncio.to_thread(
                self._compose_read_image_chunk,
                chunk_items,
                revision_id=f"{first_call_id}:{chunk_idx}",
            )
            if composed is None:
                continue
            sheet_block, (sheet_w, sheet_h), meta = composed

            for slot_idx, res_idx in enumerate(chunk[:-1]):
                res = tiled[res_idx]
                basename, dims = meta[slot_idx]
                placeholder = TextContent(
                    text=(
                        f"\n[Image tiled at slot [{slot_idx + 1}] in this turn's "
                        f"contact sheet: {basename} ({dims})]"
                    )
                )
                new_content: list[Content] = [
                    placeholder if isinstance(b, ImageContent) else b for b in res.content
                ]
                tiled[res_idx] = res.model_copy(update={"content": new_content})

            last_idx = chunk[-1]
            last_res = tiled[last_idx]
            legend = ", ".join(
                f"[{i}] {basename} ({dims})" for i, (basename, dims) in enumerate(meta, start=1)
            )
            legend_block = TextContent(
                text=(
                    f"\n[contact sheet: {len(chunk)} read images tiled "
                    f"({sheet_w}x{sheet_h}): {legend}; call read(path=...) "
                    "on 1 file alone for full-resolution zoom]"
                )
            )
            last_content: list[Content] = [
                sheet_block if isinstance(b, ImageContent) else b for b in last_res.content
            ]
            last_content.append(legend_block)
            tiled[last_idx] = last_res.model_copy(update={"content": last_content})

        return tiled

    async def _append_results(
        self,
        context: LoopContext,
        results: list[ToolResult],
        new_messages: list[AgentMessage],
        redact: Callable[[str], str] | None = None,
        file_provenance: Callable[[str, Any, Any], Awaitable[None]] | None = None,
        *,
        evidence_signal: AbortSignal | None = None,
        condition_evidence: bool = False,
    ) -> None:
        results = await self._maybe_tile_read_image_batch(context, results)
        for index, result in enumerate(results):
            # Idempotent backstop for a path that skipped the runner's step:
            # consumes any source evidence still attached BEFORE the row persists.
            await self._settle_write_diff(result, context, redact)
            content: list[Content] = list(result.content)
            details = result.details
            # Redact BEFORE the empty-result backfill: a redacted secret is
            # still text, so an image-only result is untouched and a genuinely
            # empty one still gets the placeholder it needs to serialize.
            if redact is not None:
                args = _call_arguments(context, result.tool_call_id)
                content = await self._redact_content(
                    content,
                    redact,
                    result.tool_name,
                    args,
                    _session_cwd(context),
                    _exempt_source_verdict(context, result.tool_call_id),
                )
                # The details half of the same policy: a ``write``/``edit``
                # result quotes the bytes it wrote in ``details['diff']``, and
                # that text rides into ``provider_payload`` (the transcript,
                # the settled card, every replay). See
                # :meth:`_redact_details` for why the mask belongs at this
                # seam and not at the diff's source.
                details = await self._redact_details(
                    details,
                    redact,
                    result.tool_name,
                    _call_arguments(context, result.tool_call_id),
                    _session_cwd(context),
                    _exempt_source_verdict(context, result.tool_call_id),
                )
                if (
                    condition_evidence
                    and context.condition_public_evidence is not None
                    and not context.one_turn_secret_run_active
                    and not context.one_turn_secret_leases
                    and not result.is_error
                    # A result containing any newly masked value does not
                    # belong to a public evidence scope, even after masking.
                    and content == result.content
                    and details == result.details
                ):
                    content = await context.condition_public_evidence(
                        result.model_copy(update={"content": content, "details": details}),
                        content,
                        args,
                        redact,
                        evidence_signal,
                    )
            # coerceToolResult: an empty tool result serializes as "" on
            # most wires and Anthropic REJECTS an empty ``is_error`` content
            # with a 400 — backfill one placeholder block. Image-only results
            # keep their blocks untouched (never text-flatten).
            if not content:
                content = [TextContent(text=EMPTY_TOOL_RESULT_TEXT)]
            # The bookkeeping stamp lives in ``Message.tool_result`` rather
            # than here. Stamping it at this call site is what let the OTHER
            # callers of that constructor lose it: the viewer's live row
            # (``AttachedSession._remember_live``) went through the same
            # constructor and silently carried no duration, so a resumed card
            # painted a blank column. One definition, so every producer of a
            # tool row agrees by construction.
            #
            # ``content`` (and, when the hook ran, ``details``) rides in on a
            # copy of the result because the redaction and empty-result
            # backfill above have already rewritten it; the ToolResult itself
            # must not be mutated.
            message = Message.tool_result(
                result.model_copy(update={"content": content, "details": details})
            )
            if context.memory_write_refused and index == len(results) - 1:
                # Mark the END of the group even when the refusal was first. This
                # host-only bit is outside tool-controlled details and content. No
                # additional history row, dispatch or turn is needed to deliver it.
                message.provider_payload = {
                    **(message.provider_payload or {}),
                    MEMORY_RECOVERY_KEY: True,
                }
                context.memory_write_refused = False
            if file_provenance is not None:
                # Message.tool_result minted its real durable event ID only now.
                # Bind the already frozen completion; never restat on delivery.
                await file_provenance("result", message, result)
            context.messages.append(message)
            new_messages.append(message)

    @staticmethod
    def _span_stripped_result(result: ToolResult, context: LoopContext) -> ToolResult:
        """The copy a LIVE ``ToolExecutionEndEvent`` may carry (LOH-28 R3-1)."""
        # ``_append_results`` redacts the model's copy later, but the event is
        # emitted from the raw result and read by the TUI, the attached client
        # and the operator API. The identifier span's per-session token is
        # protocol, not content: a live reader must never see it (nor a PUA
        # marker), so the event gets a plain-text copy with every own span
        # resolved to its content. The raw result is left untouched for the
        # existing redaction path, which stays the single writer of the
        # model-visible text.
        store = getattr(getattr(context, "tool_context", None), "variables", None)
        strip = getattr(store, "strip_identifier_spans", None)
        if not callable(strip):
            return result

        def scrub(value: Any) -> Any:
            if isinstance(value, str):
                return strip(value)
            if isinstance(value, dict):
                return {key: scrub(item) for key, item in value.items()}
            if isinstance(value, list):
                return [scrub(item) for item in value]
            if isinstance(value, tuple):
                return tuple(scrub(item) for item in value)
            return value

        content: list[Content] = []
        for item in result.content:
            value = getattr(item, "text", None)
            content.append(
                item.model_copy(update={"text": strip(value)}) if isinstance(value, str) else item
            )
        return result.model_copy(update={"content": content, "details": scrub(result.details)})

    @staticmethod
    async def _redact_content(
        content: list[Content],
        redact: Callable[[str], str],
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        session_cwd: str | None = None,
        exempt_verdict: bool | None = None,
    ) -> list[Content]:
        """Mask one result's text blocks OFF the event loop."""
        # The host's hook is a pure function of text for the whole duration of the
        # call — ``Session._redact_tool_result_text`` reads the store and queues a
        # report, and neither is observable to anyone else until this returns — so
        # the STALL is the only thing the loop thread owns here, and it is 300 ms
        # to 5 s per multi-MB result (measured). Moving it to a worker thread is
        # the whole change: the numbers do not move, the OTHER children and the
        # TUI do. This is C-level work under the GIL, so while it ran on the loop
        # every concurrent child and the frame were parked.
        #
        # The tool identity rides ``tool_source`` EXPLICITLY rather than relying on
        # the context being inherited: ``asyncio.to_thread`` does copy the calling
        # context (verified — the worker sees the published name), but that copy is
        # an implementation detail of that one helper, and a switch to
        # ``run_in_executor`` would silently drop it (verified — a bare executor
        # call reads ``("", "")``). Publishing INSIDE the worker makes the seam
        # correct for either spelling.
        #
        # Cancellation is deliberately NOT plumbed through: ``asyncio.to_thread``
        # has no cancellation, so an abort mid-scan leaves one pool thread
        # finishing a pure function the loop is no longer waiting on. PR #1422
        # accepted exactly this cost for the same function on the bash stream; an
        # abort channel here would put a signal into a table every caller shares.
        #
        # The GUARD-AREA exemption is published HERE, around the result's bytes, and
        # not in ``tool_source`` beside it: this text came from the file the call
        # named, which is the only thing the exemption is about, while the same
        # context also wraps the scrub of a call's own ARGUMENTS — where a
        # credential typed into a different argument of a reading tool would be
        # laundered past the guard by scoping the call to the guard's own file.
        #
        # ``session_cwd`` is threaded in for that same exemption: a relative
        # ``path`` must be resolved against the root the READER uses, and a
        # verdict that resolved it against anything else would exempt a read of a
        # different file — the round-1 blocker on PR #1502. ``None`` does NOT make
        # the verdict fail safe, and must not be read as if it did: the guard then
        # falls back to the process CWD (``guard_area.py`` resolves
        # ``session_cwd or "."``), which is the same fallback ``_safe_cwd``
        # applies to a context-less reader — so the two still AGREE, but they
        # agree on the process CWD, and a relative spelling resolves somewhere
        # other than the session root whenever the two differ. That route is only
        # ever exercised by a caller that forgot the argument; this one does not.
        #
        # ``exempt_verdict`` is the ALREADY-DECIDED exemption recorded at dispatch
        # (R3-2): resolving it HERE re-reads a filesystem a same-batch mutation has
        # already changed, so the reader and the guard would disagree on which
        # bytes were being masked. ``None`` — a call that never dispatched — tells
        # the guard to resolve it, the same fallback ``_call_arguments`` keeps.
        texts = [item.text for item in content if isinstance(item, TextContent)]
        if not texts:
            return content  # decided ON THE LOOP: imagery/empty pays no hop
        # PUBLIC COPY BY POLICY: ``read_public_copy`` is the sanctioned reader for
        # the i18n catalogues and key maps (docs/security/redaction-policy.md).
        # The exemption is keyed to the TOOL NAME, never to an argument, and the
        # tool itself refuses any path outside its allowlist and records every
        # read. Masking it here would make the route useless; masking every other
        # tool's result is unchanged.
        if tool_name in PUBLIC_COPY_TOOLS:
            return content

        def _run() -> list[str]:
            with (
                tool_source(tool_name, arguments),
                exempt_from_escalation(tool_name, arguments, session_cwd, exempt_verdict),
            ):
                return [redact(text) for text in texts]

        masked = await asyncio.to_thread(_run)
        out: list[Content] = []
        index = 0
        for item in content:
            if isinstance(item, TextContent):
                out.append(TextContent(text=masked[index]))
                index += 1
            else:
                out.append(item)
        return out

    async def _settle_write_diff(
        self,
        result: ToolResult,
        context: LoopContext,
        redact: Callable[[str], str] | None,
        *,
        arguments: Mapping[str, Any] | None = None,
        verdict: bool | None = None,
    ) -> None:
        """Publish a write/edit diff only after its COMPLETE sources were judged."""
        # The producer (``tools/builtin._diff_text_result``) leaves the withheld
        # receipt in ``details['diff']`` and the raw ``(before, after, preview)``
        # on the private ``ToolResult._diff_source``. This is the one seam that
        # consumes it (single take, so the raw text stops existing on the result):
        #
        # 1. Each complete file side is redacted ONCE and projected back to the
        # source lines it touched (:func:`_source_affected_lines`). A hunk
        # holds two context lines, so a multi-line registered value longer
        # than that window, or cut by the 200-row preview, is only provable
        # from the whole side (see ``tools/diff_limits``).
        # 2. Every preview row on a touched line is masked, sign kept
        # (:func:`_mask_by_source_evidence`); no re-diff, so counts and signs
        # stay the executor's.
        # 3. The ordinary per-hunk seam (:func:`_redact_diff_detail`) then runs
        # on that copy as well, so nothing it masked before is lost.
        #
        # Runs in ``_runner_result`` right after ``execute`` -- before the guard
        # annotation, the one-turn public copy and post-tool hooks, each of which
        # copies the result and so drops the carrier -- with idempotent backstops
        # before ``park``, in the nested eval bridge and in ``_append_results``;
        # the live card, the one-turn public copy, the persisted row and an eval
        # result therefore read the same safe diff.
        # Fail-closed: any refusal or error keeps the receipt. With no redactor
        # configured nothing is redacted anywhere, so the raw preview is restored
        # exactly as before.
        carried = result.take_diff_source()
        if carried is None:
            return
        before, after, preview, full = carried
        details = dict(result.details or {})
        if redact is None:
            details["diff"] = list(preview)
            if full is not None:
                # No redactor means nothing proves the archive safe for a
                # durable store that outlives this process: archive nothing,
                # and say so rather than leave a false "not recorded".
                details[DIFF_FULL_KEY] = diff_archive.descriptor(diff_archive.STATE_UNAVAILABLE)
            result.details = details
            return
        call_id = result.tool_call_id
        tool_name = result.tool_name
        # ``.get``, not the consuming helpers: the history redaction after this
        # still consumes the same records.
        # Explicit values win: the eval bridge pops both records before its
        # backstop call (R1-3).
        if arguments is None:
            arguments = context.original_call_args.get(call_id, {})
        if verdict is None:
            verdict = context.exempt_source_verdicts.get(call_id)
        cwd = _session_cwd(context)

        tool_context = context.tool_context
        session_id = (tool_context.session_id if tool_context is not None else "") or ""
        affected: list[tuple[set[int], set[int], set[str]]] = []

        def _run() -> list[str]:
            with (
                tool_source(tool_name, arguments),
                exempt_from_escalation(tool_name, arguments, cwd, verdict),
            ):
                # Each complete ORIGINAL side is redacted exactly once; the
                # projection is reused below for the full-diff archive, so the
                # preview and every archived page share one judgement.
                old = _source_affected_lines(before, redact)
                new = _source_affected_lines(after, redact)
                # The masked lines' original TEXT travels with their indices so
                # a copy or an edited counterpart of one inherits the mask in
                # the preview AND the archive alike (QA F1 on #3762).
                sensitive = _sensitive_line_texts(before, old) | _sensitive_line_texts(after, new)
                affected.append((old, new, sensitive))
                if tuple(preview) == (_DIFF_DETAIL_WITHHELD,):
                    # The producer had no preview row that fit (only the
                    # archive can show this change); the receipt is already
                    # the safe public form, and the projection above still
                    # feeds the archive.
                    return list(preview)
                masked = _mask_by_source_evidence(preview, old, new, sensitive)
                out = _redact_diff_detail(masked, redact)
            if not isinstance(out, list):
                raise ValueError
            return out

        try:
            details["diff"] = await asyncio.to_thread(_run)
        except Exception:  # noqa: BLE001 - no proof, no publication
            logger.warning("write/edit diff source redaction failed for %s", tool_name)
            details["diff"] = [_DIFF_DETAIL_WITHHELD]
        if full is not None:
            details[DIFF_FULL_KEY] = await self._archive_full_diff(
                full,
                affected[0] if affected else None,
                redact,
                tool_name=tool_name,
                call_id=call_id,
                session_id=session_id,
                arguments=arguments,
                verdict=verdict,
                cwd=cwd,
            )
        result.details = details

    @staticmethod
    async def _bind_nested_diff(
        config: LoopConfig,
        outer_call_id: str,
        call_id: str,
        tool_name: str,
        result: ToolResult,
    ) -> None:
        """Make a NESTED call's archived diff reachable, or stop advertising it."""
        # Only the outer ``eval`` row is persisted, so a nested write/edit has no
        # tool row for the diff routes to prove membership with (QA F5 on #3762:
        # archived descriptor live and in the cell, GET 404). The host binding is
        # awaited HERE -- after the settle wrote the descriptor and before the
        # end event or the cell sees it -- so whatever later happens to the outer
        # call, nothing was offered that the journal cannot serve. The binding is
        # built from this host-settled result only, never from what the cell
        # returns. No binding (no host hook, a write failure) downgrades the
        # descriptor to ``unavailable``: an honest state, never a dead link.
        if tool_name not in ("write", "edit") or result.is_error:
            return
        details = result.details or {}
        desc = details.get(DIFF_FULL_KEY)
        if not isinstance(desc, dict) or desc.get("state") != diff_archive.STATE_ARCHIVED:
            return
        bound = False
        if config.bind_nested_diff is not None:
            try:
                bound = bool(
                    await config.bind_nested_diff(outer_call_id, call_id, tool_name, dict(desc))
                )
            except Exception:  # noqa: BLE001 - an unbound archive is reported unavailable
                logger.warning("nested diff binding raised for %s", tool_name)
        if not bound:
            result.details = {
                **details,
                DIFF_FULL_KEY: diff_archive.descriptor(diff_archive.STATE_UNAVAILABLE),
            }

    @staticmethod
    async def _archive_full_diff(
        full: tuple[str, ...] | str,
        affected: tuple[set[int], set[int], set[str]] | None,
        redact: Callable[[str], str],
        *,
        tool_name: str,
        call_id: str,
        session_id: str,
        arguments: Mapping[str, Any],
        verdict: bool | None,
        cwd: str | None,
    ) -> dict[str, Any]:
        """Redact and store the COMPLETE diff; return its content-free descriptor."""
        # Same evidence order as the preview (``tools/diff_archive`` step 3): the
        # whole-side projection ``affected`` (computed once by the caller from
        # the exact original sides) masks the full signed diff, then the per-hunk
        # seam runs with the archive's scaled budgets. Nothing is re-diffed, and
        # only the redacted rows are written. No source projection (the whole
        # side refused) means no proof, so nothing is stored (``withheld``); no
        # session to bind the artifact to means no reader could ever prove
        # membership, so nothing is stored either (``unavailable``).
        if isinstance(full, str):
            return diff_archive.descriptor(diff_archive.STATE_OVERSIZED)
        if affected is None:
            return diff_archive.descriptor(diff_archive.STATE_WITHHELD)
        if not session_id:
            return diff_archive.descriptor(diff_archive.STATE_UNAVAILABLE)
        old, new, sensitive = affected

        def _run() -> dict[str, Any]:
            with (
                tool_source(tool_name, arguments),
                exempt_from_escalation(tool_name, arguments, cwd, verdict),
            ):
                masked = _mask_by_source_evidence(full, old, new, sensitive)
                out = _redact_diff_detail(
                    masked,
                    redact,
                    max_rows=diff_archive.ARCHIVE_REDACT_ROWS,
                    max_bytes=diff_archive.ARCHIVE_REDACT_BYTES,
                )
            # The seam's refusal is a one-row receipt; a row-count change is a
            # shape the pager could not address exactly. Either way: no proof.
            if (
                not isinstance(out, list)
                or len(out) != len(full)
                or out[:1] == [_DIFF_DETAIL_WITHHELD]
                or not all(isinstance(row, str) for row in out)
            ):
                return diff_archive.descriptor(diff_archive.STATE_WITHHELD)
            return diff_archive.write_archive(
                out, session_id=session_id, call_id=call_id, tool_name=tool_name
            )

        try:
            return await asyncio.to_thread(_run)
        except Exception:  # noqa: BLE001 - never fail a tool result over its archive
            logger.warning("write/edit full-diff archive failed for %s", tool_name)
            return diff_archive.descriptor(diff_archive.STATE_WITHHELD)

    @staticmethod
    async def _redact_details(
        details: dict[str, Any] | None,
        redact: Callable[[str], str],
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        session_cwd: str | None = None,
        exempt_verdict: bool | None = None,
    ) -> dict[str, Any] | None:
        """Mask the content-bearing text of a result's ``details`` OFF the loop."""
        # **The channel this closes (follow-up to PR #2140, Aida-directed).**
        # ``write`` and ``edit`` render a unified diff of the file's before/after
        # into ``details['diff']`` (``tools/builtin._diff_details``), and the
        # stored row keeps it: ``Message.tool_result`` lifts ``details`` into
        # ``provider_payload['details']``, which the persisted transcript, the
        # settled tool card's expanded view, the mobile projection and every
        # replay read. A real credential written through ``write`` was masked in
        # the result TEXT (the sibling seam above) and left QUOTED in that diff,
        # so the transcript carried exactly the value the text scrub had removed.
        #
        # **The mask belongs HERE, not at the diff's source.** ``_diff_details``
        # builds the diff from the bytes the executor actually wrote, and those
        # bytes are ground truth — the write itself stays byte-exact (the
        # standing rule: the harness must never alter what a tool writes). The
        # source cannot both describe the true bytes and stay masked. This seam
        # redacts a COPY built for storage and display: the executor's own
        # ``ToolResult``, the disk and the live event that already left for the
        # UI are all untouched, while the stored copy, the replay and the
        # transcript get the mask the result text already had.
        #
        # **Every string, and only strings.** :data:`_CONTENT_BEARING_DETAIL_KEYS`
        # (the file tools' diff) gets the hunk-aware masking below; every other
        # key's strings go through ``redact`` in place, without registering what
        # they match (follow-up to PR #3756: a details string outside the diff was
        # persisted unmasked); identifier-shaped strings get only the exact-value
        # pass (see :func:`_redact_nested_strings`). Numbers,
        # booleans, keys and container types keep their exact values — the
        # ``added``/``removed`` counters the diff badge reads, compaction's flags —
        # and an ordinary string (a ``path``, a ``spill`` handle) carries no shape,
        # so the redactor returns it unchanged.
        #
        # **A sibling of :meth:`_redact_content`, not a fusion**, because the two
        # fire at different rates: the content scan is every result's hot path,
        # while a content-bearing details field exists only on the file tools'
        # results, so the common case must pay nothing — the walk below decides
        # ON the loop and only then crosses to the worker. The worker repeats the
        # tool-identity/exemption publish for the same reason
        # :meth:`_redact_content` does: the host's hook reads it to name the call
        # in the shape report, and a bare executor spelling would drop it.
        if not details:
            return details
        # The sibling public-copy rule: the sanctioned reader's structured payload
        # (path/key/hash) is part of the same public record, not a second channel
        # to mask. See the block in ``_redact_content``.
        if tool_name in PUBLIC_COPY_TOOLS:
            return details
        # EVERY string in details is masked, not only the diff and the MCP
        # payload (follow-up to PR #3756). ``Message.tool_result`` lifts the
        # whole dict into ``provider_payload['details']`` and that is written to
        # transcript.jsonl as is, so any tool that echoes command output, a row
        # or a URL into details (``rows``, ``jobs``, ``url`` …) persisted what
        # the result text had masked. One walk at this seam covers every tool,
        # present and future, instead of a list of keys that is wrong the day a
        # tool adds one. Only strings change; keys, numbers and flags keep their
        # exact values for the readers that parse them.
        if not _carries_scannable_string(details):
            return details

        def _run() -> dict[str, Any]:
            with (
                tool_source(tool_name, arguments),
                exempt_from_escalation(tool_name, arguments, session_cwd, exempt_verdict),
            ):
                # IN PLACE, never registered (PR #3789 review R1): details is a
                # copy of what the result's content already carried, and the
                # content scan registered everything found there. A match only
                # these strings show must not become a session-wide value: a
                # details-only false positive would then mask the same bytes in
                # every later, unrelated result. The diff keeps base behaviour.
                with redaction_scope("uncontained"):
                    out = {
                        key: (
                            value
                            if key in _CONTENT_BEARING_DETAIL_KEYS
                            else _redact_nested_strings(
                                value, redact, content_only=key != "server_result"
                            )
                        )
                        for key, value in details.items()
                    }
                for key in _CONTENT_BEARING_DETAIL_KEYS:
                    if key in details:
                        value = details[key]
                        if (
                            tool_name in {"agent", "team", "skill", "profile_proposal"}
                            and isinstance(value, (list, tuple))
                            and all(isinstance(row, str) for row in value)
                        ):
                            # Profile receipts are semantic field summaries, NOT
                            # file-tool unified hunks. A new profile's full text
                            # is its diff. Feed the complete text to credential
                            # redaction so multiline secrets remain detectable,
                            # without rejecting valid summaries as malformed hunks.
                            masked = redact("\n".join(value)).splitlines()
                            out[key] = tuple(masked) if isinstance(value, tuple) else masked
                        else:
                            out[key] = _redact_diff_detail(value, redact)
                # ``server_result`` (an MCP result's raw payload, PR #3756 QA Q6)
                # is covered by the walk above like every other key.
                return out

        return await asyncio.to_thread(_run)

    @staticmethod
    def _drain_pending(pending: list[AgentMessage], context: LoopContext) -> int:
        for message in pending:
            context.messages.append(message)
            if isinstance(message, CustomMessage) and message.on_commit is not None:
                try:
                    message.on_commit()
                except Exception:
                    logger.warning("aside on_commit failed", exc_info=True)
        return len(pending)

    @staticmethod
    def _discard_pending_custom(pending: list[AgentMessage]) -> None:
        for message in pending:
            if isinstance(message, CustomMessage) and message.on_discard is not None:
                try:
                    message.on_discard()
                except Exception:
                    logger.warning("aside on_discard failed", exc_info=True)

    @staticmethod
    async def _collect_inflight_injections(config: LoopConfig) -> list[AgentMessage]:
        """Steering (consuming) + asides after each tool batch."""
        pending: list[AgentMessage] = []
        if config.get_steering_messages is not None:
            pending.extend(await config.get_steering_messages())
        if config.get_aside_messages is not None:
            pending.extend(_materialize_asides(await config.get_aside_messages()))
        return pending

    @staticmethod
    async def _collect_yield_injections(
        config: LoopConfig,
    ) -> list[tuple[str, AgentMessage]]:
        """Steering + asides + follow-ups at the yield boundary, each TAGGED"""
        # with the producer that supplied it.
        #
        # The tag is what lets the outer-loop guard budget the producers
        # separately (see ``_run``). It cannot be recovered later from the
        # messages themselves: a ``CustomMessage`` and an aside are both plain
        # ``AgentMessage``s by the time they are drained, and the producers are
        # the only place that knows which drain a message came from.
        pending: list[tuple[str, AgentMessage]] = []
        if config.get_steering_messages is not None:
            pending.extend(("steering", m) for m in await config.get_steering_messages())
        if config.get_aside_messages is not None:
            pending.extend(
                ("aside", m) for m in _materialize_asides(await config.get_aside_messages())
            )
        if config.get_follow_up_messages is not None:
            pending.extend(("follow-up", m) for m in await config.get_follow_up_messages())
        return pending

    @staticmethod
    def _peek_steering(config: LoopConfig) -> bool:
        """Whether queued STEERING may cancel a running tool."""
        # Steering alone, deliberately narrow: this is the predicate the
        # batch-skip branch reads, and skipping a batch's remaining calls is only
        # ever right when the USER redirected the work.
        peek = (
            config.has_urgent_steering_messages
            if config.has_urgent_steering_messages is not None
            else config.has_steering_messages
        )
        if peek is None:
            return False
        try:
            return bool(peek())
        except Exception:
            return False

    @staticmethod
    def _peek_interrupt(config: LoopConfig) -> bool:
        """Whether ANYTHING wants the running tool to stop now."""
        # Two reasons today: queued steering, and a pending fork waiting for a
        # safe boundary. Spelled as one concept because the tool-cancellation
        # sites genuinely ask that one question — a reader who found the fork
        # check bolted onto something named ``_peek_steering`` would reasonably
        # conclude a fork IS a steer, which is the misreading that leads to a fork
        # injecting a user turn into the parent.
        #
        # The distinction from :meth:`_peek_steering` is not cosmetic: this one
        # may interrupt a tool, and ONLY :meth:`_peek_steering` may skip a batch's
        # remaining calls. See ``LoopConfig.has_pending_fork``.
        if AgentLoop._peek_steering(config):
            return True
        fork = config.has_pending_fork
        if fork is None:
            return False
        try:
            return bool(fork())
        except Exception:
            # Same posture as the steering peek: a host callback that raises
            # must cost an interrupt, never the running turn.
            return False

    # -- deadline wiring ----------------------------------------------------

    @staticmethod
    def _arm_recovery_window(recovery_signal: AbortSignal, delay_s: float) -> asyncio.Task[None]:
        """One task that trips the interrupted-recovery window."""
        # Same shape as ``_wire_deadline``'s timer and for the same reason: the
        # signal is what cuts the stream, a sleeping task only flips it, so the
        # two can never argue. It is cancelled by the same ``finally`` that
        # unwires the caller's deadline and by the first clean turn after it was
        # armed -- a timer that outlives its reason is the leak this shape has
        # already cost this fleet once.

        async def _trip() -> None:
            await asyncio.sleep(delay_s)
            recovery_signal.abort("interrupted-turn recovery window exceeded")

        return asyncio.ensure_future(_trip())

    def _wire_deadline(
        self, config: LoopConfig, signal: AbortSignal | None
    ) -> tuple[AbortSignal | None, asyncio.Task[None] | None]:
        """Arm a timeout task when ``config.deadline`` is set; return the
        (possibly combined) signal and the task to cancel on exit."""
        if config.deadline is None:
            return signal, None
        deadline_signal = AbortSignal()
        delay_s = max(0.0, (config.deadline - time.time() * 1000.0) / 1000.0)

        async def _trip() -> None:
            await asyncio.sleep(delay_s)
            deadline_signal.abort("deadline exceeded")

        task = asyncio.ensure_future(_trip())
        combined = (
            AbortSignal.any_of(signal, deadline_signal) if signal is not None else deadline_signal
        )
        return combined, task

    @staticmethod
    def _unwire_deadline(task: asyncio.Task[None] | None) -> None:
        if task is not None and not task.done():
            task.cancel()


def _materialize_asides(asides: Sequence[Aside]) -> list[AgentMessage]:
    """Invoke aside thunks at injection time and keep the live messages."""
    # A ``None`` result is dropped silently; a :class:`StaleAside` result is
    # dropped too, but its originating :class:`CustomMessage` gets its
    # ``on_discard`` hook fired here. ``on_commit`` is NOT fired here — it
    # fires in :meth:`AgentLoop._drain_pending` when the message actually
    # enters context, so an aborted run never commits pending asides.
    out: list[AgentMessage] = []
    for item in asides:
        message = item() if callable(item) else item
        if message is None:
            continue
        if isinstance(message, StaleAside):
            if message.message.on_discard is not None:
                try:
                    message.message.on_discard()
                except Exception:
                    logger.warning("aside on_discard failed", exc_info=True)
            continue
        out.append(message)
    return out


async def _attach_cited_photos(
    assistant: Message,
    executing: Message,
    candidates: dict[str, AttachmentContent],
    gate: FinalResponseGate | None,
) -> tuple[str, FinalResponseCheck] | None:
    """Settle public photos before MessageEnd, never on a rejected draft."""
    from local_operator.harness.source_photos import cited_photos

    text = assistant.text  # public, already scrubbed prose
    try:
        photos = await asyncio.to_thread(cited_photos, text, candidates)
    except Exception:
        logger.warning("could not match source photos", exc_info=True)
        return None
    if not photos:
        return None
    # Reuse this exact verdict at the retry boundary rather than invoking a
    # host's validator twice. An event subscriber can snapshot the answer now;
    # attaching later would make that snapshot disagree with the journal.
    verdict = (text, gate.check(text)) if gate is not None else None
    if verdict is None or verdict[1].ok:
        assistant.content = [*assistant.content, *photos]
        executing.content = assistant.content  # also cover the private execution copy
        # This append happens AFTER the finalize invalidation and after an
        # await: another thread's estimator could have cached the pre-photo
        # size in the meantime. Drop the message's wire-byte memo again so the
        # next reader measures the photos too.
        try:
            from local_operator.compaction import tokens as _compaction_tokens

            _compaction_tokens.invalidate_message_cache(assistant)
        except ImportError:
            pass
    return verdict


def _last_assistant_text(messages: Sequence[AgentMessage]) -> str | None:
    """The last assistant message's text, or ``None`` when there is none."""
    # Backwards scan, and the distinction between ``None`` and ``""`` is
    # load-bearing: a turn whose assistant message carried no text produced an
    # EMPTY answer (a failing answer under a contract), while a turn with no
    # assistant message at all produced no answer to check (also a failure, but
    # reported differently). Only ``Message`` rows count — a ``CustomMessage``
    # has no ``role``/``text`` pair here and is never an assistant answer.
    for message in reversed(messages):
        if isinstance(message, Message) and message.role == "assistant":
            return message.text
    return None


def validate_tool_arguments(
    tool: AgentTool, arguments: dict[str, Any], raw_arguments: str | None = None
) -> list[str]:
    """Validate ``arguments`` against the tool's JSON-schema ``parameters``.

    Returns a list of human-readable errors (empty = valid); the loop turns
    those into ``is_error`` results back to the model rather than raising.
    Scalar type checks run through pydantic :class:`TypeAdapter`s.
    """
    if raw_arguments:
        try:
            parsed = json.loads(raw_arguments)
            if not isinstance(parsed, dict):
                return ["arguments must be a JSON object"]
        except json.JSONDecodeError as exc:
            return [f"arguments are not valid JSON: {exc}"]

    schema = tool.parameters or {}
    if not schema:
        return []
    errors: list[str] = []
    properties = schema.get("properties", {}) or {}
    required = schema.get("required", []) or []
    for name in required:
        if name not in arguments:
            errors.append(
                f"missing required argument '{name}'"
            )  # i18n: ignore model-facing tool argument error
    for name, value in arguments.items():
        prop_schema = properties.get(name)
        if not isinstance(prop_schema, dict):
            continue
        if name in tool.optional_null_unions:
            # A property ``tools.registry.collapse_optional_nulls`` rewrote from
            # ``anyOf: [T, null]``. Base semantics are restored here rather than
            # the collapsed type being enforced: the union shape is what this
            # loop has always read as "not mine to check" (no top-level
            # ``type``), and several tools ship coercers that accept forms this
            # collapsed type would refuse — ``hub``'s ``to`` takes a bare job id
            # or its JSON, ``jobs``' ``job_id`` takes a number. Enforcing it
            # refused those calls before the tool ever ran (review round 1,
            # MAJOR-1). The tool's own params model is the gate.
            #
            # SCOPED TO MARKED PROPERTIES, deliberately: an unmarked optional
            # property is a schema this harness did not rewrite (an MCP server's
            # own), so it keeps the base treatment, including the error that
            # carries the deferred-tool hint (review round 1, MINOR-1).
            continue
        expected = prop_schema.get("type")
        if expected is None:
            continue
        types = expected if isinstance(expected, list) else [expected]
        if "null" in types and value is None:
            continue
        adapters = [_TYPE_ADAPTERS[t] for t in types if t in _TYPE_ADAPTERS]
        if not adapters:
            continue
        for adapter in adapters:
            try:
                adapter.validate_python(value)
                break
            except ValidationError:
                continue
        else:
            errors.append(
                f"argument '{name}' does not match type {' | '.join(types)}"
            )  # i18n: ignore model-facing tool argument error
    return errors


# ---------------------------------------------------------------------------
# Internal carriers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _InterruptedRecovery:
    """A pending same-route re-ask for an interrupted turn.

    ``requested`` is the spec the failed turn's request was built from -- the
    pin is cancelled when the host no longer resolves to it (a user switch),
    because continuing on the old route would overrule a decision the user
    just made. ``attempted`` is the EFFECTIVE API selector of the attempt
    that actually served the failure, carried FAULT-ONLY on the marked end
    by the failover (a sticky handoff or fallback makes it differ from
    ``requested``): the re-ask goes back to THAT route, never to a guessed
    one. Armed only when the selector is known -- unknown refuses upstream.
    """

    requested: "ModelSpec"
    attempted: "ModelSpec | None"


@dataclass
class _ModelTurnResult:
    """Internal carrier so ``_model_turn`` can return its assembled message
    through the event stream without a second channel."""

    message: Message
    stop_reason: str
    error: str | None = None
    photo_check: tuple[str, FinalResponseCheck] | None = None
    #: The spec the provider call was actually built with, resolved per call.
    #: Carried out so the run loop can act on what it SENT rather than on the
    #: run's snapshot -- the two differ whenever a host resolver is in play, and
    #: a recovery gated on the wrong one of them is a recovery that does not
    #: fire (see the reasoning-echo fill in ``run``).
    model: "ModelSpec | None" = None
    #: The stream died because the MACHINE was offline, not because the provider
    #: answered badly. Carried out to the run loop, which continues such a turn
    #: instead of ending the run on it — see ``MAX_CONNECTIVITY_CONTINUATIONS``.
    connectivity_loss: bool = False
    #: The bare-error finish marker (see ``StreamEndEvent.retryable_interruption``)
    #: -- an eligibility for the same bounded continuation, with the narrower
    #: gates the run loop applies (no complete call, a known effective selector).
    retryable_interruption: bool = False
    #: Effective API selector of the MARKED attempt (fault-only; stamped by
    #: the failover on the forwarded end). The recovery pin without a guess.
    attempted_selector: "ModelSpec | None" = None
    #: How many tool calls this turn emitted and had DROPPED because they
    #: arrived with no name (see ``_model_turn``'s assembly guard). There is no
    #: row to replay for such a call, so only the run loop can tell the model;
    #: carried out for the recovery in ``run``.
    nameless_call_drops: int = 0
    #: Set when the in-stream degeneration guard cut this call's stream (see
    #: ``harness.degeneration``); carried out so the run loop's degeneration
    #: arm, not its ordinary length arm, decides what happens next.
    degenerate: "DegenerationTrip | None" = None
    #: ``provider/model`` of the target that produced ``error``, and the
    #: selector the walk started from when that target was not the selection.
    #: Empty when unknown (a synthesised error, or nothing raised). See
    #: ``ProviderError.provenance``; the run loop copies both onto the end
    #: event so the session's incident names the model that actually failed.
    failure_selector: str = ""
    failure_failover_from: str = ""
    #: Typed evidence about the LAST failed provider request, for the end
    #: event's ``provider_failure`` (``providers/failure_evidence.py``). Set
    #: only on an ``error`` stop raised by a provider failure.
    failure_evidence: "ProviderFailure | None" = None
    #: Set when a scoped budget that owns its own bounded check refused this
    #: request at pre-dispatch (``ScopedRequestBudgetExceeded.graceful`` — the
    #: in-session WEV gate's enforced round cap). The run loop completes
    #: normally and commits NO assistant message: no provider call happened, and
    #: the aborted terminal's empty ``stop_reason="aborted"`` row would be a
    #: phantom "interrupted / stopped by the user" turn on every transcript fold.
    graceful_budget_stop: bool = False
