"""Reconcile provider counts with the exact conversation they measured.

A previous input-token count excludes the answer and every subsequent tool
result. It is useful only with its counted boundary. Keep that boundary in the
conversation owner, and estimate just appended material. Edited old messages,
compaction, tools, system instructions and model changes invalidate calibration.
"""

from __future__ import annotations

import json
import pickle
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

from local_operator.compaction.tokens import (
    estimate_messages_tokens,
    register_invalidator,
)
from local_operator.harness.derived_ids import derived_copy_ids
from local_operator.harness.types import (
    AgentTool,
    AttachmentContent,
    AudioContent,
    ChatRequest,
    DocumentContent,
    ImageContent,
    Message,
    Usage,
)
from local_operator.providers.replay import replay_items


def model_key(request: ChatRequest) -> str:
    return f"{request.model.provider}/{request.model.model_id}"


def _native_key(value: Any) -> Any:
    # Reuse immutable strings (and their cached hash), rather than serializing
    # encrypted continuations again or retaining another copy of their bytes.
    if isinstance(value, dict):
        return tuple((key, _native_key(item)) for key, item in sorted(value.items()))
    if isinstance(value, list):
        return tuple(_native_key(item) for item in value)
    return hash(value) if isinstance(value, str) else value


def _compute_message_key(message: Message) -> tuple[Any, ...]:
    # Strings cache their Python hash, so revisiting long immutable history
    # does not encode it again. Include content rather than only stable ids:
    # pruning and restored/editable transcripts can retain an id after an edit.
    #
    # MEDIA blocks (image, audio) key on (type, bytes, mime) — the same shape
    # for both, because both carry data + mime_type and a changed payload must
    # change the key for the same reason an id-preserving edit must: the
    # measure this key feeds is only valid for the exact conversation counted.
    # OUTPUT artifacts key on (type, kind, digest, size): the digest IS the
    # content identity, so a regenerated or swapped artifact re-measures for
    # the same reason an id-preserving edit does. `.data`/`.text` do not exist
    # on this block, and the older arms raised on it — measured on a hot path:
    # every provider stream call measures first, so ONE artifact in a
    # conversation's history killed the next request before dispatch (agent
    # review round 1, F2).
    #
    # DOCUMENTS have no `.text` either, and the same class of defect returned
    # with them: every document-bearing turn died at this key before dispatch
    # (QA round 1, Q1/Q2 — `'DocumentContent' object has no attribute 'text'`,
    # durable across restarts because the row stays in history). They key on
    # the store digest when one exists and on the payload hash otherwise, plus
    # the facts the fallback text prints (mime, bytes, filename) so a renamed
    # re-send re-measures — the wire header names the file.
    return (
        message.id,
        message.role,
        tuple(
            (
                (block.type, hash(block.data), block.mime_type)
                if isinstance(block, (ImageContent, AudioContent))
                else (
                    (
                        block.type,
                        block.kind,
                        block.attachment,
                        block.size_bytes,
                    )
                    if isinstance(block, AttachmentContent)
                    else (
                        (
                            block.type,
                            block.digest if block.digest else hash(block.data),
                            block.mime_type,
                            block.bytes,
                            block.filename,
                        )
                        if isinstance(block, DocumentContent)
                        else (block.type, hash(block.text))
                    )
                )
            )
            for block in message.content
        ),
        tuple(
            (call.id, call.name, json.dumps(call.arguments, sort_keys=True))
            for call in message.tool_calls
        ),
        message.tool_call_id,
        message.tool_name,
        _native_key((message.provider_payload or {}).get("native_replay")),
        message.usage.reasoning_tokens if message.usage else 0,
    )


#: The request-key memo is bounded, like the token estimator's cache it sits
#: beside. One entry per distinct live message object (its id plus a weakref,
#: so a rebuilt object reusing an old id never inherits a stale key); a long
#: history retains only hashes and the tool-call JSON strings it has already
#: built, not copies of text/images. 4096 entries covers this host's long
#: histories without letting an unbounded conversation grow process memory.
_MESSAGE_KEY_CACHE_MAX = 4096
_MessageKeyCacheEntry = tuple[weakref.ReferenceType[Message], tuple[Any, ...], tuple[Any, ...]]
_MESSAGE_KEY_CACHE: "OrderedDict[str, _MessageKeyCacheEntry]" = OrderedDict()
_MESSAGE_KEY_CACHE_LOCK = threading.Lock()
_MESSAGE_KEY_CACHE_GENERATION = 0


def _dynamic_message_part(message: Message) -> tuple[Any, ...]:
    """The cheap tail callers update in place without an explicit invalidation.

    ``provider_payload`` and ``usage.reasoning_tokens`` are finalized by the
    loop and by replay rewriting; a wire-key reader must see those updates
    even when no message-cache invalidator ran. Content and tool-call
    arguments are the expensive, immutable-between-edits part and live in the
    cached body; edits there use the documented invalidation handshake.
    """
    return (
        message.id,
        message.role,
        message.tool_call_id,
        message.tool_name,
        _native_key((message.provider_payload or {}).get("native_replay")),
        message.usage.reasoning_tokens if message.usage else 0,
    )


def _message_key(message: Message) -> tuple[Any, ...]:
    """The stable identity of ``message`` as sent, memoised across rounds.

    ``measure_request`` runs before every provider round and the request
    history is the same objects plus a small suffix, so re-hashing every old
    text block and re-serialising every old tool-call argument is repeated
    O(history) work on the pre-dispatch critical path. The token estimator
    already memoises per message id; this brings the request key under the
    same invalidation contract. A cache entry stores the message's weakref
    and only answers for that exact live object: a rebuilt message that reuses
    an id recomputes, while an in-place edit calls
    ``invalidate_message_cache`` and drops both the id and its derived-copy
    suffixes (the same handshake the token cache uses). The cheap mutable
    tail (native replay payload, reasoning usage) is re-read on every call, so
    a finalized field is never hidden by an un-invalidated cache entry. An
    invalidation that lands while this thread is computing the key bumps the
    generation; the late result is returned to this caller but not inserted,
    so the mutation cannot be lost behind a stale cache entry.
    """
    dynamic = _dynamic_message_part(message)
    with _MESSAGE_KEY_CACHE_LOCK:
        generation = _MESSAGE_KEY_CACHE_GENERATION
        entry = _MESSAGE_KEY_CACHE.get(message.id)
        if entry is not None:
            reference, cached, signature = entry
            if reference() is message and signature == dynamic:
                _MESSAGE_KEY_CACHE.move_to_end(message.id)
                return cached
    key = _compute_message_key(message)
    with _MESSAGE_KEY_CACHE_LOCK:
        # An invalidate that raced the unlocked compute found no entry to pop;
        # the generation change is what tells this writer its result is now
        # the pre-edit snapshot. Serve it to this caller, but leave the cache
        # empty so the next reader computes from the current message.
        if generation == _MESSAGE_KEY_CACHE_GENERATION:
            _MESSAGE_KEY_CACHE[message.id] = (weakref.ref(message), key, dynamic)
            _MESSAGE_KEY_CACHE.move_to_end(message.id)
            while len(_MESSAGE_KEY_CACHE) > _MESSAGE_KEY_CACHE_MAX:
                _MESSAGE_KEY_CACHE.popitem(last=False)
    return key


def _drop_cached_message_keys(message: Message) -> None:
    """Forget the key for an edited message and any derived copy of it."""
    global _MESSAGE_KEY_CACHE_GENERATION
    ids = (message.id, *derived_copy_ids(message.id))
    with _MESSAGE_KEY_CACHE_LOCK:
        _MESSAGE_KEY_CACHE_GENERATION += 1
        for message_id in ids:
            _MESSAGE_KEY_CACHE.pop(message_id, None)


def _clear_message_key_cache() -> None:
    """Drop all memo entries (tests and memory-pressure callers)."""
    global _MESSAGE_KEY_CACHE_GENERATION
    with _MESSAGE_KEY_CACHE_LOCK:
        _MESSAGE_KEY_CACHE_GENERATION += 1
        _MESSAGE_KEY_CACHE.clear()


register_invalidator(_drop_cached_message_keys)


#: Tool schemas are the other repeated pre-dispatch serialisation: 32
#: production-like tools measure 190 KB of canonical JSON and ~0.8 ms of
#: ``json.dumps(..., sort_keys=True)`` on every provider round, while the tool
#: objects and their parameters are the same across rounds. A bounded per-tool
#: memo keeps that vocabulary out of each measurement.
#:
#: The entry is valid only for the same live tool object (weakref identity),
#: the same name and description, and exactly the same parameters. The last
#: check compares a ``pickle.dumps(parameters)`` snapshot rather than dict
#: equality: pickle preserves insertion order and Python types, so an in-place
#: schema edit (including ``1`` → ``1.0`` or ``True`` → ``1``, which dict
#: equality treats as equal) always misses and recomputes. Equal snapshots
#: imply an identical ``sort_keys=True`` JSON string, so the cached schema can
#: be returned byte-for-byte. Nothing has to call an invalidator and no
#: external state is read: the snapshot is the invalidation check itself.
#:
#: 256 entries bounds retained bytes (32 tools ≈ 190 KB JSON + 28 KB snapshot;
#: both strings/bytes; no message text). Weakrefs mean a dead tool never pins
#: its schema, and a new object that happens to reuse an ``id`` fails the
#: weakref check and overwrites the entry. Eviction is LRU by tool identity.
_TOOL_SCHEMA_CACHE_MAX = 256
_ToolSchemaCacheEntry = tuple["weakref.ReferenceType[AgentTool]", bytes, str, str, str]
_TOOL_SCHEMA_CACHE: "OrderedDict[int, _ToolSchemaCacheEntry]" = OrderedDict()
_TOOL_SCHEMA_CACHE_LOCK = threading.Lock()


def _clear_tool_schema_cache() -> None:
    """Drop all memo entries (tests and memory-pressure callers)."""
    with _TOOL_SCHEMA_CACHE_LOCK:
        _TOOL_SCHEMA_CACHE.clear()


def _tool_schema_json(tool: AgentTool) -> str:
    """The canonical JSON schema for ``tool``, memoised by live object.

    See the cache comment above: the pickle snapshot validates the whole
    parameters structure on every hit (measured ~0.17 ms for 32 tools against
    ~0.81 ms to re-serialise), so in-place edits and type changes cannot hide
    behind the entry. The JSON text returned is identical to
    ``json.dumps(tool.parameters, sort_keys=True)``.
    """
    key = id(tool)
    with _TOOL_SCHEMA_CACHE_LOCK:
        entry = _TOOL_SCHEMA_CACHE.get(key)
    snapshot: bytes | None = None
    if entry is not None:
        reference, cached_snapshot, cached_name, cached_description, schema = entry
        if (
            reference() is tool
            and cached_name == tool.name
            and cached_description == tool.description
        ):
            snapshot = pickle.dumps(tool.parameters)
            if snapshot == cached_snapshot:
                with _TOOL_SCHEMA_CACHE_LOCK:
                    if key in _TOOL_SCHEMA_CACHE:
                        _TOOL_SCHEMA_CACHE.move_to_end(key)
                return schema
    if snapshot is None:
        snapshot = pickle.dumps(tool.parameters)
    schema = json.dumps(tool.parameters, sort_keys=True)
    with _TOOL_SCHEMA_CACHE_LOCK:
        _TOOL_SCHEMA_CACHE[key] = (
            weakref.ref(tool),
            snapshot,
            tool.name,
            tool.description,
            schema,
        )
        _TOOL_SCHEMA_CACHE.move_to_end(key)
        while len(_TOOL_SCHEMA_CACHE) > _TOOL_SCHEMA_CACHE_MAX:
            _TOOL_SCHEMA_CACHE.popitem(last=False)
    return schema


@dataclass(frozen=True)
class RequestMeasure:
    model: str
    prefix: tuple[Any, ...]
    messages: tuple[tuple[Any, ...], ...]
    tokens: int
    native_tokens: int = 0


def measure_request(request: ChatRequest) -> RequestMeasure:
    tools = tuple((tool.name, tool.description, _tool_schema_json(tool)) for tool in request.tools)
    prefix_chars = sum(map(len, request.system_blocks)) + sum(
        len(name) + len(description) + len(schema) for name, description, schema in tools
    )
    return RequestMeasure(
        model_key(request),
        (request.model.base_url, tuple(request.system_blocks), tools),
        tuple(_message_key(message) for message in request.messages),
        estimate_messages_tokens(request.messages) + prefix_chars // 4,
    )


class ContextTokenTracker:
    """One bounded baseline per conversation, with no transcript serialization."""

    def __init__(self) -> None:
        self.baseline: RequestMeasure | None = None
        self.provider_tokens = 0

    def estimate(self, measured: RequestMeasure, slope: float) -> int | None:
        reconciled = self.reconcile(measured, slope)
        return reconciled[0] if reconciled is not None else None

    def reconcile(self, measured: RequestMeasure, slope: float) -> tuple[int, int] | None:
        """Return scaled admission sizing and unscaled refusal evidence.

        The output reservation may conservatively inflate new local tokens;
        a refusal must not turn that optional safety margin into measured
        usage. Both numbers retain the same authoritatively counted prefix.
        """
        previous = self.baseline
        if (
            previous is None
            or previous.model != measured.model
            or previous.prefix != measured.prefix
            or measured.messages[: len(previous.messages)] != previous.messages
        ):
            return None
        native_delta = max(0, measured.native_tokens - previous.native_tokens)
        delta = max(0, measured.tokens - previous.tokens - native_delta)
        # Provider-reported reasoning is already on the provider's ruler;
        # only the locally tokenized visible suffix needs the family margin.
        return (
            self.provider_tokens + native_delta + int(delta * slope),
            self.provider_tokens + native_delta + delta,
        )

    def record(self, measured: RequestMeasure, usage: Usage) -> None:
        # A fallback may have a different tokenizer and a transformed prefix.
        # Its usage cannot calibrate the request originally given to the router.
        if usage.provider and usage.model_id:
            if f"{usage.provider}/{usage.model_id}" != measured.model:
                self.baseline = None
                return
        if usage.context_tokens:
            self.baseline = measured
            self.provider_tokens = usage.context_tokens


class ContextBinding:
    """Bind a request's calibration to what its selected wire client replays.

    Credential choice happens after SessionStreamFn prepares a request. A
    pre-route native count could include reasoning that a different account,
    endpoint or protocol cannot replay. This small local object lets the body
    builder finalize the already-tokenized measure and the usage observer save
    that exact boundary. Failed attempts never advance the tracker.
    """

    def __init__(self, tracker: ContextTokenTracker, measured: RequestMeasure) -> None:
        self.tracker = tracker
        self.initial = measured
        self.measured = measured


def bind_native_context(
    request: ChatRequest,
    endpoint: str,
    protocol: str,
    scope: str | None,
    slope: float,
    extra_native_tokens: int = 0,
    *,
    selected_native: list[Any] | None = None,
    replay_floor: str | None = None,
) -> ChatRequest:
    """Finalize native admission after credentials and replay validity are known.

    OpenAI can discard reasoning preceding the latest user turn. Invalidate
    calibration at that boundary and count only continuations after it, using
    reported reasoning tokens. Google thought signatures are retained protocol
    bytes, but its thoughtsTokenCount measures generated work, not evidence of
    charged input on replay; never convert that output counter into input.

    ``extra_native_tokens`` carries reasoning bytes the BODY BUILDER adds rather
    than replays, and it is a parameter rather than a second calculation here
    because the builder is the only layer that knows which turns it filled in:
    a model that requires a reasoning echo gets a placeholder on every assistant
    turn it has no reasoning for (``replay.REASONING_ECHO_PLACEHOLDER``), and the
    API concatenates that echo into the context and bills it as input. Counting
    it here keeps a request's calibration from silently under-counting what the
    provider is about to read.
    """
    last_user = next(
        (
            index
            for index in range(len(request.messages) - 1, -1, -1)
            if request.messages[index].role == "user"
        ),
        -1,
    )
    validity = []
    reasoning = extra_native_tokens
    # The inline-UI replay floor: messages before it are rendered WITHOUT their
    # native thinking blocks, so counting those blocks as replayed input would
    # over-state admission. Mirrors the Anthropic renderer's gate.
    floor_index: int | None = None
    if (
        replay_floor is not None
        and protocol == "anthropic-messages"
        and request.inline_ui_hint is not None
    ):
        # An absent floor id means the floor message was compacted away; the
        # remaining messages were all signed under the head row (index 0).
        floor_index = next(
            (
                index
                for index, message in enumerate(request.messages)
                if getattr(message, "id", None) == replay_floor
            ),
            0,
        )
    for index, message in enumerate(request.messages):
        # Bedrock serializers can supply the exact selection from their prefix
        # check so admission cannot revive a rejected block.
        native = (
            selected_native[index]
            if selected_native is not None
            else replay_items(message, request.model, endpoint, protocol, scope)
        )
        if floor_index is not None and index < floor_index:
            native = None
        if selected_native is not None and protocol == "anthropic-messages":
            # A splice may keep some thinking in this row. A boolean would
            # reuse an authoritative baseline that includes the removed blocks.
            validity.append(
                tuple(
                    _native_key(item)
                    for item in (native or [])
                    if item.get("type") in ("thinking", "redacted_thinking")
                )
            )
        else:
            validity.append(native is not None)
        if protocol == "bedrock-converse" and native is not None:
            reasoning += sum(
                max(1, len(json.dumps(item["reasoningContent"], ensure_ascii=False)) // 4)
                for item in native
                if "reasoningContent" in item
            )
        if protocol == "openai-chat" and native is not None:
            # Compatible servers replay literal reasoning, including before the
            # latest user turn. Count those bytes rather than assuming the
            # Responses API's encrypted-state accounting applies here too.
            reasoning += sum(
                max(1, len(value) // 4)
                for item in native
                for key in ("reasoning_content", "reasoning")
                if isinstance((value := item.get(key)), str) and value
            )
        if protocol == "anthropic-messages" and native is not None:
            # Anthropic reads replayed thinking as input. It is absent from the
            # visible estimate, including on cold/restored or edited histories.
            # Count literal thinking; redacted data is opaque, so encoded size
            # is a conservative local estimate, never an output-token counter.
            reasoning += sum(
                max(1, len(value) // 4)
                for item in native
                for key in ("thinking", "data")
                if item.get("type") in ("thinking", "redacted_thinking")
                and isinstance((value := item.get(key)), str)
                and value
            )
        if (
            protocol == "openai-responses"
            and native is not None
            and any(
                item.get("type") == "reasoning" and item.get("encrypted_content") for item in native
            )
            and index > last_user
            and message.usage is not None
        ):
            reasoning += max(0, message.usage.reasoning_tokens)
    update: dict[str, Any] = {"native_context_tokens": reasoning}
    binding = request.context_binding
    if isinstance(binding, ContextBinding):
        base = binding.initial
        if base.model != model_key(request):
            base = measure_request(request)
        measured = replace(
            base,
            prefix=(
                *base.prefix,
                protocol,
                endpoint,
                scope,
                # Responses discards earlier-turn thinking; Anthropic keeps
                # its signed history across user turns, so a new user must NOT
                # reset calibration (or its provider-measured cache-TTL hint).
                (
                    request.messages[last_user].id
                    if last_user >= 0 and protocol not in ("anthropic-messages", "bedrock-converse")
                    else None
                ),
            ),
            messages=tuple((key, valid) for key, valid in zip(base.messages, validity)),
            tokens=base.tokens + reasoning,
            native_tokens=reasoning,
        )
        binding.measured = measured
        pair = binding.tracker.reconcile(measured, slope)
        update.update(
            {
                "context_tokens_hint": pair[0] if pair else request.context_tokens_hint,
                "context_tokens_hint_measured": pair[1] if pair else None,
                "context_tokens_hint_model": model_key(request) if pair else None,
            }
        )
    return request.model_copy(update=update)
