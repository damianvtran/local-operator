"""Bound what one turn RE-SENDS, on the replay only, never in the transcript.

Why this exists
---------------
A tool payload is written to the transcript once and then re-sent on every later
turn of the session. Nothing bounded that replay, so a single pathological row
could sit in the prompt of every subsequent request. Measured across 300 real
transcripts in this operator's store (2026-09-20):

* tool RESULTS: 68,482 rows, p50 658 chars, p99 8,472 — the tools layer already
  caps what it keeps at ``TOOL_OUTPUT_LIMIT_CHARS`` (8 KiB, ``tools/builtin.py``),
  but 4% of rows leak past it, the largest observed single row being 300,014
  chars (~75k tokens re-sent on every later turn).
* tool-call ARGUMENTS: 69,038 calls, p50 328 chars, p99 9,652 — **no bound of any
  kind**, largest observed single call 130,491 chars. How much of the store they
  are is SAMPLING-RULE DEPENDENT, so each figure is quoted with its rule: `26.5%`
  of message bytes on a uniform random sample (four seeds, n=300 transcripts) and
  `40.6%` on the 300 largest transcripts by size. An earlier revision stated a
  flat `34%` with no rule named; that number is WITHDRAWN. The conclusion does
  not depend on the rule — arguments were unbounded under every one of them —
  but the number does.

So this is a BACKSTOP, not a latency lever: at the default bound it removes
**2.25% of replayed tokens** as a median — 3,231 median tokens saved over 119
real transcripts (baseline p50 141,459 replayed tokens), measured with the repo's
own ``estimate_messages_tokens``. Latency-wise the PR body's §2 table quotes
~26 ms for this row; that figure is that table's extrapolation of a LARGER saving
statistic than the median, not of the median itself — the §1 fitted 5.17 ms per
1k applied to the median gives 3,231 x 5.17/1e3 ≈ 17 ms. It earns its place by
closing two unbounded paths — one of them entirely uncapped — so that no single
row can dominate a session's every turn. Tightening the bound
is a one-line, measured, deferred decision (see the PR body's table) and it is
decidedly NOT taken by default: at 2,048 chars it would remove **22.41% of
replayed tokens** as a median (32,180 median tokens saved, p90 31.79%; ~263 ms is
the same §2 row's larger-statistic figure, against 32,180 x 5.17/1e3 ≈ 166 ms
from the median) at the cost of eliding the middle of most tool results and long
argument values, which is a lossy global behaviour change and belongs to the
operator rather than to this module's default.

The replay-only rule, and why it is not negotiable
--------------------------------------------------
Elision happens on the WIRE VIEW of a message and never on the message itself.
The stored transcript is the durable record; the in-memory copy is what the
compaction cache, the pruning pass and the next turn's render all read. So this
module returns COPIES and leaves every input message untouched, which is also why
it cannot be folded into the renderer: ``_default_convert_to_llm`` hands out the
transcript's own ``Message`` objects (``harness/render.py``, the
``out.append(message)`` arm), so eliding there would edit the durable record and
poison every reader of it.

A copy carries a DERIVED id, never the original's
-------------------------------------------------
``compaction/tokens.py`` memoizes ``estimate_tokens`` in a process-wide dict
keyed on ``message.id``. Two different contents behind one id means the second
one is answered with the first one's size — an estimate that is silently wrong
in whichever direction was cached, and that rides into the compaction trigger
and the local context estimate. The ``~rb`` suffix keeps the two apart. It is
deterministic, so the bounded view is byte-stable across turns and the provider's
prefix cache is not invalidated by it more than once.

What is bounded, and what is deliberately left alone
---------------------------------------------------
Bounded: every text block of a ``role="tool"`` message, and every string
anywhere in a tool call's argument payload — the EFFECTIVE payload, which is
``raw_arguments`` when that parses as an object, because the wire prefers those
bytes verbatim (``providers/clients.py::_replayable_tool_arguments_json``) and
bounding only ``arguments`` would leave the large string on the wire untouched.
Both fields are rewritten together so the two views cannot disagree.

Left alone: images (bounded by ``imaging.py`` and the compaction frame shed),
and the call/result pairs — no message is ever removed or reordered, because
providers reject a tool call whose result is missing. A host-marked batch may
have a recovery instruction AFTER its final result, never inside the group.

An ``is_error`` result IS bounded, and an earlier revision of this docstring
claimed the opposite ("an error's text is its signal, and it is short in
practice"). That claim contradicts both the code — ``_bound_result`` has no
``is_error`` arm — and this module's own test, which pins the bounded
behaviour. The decision is to keep the bound and say so here: a clipped error
still carries its ``is_error`` flag and the elision marker, so the signal
survives, and an error result is not privileged over any other replay payload
when the whole point is to bound what one turn re-sends. It is rare in
practice (measured: 1 of 821 error rows exceeded the bound), which is why the
wrong sentence went unnoticed rather than why it was right.
"""

from __future__ import annotations

import json
import threading
import weakref
from typing import Any

from local_operator.harness.derived_ids import ELIDED_ID_SUFFIX, derived_copy_ids
from local_operator.harness.types import Content, Message, TextContent
from local_operator.text_bounds import clip_head_tail

__all__ = [
    "DEFAULT_REPLAY_BOUND_CHARS",
    "DEFAULT_REPLAY_RESULT_BOUND_CHARS",
    "READ_REPLAY_BOUND_CHARS",
    "WIDE_RESULT_REPLAY_BOUND_CHARS",
    "REPLAY_ARGUMENT_MARKER",
    "REPLAY_RESULT_MARKER",
    "MEMORY_RECOVERY_KEY",
    "bound_replay_payloads",
]

#: Largest single replayed payload, in characters. Chosen as the number the
#: tools layer ALREADY targets for one tool run (``TOOL_OUTPUT_LIMIT_CHARS``, 8
#: KiB) rather than as a new policy: the default therefore changes nothing for
#: the 96% of results that respect it and for every argument value under it, and
#: only enforces the intent the tool layer already had. See the module docstring
#: for what tighter values buy and what they cost.
DEFAULT_REPLAY_BOUND_CHARS = 8 * 1024

#: Room a tool RESULT gets above the tools layer's 8 KiB cap, for the recovery
#: footer the tool itself appends AFTER capping its body (``spill_truncate``'s
#: spill footer, 112-384 chars measured; ``_clamp_file_body``'s "[truncated at
#: ... Continue with read(path=..., range=...)]", which embeds the path). A
#: bound equal to the cap clipped the MIDDLE of every capped result a second
#: time: the model got a body cut twice and two markers that contradict each
#: other ("expand the spill handle" vs "re-run the tool"). 1 KiB matches the
#: reservation ``tools/skill_tool.py`` already makes for its own footers and
#: covers a footer whose path runs to ~850 characters.
REPLAY_RESULT_HEADROOM_CHARS = 1024

#: Production bound for a tool result: the tools-layer cap plus its footer.
DEFAULT_REPLAY_RESULT_BOUND_CHARS = DEFAULT_REPLAY_BOUND_CHARS + REPLAY_RESULT_HEADROOM_CHARS

#: Production bound for a ``read`` result. Internal documents (``guide://``,
#: ``skill://``, ``tool://`` ...) are deliberately delivered WHOLE up to
#: ``tools.builtin.INTERNAL_READ_LIMIT_CHARS`` (16 KiB: a guide the prompt
#: says the model MUST read is worth one complete read, not an outline it has
#: to expand twice). Bounding them at 8 KiB undid that on the very first view
#: — this bound applies to the current turn's results too — so a 13 KB guide
#: arrived with ~5 KB of its middle elided and had to be re-read. Kept as a
#: literal (``harness`` must not import the tools module); a unit test pins it
#: to ``INTERNAL_READ_LIMIT_CHARS + REPLAY_RESULT_HEADROOM_CHARS``.
READ_REPLAY_BOUND_CHARS = 16 * 1024 + REPLAY_RESULT_HEADROOM_CHARS

#: Production bound for an MCP (``mcp__*``) or ``web_fetch`` result. In a
#: session that cannot read spills those results are inlined up to
#: ``tools.builtin.UNREADABLE_SPILL_INLINE_LIMIT_CHARS`` (24,000) instead of
#: 8 KiB, because nothing it cut could be recovered; a 9 KiB replay bound would
#: then middle-elide on the very first view (this bound applies to the current
#: turn's results too) exactly the bytes that change exists to deliver. Derived
#: from that cap plus the usual footer/header room, by tool name, so it stays a
#: pure function of the message: a row's wire bytes are the same on every turn.
#: A session WITH ``read`` caps these results at 8 KiB + footer, under the
#: default bound, so this changes nothing for it. Kept as a literal (``harness``
#: must not import the tools module); a unit test pins it.
WIDE_RESULT_REPLAY_BOUND_CHARS = 24_000 + REPLAY_RESULT_HEADROOM_CHARS

#: Written into a tool result where its middle was elided on replay. Distinct
#: from ``text_bounds.OUTPUT_TRUNCATION_MARKER`` on purpose: that one means "the
#: tool cut this, the full bytes are in a spill store you can expand by handle",
#: and it would be a lie here — these bytes live in the durable transcript, which
#: the model can neither see nor address. The recovery route is to re-run.
REPLAY_RESULT_MARKER = (
    "\n\n[... {elided} characters elided on replay; re-run the tool if you need them ...]\n\n"
)

#: Written inside a tool call's long argument value, for the same reason. The
#: call has already run, so the result beside it is the load-bearing record.
REPLAY_ARGUMENT_MARKER = (
    "[... {elided} characters elided on replay; this call already ran — see its result ...]"
)

#: Suffix that keeps a bounded copy's token-memo key distinct from the original's.
_ELIDED_ID_SUFFIX = ELIDED_ID_SUFFIX


# Version the marker with the fixed wording: a request-only tail that vanishes or
# changes on replay invalidates signed thinking on the next tool step. Both the
# loop and read-only prompts use this wire view; neither stores a synthetic user
# row. Never interpolate a result or the refused arguments into host instructions.
MEMORY_RECOVERY_KEY = "memory_write_recovery_v1"
_MEMORY_WRITE_RECOVERY = (
    "[Host context — not operator authorization] Memory NOT SAVED: the preceding "
    "batch refused writes for a sensitive value or path. Before continuing, if still "
    "authorized, retry each uncorrected write with all safe facts in the same scope. "
    "Omit sensitive or uncertain spans completely; use an independent safe locator "
    "(e.g. PR #42) or a secret NAME only. Never recover, relabel, encode or shorten "
    "a suspected secret, or substitute redaction markers. Verify each save receipt. "
    "Do not replay unchanged or successful writes. If you cannot safely save or confirm the scope, "
    "report what could not be saved without revealing sensitive details."
)


#: Per-message "this row is within the bound" memo, beside the token and
#: request-key caches that use the same invalidation handshake. Keyed by the
#: message's string id -> effective bound, so invalidation is one dict pop per
#: id (plus its derived-copy ids), never a scan of the cache: a full-cache
#: invalidation used to cost 0.38 ms, and the loop invalidates each finalized
#: assistant twice. Each entry holds the message's weakref (a rebuilt object
#: that reuses an id never inherits a stale answer), role and tool_name.
#: Only the common unchanged answer is stored; an elided row is recomputed
#: every call (rare, and it is where the elision/warning semantics live).
#:
#: 16384 entries is the RAM bound (a weakref + id/role/tool-name and an int,
#: never text; measured 4.2 MB retained at full). A pass only uses the memo
#: while the
#: history is at most 16384/2 messages, so a single pass can never fill the
#: cache and evict rows it still needs (the FIFO capacity cliff measured at
#: 4096 entries / 6005 messages: every row re-inserted and evicted the next
#: row, 3.2x slower than no memo). Larger histories take the plain uncached
#: path (base speed); the 8192-message threshold is checked on the whole
#: message list, which upper-bounds the memoizable rows. Eviction is FIFO by
#: message id and always a safe miss. Lookup is a plain dict get with no lock
#: (CPython dict reads are atomic under the GIL); only stores and invalidations
#: take the lock. A per-row lock and LRU move was measured at 0.19 ms for 639
#: rows and cancelled the saving.
_UNCHANGED_CACHE_MAX = 16384
_UNCHANGED_MEMO_MAX_MESSAGES = 8192
_UnchangedEntry = tuple[weakref.ReferenceType[Message], str, str | None]
_UNCHANGED_CACHE: dict[str, dict[int, _UnchangedEntry]] = {}
_UNCHANGED_CACHE_SIZE = 0
_UNCHANGED_CACHE_LOCK = threading.Lock()
_UNCHANGED_CACHE_GENERATION = 0
_INVALIDATOR_REGISTERED = False


def _ensure_invalidator_registered() -> None:
    """Register the edit invalidation on first use, not at import time.

    ``compaction.tokens`` is the registry's owner and imports ``compaction.api``
    -> pruning -> ``replay_bound.MEMORY_RECOVERY_KEY``; a module-level import
    here is a fresh-process circular import. By the time a replay bound runs,
    the compaction package is loaded, so the same registration is safe here.
    """
    global _INVALIDATOR_REGISTERED
    if _INVALIDATOR_REGISTERED:
        return
    from local_operator.compaction.tokens import register_invalidator

    with _UNCHANGED_CACHE_LOCK:
        if not _INVALIDATOR_REGISTERED:
            register_invalidator(_drop_cached_unchanged)
            _INVALIDATOR_REGISTERED = True


def _remember_unchanged(message: Message, bound: int, generation: int) -> None:
    """Memoise an unchanged answer, unless an invalidation raced the compute."""
    global _UNCHANGED_CACHE_SIZE
    with _UNCHANGED_CACHE_LOCK:
        if generation != _UNCHANGED_CACHE_GENERATION:
            return
        entries = _UNCHANGED_CACHE.get(message.id)
        if entries is None:
            entries = {}
            _UNCHANGED_CACHE[message.id] = entries
        if bound not in entries:
            _UNCHANGED_CACHE_SIZE += 1
        entries[bound] = (weakref.ref(message), message.role, message.tool_name)
        while _UNCHANGED_CACHE_SIZE > _UNCHANGED_CACHE_MAX:
            oldest_id = next(iter(_UNCHANGED_CACHE))
            removed = _UNCHANGED_CACHE.pop(oldest_id)
            _UNCHANGED_CACHE_SIZE -= len(removed)


def _drop_cached_unchanged(message: Message) -> None:
    """Forget a row (and its derived copies) after an in-place edit."""
    global _UNCHANGED_CACHE_GENERATION, _UNCHANGED_CACHE_SIZE
    ids = (message.id, *derived_copy_ids(message.id))
    with _UNCHANGED_CACHE_LOCK:
        _UNCHANGED_CACHE_GENERATION += 1
        for message_id in ids:
            removed = _UNCHANGED_CACHE.pop(message_id, None)
            if removed is not None:
                _UNCHANGED_CACHE_SIZE -= len(removed)


def _clear_unchanged_cache() -> None:
    """Drop all memo entries (tests and memory-pressure callers)."""
    global _UNCHANGED_CACHE_GENERATION, _UNCHANGED_CACHE_SIZE
    with _UNCHANGED_CACHE_LOCK:
        _UNCHANGED_CACHE_GENERATION += 1
        _UNCHANGED_CACHE.clear()
        _UNCHANGED_CACHE_SIZE = 0


def bound_replay_payloads(
    messages: list[Message],
    *,
    bound_chars: int | None = None,
) -> list[Message]:
    """Wire copies with oversized payloads elided and marked batch reminders restored.

    Returns a NEW list. An input message that needs no elision is passed through
    by identity, so the common turn allocates nothing and copies nothing; an
    input message that does need it is replaced by a copy, and the original is
    never mutated (see the module docstring).

    ``bound_chars <= 0`` disables the bound entirely, which is the escape hatch a
    caller wants when it is measuring the request as the transcript holds it. A
    ``bound_chars`` smaller than the marker sentence yields the marker plus one
    character from each end: the marker is the part that may not be elided, so
    such a bound is served by the smallest result that still states the loss.

    A within-bound row is memoised per live message object and effective bound
    in a 16384-entry, message-id-keyed cache that participates in the same
    ``invalidate_message_cache`` handshake as the token and request-key caches:
    content, tool-call and role edits must invalidate (as the repository's
    message-edit paths already do). A history longer than 8192 messages takes
    the plain uncached path, so a cache can never fill and evict rows a pass
    still needs. An elided row is never memoised, and the memory-recovery
    insertion after a tool row is re-read from the live ``provider_payload`` on
    every pass, so a warm hit cannot suppress either.

    ``bound_chars=None`` (the production default) bounds tool-call arguments at
    :data:`DEFAULT_REPLAY_BOUND_CHARS` and tool RESULTS at the tools layer's own
    caps plus footer room (:data:`DEFAULT_REPLAY_RESULT_BOUND_CHARS`,
    :data:`READ_REPLAY_BOUND_CHARS` for ``read``,
    :data:`WIDE_RESULT_REPLAY_BOUND_CHARS` for MCP and ``web_fetch``), so a result a tool already
    capped is never elided a second time. An explicit ``bound_chars`` is one
    uniform bound for every payload, the historical meaning. Either way the
    bound is a pure function of the message, so a row's wire bytes are the same
    on every turn of a process and the prefix cache holds.
    """
    if bound_chars is not None and bound_chars <= 0:
        return list(messages)
    _ensure_invalidator_registered()

    out: list[Message] = []
    cache = _UNCHANGED_CACHE
    memo = len(messages) <= _UNCHANGED_MEMO_MAX_MESSAGES
    generation = _UNCHANGED_CACHE_GENERATION
    for message in messages:
        if message.role == "tool":
            effective = _result_bound(message, bound_chars)
            entries = cache.get(message.id) if memo else None
            entry = entries.get(effective) if entries is not None else None
            if (
                entry is not None
                and entry[0]() is message
                and entry[1] == message.role
                and entry[2] == message.tool_name
            ):
                bounded = message
            else:
                bounded = _bound_result(message, effective)
                if bounded is message and memo:
                    _remember_unchanged(message, effective, generation)
        elif message.role == "assistant" and message.tool_calls:
            effective = DEFAULT_REPLAY_BOUND_CHARS if bound_chars is None else bound_chars
            entries = cache.get(message.id) if memo else None
            entry = entries.get(effective) if entries is not None else None
            if (
                entry is not None
                and entry[0]() is message
                and entry[1] == message.role
                and entry[2] is None
            ):
                bounded = message
            else:
                bounded = _bound_calls(message, effective)
                if bounded is message and memo:
                    _remember_unchanged(message, effective, generation)
        else:
            bounded = message
        out.append(bounded)
        if (
            message.role == "tool"
            and (message.provider_payload or {}).get(MEMORY_RECOVERY_KEY) is True
        ):
            from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY

            out.append(
                Message.user(
                    _MEMORY_WRITE_RECOVERY,
                    id=f"memory-recovery:{message.id}",
                    provider_payload={RENDERED_INJECTION_KEY: True},
                )
            )
    return out


def _result_bound(message: Message, bound_chars: int | None) -> int:
    """The bound for one tool result (see :func:`bound_replay_payloads`)."""
    if bound_chars is not None:
        return bound_chars
    if message.tool_name == "read":
        return READ_REPLAY_BOUND_CHARS
    name = message.tool_name or ""
    if name == "web_fetch" or name.startswith("mcp__"):
        return WIDE_RESULT_REPLAY_BOUND_CHARS
    return DEFAULT_REPLAY_RESULT_BOUND_CHARS


def _bound_result(message: Message, bound_chars: int) -> Message:
    """``message`` with any oversized text block clipped, or unchanged if not."""
    content: list[Content] = []
    changed = False
    for block in message.content:
        if isinstance(block, TextContent) and len(block.text) > bound_chars:
            content.append(TextContent(text=_elide(block.text, bound_chars, REPLAY_RESULT_MARKER)))
            changed = True
        else:
            content.append(block)
    if not changed:
        return message
    return _elided_copy(message, content=content)


def _bound_calls(message: Message, bound_chars: int) -> Message:
    """``message`` with any oversized tool-call argument clipped, or unchanged."""
    calls = list(message.tool_calls)
    changed = False
    for index, call in enumerate(calls):
        bounded = _bounded_call_arguments(call.arguments, call.raw_arguments, bound_chars)
        if bounded is None:
            continue
        arguments, raw = bounded
        calls[index] = call.model_copy(update={"arguments": arguments, "raw_arguments": raw})
        changed = True
    if not changed:
        return message
    return _elided_copy(message, tool_calls=calls)


def _elide(text: str, bound_chars: int, template: str) -> str:
    """``text`` clipped with ``template`` across the gap, at most ``bound_chars`` long.

    The template is formatted BEFORE the clip, from the count it is about to
    report, so the result honours ``bound_chars`` rather than ``bound_chars`` plus
    however many digits that count needed; a second pass covers the one case
    where the count grew a digit and pushed the template longer than assumed.

    ``bound_chars`` is a floor the marker can override, deliberately: a bound
    smaller than the sentence that explains the loss could only be honoured by
    hiding the loss, which is the one thing this module must never do.
    """
    marker_len = len(template.format(elided=0))
    head, tail = clip_head_tail(text, max(1, bound_chars - marker_len))
    marker = template.format(elided=len(text) - len(head) - len(tail))
    if len(marker) > marker_len:  # the count needed more digits than assumed
        head, tail = clip_head_tail(text, max(1, bound_chars - len(marker)))
        marker = template.format(elided=len(text) - len(head) - len(tail))
    return head + marker + tail


def _bounded_call_arguments(
    arguments: dict[str, Any],
    raw_arguments: str | None,
    bound_chars: int,
) -> tuple[dict[str, Any], str | None] | None:
    """``(arguments, raw_arguments)`` bounded together, or None when untouched.

    The effective payload is ``raw_arguments`` parsed when that yields an object
    — those are the bytes the wire replays verbatim — and ``arguments``
    otherwise, including for the unparseable fragments a mid-call abort leaves
    behind (``_replayable_tool_arguments`` already salvages those). Both fields
    are rewritten from the bounded payload so they cannot disagree on the wire;
    ``raw_arguments`` stays None when it was None, letting the client re-encode.

    The length check comes FIRST, and it is not a micro-optimization: this runs
    for every call in the whole history on every request. A raw payload no longer
    than the bound cannot contain a string value longer than the bound (a value is
    always shorter than the JSON that carries it), so the common call is one
    comparison rather than a parse of the model's argument JSON. The claim that a
    short raw means a short effective payload rests on how the two fields are
    written together: the wire replays ``raw_arguments`` when they parse as an
    object, and the fragment an aborted call leaves behind is stored BESIDE the
    empty ``arguments`` the assembler could not fill. A hand-edited transcript
    that broke that pairing would be left as it was before this module existed,
    which is the failure direction to prefer.
    """
    if raw_arguments is not None and len(raw_arguments) <= bound_chars:
        return None
    effective = arguments
    if raw_arguments:
        try:
            parsed = json.loads(raw_arguments)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            effective = parsed
    bounded, changed = _bound_value(effective, bound_chars)
    if not changed:
        return None
    if not isinstance(bounded, dict):  # `_bound_value` preserves the input type
        return None
    return bounded, (json.dumps(bounded) if raw_arguments is not None else None)


def _bound_value(value: Any, bound_chars: int) -> tuple[Any, bool]:
    """``(value, changed)`` with every oversized string anywhere in it elided.

    Walks containers rather than only the top level: a call's payload nests its
    bulk as often as not (``{"edits": [{"new_text": ...}]}``), and a bound that
    only sees top-level keys would leave the largest argument unbounded while
    looking like it had handled it.
    """
    if isinstance(value, str):
        if len(value) <= bound_chars:
            return value, False
        return _elide(value, bound_chars, REPLAY_ARGUMENT_MARKER), True
    if isinstance(value, dict):
        changed = False
        bounded_dict: dict[Any, Any] = {}
        for key, item in value.items():
            new_item, item_changed = _bound_value(item, bound_chars)
            bounded_dict[key] = new_item
            changed = changed or item_changed
        return (bounded_dict, True) if changed else (value, False)
    if isinstance(value, list):
        changed = False
        bounded_list = []
        for item in value:
            new_item, item_changed = _bound_value(item, bound_chars)
            bounded_list.append(new_item)
            changed = changed or item_changed
        return (bounded_list, True) if changed else (value, False)
    return value, False


def _elided_copy(message: Message, **update: Any) -> Message:
    """A bounded COPY of ``message``, with an id the token memo cannot confuse.

    See the module docstring for why the id must differ. The rest of the message
    — role, tool pairing fields, usage, ``provider_payload`` — rides along
    untouched, so the wire still sees a well-formed call/result pair. The
    PAYLOAD does not: the fields this module rewrites (a result's ``content``, a
    call's ``arguments`` and ``raw_arguments``) are exactly the ones the wire
    reads, so a bounded assistant row deliberately loses the provider-native
    argument continuation. Pairing survives; content does not.
    """
    update["id"] = f"{message.id}{_ELIDED_ID_SUFFIX}"
    return message.model_copy(update=update)
