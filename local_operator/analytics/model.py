"""The analytics data model: what a call contributes and how it is broken down.

Two kinds of number live here and they must never be conflated:

1. **Authoritative provider counts.** ``input_tokens``, ``output_tokens``,
   ``cache_read_tokens``, ``cache_write_tokens`` and ``reasoning_tokens`` come
   straight off the wire (:class:`local_operator.harness.types.Usage`). Cache
   rates and the thinking/generation split are computed from these and are
   exact.

2. **Estimated component attribution.** The provider reports ONE input total,
   not a per-component breakdown, so the split across the system prompt, the
   operator's custom instructions, the tool inventory, tool schemas, the
   environment block, loaded knowledge, the conversation, and tool results is
   an *estimate*: each component's share of the authoritative context-token
   total, proportional to its character length. It is labelled as an estimate
   everywhere it surfaces. Char length rather than a re-tokenisation because
   the ratio is what matters and a proportional split of the real total is
   both cheaper and more honest than tokenising each fragment and hoping the
   sum matches what the provider billed.

The apportionment runs on a *snapshot* of character lengths taken on the event
loop (the transcript mutates after the call), but the arithmetic — and every
tokeniser touch — happens on the recorder's background thread.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, NamedTuple

logger = logging.getLogger("local_operator.analytics.model")

# ---------------------------------------------------------------------------
# Component taxonomy
# ---------------------------------------------------------------------------

#: The context components analytics attributes input tokens to, in the order a
#: report should present them. Stored as explicit columns in the rollup table,
#: so ADDING one is a schema migration (see ``store._SCHEMA``); the key strings
#: are therefore a stable contract, not a display concern.
#:
#: Why these boundaries and not finer ones: they are exactly the seams that are
#: RECOVERABLE from the wire ``ChatRequest`` without the session having to hand
#: the recorder a parallel structure. ``custom_instructions`` is the operator's
#: ``system_prompt.md``, PLUS any imported user-scope file
#: (``~/.agents/AGENTS.md``, see ``local_operator.ecosystem_instructions``),
#: PLUS any selected agent/team profile prompt — the harness joins all three
#: inside the ``<user_instructions>`` span (``prompts_api.build_system_blocks``),
#: so on the wire they are one tagged region and splitting them further would
#: be a guess. ``system_prompt`` is the
#: packaged persona plus repo guidance (AGENTS.md/CLAUDE.md), which share block
#: 0's stable head with the persona and carry no wire delimiter of their own.
#: ``images`` is APPENDED, never inserted, so the CREATE TABLE / docs /
#: ``_COMPONENT_COLUMNS`` order stays a stable contract. Inserts and the
#: aggregate SELECT address named ``c_*`` columns, so a mid-list insert would
#: not silently remap an existing DB — appending is still right, just not
#: for the ordinal-remap reason an earlier comment claimed.
COMPONENT_KEYS: tuple[str, ...] = (
    "system_prompt",
    "custom_instructions",
    "tool_inventory",
    "tool_schemas",
    "environment",
    "knowledge",
    "conversation",
    "tool_results",
    "images",
)

#: Human labels for each component key, for the ``/analytics /usage`` screen.
COMPONENT_LABELS: dict[str, str] = {
    "system_prompt": "System prompt",
    "custom_instructions": "Custom instructions (agents/teams)",
    "tool_inventory": "Tool inventory",
    "tool_schemas": "Tool schemas",
    "environment": "Environment",
    "knowledge": "Knowledge / skills",
    "conversation": "Conversation",
    "tool_results": "Tool results",
    # "(est.)" because image tokens are a flat char proxy, not a measured
    # per-image count — the honesty label the rest of the split already carries.
    "images": "Images (est.)",
}

#: Marks the operator's custom-instructions section inside system block 0. Kept
#: in sync with ``prompts_api.build_system_blocks``: the header text is the
#: seam analytics uses to separate the operator's standing instructions (any
#: imported user-scope file, then ``system_prompt.md``, then the agent/team
#: profile) from the packaged persona above.
_CUSTOM_INSTRUCTIONS_HEADER = "## User's custom instructions"


def split_system_prompt(block0: str) -> tuple[int, int]:
    """Split system block 0 into ``(system_prompt_chars, custom_instr_chars)``.

    Block 0 is the byte-stable head: packaged persona, then optional repo
    guidance, then — when the operator has any — a ``## User's custom
    instructions`` section wrapping ``<user_instructions>…</user_instructions>``
    (see ``prompts_api.build_system_blocks``). The header is the only seam that
    survives onto the wire, so everything from it onward is attributed to
    ``custom_instructions`` — which is all three standing-instruction sources
    the harness joins inside that one span: any imported user-scope file
    (``~/.agents/AGENTS.md``), the operator's ``system_prompt.md``, and any
    agent/team profile. Everything before it is ``system_prompt`` (persona +
    repo guidance). See ``COMPONENT_KEYS`` above for why the three are not
    split further: the span carries no wire delimiter between them.

    Best-effort: a block with no custom section attributes the whole thing to
    ``system_prompt``, which is exactly right — there were no custom
    instructions to separate.
    """
    if not block0:
        return 0, 0
    idx = block0.find(_CUSTOM_INSTRUCTIONS_HEADER)
    if idx < 0:
        return len(block0), 0
    return idx, len(block0) - idx


#: Flat per-image char proxy (~4 chars/token * IMAGE_TOKEN_ESTIMATE). Kept as a
#: module constant, not an import, so the tokeniser module stays off this hot
#: snapshot path; it matches ``compaction.tokens.IMAGE_TOKEN_ESTIMATE`` scaled
#: back to chars so the two estimators tell the same story.
_IMAGE_CHAR_PROXY = 4 * 1200


def _content_chars(message: Any) -> tuple[int, int]:
    """A message's content length as ``(text_chars, image_chars)``.

    The two are returned SEPARATELY so image consumption can be attributed to
    its own ``images`` component instead of inflating whichever text bucket the
    message happens to sit in (conversation or tool_results). Images still cost
    real context tokens the provider billed, and leaving them at zero would push
    their share onto text; but folding them INTO the text total would over-weight
    that text bucket in the proportional apportionment (see
    ``snapshot_component_chars``). Splitting here keeps both honest.
    """
    text_chars = 0
    image_chars = 0
    content = getattr(message, "content", None) or []
    for part in content:
        text = getattr(part, "text", None)
        if isinstance(text, str):
            text_chars += len(text)
            continue
        if getattr(part, "type", "") == "image":
            image_chars += _IMAGE_CHAR_PROXY
    return text_chars, image_chars


@dataclass(frozen=True)
class CallSnapshot:
    """One provider call's contribution, captured on the event loop.

    Everything here is a scalar or a small dict of scalars: the snapshot is
    handed to a background thread, so it must not reference the live
    ``ChatRequest`` (whose messages the transcript mutates after the call) or
    any object with a lock. ``component_chars`` is the per-component character
    length measured from the request at call time; the recorder turns it into
    an estimated token split against the authoritative context total.
    """

    ts_ms: int
    session_id: str
    provider: str
    model_id: str
    # Authoritative provider counts (0 when the provider reported none).
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    reasoning_tokens: int
    context_tokens: int
    # Per-component character lengths (COMPONENT_KEYS ⊆ keys). Estimated token
    # attribution is derived from these against ``context_tokens``.
    component_chars: dict[str, int] = field(default_factory=dict)
    # Whether the model actually replied (a failed/aborted call still cost
    # input tokens and is worth recording, but is counted separately so a
    # provider-outage session does not look like normal spend).
    ok: bool = True
    # This call's dollar cost in MICRO-USD (USD × 1_000_000) and whether it is
    # known. Populated by the STORE on its background thread
    # (``price_snapshot``) unless ``priced`` is already True: pricing calls
    # ``resolve_model_info``, which can block for seconds on a cold memo, and
    # that must never run on the event loop the turn is unwinding on (review
    # C1). Micro-USD integers rather than floats so the store's ``SUM`` is exact.
    # A model with no published price prices to ``cost_known=False`` /
    # ``cost_micro=0``, rendered as an unknown share rather than a confident
    # ``$0.00`` — the "unknown ≠ free" distinction the status band's ``$—``
    # already makes (see ``tui/costs.turn_cost``).
    cost_micro: int = 0
    cost_known: bool = False
    # ``True`` when ``cost_micro``/``cost_known`` are already final and the store
    # must NOT re-price (a test recording a known cost without a price table, or
    # a future caller that priced off-thread itself). The normal recording path
    # leaves this False so the store prices from the model + token counts.
    priced: bool = False
    # The 1-hour-TTL slice of ``cache_write_tokens`` (Anthropic
    # ``cache_creation.ephemeral_1h_input_tokens``), a SUBSET of it. Kept as
    # its own column rather than folded in because it is priced at 2x base
    # where a 5m write is 1.25x, and the point of the large-context 1h TTL is
    # a trade that has to stay measurable after the fact. 0 on every other
    # provider and on pre-1h Anthropic responses. NOTE: ``price_snapshot``
    # still prices ALL writes at the 5m rate; splitting the rate is a
    # follow-up, and this column is what makes it possible.
    cache_write_1h_tokens: int = 0
    # Explicit per-call provenance; missing legacy data never implies a tier.
    openai_long_context: bool = False
    # Provider-reported dollar cost for this call (OpenRouter ``usage.cost``,
    # any compat provider that precomputes billing). Copied off ``Usage.usd_cost``
    # at record time so ``price_snapshot`` can prefer it over the registry table
    # — without this field the ledger silently re-estimated every reported bill.
    # ``None`` is "not reported"; a real ``0.0`` is billed-as-free and must
    # survive as a known $0, not collapse into ``$—``.
    usd_cost: float | None = None
    # Request diagnostics are scalar and forward-filled. -1 denotes unknown
    # timing, never a zero-latency historical request. Duration is observed
    # stream-consumption wall time (including retries and consumer backpressure),
    # not a claim about the provider's internal compute time.
    request_id: str = ""
    parent_session_id: str = ""
    purpose: str = "unknown"
    duration_ms: float = -1
    ttft_ms: float = -1
    # Stream start to the first REASONING fragment, -1 when the turn never
    # reasoned. Distinct from ``ttft_ms`` (first text or tool-call delta) because
    # they measure the two different waits a reasoning model imposes; both are
    # kept so a change that surfaces reasoning shows up as ``ttft_ms`` staying
    # put while ``first_reasoning_ms`` becomes the number the user experiences as
    # first motion. Chained after ``ttft_ms`` rather than inserted before it so
    # the positional writer in ``store.py`` keeps its existing field order.
    first_reasoning_ms: float = -1
    preparation_ms: float = -1
    outcome: str = "unknown"
    usage_reported: bool = True
    # The measured GENERATION window: first-to-last output delta in MICROSECONDS,
    # the output tokens over exactly the calls that produced a window, and how
    # many calls those were. Chained after ``usage_reported`` rather than
    # inserted above so the positional writer in ``store.py`` keeps its existing
    # field order (the same rule ``first_reasoning_ms`` follows).
    #
    # Microseconds rather than REAL milliseconds: ``_aggregate_from_row``
    # coerces every measure with ``int()`` and the rollup upserts accumulate
    # with ``x = x + excluded.x``, so an integer is the only shape whose sum is
    # exact and order-independent — and a fast model's whole window can be under
    # a millisecond, which a millisecond-grained integer would round to 0 or 1.
    #
    # 0 is "no window", NOT "-1". ``-1`` is the timing columns' sentinel, and
    # those are never summed; these three are summed by a plain ``SUM()``, so a
    # ``-1`` would be folded into the total and corrupt it. ``decode_calls``
    # disambiguates "unknown" from "measured zero", exactly as
    # ``cost_known_calls`` does for ``cost_micro``.
    decode_us: int = 0
    decode_tokens: int = 0
    decode_calls: int = 0
    #: The basis the call's figure is read under, and where the figure came
    #: from (PR-3, design §3.4). Decided at RECORD time
    #: (:func:`local_operator.session.spend.inference_billing_labels`) from the
    #: RAW serving provider — before ``credential_provider_id`` collapses a
    #: login flavour — and the receipt, because neither survives to the
    #: background writer. The defaults are the schema's own DEFAULTs, which is
    #: what a legacy row reads: a snapshot from an older caller stays honest
    #: rather than being relabelled here.
    billing_basis: str = "not_tracked"
    cost_source: str = "none"
    #: Anthropic cache-diagnostics verdict for the call (see
    #: ``StreamStartEvent.cache_miss_type``) and the input tokens the API says
    #: the divergence cost. '' / 0 = not diagnosed. Chained last so the
    #: positional writer keeps its existing field order.
    cache_miss_type: str = ""
    cache_missed_tokens: int = 0
    # Nullable: historical rows never established a terminal service tier.
    openai_service_tier: str | None = None
    #: Opaque non-secret id of the account that served the call, or ``None``
    #: when unknown (legacy row, env credential, unstamped stream).
    account_ref: str | None = None
    #: The upstream VENDOR's own slug for the checkpoint that actually answered
    #: (Together's ``model`` chunk field: ``deepseek-ai/DeepSeek-V4.1-Flash-1017``),
    #: or '' when no chunk named one.
    #:
    #: Deliberately NOT a refinement of ``model_id``: ``model_id`` stays the
    #: REQUESTED route as this harness stamped it (``radient/auto``), while this
    #: is the served model as the vendor reported it. Collapsing the two would
    #: destroy the only evidence a post-mortem needs -- a request routed to an
    #: aggregator's ``auto`` can be answered by any family, and the question
    #: "which family actually answered?" is unanswerable from the requested id.
    #: So it is captured verbatim from the wire (bounded and control-character
    #: gated at the client, see ``providers.clients._served_model_slug``) and is
    #: NEVER derived from ``model_id``.
    served_model: str = ""
    #: Messages in the composed request: ``len(system_blocks) + len(messages)``,
    #: measured BEFORE any per-dialect wire adaptation, so one number means the
    #: same thing on every wire and matches what ``prompt_hash`` covers. 0 means
    #: NOT RECORDED (a legacy row, or a caller that never composed a request):
    #: no real call composes zero messages.
    message_count: int = 0
    #: sha256 of the canonical context fingerprint -- see
    #: :func:`request_fingerprint` for exactly what it covers and what it
    #: deliberately does not. '' means not recorded (legacy rows). Its ONLY
    #: purpose is comparison ("was this call sent the context I think it was?"),
    #: never reconstruction: the digest is one-way and the column must never be
    #: turned into a prompt-body log.
    prompt_hash: str = ""


#: Version of the canonical form :func:`request_fingerprint` hashes. A reader
#: comparing two ``prompt_hash`` values taken across a change to this number is
#: comparing different questions: bump it only when the FORM's meaning changes,
#: and never silently.
#:
#: 2 at round-1 review (R1-1/R1-2): the form gained ``is_error``, an ORDERED
#: per-part marker list and a native-replay summary, and LOST ``provider`` /
#: ``model_id`` so the digest means "this context" rather than "this context on
#: this route". No version-1 digest can equal a version-2 one, which is exactly
#: why the number is in the form rather than implied by it.
_PROMPT_FINGERPRINT_VERSION = 2


def request_fingerprint(request: Any) -> tuple[str, int]:
    """``(sha256 hex of the composed context, message count)`` for a request.

    WHY THIS EXISTS. Nothing retained today records WHAT was sent to a provider:
    the ledger has token counts and character lengths, the transcript has the
    conversation, and no byte-exact assembled prompt exists anywhere afterwards.
    So "was this call given the right context?" -- the first question after an
    incident where a model answered from the wrong material -- could not be
    answered at all. This is the cheap, privacy-preserving answer: a digest over
    the composed request plus a count, both recomputable from the same request
    and stable across two calls that compose the same context.

    WHAT IT COVERS, exactly. ``{system_blocks, messages, tools}`` from the
    composed :class:`ChatRequest` -- the CONTEXT, with no route in it --
    serialised as UTF-8 JSON with sorted keys and compact separators, which is
    what makes it canonical (dict order and insignificant whitespace cannot
    move the digest; list order can, because message order IS the context).
    Each message contributes ``(role, is_error, [text block, ...], [(call id,
    name, arguments)], part markers, native replay)``. The part markers are an
    ORDERED list holding one ``[kind]`` entry per content block, so
    ``[Text, Image, Text]`` and ``[Text, Text, Image]`` do not collide; the
    native replay entry is a bounded summary of that message's replayed
    substrate (see :func:`_fingerprint_native_replay`). Each tool contributes
    ``(name, description, parameters)``. This is dialect independent on
    purpose: one meaning covers every wire.

    WHAT IT DELIBERATELY DOES NOT COVER, and why:

    * Credentials, tokens and API keys -- never sent in a request body, and a
      digest that folded them in would leak their presence into a ledger.
    * ``prompt_cache_key``, provider routing/affinity, ``temperature``,
      ``max_tokens``, ``stop_sequences``, effort knobs and every other sampling
      or routing field. Those change HOW the same context is served, not WHICH
      context it is, and folding them in would make two calls over identical
      context hash differently (defeating the whole comparison).
    * The REQUESTED route -- ``provider`` and ``model_id`` -- for the same
      reason, and as of form version 2 (round-1 review R1-2). A failover turn
      that serves identical context from a different provider must compare
      EQUAL to the turn it replaced; that is the comparison ``served_model``
      was added to explain. CONSEQUENCE, so no reader over-reads a match: two
      equal digests say the same CONTEXT was composed and say nothing about
      which route carried it. The route is in the row's own ``provider``,
      ``model_id`` and ``served_model`` columns.
    * ``prompt_cache_key`` is the load-bearing example: it is per-session
      bookkeeping for the vendor's cache and changes when a session is forked,
      while the prefix it names is unchanged.
    * Timestamps, durations, ids of the call itself -- they differ on every call
      by construction.
    * Whether the native replay substrate was ACTUALLY PUT ON THE WIRE. The
      substrate the conversation still CARRIES is covered (the per-message
      summary above), so a rebuild that drops ``provider_payload`` moves the
      digest. What is not covered is the wire decision:
      :func:`local_operator.providers.replay.replay_items` additionally requires
      the CURRENT provider, model, endpoint, protocol and credential scope to
      match the payload's, and those are client-side wire state that no
      composed request carries. So a route change that silently declines to
      replay leaves this digest unchanged while the served context differs --
      the one replay-related difference a reader must prove from the ledger's
      route columns, never from this digest.
    * Image and other media BYTES -- an ordered ``[kind]`` marker only, never
      the bytes. Digesting media on the caller's path (this runs on the event
      loop, just before the provider stream is handed back) would copy megabytes
      per call for a question presence already answers, and the bytes are
      already recoverable from the transcript when they are actually needed.
    * ``raw_arguments`` on a tool call, when the wire form is a string -- it is a
      second encoding of the SAME ``arguments`` object, so including both would
      make the digest depend on which client built the body.

    REDACTION GUARANTEE. The result is a one-way sha256 digest: it reveals
    nothing reversible about prompt content -- not a token, not a phrase, not
    even the length of a message. It is safe to store per call, which is why it
    can be a column. It must never be paired with a body log.

    Never raises: a composed request that cannot be serialised (a non-JSON tool
    schema, an exotic content block) renders those values as their type name --
    stable, content-blind, and preferring a collision over an unstable digest.
    Recording is best-effort by contract (see the package docstring), so a
    fingerprint that raised would break a turn for a diagnostic.
    """
    blocks = getattr(request, "system_blocks", None) or []
    messages = getattr(request, "messages", None) or []
    tools = getattr(request, "tools", None) or []

    def encode(value: Any) -> bytes:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=_non_json_placeholder,
        ).encode("utf-8")

    # HASHED PIECE BY PIECE, NEVER AS ONE STRING. The digest is of the canonical
    # object ``{"messages", "system_blocks", "tools", "v"}`` in its sorted-key
    # compact JSON form. Building that document first held the whole context
    # several times over on EVERY model call (the string, up to 4 bytes per
    # character once one emoji is in it, plus its UTF-8 copy), and freed blocks
    # that size stay in the process's footprint. Each message is serialised,
    # hashed and dropped instead; the bytes fed to the digest are the same, so
    # stored ``prompt_hash`` values stay comparable.
    #
    # ``v`` is bumped only if the canonical form itself changes meaning; a reader
    # comparing two digests across versions must then know they differ. There is
    # no ``provider`` / ``model_id`` here, deliberately (R1-2): the route is not
    # part of WHICH context this is, and the row stores it already.
    digest = hashlib.sha256()
    try:
        digest.update(b'{"messages":[')
        for index, message in enumerate(messages):
            if index:
                digest.update(b",")
            digest.update(encode(_fingerprint_message(message)))
        digest.update(b'],"system_blocks":')
        digest.update(encode([b if isinstance(b, str) else str(b) for b in blocks]))
        digest.update(b',"tools":')
        digest.update(
            encode(
                [
                    [
                        getattr(tool, "name", "") or "",
                        getattr(tool, "description", "") or "",
                        getattr(tool, "parameters", None) or {},
                    ]
                    for tool in tools
                ]
            )
        )
        digest.update(b',"v":' + encode(_PROMPT_FINGERPRINT_VERSION) + b"}")
    except (TypeError, ValueError):
        # Unreachable with the type-name fallback above, but a diagnostic must
        # not be the thing that breaks a turn: an unhashable request records no
        # fingerprint rather than raising into the stream path. The debug line is
        # why this stays diagnosable -- without it an empty ``prompt_hash`` is
        # indistinguishable from a legacy row that never had one (round-1 review
        # R1-6); it is ``debug`` because the contract is best-effort, not lossless.
        logger.debug("analytics: request fingerprint failed", exc_info=True)
        return "", len(blocks) + len(messages)
    return digest.hexdigest(), len(blocks) + len(messages)


class PrefixSections(NamedTuple):
    """One composed context as section digests, in the order a provider caches it.

    ``kinds`` sits beside ``messages`` and never replaces it: a label is what a
    human reads in a log line, a digest is what the comparison runs on. Both are
    content-blind — a kind is the message's OWN role and harness name, never a
    byte of what it says.
    """

    system: tuple[bytes, ...]
    tools: bytes
    messages: tuple[bytes, ...]
    kinds: tuple[str, ...]


#: One harness-shaped label: lowercase word characters, colon-separated, capped.
#: A custom type is the harness's own vocabulary, but this label is written to a
#: LOG, so it is normalised rather than trusted: nothing outside ``[a-z0-9_]``
#: survives, and the result cannot carry punctuation a reader could mistake for
#: a claim, or a length that makes a line unreadable.
_KIND_SAFE = re.compile(r"[^a-z0-9_]+")
_MAX_KIND_CHARS = 48


def _prefix_digest(value: Any) -> bytes:
    """Raw sha256 digest of the same canonical JSON the prompt hash uses.

    Raw bytes, not hex: these are only ever compared for equality, so the
    64-character form would double the memory of every kept snapshot.
    """
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_non_json_placeholder,
    ).encode("utf-8")
    return hashlib.sha256(encoded).digest()


#: The roles ``Message.role`` allows. A value outside this set is not a role —
#: it is data wearing the attribute name, and it becomes the neutral label.
_KNOWN_ROLES = frozenset({"user", "assistant", "tool", "system"})

#: Chunk used when hashing an attachment payload. The payload is already in
#: memory (a base64 string or bytes) and hashing is O(n); the chunk keeps the
#: TEMPORARY cost bounded to this many bytes instead of one encoded copy of the
#: whole attachment on the event loop (review round 3 measured a 20 MB peak on a
#: 10 MB image from JSON-encoding it).
_MEDIA_CHUNK_BYTES = 1 << 20

#: Wire-relevant metadata beside an attachment's bytes. The provider encodes
#: these into the part it sends, so a part whose bytes match but whose MIME
#: differs is a different request (``providers/clients.py`` image parts).
#: ``bytes`` is the extracted size a provider's FALLBACK text names when a
#: document cannot be inlined (``providers/documents.py::_reference_text``), so
#: two documents with identical bytes otherwise-rendered are still different
#: requests when that size moves.
_MEDIA_WIRE_FIELDS = ("type", "mime_type", "filename", "bytes")


def message_kind(message: Any) -> str:
    """A short, content-blind label for one rendered message: ``role[_injected]``.

    WHAT MAY NAME A MESSAGE, and nothing else may: the model's own `Literal`
    role from :data:`_KNOWN_ROLES`, and — for a USER turn only — the renderer's
    BOOLEAN marker that the row came from a host-authored injection
    (``compaction.cutpoint.RENDERED_INJECTION_KEY``), accepted only as ``is
    True``.

    NOTHING FOUND IN DATA BECOMES A NAME, which took three review rounds to
    settle and is now enforced structurally rather than by convention:

    * ``provider_payload['details']['custom_type']`` — tool metadata on some
      rows; a synthetic secret came out as ``tool_secretpassword123`` (round 1).
    * ``CustomMessage.custom_type`` — an unrestricted ``str``, so "the harness
      type owns it" was never "the value is trusted" (round 2).
    * Any duck-typed ``role`` or marker an arbitrary object happens to carry —
      ``SimpleNamespace(role="SecretPassword123")`` echoed the secret, and a
      TOOL object wearing the injection marker read ``tool_injected`` (round 3).

    A role outside the set is not a claim this label repeats, and the marker is
    consulted only where the renderer actually sets it.
    """
    role = _text_or_empty(getattr(message, "role", "")).strip().lower()
    if role not in _KNOWN_ROLES:
        role = "message"
    if role == "user" and _rendered_injection(message):
        return "user_injected"
    return role


def _rendered_injection(message: Any) -> bool:
    """Whether the renderer marked this row as a host-authored injection.

    Read by KEY and accepted only as a strict ``True``: a payload carrying
    anything else under the marker is not a claim this label will repeat.
    """
    payload = getattr(message, "provider_payload", None)
    if not isinstance(payload, dict):
        return False
    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY

    return payload.get(RENDERED_INJECTION_KEY) is True


def _payload_digest(payload: Any) -> bytes:
    """Digest one attachment payload WITHOUT copying it whole.

    ``bytes``/``bytearray``/``memoryview`` are hashed through a memoryview in
    chunks, and a base64 ``str`` is encoded chunk by chunk, so the peak
    temporary is one chunk rather than one encoded copy of the attachment. An
    attachment on a 300k-token context is routine, and this runs on the event
    loop.

    ``surrogatepass`` because a payload is opaque data: a lone surrogate must
    contribute to the digest, not raise into the caller and cost the whole
    diagnostic. A non-buffer, non-string payload falls back to the canonical
    JSON digest — the same collision-over-instability trade the prompt hash
    makes.
    """
    if isinstance(payload, str):
        digest = hashlib.sha256()
        for offset in range(0, len(payload), _MEDIA_CHUNK_BYTES):
            digest.update(
                payload[offset : offset + _MEDIA_CHUNK_BYTES].encode("utf-8", "surrogatepass")
            )
        return digest.digest()
    if isinstance(payload, (bytes, bytearray, memoryview)):
        view = memoryview(payload)
        digest = hashlib.sha256()
        for offset in range(0, len(view), _MEDIA_CHUNK_BYTES):
            digest.update(view[offset : offset + _MEDIA_CHUNK_BYTES])
        return digest.digest()
    return _prefix_digest(payload)


def _media_digests(message: Any) -> list[str]:
    """Hex digests of every NON-TEXT content part, metadata and payload together.

    WHY THIS EXISTS AT ALL. ``_fingerprint_message`` covers a non-text part by
    its KIND alone, which is the right trade for the prompt hash (a stored
    column over data that can be large). This comparison answers "which message
    first differed", and a kind-only answer blames a LATER message for an image
    that changed earlier — reproduced twice in review (round 2 for the bytes,
    round 3 for the MIME type).

    WHAT IT COVERS: the part's type, its wire MIME and, for a document, its
    filename — the metadata the provider serializer actually emits — plus a
    digest of the payload. Provenance-only fields (an origin path, a composer
    marker) are excluded for the same reason the wire excludes them: they are
    not request context.

    A part whose payload cannot be digested contributes its type name, so a
    malformed attachment costs precision, never a turn.
    """
    digests: list[str] = []
    for part in getattr(message, "content", None) or []:
        if isinstance(getattr(part, "text", None), str):
            continue
        digest = hashlib.sha256()
        for wire_field in _MEDIA_WIRE_FIELDS:
            value = getattr(part, wire_field, None)
            if isinstance(value, str):
                digest.update(wire_field.encode("ascii"))
                digest.update(b"=")
                digest.update(value.encode("utf-8", "surrogatepass"))
                digest.update(b"\0")
            elif isinstance(value, int) and not isinstance(value, bool):
                digest.update(wire_field.encode("ascii"))
                digest.update(b"#")
                digest.update(str(value).encode("ascii"))
                digest.update(b"\0")
        payload = getattr(part, "data", None)
        if payload is None:
            payload = getattr(part, "value", None)
        try:
            digest.update(_payload_digest(payload) if payload is not None else b"")
        except Exception:  # noqa: BLE001 — a diagnostic must never break a turn
            # Deterministic, content-blind: the type name is stable across two
            # calls over the same undigestable part, which is what a comparison
            # needs, and it reveals nothing about the payload.
            digest.update(type(payload).__name__.encode("ascii"))
        digests.append(digest.hexdigest())
    return digests


def _message_with_media(message: Any) -> Any:
    """``_fingerprint_message``'s record plus the media digests beside it."""
    return [_fingerprint_message(message), _media_digests(message)]


def prefix_sections(request: Any) -> PrefixSections:
    """``request`` as the sections a provider's prompt cache is keyed on.

    DIAGNOSTIC ONLY, and only for requests that already opted into cache
    diagnostics: it digests every message of a context that can exceed 300k
    tokens, so a caller spends this once per conversation turn, never per helper
    call or per retry.

    The canonical parts are the prompt hash's own (``_fingerprint_message``), so
    the two diagnostics cannot drift apart on what "the same message" means.
    """
    blocks = getattr(request, "system_blocks", None) or []
    messages = getattr(request, "messages", None) or []
    tools = getattr(request, "tools", None) or []
    return PrefixSections(
        system=tuple(
            _prefix_digest(block if isinstance(block, str) else str(block)) for block in blocks
        ),
        tools=_prefix_digest(
            [
                [
                    getattr(tool, "name", "") or "",
                    getattr(tool, "description", "") or "",
                    getattr(tool, "parameters", None) or {},
                ]
                for tool in tools
            ]
        ),
        messages=tuple(_prefix_digest(_message_with_media(message)) for message in messages),
        kinds=tuple(message_kind(message) for message in messages),
    )


def first_prefix_divergence(previous: PrefixSections | None, current: PrefixSections) -> str:
    """Where ``current`` first departs from ``previous``, or ``""``.

    THE ANSWER A CACHE-BREAK LINE CANNOT GET FROM THE PROVIDER. Anthropic names
    the SECTION that broke a cached prefix (``system_changed``,
    ``messages_changed``) and charges for the rewrite, but never says which
    system block or which message moved. Without the index, an operator can only
    guess between the causes that share a label, and two incidents on this fleet
    were diagnosed by hand from transcripts for exactly that reason.

    ``""`` means NO DIVERGENCE and also NO COMPARISON: a first request, a route
    or credential change that started a fresh chain, and an ordinary appended
    turn all answer the same way, because in all three the cached prefix is
    intact. A message APPENDED at the tail is not a divergence and must not be
    reported as one — the provider caches the longer prefix next time.

    The label is ``system[i]``, ``tools``, or ``messages[i]:<kind>``; every part
    is content-blind (see :func:`message_kind`).

    WHAT IT SEES. Each message's digest is the prompt hash's canonical record
    (text blocks, tool calls, part kinds, the bounded native-replay summary)
    WITH the media payloads hashed beside it (:func:`_media_digests`). The
    prompt hash itself still excludes media bytes — it is a stored column and
    the trade there is different — so the two diagnostics answer different
    questions by design; this one must not blame a later message for an image
    that changed earlier. ``provider_payload`` beyond the native-replay summary
    is still not covered, and a change that lives only there reads ``-``.
    """
    if previous is None:
        return ""
    for index in range(min(len(previous.system), len(current.system))):
        if previous.system[index] != current.system[index]:
            return f"system[{index}]"
    if len(previous.system) != len(current.system):
        return f"system[{min(len(previous.system), len(current.system))}]"
    if previous.tools != current.tools:
        return "tools"
    for index in range(min(len(previous.messages), len(current.messages))):
        if previous.messages[index] != current.messages[index]:
            kind = current.kinds[index] if index < len(current.kinds) else "message"
            return f"messages[{index}]:{kind}"
    if len(current.messages) < len(previous.messages):
        return f"messages[{len(current.messages)}]"
    return ""


#: How many native replay items per message the fingerprint summarises.#:
#: The items are the provider's own response bytes and a long transcript can
#: replay thousands of them, so the marker list is capped. The TRUE count is
#: recorded beside the markers, which is what stops a truncated list from
#: colliding with a genuinely shorter one.
_MAX_NATIVE_ITEM_MARKERS = 32


def _fingerprint_message(message: Any) -> list[Any]:
    """One message as the canonical
    ``[role, is_error, texts, calls, part markers, native replay]`` record.

    Text blocks stay a LIST rather than being joined, because block boundaries
    are what a provider reads: an empty separator block and a one-line block are
    different requests, and joining them would hide that. The marker list is
    what keeps their POSITION among the other parts: ``texts`` alone says which
    text blocks exist, not where media sat between them, so ``[Text, Image,
    Text]`` and ``[Text, Text, Image]`` would hash alike without it (round-1
    review R1-1).

    ``is_error`` IS covered, in its own field, because it reaches the wire: the
    Anthropic client sends ``is_error: true`` on the ``tool_result`` block it
    builds (``providers.clients``), so it changes what the model reads -- the
    earlier docstring claimed coverage this record did not have. ``tool_call_id``
    / ``tool_name`` are covered by ``texts`` plus the ordering position of the
    message: they do not change what the model reads beyond what the tool result
    and its call id already say. Message ids are not covered at all: ``Message``
    carries no id, and a transcript row's storage id is not context.
    """
    texts: list[str] = []
    # ONE ``[kind]`` entry per content block, in content order. A list of
    # single-element lists rather than bare strings so every part has the same
    # shape and the JSON cannot confuse a marker with a text block's own value.
    parts: list[list[str]] = []
    for part in getattr(message, "content", None) or []:
        text = getattr(part, "text", None)
        if isinstance(text, str):
            texts.append(text)
            parts.append(["text"])
            continue
        parts.append([getattr(part, "type", "") or ""])
    calls = [
        [
            getattr(call, "id", "") or "",
            getattr(call, "name", "") or "",
            getattr(call, "arguments", None) or {},
        ]
        for call in getattr(message, "tool_calls", None) or []
    ]
    return [
        getattr(message, "role", "") or "",
        bool(getattr(message, "is_error", False)),
        texts,
        calls,
        parts,
        _fingerprint_native_replay(message),
    ]


def _fingerprint_native_replay(message: Any) -> list[Any] | None:
    """Bounded, content-blind summary of one message's native replay substrate.

    WHY IT IS HERE. ``provider_payload["native_replay"]["items"]`` is not
    output-side history: all four wire builders splice it back into the outgoing
    body (``providers.clients``), so it IS request context, and a transcript
    rebuild that drops the payload changes what the model is given. Covering it
    lets a reader tell "the history still carried its replay substrate" from
    "the rebuild dropped it" -- which the exclusion this replaces denied
    (round-1 review R1-1).

    WHAT IT LEAVES OUT, deliberately: the item CONTENT. These are the response's
    own bytes -- one reasoning block can outweigh the visible text of a whole
    turn -- and this runs on the event loop. So each item contributes only the
    provider-assigned ``type`` and ``id``, at most :data:`_MAX_NATIVE_ITEM_MARKERS`
    of them, with the true count beside the markers so truncation cannot collide
    with a shorter list. An item that is not a mapping contributes its type
    name: the same collision-over-instability trade
    :func:`_non_json_placeholder` makes.

    ``None`` means "no replay substrate on this message". A payload that is
    present but malformed still says so (``[True, 0, []]``): the shape is what
    is covered, not the payload's honesty.
    """
    payload = getattr(message, "provider_payload", None)
    if not isinstance(payload, dict):
        return None
    native = payload.get("native_replay")
    if not isinstance(native, dict):
        return None
    items = native.get("items")
    if not isinstance(items, list):
        return [True, 0, []]
    markers = [
        (
            [_text_or_empty(item.get("type")), _text_or_empty(item.get("id"))]
            if isinstance(item, dict)
            else [type(item).__name__]
        )
        for item in items[:_MAX_NATIVE_ITEM_MARKERS]
    ]
    return [True, len(items), markers]


def _text_or_empty(value: Any) -> str:
    """``value`` when it is a string, else ``""``.

    Never ``str(value)``: a provider-controlled value that happens to be a huge
    container would then be copied INTO the canonical form, which is unbounded
    work and unbounded memory on the turn's own event loop.
    """
    return value if isinstance(value, str) else ""


def _non_json_placeholder(value: Any) -> str:
    """Stable, content-blind rendering of a value ``json.dumps`` refused.

    The TYPE NAME, never ``repr``/``str`` of the value: an object's default repr
    embeds its memory address, so a repr fallback would make the digest differ
    between two calls that composed the same context -- the one property the
    fingerprint exists to have. Two distinct non-JSON values of the same type
    therefore collide, which is the correct trade for a diagnostic.
    """
    return f"<{type(value).__name__}>"


def price_snapshot(snapshot: "CallSnapshot") -> tuple[int, bool]:
    """``(cost in micro-USD, price known)`` for a snapshot, never raising.

    Called by the store on its BACKGROUND thread (never the event loop).
    A valid provider receipt needs no metadata; only the estimate fallback
    performs the potentially-blocking ``resolve_model_info`` cold lookup.
    Keeping that lookup off the event loop does not make it free: a cold
    catalogue can still delay every later item on the single writer. Prices through
    ``cost_for_usage``, the one money computation the whole app shares, so the
    analytics dollar total cannot diverge from the status band. Returns
    ``(0, False)`` for a model with no published price (rendered ``$—``, not a
    misleading ``$0.00``) and for any failure — pricing is best-effort, and an
    unpriceable call is still worth recording token-wise.

    The lazy import keeps the model layer off this module's import graph (the
    analytics package must stay importable without the provider/pricing stack)
    and matches how the recorder already defers its own imports.
    """
    if snapshot.priced:
        return int(snapshot.cost_micro), bool(snapshot.cost_known)
    try:
        from local_operator.model.configure import (
            _usage_cost,
            cost_for_usage,
            resolve_model_info,
        )

        # The server's receipt is authoritative even for an unknown SKU or an
        # unavailable catalogue. Validate it with the same helper as price_call
        # BEFORE resolving metadata, so recording a bill cannot wait on a price
        # estimate it will never use. Invalid receipts still take the ordinary
        # table path; zero is a known receipt, not an absent one.
        reported = _usage_cost(snapshot)
        if reported is not None:
            return int(round(reported * 1_000_000)), True
        info = resolve_model_info(snapshot.provider, snapshot.model_id)
        if not (info.input_price or info.output_price):
            return 0, False
        # ``cost_for_usage`` duck-types its usage arg, so a plain object with the
        # token fields it reads is enough — no need to rebuild a ``Usage``.
        dollars = cost_for_usage(snapshot.provider, info, snapshot)
        return int(round(dollars * 1_000_000)), True
    except Exception:  # noqa: BLE001 — an unpriceable call is not an error
        return 0, False


def snapshot_component_chars(request: Any) -> dict[str, int]:
    """Measure each context component's character length from a ChatRequest.

    Runs on the event loop, so it does the least work that still measures the
    right thing: string-length reads for the prompt blocks and messages (no
    tokenising, no copying message bodies), plus one compact ``json.dumps`` per
    tool for the schema size (review A3 — this is real work that grows with
    tool count, not a bare length read, but it is the only honest proxy for
    what a provider serialises for a tool and it is bounded and one-shot).
    Benchmarked at 0.02 ms (small) to 0.34 ms (a 291k-token context, 60 tools,
    200 messages) — and it runs AFTER the response stream is consumed, never on
    the path the user is waiting on, so even the worst case is imperceptible.

    ``tool_schemas`` mirrors what a provider serialises beside the prompt: the
    tool name, description, and compact JSON of its parameters. It is counted
    separately from ``tool_inventory`` (the prose list in block 1) because the
    two are billed as different regions and a 126-tool MCP server's schema cost
    is exactly the kind of invisible regression this feature exists to expose.
    """
    blocks: list[str] = list(getattr(request, "system_blocks", []) or [])
    while len(blocks) < 4:
        blocks.append("")
    system_prompt_chars, custom_instr_chars = split_system_prompt(blocks[0])

    tool_schema_chars = 0
    for tool in getattr(request, "tools", []) or []:
        name = getattr(tool, "name", "") or ""
        description = getattr(tool, "description", "") or ""
        params = getattr(tool, "parameters", {}) or {}
        try:
            params_json = json.dumps(params, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            params_json = ""
        tool_schema_chars += len(name) + len(description) + len(params_json)

    conversation_chars = 0
    tool_result_chars = 0
    image_chars = 0
    for message in getattr(request, "messages", []) or []:
        role = getattr(message, "role", "")
        text_chars, msg_image_chars = _content_chars(message)
        # Assistant function arguments are prompt input on every continuation,
        # often the largest part of a code-writing turn. Ignoring them shifts
        # their share onto unrelated components and hides tool-loop growth.
        for call in getattr(message, "tool_calls", []) or []:
            raw = getattr(call, "raw_arguments", None)
            if raw:
                text_chars += len(raw)
            else:
                try:
                    text_chars += len(
                        json.dumps(getattr(call, "arguments", {}), separators=(",", ":"))
                    )
                except (TypeError, ValueError):
                    pass
        # CRITICAL: image chars are pulled OUT of the text buckets and summed
        # into ``images``, NEVER added alongside. Apportionment splits the fixed
        # ``context_tokens`` proportionally to total chars, so counting an
        # image's chars in both its text bucket AND ``images`` would double its
        # weight and over-attribute the shared total to conversation/tool_results.
        # Images from BOTH conversation and tool messages accumulate here.
        image_chars += msg_image_chars
        if role == "tool":
            tool_result_chars += text_chars
        else:
            conversation_chars += text_chars

    return {
        "system_prompt": system_prompt_chars,
        "custom_instructions": custom_instr_chars,
        "tool_inventory": len(blocks[1]),
        "tool_schemas": tool_schema_chars,
        "environment": len(blocks[2]),
        "knowledge": len(blocks[3]),
        "conversation": conversation_chars,
        "tool_results": tool_result_chars,
        "images": image_chars,
    }


def apportion_components(component_chars: Mapping[str, int], context_tokens: int) -> dict[str, int]:
    """Split ``context_tokens`` across components proportionally to char length.

    The provider bills one input total; this hands each component its share of
    that authoritative number, so the estimates SUM to the real context total
    (largest-remainder rounding, no drift). When the provider reported no
    context total (a failed call, or a provider that omits usage), every
    component is 0 — an honest "unknown" rather than a fabricated split.
    """
    keys = list(COMPONENT_KEYS)
    total_chars = sum(max(0, int(component_chars.get(k, 0))) for k in keys)
    if context_tokens <= 0 or total_chars <= 0:
        return {k: 0 for k in keys}

    # Largest-remainder apportionment: floor each share, then hand the leftover
    # tokens to the components with the largest fractional parts, so the split
    # is exact (sums to context_tokens) and stable rather than double-counting
    # or losing a few tokens to rounding on every call.
    exact: list[tuple[str, float]] = []
    for key in keys:
        share = max(0, int(component_chars.get(key, 0))) / total_chars * context_tokens
        exact.append((key, share))
    floored = {key: int(value) for key, value in exact}
    remainder = context_tokens - sum(floored.values())
    if remainder > 0:
        # Order by descending fractional part; ties broken by key for
        # determinism (two runs of the same snapshot must produce the same
        # split).
        by_frac = sorted(exact, key=lambda kv: (-(kv[1] - int(kv[1])), kv[0]))
        for key, _ in by_frac[:remainder]:
            floored[key] += 1
    return floored


@dataclass
class UsageAggregate:
    """A summed view over a set of rollup rows, for one report scope.

    Produced by :meth:`AnalyticsStore.aggregate`. ``by_provider`` and
    ``by_session`` map a name to its own :class:`UsageAggregate` (without the
    nested maps, one level deep) so the ``/analytics /usage`` screen can show
    totals, a per-provider table, and a per-session table from one query.
    """

    calls: int = 0
    ok_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    context_tokens: int = 0
    # Summed dollar cost in MICRO-USD, and how many of ``calls`` had a known
    # price. ``cost_known_calls < calls`` means the dollar figure is a LOWER
    # BOUND — some calls used models with no published price — which the report
    # marks (``$12.30+``) rather than presenting a partial sum as complete.
    cost_micro: int = 0
    cost_known_calls: int = 0
    # The decode-rate measures (see ``CallSnapshot`` for their shape and why
    # they are integers). ``decode_tokens`` is NOT ``output_tokens``: a call can
    # have output tokens and no window (a single-delta response), and dividing
    # one population by the other inflates the rate. ``decode_calls`` is that
    # population's count, so every reader can state its coverage.
    decode_us: int = 0
    decode_tokens: int = 0
    decode_calls: int = 0
    components: dict[str, int] = field(default_factory=lambda: {k: 0 for k in COMPONENT_KEYS})
    by_provider: dict[str, "UsageAggregate"] = field(default_factory=dict)
    by_session: dict[str, "UsageAggregate"] = field(default_factory=dict)

    @property
    def generation_tokens(self) -> int:
        """Output tokens that were visible generation, not hidden thinking."""
        return max(0, self.output_tokens - self.reasoning_tokens)

    @property
    def cost_usd(self) -> float:
        """The summed cost in whole dollars (from the micro-USD accumulator)."""
        return self.cost_micro / 1_000_000.0

    @property
    def cost_is_partial(self) -> bool:
        """True when some priced-in calls had no published price.

        The dollar total is then a lower bound: it counts every call we could
        price and silently omits the ones we could not. A report must SAY so
        rather than imply the omitted calls were free.
        """
        return self.cost_known_calls < self.calls

    @property
    def cost_is_known(self) -> bool:
        """True when at least one call in scope had a known price.

        ``False`` means nothing here is priceable (e.g. a local Ollama-only
        run), which the report renders as ``$—`` rather than ``$0.00``.
        """
        return self.cost_known_calls > 0

    @property
    def decode_tps(self) -> float | None:
        """Output tokens per second of MEASURED generation, or None.

        ``SUM(decode_tokens) / SUM(decode_us)`` over the calls that produced a
        window — a sum-weighted rate over a population, never a mean of
        per-call rates. A mean would weight a 20-token reply and a 20 000-token
        generation equally, so a scope's headline would be dominated by its
        shortest calls; and only the summed form composes, so a per-model row
        folds into a per-provider row folds into the headline with no
        re-weighting step and no second definition.

        ``None`` — never ``0`` — when no call in scope contributed a window.
        That is the state of every ledger recorded before this metric shipped,
        and ``0 tok/s`` would claim every one of those calls decoded instantly.
        A *measured* slow rate (under 1 tok/s) is a real value and is returned
        as one; the ``decode_us`` guard is only defence against a hand-built
        aggregate, since the recording predicate cannot admit ``decode_calls >
        0`` with a zero window.
        """
        if self.decode_calls <= 0 or self.decode_us <= 0:
            return None
        return self.decode_tokens / (self.decode_us / 1_000_000.0)

    @property
    def decode_coverage(self) -> float | None:
        """The share of ``calls`` the decode rate actually speaks for, or None.

        Partial coverage is the normal case (a pre-release ledger, a provider
        that answers in one frame, an aborted call with one delta), so a rate
        must never be presented as if it covered the whole scope. ``None`` when
        the scope has no calls at all, which is a different fact from ``0.0``:
        the latter says "none of the calls I can see carry a window".
        """
        if self.calls <= 0:
            return None
        return self.decode_calls / self.calls

    @property
    def total_tokens(self) -> int:
        """Every token the providers billed: full input context + output.

        ``context_tokens`` — not ``input_tokens`` — is the input half, because
        providers disagree on whether ``input_tokens`` already counts cache.
        Anthropic (this agent's primary provider) reports ``input_tokens``
        EXCLUDING cache reads/writes, so ``input_tokens + output_tokens`` would
        undercount a cached turn by the entire cache volume — usually the bulk
        of it (review A1). ``context_tokens`` is normalised upstream to the full
        input actually read (``input + cache_read + cache_write`` on Anthropic,
        ``== input`` on OpenAI where input already includes cache), so it is the
        one field that means "everything the provider read" on every provider.

        A call the provider gave no context total for still reports its output;
        its input simply reads as 0 here, which is honest — an unknown input is
        not a zero-token turn, but it is the only number we can stand behind.
        """
        return self.context_tokens + self.output_tokens

    @property
    def fresh_tokens(self) -> int:
        """Uncached input tokens, independent of how the provider reports input.

        Providers disagree on whether ``input_tokens`` already includes cache:
        Anthropic reports input EXCLUDING cache (so ``input == context - read
        - write``), while OpenAI-shaped usage folds cache into input (so
        ``context == input`` and a naive Fresh=input would show the FULL
        context). Subtracting cache from the normalised ``context_tokens`` is
        the one definition that is the uncached slice on every provider, and
        it is linear so computing it on the aggregate equals summing per-call.
        """
        return max(0, self.context_tokens - self.cache_read_tokens - self.cache_write_tokens)

    @property
    def cache_hit_rate(self) -> float | None:
        """Fraction of read context served from cache, or None when unknowable.

        Denominator is ``cache_read + context`` normalised: for providers whose
        ``input_tokens`` excludes cache (Anthropic) ``context_tokens`` already
        sums the three, and for providers whose input includes cache (OpenAI)
        ``context_tokens`` equals input, so ``cache_read / context_tokens`` is
        the honest hit rate in both worlds.
        """
        if self.context_tokens <= 0:
            return None
        return min(1.0, self.cache_read_tokens / self.context_tokens)


def sum_aggregates(parts: Iterable[UsageAggregate]) -> UsageAggregate:
    """Add several scopes into one, for a session tree or any other union.

    SUM THE COUNTERS, NEVER THE BOOLEANS. ``cost_is_partial`` and
    ``cost_is_known`` are derived from ``cost_known_calls`` against ``calls``,
    so adding the two counters makes both properties come out right for a MIXED
    subtree with no special cases:

    - parent fully priced + child partly unpriced -> ``cost_known_calls <
      calls`` -> ``$102.34+``. Correct: the tree total IS a lower bound.
    - parent fully unpriced + child priced -> ``cost_known_calls > 0`` -> a real
      figure with a ``+``, not ``$\u2014``. Correct: the tree really did spend
      priceable money.
    - both fully unpriced -> ``$\u2014``. Correct.

    OR-ing the booleans instead would give the second case ``$\u2014`` over a real
    spend. The nested ``by_provider``/``by_session`` maps are deliberately NOT
    merged: this returns a flat scope, and every caller wants one.

    The decode counters are added for the same reason the cost counters are:
    ``decode_tps``/``decode_coverage`` are derived from them, so summing the
    counters makes a MIXED subtree (one child with windows, one without) come
    out right with no special cases, while averaging the children's rates would
    weight a 20-token call and a 20 000-token one equally.
    """
    total = UsageAggregate()
    for part in parts:
        total.calls += part.calls
        total.ok_calls += part.ok_calls
        total.input_tokens += part.input_tokens
        total.output_tokens += part.output_tokens
        total.cache_read_tokens += part.cache_read_tokens
        total.cache_write_tokens += part.cache_write_tokens
        total.reasoning_tokens += part.reasoning_tokens
        total.context_tokens += part.context_tokens
        total.cost_micro += part.cost_micro
        total.cost_known_calls += part.cost_known_calls
        total.decode_us += part.decode_us
        total.decode_tokens += part.decode_tokens
        total.decode_calls += part.decode_calls
        for key, value in part.components.items():
            total.components[key] = total.components.get(key, 0) + value
    return total


@dataclass(frozen=True)
class ModelRateRow:
    """One model's throughput, from a grouped scan of the raw ledger.

    TWO RATES, AND THEY ARE DIFFERENT MEASUREMENTS — the field names differ at
    every layer (Python and the wire) so no surface can pick the wrong one by
    reading a similarly-named attribute:

    - ``decode_tps`` is the primary metric: ``decode_tokens / decode_us``, over
      calls that produced a measured first-to-last-output-delta window. It
      EXCLUDES calls with no window (a single-delta response, an aborted call
      that never emitted twice, anything recorded before this shipped), so it is
      forward-fill only.
    - ``wall_tps`` is ``wall_tokens / wall_us`` over calls with ``duration_ms >
      0`` and output tokens — both already-stored columns, so it covers the
      operator's entire existing history with no migration. It includes TTFT,
      provider queueing and consumer backpressure, so it is a WALL rate and must
      never be labelled decode speed: a model with a four-second first-token
      wait and a fast decode shows a low wall rate and a high decode rate, and
      that difference is the diagnosis rather than a defect.

    ``wall_*`` lives on this type only — ``UsageAggregate`` carries no wall
    field at all. Accumulating a wall rate into the aggregate would require a
    column, which would make it forward-fill and destroy the one property that
    makes it worth having; the cost of that choice is an explicit ledger read
    (``AnalyticsStore.model_rates``), which is honest about what it is.

    Every count is kept beside its sums so a reader can state coverage rather
    than imply the rate speaks for every call.
    """

    provider: str
    model_id: str
    calls: int
    output_tokens: int
    decode_us: int
    decode_tokens: int
    decode_calls: int
    wall_us: int
    wall_tokens: int
    wall_calls: int

    @property
    def decode_tps(self) -> float | None:
        """SUM/SUM over decode-timed calls, or None when there are none."""
        if self.decode_calls <= 0 or self.decode_us <= 0:
            return None
        return self.decode_tokens / (self.decode_us / 1_000_000.0)

    @property
    def wall_tps(self) -> float | None:
        """SUM/SUM over calls whose duration is a real sample, or None.

        ``None`` rather than ``0`` when no call in this row has both a positive
        duration and output tokens: ``0 tok/s`` would be a measurement claim
        about calls nothing was measured on.
        """
        if self.wall_calls <= 0 or self.wall_us <= 0:
            return None
        return self.wall_tokens / (self.wall_us / 1_000_000.0)


@dataclass(frozen=True)
class ChannelBreakdownRow:
    """One (channel, provider, basis, source) group of the channel ledger.

    Read by ``AnalyticsStore.channel_breakdown`` for the analytics payload's
    ``channels`` section and the session report's channel rows (PR-2, design
    §6). ``amount_micro`` sums the KNOWN amounts only and ``known_calls``
    counts the rows that carried one, so a reader can always separate "spent
    nothing" from "could not be sized" — the same pairing the rollup tables
    and the published ``spend_channels`` object keep. ``cost_source`` stays in
    the key because ``billed``/``provider_reported`` and
    ``billed``/``catalogue`` are different claims about the same channel.
    """

    channel: str
    provider: str
    billing_basis: str
    cost_source: str
    units: float
    amount_micro: int
    calls: int
    known_calls: int


@dataclass(frozen=True)
class ChannelPeriodRow:
    """One calendar bucket's channel spend, from ``channel_daily``/``_monthly``.

    The rollups carry the FULL dimension key (day/month × channel × provider ×
    model × basis); this read SUMS provider and model away by default so the
    result is a chartable series — one row per ``(period, channel, basis)`` —
    and keeps ``provider`` as a grouping dimension when ``by_provider=True`` is
    asked for (mirroring ``daily_series``'s ``by_model``). ``amount_micro`` is
    the known-money sum; ``known_calls`` counts the calls that had an amount.
    """

    period: str
    channel: str
    provider: str
    billing_basis: str
    units: float
    amount_micro: int
    calls: int
    known_calls: int


#: Depth cap for the per-session forest walk, mirroring the store's own cap on
#: the ``/session`` subtree query. Same reasoning: the ledger is one level deep
#: today, the code can already produce deeper trees, and a bounded walk is what
#: keeps malformed or cyclic data from turning a report into a hang.
MAX_SESSION_TREE_DEPTH = 32


@dataclass(frozen=True)
class SessionNode:
    """One session in the per-session table: its own spend and its subtree's.

    ``total`` is what the row RENDERS (own plus every descendant) and ``own`` is
    what this session alone spent; a leaf has them equal. ``children`` are the
    direct subagent sessions, each a node of the same shape, so the table can
    indent a subtree without a second pass over the edges.
    """

    session_id: str
    own: UsageAggregate
    total: UsageAggregate
    children: tuple["SessionNode", ...] = ()

    @property
    def has_children(self) -> bool:
        return bool(self.children)


def build_session_forest(
    by_session: Mapping[str, UsageAggregate],
    parents: Mapping[str, str],
) -> list[SessionNode]:
    """Re-partition a flat per-session map into roots carrying subtree totals.

    Why re-partition rather than simply add a subtree total to every row: the
    per-session column must keep summing to the headline total on the same
    screen. Measured on a real 871-session ledger:

    - sum of OWN over all sessions (today's flat table): $63,640.95 == total OK
    - sum of TREE totals over ROOTS only (this function): $63,640.95 == total OK
    - sum of TREE totals over ALL sessions (the naive fix): $71,718.15, +$8,077

    Rolling children up while still listing them at top level inflates the table
    by 12.7%. A per-session table whose rows do not add to the total printed
    above them is a worse defect than the one being fixed, so children are
    reachable only as sub-rows of the root that spawned them.

    Guards, because the ledger contains real malformed edges: an edge to an
    unknown session (a pruned parent) leaves the child a ROOT rather than
    dropping it, so its dollars stay in the column; a self-parent edge is
    ignored; and a cycle is broken by the depth cap plus a visited set, with any
    session the walk never reached re-promoted to a root. Every input session
    appears exactly once in the output, which is the property the sum rests on.
    """
    children_of: dict[str, list[str]] = {}
    for child, parent in parents.items():
        if child == parent or child not in by_session or parent not in by_session:
            # An edge to a session with no rows in this window/scope is not an
            # edge here: keeping it would hide the child under a parent that has
            # no row to be indented beneath.
            continue
        children_of.setdefault(parent, []).append(child)

    visited: set[str] = set()

    def build(sid: str, depth: int) -> SessionNode:
        visited.add(sid)
        own = by_session[sid]
        kids: list[SessionNode] = []
        if depth < MAX_SESSION_TREE_DEPTH:
            for child in sorted(children_of.get(sid, ())):
                if child in visited:
                    continue  # a cycle reaches an already-placed session
                kids.append(build(child, depth + 1))
        # Sum the counters (see ``sum_aggregates``) so a subtree mixing priced
        # and unpriced calls keeps the right lower-bound / unknown marks.
        total = sum_aggregates([own, *(kid.total for kid in kids)])
        return SessionNode(
            session_id=sid,
            own=own,
            total=total,
            children=tuple(sorted(kids, key=_node_order, reverse=True)),
        )

    # A root is a session no surviving edge points at. ``children_of`` already
    # dropped the edges whose parent is absent from this scope, so testing
    # membership there is the same test and needs no second rule.
    parented = {child for kids in children_of.values() for child in kids}
    roots = [build(sid, 0) for sid in by_session if sid not in parented]
    # Anything the descent never reached is part of a cycle whose every member
    # claims a parent. Promote it to a root rather than dropping it: a hidden
    # session is money missing from the column.
    roots.extend(build(sid, 0) for sid in by_session if sid not in visited)
    return sorted(roots, key=_node_order, reverse=True)


def _node_order(node: SessionNode) -> tuple[int, int]:
    """Sort key for the table: biggest SPEND first, tokens as the tiebreak.

    Keyed on the TREE total, not own spend, because the tree total is the figure
    the row shows and a table sorted by a number it does not display reads as
    unsorted. Tokens break the tie so an unpriced group still orders sensibly
    instead of collapsing into one $0 bucket \u2014 the same rule ``_group_section``
    already applies to the flat table.
    """
    return (node.total.cost_micro, node.total.total_tokens)


@dataclass(frozen=True)
class TimingSummary:
    """Observed logical-request timing; absent samples are never zero latency."""

    samples: int = 0
    mean_ms: float | None = None
    min_ms: float | None = None
    max_ms: float | None = None


#: ``tool_calls.origin`` for a call the MODEL emitted as a tool_use block. The
#: only origin any rate on :class:`ToolCallStats` is computed over.
ORIGIN_MODEL = "model"

#: ``tool_calls.origin`` for a call made by ``eval``'s ``dispatch_tool`` bridge:
#: the model's CODE calling a tool. Recorded so the calls are visible and can be
#: accounted for, and kept out of every rate — see the origin partition on
#: :class:`ToolCallStats`.
#:
#: These are named here rather than being bare literals in the reader because a
#: misspelling silently moves rows into the wrong population instead of failing.
#: The WRITER (``harness/loop.py``) still passes the strings literally: that
#: package deliberately carries no analytics dependency (see
#: ``LoopConfig.record_tool_call``), so the two sides are pinned together by a
#: test that asserts the loop's emitted origins are exactly these values.
ORIGIN_NESTED = "nested"

#: Faults the MODEL is responsible for: the harness could not dispatch the call
#: at all because what the model emitted was not a usable call. These and only
#: these are the numerator of the tool-call error rate.
MODEL_FAULTS: frozenset[str] = frozenset({"unknown_tool", "invalid_arguments", "duplicate_id"})

#: Faults nobody's accuracy is measured by: the user cancelled the call, or the
#: harness's own approval plumbing broke. Excluded from BOTH rates and from both
#: denominators — a call the user denied says nothing about how well the model
#: emits calls, and counting it would let a cautious operator look like a bad
#: model. Still recorded so the counts reconcile against the total.
EXCLUDED_FAULTS: frozenset[str] = frozenset({"denied", "aborted", "skipped", "gate_failed"})


@dataclass(frozen=True)
class ToolCallStats:
    """Per-session tool-call outcome counts and the two rates derived from them.

    ``None`` is never returned for this type where the answer is "unknown": the
    OWNER of that distinction is ``SessionReport.tool_calls``, which is ``None``
    when the session predates tool-call recording. An instance of this class
    always describes real measured rows.

    **THE ORIGIN PARTITION — the invariant this type exists to enforce.** Every
    count and every rate on this type EXCEPT :attr:`nested_total` /
    :attr:`nested_ok` / :attr:`nested_excluded` / :attr:`all_excluded` /
    :attr:`recorded` describes calls whose stored ``origin``
    is ``'model'``: a tool_use block the model actually emitted. Calls
    dispatched by ``eval``'s ``dispatch_tool`` bridge are the model's CODE
    calling a tool, not the model emitting a call, and they arrive in scripted
    loops — pooling them lets one twenty-iteration retry loop drag the headline
    accuracy figure wherever it likes (measured: two model calls, one faulted,
    plus a 20-call ``eval`` loop reports 95.5% where the true model-emission
    figure is 50%, and the distortion grows with exactly the composition-heavy
    runs the figure is most wanted for). Nested calls are counted separately and
    NEVER folded into a rate.

    A future edit that adds a rate here must derive it from the model-origin
    fields only. If a nested rate is ever wanted, give it a ``nested_`` name and
    its own row rather than widening one of these: the two populations are not
    comparable, and a shared name is how they get re-pooled.

    The two rates are deliberately SEPARATE and separately named because they
    answer different questions and share no denominator — which is also why the
    renderer must not draw them as bars beside one another.
    """

    #: MODEL-EMITTED calls, whatever their fault. NOT every call the session
    #: made — see the origin partition above; :attr:`recorded` is that figure.
    total: int = 0
    #: Model-emitted calls with no fault at all: dispatched, ran, returned
    #: without error.
    ok: int = 0
    #: ``fault`` -> count over MODEL-EMITTED calls, for every nonempty fault.
    #: Carries the breakdown the rates summarise, so the screen can name WHICH
    #: invalidity dominated.
    faults: dict[str, int] = field(default_factory=dict)
    #: ``tool_name`` -> count of faulted MODEL-EMITTED calls. Recorded from day
    #: one so a "which tool does this model get wrong" view is a rendering
    #: change later rather than a schema change.
    faults_by_tool: dict[str, int] = field(default_factory=dict)
    #: Calls dispatched by ``eval``'s bridge — every row whose ``origin`` is not
    #: ``'model'``. Counted so the screen can ACCOUNT for them (a reader who
    #: sees 30 calls happen and a rate over 10 needs to know where 20 went)
    #: while no rate is computed over them.
    nested_total: int = 0
    #: Nested calls that ran cleanly, so the nested row can read ``N · M ok``.
    #: No rate is derived from it, deliberately.
    nested_ok: int = 0
    #: Nested user/harness exclusions must not become headline failures. Keep
    #: them apart from ``excluded``: nested_total already removes these rows
    #: from model-only denominators, so pooling would subtract them twice.
    nested_excluded: int = 0

    @property
    def all_excluded(self) -> int:
        """Both origins, for the recorded = ok + failed + excluded partition."""
        return self.excluded + self.nested_excluded

    @property
    def recorded(self) -> int:
        """Every tool call recorded for the session, BOTH origins.

        Named apart from :attr:`total` rather than being what ``total`` means,
        so that reaching across the origin partition is always explicit at the
        call site, as it is for :attr:`all_excluded`.
        """
        return self.total + self.nested_total

    @property
    def emitted(self) -> int:
        """Calls that count toward validity: total minus user/harness exclusions.

        The validity denominator. A denied or aborted call was never allowed to
        prove anything about the model, so it is removed from the denominator
        rather than counted as a success — counting it as either would move the
        figure for a reason that has nothing to do with the model.
        """
        return self.total - sum(self.faults.get(name, 0) for name in EXCLUDED_FAULTS)

    @property
    def model_faults(self) -> int:
        """Calls the harness could not dispatch because the model emitted junk."""
        return sum(self.faults.get(name, 0) for name in MODEL_FAULTS)

    @property
    def excluded(self) -> int:
        """Calls removed from both denominators: denied, aborted, skipped, gate.

        Exposed rather than left implicit inside :attr:`emitted` because the
        renderer must be able to NAME this number. It is the entire difference
        between :attr:`total` and :attr:`emitted`, and an unexplained gap
        between two counts printed one line apart reads as the screen
        miscounting — the exact misreading this feature exists to remove.
        """
        return sum(self.faults.get(name, 0) for name in EXCLUDED_FAULTS)

    @property
    def execution_faults(self) -> int:
        """MODEL-EMITTED calls that were dispatched and then failed inside the tool.

        Model-origin only, like every other count here (see the origin partition
        on the class). A nested call that failed inside its tool is in
        ``nested_total - nested_ok``, not here — which is why the rendered row
        states its scope: an "errors" count whose scope is unstated is read as
        the model's.
        """
        return self.faults.get("execution", 0)

    @property
    def tool_call_error_rate(self) -> float | None:
        """Rejected/invalid model invocations divided by eligible emitted calls.

        Not semantic tool-selection correctness or proof that every tool error
        is model-caused. Nested calls and user/harness exclusions never reach
        this denominator. Compute the ratio directly, not from rounded validity,
        so small error rates retain their measured precision.
        """
        emitted = self.emitted
        return self.model_faults / emitted if emitted > 0 else None

    @property
    def validity(self) -> float | None:
        """Share of EMITTED calls the harness could dispatch, 0.0-1.0.

        **This is the benchmarking number.** It means: of the tool calls this
        model emitted, what fraction were well-formed enough to run. It does
        NOT mean the tool succeeded, and it does NOT mean the model chose the
        right tool for the job — both are outside what the harness can observe.

        ``None`` when nothing was emitted: a rate over an empty denominator is
        unknown, and this screen never draws unknown as a measured zero.
        """
        emitted = self.emitted
        if emitted <= 0:
            return None
        return (emitted - self.model_faults) / emitted

    @property
    def execution_error_rate(self) -> float | None:
        """Share of DISPATCHED calls that failed inside the tool, 0.0-1.0.

        Diagnostic only, and explicitly **not** a model-accuracy figure: it
        counts the web being down, a missing file, an MCP server refusing
        credentials. A model cannot be graded on it, which is why it is named
        and rendered apart from :attr:`validity` rather than folded into one
        "error rate".

        Denominator is calls that actually RAN — emitted minus model faults —
        because a call the harness rejected never reached a tool to fail in.
        """
        dispatched = self.emitted - self.model_faults
        if dispatched <= 0:
            return None
        return self.execution_faults / dispatched


@dataclass(frozen=True)
class SessionRequest:
    """A bounded recent-ledger row, deliberately excluding payloads and errors."""

    request_id: str
    ts_ms: int
    provider: str
    model_id: str
    purpose: str
    outcome: str
    usage_reported: bool | None
    context_tokens: int
    output_tokens: int
    duration_ms: float | None
    ttft_ms: float | None
    preparation_ms: float | None
    #: Whether the provider call SUCCEEDED — the recorded truth, and the only
    #: honest success predicate for a request. ``outcome`` above is
    #: ``str(stop_reason)`` from a provider-specific finish-reason map (or an
    #: exception class name), so it labels a failure well and decides one badly.
    #: ``None`` means unknown, not failed: it is what an impossibly-old ledger
    #: with no ``ok`` column would yield, and unknown must never be drawn as a
    #: warning. APPENDED LAST deliberately — this dataclass is constructed
    #: positionally, so inserting a field mid-list silently shifts the timings.
    ok: bool | None = None


@dataclass(frozen=True)
class SessionReport:
    """One consistent exact-ID ledger snapshot, not a transcript-derived bill.

    Every field EXCEPT ``descendants_aggregate``/``descendant_ids``/
    ``descendants_by_basis`` is scoped to
    the exact ID: no copied fork history is joined, a resumed ID sees its
    retained rows, and queued recorder writes and pruned history cannot be
    recovered. ``available=False`` is distinct from an available report with
    zero calls.

    The two descendant fields are the ONE deliberate exception, and the reason
    the scoping sentence above is per-field rather than blanket: a session that
    spawned subagents spent money through them, and a report that answers "what
    has this session cost me" with the own-scope figure alone understates it by
    whatever the children burned (measured: $31.28 own vs $102.34 tree on a
    real session). The DIAGNOSTIC sections stay own-scope on purpose — by_model,
    by_purpose and the timings answer "where did MY context go", and folding a
    child's model mix into them would corrupt a reading that is currently
    correct. Only the Totals block reads the subtree, and ``/session`` labels
    that asymmetry on screen.
    """

    session_id: str
    available: bool = True
    aggregate: UsageAggregate = field(default_factory=UsageAggregate)
    by_model: dict[tuple[str, str], UsageAggregate] = field(default_factory=dict)
    by_model_basis: dict[tuple[str, str, str], UsageAggregate] = field(default_factory=dict)
    # Consumption grouped by the ``purpose`` column (``turn``, ``compaction``,
    # ``aside``, ``naming``, ``compaction_advisor``). Distinct from
    # ``by_purpose_outcome``, which is COUNT(*) only: a count cannot answer
    # "what did compaction cost me", which is the question the /session screen's
    # by-purpose chart exists to answer. Both are kept because they carry
    # different facts — this one the consumption, that one the failure tally.
    by_purpose: dict[str, UsageAggregate] = field(default_factory=dict)
    #: A (purpose, outcome) cross-tab: a DIAGNOSTIC LABEL, never the failure
    #: count. ``ok_calls`` on the aggregates above is the count. The distinction
    #: is load-bearing: ``outcome`` is provider-specific
    #: (``stop``/``length``/``toolUse``/``refusal``, or an exception class name)
    #: and an older ledger reports every row as ``unknown``, so deriving
    #: failures from it painted an entire healthy session in ``warning``. What
    #: this IS good for is saying WHICH failure a failed request hit — the
    #: actionable half, and the reason the field is kept.
    by_purpose_outcome: dict[tuple[str, str], int] = field(default_factory=dict)
    missing_usage_calls: int = 0
    unknown_usage_calls: int = 0
    timings: dict[str, TimingSummary] = field(default_factory=dict)
    recent: tuple[SessionRequest, ...] = ()
    first_ts_ms: int | None = None
    last_ts_ms: int | None = None
    #: Everything this session's SUBAGENTS spent, at any depth — own scope
    #: excluded, so ``aggregate + descendants_aggregate`` is the tree and the
    #: two never double-count. ``None`` means the walk could not run (an older
    #: ledger with no ``parent_session_id`` column), which is distinct from a
    #: zeroed aggregate meaning "walked, and this session has no children":
    #: the first must not be rendered as "$0.00 subagents".
    descendants_aggregate: UsageAggregate | None = None
    descendants_by_basis: dict[str, UsageAggregate] = field(default_factory=dict)
    #: The descendant session IDs the walk reached, nearest-first. Carried so a
    #: caller can say "20 subagents" without a second query, and so a test can
    #: assert the walk's REACH rather than only its sums.
    descendant_ids: tuple[str, ...] = ()
    #: Tool-call outcomes for this session, or ``None`` for UNKNOWN — no
    #: ``tool_calls`` table (a ledger written before this shipped) or no rows for
    #: this session. ``None`` and a zeroed ``ToolCallStats`` mean opposite
    #: things and the renderer must not conflate them: the first is "we did not
    #: measure", the second is "we measured, and it was zero". Every session
    #: recorded before this feature has no tool data and must read ``unknown``.
    tool_calls: ToolCallStats | None = None
    #: The channel ledger's rows for this exact session, grouped by
    #: (channel, provider, basis, source) — PR-2's ``channels`` section on the
    #: desktop session report, read on the report's own WAL snapshot when the
    #: caller opts in (``session_report(..., channels=True)``). Empty for a
    #: caller that did not ask, for a session with no channel rows, and for a
    #: ledger without the channel tables at all (a pre-feature database reads
    #: as "no channels recorded", exactly like an empty one — the section is
    #: additive and never fails the report).
    channels: tuple[ChannelBreakdownRow, ...] = ()

    @property
    def subtree_aggregate(self) -> UsageAggregate:
        """Own spend plus every descendant's: the "what did this cost me" total.

        Falls back to the own aggregate when the descendant walk was
        unavailable, so a caller always gets a number that is true — just, in
        that case, a narrower one.
        """
        if self.descendants_aggregate is None:
            return self.aggregate
        return sum_aggregates((self.aggregate, self.descendants_aggregate))

    @property
    def has_descendants(self) -> bool:
        """Whether a subagent breakdown is worth drawing at all."""
        return bool(self.descendant_ids)


@dataclass(frozen=True)
class UsagePeriod:
    """One row of the daily/monthly rollup: a calendar bucket's summed spend.

    Produced by :meth:`AnalyticsStore.daily_series` / ``monthly_series`` /
    ``series_totals`` from the ``usage_daily`` / ``usage_monthly`` rollup
    tables (which the ledger's own ``record_batch`` maintains — see the store
    module docstring). ``period`` is the bucket key: a local ``YYYY-MM-DD`` for
    a daily row, ``YYYY-MM`` for a monthly row, or ``""`` for a totals row that
    sums a whole window. ``model`` is ``provider/model_id`` for a per-model row
    and ``""`` for the across-models aggregate a ``by_model=False`` query
    returns (summed in SQL, not Python, so the view stays cheap).

    The cost fields mirror :class:`UsageAggregate` exactly so the time-series
    view reuses the screen's existing money vocabulary: micro-USD integers for
    an exact ``SUM``, plus a count of the priced calls so a bucket that
    included an unpriceable model renders as a lower bound (``$X+`` / the ``≥``
    floor) rather than a confident understatement. ``cost_is_floor`` is the
    name the chart reads; it is the same condition as ``cost_is_partial`` but
    stated positively for the bar renderer.
    """

    period: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    context_tokens: int = 0
    cost_micro: int = 0
    cost_known_calls: int = 0
    calls: int = 0

    @property
    def total_tokens(self) -> int:
        """Every token the providers billed in this bucket: input + output.

        ``context_tokens`` (the normalised, cache-inclusive input) plus
        ``output_tokens`` — the same definition :meth:`UsageAggregate.total_tokens`
        uses, so a daily bar and the headline totals cannot tell two different
        stories about "how many tokens".
        """
        return self.context_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        """The bucket's summed cost in whole dollars (from micro-USD)."""
        return self.cost_micro / 1_000_000.0

    @property
    def cost_is_known(self) -> bool:
        """True when at least one call in this bucket had a published price."""
        return self.cost_known_calls > 0

    @property
    def cost_is_partial(self) -> bool:
        """True when some calls in this bucket could not be priced.

        The dollar figure is then a LOWER BOUND: it counts every priceable
        call and silently omits the rest, so the chart marks it (``$X+`` / the
        ``≥`` floor) rather than presenting a partial sum as complete — the
        same "unknown ≠ free" honesty the aggregate carries.
        """
        return self.cost_known_calls < self.calls

    #: Positive-sense alias for :attr:`cost_is_partial`, named for the bar
    #: renderer that draws a ``≥`` floor mark when a bucket's cost is a lower
    #: bound. One concept, two names, so the store and the view each read the
    #: one that states their intent.
    @property
    def cost_is_floor(self) -> bool:
        return self.cost_is_partial


def usage_component_chars_json(chars: Mapping[str, int]) -> str:
    """Serialise a component-char map compactly (for a per-call debug row)."""
    return json.dumps({k: int(chars.get(k, 0)) for k in COMPONENT_KEYS}, separators=(",", ":"))


_WS_RE = re.compile(r"\s+")


#: Fallback width the per-session table renders a label at, used when a caller
#: has no frame to budget against (a test, or a report built before layout).
#:
#: The RENDERED budget is passed in per frame — see :func:`session_table_labels`
#: — because a fixed pre-render constant cuts rows to fit a width the panel is
#: not actually enforcing. Design review D2: at 140 columns ``build_report``
#: offers the name column 48 cells, so every label composed against 32 left 16
#: of them empty while its own title was being amputated to fit.
SESSION_LABEL_CHARS = 32

#: Floor on the budget a caller may ask for. Below this the name has stopped
#: doing its job — an id fragment plus two characters of title identifies
#: nothing — so a narrower frame drops columns (``_WIDE_TABLE_MIN``) rather
#: than shaving the label further.
_MIN_LABEL_CHARS = 12

#: Shortest id fragment a disambiguating suffix may use. Grown per collision
#: group until the group's members are actually distinguishable, so the common
#: case stays short and a 22-way collision still resolves.
_MIN_SUFFIX_CHARS = 4

#: Name characters a suffixed label must keep. The fragment may grow only until
#: it would cut into this, which is what bounds the suffix (review F8): without
#: a ceiling it grew to the longest id in the group, so a long id ate its own
#: name entirely and the row rendered as a bare ``· <id>`` — indistinguishable
#: from an unnamed row, and wider than the column, which pushed the number
#: columns right. Eight characters is a role plus a separator (``coder · …``),
#: the least that still says what KIND of session this is.
_MIN_NAME_CHARS = 8


def _fragment_cap(budget: int) -> int:
    """Longest id fragment a suffix may use at this label ``budget``.

    Derived from the budget rather than fixed, so the ``len(label) <= budget``
    invariant holds at every width while the fragment is still allowed to grow
    as far as it must to separate a group. At the 32-char budget this yields 21
    — comfortably past the 12 characters a canonical session id has, so hex ids
    always separate fully and only the long synthetic ``lop-eval-…`` shapes can
    reach the ceiling. There a group's members stay ambiguous in the LABEL,
    which is honest: they remain separate rows carrying their own money.
    """
    return max(_MIN_SUFFIX_CHARS, budget - 3 - _MIN_NAME_CHARS)


#: Characters dropped from the end of a cut label before the ``…`` is added.
#:
#: ``resume._condense``'s set is ``" ,.;:"`` — sentence punctuation, so a cut
#: does not read as ``sentence.…``. This adds ``·``, and that ONE character is
#: the only deliberate difference between the two rules. It exists because
#: analytics COMPOSES labels the picker never sees: a subagent row is
#: ``<role> · <parent title>``, so a narrow frame that condenses the title away
#: leaves ``architect ·… · 1aae`` — a separator with nothing on either side of
#: it, which reads as a rendering fault rather than as a shortened title.
#: Measured on the operator's backfilled ledger: 20 rows at a 30-cell budget.
_CONDENSE_STRIP = " ,.;:·"


def condense_label(text: str, max_chars: int) -> str:
    """``text`` on one line, cut on a word boundary and marked with ``…``.

    The rule is ``resume._condense``'s, reused rather than re-invented: cut a
    character short of the limit, back up to the last word boundary when that
    costs less than 12 characters, drop trailing punctuation so the ellipsis
    does not read as ``sentence.…``, and mark the cut. The only difference is
    the strip set — see :data:`_CONDENSE_STRIP`.

    It is duplicated here rather than imported because ``resume`` is
    import-guarded to stay free of the engine and the dependency may only point
    one way (analytics may read resume; resume must never import analytics) —
    and this module is on the recorder's hot path. Kept in step with that
    function so the two sibling surfaces cut the same way; the picker's
    docstring states the shared principle, that *a prefix of a sentence is still
    recognisable* only when the reader can see it IS a prefix.

    Without the marker (design review D1) 78% of composed rows ended in a word
    fragment — ``Apply config.`` reads as a complete title, ``Update Provid``
    reads as a rendering fault, and neither tells the reader which it is.
    """
    flat = _WS_RE.sub(" ", (text or "").strip())
    if max_chars <= 0:
        return ""
    if len(flat) <= max_chars:
        return flat
    if max_chars == 1:
        return "…"
    cut = flat[: max_chars - 1]
    spaced = cut.rsplit(" ", 1)[0]
    if len(spaced) >= max_chars - 12:
        cut = spaced
    return cut.rstrip(_CONDENSE_STRIP) + "…"


def short_session_label(session_id: str, name: str = "", budget: int = SESSION_LABEL_CHARS) -> str:
    """A compact label for a session in the per-session table.

    Prefers a human name when one exists, falling back to the 12-hex id. Kept
    here so the store and the TUI agree on how a session is named without the
    store importing a widget.

    A name longer than ``budget`` is condensed WITH an ellipsis rather than hard
    cut (design review D1/D5): 249 of 325 plain named rows were silently losing
    their tail, so the table gave the reader no way to tell a complete title
    from a fragment. The id fallback is NOT ellipsised — an id prefix is a
    prefix by construction and every other surface shows it the same way.

    NOT unique across sessions, by construction — two sessions with the same
    name, or whose names agree within ``budget``, render the same string.
    Anything building a per-session TABLE must therefore key it by session id
    and treat this as display text only; see :func:`session_table_labels`.
    """
    budget = max(_MIN_LABEL_CHARS, int(budget))
    name = _WS_RE.sub(" ", (name or "").strip())
    if name:
        return condense_label(name, budget)
    return (session_id or "unknown")[:12]


def session_table_labels(
    names_by_id: Mapping[str, str], budget: int = SESSION_LABEL_CHARS
) -> dict[str, str]:
    """Per-session-id display labels, disambiguated where they would collide.

    A row that renders the same string as another row is not just ugly, it is
    unusable: the reader cannot say WHICH session spent the money, and the two
    rows are indistinguishable in a way two hex ids never are. That is the
    failure the naming work set out to remove, and composed subagent labels
    (``<role> · <parent title>``) reintroduce it by construction — every sibling
    delegated under one parent with one role composes byte-identically, and the
    real ledger has parents with 46, 29 and 24 such children.

    So a label shared by more than one session gets a ``· <id fragment>``
    suffix, and the name is condensed to make ROOM for it rather than letting
    the suffix fall off the budget's edge — a truncated disambiguator
    disambiguates nothing. The fragment is the shortest prefix (>= 4) that
    separates the members of that collision group, so the ordinary case stays
    short and a 22-way collision still resolves; it is a prefix of the session
    id precisely so it can be matched against the id every other surface shows.

    ``budget`` is the width the FRAME will actually render this column at, and
    it is the caller's to supply (design review D2). The panel grows its name
    column with the card — 30 cells narrow, up to 48 wide — so composing against
    a fixed 32 both mutilated wide rows that had room to spare and overran the
    narrow column, which is what sent the number columns ragged.

    Grouping is on the CONDENSED stem, not the full name (review F7). Two
    different names that condense to the same stem are the same string on
    screen, so they are one collision group and their fragments are chosen to
    separate all of them; grouping on the pre-cut name let two groups render
    identical labels while each believed itself resolved.

    An UNNAMED row's label is already an id prefix, so it is widened in place
    rather than given a suffix that would repeat the id back to itself.

    Rows whose label is already unique are left EXACTLY as
    :func:`short_session_label` renders them — the suffix is a cost paid only
    where it buys something.
    """
    budget = max(_MIN_LABEL_CHARS, int(budget))
    base: dict[str, str] = {
        sid: short_session_label(sid, name, budget) for sid, name in names_by_id.items()
    }
    groups: dict[str, list[str]] = {}
    for sid, label in base.items():
        groups.setdefault(label, []).append(sid)

    labels: dict[str, str] = {}
    for label, sids in groups.items():
        if len(sids) == 1:
            labels[sids[0]] = label
            continue
        # Widen the fragment until it actually separates this group, bounded at
        # both ends: by the longest id present (ids sharing a full value cannot
        # happen for a primary key, but the loop must terminate regardless) and
        # by the budget-relative cap, so the suffix can never grow past the
        # point where it would consume the name it is meant to qualify.
        longest = min(max((len(sid) for sid in sids), default=0), _fragment_cap(budget))
        width = _MIN_SUFFIX_CHARS
        while width < longest and len({sid[:width] for sid in sids}) < len(sids):
            width += 1
        for sid in sids:
            if not (names_by_id.get(sid) or "").strip():
                # UNNAMED rows already render an id prefix, so appending a
                # second copy of that id would read ``abc123 · abc1``. Widen the
                # prefix in place instead: it is the same fallback, just far
                # enough along the id to be unambiguous.
                labels[sid] = (sid or "unknown")[: max(width, 12)][:budget]
                continue
            suffix = f" · {(sid or 'unknown')[:width]}"
            # Condensed from the ORIGINAL name against the reduced room, not
            # re-cut from the already-condensed stem: cutting twice spends a
            # character on an ellipsis that a second ellipsis then replaces, so
            # the row loses a letter of title for nothing. ``room`` is provably
            # positive because ``_fragment_cap`` bounds the suffix by a third of
            # the budget (review F8/F9) — a label can never collapse to a bare
            # ``· frag`` with a leading separator and no name.
            room = budget - len(suffix)
            labels[sid] = f"{condense_label(names_by_id.get(sid) or '', room)}{suffix}"
    return labels
