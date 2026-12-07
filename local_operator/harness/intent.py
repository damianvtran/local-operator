"""The ``i`` intent field: schema injection, sanitisation, streaming scrape.

The working line used to narrate MECHANICS — "thinking", then "composing
bash", then "bash" — which tells the user which machine part is moving and
nothing about the work. What they need is the model's own one-line claim about
what it is doing, and the only component that knows that is the model. So we
ask for it: one extra property on every tool's wire schema, filled by the same
token stream that fills the real arguments, at the cost of no second model
call and a few tokens on a prompt-cached tools array.

Three rules hold this together, and each of them is load-bearing:

1. **The intent is never an argument.** It rides in the arguments dict because
   that is the only channel a tool call has, and it is lifted off before
   validation and before ``execute``. Every builtin params model is pydantic
   with ``extra="forbid"``, so a leaked ``i`` makes strict tools reject the
   call outright.
2. **A malformed intent must cost nothing.** It is narration; the work is the
   call. Anything that is not a usable string degrades to ``None`` and the
   call proceeds exactly as it would have before this file existed.
3. **It is model-controlled text reaching a terminal frame**, so it is
   sanitised with the same treatment tool names get on the approval prompt —
   control sequences stripped, whitespace collapsed, bounded.

Named ``i`` rather than ``intent`` deliberately: it is declared on every tool
in the tools array and emitted on every call, so the short name is paid for
once per prompt-cache prefix and once per call, and the description carries
the meaning the name does not.

The PHRASES built from the field live here too (:func:`tool_activity`,
:func:`batch_activity` and the two ``ACTIVITY_*`` words). Two surfaces narrate
a session's current step — the main conversation's working line and the
subagent panel's rows — and they read side by side in one frame, so the words
are derived once here rather than twice in the two renderers.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import Any, NamedTuple

# ``local_operator.ansi`` is imported inside the two sanitisers, never here:
# ``harness.types`` imports this module, the evaluation runner core imports
# ``harness.types``, and ``ansi`` is on the runner's import denylist
# (tests/unit/evaluation/runner/test_isolation.py::FORBIDDEN_PREFIXES).

#: Wire name of the intent property. Matches oh-my-pi's ``INTENT_FIELD``.
INTENT_FIELD = "i"

#: Hard bound on a stored intent. NOT a display width — the renderer
#: ellipsises against the real row width, which it knows and this module does
#: not. This exists so a model that emits a kilobyte cannot park a kilobyte in
#: every event and every session dump.
INTENT_MAX_CHARS = 200

#: What the model is told the field is for, in the schema itself.
#:
#: A POINTER, not the rule. The description is declared on every tool, so its
#: cost is multiplied by the size of the tool surface: the previous
#: self-sufficient wording ran ~41 tokens x 24 tools = ~980 tokens of the
#: tools array, restating what ``prompts_md/system.md`` ("Most tools take
#: `i`...") already says at greater length and with the negative examples.
#: One full rule in the system prompt and its shape here cost a fraction of
#: that and contradict nothing.
#:
#: Deliberately NOT reduced to oh-my-pi's bare ``"concise intent"``: the
#: failure this field exists to fix IS the model narrating the mechanism, and
#: the schema description is the text closest to the point of emission, so it
#: keeps the shape of the rule ("2-6 words, present participle") and delegates
#: only the elaboration. Keep the full rule in system.md; do not re-inline it
#: here.
#:
#: Shortened once more by the context diet (71 -> 46 chars, on every published
#: tool): "Concise" and the sentence scaffolding restated what "2-6 words" says.
#: The rule's SHAPE is kept, per the paragraph above.
# The repeated pointer adds no constraint: the unchanged system rule already
# supplies goal-vs-mechanism examples. Keep the emission-local shape (not a
# bare "goal") while funding restored, independently pinned safety clauses.
INTENT_DESCRIPTION = "Intent: 2-6 words, present participle."

#: The exact property injected into every tool schema. Compared by VALUE in
#: :func:`intent_is_injected` to tell our field apart from a tool that
#: genuinely owns a parameter called ``i`` — an MCP server's schema is its
#: own, and stealing its ``i`` would silently drop a real argument.
INTENT_PROPERTY: dict[str, Any] = {"type": "string", "description": INTENT_DESCRIPTION}

#: How far into a streaming argument buffer the partial-intent scrape looks.
#: ``i`` is injected as the FIRST property and a 2-6 word value closes within
#: a few tokens, so anything past this window is not a leading intent; the cap
#: is what keeps the scrape O(1) against a 14 KB ``write`` payload.
INTENT_SCAN_LIMIT = 512

#: Matches a CLOSED leading ``{"i": "..."}`` string in a partial JSON buffer.
#: Anchored at the start of the arguments on purpose: it makes a false
#: positive impossible (no depth tracking, no nested ``"i"`` key, no ``i``
#: inside another string value — a quote there is backslash-escaped and cannot
#: start this match) and it costs one failed match at character three for
#: every call whose first key is something else. An unterminated value simply
#: does not match, which is the wanted behaviour: a label that grows character
#: by character on a repainting row is worse than no label.
_LEADING_INTENT_RE = re.compile(r'\s*\{\s*"i"\s*:\s*"((?:[^"\\\x00-\x1f]|\\.)*)"')


#: JSON-Schema keywords whose value is a MAP of name -> subschema. Their keys
#: are author-chosen names (a property called ``title`` is a real argument),
#: never schema keywords, so the strip must recurse into the values without
#: ever filtering the keys at that level. Getting this wrong deletes a real
#: property: see :func:`_strip_titles`.
_SCHEMA_MAP_KEYWORDS = frozenset(
    {
        "properties",
        "$defs",
        "definitions",
        "patternProperties",
        "dependentSchemas",
        # draft-07 `dependencies` and 2019-09 `dependentRequired` are keyed by
        # property name too. Their blast radius is smaller than `properties`'
        # — they constrain what must accompany a field rather than what may be
        # sent, so nothing is dropped from a call — but a property named
        # `title` still loses its conditional requirement, which is the same
        # class of silent corruption for no benefit.
        "dependencies",
        "dependentRequired",
    }
)

#: Keywords whose value is INSTANCE DATA, not a schema. A ``default`` of
#: ``{"title": "untitled"}`` is a value the model is told to send, not an
#: annotation to strip, so these are copied through untouched rather than
#: walked.
_INSTANCE_DATA_KEYWORDS = frozenset({"default", "const", "enum", "examples"})


def _strip_titles(value: Any) -> Any:
    """Recursively drop pydantic's generated ``title`` ANNOTATIONS from a schema.

    ``BaseModel.model_json_schema()`` emits ``"title": "Path"`` beside every
    property and ``"title": "ReadParams"`` on every model — a restatement of a
    name the schema already carries as its key. No provider requires it (this
    tree's wire clients never read the field) and no model needs it, but it is
    serialized into the tools array on every request: 148 keys costing 2,953
    characters (~1,060 billed tokens) across the 24-tool default surface,
    counting with ``json.dumps`` DEFAULT separators — 2,657 with compact
    separators. The serializer is named because the same saving has two
    legitimate numbers, and a figure without one becomes the next agent's
    evidence for whichever they assume.

    SCHEMA-AWARE, not key-name-blind, and that distinction is load-bearing.
    ``title`` is both a JSON-Schema keyword AND an extremely common property
    NAME on real MCP servers — Linear ``create_issue``, Notion ``create_page``,
    GitHub ``create_issue``, Jira. A blind ``k != "title"`` filter at every
    dict level deleted the property from the MODEL-FACING schema while leaving
    it in ``required`` — a schema whose ``required`` names an undeclared
    property, which is invalid, and which under the ``additionalProperties:
    false`` these servers ship makes the model's own correct payload
    unrepresentable. Measured against the broken schema with
    ``Draft202012Validator``:
    ``Additional properties are not allowed ('title' was unexpected)``. A
    strict-mode provider therefore rejects the very call the model was right
    to make, and the tool is uncallable.

    Stated precisely because an earlier version of this comment claimed the
    argument was silently DROPPED on the wire. It is not: the manager feeds
    ``prepare_outbound_args`` the SERVER's schema
    (``McpManager._schema_parts`` reads ``tool.input_schema``), never this
    stripped copy, so outbound hygiene is unaffected. The harm sits upstream
    of that — the model is never told the argument exists and cannot legally
    send it — which is worse rather than better, since it breaks the tool for
    every call rather than mangling one.

    Hence the two keyword sets above: recurse into
    :data:`_SCHEMA_MAP_KEYWORDS` values WITHOUT filtering their keys, and do
    not walk :data:`_INSTANCE_DATA_KEYWORDS` at all.

    Only ``title`` goes. ``description`` on a property is the adherence
    surface — it is what makes the model pass the right thing — and stripping
    it would trade tokens for correctness.

    Applied here, at the one choke point every AgentTool's schema passes
    through, so MCP tools (``mcp/tool_bridge.py``) are covered by the same
    pass rather than needing their own. Recursion covers nested objects,
    ``$defs``, array ``items`` and ``anyOf`` branches, where pydantic puts
    titles too.

    Non-destructive: builds new containers, so a caller's schema dict (and a
    params model's cached ``model_json_schema()``) is never mutated.
    """
    if isinstance(value, dict):
        stripped: dict[str, Any] = {}
        for key, child in value.items():
            if key == "title":
                # The annotation. Property NAMES never reach this branch: a
                # schema map's keys are handled below without key filtering.
                continue
            if key in _INSTANCE_DATA_KEYWORDS:
                stripped[key] = child
            elif key in _SCHEMA_MAP_KEYWORDS and isinstance(child, dict):
                stripped[key] = {name: _strip_titles(sub) for name, sub in child.items()}
            else:
                stripped[key] = _strip_titles(child)
        return stripped
    if isinstance(value, list):
        return [_strip_titles(item) for item in value]
    return value


def apply_intent_schema(
    parameters: Mapping[str, Any] | None,
    *,
    include_intent: bool = True,
) -> dict[str, Any]:
    """Return ``parameters`` with pydantic titles stripped and optionally ``i`` declared.

    Injected at the few places an :class:`AgentTool` is built rather than
    added to each params model: a narration with holes is worse than none —
    the working line would flip register mid-turn — and a per-tool opt-in list
    drifts silently as tools are added.

    ``include_intent=False`` skips injecting ``i`` for headless/SDK sessions
    and internal verifier children that never render a TUI working line, while
    still running :func:`_strip_titles` so schema token savings remain intact.

    ``i`` goes FIRST in ``properties`` because models emit object keys in
    schema order, and a leading intent is what lets
    :func:`scan_streaming_intent` show the claim seconds (for a large
    ``write``, minutes) before the call is executable.

    Optional, never ``required``: under ``extra="forbid"`` a required field
    the model omitted would turn a missing narration into a failed call.

    A schema that already declares ``i`` keeps its own ``i``, so a tool that
    owns that name is not robbed of a real argument (and
    :func:`intent_is_injected` then reports ``False``, which keeps the loop
    from lifting the value away from it).

    Pydantic's generated ``title`` keys are stripped on the way through — see
    :func:`_strip_titles`. This is the right place for it because it is the
    one point EVERY tool schema passes, builtin and MCP alike, so the saving
    cannot develop holes as tools are added.
    """
    schema: dict[str, Any] = _strip_titles(dict(parameters)) if parameters else {}
    if not include_intent:
        return schema
    properties = schema.get("properties")
    if isinstance(properties, dict) and INTENT_FIELD in properties:
        return schema
    existing: Mapping[str, Any] = properties if isinstance(properties, dict) else {}
    schema["properties"] = {INTENT_FIELD: dict(INTENT_PROPERTY), **existing}
    return schema


def strip_injected_intent(parameters: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return ``parameters`` with our injected ``i`` property removed.

    Only strips ``i`` when :func:`intent_is_injected` confirms it is our
    injected narration field — a tool that declares its own ``i`` parameter is
    returned untouched. Non-destructive: builds new containers when stripping
    so shared parent/manager tool schemas are never mutated.
    """
    if not parameters:
        return {}
    if not intent_is_injected(parameters):
        return dict(parameters)
    properties = parameters.get("properties")
    if not isinstance(properties, Mapping):
        return dict(parameters)
    stripped = dict(parameters)
    stripped["properties"] = {
        key: value for key, value in properties.items() if key != INTENT_FIELD
    }
    return stripped


def intent_is_injected(parameters: Mapping[str, Any] | None) -> bool:
    """Whether ``parameters`` carries OUR intent property (vs. its own ``i``).

    Value equality against :data:`INTENT_PROPERTY` rather than a marker key:
    a marker would ride to the provider on every tool declaration, and some
    strict-schema modes reject unknown keywords. The description is long and
    specific enough that a foreign schema matching it by accident is not a
    case worth designing around.
    """
    if not parameters:
        return False
    properties = parameters.get("properties")
    return isinstance(properties, dict) and properties.get(INTENT_FIELD) == INTENT_PROPERTY


def sanitize_intent(value: Any) -> str | None:
    """Coerce a model-supplied intent to a safe single line, or ``None``.

    The type check is explicit because a value read out of a still-streaming
    JSON buffer has not been schema-validated: an object, number or boolean
    can arrive here. ``sanitize_prompt_line`` does the rest — control
    sequences that could repaint the frame are stripped, bidi/zero-width
    format characters are escaped to something visible, every whitespace run
    (newlines included) collapses to one space, and the result is capped.

    Returns ``None``, never ``""``: an empty string is a value the renderer
    would have to special-case, and "no intent" already has a spelling.
    """
    if not isinstance(value, str):
        return None
    from local_operator.ansi import sanitize_prompt_line

    return sanitize_prompt_line(value, limit=INTENT_MAX_CHARS) or None


def sanitize_uncut(value: str) -> str:
    """The intent sanitiser with no length cut; the cap is a later step.

    Public because ``browser`` compares the text it is typing against the
    narration, and has to print that text the way this module printed the
    narration for the comparison to mean anything.
    """
    from local_operator.ansi import sanitize_prompt_line

    return sanitize_prompt_line(value, limit=sys.maxsize)


def wire_intent_uncut(intent: Any, redact: Callable[[str], str] | None) -> str | None:
    """The intent redacted and sanitised but NOT yet cut to length, or ``None``.

    The order is the security property (agent review round 1, m1): redaction
    is an exact-value match, so it cannot recognise half a value. Cutting to
    ``INTENT_MAX_CHARS`` first left the readable head of any secret that
    straddled the cut. So nothing is cut until every pass has seen the whole
    text:

    1. redact the text as the model wrote it -- a secret that itself contains
       a newline or a run of spaces only matches before whitespace collapses;
    2. sanitise without a cut -- control sequences are STRIPPED here, which
       can join two halves of a value the first pass saw apart
       (``sec<ESC>[0mret``), hence
    3. redact again, on the text exactly as it will be read.

    The caller cuts afterwards; a cut marker is harmless, a cut secret is not.

    FAILS CLOSED: a redactor that raises costs the narration (rule 2: a
    malformed intent must cost nothing), never the call and never an
    unscrubbed string.

    Not bounded by an input cap on purpose. A cap ahead of redaction would be
    the same straddle one step earlier, and the cost is paid only by a reader
    that is about to send the text out (see ``ToolNarration``), on a string
    the model itself had to emit.
    """
    if not isinstance(intent, str):
        return None
    try:
        text = intent if redact is None else redact(intent)
        text = sanitize_uncut(text)
        if redact is not None:
            # Re-sanitised because a marker is foreign text: whatever a
            # redactor writes, the line stays one safe line.
            text = sanitize_uncut(redact(text))
    except Exception:  # noqa: BLE001 - narration is optional; never fail the call
        return None
    return text or None


def wire_intent(intent: Any, redact: Callable[[str], str] | None) -> str | None:
    """The intent as it may leave the process, or ``None`` when it may not.

    The transcript's copy of an intent is redacted only while a one-turn
    secret lease is active (``_public_tool_start_event``), which is right for
    an event the session itself owns. This copy goes further: it crosses to
    another process and is painted over a web page, where a recording can
    capture it. So the session's argument-redaction sink runs on it whenever
    one is wired, over the WHOLE text, and only then is it cut to
    ``INTENT_MAX_CHARS`` (see ``wire_intent_uncut`` for why the order matters).
    """
    return sanitize_intent(wire_intent_uncut(intent, redact))


class ToolNarration:
    """One executing call's intent, made safe to leave the process ON DEMAND.

    The loop publishes one of these around every ``tool.execute`` of every
    tool, and exactly one tool reads it. Redacting eagerly put the session's
    whole redaction pass on the event loop for each ``read`` and ``grep``
    (measured in review at 4.4 ms per call with 200 registered values), so the
    work happens at the first read instead and is memoised: ``browser`` may
    build several wire frames for one call.

    Holds the model's text as written, which is why the only ways out are the
    two redacting accessors: nothing can read the unscrubbed string by
    accident.
    """

    __slots__ = ("_source", "_redact", "_resolved", "_uncut")

    def __init__(self, source: Any, redact: Callable[[str], str] | None) -> None:
        self._source = source
        self._redact = redact
        self._resolved = False
        self._uncut: str | None = None

    def uncut(self) -> str | None:
        """Redacted and sanitised, not cut. For COMPARISON only, never to send:
        ``browser`` checks the whole narration for an echo of the text it is
        typing, which a cut copy would hide past the cap."""
        if not self._resolved:
            self._uncut = wire_intent_uncut(self._source, self._redact)
            self._resolved = True
            # The unscrubbed text and the sink are not needed again.
            self._source = None
            self._redact = None
        return self._uncut

    def wire(self) -> str | None:
        """The copy that may be sent: ``uncut()`` cut to ``INTENT_MAX_CHARS``."""
        return sanitize_intent(self.uncut())


#: The intent of the tool call that is EXECUTING in this context, or ``None``.
#:
#: Rule 1 above stands: the intent is never an argument, so a tool cannot read
#: it off its own parameters. One tool nevertheless has a legitimate use for
#: it: ``browser`` forwards it to the desktop app's browser host, which shows
#: the person watching an agent-driven tab what the agent says it is doing
#: (docs/design/ui-browser-tab.md §11.10). A ContextVar rather than a
#: ``ToolContext`` field because the value is per CALL while the tool context
#: is per turn and shared by a parallel batch: each runner task has its own
#: context copy, so two concurrent calls cannot read each other's narration.
#:
#: The loop sets it around ``tool.execute`` and resets it in the same
#: ``finally``. Read it through ``current_wire_intent`` /
#: ``current_wire_intent_uncut``: a reader of this variable is by definition
#: about to send the text somewhere outside the transcript, and those are the
#: accessors that redact it first.
CURRENT_TOOL_INTENT: ContextVar[ToolNarration | None] = ContextVar(
    "lop_current_tool_intent", default=None
)


def current_wire_intent() -> str | None:
    """The executing call's intent, safe to send; ``None`` when there is none."""
    narration = CURRENT_TOOL_INTENT.get()
    return narration.wire() if narration is not None else None


def current_wire_intent_uncut() -> str | None:
    """The same text before the length cut. Compare against it; never send it."""
    narration = CURRENT_TOOL_INTENT.get()
    return narration.uncut() if narration is not None else None


class InputEpoch(NamedTuple):
    """The session's input epoch and when a person began it, as ONE value.

    The two travel as a pair, never as two readings: a person's steer can be
    folded in between any two tool calls, so reading the token and its start
    time separately could pair the NEW ``turn`` with the OLD timestamp (or the
    reverse) and tell the host a person spoke at a moment nobody did. The
    session replaces the whole tuple in one assignment and every reader takes
    it in one read.
    """

    #: Opaque; the only promise is equality. ``""`` = no session to have one.
    token: str = ""
    #: Unix milliseconds (wall clock) of the PERSON's message that began this
    #: epoch: one written to this session, or, for a subagent, the one behind
    #: the parent row that delegated to it (``DelegatedInput``; the parent's
    #: stamp is carried, never re-read as "now"). ``None`` for the epoch a
    #: session is constructed with: no person-authored message has reached
    #: THIS process yet, which is also what a restarted session looks like.
    #: The host must be able to tell that from "a person spoke" (it sends no
    #: ``turn_started_at``), so it is never filled with a guess.
    started_at_ms: int | None = None


class DelegatedInput(NamedTuple):
    """Marks ONE queued row as written by a delegating AGENT, not by a person.

    A parent agent's ``hub`` note / ask / steer and the launch prompt it writes
    for a child all reach the child as ordinary conversation rows, and a typed
    user row is what moves the input epoch. They are not a person speaking, so
    they must never stamp "a person spoke now" on the child: that would let an
    agent acting on its own initiative lift a person's take-over of the tab the
    child drives (agent review round 2, R2-M1).

    What they carry instead is the SENDER's own person stamp at the moment the
    row was built, so "the last person-authored message behind this command"
    flows down a delegation chain: a person tells the parent "I have signed in,
    continue", the parent relays it, and the child's next command carries the
    time of that person's message. A relay with no newer person message behind
    it carries the same stamp again and changes nothing.

    The carrier is a private attribute on the in-memory row
    (``Message._delegated_input`` / ``CustomMessage._delegated_input``), set by
    the harness from the sender's epoch and never serialized. That is the whole
    trust argument: it cannot be written by a model (nothing parses it from
    text or from ``provider_payload``), and it cannot be replayed (a row read
    back from a transcript or a spool has none, and reads as "no stamp").
    """

    #: The sender's ``InputEpoch.started_at_ms`` when the row was built; ``None``
    #: when no person-authored message stands behind the sender either.
    person_at_ms: int | None = None


def delegated_input_from(sender: object) -> DelegatedInput:
    """The delegation mark for a row ``sender`` (a session) writes to a child.

    Reads the sender's CURRENT epoch through its public ``input_epoch``. Fails
    towards "no stamp": a sender without an epoch (a reduced test double, a
    session-less driver), a read that raises, or a value that is not a plain
    non-negative integer all yield ``DelegatedInput(None)``, which marks the
    row as agent-written and advances nothing.
    """
    try:
        epoch = getattr(sender, "input_epoch", None)
        stamp = getattr(epoch, "started_at_ms", None)
    except Exception:  # noqa: BLE001 - an unreadable sender has no person behind it
        return DelegatedInput(None)
    # ``bool`` is an ``int`` subclass; ``True`` is not a time.
    if isinstance(stamp, bool) or not isinstance(stamp, int) or stamp < 0:
        return DelegatedInput(None)
    return DelegatedInput(stamp)


#: The session's INPUT EPOCH as of the executing tool call; an empty
#: ``InputEpoch()`` when the loop is driven without a session (nobody to have
#: spoken).
#:
#: An opaque token the session replaces each time a PERSON-authored message
#: enters the conversation -- a typed send, a typed steer folded into a live
#: run, a person's answer to an ask -- or reaches it down a delegation chain
#: (a parent's hub row or launch prompt carrying a NEWER person stamp than this
#: session holds; see ``DelegatedInput``), and at no other time. A wake, a
#: monitor delivery, a peer message, a job result, an auto-continuation, every
#: harness-injected row and a parent agent writing on its own initiative leave
#: it alone (``Session._note_run_input``). It is deliberately NOT an agent-run
#: id: runs start for many reasons, and only one of them is a person asking
#: for something.
#:
#: ``browser`` sends it as ``params.turn``, with ``params.turn_started_at``
#: (when the person's message began it) beside it. The desktop host uses the
#: pair to answer one question: "has a person spoken to the agent since the
#: tab was taken over?" That is what lifts a person's take-over of a tab
#: without a button press, and why nothing but a person's message may move it.
#: Equality alone cannot answer it: the host only knows the last ``turn`` it
#: happened to SEE, so a take-over pressed after the person's message but
#: before that run's first browser command would be lifted by that command
#: (UI review M2). The start time is what orders the message and the press.
#:
#: The loop reads it from ``LoopConfig.input_epoch`` at the execute site, on
#: every call, because it can change BETWEEN two tool calls of one loop run (a
#: steer is folded in at a tool boundary). It deliberately does not ride an
#: inherited context from the session task: a call dispatched from the eval
#: bridge may be scheduled from another thread's context, and reading the
#: config at the execute site is right on every route.
#:
#: The token's only promise is equality. It is not an identity, carries no
#: authority and must never be treated as one.
CURRENT_INPUT_EPOCH: ContextVar[InputEpoch] = ContextVar(
    "lop_current_input_epoch", default=InputEpoch()
)


def scan_streaming_intent(prefix: str) -> str | None:
    """Best-effort intent from a PARTIAL arguments buffer, or ``None``.

    Called while the model is still dictating, where the alternative is a row
    that says "composing write" for as long as the payload takes. Deliberately
    not a JSON parser: the buffer is by definition incomplete, so there is
    nothing to parse — this recognises one closed leading string and gives up
    on everything else.

    Never raises. A malformed escape sequence is a fragment we do not
    understand, not an error worth propagating into the model stream.
    """
    match = _LEADING_INTENT_RE.match(prefix)
    if match is None:
        return None
    try:
        # Re-use the JSON decoder for unescaping (\n, \uXXXX, \\) rather than
        # hand-rolling it; the group is a complete JSON string body, so this
        # is a parse of ~200 characters, not of the streaming payload.
        value = json.loads(f'"{match.group(1)}"')
    except ValueError:
        return None
    return sanitize_intent(value)


#: What a session is doing between one visible step and the next: a model call
#: is in flight and nothing is on the ledger to show for it — no tool running,
#: no prose streamed yet. The main conversation's working line calls that
#: "thinking" and the subagent rows say the same word, because a reader who
#: learns the vocabulary on one surface must not have to learn it again on the
#: other.
ACTIVITY_THINKING = "thinking"

#: Prose is ACTUALLY streaming: at least one text delta of the current message
#: has arrived and no tool call is running. Same word on both surfaces, same
#: reason. The trigger is the first text delta, never ``message_start``: the
#: loop yields ``message_start`` from a placeholder at the top of every provider
#: call, before the first token, and a turn that only emits tool calls never
#: streams a word of prose after it — a renderer that flips to this word on
#: ``message_start`` claims the model is writing for the whole of every call.
ACTIVITY_RESPONDING = "responding"


def tool_activity(display: str, intent: Any) -> str:
    """What a running tool call is DOING: its intent, or a named fallback.

    The intent is why this field exists — ``auditing merged MRs`` is what the
    model is up to, ``tool: bash`` is only how it is going about it — so the
    mechanism is what gets dropped when the model actually said something.

    ``display`` is the caller's already-presentable tool name, not the wire
    one: the TUI runs it through ``glyphs.display_name`` (an MCP tool's minted
    ``mcp__linear_create_issue`` reads as ``create_issue`` there) while the
    subagent relay, which has no display layer, passes the name as called.
    Keeping that choice with the caller is what lets both of them share this
    one phrase instead of growing a second one.
    """
    return sanitize_intent(intent) or f"running {display}"


def batch_activity(phrases: Sequence[str]) -> str:
    """One call's stated purpose; a plain COUNT once there are several.

    A batch drops the intents rather than concatenating or suffixing them:
    presenting one call's purpose as the whole batch's activity is a claim the
    rows above it immediately contradict, and the count is the one fact this
    phrase has that appears nowhere else in the frame.

    Empty means nothing is running, which this function has no word for — the
    caller's own fallback (``ACTIVITY_THINKING``) is the answer there.
    """
    if len(phrases) == 1:
        return phrases[0]
    return f"running {len(phrases)} tools"


#: Compact character ceiling for synthesized ``wait`` intents so a single-line
#: tool-group header stays legible on phone and desktop widths alike.
_WAIT_INTENT_MAX_CHARS = 72


def _truncate_wait_label(label: str, max_len: int) -> str:
    if len(label) <= max_len:
        return label
    cut = max(1, max_len - 1)
    return f"{label[:cut].rstrip()}…"


def _resolve_wait_job(target: str, jobs: Any, subagent_comms: Any) -> tuple[str, Any]:
    """Best-effort, exception-safe lookup of one ``wait`` target to ``(key, job)``."""
    if jobs is None:
        return target, None
    get_fn = getattr(jobs, "get", None)
    if callable(get_fn):
        try:
            job = get_fn(target)
            if job is not None:
                return str(getattr(job, "id", target) or target), job
        except Exception:  # noqa: BLE001 — intent synthesis is advisory
            pass
    resolve_fn = getattr(subagent_comms, "resolve", None) if subagent_comms is not None else None
    if callable(resolve_fn) and callable(get_fn):
        try:
            resolved_out = resolve_fn(target)
            if isinstance(resolved_out, tuple) and len(resolved_out) == 2:
                resolved, error = resolved_out
                if error is None and isinstance(resolved, Sequence) and len(resolved) == 1:
                    job = get_fn(resolved[0])
                    if job is not None:
                        return str(getattr(job, "id", resolved[0]) or resolved[0]), job
        except Exception:  # noqa: BLE001 — intent synthesis is advisory
            pass
    list_fn = getattr(jobs, "list", None)
    if callable(list_fn):
        try:
            all_jobs = list_fn()
            if isinstance(all_jobs, Sequence):
                matches = [j for j in all_jobs if getattr(j, "label", None) == target]
                if matches:
                    live = [j for j in matches if getattr(j, "status", None) == "running"]
                    chosen = live[0] if live else matches[0]
                    return str(getattr(chosen, "id", target) or target), chosen
        except Exception:  # noqa: BLE001 — intent synthesis is advisory
            pass
    return target, None


def synthesize_wait_intent(
    args: Mapping[str, Any] | None,
    jobs: Any,
    subagent_comms: Any = None,
) -> str | None:
    """Synthesize a concise present-participle intent for ``wait`` when ``i`` is omitted.

    When a model calls ``wait(job_id=...)`` without supplying ``i``, the UI
    otherwise falls back to a generic ``Thinking`` / ``Working`` pulse while
    parked on background jobs or subagents. Resolving the awaited job labels
    here lets every client (Desktop, TUI, Mobile Relay Web, Native) surface
    exact, readable status through the existing ``ToolExecutionStartEvent.intent``
    channel without changing the tool's schema or arguments.
    """
    raw_targets: list[str] = []
    if isinstance(args, Mapping):
        # The start event precedes validation. Use WaitParams' coercer so both
        # sides agree on quoted arrays and opaque numeric-looking ids, without
        # loading builtins on the general tool-intent hot path.
        from local_operator.tools.builtin import _coerce_job_targets

        raw_job_id = _coerce_job_targets(args.get("job_id"))
        if isinstance(raw_job_id, str) and raw_job_id.strip():
            raw_targets.append(raw_job_id.strip())
        elif isinstance(raw_job_id, list) and all(isinstance(item, str) for item in raw_job_id):
            raw_targets.extend(raw_job_id)
    raw_targets = list(dict.fromkeys(raw_targets))
    if not raw_targets:
        return "Waiting for jobs"

    seen_keys: list[str] = []
    seen_key_set: set[str] = set()
    labels: list[str] = []
    seen_labels: set[str] = set()
    for target in raw_targets:
        key, job = _resolve_wait_job(target, jobs, subagent_comms)
        if key in seen_key_set:
            continue
        seen_key_set.add(key)
        seen_keys.append(key)
        if job is not None:
            label = sanitize_intent(getattr(job, "label", None))
            if label:
                label = label.rstrip(".").strip()
                folded = label.lower()
                if label and folded not in seen_labels:
                    seen_labels.add(folded)
                    labels.append(label)

    count = len(seen_keys)
    prefix = "Waiting for "
    if count == 1:
        if labels:
            compact = _truncate_wait_label(labels[0], _WAIT_INTENT_MAX_CHARS - len(prefix))
            return sanitize_intent(f"{prefix}{compact}")
        return "Waiting for background job"
    if count == 2:
        if len(labels) == 2:
            combined = f"{prefix}{labels[0]}, {labels[1]}"
            if len(combined) <= _WAIT_INTENT_MAX_CHARS:
                return sanitize_intent(combined)
            return "Waiting for 2 jobs"
        if labels:
            return "Waiting for 2 jobs"
        return "Waiting for 2 background jobs"
    if labels:
        return f"Waiting for {count} jobs"
    return f"Waiting for {count} background jobs"
