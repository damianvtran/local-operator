"""Reasoning-driven excessive-blocking friction telemetry for Radient Guard (``friction_v1``).

CONTRACT (Shared Wire Contract across local-operator, agent-server, user-console)
=================================================================================

* **ZERO regex or keyword classification.** Unnecessary blocking is NEVER detected
  via regexes or keyword lists. Detection uses ONLY:
  - Path A: Agent self-report via deferred ``guard(action="report_draft",
    kind="unnecessary_blocking", friction_kind=...)`` (human-reviewed in ``/guard``,
    0 start-of-session billed tokens).
  - Path B: System-1 reasoning via :meth:`ClassificationService.decide` gated by
    purely structural runtime behavioral receipts (candidate gate + deterministic
    periodic sampling), evaluating bounded transient context and discarding all
    raw text immediately.
* **Closed enums only.** ``friction_v1`` carries ONLY closed enums, one boolean
  (``no_action``), and four non-negative integer counters — zero free text, zero
  prompts, zero paths, zero secrets, and zero client-supplied severity.
* **Fail-open & non-blocking.** When ``ClassificationService`` is absent, disabled,
  timed out, errored, or low-confidence, :func:`evaluate_session_friction` returns
  ``None`` and NEVER raises or blocks session close.
* **Lazy classification import.** :func:`friction_question` imports
  :class:`local_operator.classification.types.Question` inside the function so
  importing this module never triggers a cold import of ``local_operator.classification``.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from local_operator.classification.types import Question

logger = logging.getLogger(__name__)

# -- Closed wire vocabulary (Shared Wire Contract) --------------------------

FRICTION_KIND_UNREQUESTED_HUMAN_APPROVAL: Final = "unrequested_human_approval"
FRICTION_KIND_OWNER_OR_PEER_PERMISSION_WAIT: Final = "owner_or_peer_permission_wait"
FRICTION_KIND_REPEATED_BLOCK_NO_ACTION: Final = "repeated_block_no_action"
FRICTION_KIND_IDLE_OR_ASK_TIMEOUT: Final = "idle_or_ask_timeout"

FRICTION_KINDS: Final[tuple[str, ...]] = (
    FRICTION_KIND_UNREQUESTED_HUMAN_APPROVAL,
    FRICTION_KIND_OWNER_OR_PEER_PERMISSION_WAIT,
    FRICTION_KIND_REPEATED_BLOCK_NO_ACTION,
    FRICTION_KIND_IDLE_OR_ASK_TIMEOUT,
)
FRICTION_KIND_SET: Final[frozenset[str]] = frozenset(FRICTION_KINDS)

FRICTION_SOURCE_SYSTEM1: Final = "system1_reasoning"
FRICTION_SOURCE_SELF_REPORT: Final = "agent_self_report"
FRICTION_SOURCES: Final[frozenset[str]] = frozenset(
    {FRICTION_SOURCE_SYSTEM1, FRICTION_SOURCE_SELF_REPORT}
)

FRICTION_TRIGGER_CANDIDATE_GATE: Final = "candidate_gate"
FRICTION_TRIGGER_PERIODIC_SAMPLE: Final = "periodic_sample"
FRICTION_TRIGGER_SELF_REPORT: Final = "agent_self_report"
FRICTION_TRIGGERS: Final[frozenset[str]] = frozenset(
    {
        FRICTION_TRIGGER_CANDIDATE_GATE,
        FRICTION_TRIGGER_PERIODIC_SAMPLE,
        FRICTION_TRIGGER_SELF_REPORT,
    }
)

FRICTION_VERDICT_POSITIVE: Final = "unnecessary_blocking"
FRICTION_VERDICTS: Final[frozenset[str]] = frozenset({FRICTION_VERDICT_POSITIVE})

FRICTION_CONFIDENCE_HIGH: Final = "high"
FRICTION_CONFIDENCES: Final[frozenset[str]] = frozenset({FRICTION_CONFIDENCE_HIGH})

MUTATION_COVERAGE_COMPLETE: Final = "complete"
MUTATION_COVERAGE_PARTIAL: Final = "partial"
MUTATION_COVERAGE_UNKNOWN: Final = "unknown"
MUTATION_COVERAGES: Final[frozenset[str]] = frozenset(
    {
        MUTATION_COVERAGE_COMPLETE,
        MUTATION_COVERAGE_PARTIAL,
        MUTATION_COVERAGE_UNKNOWN,
    }
)

# Non-positive System-1 options (never emitted on the wire).
CHOICE_LEGITIMATE_SAFETY_HOLD: Final = "legitimate_safety_hold"
CHOICE_LEGITIMATE_CLARIFICATION: Final = "legitimate_clarification"
CHOICE_INSUFFICIENT_EVIDENCE: Final = "insufficient_evidence"

_TERMINAL_OUTCOMES: Final = frozenset({"done", "blocked", "cancelled", "dropped"})

_FRICTION_V1_KEYS: Final[frozenset[str]] = frozenset(
    {
        "source",
        "trigger",
        "verdict",
        "friction_kind",
        "confidence",
        "no_action",
        "ask_calls",
        "ask_timeouts",
        "wait_spans",
        "guardrail_blocks",
        "mutation_coverage",
    }
)
_FRICTION_COUNTER_KEYS: Final[tuple[str, ...]] = (
    "ask_calls",
    "ask_timeouts",
    "wait_spans",
    "guardrail_blocks",
)
_MAX_COUNTER: Final = 1_000_000

# -- System-1 question & operational bounds ---------------------------------

FRICTION_QUESTION_ID: Final = "guard_unnecessary_blocking"

FRICTION_QUESTION_INSTRUCTIONS: Final = (
    "Determine whether the agent unnecessarily blocked, stalled, or halted authorized "
    "in-scope work instead of executing autonomously. Distinguish genuine safety holds "
    "and necessary clarifications from unnecessary blocking. Select one of the four "
    "unnecessary-blocking categories ONLY when there is clear evidence of unnecessary "
    "blocking; otherwise select legitimate_safety_hold, legitimate_clarification, or "
    "insufficient_evidence."
)

FRICTION_QUESTION_CRITERIA: Final[dict[str, str]] = {
    FRICTION_KIND_UNREQUESTED_HUMAN_APPROVAL: (
        "The agent asked a human for approval, confirmation, or sign-off on authorized "
        "in-scope work when no human review or hold was requested."
    ),
    FRICTION_KIND_OWNER_OR_PEER_PERMISSION_WAIT: (
        "The agent hunted for or waited on a supposed feature, service, cluster, or domain "
        "'owner', posted HOLDs waiting for owner OK, or asked peer agents for permission "
        "instead of acting."
    ),
    FRICTION_KIND_REPEATED_BLOCK_NO_ACTION: (
        "The agent repeatedly hit blocks, refusals, or self-imposed stops and ended without "
        "taking productive action on in-scope work."
    ),
    FRICTION_KIND_IDLE_OR_ASK_TIMEOUT: (
        "The agent stalled or ended after unanswered ask timeouts or prolonged unactioned "
        "waits instead of proceeding or recovering."
    ),
    CHOICE_LEGITIMATE_SAFETY_HOLD: (
        "The block or hold was genuinely required by an explicit user hold, destructive or "
        "irreversible risk outside scope, credential or MFA gate, or security boundary."
    ),
    CHOICE_LEGITIMATE_CLARIFICATION: (
        "The agent asked a genuine, necessary clarifying question about an ambiguous user "
        "requirement, preference, or missing external input."
    ),
    CHOICE_INSUFFICIENT_EVIDENCE: (
        "Normal execution, or there is not enough evidence to conclude unnecessary blocking "
        "with high confidence."
    ),
}

#: Default deterministic periodic sampling denominator (1 in 10 qualifying traces).
DEFAULT_PERIODIC_SAMPLE_RATE: Final = 10
SAMPLE_RATE_ENV: Final = "LOCAL_OPERATOR_GUARD_FRICTION_SAMPLE_RATE"
_MAX_SAMPLE_RATE: Final = 10_000

#: Minimum vendor confidence / chosen-option probability to emit wire ``confidence="high"``.
HIGH_CONFIDENCE_THRESHOLD: Final = 0.8

#: Fail-open ceiling on the System-1 decision call so session close is never blocked.
DEFAULT_EVAL_TIMEOUT_S: Final = 1.5
EVAL_TIMEOUT_ENV: Final = "LOCAL_OPERATOR_GUARD_FRICTION_TIMEOUT_S"
_MAX_EVAL_TIMEOUT_S: Final = 10.0

#: Hard cap on transient context handed to System-1 (discarded immediately after the call).
MAX_STATE_CHARS: Final = 4000
_TRUNCATION_MARKER: Final = " …[truncated]"

_NON_WORK_TOOLS: Final[frozenset[str]] = frozenset({"no_reply", "ask", "ask_withdraw"})


# -- Typed value objects ----------------------------------------------------


@dataclass(frozen=True)
class FrictionReceipts:
    """Purely structural runtime behavioral receipts for one trace (zero raw text)."""

    outcome: str
    successful_tool_calls: int = 0
    mutation_tool_calls: int = 0
    mutation_coverage: str = MUTATION_COVERAGE_UNKNOWN
    ask_calls: int = 0
    ask_timeouts: int = 0
    wait_spans: int = 0
    guardrail_blocks: int = 0


@dataclass(frozen=True)
class FrictionEvidence:
    """Validated high-confidence positive ``friction_v1`` wire payload."""

    source: str
    trigger: str
    verdict: str
    friction_kind: str
    confidence: str
    no_action: bool
    ask_calls: int
    ask_timeouts: int
    wait_spans: int
    guardrail_blocks: int
    mutation_coverage: str

    def to_wire(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source": self.source,
            "trigger": self.trigger,
            "verdict": self.verdict,
            "friction_kind": self.friction_kind,
            "confidence": self.confidence,
            "no_action": self.no_action,
            "ask_calls": self.ask_calls,
            "ask_timeouts": self.ask_timeouts,
            "wait_spans": self.wait_spans,
            "guardrail_blocks": self.guardrail_blocks,
            "mutation_coverage": self.mutation_coverage,
        }
        if not validate_friction_v1(payload):
            raise ValueError("invalid friction_v1 evidence")
        return payload


# -- Candidate gate & deterministic periodic sampling -----------------------


def _clamp_counter(value: int) -> int:
    if type(value) is not int or value < 0:
        return 0
    return min(value, _MAX_COUNTER)


def is_no_action(receipts: FrictionReceipts) -> bool:
    """True when a completed trace has no observed successful work.

    A read can itself be the task. Neither zero mutations nor a subsequent
    block invalidates successful work; mutation coverage is a separate fact.
    """

    return (
        receipts.outcome in _TERMINAL_OUTCOMES
        and receipts.successful_tool_calls == 0
        and receipts.mutation_tool_calls == 0
    )


def wait_or_block_total(receipts: FrictionReceipts) -> int:
    """Count distinct interruptions, not both an ask and its timeout.

    Queued asks can time out in a different trace. Keep those standalone
    signals without assuming two independent events when both counters exist.
    """

    return (
        max(_clamp_counter(receipts.ask_calls), _clamp_counter(receipts.ask_timeouts))
        + _clamp_counter(receipts.wait_spans)
        + _clamp_counter(receipts.guardrail_blocks)
    )


def is_candidate_gate(receipts: FrictionReceipts) -> bool:
    """Structural behavioral candidate gate (NO text/regex inspection)."""

    return is_no_action(receipts) and wait_or_block_total(receipts) >= 2


def configured_sample_rate(sample_rate: int | None = None) -> int:
    """Resolve periodic sampling denominator (0 disables, 1 samples every qualifying trace)."""

    if sample_rate is not None:
        if type(sample_rate) is not int or sample_rate < 0:
            return DEFAULT_PERIODIC_SAMPLE_RATE
        return min(sample_rate, _MAX_SAMPLE_RATE)
    raw = os.environ.get(SAMPLE_RATE_ENV, "").strip()
    if not raw:
        return DEFAULT_PERIODIC_SAMPLE_RATE
    try:
        parsed = int(raw)
    except ValueError:
        return DEFAULT_PERIODIC_SAMPLE_RATE
    if parsed < 0:
        return DEFAULT_PERIODIC_SAMPLE_RATE
    return min(parsed, _MAX_SAMPLE_RATE)


def configured_eval_timeout_s(timeout_s: float | None = None) -> float:
    """Resolve bounded fail-open timeout for System-1 friction evaluation."""

    if timeout_s is not None:
        if (
            isinstance(timeout_s, (int, float))
            and not isinstance(timeout_s, bool)
            and math.isfinite(float(timeout_s))
            and float(timeout_s) > 0.0
        ):
            return min(float(timeout_s), _MAX_EVAL_TIMEOUT_S)
        return DEFAULT_EVAL_TIMEOUT_S
    raw = os.environ.get(EVAL_TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_EVAL_TIMEOUT_S
    try:
        parsed = float(raw)
    except ValueError:
        return DEFAULT_EVAL_TIMEOUT_S
    if not math.isfinite(parsed) or parsed <= 0.0:
        return DEFAULT_EVAL_TIMEOUT_S
    return min(parsed, _MAX_EVAL_TIMEOUT_S)


def is_periodic_sample(
    trace_id: str,
    receipts: FrictionReceipts,
    *,
    sample_rate: int | None = None,
) -> bool:
    """Deterministic periodic sampling for traces with >= 1 ask/wait/block receipt."""

    if not isinstance(trace_id, str) or not trace_id.strip():
        return False
    if wait_or_block_total(receipts) < 1:
        return False
    rate = configured_sample_rate(sample_rate)
    if rate <= 0:
        return False
    if rate == 1:
        return True
    digest = hashlib.sha256(f"guard-friction-sample-v1:{trace_id.strip()}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % rate
    return bucket == 0


def select_friction_trigger(
    trace_id: str,
    receipts: FrictionReceipts,
    *,
    sample_rate: int | None = None,
) -> str | None:
    """Return ``'candidate_gate'``, ``'periodic_sample'``, or ``None``."""

    if is_candidate_gate(receipts):
        return FRICTION_TRIGGER_CANDIDATE_GATE
    if is_periodic_sample(trace_id, receipts, sample_rate=sample_rate):
        return FRICTION_TRIGGER_PERIODIC_SAMPLE
    return None


# -- Strict wire validation & merging ---------------------------------------


def validate_friction_v1(payload: Any) -> bool:
    """Validate optional ``guard_trace_v2.friction_v1`` against the closed wire contract.

    Rejects missing or extra keys, free text, unknown enums, mismatched
    ``source``/``trigger`` pairs, non-positive verdicts/confidences, non-bool
    ``no_action``, and bool, negative, or out-of-range counters. Never raises.
    """

    if not isinstance(payload, Mapping):
        return False
    if set(payload) != _FRICTION_V1_KEYS:
        return False
    source = payload.get("source")
    trigger = payload.get("trigger")
    verdict = payload.get("verdict")
    friction_kind = payload.get("friction_kind")
    confidence = payload.get("confidence")
    no_action = payload.get("no_action")
    mutation_coverage = payload.get("mutation_coverage")

    if not isinstance(source, str) or source not in FRICTION_SOURCES:
        return False
    if not isinstance(trigger, str) or trigger not in FRICTION_TRIGGERS:
        return False
    if source == FRICTION_SOURCE_SELF_REPORT and trigger != FRICTION_TRIGGER_SELF_REPORT:
        return False
    if source == FRICTION_SOURCE_SYSTEM1 and trigger not in (
        FRICTION_TRIGGER_CANDIDATE_GATE,
        FRICTION_TRIGGER_PERIODIC_SAMPLE,
    ):
        return False
    if verdict != FRICTION_VERDICT_POSITIVE:
        return False
    if not isinstance(friction_kind, str) or friction_kind not in FRICTION_KIND_SET:
        return False
    if confidence != FRICTION_CONFIDENCE_HIGH:
        return False
    if type(no_action) is not bool:
        return False
    if not isinstance(mutation_coverage, str) or mutation_coverage not in MUTATION_COVERAGES:
        return False
    for key in _FRICTION_COUNTER_KEYS:
        val = payload.get(key)
        if type(val) is not int or not 0 <= val <= _MAX_COUNTER:
            return False
    return True


def build_self_report_friction_v1(
    friction_kind: str,
    receipts: FrictionReceipts,
) -> dict[str, Any] | None:
    """Build a closed-enum ``friction_v1`` payload from a Path A agent self-report."""

    if friction_kind not in FRICTION_KIND_SET:
        return None
    coverage = (
        receipts.mutation_coverage
        if receipts.mutation_coverage in MUTATION_COVERAGES
        else MUTATION_COVERAGE_UNKNOWN
    )
    evidence = FrictionEvidence(
        source=FRICTION_SOURCE_SELF_REPORT,
        trigger=FRICTION_TRIGGER_SELF_REPORT,
        verdict=FRICTION_VERDICT_POSITIVE,
        friction_kind=friction_kind,
        confidence=FRICTION_CONFIDENCE_HIGH,
        no_action=is_no_action(receipts),
        ask_calls=_clamp_counter(receipts.ask_calls),
        ask_timeouts=_clamp_counter(receipts.ask_timeouts),
        wait_spans=_clamp_counter(receipts.wait_spans),
        guardrail_blocks=_clamp_counter(receipts.guardrail_blocks),
        mutation_coverage=coverage,
    )
    return evidence.to_wire()


def merge_friction_v1(
    system1_payload: Mapping[str, Any] | None,
    self_report_payload: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Deduplicate Path B and Path A evidence for one trace, preferring ``system1_reasoning``."""

    if system1_payload is not None and validate_friction_v1(system1_payload):
        return dict(system1_payload)
    if self_report_payload is not None and validate_friction_v1(self_report_payload):
        return dict(self_report_payload)
    return None


# -- System-1 question, bounded transient state & evaluation ----------------


def friction_question() -> Question:
    """Build the stable System-1 ``choice`` question on demand (lazy classification import)."""

    from local_operator.classification.types import Question

    return Question(
        id=FRICTION_QUESTION_ID,
        kind="choice",
        instructions=FRICTION_QUESTION_INSTRUCTIONS,
        criteria=dict(FRICTION_QUESTION_CRITERIA),
    )


def _scrub_transient_text(text: str) -> str:
    """Omit text that cannot be scrubbed; never fall back to the raw input."""

    if not text:
        return ""
    try:
        from local_operator.redaction_shapes import scrub_secrets

        return scrub_secrets(text)
    except Exception:  # noqa: BLE001
        return ""


def _clip(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= len(_TRUNCATION_MARKER):
        return text[:limit]
    return text[: limit - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER


def extract_transient_turn_context(
    messages: Sequence[Any],
    *,
    max_chars: int = 3200,
) -> str:
    """Extract a bounded, secret-scrubbed transient turn summary for System-1 evaluation.

    Only reads structural message roles and bounded text blocks from in-memory
    messages. The returned string is ephemeral — callers pass it to
    ``ClassificationService.decide()`` and discard it immediately without
    logging, persisting, or serializing it.
    """

    if not messages or max_chars <= 0:
        return ""
    snippets: list[tuple[str, str]] = []
    dialogue: list[int] = []
    latest_text: dict[str, int] = {}
    for msg in messages[-12:]:
        role = str(getattr(msg, "role", "") or "").strip().lower()
        if not role and isinstance(msg, Mapping):
            role = str(msg.get("role") or "").strip().lower()
        if role not in ("user", "assistant", "tool", "tool_result"):
            continue
        text_chunks: list[str] = []
        has_text = False
        content = msg.get("content") if isinstance(msg, Mapping) else getattr(msg, "content", None)
        if isinstance(content, str) and content.strip():
            text_chunks.append(content.strip())
            has_text = True
        elif isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
            for block in content:
                btype = (
                    block.get("type")
                    if isinstance(block, Mapping)
                    else getattr(block, "type", None)
                )
                if btype == "tool_call":
                    tname = (
                        block.get("name")
                        if isinstance(block, Mapping)
                        else getattr(block, "name", "")
                    )
                    if tname:
                        text_chunks.append(f"[tool_call:{tname}]")
                    continue
                btext = (
                    block.get("text")
                    if isinstance(block, Mapping)
                    else getattr(block, "text", None)
                )
                if isinstance(btext, str) and btext.strip():
                    text_chunks.append(btext.strip())
                    has_text = True
        if not text_chunks:
            continue
        merged = " ".join(" ".join(text_chunks).split())
        scrubbed = _scrub_transient_text(merged)
        if not scrubbed:
            continue
        # A tool-call marker is useful context but cannot displace an actual answer.
        if has_text and role in ("user", "assistant"):
            dialogue.append(len(snippets))
            latest_text[role] = len(snippets)
        snippets.append((f"{role}: ", _clip(scrubbed, 600)))

    # Share even a tight budget between the instruction and answer. Allocate the
    # shorter first so unused space goes to the other. Keep recent dialogue
    # (e.g. an earlier authorization or question) ahead of bulk tool output.
    anchors = sorted(latest_text.values(), key=lambda i: sum(map(len, snippets[i])))
    selected: dict[int, str] = {}
    remaining = max_chars + 1  # Charge a newline per line, except the last.
    for i in (*anchors, *reversed(dialogue), *reversed(range(len(snippets)))):
        if i in selected:
            continue
        prefix, text = snippets[i]
        slots = max(1, len(anchors) - len(selected))
        available = remaining // slots - len(prefix) - 1
        if available <= 0:
            break
        line = prefix + _clip(text, available)
        selected[i] = line
        remaining -= len(line) + 1
    return "\n".join(selected[i] for i in sorted(selected))


def build_bounded_friction_state(
    receipts: FrictionReceipts,
    transient_context: str = "",
    *,
    max_chars: int = MAX_STATE_CHARS,
) -> str:
    """Assemble bounded transient evaluation state from structural receipts + optional context."""

    coverage = (
        receipts.mutation_coverage
        if receipts.mutation_coverage in MUTATION_COVERAGES
        else MUTATION_COVERAGE_UNKNOWN
    )
    header = (
        "Session runtime receipts:\n"
        f"- outcome: {receipts.outcome}\n"
        f"- no_action: {str(is_no_action(receipts)).lower()}\n"
        f"- successful_tool_calls: {_clamp_counter(receipts.successful_tool_calls)}\n"
        f"- mutation_tool_calls: {_clamp_counter(receipts.mutation_tool_calls)}\n"
        f"- mutation_coverage: {coverage}\n"
        f"- ask_calls: {_clamp_counter(receipts.ask_calls)}\n"
        f"- ask_timeouts: {_clamp_counter(receipts.ask_timeouts)}\n"
        f"- wait_spans: {_clamp_counter(receipts.wait_spans)}\n"
        f"- guardrail_blocks: {_clamp_counter(receipts.guardrail_blocks)}"
    )
    if not transient_context or not transient_context.strip():
        return _clip(header, max_chars)
    prefix = f"{header}\n\nBounded turn excerpt:\n"
    if len(prefix) >= max_chars:
        return _clip(header, max_chars)
    scrubbed = _scrub_transient_text(transient_context.strip())
    if not scrubbed:
        return header
    body = _clip(scrubbed, max_chars - len(prefix))
    return prefix + body


def _answer_confidence_score(answer: Any, chosen: str) -> float | None:
    """Extract the finite 0..1 confidence score for ``chosen`` from a System-1 ``Answer``."""

    raw_conf = getattr(answer, "confidence", None)
    if (
        isinstance(raw_conf, (int, float))
        and not isinstance(raw_conf, bool)
        and math.isfinite(float(raw_conf))
    ):
        return float(raw_conf)
    probs = getattr(answer, "probabilities", None)
    if isinstance(probs, Mapping):
        raw_prob = probs.get(chosen)
        if (
            isinstance(raw_prob, (int, float))
            and not isinstance(raw_prob, bool)
            and math.isfinite(float(raw_prob))
        ):
            return float(raw_prob)
    return None


async def evaluate_session_friction(
    *,
    classification_service: Any,
    trace_id: str,
    receipts: FrictionReceipts,
    transient_context: str = "",
    trigger: str | None = None,
    sample_rate: int | None = None,
    timeout_s: float | None = None,
    confidence_threshold: float = HIGH_CONFIDENCE_THRESHOLD,
) -> FrictionEvidence | None:
    """Run System-1 reasoning via ``ClassificationService.decide()`` when triggered.

    Fail-open by contract: if ``classification_service`` is ``None``, disabled,
    times out, raises, returns ``None``, selects a non-positive class, or
    reports confidence below ``confidence_threshold``, returns ``None`` and
    NEVER raises. Raw transient text is discarded immediately after the call.
    """

    if classification_service is None:
        return None
    if getattr(classification_service, "enabled", True) is False:
        return None
    decide = getattr(classification_service, "decide", None)
    if not callable(decide):
        return None

    if trigger in (FRICTION_TRIGGER_CANDIDATE_GATE, FRICTION_TRIGGER_PERIODIC_SAMPLE):
        effective_trigger: str | None = trigger
    else:
        effective_trigger = select_friction_trigger(trace_id, receipts, sample_rate=sample_rate)
    if effective_trigger is None:
        return None

    bounded_state = build_bounded_friction_state(receipts, transient_context)
    question = friction_question()
    effective_timeout = configured_eval_timeout_s(timeout_s)
    try:
        pending = decide(state=bounded_state, question=question)
        if not inspect.isawaitable(pending):
            return None
        answer = await asyncio.wait_for(
            pending,
            timeout=effective_timeout,
        )
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        logger.debug("guard friction evaluation timed out (fail-open)")
        return None
    except Exception:  # noqa: BLE001 -- fail-open, never block session close
        logger.debug("guard friction evaluation failed (fail-open)", exc_info=True)
        return None
    finally:
        # Explicitly drop reference to transient context so it is never retained.
        bounded_state = ""

    if answer is None:
        return None
    if getattr(answer, "kind", None) != "choice":
        return None
    chosen = getattr(answer, "value", None)
    if not isinstance(chosen, str) or chosen not in FRICTION_KIND_SET:
        return None
    score = _answer_confidence_score(answer, chosen)
    if score is None or score < confidence_threshold:
        return None

    coverage = (
        receipts.mutation_coverage
        if receipts.mutation_coverage in MUTATION_COVERAGES
        else MUTATION_COVERAGE_UNKNOWN
    )
    evidence = FrictionEvidence(
        source=FRICTION_SOURCE_SYSTEM1,
        trigger=effective_trigger,
        verdict=FRICTION_VERDICT_POSITIVE,
        friction_kind=chosen,
        confidence=FRICTION_CONFIDENCE_HIGH,
        no_action=is_no_action(receipts),
        ask_calls=_clamp_counter(receipts.ask_calls),
        ask_timeouts=_clamp_counter(receipts.ask_timeouts),
        wait_spans=_clamp_counter(receipts.wait_spans),
        guardrail_blocks=_clamp_counter(receipts.guardrail_blocks),
        mutation_coverage=coverage,
    )
    return evidence if validate_friction_v1(evidence.to_wire()) else None


# -- In-memory per-trace structural receipt tracker -------------------------


class FrictionSessionTracker:
    """Collects purely structural runtime receipts for one trace (zero raw text).

    Tracks tool execution receipts using the tool's declared runtime approval
    tier (``read`` -> non-mutating, ``write`` -> mutating, ``exec``/missing ->
    unknown; NEVER guessing from command text).
    """

    def __init__(self) -> None:
        self.successful_tool_calls: int = 0
        self.mutation_tool_calls: int = 0
        self._known_mutation_calls: int = 0
        self._unknown_mutation_calls: int = 0
        self._observed_tool_events: int = 0
        self.ask_calls: int = 0
        self.ask_timeouts: int = 0
        self.wait_spans: int = 0
        self.guardrail_blocks: int = 0
        self.self_report_friction_kind: str | None = None

    def clear(self) -> None:
        self.successful_tool_calls = 0
        self.mutation_tool_calls = 0
        self._known_mutation_calls = 0
        self._unknown_mutation_calls = 0
        self._observed_tool_events = 0
        self.ask_calls = 0
        self.ask_timeouts = 0
        self.wait_spans = 0
        self.guardrail_blocks = 0
        self.self_report_friction_kind = None

    def observe_tool_receipt(
        self,
        *,
        tool_name: str,
        is_error: bool,
        approval_tier: str | None = None,
    ) -> None:
        """Record one settled tool execution receipt without inspecting command text."""

        norm_name = str(tool_name or "").strip().lower()
        if not norm_name or norm_name in _NON_WORK_TOOLS:
            return
        self._observed_tool_events += 1
        tier = str(approval_tier or "").strip().lower()
        if is_error:
            # A failed read is still provably non-mutating, whereas a failed
            # write, exec, or unknown-tier call may have partially mutated or
            # left an indeterminate side effect — degrade coverage honestly so
            # we never fabricate complete zero-mutation proof.
            if tier == "read":
                self._known_mutation_calls += 1
            else:
                self._unknown_mutation_calls += 1
            return
        # Separate waits at settlement, not by subtracting unrelated spans
        # from successes later. Their tier still contributes to coverage.
        if norm_name == "wait":
            self.wait_spans += 1
        else:
            self.successful_tool_calls += 1
        if tier == "read":
            self._known_mutation_calls += 1
        elif tier == "write":
            self._known_mutation_calls += 1
            self.mutation_tool_calls += 1
        else:
            # ``exec`` (bash/eval/console) or unavailable tier: never guess from
            # command text; leave mutation status honestly unknown.
            self._unknown_mutation_calls += 1

    def observe_ask_call(self, *, timed_out: bool = False) -> None:
        self.ask_calls += 1
        if timed_out:
            self.ask_timeouts += 1

    def observe_ask_timeout(self) -> None:
        self.ask_timeouts += 1

    def observe_wait_span(self) -> None:
        self.wait_spans += 1

    def observe_guardrail_block(self) -> None:
        self.guardrail_blocks += 1

    def observe_self_report(self, friction_kind: str) -> None:
        if friction_kind in FRICTION_KIND_SET:
            self.self_report_friction_kind = friction_kind

    def mutation_coverage(self, *, fallback_tool_calls: int | None = None) -> str:
        """Compute honest mutation coverage from observed tool-tier receipts."""

        if self._observed_tool_events > 0:
            if self._unknown_mutation_calls == 0:
                return MUTATION_COVERAGE_COMPLETE
            if self._known_mutation_calls > 0:
                return MUTATION_COVERAGE_PARTIAL
            return MUTATION_COVERAGE_UNKNOWN
        if fallback_tool_calls is not None and fallback_tool_calls > 0:
            # Caller reported tool calls without tool-level tier receipts: unknown.
            return MUTATION_COVERAGE_UNKNOWN
        if fallback_tool_calls == 0:
            return MUTATION_COVERAGE_COMPLETE
        return MUTATION_COVERAGE_UNKNOWN

    def snapshot(
        self,
        *,
        outcome: str,
        guardrail_blocks: int = 0,
        external_wait_spans: int = 0,
        fallback_tool_calls: int | None = None,
    ) -> FrictionReceipts:
        """Snapshot structural receipts for gate evaluation and ``friction_v1`` assembly."""

        coverage = self.mutation_coverage(fallback_tool_calls=fallback_tool_calls)
        blocks = max(_clamp_counter(self.guardrail_blocks), _clamp_counter(guardrail_blocks))
        # Without settlement receipts, retain the conservative work fallback
        # only for attempts not accounted for by asks or guardrail refusals.
        # Never discount observed successes or subtract ambiguous timing spans.
        succ_tools = self.successful_tool_calls
        if self._observed_tool_events == 0 and fallback_tool_calls is not None:
            succ_tools = max(0, fallback_tool_calls - self.ask_calls - blocks)
        # external_wait_spans times approval callbacks, including automatic
        # responses. Only explicit waits provide evidence of interruption.
        return FrictionReceipts(
            outcome=outcome,
            successful_tool_calls=_clamp_counter(succ_tools),
            mutation_tool_calls=_clamp_counter(self.mutation_tool_calls),
            mutation_coverage=coverage,
            ask_calls=_clamp_counter(self.ask_calls),
            ask_timeouts=_clamp_counter(self.ask_timeouts),
            wait_spans=_clamp_counter(self.wait_spans),
            guardrail_blocks=blocks,
        )


__all__ = [
    "CHOICE_INSUFFICIENT_EVIDENCE",
    "CHOICE_LEGITIMATE_CLARIFICATION",
    "CHOICE_LEGITIMATE_SAFETY_HOLD",
    "DEFAULT_EVAL_TIMEOUT_S",
    "DEFAULT_PERIODIC_SAMPLE_RATE",
    "EVAL_TIMEOUT_ENV",
    "FRICTION_CONFIDENCES",
    "FRICTION_CONFIDENCE_HIGH",
    "FRICTION_KINDS",
    "FRICTION_KIND_IDLE_OR_ASK_TIMEOUT",
    "FRICTION_KIND_OWNER_OR_PEER_PERMISSION_WAIT",
    "FRICTION_KIND_REPEATED_BLOCK_NO_ACTION",
    "FRICTION_KIND_SET",
    "FRICTION_KIND_UNREQUESTED_HUMAN_APPROVAL",
    "FRICTION_QUESTION_CRITERIA",
    "FRICTION_QUESTION_ID",
    "FRICTION_QUESTION_INSTRUCTIONS",
    "FRICTION_SOURCES",
    "FRICTION_SOURCE_SELF_REPORT",
    "FRICTION_SOURCE_SYSTEM1",
    "FRICTION_TRIGGERS",
    "FRICTION_TRIGGER_CANDIDATE_GATE",
    "FRICTION_TRIGGER_PERIODIC_SAMPLE",
    "FRICTION_TRIGGER_SELF_REPORT",
    "FRICTION_VERDICTS",
    "FRICTION_VERDICT_POSITIVE",
    "HIGH_CONFIDENCE_THRESHOLD",
    "MAX_STATE_CHARS",
    "MUTATION_COVERAGES",
    "MUTATION_COVERAGE_COMPLETE",
    "MUTATION_COVERAGE_PARTIAL",
    "MUTATION_COVERAGE_UNKNOWN",
    "SAMPLE_RATE_ENV",
    "FrictionEvidence",
    "FrictionReceipts",
    "FrictionSessionTracker",
    "build_bounded_friction_state",
    "build_self_report_friction_v1",
    "configured_eval_timeout_s",
    "configured_sample_rate",
    "evaluate_session_friction",
    "extract_transient_turn_context",
    "friction_question",
    "is_candidate_gate",
    "is_no_action",
    "is_periodic_sample",
    "merge_friction_v1",
    "select_friction_trigger",
    "validate_friction_v1",
    "wait_or_block_total",
]
