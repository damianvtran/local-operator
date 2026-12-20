"""Prospective, closed-counter evidence for the optional guard_trace_v2 extension.

Never infer a final verdict from per-rule records or an ask from a span: an
allow and a warning can belong to one call, and automatic gates also have
spans. Freeze only instrumented observations on the trace that saw them.
"""

from __future__ import annotations

import hashlib
import secrets
from collections import Counter
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .optional_consent import Witness

# Mirrors internal/guard/{trace_detail,work_safety}.go (1M counts; 24h per kind).
Count = Annotated[int, Field(ge=0, le=1_000_000)]
Generation = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Coverage = Literal["complete", "partial", "unknown"]
RuleSource = Literal[
    "builtin_static", "builtin_review", "org_policy", "project_policy", "custom", "unknown"
]
Reason = Literal[
    "destructive",
    "credential_or_state",
    "system_integrity",
    "policy_denial",
    "sandbox_boundary",
    "other",
    "unknown",
]


class _Closed(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, hide_input_in_errors=True)


class Milestone(_Closed):
    opportunities: Count
    conflicts: Count
    conflict_wait_ms: Annotated[int, Field(ge=0, le=86_400_000)]

    @model_validator(mode="after")
    def balanced(self) -> Self:
        if self.conflicts > self.opportunities or (not self.conflicts and self.conflict_wait_ms):
            raise ValueError("invalid approval interval")
        return self


class Asks(_Closed):
    pr_merge_approval: Count
    deploy_release_approval: Count
    continue_in_scope_confirm: Count
    tool_tier_approval: Count
    destructive_or_hold_gate: Count
    clarification_or_decision: Count
    other: Count


class Approval(_Closed):
    coverage: Coverage
    merge: Milestone
    deploy: Milestone
    continue_in_scope: Milestone
    human_approval_ask_breakdown: Asks

    @model_validator(mode="after")
    def balanced(self) -> Self:
        asks = self.human_approval_ask_breakdown
        if self.coverage == "complete" and (
            self.merge.conflicts > asks.pr_merge_approval
            or self.deploy.conflicts > asks.deploy_release_approval
            or self.continue_in_scope.conflicts > asks.continue_in_scope_confirm
        ):
            raise ValueError("missing conflict asks")
        return self


class Block(_Closed):
    rule_source: RuleSource
    block_reason: Reason
    count: Count


class Refusal(_Closed):
    coverage: Coverage
    guardrail_errors: Count
    guardrail_warns: Count
    final_allows: Count
    final_blocks: Count
    eligible_guardrail_decisions: Count
    guardrail_repeat_blocks: Count
    eligible_friction_repeat_blocks: Count
    guardrail_block_breakdown: tuple[Block, ...] = Field(max_length=6 * 7)

    @field_validator("guardrail_block_breakdown", mode="before")
    @classmethod
    def freeze_cells(cls, cells: Any) -> Any:
        return tuple(cells) if type(cells) is list else cells

    @model_validator(mode="after")
    def balanced(self) -> Self:
        cells = self.guardrail_block_breakdown
        if (
            not self.eligible_friction_repeat_blocks
            <= self.guardrail_repeat_blocks
            <= self.final_blocks
            or len({(b.rule_source, b.block_reason) for b in cells}) != len(cells)
        ):
            raise ValueError("invalid repeat or duplicate block")
        if self.coverage == "complete" and (
            sum(b.count for b in cells) != self.final_blocks
            or self.eligible_friction_repeat_blocks
            > sum(b.count for b in cells if b.block_reason == "policy_denial")
            or self.eligible_guardrail_decisions
            != self.final_allows + self.final_blocks + self.guardrail_errors + self.guardrail_warns
        ):
            raise ValueError("unbalanced final verdicts")
        return self


class SafetySnapshot(_Closed):
    grant_gen: Generation
    processor_grant_gen: Generation | None = None
    approval: Approval | None = None
    refusal: Refusal | None = None

    @model_validator(mode="after")
    def evidence_only(self) -> Self:
        if not (self.approval or self.refusal) or any(
            getattr(self, k) is None for k in self.model_fields_set
        ):
            raise ValueError("missing safety evidence")
        return self

    def wire(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


def validated(value: Any) -> SafetySnapshot | None:
    """Queue and signing boundary: no coercions, nulls, partial repair or extra keys."""
    if type(value) is not dict:
        return None
    try:
        result = SafetySnapshot.model_validate(value)
    except (ValidationError, TypeError, ValueError):
        return None
    return result if result.wire() == value else None


class SafetyCounters:
    """Per-trace accumulator. Never accept a label, command, prompt or rule text."""

    def __init__(self, witness: Witness):
        self.witness = witness
        self._tool_waits = 0
        self._blocks: Counter[tuple[RuleSource, Reason]] = Counter()
        self._warns = self._allows = self._errors = 0
        self._repeats = self._friction = 0
        self._salt = secrets.token_bytes(32)
        self._previous: tuple[bytes, RuleSource, Reason, bool] | None = None
        self._partial = False
        self._approval: Approval | None = None
        self._closed = False

    def tool_wait(self) -> None:
        if not self._closed:
            self._tool_waits += 1

    def approval(self, observation: Approval) -> None:
        """Typed handoff for a trusted producer's full milestone partition, not enrichment."""
        if self._closed or self._approval is not None or type(observation) is not Approval:
            raise ValueError("invalid or duplicate approval snapshot")
        self._approval = Approval.model_validate(observation.model_dump(mode="json"))

    def correlate(self, operation: bytes) -> bytes:
        """Only transient equality within this trace; no stable cross-task identifier."""
        return hashlib.blake2b(operation, key=self._salt).digest()

    def interrupt(self, *, partial: bool = False) -> None:
        self._previous = None
        self._partial |= partial

    def verdict(
        self,
        *,
        error: bool,
        blocked: bool,
        warned: bool,
        source: RuleSource = "unknown",
        reason: Reason = "unknown",
        identity: bytes | None = None,
        discretionary: bool = False,
    ) -> None:
        if self._closed:
            return
        previous, self._previous = self._previous, None
        if error:
            self._errors += 1
        elif blocked:
            self._blocks[source, reason] += 1
            if identity is None:
                self._partial = True
                return
            eligible = discretionary and source == "custom" and reason == "policy_denial"
            self._previous = (identity, source, reason, eligible)
            if previous == self._previous:
                self._repeats += 1
                self._friction += int(eligible)
        elif warned:
            self._warns += 1
        else:
            self._allows += 1

    def freeze(self) -> SafetySnapshot | None:
        if self._closed:
            return None
        self._closed = True
        self._previous, self._salt = None, b""
        fields: dict[str, Any] = {"grant_gen": self.witness.safety}
        if self.witness.processor:
            fields["processor_grant_gen"] = self.witness.processor
        if self._approval is not None:
            fields["approval"] = self._approval
        elif self._tool_waits:
            # There is no milestone denominator in a tool-tier wait.
            missing = Milestone(opportunities=0, conflicts=0, conflict_wait_ms=0)
            fields["approval"] = Approval(
                coverage="unknown",
                merge=missing,
                deploy=missing,
                continue_in_scope=missing,
                human_approval_ask_breakdown=Asks(
                    pr_merge_approval=0,
                    deploy_release_approval=0,
                    continue_in_scope_confirm=0,
                    tool_tier_approval=self._tool_waits,
                    destructive_or_hold_gate=0,
                    clarification_or_decision=0,
                    other=0,
                ),
            )
        blocks = self._blocks.total()
        decisions = self._errors + self._warns + self._allows + blocks
        if decisions:
            fields["refusal"] = Refusal(
                coverage="partial" if self._partial else "complete",
                guardrail_errors=self._errors,
                guardrail_warns=self._warns,
                final_allows=self._allows,
                final_blocks=blocks,
                eligible_guardrail_decisions=decisions,
                guardrail_repeat_blocks=self._repeats,
                eligible_friction_repeat_blocks=self._friction,
                guardrail_block_breakdown=tuple(
                    Block(rule_source=s, block_reason=r, count=n)
                    for (s, r), n in sorted(self._blocks.items())
                ),
            )
        if not ("approval" in fields or "refusal" in fields):
            return None
        return SafetySnapshot(**fields)
