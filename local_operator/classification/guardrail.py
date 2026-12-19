"""System 1 guardrail reviewer backed by :class:`ClassificationService` (Jev 1.16)."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from local_operator.classification.types import DecisionRequest, Question
from local_operator.decision_models import canonical_model_id
from local_operator.guardrails.review import (
    LazyGuardrailReviewer,
    System1ReviewRequest,
    System1ReviewResult,
    build_question_specs,
    reason_for_block,
    render_system1_state,
)

if TYPE_CHECKING:
    from local_operator.classification.service import ClassificationService

logger = logging.getLogger(__name__)


class ClassificationGuardrailReviewer:
    """Implements :class:`~local_operator.guardrails.review.System1Reviewer` via
    :meth:`ClassificationService.decide_batch` on the ``"guardrail"`` lane."""

    def __init__(self, service: ClassificationService) -> None:
        self._service = service

    async def review(
        self, request: System1ReviewRequest, *, timeout_s: float
    ) -> System1ReviewResult | None:
        """Ask System 1 for a structured allow/block verdict, or ``None`` on fallback."""
        started = time.monotonic()
        state = render_system1_state(request)
        questions = tuple(
            Question(id=qid, kind=kind, instructions=instructions, criteria=criteria)
            for qid, kind, instructions, criteria in build_question_specs(request)
        )
        decision_req = DecisionRequest(
            state=state,
            questions=questions,
            radient_suggestions=False,
        )
        response = await self._service.decide_batch(
            decision_req,
            timeout_s=timeout_s,
            lane="guardrail",
        )
        if response is None:
            return None

        verdict_ans = response.answers.get("verdict")
        if verdict_ans is None or verdict_ans.value not in ("allow", "block"):
            logger.debug(
                "classification: guardrail review got unusable verdict %r from %s",
                verdict_ans,
                response.vendor,
            )
            return None

        category_ans = response.answers.get("risk_category")
        category = (
            str(category_ans.value)
            if category_ans is not None and isinstance(category_ans.value, str)
            else ""
        )
        allowed = verdict_ans.value == "allow"
        reason = "" if allowed else reason_for_block(request.kind, category)
        model = canonical_model_id(response.model or response.cost_model)
        latency = response.latency_s if response.latency_s > 0 else (time.monotonic() - started)
        return System1ReviewResult(
            allowed=allowed,
            reason=reason,
            category=category,
            vendor=response.vendor,
            model=model,
            latency_s=latency,
            confidence=verdict_ans.confidence,
            no_verdict=False,
        )


__all__ = [
    "ClassificationGuardrailReviewer",
    "LazyGuardrailReviewer",
]
