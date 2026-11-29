"""Purpose-bound review facts for Team Integrations activation (Stage A).

This is a comparison contract, not an authority producer or a write path. Stage A
has neither a qualified-submit endpoint nor a host producer. A later producer
must use the existing signed Desktop main-process authority, after an exact
native presentation and decision. Do not construct its opaque fact from plain
ask metadata, a request, a renderer assertion, or the shared launcher stamp.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import Literal, TypeGuard

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

ACTIVATION_PURPOSE = "team-integration-activation"
ACTIVATION_VERSION = 3  # v2 never bound a purpose-specific native decision
ACTIVATION_OP = "enable_hook"
INTEGRATION_CONSENT = "team_integration"
INTEGRATION_QUESTION_ID = "team_integration"

_observations = logging.getLogger(__name__)


def note_stage_a_refusal() -> None:
    """One countable local event; request, scope and proof are not inputs."""
    try:
        core_version = version("local-operator")
    except PackageNotFoundError:
        core_version = "unknown"
    if not re.fullmatch(r"[A-Za-z0-9.+!-]+", core_version):
        core_version = "unknown"
    _observations.info(
        "activation_observation core_version=%s stage=A outcome=unavailable", core_version
    )


def is_activation_consent(consent: object) -> bool:
    """Classify host-filed records, never question copy, labels, or answer surface."""
    return (
        isinstance(consent, Mapping)
        and consent.get("op") == INTEGRATION_CONSENT
        and (
            consent.get("integration_op") == ACTIVATION_OP
            or consent.get("purpose") == ACTIVATION_PURPOSE
        )
    )


class _ReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ReviewIdentity(_ReviewModel):
    id: str
    name: str

    @field_validator("name")
    @classmethod
    def _presentable(cls, name: str) -> str:
        if not name.strip() or not name.isprintable():
            raise ValueError("unreviewable display name")
        return name


class ActivationReview(_ReviewModel):
    """The complete public half. No commitment, credentials, or arbitrary fields."""

    purpose: Literal["team-integration-activation"]
    version: Literal[3]
    organization: ReviewIdentity
    app: ReviewIdentity
    hook: ReviewIdentity
    app_revision: int = Field(ge=1)
    hook_revision: int = Field(ge=0)
    source: Literal["datadog", "grafana", "alertmanager", "incidentio", "generic"]
    destinations: tuple[ReviewIdentity, ...] = Field(min_length=1)
    fallback: ReviewIdentity | None  # explicit null means unmatched alerts are dropped
    effect: Literal["turn_on_only"]
    locale: str = Field(pattern=r"^[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*$")

    @field_validator("organization", "app", "hook", "destinations", "fallback")
    @classmethod
    def _canonical_ids(
        cls, value: ReviewIdentity | tuple[ReviewIdentity, ...] | None, info: ValidationInfo
    ):
        patterns = {
            "organization": r"[A-Za-z0-9_-]{1,64}",
            "app": r"iap_[0-9a-f]{32}",
            "hook": r"ihk_[0-9a-f]{32}",
            "destinations": r"bcv_[0-9a-f]{32}",
            "fallback": r"bcv_[0-9a-f]{32}",
        }
        rows = value if isinstance(value, tuple) else () if value is None else (value,)
        if any(re.fullmatch(patterns[info.field_name or ""], row.id) is None for row in rows):
            raise ValueError("invalid review identifier")
        return value

    def canonical_bytes(self) -> bytes:
        # Consumers hash these exact bytes rather than relying on another JSON
        # implementation's ordering or Unicode escaping. Only Core serializes.
        return json.dumps(
            self.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class PreparedActivation:
    """Private Core/server half; never serialize it to a review consumer."""

    session_id: str
    ask_id: str
    tenant_id: str
    app_id: str
    hook_id: str
    app_revision: int
    hook_revision: int
    review_digest: str = field(repr=False)
    expires_at_ms: int
    commitment: str = field(repr=False)
    action: Literal["patch_hook"] = "patch_hook"
    status: Literal["on"] = "on"


@dataclass(frozen=True, slots=True)
class ActivationDecision:
    """An exact binding, not independently sufficient as proof of a gesture."""

    purpose: str
    version: int
    session_id: str
    ask_id: str
    review_digest: str = field(repr=False)
    decision: Literal["approve", "decline"]
    decision_id: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class VerifiedNativeActivationDecision:
    """Opaque across the request boundary; private producer is not shipped in Stage A."""

    binding: ActivationDecision


@dataclass(frozen=True, slots=True)
class DurableActivationAnswer:
    """The final durable answer, excluding any answer revised or reconstructed."""

    binding: ActivationDecision
    status: str
    answered_at_ms: int
    expires_at_ms: int
    revised: bool = False
    spent: bool = False


@dataclass(frozen=True, slots=True)
class CurrentTurnActivationDecision:
    """Host-carried turn fact, not the ordinary set of answered ask IDs."""

    binding: ActivationDecision


def _is_binding(value: object) -> TypeGuard[ActivationDecision]:
    return (
        type(value) is ActivationDecision
        and value.purpose == ACTIVATION_PURPOSE
        and type(value.version) is int
        and value.version == ACTIVATION_VERSION
        and value.decision == "approve"
        and isinstance(value.decision_id, str)
        and bool(value.decision_id)
    )


def has_exact_activation_approval(
    review: ActivationReview,
    prepared: PreparedActivation,
    *,
    verified: VerifiedNativeActivationDecision | None,
    durable: DurableActivationAnswer | None,
    current_turn: CurrentTurnActivationDecision | None,
    now_ms: int,
) -> bool:
    """Join separately obtained Core facts; never read or spend an ask here.

    A generic answered-id, an ordinary attestation, or a durable answer by
    itself cannot substitute for the signed presenter's exact decision. No
    caller can infer write permission from this result in Stage A.
    """
    if (
        type(review) is not ActivationReview
        or type(prepared) is not PreparedActivation
        or type(verified) is not VerifiedNativeActivationDecision
        or type(durable) is not DurableActivationAnswer
        or type(current_turn) is not CurrentTurnActivationDecision
        or not _is_binding(verified.binding)
        or not _is_binding(durable.binding)
        or not _is_binding(current_turn.binding)
        or verified.binding != durable.binding
        or durable.binding != current_turn.binding
        or durable.status != "answered"
        or durable.revised is not False
        or durable.spent is not False
        or any(
            type(value) is not int
            for value in (
                now_ms,
                durable.answered_at_ms,
                durable.expires_at_ms,
                prepared.expires_at_ms,
            )
        )
        or not 0
        < durable.answered_at_ms
        <= now_ms
        < durable.expires_at_ms
        <= prepared.expires_at_ms
        or prepared.action != "patch_hook"
        or prepared.status != "on"
        or not isinstance(prepared.commitment, str)
        or not prepared.commitment
        or type(prepared.app_revision) is not int
        or type(prepared.hook_revision) is not int
    ):
        return False
    return (
        bool(prepared.session_id and prepared.ask_id)
        and (verified.binding.session_id, verified.binding.ask_id, verified.binding.review_digest)
        == (prepared.session_id, prepared.ask_id, prepared.review_digest)
        and prepared.review_digest == review.digest()
        and (
            prepared.tenant_id,
            prepared.app_id,
            prepared.hook_id,
            prepared.app_revision,
            prepared.hook_revision,
        )
        == (
            review.organization.id,
            review.app.id,
            review.hook.id,
            review.app_revision,
            review.hook_revision,
        )
    )
