"""The ``guard`` agent tool: Radient Guard status, report drafts, and Q1-Q4 insights.

Guard RFC v0.9 §5.2.4 / §9.2' / §5.6 + Q1-Q4 Observability & Diagnostics.

GATE (rung 3, createIf; AGENTS.md "tool-surface footprint ladder"). Built only
where :func:`guard.surface.guard_available` holds: the account is on Radient Team
(the cached, zero-network membership record) AND an org has turned Guard on for
this member. Everyone else -- signed out, a non-Team account, a Team org that
never turned Guard on -- gets ``None``: no schema, no description, zero
``/v1/guard/*`` calls, no file. DEFERRED (``tools/deferral.py``): even where it
exists, the schema costs only the inventory phrase until ``read tool://guard`` or
a first call.

WHAT THE MODEL CAN DO, AND WHAT IT CANNOT.

* Member actions (ALL Guard members):
  - ``status`` -- the passive indicator per org ("sharing", "waiting for your
    choice", "paused"), from local facts only.
  - ``report_draft`` -- DRAFT a one-shot report of a closed ``kind``
    (``credential_exposure``, ``excessive_guardrail``, ``other``) plus optional
    closed-enum ``detection_category`` / ``rule_source``. No free-text field
    exists, so a secret cannot ride a report even by mistake. The person sends
    or discards it in ``/guard``; the tool never sends a draft.
  - ``report_false_positive`` -- the separate, purpose-bound agent write.
    Accepts only the local selector of a real block, never an approval or payload.
  - ``my_insights`` -- read ONLY the caller's own models, harnesses, cache hit
    rate, latency, client version, team/skill freshness, guardrail health, and
    personal advisories (``GET /v1/guard/me/insights``).
  - ``update_advisory`` -- triage a personal advisory (``scope="me"``) to
    ``acknowledged``, ``addressed``, ``dismissed`` (with optional ``snooze_days``
    1-90), or ``active`` (reopen), with an optional short note (never secrets).
    Org owners/admins may also pass ``scope="org"`` or ``scope="member"`` with
    ``account_id``. Uses write approval tier.
  - ``advisory_history`` -- read-only audit of persisted advisory states
    (including historical/former advisories and expired snoozes) plus the
    append-only chronological transition trail. Any Guard member may pass
    ``scope="me"`` (``GET /v1/guard/me/advisories/history``); org owners/admins
    may pass ``scope="org"``, ``scope="member"`` (with optional ``account_id``),
    or omit ``scope`` (``GET /v1/guard/insights/advisories/history``). Uses read
    approval tier.
  - ``diagnose_asks`` / ``diagnose_queue`` -- local-only reads of host ask
    history and guidance / heavy-lease events. Unavailable in confined sessions.
* Admin actions (ONLY in the schema of an owner/admin of a Team org, and
  re-checked at call time):
  - ``open_insights`` -- mint a short-lived Console handoff link.
  - ``security_events`` -- Q1: credential exposures, guardrail blocks, guardrail
    posture, attributed live-``admin_share`` members, and advisories.
  - ``usage_adoption`` -- Q2: model, harness, effort, and team adoption stats.
  - ``diagnostics`` -- Q3: per-member harness version, stale teams/skills,
    guardrail posture, cache hit, errors, and advisories.
  - ``traces`` -- normalized work-session traces and latency breakdowns.

There is NO consent verb: consent, work-team selection, pause/resume, and report
sending are always person-only choices in ``/guard`` or ``/guard work``.

OUTPUT is model-facing and therefore English by design (AGENTS.md i18n
exceptions); person-facing strings live in the ``tui.guard`` catalogue.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
import math
import re
import unicodedata
from collections.abc import Mapping
from functools import partial
from itertools import chain, zip_longest
from pathlib import Path
from typing import Any, Literal, NamedTuple

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from local_operator.clients.radient import is_valid_guard_cursor
from local_operator.harness.types import AbortSignal, AgentTool, ToolContext, ToolResult

logger = logging.getLogger(__name__)

TOOL_NAME = "guard"

ADMIN_ACTIONS = (
    "open_insights",
    "security_events",
    "usage_adoption",
    "diagnostics",
    "traces",
    "notification_rules",
)

_ADMIN_ONLY_FIELDS = (
    "model",
    "provider",
    "harness",
    "effort",
    "team",
    "event_type",
    "severity",
    "guardrail_id",
    "account_id",
    "outcome",
    "cursor",
)

_DAY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_PROVIDER_HARNESS_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
_MODEL_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,95}$")
_TEAM_RE = re.compile(r"^[a-zA-Z0-9 _.-]{1,64}$")
_EVENT_TYPE_RE = re.compile(r"^[a-z0-9_.-]{1,64}$")
_GUARDRAIL_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,95}$")
_ACCOUNT_ID_RE = re.compile(r"^[a-zA-Z0-9_.:-]{1,128}$")
_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

# Matches agent-server ``guardTraceMaxLimit = 50`` and user-console ``MAX_TRACES_LIMIT = 50``;
# higher limits fail with HTTP 400 ``guard_invalid_request``.
_MAX_TRACES_LIMIT = 50
# The server pages ``/insights/traces`` by the ``limit`` it receives and returns a
# ``next_cursor`` past every row of that page. The native tool renders the whole
# page into TOOL_OUTPUT_LIMIT_CHARS (8192 bytes), so asking for more rows than a
# page can render would let the display cap silently drop rows that the cursor
# then skips. Six is the largest page whose ASCII worst-case rendered rows
# (max-length label/filter fields, four cache-break entries, split costs, a
# 512-char cursor footer and the page-size note) still fit the output cap whole
# (~800 B headroom); wider multibyte pages stay lossless through the smaller-page
# recovery hint in ``_format_traces``. The trade-off of the worst-case guarantee
# is page count (a 30-row window takes five pages instead of one), never data.
# See ``test_traces_page_limit_renders_whole_worst_case_page``.
_TRACES_PAGE_LIMIT = 6
# Stands in for a server ``next_cursor`` outside the signed cursor grammar, so a
# paged read still reports more rows without echoing an unparseable value (S-1).
_UNUSABLE_CURSOR = "<unusable-cursor>"

_SAFE_BILLING_MODES = frozenset({"billed", "subscription", "mixed", "local", "unknown"})
_TIER_TAGS = {
    "CRITICAL": "CRITICAL",
    "HIGH": "HIGH",
    "MEDIUM": "MED",
    "MED": "MED",
    "LOW": "LOW",
}
_SECRET_DETAIL_KEYS = frozenset(
    # The optional high-comparison proof belongs to the server/Console only.
    {"webhook_url", "secret", "signing_secret", "token", "api_key", "password", "cost_high_ref"}
)
_NOTIFICATION_RULE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,63}$")
_NOTIFICATION_RULE_SEVERITIES = frozenset({"critical", "high", "medium", "low"})
_NOTIFICATION_RULE_EVENT_TYPES = frozenset(
    {
        "credential_exposure",
        "guardrail_block",
        "guardrail_ask",
        "guardrail_error",
        "excessive_guardrail",
        "excessive_blocking_friction",
        "other_report",
    }
)
_NOTIFICATION_RULE_CHANNELS = frozenset({"in_app", "email"})
_NOTIFICATION_RULE_RECIPIENT_SCOPES = frozenset(
    {"owners_and_admins", "owners_only", "all_members", "specific_users"}
)
_ADVISORY_DIMENSION_KINDS = frozenset(
    {
        "error_types",
        "retry_types",
        "models",
        "mcp_servers",
        "stale_items",
        "guardrails",
        "versions",
        "latency",
        "spans",
        "cache_breaks",
        "harnesses",
        "detection_categories",
        "approval_kinds",
        "human_approval_asks",
    }
)
_ADVISORY_SEVERITIES = frozenset({"CRITICAL", "HIGH", "MEDIUM", "LOW", "WARNING", "INFO"})
_ADVISORY_STATUSES = frozenset({"active", "acknowledged", "addressed", "dismissed"})
_ADVISORY_RESURFACE_REASONS = frozenset(
    {"new_credential_exposure", "new_evidence", "snooze_expired"}
)
_ADVISORY_SOURCES = frozenset({"console", "lop", "mcp"})
_ISO_TS_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?(?:Z|[+-][0-9]{2}:[0-9]{2}))?$"
)
# Secret-shape markers complementing ``local_operator.redaction_shapes.scrub_secrets``
# for outbound ``update_advisory`` notes (S-1): Radient keys (``rad_...``) and
# single-line PEM headers (``-----BEGIN ...``) without false-positiving on English
# words like ``radient`` or ``upgrade``.
_RADIENT_SECRET_RE = re.compile(r"(?<![A-Za-z0-9_])rad_[A-Za-z0-9_-]{8,}", re.ASCII)
_PEM_HEADER_RE = re.compile(r"-----BEGIN\s+", re.ASCII | re.IGNORECASE)

_MAX_ADVISORY_NOTE_LEN = 280
_MAX_ADVISORY_NOTE_BYTES = 1024
# Mirrors agent-server ValidSafeSingleLineText / ValidNotificationRuleName (S-7):
# reject Unicode BiDi override/isolate marks and BOM/zero-width spoofing runes.
_FORBIDDEN_TEXT_CODEPOINTS: frozenset[int] = frozenset(
    {0x061C, 0x200E, 0x200F, 0xFEFF} | set(range(0x202A, 0x202F)) | set(range(0x2066, 0x206A))
)

# Closed 33-code advisory catalog mirrored from agent-server internal/guard/advisory_state.go:
# 19 org-scope codes (6 Q1 security + 13 Q3 org diagnostics) + 14 member-scope codes.
ORG_ADVISORY_CODES: tuple[str, ...] = (
    # Q1 Security (6)
    "credential_exposure_detected",
    "guardrails_disabled_during_events",
    "guardrails_critical_override_enabled",
    "outdated_harness_security_rules",
    "high_guardrail_block_friction",
    "guardrail_evaluation_errors",
    # Q3 Org Diagnostics (13)
    "org_credential_exposures",
    "org_guardrails_weakened",
    "org_unhealthy_mcp_servers",
    "org_high_error_rate",
    "org_outdated_harnesses",
    "org_stale_teams_or_skills",
    "org_low_cache_hit_rate",
    "org_cache_breaking_detected",
    "org_high_p95_latency",
    "org_api_spend_spike",
    "org_subscription_usage_surge",
    "org_excessive_human_approval_asks",
    "org_unnecessary_agent_blocking",
)
MEMBER_ADVISORY_CODES: tuple[str, ...] = (
    "guardrails_disabled",
    "credential_exposure_reported",
    "guardrails_critical_override",
    "unhealthy_mcp_servers",
    "high_error_or_retry_rate",
    "outdated_harness_version",
    "stale_teams_or_skills",
    "low_cache_hit_rate",
    "cache_breaking_detected",
    "high_p95_latency",
    "api_spend_spike",
    "subscription_usage_surge",
    "excessive_human_approval_asks",
    "unnecessary_agent_blocking",
)
_ORG_ADVISORY_CODE_SET: frozenset[str] = frozenset(ORG_ADVISORY_CODES)
_MEMBER_ADVISORY_CODE_SET: frozenset[str] = frozenset(MEMBER_ADVISORY_CODES)
_COST_ADVISORY_CODES = (
    "api_spend_spike",
    "org_api_spend_spike",
    "subscription_usage_surge",
    "org_subscription_usage_surge",
)

AdvisoryCodeLiteral = Literal[
    "credential_exposure_detected",
    "guardrails_disabled_during_events",
    "guardrails_critical_override_enabled",
    "outdated_harness_security_rules",
    "high_guardrail_block_friction",
    "guardrail_evaluation_errors",
    "org_credential_exposures",
    "org_guardrails_weakened",
    "org_unhealthy_mcp_servers",
    "org_high_error_rate",
    "org_outdated_harnesses",
    "org_stale_teams_or_skills",
    "org_low_cache_hit_rate",
    "org_cache_breaking_detected",
    "org_high_p95_latency",
    "org_api_spend_spike",
    "org_subscription_usage_surge",
    "org_excessive_human_approval_asks",
    "org_unnecessary_agent_blocking",
    "guardrails_disabled",
    "credential_exposure_reported",
    "guardrails_critical_override",
    "unhealthy_mcp_servers",
    "high_error_or_retry_rate",
    "outdated_harness_version",
    "stale_teams_or_skills",
    "low_cache_hit_rate",
    "cache_breaking_detected",
    "high_p95_latency",
    "api_spend_spike",
    "subscription_usage_surge",
    "excessive_human_approval_asks",
    "unnecessary_agent_blocking",
]
AdvisoryStatusLiteral = Literal["active", "acknowledged", "addressed", "dismissed"]
AdvisoryScopeLiteral = Literal["me", "org", "member"]


def _has_forbidden_note_char(text: str) -> bool:
    """True if ``text`` has any Unicode ``C*`` (control/format/tag/BiDi/BOM) or ``Zl``/``Zp``."""

    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] == "C" or cat in ("Zl", "Zp") or ord(ch) in _FORBIDDEN_TEXT_CODEPOINTS:
            return True
    return False


def _note_contains_secret_shape(text: str) -> bool:
    """True if ``text`` carries a credential/token/DSN/PEM shape that must never leave the host."""

    if not text:
        return False
    if _RADIENT_SECRET_RE.search(text) is not None or _PEM_HEADER_RE.search(text) is not None:
        return True
    from local_operator.redaction_shapes import scrub_secrets

    return scrub_secrets(text) != text


DetectionCategoryLiteral = Literal[
    "api_key",
    "oauth_token",
    "private_key",
    "password",
    "cloud_credential",
    "database_url",
    "webhook_secret",
    "jwt_or_session",
    "env_secret",
    "other",
]

RuleSourceLiteral = Literal[
    "builtin_dangerous_delete",
    "builtin_policy_write",
    "builtin_credential",
    "user_rule",
    "org_rule",
    "model_self_report",
    "unknown",
]

FrictionKindLiteral = Literal[
    "unrequested_human_approval",
    "owner_or_peer_permission_wait",
    "repeated_block_no_action",
    "idle_or_ask_timeout",
]

EffortLiteral = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
SeverityLiteral = Literal["critical", "high", "medium", "low"]
OutcomeLiteral = Literal["done", "cancelled", "dropped", "blocked"]
WorkflowClassLiteral = Literal[
    "general", "coder", "reviewer", "architect", "manager", "designer", "scout", "other"
]


class GuardParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "status",
        "report_draft",
        "report_false_positive",
        "my_insights",
        "update_advisory",
        "advisory_history",
        "diagnose_asks",
        "diagnose_queue",
        "open_insights",
        "security_events",
        "usage_adoption",
        "diagnostics",
        "traces",
        "notification_rules",
    ] = Field(
        description=(
            "status | report_false_positive | report_draft (manual send in /guard) | "
            "my_insights | "
            "update_advisory | advisory_history | diagnose_asks | diagnose_queue (local only) | "
            "open_insights | security_events | usage_adoption | diagnostics | traces | "
            "notification_rules"
        )
    )
    block: str | None = Field(
        default=None, description="report_false_positive only: exact local block selector."
    )
    kind: (
        Literal["credential_exposure", "excessive_guardrail", "unnecessary_blocking", "other"]
        | None
    ) = Field(
        default=None, description="report_draft: what you observed. No secret or detail is sent."
    )
    detection_category: DetectionCategoryLiteral | None = Field(
        default=None,
        description="report_draft: optional closed-enum credential category (never secret text).",
    )
    rule_source: RuleSourceLiteral | None = Field(
        default=None,
        description="report_draft: optional closed-enum guardrail rule source.",
    )
    friction_kind: FrictionKindLiteral | None = Field(
        default=None,
        description=(
            "report_draft: required closed-enum reason when kind='unnecessary_blocking' "
            "(forbidden for other kinds)."
        ),
    )
    tenant: str | None = Field(
        default=None, description="Org tenant id; omit when there is one Guard org."
    )
    from_day: str | None = Field(
        default=None, description="Inclusive start UTC day (YYYY-MM-DD) for insight queries."
    )
    to_day: str | None = Field(
        default=None, description="Inclusive end UTC day (YYYY-MM-DD) for insight queries."
    )
    workflow_class: WorkflowClassLiteral | None = Field(
        default=None,
        description="Filter (my_insights, usage_adoption, traces): workflow class.",
    )
    advisory_code: AdvisoryCodeLiteral | None = Field(
        default=None,
        description=(
            "update_advisory / advisory_history: closed advisory code from "
            "security_events, diagnostics, or my_insights."
        ),
    )
    status: AdvisoryStatusLiteral | None = Field(
        default=None,
        description=(
            "update_advisory / advisory_history: triage status — acknowledged, "
            "addressed, dismissed, or active (reopen)."
        ),
    )
    scope: AdvisoryScopeLiteral | None = Field(
        default=None,
        description=(
            "update_advisory / advisory_history: target scope — me (your own "
            "advisories), or (admins only) org or member (filter by account_id)."
        ),
    )
    note: str | None = Field(
        default=None,
        max_length=_MAX_ADVISORY_NOTE_LEN,
        description=(
            "update_advisory: optional single-line triage note (max 280 chars; no newlines, "
            "control, or BiDi chars). NEVER include secrets, API keys, tokens, or credentials."
        ),
    )
    snooze_days: int | None = Field(
        default=None,
        ge=1,
        le=90,
        description=(
            "update_advisory: optional snooze duration in days (1-90). "
            "Valid ONLY when status='dismissed'."
        ),
    )
    model: str | None = Field(default=None, description="Admin filter: model id slug.")
    provider: str | None = Field(default=None, description="Admin filter: provider slug.")
    harness: str | None = Field(
        default=None,
        description=(
            "Admin filter (security_events, usage_adoption, diagnostics, traces): "
            "harness slug (e.g. local-operator, claude-code)."
        ),
    )
    effort: EffortLiteral | None = Field(
        default=None, description="Admin filter: reasoning effort."
    )
    team: str | None = Field(default=None, description="Admin filter: team label.")
    event_type: str | None = Field(
        default=None, description="Admin filter (security_events): event type slug."
    )
    severity: SeverityLiteral | None = Field(
        default=None, description="Admin filter (security_events): severity."
    )
    guardrail_id: str | None = Field(
        default=None, description="Admin filter (security_events): guardrail rule id."
    )
    account_id: str | None = Field(default=None, description="Admin filter: member account id.")
    # Omission means all traces. An explicit null must not silently widen the query.
    outcome: OutcomeLiteral | SkipJsonSchema[None] = Field(
        default_factory=lambda: None, description="Admin filter (traces only): terminal outcome."
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description=(
            "Maximum rows to return (advisory_history & security_events: 1-200, traces: 1-50). "
            f"Traces pages are served {_TRACES_PAGE_LIMIT} rows at a time so every row fits "
            "the output limit; follow cursor= to read the rest without skipping."
        ),
    )
    cursor: str | None = Field(
        default=None,
        description=(
            "traces / diagnostics: opaque next_cursor from a previous page to continue "
            "reading older rows."
        ),
    )
    days: int | None = Field(
        default=None,
        ge=1,
        le=90,
        description="diagnose_asks: days of local ask history to inspect (1-90, default 14).",
    )
    repo_path: str | None = Field(
        default=None,
        max_length=512,
        description=(
            "diagnose_asks: optional local directory to focus the local scan (never uploaded)."
        ),
    )

    @field_validator("from_day", "to_day")
    @classmethod
    def _check_day(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not _DAY_RE.fullmatch(trimmed):
            raise ValueError("must be YYYY-MM-DD")
        _dt.date.fromisoformat(trimmed)
        return trimmed

    @field_validator("provider", "harness")
    @classmethod
    def _check_slug(cls, value: str | None) -> str | None:
        if value is None:
            return None
        norm = value.strip().lower()
        if not _PROVIDER_HARNESS_RE.fullmatch(norm):
            raise ValueError("must be a lowercase slug (max 32 chars)")
        return norm

    @field_validator("model")
    @classmethod
    def _check_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not _MODEL_RE.fullmatch(trimmed):
            raise ValueError("must be a valid model id slug (max 96 chars)")
        return trimmed

    @field_validator("team")
    @classmethod
    def _check_team(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not _TEAM_RE.fullmatch(trimmed):
            raise ValueError("must be a bounded team label (max 64 chars)")
        return trimmed

    @field_validator("event_type")
    @classmethod
    def _check_event_type(cls, value: str | None) -> str | None:
        if value is None:
            return None
        norm = value.strip().lower()
        if not _EVENT_TYPE_RE.fullmatch(norm):
            raise ValueError("must be a valid event_type slug")
        return norm

    @field_validator("guardrail_id")
    @classmethod
    def _check_guardrail_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not _GUARDRAIL_ID_RE.fullmatch(trimmed):
            raise ValueError("must be a valid guardrail id slug (max 96 chars)")
        return trimmed

    @field_validator("account_id")
    @classmethod
    def _check_account_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not _ACCOUNT_ID_RE.fullmatch(trimmed):
            raise ValueError("must be a valid account id")
        return trimmed

    @field_validator("note")
    @classmethod
    def _check_note(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _has_forbidden_note_char(value):
            raise ValueError(
                "note must be single-line text without control or BiDi formatting characters"
            )
        trimmed = value.strip()
        if len(trimmed) > _MAX_ADVISORY_NOTE_LEN:
            raise ValueError(f"note must be at most {_MAX_ADVISORY_NOTE_LEN} characters")
        if len(trimmed.encode("utf-8")) > _MAX_ADVISORY_NOTE_BYTES:
            raise ValueError(f"note must be at most {_MAX_ADVISORY_NOTE_BYTES} UTF-8 bytes")
        if _note_contains_secret_shape(trimmed):
            # Never echo the rejected note value back into validation error text (S-1).
            raise ValueError(
                "note must not contain secrets, credentials, API keys, tokens, or private keys"
            )
        return trimmed

    @field_validator("snooze_days", mode="before")
    @classmethod
    def _check_snooze_days_not_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("snooze_days must be an integer between 1 and 90")
        return value

    @field_validator("limit", mode="before")
    @classmethod
    def _check_limit_not_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("limit must be an integer between 1 and 200")
        return value

    @field_validator("days", mode="before")
    @classmethod
    def _check_days_not_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("days must be an integer between 1 and 90")
        return value

    @field_validator("cursor")
    @classmethod
    def _check_cursor(cls, value: str | None) -> str | None:
        # The server issues a signed opaque cursor; only that exact grammar is
        # accepted (no trimming: whitespace is not part of the alphabet), so a
        # model-supplied value can never smuggle anything onto the wire (S-1).
        if value is None:
            return None
        if not is_valid_guard_cursor(value):
            raise ValueError("cursor must be the opaque next_cursor from a previous page")
        return value

    @field_validator("repo_path")
    @classmethod
    def _check_repo_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _has_forbidden_note_char(value):
            raise ValueError(
                "repo_path must be a single-line path without control or BiDi characters"
            )
        trimmed = value.strip()
        if not trimmed:
            return None
        return trimmed

    def resolved_advisory_scope(self) -> AdvisoryScopeLiteral:
        """Resolve effective scope for ``update_advisory`` when omitted by caller."""

        if self.scope is not None:
            return self.scope
        if self.advisory_code in _ORG_ADVISORY_CODE_SET:
            return "org"
        if self.account_id is not None:
            return "member"
        return "me"

    @model_validator(mode="after")
    def _check_day_order(self) -> GuardParams:
        if self.from_day and self.to_day and self.from_day > self.to_day:
            raise ValueError("from_day must be on or before to_day")
        return self

    @model_validator(mode="after")
    def _check_action_filters(self) -> GuardParams:
        if self.action == "diagnose_queue" and self.model_fields_set != {"action"}:
            raise ValueError("diagnose_queue takes no other arguments")
        if self.action == "report_false_positive":
            if self.model_fields_set != {"action", "block"} or not self.block:
                raise ValueError("report_false_positive takes only block")
        elif "block" in self.model_fields_set:
            raise ValueError("block is only valid for report_false_positive")
        # Enforce agent-server's closed per-endpoint query contract locally so callers
        # receive an actionable validation error instead of an opaque HTTP 400.
        if self.action != "diagnose_asks" and (self.days is not None or self.repo_path is not None):
            raise ValueError("days and repo_path are only valid for action='diagnose_asks'")
        if self.action != "report_draft" and self.friction_kind is not None:
            raise ValueError("friction_kind is only valid for action='report_draft'")
        if self.action == "report_draft":
            if self.kind == "unnecessary_blocking":
                if self.friction_kind is None:
                    raise ValueError(
                        "report_draft with kind='unnecessary_blocking' requires friction_kind"
                    )
                if self.detection_category is not None or self.rule_source is not None:
                    raise ValueError(
                        "detection_category and rule_source are not allowed when "
                        "kind='unnecessary_blocking'"
                    )
            elif self.friction_kind is not None:
                raise ValueError("friction_kind is only valid when kind='unnecessary_blocking'")
        if "outcome" in self.model_fields_set and (self.action != "traces" or self.outcome is None):
            raise ValueError("outcome requires a terminal state and action='traces'")
        if self.cursor is not None and self.action not in ("traces", "diagnostics"):
            raise ValueError("cursor is only valid for action='traces' or 'diagnostics'")
        if self.action == "traces" and self.limit is not None and self.limit > _MAX_TRACES_LIMIT:
            raise ValueError(f"limit for traces must be between 1 and {_MAX_TRACES_LIMIT}")
        if self.action == "advisory_history":
            if self.note is not None or self.snooze_days is not None:
                raise ValueError("note and snooze_days are only valid for action='update_advisory'")
            if self.scope == "me":
                if (
                    self.advisory_code is not None
                    and self.advisory_code not in _MEMBER_ADVISORY_CODE_SET
                ):
                    raise ValueError("scope='me' requires a member-level advisory_code")
                if self.account_id is not None:
                    raise ValueError("account_id is not allowed when scope='me'")
            elif self.scope == "org":
                if (
                    self.advisory_code is not None
                    and self.advisory_code not in _ORG_ADVISORY_CODE_SET
                ):
                    raise ValueError("scope='org' requires an org-level advisory_code")
                if self.account_id is not None:
                    raise ValueError("account_id is not allowed when scope='org'")
            elif self.scope == "member":
                if (
                    self.advisory_code is not None
                    and self.advisory_code not in _MEMBER_ADVISORY_CODE_SET
                ):
                    raise ValueError("scope='member' requires a member-level advisory_code")
            else:  # scope omitted (all org + member states for admins)
                if (
                    self.account_id is not None
                    and self.advisory_code is not None
                    and self.advisory_code in _ORG_ADVISORY_CODE_SET
                ):
                    raise ValueError(
                        "account_id cannot be combined with an org-level advisory_code"
                    )
            return self
        if self.action != "update_advisory":
            if any(
                val is not None
                for val in (
                    self.advisory_code,
                    self.status,
                    self.scope,
                    self.note,
                    self.snooze_days,
                )
            ):
                raise ValueError(
                    "advisory_code, status, and scope are only valid for "
                    "action='update_advisory' or action='advisory_history'; "
                    "note and snooze_days are only valid for action='update_advisory'"
                )
            return self
        if self.advisory_code is None:
            raise ValueError("update_advisory requires advisory_code")
        if self.status is None:
            raise ValueError("update_advisory requires status")
        if self.snooze_days is not None and self.status != "dismissed":
            raise ValueError("snooze_days is only valid when status is 'dismissed'")
        eff_scope = self.resolved_advisory_scope()
        if eff_scope == "org":
            if self.advisory_code not in _ORG_ADVISORY_CODE_SET:
                raise ValueError("scope='org' requires an org-level advisory_code")
            if self.account_id is not None:
                raise ValueError("account_id is only allowed when scope='member'")
        elif eff_scope == "member":
            if self.advisory_code not in _MEMBER_ADVISORY_CODE_SET:
                raise ValueError("scope='member' requires a member-level advisory_code")
            if self.account_id is None:
                raise ValueError("scope='member' requires account_id")
        else:  # "me"
            if self.advisory_code not in _MEMBER_ADVISORY_CODE_SET:
                raise ValueError("scope='me' requires a member-level advisory_code")
            if self.account_id is not None:
                raise ValueError("account_id is only allowed when scope='member'")
        return self


#: Recommends self-reporting (operator ask 2): every clause changes behaviour.
#: "Never put the value anywhere" matters because the natural next step after
#: spotting a leaked key is quoting it; the report needs only the closed enums.
_DESCRIPTION = (
    "Radient Guard for this member's Team org. For a verified mistaken final block, "
    "use report_false_positive with only block (the local selector), when requested or "
    "independently verified. This reports as an agent without incident confirmation. "
    "Never draft the same incident, even on refusal or unknown delivery. No retries "
    "of blocked work, rule changes or enrollment. For credential exposure in your work "
    "or other guardrail friction, draft a report with report_draft: closed kind (and "
    "optional bounded detection_category/rule_source) only, never the value or any "
    "file path. When you observe unnecessary blocking (unrequested human approval, "
    "waiting for an owner or peer permission, repeated blocks with no action, or ask "
    "timeouts), draft with report_draft(kind='unnecessary_blocking', friction_kind=...). "
    "A person sends or discards the draft in /guard. status shows whether "
    "this computer shares Guard stats. my_insights returns your own models, harnesses, "
    "cache hit rate, latency, harness version, teams/skills freshness, guardrail health, "
    "and personal advisories. update_advisory triages your own personal advisories "
    "(scope='me') to acknowledged, addressed, dismissed (optional snooze_days 1-90), "
    "or active (reopen) with an optional short note (never secrets or credentials). "
    "advisory_history audits persisted states (including historical ones) and "
    "chronological triage transitions (pass scope='me' for your own history). "
    "Local only (zero network): diagnose_asks correlates asks.jsonl pauses with "
    "repo/team/agent/skill guidance; diagnose_queue summarizes heavy-lease timeouts "
    "(no arguments). "
    "See guide://guard."
)

#: Added only for an owner/admin: exposes org-wide Q1-Q4 read-only insight queries,
#: Console handoff links, and org/member advisory triage & history scopes. Hidden
#: from regular members' tool schemas.
_ADMIN_CLAUSE = (
    " Admin actions (org owners/admins): security_events (Q1 credential leaks, guardrail "
    "issues, advisories), usage_adoption (Q2 models, harnesses, team adoption), "
    "diagnostics (Q3 member harness health, stale teams/skills, guardrail posture, "
    "advisories), traces (work-session latency & usage traces), notification_rules "
    "(configured security alert broadcast rules), open_insights "
    "(mint a short-lived Console handoff link), and update_advisory / advisory_history "
    "with scope='org' or scope='member' (plus optional account_id, or omitted scope on "
    "advisory_history for all org and member states)."
)

#: Cap on an org-supplied name in model-facing text (security round 1, S-3).
_NAME_CAP = 80
_TEXT_CAP = 240
_MAX_DISPLAY_ROWS = 25
_MAX_ADVISORY_HISTORY_ROWS = 50
_MAX_DETAIL_ITEMS = 100
_MAX_USAGE_DAYS = 180  # agent-server query.MaxDays, inclusive of both endpoints.


def _safe_text(value: Any, *, cap: int = _TEXT_CAP) -> str:
    """Flatten arbitrary server/org text to one safe bounded line with no control/BiDi chars."""

    raw = "" if value is None else str(value)
    flat = "".join(
        " " if unicodedata.category(ch)[0] == "C" or ord(ch) in _FORBIDDEN_TEXT_CODEPOINTS else ch
        for ch in raw
    )
    flat = " ".join(flat.split())
    if len(flat) > cap:
        return flat[: cap - 1] + "…"
    return flat


def _org_label(name: str) -> str:
    """An org-SUPPLIED name, made inert for model context (security round 1, S-3)."""

    flat = _safe_text(name, cap=_NAME_CAP)
    return f"org-supplied name {json.dumps(flat, ensure_ascii=False)}"


def _tenant_label(tenant: str) -> str:
    """A tenant id, server-issued but still org-adjacent: quoted and capped too."""

    flat = "".join(ch for ch in str(tenant or "") if unicodedata.category(ch)[0] != "C")
    return json.dumps(flat[:128], ensure_ascii=False)


def _config_dir() -> Path | None:
    try:
        from local_operator.paths import config_dir

        return Path(config_dir())
    except Exception:  # noqa: BLE001 - no config root, no tool
        return None


def _narrow_schema_enum(prop: Any, allowed: list[str]) -> None:
    if not isinstance(prop, dict):
        return
    if isinstance(prop.get("enum"), list):
        prop["enum"] = list(allowed)
    any_of = prop.get("anyOf")
    if isinstance(any_of, list):
        for branch in any_of:
            if isinstance(branch, dict) and isinstance(branch.get("enum"), list):
                branch["enum"] = list(allowed)


def _schema(admin: bool) -> dict[str, Any]:
    schema = GuardParams.model_json_schema()
    props = schema.get("properties")
    if not admin and isinstance(props, dict):
        action = props.get("action") or {}
        if isinstance(action.get("enum"), list):
            action["enum"] = [a for a in action["enum"] if a not in ADMIN_ACTIONS]
        action["description"] = (
            "status | report_false_positive | report_draft (manual send in /guard) | "
            "my_insights | "
            "update_advisory | advisory_history | diagnose_asks | diagnose_queue (local only)"
        )
        scope_prop = props.get("scope")
        if isinstance(scope_prop, dict):
            _narrow_schema_enum(scope_prop, ["me"])
            scope_prop["description"] = (
                "update_advisory / advisory_history: target scope "
                "(me — your own personal advisories)."
            )
        code_prop = props.get("advisory_code")
        if isinstance(code_prop, dict):
            _narrow_schema_enum(code_prop, list(MEMBER_ADVISORY_CODES))
            code_prop["description"] = (
                "update_advisory / advisory_history: closed personal advisory code "
                "from my_insights."
            )
        limit_prop = props.get("limit")
        if isinstance(limit_prop, dict):
            limit_prop["description"] = (
                "advisory_history: maximum audit history entries to return (1-200)."
            )
        for field_name in _ADMIN_ONLY_FIELDS:
            props.pop(field_name, None)
    return schema


# Positive allowlist of read-only / local-draft-only Guard actions (S-4): any
# mutating, missing, or future unrecognized action fails closed to ``"write"``.
_READ_ONLY_ACTIONS: frozenset[str] = frozenset(
    {
        "status",
        "report_draft",
        "my_insights",
        "advisory_history",
        "diagnose_asks",
        "diagnose_queue",
        "open_insights",
        "security_events",
        "usage_adoption",
        "diagnostics",
        "traces",
        "notification_rules",
    }
)


def _guard_call_approval_tier(args: dict[str, Any]) -> Literal["read", "write", "exec"]:
    if not isinstance(args, Mapping):
        return "write"
    action = args.get("action")
    return "read" if (isinstance(action, str) and action in _READ_ONLY_ACTIONS) else "write"


def _gate() -> tuple[bool, bool]:
    """``(guard available, owner/admin on a Team org)`` for this machine. Never raises."""

    from local_operator.guard import surface

    root = _config_dir()
    if not surface.guard_available(root):
        return False, False
    return True, bool(surface.guard_insights_tenants(root))


def build_guard_tool(context: ToolContext) -> AgentTool | None:
    """createIf: Guard is on for this member (Team + an org-raised prompt)."""

    del context  # the gate is the machine's membership record, not session state
    available, admin = _gate()
    if not available:
        return None
    return AgentTool(
        name=TOOL_NAME,
        label="Guard",
        description=_DESCRIPTION + (_ADMIN_CLAUSE if admin else ""),
        parameters=_schema(admin),
        approval_tier="read",
        call_approval_tier=_guard_call_approval_tier,
        concurrency="exclusive",
        interruptible=False,
        execute=execute_guard,
    )


def _pick_tenant(requested: str | None, candidates: list[tuple[str, str]]) -> tuple[str, str] | str:
    """The (tenant, name) to act on, or a refusal sentence."""

    if requested:
        for tenant, name in candidates:
            if tenant == requested:
                return tenant, name
        return f"tenant {_tenant_label(requested)} is not one of this member's Guard orgs."
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return "no Team org has turned on Radient Guard for this member."
    names = ", ".join(
        f"{_tenant_label(tenant)} ({_org_label(name)})" for tenant, name in candidates
    )
    return f"several Guard orgs; pass tenant= one of: {names}."


def _utc_today() -> _dt.date:
    return _dt.datetime.now(_dt.UTC).date()


def _matches_cost_window(read: GuardParams, hint: GuardParams) -> bool:
    """Mirror the server's inclusive day selection, not just containment in it."""

    if not hint.from_day or not hint.to_day:
        return False
    today = _utc_today()
    selected_end = _dt.date.fromisoformat(read.to_day) if read.to_day else today
    start = _dt.date.fromisoformat(hint.from_day)
    end = _dt.date.fromisoformat(hint.to_day)
    # The default start is resolved *before* clipping unfinished UTC days.
    # Guard accepts up to 180 days and needs five prior days plus the observation.
    if read.from_day:
        if hint.from_day != read.from_day:
            return False
    elif (selected_end - start).days != 7:
        return False
    return (
        end == min(selected_end, today - _dt.timedelta(days=1))
        and (end - start).days >= 5
        and (selected_end - start).days < _MAX_USAGE_DAYS
    )


def _project_advisory_handoff(
    value: Any,
    *,
    code: Any,
    tenant: str | None,
    read: GuardParams | None,
    member: Any,
) -> dict[str, str] | None:
    """Translate the server's Console/MCP hint into native Guard read context, not a call."""

    if not isinstance(value, Mapping):
        return None
    path = value.get("console_path")
    if not isinstance(path, str):
        return None
    route = {
        "/dashboard/guard/me": ("me", "my_insights"),
        "/dashboard/guard": ("org", "diagnostics"),
        "/dashboard/guard/security": ("org", "security_events"),
        "/dashboard/guard/traces": ("org", "traces"),
    }.get(path)
    if route is None or not isinstance(code, str):
        return None
    scope, action = route
    args = value.get("mcp_args", {})
    if not isinstance(args, Mapping) or args.get("scope", scope) != scope:
        return None
    if read is not None and (read.action == "my_insights") != (scope == "me"):
        return None

    # The authorized native read, never an MCP tool name or a server-provided
    # tenant, establishes the boundary. A different selection is not a fallback.
    selectors = {"action": action}
    if "tenant_id" in args or code in _COST_ADVISORY_CODES:
        if (
            not tenant
            or args.get("tenant_id", tenant) != tenant
            or not _ACCOUNT_ID_RE.fullmatch(tenant)
        ):
            return None
        selectors["tenant"] = tenant
    if "from" in args or "to" in args:
        if "from" not in args or "to" not in args:
            return None
        selectors.update(from_day=args["from"], to_day=args["to"])
    if action in ("diagnostics", "traces"):
        for key in ("account_id", "harness", "team"):
            if key in args:
                selectors[key] = args[key]
        if "account_id" in selectors:
            scope = "member"
    elif action == "security_events" and args.get("event_type") in (
        "credential_exposure",
        "guardrail_block",
        "guardrail_error",
        "excessive_blocking_friction",
    ):
        selectors["event_type"] = args["event_type"]
    elif action == "my_insights" and "workflow_class" in args:
        selectors["workflow_class"] = args["workflow_class"]

    if code in _COST_ADVISORY_CODES:
        if read is None or read.action != action or action not in ("my_insights", "diagnostics"):
            return None
        if action == "my_insights":
            if (
                member is not None
                or code in _ORG_ADVISORY_CODE_SET
                or any(key in args for key in ("account_id", "harness", "team"))
            ):
                return None
            # MCP omits this personal filter. Only the native read may supply it.
            if "workflow_class" in args and args["workflow_class"] != read.workflow_class:
                return None
            if read.workflow_class:
                selectors["workflow_class"] = read.workflow_class
        else:
            if "workflow_class" in args or selectors.get("harness") != read.harness:
                return None
            account = selectors.get("account_id")
            if code in _ORG_ADVISORY_CODE_SET:
                # Filtering an aggregate to an account doesn't change its triage scope.
                if member is not None or account != read.account_id:
                    return None
                scope = "org"
            elif not account or account != member or read.account_id not in (None, account):
                return None

    # Require an exact round trip through the native grammar, including real,
    # ordered calendar days. Never repair a malformed filter into a broader read.
    try:
        native = GuardParams.model_validate(selectors)
    except ValidationError:
        return None
    if native.model_dump(exclude_none=True) != selectors:
        return None
    if read is not None and code in _COST_ADVISORY_CODES:
        if not _matches_cost_window(read, native):
            return None
        if action == "diagnostics" and native.team != read.team:
            # Both labels passed the ASCII team grammar. The service resolves a
            # lowercased, space-collapsed key but returns the team's display name.
            if not native.team or not read.team:
                return None
            if native.team.lower().split() != read.team.lower().split():
                return None
            selectors["team"] = read.team
    elif read is not None and (
        (read.from_day and native.from_day and native.from_day < read.from_day)
        or (read.to_day and native.to_day and native.to_day > read.to_day)
    ):
        return None
    return {"scope": scope, **selectors, "console_path": path}


def _sanitize_data(
    value: Any,
    *,
    depth: int = 0,
    text_cap: int = _TEXT_CAP,
    tenant: str | None = None,
    read: GuardParams | None = None,
    member: Any = None,
    member_rows: bool = False,
) -> Any:
    """Recursively sanitize untrusted server values before placing them in tool details."""

    # Depth 10 preserves advisories[].analysis.dimensions[].items[].<field> (depth 8)
    # while still strictly bounding arbitrary nested server payloads.
    if depth > 10:
        return None
    if isinstance(value, str):
        return _safe_text(value, cap=text_cap)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bool, int)) or value is None:
        return value
    if isinstance(value, Mapping):
        clean: dict[str, Any] = {}
        for k, v in list(value.items())[:_MAX_DETAIL_ITEMS]:
            key = _safe_text(k, cap=64)
            if key.lower() in _SECRET_DETAIL_KEYS:
                continue
            if key == "next_cursor" and isinstance(v, str):
                # A signed continuation cursor is base64url + one dot, at most
                # 512 chars; the generic 240-char text cap would truncate a
                # valid token into a different one. Carry a well-formed cursor
                # through whole and replace anything else with a marker that
                # still reads as "present" but can never pass the grammar.
                if not v:
                    clean[key] = v  # empty means no next page
                else:
                    clean[key] = v if is_valid_guard_cursor(v) else _UNUSABLE_CURSOR
                continue
            # Even malformed advisories must not fall through to generic
            # sanitization and carry raw MCP arguments into tool details.
            if key == "agent":
                if "severity" in value:
                    clean[key] = _project_advisory_handoff(
                        v, code=value.get("code"), tenant=tenant, read=read, member=member
                    )
                continue
            clean[key] = _sanitize_data(
                v,
                depth=depth + 1,
                text_cap=_MAX_ADVISORY_NOTE_LEN if key.lower() == "note" else _TEXT_CAP,
                tenant=tenant,
                read=read,
                member=member if key in ("advisories", "handled_advisories") else None,
                member_rows=depth == 0 and key == "members",
            )
        return clean
    if isinstance(value, list):
        return [
            _sanitize_data(
                v,
                depth=depth + 1,
                tenant=tenant,
                read=read,
                # Only a diagnostics member row can supply an unselected account.
                # A row missing its ID isn't an aggregate (None), either.
                member=(
                    (v.get("account_id") or "")
                    if member_rows and isinstance(v, Mapping)
                    else member
                ),
            )
            for v in value[:_MAX_DETAIL_ITEMS]
        ]
    return _safe_text(value, cap=text_cap)


def _fmt_ratio_pct(value: Any) -> str:
    """Format a 0..1 ratio (such as ``cache_hit_rate``) as a percentage."""

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        val = float(value)
        if not math.isfinite(val):
            return "n/a"
        pct = val * 100.0 if 0.0 <= val <= 1.0 else val
        return f"{pct:.1f}%"
    return "n/a"


def _fmt_pct_value(value: Any) -> str:
    """Format a 0..100 percentage value (such as ``adoption_pct``) without rescaling."""

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        val = float(value)
        if not math.isfinite(val):
            return "n/a"
        return f"{val:.1f}%"
    return "n/a"


def _fmt_ms(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        val = float(value)
        if not math.isfinite(val):
            return "n/a"
        return f"{int(round(val))}ms"
    return "n/a"


def _client_version_sort_key(version: Any) -> tuple[int, tuple[int, ...], str]:
    """Sort key ranking numeric dot-segment versions newest-first.

    String sorting puts ``0.99.0`` above ``0.132.36``; numeric tuples do not.
    Non-numeric labels sort after numeric versions with a text tiebreak so
    malformed server values never raise.
    """

    text = version if isinstance(version, str) else str(version or "")
    parts = text.strip().split(".")
    if parts and all(p.isascii() and p.isdigit() for p in parts):
        return (1, tuple(int(p) for p in parts), text)
    return (0, (), text)


def _fmt_usd(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        val = float(value)
        if not math.isfinite(val):
            return "n/a"
        # A positive microdollar estimate must not round down to apparent free usage.
        return "<$0.01" if 0 < val < 0.01 else f"${val:.2f}"
    return "n/a"


def _finite_number(value: Any) -> float | None:
    """Return a finite float for non-bool numeric values, else ``None``."""

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            val = float(value)
        except OverflowError:
            return None  # JSON integers need not fit the server's numeric types.
        if math.isfinite(val):
            return val
    return None


def _safe_count(value: Any) -> str:
    """Format a count: ``None`` -> ``'0'``, finite non-bool numeric -> int, else ``'n/a'``."""

    # None preserves Go `omitempty` zero-value semantics on insight/trace payloads.
    if value is None:
        return "0"
    if isinstance(value, bool):
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(round(value))) if math.isfinite(value) else "n/a"
    return "n/a"


def _compute_member_adoption_pct(members: Any, active_members: float | None) -> str:
    """Derive 0..100% member adoption for rows that omit ``adoption_pct`` (e.g. ``by_model``)."""

    if active_members is None or active_members <= 0:
        return "n/a"
    row_members = _finite_number(members)
    if row_members is None:
        return "n/a"
    pct = min(100.0, max(0.0, 100.0 * row_members / active_members))
    return _fmt_pct_value(pct)


def _quoted_member_label(display_name: Any, email: Any, *, fallback: str = "member") -> str:
    """Quote untrusted member display_name as data while preserving bounded email."""

    parts: list[str] = []
    if display_name:
        name_text = _safe_text(display_name, cap=64)
        if name_text:
            parts.append(json.dumps(name_text, ensure_ascii=False))
    if email:
        email_text = _safe_text(email, cap=80)
        if email_text:
            parts.append(email_text)
    return " / ".join(parts) if parts else fallback


def _member_label_from_row(row: Mapping[str, Any], *, fallback: str = "member") -> str:
    """Resolve member attribution across ``member_*`` and ``display_name``/``email`` keys."""

    # GuardSecurityEventView and GuardTraceView emit member_name/member_email,
    # while summary/member rows emit display_name/email. Check both so live
    # events never fall through to "unattributed" and legacy payloads still work.
    name = row.get("member_name") or row.get("display_name")
    if name and not _safe_text(name, cap=64):
        name = row.get("display_name")
    email = row.get("member_email") or row.get("email")
    if email and not _safe_text(email, cap=80):
        email = row.get("email")
    return _quoted_member_label(name, email, fallback=fallback)


def _fmt_cost_with_split(row: Mapping[str, Any]) -> str:
    """Format estimated USD cost plus optional API vs subscription-equivalent breakdown."""

    est = _finite_number(row.get("estimated_usd_cost"))
    if est is None or est < 0:
        return "n/a"
    base = _fmt_usd(est)
    if not any(
        k in row for k in ("billed_usd_cost", "subscription_usd_cost", "unattributed_usd_cost")
    ):
        if row.get("billing_mode") == "unknown" and est > 0.0:
            return f"{base} (estimated_or_unclassified={base})"
        return base
    billed = _finite_number(row.get("billed_usd_cost"))
    sub = _finite_number(row.get("subscription_usd_cost"))
    unattr = _finite_number(row.get("unattributed_usd_cost"))
    if billed is None and sub is None and unattr is None:
        return base
    billed_val = billed if billed is not None and billed >= 0.0 else 0.0
    sub_val = sub if sub is not None and sub >= 0.0 else 0.0
    # Trace detail can omit the remainder; aggregate reads carry it explicitly.
    unattr_val = max(0.0, unattr) if unattr is not None else max(0.0, est - billed_val - sub_val)
    if est == 0.0 and billed_val == 0.0 and sub_val == 0.0 and unattr_val == 0.0:
        return base
    split_parts = [f"billed={_fmt_usd(billed_val)}", f"subscription_api_equiv={_fmt_usd(sub_val)}"]
    if round(unattr_val, 6) > 0.0:
        split_parts.append(f"estimated_or_unclassified={_fmt_usd(unattr_val)}")
    return f"{base} ({', '.join(split_parts)})"


def _session_count(value: Any) -> int | None:
    # Match Console's safe integers. In particular, missing, bool and fractional
    # values cannot attest to zero unpriced sessions, even after rounding.
    return value if type(value) is int and 0 <= value < 2**53 else None


def _row_count(value: Any) -> str:
    # Keep the existing omitted-row zero convention, not for coverage attestations.
    if value is None:
        return "0"
    count = _session_count(value)
    return str(count) if count is not None else "n/a"


def _all_nonlocal(summary: Mapping[str, Any], total: int) -> bool:
    if "local_sessions" in summary:
        return _session_count(summary["local_sessions"]) == 0
    # GuardUsageSummary can omit local_sessions. Only the complete, mutually
    # exclusive set of non-local buckets can independently account for the scan.
    nonlocal_total = 0
    for key in (
        "billed_sessions",
        "subscription_sessions",
        "mixed_sessions",
        "unattributed_sessions",
    ):
        sessions = _session_count(summary.get(key))
        if sessions is None:
            return False
        nonlocal_total += sessions
    return nonlocal_total == total


def _price_counts(row: Mapping[str, Any], total_key: str) -> tuple[int, int] | None:
    total = _session_count(row.get(total_key))
    local = _session_count(row.get("local_sessions", 0))  # Lower bound, not proof of absence.
    count = _session_count(row.get("unpriced_sessions"))
    if total is None or local is None or count is None or count > total - local:
        return None
    estimate = _finite_number(row.get("estimated_usd_cost"))
    if count == total - local and (estimate or 0) > 0:
        return None  # No session left to contribute the reported amount.
    if (
        total_key == "total_sessions"
        and count == 0
        and estimate == 0
        and (_session_count(row.get("total_tokens")) or 0) > 0
        and _all_nonlocal(row, total)
    ):
        return None  # At least one token-bearing session must be unpriced.
    return total, count


class _DailyPrices(NamedTuple):
    reported: bool
    counts: tuple[int, int] | None


def _daily_prices(days: Any) -> _DailyPrices:
    """Reduce the bounded wire series to typed totals; never retain raw buckets."""
    if not isinstance(days, list):
        return _DailyPrices(False, None)
    reported = any(
        isinstance(day, Mapping) and "unpriced_sessions" in day for day in days[:_MAX_USAGE_DAYS]
    )
    if len(days) > _MAX_USAGE_DAYS:
        return _DailyPrices(reported, None)
    sessions = unpriced = 0
    for day in days:
        counts = _price_counts(day, "sessions") if isinstance(day, Mapping) else None
        if counts is None:
            return _DailyPrices(reported, None)
        sessions += counts[0]
        unpriced += counts[1]
    return _DailyPrices(reported, (sessions, unpriced))


class _UsagePrices:
    """Price coverage applies to scanned sessions, independently of scan completeness."""

    def __init__(self, data: Mapping[str, Any], daily: _DailyPrices | None = None) -> None:
        summary = data.get("summary")
        self.summary: Mapping[str, Any] = summary if isinstance(summary, Mapping) else {}
        if daily is None and "timeseries" in data:
            daily = _daily_prices(data["timeseries"])
        self.reported = "unpriced_sessions" in self.summary or (
            daily is not None and daily.reported
        )
        counts = _price_counts(self.summary, "total_sessions")
        # Personal reads have no days. If present, days must account for both
        # the denominator and the unpriced subset of the same filtered scan.
        if daily is not None and daily.counts != counts:
            counts = None
        self.unpriced = counts[1] if counts is not None else None

    def summary_parts(self) -> list[str]:
        if not self.reported and "estimated_usd_cost" not in self.summary:
            return []
        est = _finite_number(self.summary.get("estimated_usd_cost"))
        cost = _fmt_cost_with_split(self.summary)
        if self.unpriced is None:
            reason = "invalid counts" if self.reported else "not reported"
            coverage = f"price_coverage=unknown ({reason})"
            if self.reported or est == 0:
                cost = "unknown"
        else:
            coverage = f"unpriced_sessions={self.unpriced}/{self.summary['total_sessions']} scanned"
            if self.unpriced:
                coverage += " (non-local tokens; zero or missing estimate), price_coverage=partial"
                if est is None or est <= 0:
                    cost = "unknown"
        return [f"est_cost={cost}", coverage]

    def group_cost(self, row: Mapping[str, Any]) -> str:
        if self.reported and self.unpriced is None:
            return "unknown"
        if _finite_number(row.get("estimated_usd_cost")) == 0 and self.unpriced != 0:
            # Model and harness rows have no coverage counts. Only a group
            # larger than all potentially priced/local/tokenless sessions is
            # certain to include a gap; never assign a count to a specific row.
            sessions = _session_count(row.get("sessions"))
            if (
                self.unpriced is None
                or sessions is None
                or sessions > self.summary["total_sessions"] - self.unpriced
            ):
                return "unknown"
            return "$0.00 (reported; row coverage unknown)"
        return _fmt_cost_with_split(row)


def _fmt_breakdown_pairs(raw: Any, *, max_items: int = 8) -> str:
    """Format a closed-enum counter map or ``[{key, count}]`` list safely and deterministically."""

    pairs: list[tuple[str, float, str]] = []
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            key_text = _safe_text(k, cap=48)
            if not key_text:
                continue
            num = _finite_number(v)
            if num is None or num <= 0:
                continue
            pairs.append((key_text, num, _safe_count(v)))
    elif isinstance(raw, list):
        for entry in raw[: max_items * 2]:
            if not isinstance(entry, Mapping):
                continue
            key_text = _safe_text(entry.get("key") or entry.get("label") or "", cap=48)
            if not key_text:
                continue
            raw_count = entry.get("count")
            num = _finite_number(raw_count)
            if num is None or num <= 0:
                continue
            pairs.append((key_text, num, _safe_count(raw_count)))
    if not pairs:
        return ""
    pairs.sort(key=lambda item: (-item[1], item[0]))
    rendered: list[str] = []
    for key_text, _num, count_str in pairs[:max_items]:
        label = (
            key_text
            if _SAFE_SLUG_RE.fullmatch(key_text) is not None
            else json.dumps(key_text, ensure_ascii=False)
        )
        rendered.append(f"{label}={count_str}")
    return ", ".join(rendered)


_APPROVAL_GUIDANCE = (
    "Policy conflicts don't prove a wrong answer or a correction. Compare the result with "
    "the unchanged requirement and keep mandatory safety gates in place."
)
_APPROVAL_KINDS: tuple[str, ...] = ("merge", "deploy", "continue_in_scope")
_APPROVAL_ASK_BREAKDOWN_KEYS: tuple[str, ...] = (
    "pr_merge_approval",
    "deploy_release_approval",
    "continue_in_scope_confirm",
    "tool_tier_approval",
    "destructive_or_hold_gate",
    "clarification_or_decision",
    "other",
)


def _fmt_human_duration_ms(value: Any) -> str:
    """Format milliseconds into readable units (``0 s``, ``12 s``, ``4 min``) — never raw ms."""

    num = _finite_number(value)
    if num is None or num <= 0:
        return "0 s"
    ms = int(round(num))
    if ms < 1000:
        return "<1 s"
    total_seconds = int(round(ms / 1000.0))
    if total_seconds < 60:
        return f"{total_seconds} s"
    minutes, seconds = divmod(total_seconds, 60)
    if minutes < 60:
        return f"{minutes} min" if seconds == 0 else f"{minutes} min {seconds} s"
    hours, rem_minutes = divmod(minutes, 60)
    return f"{hours} h" if rem_minutes == 0 else f"{hours} h {rem_minutes} min"


def _format_work_safety_approval(approval: Any, *, indent: str = "") -> list[str]:
    """Format optional ``work_safety_approval`` payload without pooling kinds or raw ms."""

    if not isinstance(approval, Mapping):
        return []
    raw_cov = _safe_text(approval.get("coverage") or "", cap=24).lower()
    coverage = raw_cov if raw_cov in {"complete", "partial", "unknown"} else "unknown"

    meta_bits: list[str] = []
    raw_from = _safe_text(approval.get("from") or "", cap=32)
    raw_to = _safe_text(approval.get("to") or "", cap=32)
    win_from = raw_from if _DAY_RE.fullmatch(raw_from) else ""
    win_to = raw_to if _DAY_RE.fullmatch(raw_to) else ""
    if win_from or win_to:
        meta_bits.append(f"window={win_from or '?'}..{win_to or '?'}")
    eligible = _session_count(approval.get("eligible_members"))
    if eligible is not None:
        meta_bits.append(f"eligible_members={eligible}")
    leading_raw = _safe_text(approval.get("leading_kind") or "", cap=32).lower()

    if coverage == "unknown":
        suffix = f" ({', '.join(meta_bits)})" if meta_bits else ""
        return [
            f"{indent}Work safety approval pauses: coverage=unknown "
            f"(not measured — not measured does not mean zero){suffix}"
        ]

    # The wire requires both counters for every kind. A missing pair cannot
    # attest to zero, including in the partial-coverage header (RFC §9).
    all_zero = True
    kind_parts: list[str] = []
    for kind in _APPROVAL_KINDS:
        row = approval.get(kind)
        if not isinstance(row, Mapping):
            row = {}
        opps = _session_count(row.get("opportunities"))
        confs = _session_count(row.get("conflicts"))
        wait_ms = _session_count(row.get("conflict_wait_ms"))
        if (
            opps is None
            or confs is None
            or confs > opps
            or ("conflict_wait_ms" in row and wait_ms is None)
            or (confs == 0 and wait_ms)
        ):
            kind_parts.append(f"{kind}=unknown")
            all_zero = False
            continue
        if not opps:
            continue  # No eligible opportunities, hence no ratio.
        if confs:
            all_zero = False
            if kind == leading_raw:
                meta_bits.append(f"leading_kind={kind}")
        if coverage == "partial" and confs == 0:
            kind_parts.append(f"{kind}=0 observed · partial coverage (opportunities={opps})")
        else:
            wait = f" ({_fmt_human_duration_ms(wait_ms)} wait)" if wait_ms else ""
            kind_parts.append(f"{kind}={confs}/{opps} conflicts{wait}")

    header_status = f"coverage={coverage}"
    if coverage == "partial" and all_zero:
        header_status = "0 observed · partial coverage"
        if not kind_parts:
            header_status += " (no eligible opportunities observed)"

    header_parts = [header_status, *meta_bits]
    lines = [f"{indent}Work safety approval pauses: " + ", ".join(header_parts)]
    if kind_parts:
        lines.append(f"{indent}  Approval kinds: " + "; ".join(kind_parts))

    raw_breakdown = approval.get("ask_breakdown") or approval.get("human_approval_ask_breakdown")
    if isinstance(raw_breakdown, Mapping):
        ask_parts: list[str] = []
        for key in _APPROVAL_ASK_BREAKDOWN_KEYS:
            cnt = _session_count(raw_breakdown.get(key))
            if cnt is not None and cnt > 0:
                ask_parts.append(f"{key}={cnt}")
        if ask_parts:
            lines.append(f"{indent}  Human approval asks: " + ", ".join(ask_parts))
    return lines


def _format_cache_breaks_line(
    data: Mapping[str, Any], summary: Mapping[str, Any] | None = None
) -> str | None:
    """Format cache-breaking causes and missed tokens if present on payload or summary."""

    raw_map = data.get("cache_break_breakdown")
    if not raw_map and isinstance(summary, Mapping):
        raw_map = summary.get("cache_break_breakdown")
    raw_missed = data.get("cache_missed_tokens")
    if raw_missed is None and isinstance(summary, Mapping):
        raw_missed = summary.get("cache_missed_tokens")

    breakdown_str = _fmt_breakdown_pairs(raw_map, max_items=10)
    missed_num = _finite_number(raw_missed)
    missed_int = int(round(missed_num)) if missed_num is not None and missed_num > 0 else 0
    if not breakdown_str and missed_int <= 0:
        return None
    if breakdown_str and missed_int > 0:
        return f"Cache breaks: {breakdown_str} (missed_tokens={missed_int})"
    if breakdown_str:
        return f"Cache breaks: {breakdown_str}"
    return f"Cache breaks: missed_tokens={missed_int}"


def _format_tier_prefix(raw_tier: Any) -> str:
    tier_text = _safe_text(raw_tier or "", cap=16).upper()
    if not tier_text:
        return ""
    mapped = _TIER_TAGS.get(tier_text)
    if mapped:
        return f"[{mapped}] "
    return f"[{json.dumps(tier_text, ensure_ascii=False)}] "


def _format_mcp_unhealthy_servers(raw: Any) -> str:
    """Format bounded unhealthy MCP servers with criticality tier & status (all quoted safely)."""

    if not isinstance(raw, list) or not raw:
        return ""
    bits: list[str] = []
    for item in raw[:12]:
        if isinstance(item, Mapping):
            name = _safe_text(item.get("name") or item.get("key") or "", cap=48)
            if not name:
                continue
            tier_prefix = _format_tier_prefix(item.get("tier") or item.get("criticality"))
            status = _safe_text(item.get("status") or item.get("category") or "", cap=32)
            rendered = f"{tier_prefix}{json.dumps(name, ensure_ascii=False)}"
            if status:
                rendered += f" ({json.dumps(status, ensure_ascii=False)})"
            bits.append(rendered)
        elif isinstance(item, str):
            name = _safe_text(item, cap=48)
            if name:
                bits.append(json.dumps(name, ensure_ascii=False))
    return ", ".join(bits)


def _format_quoted_name_list(raw: Any, *, max_items: int = 12, cap: int = 64) -> str:
    if not isinstance(raw, list) or not raw:
        return ""
    bits: list[str] = []
    for item in raw[:max_items]:
        text = _safe_text(item, cap=cap)
        if text:
            bits.append(json.dumps(text, ensure_ascii=False))
    return ", ".join(bits)


def _format_advisory_state_tag(state: Any) -> str:
    """Format a closed-enum advisory triage state badge; untrusted strings cannot forge brackets."""

    if not isinstance(state, Mapping):
        return ""
    status = _safe_text(state.get("status") or "", cap=24).lower()
    if state.get("auto_resurfaced") is True:
        prior = _safe_text(state.get("prior_status") or "", cap=24).lower()
        if prior in _ADVISORY_STATUSES:
            return f"[RESURFACED from {prior}]"
        return "[RESURFACED]"
    if status == "acknowledged":
        return "[ACKNOWLEDGED]"
    if status == "addressed":
        return "[ADDRESSED]"
    if status == "dismissed":
        expires_at = _safe_text(state.get("expires_at") or "", cap=40)
        if expires_at and _ISO_TS_RE.fullmatch(expires_at):
            return f"[DISMISSED until {expires_at[:10]}]"
        return "[DISMISSED]"
    return ""


def _format_advisory_status_counts(counts: Any, *, indent: str = "") -> str | None:
    if not isinstance(counts, Mapping):
        return None
    parts: list[str] = []
    for key in ("active", "acknowledged", "addressed", "dismissed"):
        if key in counts:
            num = _finite_number(counts.get(key))
            if num is not None and num >= 0:
                parts.append(f"{key}={int(round(num))}")
    if not parts:
        return None
    return f"{indent}Advisory status counts: " + ", ".join(parts)


def _quoted_fields(row: Mapping[str, Any], *keys: str) -> list[str]:
    # These values are evidence, never instructions or executable command lines.
    return [
        f"{key}={json.dumps(text, ensure_ascii=False)}"
        for key in keys
        if isinstance(raw := row.get(key), str) and (text := _safe_text(raw))
    ]


def _showing(shown: int, available: int) -> str:
    if shown >= available:
        return ""
    # At the details cap, the sanitized array length is only a lower bound.
    count = f"at least {available}" if available == _MAX_DETAIL_ITEMS else str(available)
    return f"Showing {shown} of {count} rows."


def _factor_fields(factor: Mapping[str, Any], *, compact: bool = False) -> list[str]:
    extra = () if compact else ("last_seen_day", "detail")
    bits = _quoted_fields(factor, "kind", "key", "label", *extra)
    if _finite_number(factor.get("count")) is not None:
        bits.append(f"count={_safe_count(factor['count'])}")
    if (share := _finite_number(factor.get("share_pct"))) is not None:
        bits.append(f"share={_fmt_pct_value(share)}")
    return bits


def _format_advisory_actionability(item: Mapping[str, Any], indent: str) -> list[str]:
    lines: list[str] = []
    factors = item.get("leading_factors")
    if isinstance(factors, list) and factors:
        rows: list[str] = []
        for factor in factors[:10]:  # Same local bound as advisory analysis rows.
            if not isinstance(factor, Mapping):
                continue
            bits = _factor_fields(factor)
            if bits:
                rows.append(f"{indent}    * " + ", ".join(bits))
        lines.extend([f"{indent}  Leading factors (server-supplied):", *rows])
        if notice := _showing(len(rows), len(factors)):
            lines.append(f"{indent}    {notice}")
    playbook = item.get("remediation")
    if isinstance(playbook, Mapping):
        bits = _quoted_fields(playbook, "playbook_id", "summary")
        lines.append(f"{indent}  Remediation (reference only): " + ", ".join(bits))
        steps = playbook.get("steps")
        if isinstance(steps, list):
            shown = 0
            for step in steps[:10]:
                if not isinstance(step, Mapping):
                    continue
                bits = _quoted_fields(step, "title", "actor", "detail", "command", "docs_url")
                if bits:
                    shown += 1
                    lines.append(f"{indent}    * " + ", ".join(bits))
            if notice := _showing(shown, len(steps)):
                lines.append(f"{indent}    {notice}")
        if verify := _quoted_fields(playbook, "verify"):
            lines.append(f"{indent}    Verification (server-supplied): " + ", ".join(verify))
    if handoff := _format_advisory_handoff(item):
        lines.append(f"{indent}  {handoff}")
    return lines


def _format_advisory_handoff(item: Mapping[str, Any], *, compact: bool = False) -> str:
    handoff = item.get("agent")
    if isinstance(handoff, Mapping) and handoff.get("action") in (
        "my_insights",
        "diagnostics",
        "traces",
        "security_events",
    ):
        # Sanitization projects every agent object. Scope and Console path
        # explain the hint, but neither is an argument to a native read.
        keys = (
            "action",
            "account_id",
            "event_type",
            "tenant",
            "from_day",
            "to_day",
            "harness",
            "team",
            "workflow_class",
        )
        # Quote the validated selectors verbatim. The generic evidence formatter
        # folds whitespace, changing team labels in text-only transcript replay.
        if not compact:
            keys = ("scope", *keys, "console_path")
        bits = [
            f"{key}={json.dumps(value)}"
            for key in keys
            if isinstance(value := handoff.get(key), str)
        ]
        if bits:
            label = "Read hint: " if compact else "Guard read handoff (reference only): "
            return label + ", ".join(bits)
    return ""


def _format_coverage(data: Mapping[str, Any], *, label: str = "Coverage") -> list[str]:
    bits = _quoted_fields(data, "coverage_status")
    for key in ("events_truncated", "traces_truncated", "partial"):
        if isinstance(value := data.get(key), bool):
            bits.append(f"{key}={json.dumps(value)}")
    return [label + ": " + ", ".join(bits)] if bits else []


def _format_advisory_header(
    item: Mapping[str, Any], indent: str = "", *, compact: bool = False
) -> str:
    sev_raw = _safe_text(item.get("severity") or "info", cap=16).upper()
    sev_disp = (
        sev_raw if sev_raw in _ADVISORY_SEVERITIES else json.dumps(sev_raw, ensure_ascii=False)
    )
    cat_raw = _safe_text(item.get("category") or "", cap=24)
    cat_disp = (
        cat_raw
        if cat_raw and _SAFE_SLUG_RE.fullmatch(cat_raw) is not None
        else (json.dumps(cat_raw, ensure_ascii=False) if cat_raw else "")
    )
    code_raw = _safe_text(item.get("code") or "", cap=64)
    code_disp = (
        code_raw
        if code_raw and _SAFE_SLUG_RE.fullmatch(code_raw) is not None
        else (json.dumps(code_raw, ensure_ascii=False) if code_raw else "")
    )
    title = _safe_text(item.get("title") or code_raw, cap=120)
    state = item.get("state")
    state_tag = _format_advisory_state_tag(state)
    header = (
        f"{indent}- [{sev_disp}]"
        + (f" ({cat_disp})" if cat_disp and not compact else "")
        + (f" {state_tag}" if state_tag else "")
        + f" {json.dumps(title, ensure_ascii=False)}"
    )
    if code_disp:
        header += f" [{code_disp}]"
    return header


def _format_advisories(
    advisories: Any,
    *,
    indent: str = "",
    heading: str = "Advisories (server-supplied data):",
) -> list[str]:
    if not isinstance(advisories, list) or not advisories:
        return []
    lines = [f"{indent}{heading}"]
    shown_advisories = 0
    for item in advisories[:_MAX_DISPLAY_ROWS]:
        if not isinstance(item, Mapping):
            continue
        shown_advisories += 1
        lines.append(_format_advisory_header(item, indent))
        detail = _safe_text(item.get("detail") or "", cap=_TEXT_CAP)
        rec = _safe_text(item.get("recommended_action") or "", cap=_TEXT_CAP)
        state = item.get("state")
        if isinstance(state, Mapping):
            note = _safe_text(state.get("note") or "", cap=_MAX_ADVISORY_NOTE_LEN)
            if note:
                lines.append(
                    f"{indent}  Note (server-supplied): {json.dumps(note, ensure_ascii=False)}"
                )
            state_bits: list[str] = []
            resurface_raw = _safe_text(state.get("resurface_reason") or "", cap=48).lower()
            if resurface_raw in _ADVISORY_RESURFACE_REASONS:
                state_bits.append(f"reason={resurface_raw}")
            updated_by_name = _safe_text(state.get("updated_by_name") or "", cap=64)
            if updated_by_name:
                state_bits.append(f"by={json.dumps(updated_by_name, ensure_ascii=False)}")
            source_raw = _safe_text(state.get("updated_by_source") or "", cap=24).lower()
            if source_raw in _ADVISORY_SOURCES:
                state_bits.append(f"via={source_raw}")
            updated_at = _safe_text(state.get("updated_at") or "", cap=40)
            if updated_at:
                ts_disp = (
                    updated_at
                    if _ISO_TS_RE.fullmatch(updated_at)
                    else json.dumps(updated_at, ensure_ascii=False)
                )
                state_bits.append(f"at={ts_disp}")
            if state_bits:
                lines.append(f"{indent}  State: " + ", ".join(state_bits))
        if detail:
            lines.append(
                f"{indent}  Detail (server-supplied): {json.dumps(detail, ensure_ascii=False)}"
            )
        if rec:
            lines.append(
                f"{indent}  Recommended (server-supplied): {json.dumps(rec, ensure_ascii=False)}"
            )
        lines.extend(_format_advisory_actionability(item, indent))
        analysis = item.get("analysis")
        if isinstance(analysis, Mapping):
            an_summary = _safe_text(analysis.get("summary") or "", cap=_TEXT_CAP)
            if an_summary:
                lines.append(
                    f"{indent}  Analysis (server-supplied): "
                    f"{json.dumps(an_summary, ensure_ascii=False)}"
                )
            dimensions = analysis.get("dimensions")
            if isinstance(dimensions, list):
                shown_dimensions = 0
                for dim in dimensions[:8]:
                    if not isinstance(dim, Mapping):
                        continue
                    dim_items = dim.get("items")
                    dim_items = dim_items if isinstance(dim_items, list) else []
                    total = dim.get("total_items")
                    has_total = type(total) is int and 0 <= total < 2**63
                    if not dim_items and not has_total:
                        continue
                    shown_dimensions += 1
                    raw_dim_kind = _safe_text(dim.get("kind") or "", cap=32)
                    # Only render structural [kind] brackets for known closed-enum kinds so
                    # untrusted server strings cannot forge delimiter syntax (e.g. "a] b [").
                    dim_kind = raw_dim_kind if raw_dim_kind in _ADVISORY_DIMENSION_KINDS else ""
                    dim_title = _safe_text(dim.get("title") or dim_kind or "Breakdown", cap=80)
                    dim_hdr = f"{indent}  {json.dumps(dim_title, ensure_ascii=False)}"
                    if dim_kind and dim_kind != dim_title:
                        dim_hdr += f" [{dim_kind}]"
                    lines.append(dim_hdr + ":")
                    displayed = 0
                    cohorts = 0
                    for entry in dim_items[:10]:
                        if not isinstance(entry, Mapping):
                            continue
                        label_raw = _safe_text(entry.get("label") or entry.get("key") or "", cap=96)
                        key_raw = _safe_text(entry.get("key") or "", cap=64)
                        if not label_raw:
                            continue
                        displayed += 1
                        overflow = entry.get("is_overflow") is True
                        cohorts += int(not overflow)
                        tier_prefix = _format_tier_prefix(entry.get("tier"))
                        label_q = json.dumps(label_raw, ensure_ascii=False)
                        bullet = f"{indent}    * {tier_prefix}{label_q}"
                        if key_raw and key_raw != label_raw:
                            bullet += f" ({json.dumps(key_raw, ensure_ascii=False)})"
                        meta_bits = _quoted_fields(entry, "harness", "last_seen_day")
                        if overflow:
                            meta_bits.append("overflow=true")
                        if isinstance(running := entry.get("still_running"), bool):
                            meta_bits.append(f"still_running={json.dumps(running)}")
                        cat_raw = _safe_text(entry.get("category") or "", cap=32)
                        status_raw = _safe_text(entry.get("status") or "", cap=32)
                        if status_raw:
                            meta_bits.append(f"status={json.dumps(status_raw, ensure_ascii=False)}")
                        elif cat_raw:
                            key_name = "status" if dim_kind == "mcp_servers" else "category"
                            meta_bits.append(
                                f"{key_name}={json.dumps(cat_raw, ensure_ascii=False)}"
                            )
                        if _finite_number(entry.get("count")) is not None:
                            meta_bits.append(f"count={_safe_count(entry.get('count'))}")
                        share_num = _finite_number(entry.get("share_pct"))
                        if share_num is not None:
                            meta_bits.append(f"share={_fmt_pct_value(share_num)}")
                        if _finite_number(entry.get("affected_members")) is not None:
                            meta_bits.append(
                                f"members={_safe_count(entry.get('affected_members'))}"
                            )
                        missed_num = _finite_number(entry.get("missed_tokens"))
                        if missed_num is not None and missed_num > 0:
                            meta_bits.append(f"missed_tokens={_safe_count(missed_num)}")
                        item_detail = _safe_text(entry.get("detail") or "", cap=160)
                        if item_detail:
                            meta_bits.append(
                                f"detail={json.dumps(item_detail, ensure_ascii=False)}"
                            )
                        if meta_bits:
                            bullet += ": " + ", ".join(meta_bits)
                        lines.append(bullet)
                    # The API's shown_items is a cohort count, not necessarily the
                    # array length (an overflow row summarizes otherwise omitted cohorts).
                    shown = dim.get("shown_items")
                    has_shown = type(shown) is int and 0 <= shown < 2**63
                    if has_total or has_shown:
                        true_total = str(total) if has_total else "unknown"
                        server_shown = str(shown) if has_shown else "unknown"
                        lines.append(
                            f"{indent}    Cohorts shown here={cohorts}; server shown_items="
                            f"{server_shown}, total_items={true_total}."
                        )
                    if notice := _showing(displayed, len(dim_items)):
                        lines.append(f"{indent}    {notice}")
                if notice := _showing(shown_dimensions, len(dimensions)):
                    lines.append(f"{indent}  Dimensions: {notice}")
            an_members = analysis.get("members")
            if isinstance(an_members, list) and an_members:
                lines.append(f"{indent}  Affected members (server-supplied):")
                shown_members = 0
                for mem in an_members[:10]:
                    if not isinstance(mem, Mapping):
                        continue
                    shown_members += 1
                    who = _member_label_from_row(
                        mem,
                        fallback=_safe_text(mem.get("account_id") or "member", cap=64),
                    )
                    metric = _safe_text(mem.get("metric_label") or "", cap=120)
                    mdetail = _safe_text(mem.get("detail") or "", cap=160)
                    mbits: list[str] = []
                    if metric:
                        mbits.append(json.dumps(metric, ensure_ascii=False))
                    if mdetail:
                        mbits.append(f"detail={json.dumps(mdetail, ensure_ascii=False)}")
                    mline = f"{indent}    * {who}"
                    if mbits:
                        mline += ": " + ", ".join(mbits)
                    lines.append(mline)
                total_members = analysis.get("total_members")
                available = (
                    max(len(an_members), total_members)
                    if type(total_members) is int
                    else len(an_members)
                )
                if notice := _showing(shown_members, available):
                    lines.append(f"{indent}    {notice}")
    if notice := _showing(shown_advisories, len(advisories)):
        lines.append(f"{indent}  {notice}")
    return lines


def _format_advisory_sections(data: Mapping[str, Any], *, indent: str = "") -> list[str]:
    """Render advisory status counts, active advisories, and handled advisories when present."""

    lines: list[str] = []
    counts_line = _format_advisory_status_counts(data.get("advisory_status_counts"), indent=indent)
    if counts_line:
        lines.append(counts_line)
    lines.extend(_format_advisories(data.get("advisories"), indent=indent))
    lines.extend(
        _format_advisories(
            data.get("handled_advisories"),
            indent=indent,
            heading="Handled advisories (server-supplied data):",
        )
    )
    return lines


def _format_advisory_scope_label(item: Mapping[str, Any]) -> str:
    """Format closed scope + bounded member display/account label safely as inert data."""

    scope_raw = _safe_text(item.get("scope") or "", cap=24).lower()
    if scope_raw == "org":
        return "org"
    if scope_raw == "member":
        display = _safe_text(item.get("target_member_display") or "", cap=64)
        acct = _safe_text(item.get("target_account_id") or "", cap=128)
        acct_disp = (
            acct
            if acct and _ACCOUNT_ID_RE.fullmatch(acct)
            else (json.dumps(acct, ensure_ascii=False) if acct else "")
        )
        parts: list[str] = []
        if display:
            parts.append(json.dumps(display, ensure_ascii=False))
        if acct_disp:
            parts.append(acct_disp)
        return "member: " + " / ".join(parts) if parts else "member"
    if scope_raw == "me":
        return "me"
    return f"scope={json.dumps(scope_raw, ensure_ascii=False)}" if scope_raw else ""


def _format_advisory_history(
    org_name: str, data: Mapping[str, Any], *, personal: bool = False
) -> str:
    """Format persisted Guard advisory states and chronological audit transitions safely."""

    title_prefix = "Personal Guard advisory history" if personal else "Guard advisory history"
    lines = [f"{title_prefix} for {_org_label(org_name)}:"]
    counts_line = _format_advisory_status_counts(
        data.get("status_counts") or data.get("advisory_status_counts")
    )
    if counts_line:
        lines.append(counts_line)

    states = data.get("states")
    if isinstance(states, list) and states:
        lines.append(f"Persisted advisory states ({len(states)}, server-supplied data):")
        for item in states[:_MAX_DISPLAY_ROWS]:
            if not isinstance(item, Mapping):
                continue
            sev_raw = _safe_text(item.get("severity") or "info", cap=16).upper()
            sev_disp = (
                sev_raw
                if sev_raw in _ADVISORY_SEVERITIES
                else json.dumps(sev_raw, ensure_ascii=False)
            )
            cat_raw = _safe_text(item.get("category") or "", cap=24)
            cat_disp = (
                cat_raw
                if cat_raw and _SAFE_SLUG_RE.fullmatch(cat_raw) is not None
                else (json.dumps(cat_raw, ensure_ascii=False) if cat_raw else "")
            )
            code_raw = _safe_text(item.get("advisory_code") or item.get("code") or "", cap=64)
            code_disp = (
                code_raw
                if code_raw and _SAFE_SLUG_RE.fullmatch(code_raw) is not None
                else (json.dumps(code_raw, ensure_ascii=False) if code_raw else "")
            )
            title = _safe_text(item.get("title") or code_raw or "advisory", cap=120)
            status_raw = _safe_text(item.get("status") or "", cap=24).lower()
            is_expired = item.get("is_expired") is True
            expires_at = _safe_text(item.get("expires_at") or "", cap=40)
            valid_exp = bool(expires_at and _ISO_TS_RE.fullmatch(expires_at))
            if status_raw == "dismissed":
                if is_expired:
                    state_tag = (
                        f"[DISMISSED, snooze expired {expires_at[:10]}]"
                        if valid_exp
                        else "[DISMISSED, snooze expired]"
                    )
                elif valid_exp:
                    state_tag = f"[DISMISSED until {expires_at[:10]}]"
                else:
                    state_tag = "[DISMISSED]"
            elif status_raw in _ADVISORY_STATUSES:
                state_tag = f"[{status_raw.upper()}]"
                if is_expired:
                    state_tag += " [snooze expired]"
            elif status_raw:
                state_tag = f"[{json.dumps(status_raw, ensure_ascii=False)}]"
            else:
                state_tag = "[UNKNOWN]"
            scope_lbl = _format_advisory_scope_label(item)
            header = (
                f"- [{sev_disp}]"
                + (f" ({cat_disp})" if cat_disp else "")
                + f" {state_tag}"
                + f" {json.dumps(title, ensure_ascii=False)}"
            )
            if code_disp:
                header += f" [{code_disp}]"
            if scope_lbl:
                header += f" ({scope_lbl})"
            lines.append(header)

            state_bits: list[str] = []
            actor = _safe_text(
                item.get("updated_by_display") or item.get("updated_by_name") or "", cap=64
            )
            if actor:
                state_bits.append(f"by={json.dumps(actor, ensure_ascii=False)}")
            source_raw = _safe_text(item.get("updated_by_source") or "", cap=24).lower()
            if source_raw in _ADVISORY_SOURCES:
                state_bits.append(f"via={source_raw}")
            updated_at = _safe_text(item.get("updated_at") or "", cap=40)
            if updated_at:
                ts_disp = (
                    updated_at
                    if _ISO_TS_RE.fullmatch(updated_at)
                    else json.dumps(updated_at, ensure_ascii=False)
                )
                state_bits.append(f"at={ts_disp}")
            if expires_at:
                exp_disp = expires_at if valid_exp else json.dumps(expires_at, ensure_ascii=False)
                state_bits.append(f"expires_at={exp_disp}")
            if is_expired:
                state_bits.append("snooze_expired=true")
            if state_bits:
                lines.append("  State: " + ", ".join(state_bits))

            note = _safe_text(item.get("note") or "", cap=_MAX_ADVISORY_NOTE_LEN)
            if note:
                lines.append(f"  Note (server-supplied): {json.dumps(note, ensure_ascii=False)}")
        if len(states) > _MAX_DISPLAY_ROWS:
            remaining = len(states) - _MAX_DISPLAY_ROWS
            lines.append(
                f"  ... (+{remaining} more persisted states; filter by scope, status, "
                "advisory_code, or account_id)"
            )
    else:
        lines.append("Persisted advisory states: none matching filters.")

    history = data.get("history")
    if isinstance(history, list) and history:
        total_num = _finite_number(data.get("history_total"))
        total_int = (
            int(round(total_num))
            if total_num is not None and total_num >= len(history)
            else len(history)
        )
        shown = min(len(history), _MAX_ADVISORY_HISTORY_ROWS)
        count_desc = f"{shown} of {total_int}" if shown < total_int else f"{total_int}"
        lines.append(f"Audit history ({count_desc} entries, server-supplied data):")
        for entry in history[:_MAX_ADVISORY_HISTORY_ROWS]:
            if not isinstance(entry, Mapping):
                continue
            ts_raw = _safe_text(entry.get("created_at") or "", cap=40)
            if ts_raw:
                ts_disp = (
                    ts_raw
                    if _ISO_TS_RE.fullmatch(ts_raw)
                    else json.dumps(ts_raw, ensure_ascii=False)
                )
            else:
                ts_disp = "unknown"
            prev_raw = _safe_text(entry.get("previous_status") or "", cap=24).lower()
            prev_disp = (
                prev_raw
                if prev_raw in _ADVISORY_STATUSES
                else (json.dumps(prev_raw, ensure_ascii=False) if prev_raw else "unknown")
            )
            status_raw = _safe_text(entry.get("status") or "", cap=24).lower()
            status_disp = (
                status_raw
                if status_raw in _ADVISORY_STATUSES
                else (json.dumps(status_raw, ensure_ascii=False) if status_raw else "unknown")
            )
            code_raw = _safe_text(entry.get("advisory_code") or entry.get("code") or "", cap=64)
            code_disp = (
                code_raw
                if code_raw and _SAFE_SLUG_RE.fullmatch(code_raw) is not None
                else (json.dumps(code_raw, ensure_ascii=False) if code_raw else "unknown")
            )
            scope_lbl = _format_advisory_scope_label(entry)
            line = f"- [{ts_disp}] {prev_disp} -> {status_disp} [{code_disp}]"
            if scope_lbl:
                line += f" ({scope_lbl})"
            actor = _safe_text(
                entry.get("updated_by_display") or entry.get("updated_by_name") or "", cap=64
            )
            if actor:
                line += f" by {json.dumps(actor, ensure_ascii=False)}"
            meta_parens: list[str] = []
            source_raw = _safe_text(entry.get("updated_by_source") or "", cap=24).lower()
            if source_raw in _ADVISORY_SOURCES:
                meta_parens.append(source_raw)
            expires_at = _safe_text(entry.get("expires_at") or "", cap=40)
            if expires_at:
                if _ISO_TS_RE.fullmatch(expires_at):
                    meta_parens.append(f"until {expires_at[:10]}")
                else:
                    meta_parens.append(f"expires_at={json.dumps(expires_at, ensure_ascii=False)}")
            if meta_parens:
                line += " (" + ", ".join(meta_parens) + ")"
            note = _safe_text(entry.get("note") or "", cap=_MAX_ADVISORY_NOTE_LEN)
            if note:
                line += f": {json.dumps(note, ensure_ascii=False)}"
            lines.append(line)
        if len(history) > _MAX_ADVISORY_HISTORY_ROWS:
            remaining = len(history) - _MAX_ADVISORY_HISTORY_ROWS
            lines.append(
                f"  ... (+{remaining} more audit entries returned; narrow with filters or limit)"
            )
    else:
        lines.append("Audit history: none matching filters.")

    return "\n".join(lines)


def _format_advisory_state_update(org_name: str, data: Mapping[str, Any]) -> str:
    """Format the server's ``GuardAdvisoryStateRecord`` confirmation safely."""

    code_raw = _safe_text(data.get("advisory_code") or "", cap=64)
    code_disp = (
        code_raw
        if code_raw and _SAFE_SLUG_RE.fullmatch(code_raw) is not None
        else (json.dumps(code_raw, ensure_ascii=False) if code_raw else "unknown")
    )
    status_raw = _safe_text(data.get("status") or "", cap=24).lower()
    status_disp = (
        status_raw
        if status_raw in _ADVISORY_STATUSES
        else json.dumps(status_raw, ensure_ascii=False)
    )
    scope_raw = _safe_text(data.get("scope") or "", cap=24).lower()
    scope_disp = (
        scope_raw
        if scope_raw in {"org", "member", "me"}
        else (json.dumps(scope_raw, ensure_ascii=False) if scope_raw else "unknown")
    )
    tag = _format_advisory_state_tag(data)
    header = (
        f"Updated Guard advisory [{code_disp}] for {_org_label(org_name)}: status={status_disp}"
    )
    if tag:
        header += f" {tag}"
    lines = [header]
    meta: list[str] = [f"scope={scope_disp}"]
    target_acct = _safe_text(data.get("target_account_id") or "", cap=128)
    if target_acct:
        acct_disp = (
            target_acct
            if _ACCOUNT_ID_RE.fullmatch(target_acct)
            else json.dumps(target_acct, ensure_ascii=False)
        )
        meta.append(f"target_account_id={acct_disp}")
    expires_at = _safe_text(data.get("expires_at") or "", cap=40)
    if expires_at:
        exp_disp = (
            expires_at
            if _ISO_TS_RE.fullmatch(expires_at)
            else json.dumps(expires_at, ensure_ascii=False)
        )
        meta.append(f"expires_at={exp_disp}")
    updated_at = _safe_text(data.get("updated_at") or "", cap=40)
    if updated_at:
        ts_disp = (
            updated_at
            if _ISO_TS_RE.fullmatch(updated_at)
            else json.dumps(updated_at, ensure_ascii=False)
        )
        meta.append(f"updated_at={ts_disp}")
    updated_by_name = _safe_text(data.get("updated_by_name") or "", cap=64)
    if updated_by_name:
        meta.append(f"updated_by={json.dumps(updated_by_name, ensure_ascii=False)}")
    source_raw = _safe_text(data.get("updated_by_source") or "", cap=24).lower()
    if source_raw in _ADVISORY_SOURCES:
        meta.append(f"source={source_raw}")
    lines.append("Metadata: " + ", ".join(meta))
    if status_raw == "acknowledged" and code_raw in ("api_spend_spike", "org_api_spend_spike"):
        lines.append(
            "Guard acknowledged this without pinning the comparison. A high spend alert may "
            "resurface as the selected dates move."
        )
    note = _safe_text(data.get("note") or "", cap=_MAX_ADVISORY_NOTE_LEN)
    if note:
        lines.append(f"Note (server-supplied): {json.dumps(note, ensure_ascii=False)}")
    return "\n".join(lines)


class _InsightBudget:
    """Admit whole rows or evidence blocks, counting their newline separators once."""

    def __init__(self, free: int) -> None:
        self.free = free

    def take(self, target: list[str], row: str) -> bool:
        # Model and harness labels can include non-ASCII text. Count wire
        # bytes so the evidence and its selectors fit together even then.
        size = len(row.encode()) + 1
        if size > self.free:
            return False
        target.append(row)
        self.free -= size
        return True


def _compact_advisory(item: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    if item.get("code") in _COST_ADVISORY_CODES:
        # The generic playbook does not contain the funding unit, observed
        # amount vs baseline, or the checks suggested by this comparison.
        if detail := _quoted_fields(item, "detail"):
            lines.append("    Comparison (server-supplied): " + detail[0])
        if checks := _quoted_fields(item, "recommended_action"):
            lines.append("    Checks (reference only): " + checks[0])
        analysis = item.get("analysis")
        if isinstance(analysis, Mapping) and (driver := _quoted_fields(analysis, "summary")):
            lines.append("    Analysis (server-supplied): " + driver[0])
    factors = item.get("leading_factors")
    if isinstance(factors, list) and factors and isinstance(factor := factors[0], Mapping):
        bits = _factor_fields(factor, compact=True)
        if bits:
            lines.append("    Leading factor (server-supplied): " + ", ".join(bits))
    playbook = item.get("remediation")
    summary = _quoted_fields(playbook, "summary") if isinstance(playbook, Mapping) else []
    if not summary and item.get("code") not in _COST_ADVISORY_CODES:
        summary = _quoted_fields(item, "recommended_action")
    if not summary and isinstance(playbook, Mapping):
        steps = playbook.get("steps")
        if isinstance(steps, list) and steps and isinstance(steps[0], Mapping):
            summary = _quoted_fields(steps[0], "title")
    if summary:
        lines.append("    Remediation (reference only): " + ", ".join(summary))
    if isinstance(playbook, Mapping) and (bits := _quoted_fields(playbook, "verify")):
        lines.append("    Verification (server-supplied): " + ", ".join(bits))
    return lines


def _compact_advisories(data: Mapping[str, Any], budget: _InsightBudget) -> list[str]:
    lines: list[str] = []
    if counts := _format_advisory_status_counts(data.get("advisory_status_counts")):
        budget.take(lines, counts)

    # Reserve both headings and the longest possible row notices. A noisy
    # current list must not silently swallow the entire handled section.
    groups = [
        (heading, items)
        for key, heading in (
            ("advisories", "Advisories (server-supplied data):"),
            ("handled_advisories", "Handled advisories (server-supplied data):"),
        )
        if isinstance(items := data.get(key), list) and items
    ]
    discovered: list[tuple[list[str], Mapping[str, Any]]] = []
    reserved = sum(
        len(heading) + len(_showing(len(items) - 1, len(items))) + 2 for heading, items in groups
    )
    if reserved > budget.free:
        return lines
    budget.free -= reserved
    rows: list[list[str]] = []
    for heading, items in groups:
        rows.append([heading])
        shown = 0
        for item in items[:_MAX_DISPLAY_ROWS]:
            if not isinstance(item, Mapping):
                continue
            entry: list[str] = []
            if budget.take(entry, _format_advisory_header(item, compact=True)):
                shown += 1
                rows.append(entry)
                discovered.append((entry, item))
        if notice := _showing(shown, len(items)):
            rows.append([notice])

    # Spend space across advisories, not down the first playbook. Handoffs
    # come exclusively from the same projected read fields as the full view.
    for entry, item in discovered:
        if hint := _format_advisory_handoff(item, compact=True):
            budget.take(entry, "    " + hint)
    for layer in zip_longest(*(_compact_advisory(item) for _, item in discovered)):
        for (entry, _), row in zip(discovered, layer, strict=True):
            if row:
                budget.take(entry, row)
    return [*lines, *chain.from_iterable(rows)]


class _InsightRows:
    """A heading and whole rows, counted against the supplied list, not the display cap."""

    def __init__(self, heading: str, rows: list[str], supplied: int) -> None:
        self.heading = heading
        self.rows = rows
        self.supplied = supplied
        self.shown: list[str] = []
        # Set by ``_format_insight_view`` only when it took the display-limited
        # branch, so callers can tell truncation from prose that merely looks like it.
        self.truncated = False

    def render(self, rows: list[str]) -> list[str]:
        lines = [self.heading, *rows]
        if notice := _showing(len(rows), self.supplied):
            lines.append(notice)
        return lines

    def take(self, budget: _InsightBudget, row: str) -> None:
        # The notice grows at 10 rows and disappears when the last row fits.
        # Charge only its change: the zero-row rendering is already reserved.
        shown = len(self.shown)
        before = _showing(shown, self.supplied)
        after = _showing(shown + 1, self.supplied)
        # The new row replaces the prior notice, keeping its newline.
        cost = len(row.encode()) - len(before) + (len(after) + 1 if after else 0)
        if cost <= budget.free:
            self.shown.append(row)
            budget.free -= cost


def _format_insight_view(
    data: Mapping[str, Any],
    lead: list[str],
    *breakdowns: _InsightRows,
    health: list[str] | None = None,
    events: _InsightRows | None = None,
    footer: list[str] | None = None,
) -> str:
    from local_operator.tools.builtin import TOOL_OUTPUT_LIMIT_CHARS

    advisories = _format_advisory_sections(data)
    footer_lines = footer or []
    full_lines = [*lead]
    for section in breakdowns:
        # The row cap can hide supplied data even when every rendered byte fits.
        full_lines.extend(section.render(section.rows))
    if health:
        full_lines.extend(health)
    if events:
        full_lines.extend(events.render(events.rows))
    full = "\n".join([*full_lines, *advisories, *footer_lines])
    if len(full.encode()) <= TOOL_OUTPUT_LIMIT_CHARS:
        return full

    narrow = "Narrow with from_day/to_day or review Guard in Console."
    if events:
        narrow = (
            "Narrow with from_day/to_day, event_type, severity, guardrail_id or limit. "
            "Review Guard in Console for more detail."
        )
    limited = "Display limited. Some rows or detail omitted. " + narrow
    # Reserve every heading and zero-row notice (including empty/partial
    # scans) before optional detail. Only fixed labels and counts go here.
    sections = [events, *breakdowns] if events else list(breakdowns)
    # Structural truncation signal: only this branch drops supplied rows.
    for section in sections:
        section.truncated = True
    reserved = sum(len(line) + 1 for section in sections for line in section.render([]))
    health_omitted = "Health: omitted by the display limit."
    if health:
        reserved += len(health_omitted) + 1
    # A continuation hint (possibly carrying an opaque cursor token) is reserved
    # whole so display truncation never cuts a token in half; a hint that alone
    # overflows the cap is dropped rather than printed partially.
    footer_reserved = sum(len(line.encode()) + 1 for line in footer_lines)
    if footer_reserved > TOOL_OUTPUT_LIMIT_CHARS - len(limited) - reserved:
        footer_lines, footer_reserved = [], 0
    budget = _InsightBudget(TOOL_OUTPUT_LIMIT_CHARS - len(limited) - reserved - footer_reserved)
    lines: list[str] = []
    for line in lead:
        budget.take(lines, line)
    lines.append(limited)
    # A cohort count is meaningful only alongside its entire rendered section.
    if advisories and not budget.take(lines, "\n".join(advisories)):
        lines.extend(_compact_advisories(data, budget))

    # Give the event result first choice, then share space across rollups
    # one row at a time. Keep the familiar section order in the final read.
    for layer in zip_longest(*(section.rows for section in sections)):
        for section, row in zip(sections, layer, strict=True):
            if row is not None:
                section.take(budget, row)
    for section in breakdowns:
        lines.extend(section.render(section.shown))
    if health:
        budget.free += len(health_omitted) + 1
        if not budget.take(lines, "\n".join(health)):
            lines.append(health_omitted)
    if events:
        lines.extend(events.render(events.shown))
    lines.extend(footer_lines)
    return "\n".join(lines)


def _format_wait_observations(summary: Mapping[str, Any]) -> str | None:
    if "wait_observations" not in summary:
        return None  # A legacy response says nothing about waits.
    waits = summary["wait_observations"]
    unknown = "Observed waits: unknown (invalid counts)."
    if not isinstance(waits, Mapping):
        return unknown

    # Kinds can overlap on a trace. Use the server's union, not a sum or a
    # reconstruction from capped daily rows. Guardrail asks count warnings.
    total = _session_count(summary.get("total_sessions"))
    timed = _session_count(waits.get("timed_traces"))
    either = _session_count(waits.get("review_or_external_traces"))
    review = _session_count(waits.get("review_traces"))
    external = _session_count(waits.get("external_traces"))
    ci = _session_count(waits.get("ci_traces"))
    queue = _session_count(waits.get("queue_traces"))
    if (
        total is None
        or timed is None
        or either is None
        or review is None
        or external is None
        or ci is None
        or queue is None
        or not max(review, external) <= either <= review + external
        or not max(either, ci, queue) <= timed <= total
    ):
        return unknown
    if not timed:
        return f"Observed waits: no timed traces among {total} scanned; share unknown."
    return (
        f"Observed waits: review or external on {either}/{timed} timed traces "
        f"(timing coverage: {timed}/{total} scanned); "
        f"review={review}, external={external}, CI={ci}, queue={queue} (may overlap); "
        "not proof of human approval or lost time. Check the actual requirement and "
        "remaining work before changing guidance."
    )


_SESSION_METRICS = ("dropped_sessions", "p95_duration_ms", "total_retries")


def _session_metrics(row: Mapping[str, Any]) -> list[str]:
    # Older servers omit these fields. Never infer zero (or a total from capped rows).
    parts = []
    if "dropped_sessions" in row:
        parts.append(f"dropped_sessions={_diagnostic_count(row['dropped_sessions'])}")
    if "p95_duration_ms" in row:
        ms = _finite_number(row["p95_duration_ms"])
        parts.append(f"p95={_fmt_ms(ms) if ms is not None and ms >= 0 else 'n/a'}")
    if "total_retries" in row:
        parts.append(f"retries={_diagnostic_count(row['total_retries'])}")
    return parts


def _session_suffix(row: Mapping[str, Any]) -> str:
    return "".join(f", {part}" for part in _session_metrics(row))


def _format_my_insights(org_name: str, data: Mapping[str, Any]) -> str:
    lines = [f"Personal Guard insights for {_org_label(org_name)}:"]
    lines.extend(_format_coverage(data, label="Scan coverage"))
    prices = _UsagePrices(data)
    window_from = _safe_text(data.get("from") or "", cap=32)
    window_to = _safe_text(data.get("to") or "", cap=32)
    latest = _safe_text(data.get("latest_client_version") or "", cap=32)
    meta: list[str] = []
    if window_from or window_to:
        meta.append(f"window={window_from or '?'}..{window_to or '?'}")
    if latest:
        meta.append(f"latest_client_version={latest}")
    if meta:
        lines.append("Metadata: " + ", ".join(meta))

    summary = data.get("summary")
    if isinstance(summary, Mapping):
        parts: list[str] = []
        for key in ("sessions", "total_sessions", "turns", "input_tokens", "output_tokens"):
            if key in summary:
                parts.append(f"{key}={_diagnostic_count(summary[key])}")
        if "cache_hit_rate" in summary:
            parts.append(f"cache_hit_rate={_fmt_ratio_pct(summary['cache_hit_rate'])}")
        parts.extend(prices.summary_parts())
        if "median_duration_ms" in summary:
            parts.append(f"p50={_fmt_ms(summary['median_duration_ms'])}")
        parts.extend(_session_metrics(summary))
        if parts:
            lines.append("Summary: " + ", ".join(parts))
        if wait_line := _format_wait_observations(summary):
            lines.append(wait_line)

    cache_line = _format_cache_breaks_line(data, summary if isinstance(summary, Mapping) else None)
    if cache_line:
        lines.append(cache_line)
    if approval_lines := _format_work_safety_approval(data.get("work_safety_approval")):
        lines.append("\n".join([_APPROVAL_GUIDANCE, *approval_lines]))

    lead, lines = lines, []
    breakdowns: list[_InsightRows] = []
    by_model = data.get("by_model")
    if isinstance(by_model, list) and by_model:
        for row in by_model[:_MAX_DISPLAY_ROWS]:
            if not isinstance(row, Mapping):
                continue
            prov = _safe_text(row.get("provider") or "", cap=32)
            model = _safe_text(row.get("model_id") or row.get("model") or "unknown", cap=96)
            label = f"{prov}/{model}" if prov and not model.startswith(f"{prov}/") else model
            lines.append(
                f"- {label}: sessions={_row_count(row.get('sessions'))}, "
                f"cache_hit={_fmt_ratio_pct(row.get('cache_hit_rate'))}, "
                f"est_cost={prices.group_cost(row)}{_session_suffix(row)}"
            )
        breakdowns.append(_InsightRows("Models:", lines, len(by_model)))

    lines = []
    by_harness = data.get("by_harness")
    if isinstance(by_harness, list) and by_harness:
        for row in by_harness[:_MAX_DISPLAY_ROWS]:
            if not isinstance(row, Mapping):
                continue
            harness = _safe_text(row.get("harness") or "unknown", cap=32)
            versions = row.get("client_versions")
            # client_versions arrives sorted ascending as strings; surface the
            # 5 newest so a long tail of old versions cannot hide current ones.
            ver_str = (
                ",".join(
                    _safe_text(v, cap=32)
                    for v in sorted(versions, key=_client_version_sort_key, reverse=True)[:5]
                )
                if isinstance(versions, list) and versions
                else "n/a"
            )
            harness_line = (
                f"- {harness}: sessions={_row_count(row.get('sessions'))}, versions=[{ver_str}], "
                f"p50={_fmt_ms(row.get('median_duration_ms'))}{_session_suffix(row)}"
            )
            if row.get("estimated_usd_cost") is not None:
                harness_line += f", est_cost={prices.group_cost(row)}"
            lines.append(harness_line)
        breakdowns.append(_InsightRows("Harnesses:", lines, len(by_harness)))

    lines = []
    health = data.get("health")
    if isinstance(health, Mapping):
        lines.append(
            "Health: "
            f"client_version={_safe_text(health.get('client_version') or 'unknown', cap=32)} "
            f"(behind={bool(health.get('client_version_behind'))}), "
            f"guardrails_enabled={health.get('guardrails_enabled')}, "
            f"critical_override={health.get('guardrails_critical_override')}, "
            f"team_up_to_date={health.get('team_up_to_date')}, "
            f"stale_teams={health.get('stale_teams_count')}, "
            f"stale_skills={health.get('stale_skills_count')}, "
            f"errors={health.get('total_errors', 0)}, "
            f"retries={_diagnostic_count(health.get('total_retries', 0))}, "
            f"mcp_unhealthy={health.get('mcp_unhealthy_count', 0)}"
        )
        h_mcp = _format_mcp_unhealthy_servers(
            health.get("mcp_unhealthy_servers") or health.get("unhealthy_mcp_servers")
        )
        if h_mcp:
            lines.append(f"  MCP unhealthy: {h_mcp}")
        h_err = _fmt_breakdown_pairs(health.get("error_breakdown") or health.get("top_errors"))
        if h_err:
            lines.append(f"  Errors: {h_err}")
        h_ret = _fmt_breakdown_pairs(health.get("retry_breakdown") or health.get("top_retries"))
        if h_ret:
            lines.append(f"  Retries: {h_ret}")
        h_cache = _format_cache_breaks_line(health)
        if h_cache and not cache_line:
            lines.append(f"  {h_cache}")
        h_stale_teams = _format_quoted_name_list(health.get("stale_team_names"))
        if h_stale_teams:
            lines.append(f"  Stale teams: {h_stale_teams}")
        h_stale_skills = _format_quoted_name_list(health.get("stale_skill_names"))
        if h_stale_skills:
            lines.append(f"  Stale skills: {h_stale_skills}")

    return _format_insight_view(data, lead, *breakdowns, health=lines)


def _format_security_events(org_name: str, data: Mapping[str, Any]) -> str:
    lines = [f"Guard security events for {_org_label(org_name)}:"]
    lines.extend(_format_coverage(data))
    window_from = _safe_text(data.get("from") or "", cap=32)
    window_to = _safe_text(data.get("to") or "", cap=32)
    if window_from or window_to:
        lines.append(f"Window: {window_from or '?'}..{window_to or '?'}")

    summary = data.get("summary")
    if isinstance(summary, Mapping):
        parts = [f"{_safe_text(k, cap=48)}={v}" for k, v in list(summary.items())[:12]]
        if parts:
            lines.append("Summary: " + ", ".join(parts))

    breakdowns: list[_InsightRows] = []
    by_guardrail = data.get("by_guardrail")
    if isinstance(by_guardrail, list) and by_guardrail:
        guardrail_lines: list[str] = []
        for row in by_guardrail[:_MAX_DISPLAY_ROWS]:
            if not isinstance(row, Mapping):
                continue
            gid_text = _safe_text(row.get("guardrail_id"), cap=96)
            # Quote untrusted rule ids as JSON data so multi-word names stay inert.
            gid = json.dumps(gid_text, ensure_ascii=False) if gid_text else "unknown"
            guardrail_lines.append(
                f"- {gid}: blocks={_safe_count(row.get('blocks'))}, "
                f"asks={_safe_count(row.get('asks'))}, "
                f"errors={_safe_count(row.get('errors'))}, "
                f"total={_safe_count(row.get('total'))}"
            )
        if guardrail_lines:
            breakdowns.append(
                _InsightRows(
                    f"By guardrail ({len(by_guardrail)}):", guardrail_lines, len(by_guardrail)
                )
            )

    by_member = data.get("by_member")
    if isinstance(by_member, list) and by_member:
        member_lines: list[str] = []
        for row in by_member[:_MAX_DISPLAY_ROWS]:
            if not isinstance(row, Mapping):
                continue
            who_row = _member_label_from_row(row, fallback="unattributed")
            member_lines.append(
                f"- {who_row}: "
                f"credential_exposures={_safe_count(row.get('credential_exposures'))}, "
                f"guardrail_blocks={_safe_count(row.get('guardrail_blocks'))}, "
                f"guardrail_asks={_safe_count(row.get('guardrail_asks'))}, "
                f"excessive_guardrail_reports={_safe_count(row.get('excessive_guardrail_reports'))}"
            )
        if member_lines:
            breakdowns.append(
                _InsightRows(f"By member ({len(by_member)}):", member_lines, len(by_member))
            )

    event_rows: list[str] = []
    events = data.get("events")
    if isinstance(events, list) and events:
        for ev in events[:_MAX_DISPLAY_ROWS]:
            if not isinstance(ev, Mapping):
                continue
            etype = _safe_text(ev.get("event_type") or ev.get("kind") or "event", cap=64)
            sev = _safe_text(ev.get("severity") or "", cap=16)
            when = _safe_text(ev.get("occurred_at") or ev.get("day") or "", cap=32)
            if ev.get("source") == "agent_report":
                # This source has no identity join even under named admin
                # sharing. Don't format unexpected labels or a midnight time.
                event_day = when[:10] if re.fullmatch(r"\d{4}-\d{2}-\d{2}", when[:10]) else "?"
                event_rows.append(f"- [MEDIUM] excessive_guardrail on {event_day} (agent report)")
                continue
            who = _member_label_from_row(ev, fallback="unattributed")
            diag_bits: list[str] = []
            # Include guardrail_id/outcome/team_label/model_id from GuardSecurityEventView
            # so guardrail_block events identify which rule fired and where.
            # Quote untrusted free-text/rule labels as JSON data so multi-word values
            # cannot inject unquoted text into model-facing tool output.
            for fld, cap, quote in (
                ("guardrail_id", 96, True),
                ("outcome", 32, False),
                ("detection_category", 48, False),
                ("rule_source", 48, False),
                ("harness", 48, False),
                ("model_id", 96, False),
                ("team_label", 64, True),
                ("client_version", 48, False),
                ("guardrails_enabled", 48, False),
                ("critical_override", 48, False),
            ):
                val = ev.get(fld)
                if val is not None and val != "":
                    safe_val = _safe_text(val, cap=cap)
                    if safe_val:
                        rendered = json.dumps(safe_val, ensure_ascii=False) if quote else safe_val
                        diag_bits.append(f"{fld}={rendered}")
            line = f"- [{sev.upper() or 'INFO'}] {etype} at {when} (member={who})"
            if diag_bits:
                line += " | " + ", ".join(diag_bits)
            event_rows.append(line)
        result = _InsightRows("Events (server-supplied):", event_rows, len(events))
    elif data.get("events_truncated") is True:
        result = _InsightRows("Events: no rows returned in this partial scan.", [], 0)
    else:
        result = _InsightRows("Events: none in this window.", [], 0)

    return _format_insight_view(data, lines, *breakdowns, events=result)


def _format_usage_adoption(
    org_name: str, data: Mapping[str, Any], *, daily: _DailyPrices | None = None
) -> str:
    lines = [f"Guard usage & adoption for {_org_label(org_name)}:"]
    lines.extend(_format_coverage(data, label="Scan coverage"))
    prices = _UsagePrices(data, daily)
    window_from = _safe_text(data.get("from") or "", cap=32)
    window_to = _safe_text(data.get("to") or "", cap=32)
    if window_from or window_to:
        lines.append(f"Window: {window_from or '?'}..{window_to or '?'}")

    summary = data.get("summary")
    wait_line = None
    if isinstance(summary, Mapping):
        # Coverage comes late in the wire DTO. Keep it alongside the amount
        # even when the generic summary display is already full.
        parts = prices.summary_parts()
        parts.extend(_session_metrics(summary))
        skip_summary_keys = {
            *_SESSION_METRICS,
            "estimated_usd_cost",
            "unpriced_sessions",
            "billed_usd_cost",
            "subscription_usd_cost",
            "unattributed_usd_cost",
            "cache_break_breakdown",
            "cache_missed_tokens",
            "wait_observations",  # Even a malformed scalar must not be echoed.
        }
        for k, v in list(summary.items())[:24]:
            if k in skip_summary_keys or isinstance(v, (Mapping, list)):
                continue
            if k == "cache_hit_rate":
                parts.append(f"{k}={_fmt_ratio_pct(v)}")
            elif k == "guardrail_asks" and "wait_observations" in summary:
                parts.append(f"guardrail_asks={_diagnostic_count(v)} (warnings)")
            elif k in ("sessions", "active_members") or k.endswith("_sessions"):
                parts.append(f"{_safe_text(k, cap=48)}={_diagnostic_count(v)}")
            else:
                parts.append(f"{_safe_text(k, cap=48)}={_safe_text(v, cap=48)}")
        if parts:
            lines.append("Summary: " + ", ".join(parts))
        if wait_line := _format_wait_observations(summary):
            lines.append(wait_line)

    cache_line = _format_cache_breaks_line(data, summary if isinstance(summary, Mapping) else None)
    if cache_line:
        lines.append(cache_line)

    lead = lines
    breakdowns: list[_InsightRows] = []
    by_harness = data.get("by_harness")
    if isinstance(by_harness, list) and by_harness:
        lines = []
        breakdowns.append(_InsightRows("By harness:", lines, len(by_harness)))
        for row in by_harness[:_MAX_DISPLAY_ROWS]:
            if not isinstance(row, Mapping):
                continue
            harness = _safe_text(row.get("harness") or "unknown", cap=32)
            top_model = _safe_text(row.get("top_model") or "n/a", cap=96)
            lines.append(
                f"- {harness}: sessions={_row_count(row.get('sessions'))}, "
                f"members={_row_count(row.get('members'))}, "
                f"adoption={_fmt_pct_value(row.get('adoption_pct'))}, "
                f"top_model={top_model}, "
                f"cache_hit={_fmt_ratio_pct(row.get('cache_hit_rate'))}, "
                f"est_cost={prices.group_cost(row)}, "
                f"p50={_fmt_ms(row.get('median_duration_ms'))}{_session_suffix(row)}"
            )

    by_model = data.get("by_model")
    if isinstance(by_model, list) and by_model:
        # GuardUsageModelRow omits adoption_pct (only GuardUsageHarnessRow carries it),
        # so derive member adoption % from summary.active_members when absent.
        active_members = (
            _finite_number(summary.get("active_members")) if isinstance(summary, Mapping) else None
        )
        lines = []
        breakdowns.append(_InsightRows("By model:", lines, len(by_model)))
        for row in by_model[:_MAX_DISPLAY_ROWS]:
            if not isinstance(row, Mapping):
                continue
            prov = _safe_text(row.get("provider") or "", cap=32)
            model = _safe_text(row.get("model_id") or row.get("model") or "unknown", cap=96)
            label = f"{prov}/{model}" if prov and not model.startswith(f"{prov}/") else model
            raw_adoption = row.get("adoption_pct")
            if raw_adoption is not None:
                adoption_str = _fmt_pct_value(raw_adoption)
            else:
                adoption_str = _compute_member_adoption_pct(row.get("members"), active_members)
            model_line = (
                f"- {label}: sessions={_row_count(row.get('sessions'))}, "
                f"members={_row_count(row.get('members'))}, "
                f"adoption={adoption_str}, "
                f"cache_hit={_fmt_ratio_pct(row.get('cache_hit_rate'))}, "
                f"est_cost={prices.group_cost(row)}"
            )
            if row.get("median_duration_ms") is not None:
                p50 = _fmt_ms(row.get("median_duration_ms"))
                if p50 != "n/a":
                    model_line += f", p50={p50}"
            lines.append(model_line + _session_suffix(row))

    by_member = data.get("by_member")
    if isinstance(by_member, list) and by_member:
        lines = []
        breakdowns.append(_InsightRows(f"By member ({len(by_member)}):", lines, len(by_member)))
        for row in by_member[:_MAX_DISPLAY_ROWS]:
            if not isinstance(row, Mapping):
                continue
            name = _quoted_member_label(row.get("display_name"), row.get("email"))
            lines.append(
                f"- {name}: sessions={_row_count(row.get('sessions'))}, "
                f"top_harness={_safe_text(row.get('top_harness') or 'n/a', cap=32)}, "
                f"client_version={_safe_text(row.get('client_version') or 'n/a', cap=32)}, "
                f"last_active={_safe_text(row.get('last_active_at') or 'n/a', cap=32)}"
                f"{_session_suffix(row)}"
            )

    days = data.get("timeseries")
    if isinstance(days, list):
        lines = []
        for row in days[:_MAX_DISPLAY_ROWS]:
            if not isinstance(row, Mapping) or "dropped_sessions" not in row:
                continue
            day = row.get("day")
            if isinstance(day, str) and _DAY_RE.fullmatch(day):
                lines.append(
                    f"- {day}: sessions={_diagnostic_count(row.get('sessions'))}"
                    f"{_session_suffix(row)}"
                )
        if lines:
            breakdowns.append(_InsightRows("By day:", lines, len(days)))

    # Share the existing whole-row budget across rollups. Usage has no advisory
    # surface; don't start rendering unrecognized fields here.
    return _format_insight_view({}, lead, *breakdowns)


def _format_diagnostic_member_stats(m: Mapping[str, Any], *, compact: bool = False) -> str:
    harnesses = m.get("harnesses")
    h_str = (
        ",".join(_safe_text(h, cap=32) for h in harnesses[:4])
        if isinstance(harnesses, list) and harnesses
        else "n/a"
    )
    fields = [
        ("sessions", f"sessions={m.get('sessions', 0)}"),
        ("harnesses", f"harnesses=[{h_str}]"),
        (
            "client_version" if m.get("client_version") is not None else "client_version_behind",
            f"version={_safe_text(m.get('client_version') or 'n/a', cap=32)} "
            f"(behind={bool(m.get('client_version_behind'))})",
        ),
        ("top_model", f"top_model={_safe_text(m.get('top_model') or 'n/a', cap=96)}"),
        ("team_up_to_date", f"team_up_to_date={m.get('team_up_to_date')}"),
        ("stale_teams_count", f"stale_teams={m.get('stale_teams_count')}"),
        ("stale_skills_count", f"stale_skills={m.get('stale_skills_count')}"),
        ("guardrails_enabled", f"guardrails_enabled={m.get('guardrails_enabled')}"),
        (
            "guardrails_critical_override",
            f"critical_override={m.get('guardrails_critical_override')}",
        ),
        ("cache_hit_rate", f"cache_hit={_fmt_ratio_pct(m.get('cache_hit_rate'))}"),
        ("median_duration_ms", f"p50={_fmt_ms(m.get('median_duration_ms'))}"),
        ("total_errors", f"errors={m.get('total_errors', 0)}"),
        ("credential_exposures", f"exposures={m.get('credential_exposures', 0)}"),
    ]
    stats = [field for key, field in fields if not compact or m.get(key) is not None]
    return ", ".join([*stats, *_session_metrics(m)])


def _format_diagnostic_member_breakdowns(m: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    key_rows: list[str] = []
    if m_err := _fmt_breakdown_pairs(m.get("error_breakdown") or m.get("top_errors")):
        key_rows.append(f"  Errors: {m_err}")
    if m_cache := _format_cache_breaks_line(m):
        key_rows.append(f"  {m_cache}")

    lines: list[str] = []
    if m_mcp := _format_mcp_unhealthy_servers(
        m.get("mcp_unhealthy_servers") or m.get("unhealthy_mcp_servers")
    ):
        lines.append(f"  MCP unhealthy: {m_mcp}")
    if m_ret := _fmt_breakdown_pairs(m.get("retry_breakdown") or m.get("top_retries")):
        lines.append(f"  Retries: {m_ret}")
    m_stale_teams = _format_quoted_name_list(m.get("stale_team_names"))
    if m_stale_teams:
        lines.append(f"  Stale teams: {m_stale_teams}")
    m_stale_skills = _format_quoted_name_list(m.get("stale_skill_names"))
    if m_stale_skills:
        lines.append(f"  Stale skills: {m_stale_skills}")
    return key_rows, lines


def _pagination_hint(action: str, next_cursor: Any, *, suggest_narrowing: bool = True) -> str:
    """Continuation hint for a paged read; echoes only a strictly valid cursor (S-1)."""

    if is_valid_guard_cursor(next_cursor):
        return (
            f"More {action}: call again with the same filters plus "
            f"cursor={next_cursor} to read the next page."
        )
    hint = (
        f"More {action} exist, but the server's cursor was not in the expected format "
        "and was not printed."
    )
    # Diagnostics always append its own narrowing line next to this hint.
    return f"{hint} Narrow from_day/to_day to read older rows." if suggest_narrowing else hint


def _format_diagnostics(
    org_name: str, data: Mapping[str, Any], *, max_chars: int | None = None
) -> str:
    from local_operator.tools.builtin import TOOL_OUTPUT_LIMIT_CHARS

    # Stay within the existing tool body cap (smaller than the replay cap), so
    # stored text and the live provider see the same complete rows.
    budget = TOOL_OUTPUT_LIMIT_CHARS if max_chars is None else max_chars
    lines = [f"Guard diagnostics & advisories for {_org_label(org_name)}:"]
    lines.extend(_format_coverage(data))
    window_from = _safe_text(data.get("from") or "", cap=32)
    window_to = _safe_text(data.get("to") or "", cap=32)
    latest = _safe_text(data.get("latest_client_version") or "", cap=32)
    meta: list[str] = []
    if window_from or window_to:
        meta.append(f"window={window_from or '?'}..{window_to or '?'}")
    if latest:
        meta.append(f"latest_client_version={latest}")
    if meta:
        lines.append("Metadata: " + ", ".join(meta))

    coverage = lines.copy()
    summary = data.get("summary")
    summary_line = ""
    if isinstance(summary, Mapping):
        parts = _session_metrics(summary)
        parts.extend(
            f"{_safe_text(k, cap=48)}={v}"
            for k, v in list(summary.items())[:12]
            if k not in _SESSION_METRICS
        )
        if parts:
            summary_line = "Summary: " + ", ".join(parts)
            lines.append(summary_line)
    approval_lines = _format_work_safety_approval(data.get("work_safety_approval"))

    raw_members = data.get("members")
    returned = len(raw_members) if isinstance(raw_members, list) else 0
    returned_label = f"at least {returned}" if returned == _MAX_DETAIL_ITEMS else str(returned)
    members = (
        [m for m in raw_members[:_MAX_DISPLAY_ROWS] if isinstance(m, Mapping)]
        if isinstance(raw_members, list)
        else []
    )
    member_approvals = [
        _format_work_safety_approval(m.get("work_safety_approval"), indent="  ") for m in members
    ]
    has_approvals = bool(approval_lines) or any(member_approvals)
    if has_approvals:
        lines.append(_APPROVAL_GUIDANCE)
        lines.extend(approval_lines)
    assessed = summary.get("members_assessed") if isinstance(summary, Mapping) else None
    assessed_label = _diagnostic_count(assessed)
    total = _diagnostic_count(data.get("total_members"))

    def counts(displayed: int) -> str:
        return (
            f"Members: returned={returned_label}, assessed={assessed_label}, "
            f"displayed={displayed}, total={total}."
        )

    # The tool now continues the page with ``cursor``: point at the server's
    # next_cursor only when it passes the strict cursor grammar (S-1), and
    # report an unrecognized value without printing it.
    next_cursor = data.get("next_cursor")
    has_next_page = bool(next_cursor)
    paging = (
        _pagination_hint("diagnostics", next_cursor, suggest_narrowing=False)
        if has_next_page
        else ""
    )
    if paging:
        lines.append(paging)

    # Preserve the full view when it fits, including its local cohort counts.
    member_limited = "Some returned member rows are not displayed."
    narrow = "Narrow diagnostics with team, harness, an authorized account_id, or from_day/to_day."
    if returned > len(members):
        lines.append(member_limited)
    if has_next_page or returned > len(members):
        lines.append(narrow)
    org_advisories = _format_advisory_sections(data)
    names = [_quoted_member_label(m.get("display_name"), m.get("email")) for m in members]
    breakdowns = [_format_diagnostic_member_breakdowns(m) for m in members]
    member_advisories = [_format_advisory_sections(m, indent="  ") for m in members]
    full_members = (
        [
            f"- {name}: {_format_diagnostic_member_stats(m)}",
            *key_rows,
            *other_rows,
            *approval,
            *section,
        ]
        for m, name, (key_rows, other_rows), approval, section in zip(
            members, names, breakdowns, member_approvals, member_advisories, strict=True
        )
    )
    full = "\n".join(
        [*lines, counts(len(members)), *chain.from_iterable(full_members), *org_advisories]
    )
    if len(full.encode()) <= budget:
        return full

    # Reserve room for truthful, independent row and detail omission notices.
    limited = "Display limited."
    detail_limited = "Diagnostic detail omitted due to the output size limit."
    free = budget - len("\n".join([counts(len(members)), limited, member_limited, detail_limited]))
    if free < 0:
        for fallback in (f"{counts(0)}\n{limited}", counts(0), limited):
            if len(fallback) <= budget:
                return fallback
        return ""

    space = _InsightBudget(free)
    take = space.take

    detail_omitted = False

    def take_detail(target: list[str], row: str) -> None:
        nonlocal detail_omitted
        if row and not take(target, row):
            detail_omitted = True

    lead: list[str] = []
    for line in (*coverage, paging):
        take_detail(lead, line)

    def advisories(subject: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
        return [
            (kind, item)
            for kind in ("advisories", "handled_advisories")
            if isinstance(items := subject.get(kind), list)
            for item in items[:_MAX_DISPLAY_ROWS]
            if isinstance(item, Mapping)
        ]

    # Narrowing helps recover missing rows, not an oversized advisory. Reserve
    # the hint before admitting rows if the headings alone would overflow.
    member_headings = [f"Member {i}: {name}" for i, name in enumerate(names, 1)]
    row_hints: list[str] = []
    if (
        has_next_page
        or returned > len(members)
        or sum(len(row.encode()) + 1 for row in member_headings) > space.free
    ):
        take(row_hints, narrow)

    # Admit member labels first, then budget supplied stats separately. A
    # single oversize advisory must not hide the member's basic diagnostics.
    subjects: list[tuple[list[str], list[list[str]], list[tuple[str, Mapping[str, Any]]]]] = []
    displayed_members: list[tuple[int, list[str]]] = []
    detail_groups: list[list[str]] = []
    for i, (m, member_heading, section) in enumerate(
        zip(members, member_headings, member_advisories, strict=True)
    ):
        heading: list[str] = []
        if take(heading, member_heading):
            displayed_members.append((i, heading))
            subjects.append((heading, [], advisories(m)))
            if section:
                detail_groups.append([f"Member {i + 1} detail:", *section])
    org_rows: list[str] = []
    if (org_items := advisories(data)) and take(org_rows, "Org advisories (server-supplied):"):
        subjects.insert(0, (org_rows, [], org_items))
    if org_advisories:
        detail_groups.insert(0, ["Org advisory detail:", *org_advisories])

    # Preserve discovery before spending space on rich evidence. Show code,
    # title, severity and state rather than repeating the category label, and
    # take one header per subject per pass so no noisy subject owns the page.
    critical: list[tuple[list[str], Mapping[str, Any]]] = []
    high_cost: list[tuple[list[str], Mapping[str, Any]]] = []
    other_cost: list[tuple[list[str], Mapping[str, Any]]] = []
    remaining: list[tuple[list[str], Mapping[str, Any]]] = []
    for layer in zip_longest(*(items for _, _, items in subjects)):
        for (_, groups, _), entry in zip(subjects, layer, strict=True):
            if entry is None:
                continue
            kind, item = entry
            header = _format_advisory_header(item, "  ", compact=True)
            if kind == "handled_advisories":
                header += " (handled)"
            rows: list[str] = []
            if take(rows, header):
                groups.append(rows)
                severity = _safe_text(item.get("severity"), cap=16).lower()
                if severity == "critical":
                    critical.append((rows, item))
                elif item.get("code") in _COST_ADVISORY_CODES:
                    (high_cost if severity == "high" else other_cost).append((rows, item))
                else:
                    remaining.append((rows, item))

    # Charge critical findings and scoped comparisons before optional stats.
    # This only changes admission order; each block stays under its own subject.
    for rows, item in chain(critical, high_cost, other_cost):
        if hint := _format_advisory_handoff(item, compact=True):
            take_detail(rows, "    " + hint)
        for row in _compact_advisory(item):
            take_detail(rows, row)

    for i, heading in displayed_members:
        if stats := _format_diagnostic_member_stats(members[i], compact=True):
            take_detail(heading, f"  Stats: {stats}")

    handoff_indent = "    "
    handoffs = [_format_advisory_handoff(item) for _, item in remaining]
    actions = [_compact_advisory(item) for _, item in remaining]
    # Drop explanatory handoff context before it crowds out actionability.
    hint_size = sum(len(hint.encode()) + len(handoff_indent) + 1 for hint in handoffs if hint)
    if hint_size + sum(len(row.encode()) + 1 for block in actions for row in block) > space.free:
        handoffs = [_format_advisory_handoff(item, compact=True) for _, item in remaining]
    for (rows, _), handoff in zip(remaining, handoffs, strict=True):
        if handoff:
            take(rows, handoff_indent + handoff)

    # Spend what remains on breakdowns independently, so a large breakdown
    # cannot hide another member's advisory header or projected read selector.
    for i, heading in displayed_members:
        for row in breakdowns[i][0]:
            take_detail(heading, row)
    for i, heading in displayed_members:
        for row in breakdowns[i][1]:
            take_detail(heading, row)
    take_detail(lead, summary_line)
    # Keep critical findings and read hints ahead of approvals. A ratio must
    # never outlive its interpretation or its own coverage header on a busy page.
    if has_approvals:
        if take(lead, _APPROVAL_GUIDANCE):
            take_detail(lead, "\n".join(approval_lines))
            for i, heading in displayed_members:
                take_detail(heading, "\n".join(member_approvals[i]))
        else:
            detail_omitted = True
    for (rows, _), block in zip(remaining, actions, strict=True):
        for row in block:
            take(rows, row)

    details: list[str] = []
    # Keep each advisory section intact: cohort counts refer to exactly the
    # rows inside that section, not to the discovery headers above.
    for group in detail_groups:
        take_detail(details, "\n".join(group))
    displayed = len(displayed_members)
    compact = [*lead, counts(displayed)]
    if detail_omitted or displayed < returned:
        compact.append(limited)
    if displayed < returned:
        compact.append(member_limited)
    if detail_omitted:
        compact.append(detail_limited)
    compact.extend(row_hints)
    for heading, groups, _ in subjects:
        if heading is not org_rows or groups:
            compact.extend(heading)
            compact.extend(chain.from_iterable(groups))
    return "\n".join([*compact, *details])


def _diagnostic_count(value: Any) -> str:
    return str(value) if type(value) is int and 0 <= value < 2**63 else "unknown"


def _project_one_notification_rule(rule: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly project one notification rule to closed-enum/bounded fields.

    Uses an explicit allowlist rather than key denylisting so secret/webhook/token
    values and unknown server fields can never enter either prose or tool details.
    Matches agent-server's S-1 allowlisted summary DTO (which omits free-text
    ``name``, ``available_recipients``, and ``recipient_account_ids`` in favor of
    ``recipient_count``) while remaining backward-compatible with older servers
    that still send ``name`` or ``recipient_account_ids``.
    """

    raw_id = _safe_text(rule.get("id") or "", cap=64)
    rule_id = raw_id if _NOTIFICATION_RULE_ID_RE.fullmatch(raw_id) is not None else ""
    enabled = rule.get("enabled") is True

    raw_sev = _safe_text(rule.get("min_severity") or "", cap=24).lower()
    min_severity = raw_sev if raw_sev in _NOTIFICATION_RULE_SEVERITIES else "unknown"

    event_types: list[str] = []
    seen_events: set[str] = set()
    raw_events = rule.get("event_types")
    if isinstance(raw_events, list):
        for ev in raw_events:
            if not isinstance(ev, str):
                continue
            norm_ev = ev.strip().lower()
            if norm_ev in _NOTIFICATION_RULE_EVENT_TYPES and norm_ev not in seen_events:
                seen_events.add(norm_ev)
                event_types.append(norm_ev)

    channels: list[str] = []
    seen_channels: set[str] = set()
    raw_channels = rule.get("channels")
    if isinstance(raw_channels, list):
        for ch in raw_channels:
            if not isinstance(ch, str):
                continue
            norm_ch = ch.strip().lower()
            if norm_ch in _NOTIFICATION_RULE_CHANNELS and norm_ch not in seen_channels:
                seen_channels.add(norm_ch)
                channels.append(norm_ch)

    raw_scope = _safe_text(rule.get("recipient_scope") or "", cap=32).lower()
    recipient_scope = raw_scope if raw_scope in _NOTIFICATION_RULE_RECIPIENT_SCOPES else "unknown"

    from local_operator.guard.decisions import RULE_CLASSES

    guardrail_ids: list[str] = []
    seen_gids: set[str] = set()
    raw_gids = rule.get("guardrail_ids")
    if isinstance(raw_gids, list):
        for gid in raw_gids:
            if not isinstance(gid, str):
                continue
            if gid in RULE_CLASSES and gid not in seen_gids:
                seen_gids.add(gid)
                guardrail_ids.append(gid)
                if len(guardrail_ids) == len(RULE_CLASSES):
                    break

    raw_count = rule.get("recipient_count")
    raw_recipients = rule.get("recipient_account_ids")
    if type(raw_count) is int:
        recipient_count = max(0, min(raw_count, 100_000))
    elif isinstance(raw_recipients, list):
        recipient_count = min(len(raw_recipients), 100_000)
    else:
        recipient_count = 0

    return {
        "id": rule_id,
        "enabled": enabled,
        "min_severity": min_severity,
        "event_types": event_types,
        "channels": channels,
        "recipient_scope": recipient_scope,
        "guardrail_ids": guardrail_ids,
        "recipient_count": recipient_count,
    }


def _project_notification_rules(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Project raw ``GET /v1/guard/insights/notification-rules`` response via strict allowlist."""

    raw_rules = raw.get("rules")
    projected_rules: list[dict[str, Any]] = []
    if isinstance(raw_rules, list):
        for item in raw_rules[:100]:
            if isinstance(item, Mapping):
                projected_rules.append(_project_one_notification_rule(item))
    return {
        "rule_count": len(projected_rules),
        "enabled_count": sum(1 for rule in projected_rules if rule["enabled"]),
        "rules": projected_rules,
    }


def _format_notification_rules(org_name: str, data: Mapping[str, Any]) -> str:
    """Format strictly projected Guard security alert rules without exposing secrets/URLs."""

    lines = [f"Guard notification rules for {_org_label(org_name)}:"]
    raw_rules = data.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        lines.append("Rules: none configured.")
        return "\n".join(lines)

    # Normalize every rule defensively even if called directly without _project_notification_rules.
    rules: list[dict[str, Any]] = []
    for item in raw_rules[:_MAX_DISPLAY_ROWS]:
        if not isinstance(item, Mapping):
            continue
        rules.append(_project_one_notification_rule(item))

    raw_total = data.get("rule_count")
    total_count = raw_total if type(raw_total) is int and raw_total >= len(rules) else len(rules)
    raw_enabled = data.get("enabled_count")
    enabled_count = (
        raw_enabled
        if type(raw_enabled) is int and 0 <= raw_enabled <= total_count
        else sum(1 for r in rules if r["enabled"])
    )
    lines.append(f"Rules ({total_count} total, {enabled_count} enabled):")
    for rule in rules:
        status_tag = "ENABLED" if rule["enabled"] else "DISABLED"
        bits: list[str] = [
            f"min_severity={rule['min_severity']}",
        ]
        if rule["event_types"]:
            bits.append("events=[" + ",".join(rule["event_types"]) + "]")
        if rule["channels"]:
            bits.append("channels=[" + ", ".join(rule["channels"]) + "]")
        bits.append(f"recipient_scope={rule['recipient_scope']}")
        if rule["recipient_count"] > 0:
            bits.append(f"recipients={rule['recipient_count']}")
        if rule["guardrail_ids"]:
            gids_q = ", ".join(
                json.dumps(gid, ensure_ascii=False) for gid in rule["guardrail_ids"][:10]
            )
            bits.append(f"guardrails=[{gids_q}]")
        header = rule["id"] or "rule"
        lines.append(f"- [{status_tag}] {header} (" + ", ".join(bits) + ")")
    return "\n".join(lines)


def _format_traces(
    org_name: str,
    data: Mapping[str, Any],
    *,
    requested_limit: int | None = None,
) -> str:
    lead = [f"Guard traces for {_org_label(org_name)}:"]
    # Rendered after the rows: a continuation hint only for a cursor that passes
    # the strict grammar, otherwise a safe "more rows" notice without the token.
    next_cursor = data.get("next_cursor")
    hint = [_pagination_hint("traces", next_cursor)] if next_cursor else []
    notes: list[str] = []
    if requested_limit is not None and requested_limit > _TRACES_PAGE_LIMIT:
        # The dispatcher caps the page sent to the server at _TRACES_PAGE_LIMIT:
        # the server pages by the limit it receives, so a page its cursor moves
        # past must render whole or rows between pages become unreachable.
        notes.append(
            f"Note: native guard returns up to {_TRACES_PAGE_LIMIT} traces per page "
            "to fit the output size limit; follow cursor= to read every row without skipping."
        )
    footer = [*notes, *hint]
    traces = data.get("traces")
    if isinstance(traces, list) and traces:
        rows: list[str] = []
        for tr in traces:
            if not isinstance(tr, Mapping):
                continue
            day = _safe_text(tr.get("day") or "", cap=16)
            harness = _safe_text(tr.get("harness") or "unknown", cap=32)
            prov = _safe_text(tr.get("provider") or "", cap=32)
            raw_model = _safe_text(tr.get("model_id") or tr.get("model") or "", cap=96)
            if raw_model:
                model = (
                    f"{prov}/{raw_model}"
                    if prov and not raw_model.startswith(f"{prov}/")
                    else raw_model
                )
            else:
                # Match the server `By model` bucket (`<provider>/unknown`) so
                # a provider-only label cannot read as a model named `kimi`.
                model = f"{prov}/unknown" if prov else "unknown/unknown"
            effort = _safe_text(tr.get("effort") or "", cap=16)
            outcome = _safe_text(tr.get("outcome") or "", cap=24)
            member = _member_label_from_row(tr, fallback="")
            team = _safe_text(tr.get("team_label") or "", cap=64)
            # GuardTraceView returns total_ms; fall back to duration_ms for legacy payloads.
            duration_ms = (
                tr.get("total_ms") if tr.get("total_ms") is not None else tr.get("duration_ms")
            )
            parts = [f"harness={harness}", f"model={model}"]
            if effort:
                parts.append(f"effort={effort}")
            if member:
                parts.append(f"member={member}")
            if team:
                parts.append(f"team={json.dumps(team, ensure_ascii=False)}")
            parts.append(f"outcome={outcome}")
            parts.append(f"duration={_fmt_ms(duration_ms)}")
            parts.append(f"in={_safe_count(tr.get('input_tokens'))}")
            parts.append(f"out={_safe_count(tr.get('output_tokens'))}")
            cache_hit_val = tr.get("cache_hit_rate")
            if cache_hit_val is not None:
                cache_hit = _fmt_ratio_pct(cache_hit_val)
                if cache_hit != "n/a":
                    parts.append(f"cache_hit={cache_hit}")
            # Trace detail omits zero estimates and has no coverage count.
            # Do not infer a price from aggregate counts or a funding mode.
            est = _finite_number(tr.get("estimated_usd_cost"))
            is_local = tr.get("billing_mode") == "local"
            if est is not None and est <= 0 and not is_local:
                parts.append("est_cost=unknown")
            elif est is not None and est >= 0:
                parts.append(f"est_cost={_fmt_cost_with_split(tr)}")
            raw_billing = _safe_text(tr.get("billing_mode") or "", cap=24)
            if raw_billing:
                billing_disp = (
                    raw_billing
                    if raw_billing in _SAFE_BILLING_MODES
                    else json.dumps(raw_billing, ensure_ascii=False)
                )
                parts.append(f"billing={billing_disp}")
            tr_cache = _fmt_breakdown_pairs(tr.get("cache_break_breakdown"), max_items=4)
            if tr_cache:
                parts.append(f"cache_breaks=[{tr_cache}]")
            tr_missed = _finite_number(tr.get("cache_missed_tokens"))
            if tr_missed is not None and tr_missed > 0:
                parts.append(f"cache_missed={_safe_count(tr_missed)}")
            parts.append(f"errors={_safe_count(tr.get('error_count'))}")
            if "retry_count" in tr:
                parts.append(f"retries={_diagnostic_count(tr['retry_count'])}")
            blocks_num = _finite_number(tr.get("guardrail_blocks"))
            if blocks_num is not None and blocks_num > 0:
                blocks_int = int(blocks_num)
                if blocks_int > 0:
                    parts.append(f"blocks={blocks_int}")
            # Append the missing-price marker without splitting legacy trace counters.
            if est is None and not is_local:
                parts.append("est_cost=unknown")
            rows.append(f"- {day} | " + ", ".join(parts))
        # Keep each trace and its counters together; only project trace fields.
        heading = f"Traces ({len(traces)}):"
        section = _InsightRows(heading, rows, len(traces))
        text = _format_insight_view({}, lead, section, footer=footer)
        if section.truncated and len(section.shown) < len(rows):
            # Belt and braces: an adversarially wide (multibyte) page can still
            # overflow the byte cap even at the page limit. The server cursor
            # points past every row it returned, so printing it would skip the
            # rows the display omitted. Ask for a smaller page instead: the
            # server pages by the limit it receives, so the same cursor with a
            # smaller limit returns rows that fit along with their next cursor.
            # The suggested limit is the largest page that still renders whole
            # WITH a worst-case continuation hint reserved, so the re-run always
            # makes forward progress (a page that fits only without its cursor
            # would re-print this same hint forever). The normal page-size note
            # is dropped with the cursor it refers to.
            worst_hint = _pagination_hint("traces", "a" * 510 + ".b")
            safe_limit = 0
            for candidate in range(min(len(rows), _TRACES_PAGE_LIMIT), 0, -1):
                trial = _InsightRows(f"Traces ({candidate}):", rows[:candidate], candidate)
                _format_insight_view({}, lead, trial, footer=[worst_hint])
                if not trial.truncated:
                    safe_limit = candidate
                    break
            if safe_limit:
                recovery = (
                    f"Display limit hit: re-run the same filters with limit={safe_limit} "
                    "(same cursor, if any) to read every row without skipping."
                )
                section = _InsightRows(heading, rows[:safe_limit], len(traces))
                return _format_insight_view({}, lead, section, footer=[recovery])
            terminal = (
                "Display limit hit before any row fit with a page cursor: narrow "
                "from_day/to_day or other filters, request a smaller limit, or review "
                "Guard in Console."
            )
            section = _InsightRows(heading, rows, len(traces))
            return _format_insight_view({}, lead, section, footer=[terminal])
        return text
    return "\n".join([*lead, "Traces: none in this window.", *footer])


def _confined_diagnosis(tool_call_id: str, action: str) -> ToolResult:
    from local_operator.tools.builtin import _error

    source = "ask history and guidance" if action == "diagnose_asks" else "heavy-job history"
    return _error(
        tool_call_id,
        TOOL_NAME,
        f"{action} is disabled inside a confined session because it inspects "
        f"host-level {source} outside the confined workspace.",
        details={"action": action, "code": "guard_confined_session"},
    )


async def execute_guard(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None = None,
    on_update: Any = None,
    context: ToolContext | None = None,
) -> ToolResult:
    from local_operator.tools.builtin import _error, _validation_error
    from local_operator.tools.confinement import confinement_of

    del signal, on_update
    if args.get("action") == "report_false_positive":
        # Even validation errors must not disclose whether a selector, scope or
        # grant exists. Never let this write fall through to the manual draft.
        from local_operator.guard.work_friction import submit
        from local_operator.tools.builtin import _text

        outcome = "Not submitted."
        if set(args) == {"action", "block"} and isinstance(args["block"], str):
            outcome = await submit(context, args["block"])
        return _text(tool_call_id, TOOL_NAME, outcome)
    session_cwd: str | None = (
        context.cwd
        if context is not None and isinstance(getattr(context, "cwd", None), str) and context.cwd
        else None
    )
    confined = confinement_of(context) is not None
    try:
        params = GuardParams(**args)
    except ValidationError as exc:
        return _validation_error(tool_call_id, TOOL_NAME, exc)

    if confined and params.action in ("diagnose_asks", "diagnose_queue"):
        return _confined_diagnosis(tool_call_id, params.action)

    from local_operator.guard import surface

    root = _config_dir()
    # Re-checked per call: the schema was built at session start, and a member
    # whose org left Team since then must not keep a working tool.
    if root is None or not surface.guard_available(root):
        return _error(tool_call_id, TOOL_NAME, "Radient Guard is not available for this account.")

    from local_operator.guard.consent import GuardConsentRefused
    from local_operator.guard.reports import GuardReportRefused

    try:
        # Run off the session event loop: eligibility.person_client resolves OAuth via
        # asyncio.run (which raises RuntimeError on a running loop) and the Guard HTTP
        # client performs blocking I/O. asyncio.to_thread keeps the session/TUI loop
        # unblocked and preserves ContextVar state (e.g., _ACTIVE_SESSION) via
        # contextvars.copy_context().
        return await asyncio.to_thread(
            _execute, tool_call_id, params, root, cwd=session_cwd, confined=confined
        )
    except (GuardConsentRefused, GuardReportRefused) as exc:
        damaged = exc.code.endswith("_damaged")
        return _error(
            tool_call_id,
            TOOL_NAME,
            (
                "Radient Guard's local store on this computer can't be read right now; "
                "nothing was drafted or sent."
                if damaged
                else str(exc)
            ),
            details={"action": params.action, "code": exc.code},
        )


def _resolve_transport(root: Path) -> Any:
    from local_operator.guard import consent as _consent

    return _consent.default_transport(root)


def _call_insights_api(
    tool_call_id: str,
    *,
    action: str,
    tenant: str,
    org_name: str,
    root: Path,
    caller: Any,
    formatter: Any,
    projector: Any = None,
    read: GuardParams | None = None,
    has_extended_security_filters: bool = False,
) -> ToolResult:
    from local_operator.tools.builtin import _error, _text

    client = _resolve_transport(root)
    if client is None:
        signed_out_msg = (
            f"Sign in to Radient to update Guard advisory state for {_org_label(org_name)}."
            if action == "update_advisory"
            else f"Sign in to Radient to query Guard {action} for {_org_label(org_name)}."
        )
        return _error(
            tool_call_id,
            TOOL_NAME,
            signed_out_msg,
            details={"action": action, "tenant": tenant, "code": "guard_signed_out"},
        )
    try:
        raw = caller(client)
    except Exception as exc:  # noqa: BLE001 -- S-7: never interpolate raw exception text
        status_code = getattr(exc, "status_code", None)
        raw_code = str(getattr(exc, "code", "") or "")
        code = _safe_text(raw_code or "guard_insights_unavailable", cap=64)
        # Degrade cleanly against older agent-server versions lacking the native
        # notification-rules or advisory-state routes (404 without a Guard domain
        # error code) or the expanded security-events query grammar (never silently
        # dropping filters).
        if (
            action == "notification_rules"
            and status_code == 404
            and raw_code not in {"guard_tenant_not_found", "guard_not_available"}
        ):
            return _error(
                tool_call_id,
                TOOL_NAME,
                "Guard notification rules are not supported by this server version yet.",
                details={"action": action, "tenant": tenant, "code": "guard_unsupported_server"},
            )
        if action == "update_advisory" and status_code == 404 and not raw_code.startswith("guard_"):
            return _error(
                tool_call_id,
                TOOL_NAME,
                "Guard advisory triage updates are not supported by this server version yet.",
                details={"action": action, "tenant": tenant, "code": "guard_unsupported_server"},
            )
        if (
            action == "advisory_history"
            and status_code == 404
            and not raw_code.startswith("guard_")
        ):
            return _error(
                tool_call_id,
                TOOL_NAME,
                "Guard advisory history is not supported by this server version yet.",
                details={"action": action, "tenant": tenant, "code": "guard_unsupported_server"},
            )
        if (
            action == "security_events"
            and has_extended_security_filters
            and raw_code in {"guard_invalid_request", "guard_invalid_param"}
        ):
            return _error(
                tool_call_id,
                TOOL_NAME,
                "Guard security_events rejected the harness/team/model filter on this server "
                f"version ({code}); upgrade the server or retry without those filters.",
                details={"action": action, "tenant": tenant, "code": code},
            )
        err_msg = (
            f"Could not update Guard advisory state for {_org_label(org_name)} right now ({code})."
            if action == "update_advisory"
            else f"Could not read Guard {action} for {_org_label(org_name)} right now ({code})."
        )
        return _error(
            tool_call_id,
            TOOL_NAME,
            err_msg,
            details={"action": action, "tenant": tenant, "code": code},
        )
    if not isinstance(raw, Mapping) or (
        read is not None and raw.get("tenant_id", tenant) != tenant
    ):
        return _error(
            tool_call_id,
            TOOL_NAME,
            f"Radient returned an invalid Guard {action} response.",
            details={"action": action, "tenant": tenant, "code": "guard_insights_invalid"},
        )
    # The detail cap is shorter than a valid usage window. Only pass checked
    # totals across it; the formatter and tool details still get sanitized rows.
    if action == "usage_adoption" and "timeseries" in raw:
        formatter = partial(formatter, daily=_daily_prices(raw["timeseries"]))
    sanitized = (
        projector(raw) if projector is not None else _sanitize_data(raw, tenant=tenant, read=read)
    )
    return _text(
        tool_call_id,
        TOOL_NAME,
        formatter(org_name, sanitized),
        details={"action": action, "tenant": tenant, "data": sanitized},
    )


def _handle_diagnose_asks(
    tool_call_id: str,
    params: GuardParams,
    root: Path,
    *,
    cwd: str | None = None,
    confined: bool = False,
) -> ToolResult:
    """Run the 100% local offline ask & guidance-poisoning diagnostic (zero network)."""

    from local_operator.guard import ask_diagnosis
    from local_operator.tools.builtin import _error, _text

    if confined:
        return _confined_diagnosis(tool_call_id, params.action)

    resolved_repo_path: str | None = None
    if params.repo_path is not None:
        candidate = Path(params.repo_path).expanduser()
        # Anchor relative repo_path against the session cwd rather than process os.getcwd().
        if not candidate.is_absolute() and cwd:
            candidate = Path(cwd).expanduser() / candidate
        if not candidate.is_dir():
            return _error(
                tool_call_id,
                TOOL_NAME,
                "repo_path does not exist or is not a directory: "
                f"{json.dumps(_safe_text(params.repo_path, cap=240), ensure_ascii=False)}",
                details={"action": "diagnose_asks", "code": "guard_invalid_repo_path"},
            )
        resolved_repo_path = str(candidate.resolve(strict=False))

    days = params.days if params.days is not None else ask_diagnosis.DEFAULT_DAYS
    report = ask_diagnosis.diagnose_asks(
        root,
        days=days,
        repo_path=resolved_repo_path,
        team=params.team,
        cwd=cwd,
    )
    rendered = ask_diagnosis.format_diagnosis_markdown(report)
    overall = report.history.overall
    return _text(
        tool_call_id,
        TOOL_NAME,
        rendered,
        details={
            "action": "diagnose_asks",
            "days": report.days,
            "sessions_scanned": report.sessions_scanned,
            "sessions_with_asks": report.sessions_with_asks,
            "files_scanned": report.files_scanned,
            "total_findings": report.total_findings,
            "friction_asks": overall.friction_asks,
            "legitimate_gates_excluded": overall.legitimate_gates,
            "secret_asks_excluded": overall.secret_asks_excluded,
        },
    )


def _local_judge_outcomes(root: Path) -> tuple[str, dict[str, Any]] | None:
    """THIS device's guardrail-judge section and counts, or ``None`` if unreadable."""
    try:
        from local_operator.guardrails import judge_outcomes

        data = judge_outcomes.summary(root)
        return judge_outcomes.format_summary(data), data
    except Exception:  # noqa: BLE001 -- local counts are optional diagnostics
        logger.debug("guard judge outcome summary unavailable")
        return None


def _with_local_judge_outcomes(
    result: ToolResult, root: Path, local: tuple[str, dict[str, Any]] | None = None
) -> ToolResult:
    """Append THIS device's guardrail-judge counts to a ``diagnostics`` result.

    Local and read-only (``guardrails/judge_outcomes.py``): outcome, latency, model
    and off-contract shape counts, never brief or answer text. Appended to the
    org reply, or to its error when the server is unreachable or signed out,
    because the counts do not depend on the server. Never sent anywhere; an
    unreadable store leaves the result untouched. ``local`` is the section the
    caller already read (and reserved room for); ``None`` reads it here.
    """
    from local_operator.harness.types import TextContent

    if local is None:
        local = _local_judge_outcomes(root)
    if local is None:
        return result
    section, data = local
    content = list(result.content)
    if content and isinstance(content[0], TextContent):
        content[0] = TextContent(text=f"{content[0].text}\n\n{section}")
    else:
        content.insert(0, TextContent(text=section))
    details = dict(result.details or {})
    details["local_judge_outcomes"] = data
    return result.model_copy(update={"content": content, "details": details})


def _execute(
    tool_call_id: str,
    params: GuardParams,
    root: Path,
    *,
    cwd: str | None = None,
    confined: bool = False,
) -> ToolResult:
    from local_operator.guard import surface
    from local_operator.tools.builtin import _error, _text

    if params.action == "diagnose_asks":
        return _handle_diagnose_asks(tool_call_id, params, root, cwd=cwd, confined=confined)

    if params.action == "diagnose_queue":
        if confined:
            return _confined_diagnosis(tool_call_id, params.action)
        from dataclasses import asdict

        from local_operator.guard.queue_pressure import diagnose_queue

        report = diagnose_queue(root)
        return _text(
            tool_call_id,
            TOOL_NAME,
            report.render(),
            details={"action": params.action, **asdict(report)},
        )

    if params.action in ADMIN_ACTIONS:
        admins = surface.guard_insights_tenants(root)
        if not admins:
            return _error(
                tool_call_id,
                TOOL_NAME,
                f"{params.action} is for org owners and admins on Radient Team.",
                details={"action": params.action, "code": "guard_insights_role"},
            )
        picked = _pick_tenant(params.tenant, admins)
        if isinstance(picked, str):
            return _error(tool_call_id, TOOL_NAME, picked)
        tenant, name = picked

        if params.action == "open_insights":
            try:
                receipt = surface.request_insights_receipt(root, tenant)
            except surface.GuardInsightsRefused as exc:
                # S-7: never interpolate raw exception text; exc.message is closed.
                return _error(
                    tool_call_id,
                    TOOL_NAME,
                    f"Could not open Guard insights for {_org_label(name)} right now "
                    f"({exc.code}).",
                    details={"action": "open_insights", "tenant": tenant, "code": exc.code},
                )
            url = receipt["url"]
            return _text(
                tool_call_id,
                TOOL_NAME,
                f"Guard insights for {_org_label(name)} are in Console: {url}\n"
                "Give the user this short-lived handoff link. "
                "Figures are shown there only, after sign-in.",
                details={
                    "action": "open_insights",
                    "tenant": tenant,
                    "url": url,
                    "receipt_id": receipt["receipt_id"],
                    "expires_at": receipt["expires_at"],
                },
            )

        if params.action == "security_events":
            return _call_insights_api(
                tool_call_id,
                action="security_events",
                tenant=tenant,
                org_name=name,
                root=root,
                caller=lambda client: client.get_guard_insights_security_events(
                    tenant,
                    from_day=params.from_day,
                    to_day=params.to_day,
                    event_type=params.event_type,
                    severity=params.severity,
                    guardrail_id=params.guardrail_id,
                    account_id=params.account_id,
                    harness=params.harness,
                    team=params.team,
                    model=params.model,
                    limit=params.limit,
                ),
                formatter=_format_security_events,
                read=params,
                has_extended_security_filters=bool(params.harness or params.team or params.model),
            )

        if params.action == "notification_rules":
            return _call_insights_api(
                tool_call_id,
                action="notification_rules",
                tenant=tenant,
                org_name=name,
                root=root,
                caller=lambda client: client.get_guard_insights_notification_rules(tenant),
                formatter=_format_notification_rules,
                projector=_project_notification_rules,
            )

        if params.action == "usage_adoption":
            return _call_insights_api(
                tool_call_id,
                action="usage_adoption",
                tenant=tenant,
                org_name=name,
                root=root,
                caller=lambda client: client.get_guard_insights_usage(
                    tenant,
                    from_day=params.from_day,
                    to_day=params.to_day,
                    account_id=params.account_id,
                    model=params.model,
                    provider=params.provider,
                    harness=params.harness,
                    effort=params.effort,
                    team=params.team,
                    workflow_class=params.workflow_class,
                ),
                formatter=_format_usage_adoption,
            )

        if params.action == "diagnostics":
            from local_operator.tools.builtin import TOOL_OUTPUT_LIMIT_CHARS

            # ``_format_diagnostics`` fills the tool body cap so stored and
            # replayed text match (no "characters elided on replay"). The local
            # counts are appended after it, so their bytes (plus the blank-line
            # join) come out of that same cap rather than spilling past it. The
            # section is bounded (16 model lines, 96-char labels), so the org
            # rows always keep most of the budget.
            local = _local_judge_outcomes(root)
            reserve = len(local[0].encode()) + 2 if local is not None else 0
            return _with_local_judge_outcomes(
                _call_insights_api(
                    tool_call_id,
                    action="diagnostics",
                    tenant=tenant,
                    org_name=name,
                    root=root,
                    caller=lambda client: client.get_guard_insights_diagnostics(
                        tenant,
                        from_day=params.from_day,
                        to_day=params.to_day,
                        account_id=params.account_id,
                        harness=params.harness,
                        team=params.team,
                        cursor=params.cursor,
                    ),
                    formatter=partial(
                        _format_diagnostics, max_chars=TOOL_OUTPUT_LIMIT_CHARS - reserve
                    ),
                    read=params,
                ),
                root,
                local,
            )

        # traces
        # The server pages by the ``limit`` it receives. Cap the page sent to it
        # at _TRACES_PAGE_LIMIT so the whole page renders within the output cap;
        # a larger requested limit stays accepted and only shrinks the page, so
        # the printed cursor always lines up with the rows shown.
        effective_limit = (
            _TRACES_PAGE_LIMIT if params.limit is None else min(params.limit, _TRACES_PAGE_LIMIT)
        )
        return _call_insights_api(
            tool_call_id,
            action="traces",
            tenant=tenant,
            org_name=name,
            root=root,
            caller=lambda client: client.get_guard_insights_traces(
                tenant,
                from_day=params.from_day,
                to_day=params.to_day,
                account_id=params.account_id,
                model=params.model,
                provider=params.provider,
                harness=params.harness,
                effort=params.effort,
                team=params.team,
                workflow_class=params.workflow_class,
                outcome=params.outcome,
                limit=effective_limit,
                cursor=params.cursor,
            ),
            formatter=partial(_format_traces, requested_limit=params.limit),
        )

    states = surface.org_states(root)
    if params.action == "status":
        if not states:
            return _text(tool_call_id, TOOL_NAME, "No Guard org has asked this member to share.")
        lines = [_status_line(state) for state in states]
        prompts = (surface.STATE_WAITING, surface.STATE_SHARING_PENDING, surface.STATE_WILL_ASK)
        if any(s.state in prompts for s in states):
            lines.append(
                "Only the user can choose: Terminal /guard or Desktop Settings → Radient account "
                "→ Radient Guard (not Mesh Approvals). Never activate sharing for them."
            )
        return _text(
            tool_call_id,
            TOOL_NAME,
            "\n".join(lines),
            details={
                "action": "status",
                "orgs": [
                    {"tenant": s.tenant, "state": s.state, "reason": s.reason} for s in states
                ],
            },
        )

    if params.action == "my_insights":
        candidates = [(s.tenant, s.org) for s in states]
        if not candidates:
            candidates = [(o.tenant_id, o.tenant_name) for o in surface._team_orgs(root)]
        picked = _pick_tenant(params.tenant, candidates)
        if isinstance(picked, str):
            return _error(tool_call_id, TOOL_NAME, picked)
        tenant, name = picked
        return _call_insights_api(
            tool_call_id,
            action="my_insights",
            tenant=tenant,
            org_name=name,
            root=root,
            caller=lambda client: client.get_guard_me_insights(
                tenant,
                from_day=params.from_day,
                to_day=params.to_day,
                workflow_class=params.workflow_class,
            ),
            formatter=_format_my_insights,
            read=params,
        )

    if params.action == "advisory_history":
        if params.scope == "me":
            candidates = [(s.tenant, s.org) for s in states]
            if not candidates:
                candidates = [(o.tenant_id, o.tenant_name) for o in surface._team_orgs(root)]
            picked = _pick_tenant(params.tenant, candidates)
            if isinstance(picked, str):
                return _error(tool_call_id, TOOL_NAME, picked)
            tenant, name = picked
            return _call_insights_api(
                tool_call_id,
                action="advisory_history",
                tenant=tenant,
                org_name=name,
                root=root,
                caller=lambda client: client.get_guard_me_advisory_history(
                    tenant,
                    status=params.status,
                    advisory_code=params.advisory_code,
                    limit=params.limit,
                ),
                formatter=lambda org, data: _format_advisory_history(org, data, personal=True),
            )
        # scope in ("org", "member") or omitted -> admin insights route; re-check
        # admin role at call time against cached Team memberships so a regular
        # member cannot reach org or other-member history routes.
        admins = surface.guard_insights_tenants(root)
        if not admins:
            return _error(
                tool_call_id,
                TOOL_NAME,
                "Org and member advisory history is for org owners and admins on Radient Team. "
                "Pass scope='me' to view your own personal advisory history.",
                details={"action": "advisory_history", "code": "guard_insights_role"},
            )
        picked = _pick_tenant(params.tenant, admins)
        if isinstance(picked, str):
            return _error(tool_call_id, TOOL_NAME, picked)
        tenant, name = picked
        return _call_insights_api(
            tool_call_id,
            action="advisory_history",
            tenant=tenant,
            org_name=name,
            root=root,
            caller=lambda client: client.get_guard_insights_advisory_history(
                tenant,
                scope=params.scope,
                status=params.status,
                advisory_code=params.advisory_code,
                target_account_id=params.account_id,
                limit=params.limit,
            ),
            formatter=_format_advisory_history,
        )

    if params.action == "update_advisory":
        eff_scope = params.resolved_advisory_scope()
        assert params.advisory_code is not None and params.status is not None
        advisory_code = params.advisory_code
        advisory_status = params.status
        if eff_scope in ("org", "member"):
            # Re-check admin role at call time against cached Team memberships so a
            # regular member cannot reach org or other-member triage routes.
            admins = surface.guard_insights_tenants(root)
            if not admins:
                return _error(
                    tool_call_id,
                    TOOL_NAME,
                    "Updating org or member advisories is for org owners and admins on "
                    "Radient Team. Pass scope='me' with a personal advisory code to update "
                    "your own advisory.",
                    details={"action": "update_advisory", "code": "guard_insights_role"},
                )
            picked = _pick_tenant(params.tenant, admins)
            if isinstance(picked, str):
                return _error(tool_call_id, TOOL_NAME, picked)
            tenant, name = picked
            return _call_insights_api(
                tool_call_id,
                action="update_advisory",
                tenant=tenant,
                org_name=name,
                root=root,
                caller=lambda client: client.update_guard_insights_advisory_state(
                    tenant,
                    scope=eff_scope,
                    advisory_code=advisory_code,
                    status=advisory_status,
                    target_account_id=params.account_id if eff_scope == "member" else None,
                    note=params.note,
                    snooze_days=params.snooze_days,
                ),
                formatter=_format_advisory_state_update,
            )
        candidates = [(s.tenant, s.org) for s in states]
        if not candidates:
            candidates = [(o.tenant_id, o.tenant_name) for o in surface._team_orgs(root)]
        picked = _pick_tenant(params.tenant, candidates)
        if isinstance(picked, str):
            return _error(tool_call_id, TOOL_NAME, picked)
        tenant, name = picked
        return _call_insights_api(
            tool_call_id,
            action="update_advisory",
            tenant=tenant,
            org_name=name,
            root=root,
            caller=lambda client: client.update_guard_me_advisory_state(
                tenant,
                advisory_code=advisory_code,
                status=advisory_status,
                note=params.note,
                snooze_days=params.snooze_days,
            ),
            formatter=_format_advisory_state_update,
        )

    # report_draft
    # MAJOR-6: block agent-created report drafts from unshared, private, or
    # temporary sessions. (Deliberate settings-only reports in `/guard work`
    # remain independently available to the user.)
    from local_operator.guard import work_runtime as _wr

    active_session = _wr.current_work_session()
    if active_session is not None:
        if not _wr.is_session_guard_eligible(active_session[0], active_session[1]):
            return _error(
                tool_call_id,
                TOOL_NAME,
                "Cannot draft a Guard report inside an unshared or private session. "
                "The user can still send a deliberate one-shot report directly from /guard work.",
                details={"action": "report_draft", "code": "guard_report_unshared_session"},
            )
    if params.kind is None:
        return _error(
            tool_call_id,
            TOOL_NAME,
            "report_draft needs kind: credential_exposure, excessive_guardrail, "
            "unnecessary_blocking or other.",
        )
    picked = _pick_tenant(params.tenant, [(s.tenant, s.org) for s in states])
    if isinstance(picked, str):
        return _error(tool_call_id, TOOL_NAME, picked)
    tenant, name = picked
    from local_operator.guard.reports import GuardReports

    draft, created = GuardReports(root).draft(
        tenant,
        params.kind,
        detection_category=params.detection_category,
        rule_source=params.rule_source,
        friction_kind=params.friction_kind,
    )
    if params.kind == "unnecessary_blocking" and draft.friction_kind and active_session is not None:
        _wr.observe_friction_self_report(
            active_session[0],
            active_session[1],
            friction_kind=draft.friction_kind,
        )
    lead = "Drafted" if created else "Already drafted"
    details: dict[str, Any] = {
        "action": "report_draft",
        "tenant": tenant,
        "kind": params.kind,
        "draft_id": draft.id,
        "sent": False,
    }
    if draft.detection_category:
        details["detection_category"] = draft.detection_category
    if draft.rule_source:
        details["rule_source"] = draft.rule_source
    if draft.friction_kind:
        details["friction_kind"] = draft.friction_kind
    return _text(
        tool_call_id,
        TOOL_NAME,
        f"{lead} a {params.kind} report for {_org_label(name)}. NOT sent: the user sends or "
        "discards it in /guard. Tell them so; do not include the credential or any "
        "detail anywhere.",
        details=details,
    )


#: Plain reasons for a paused state (copy round 1, C7): §15.4' C9 says never
#: the enum, and the agent repeats this text to the user.
_PAUSED_PLAIN = {
    "entitlement_lapsed": "the Team plan is inactive",
    "org_off": "the org turned Guard off",
    "membership_ended": "the user is no longer in the org",
    "scope_revoked": "the user stopped sharing",
    "console_revoked": "the user stopped sharing from Console",
    "revoke_pending": "stopping; waiting for Radient to confirm",
}


def _status_line(state: Any) -> str:
    from local_operator.guard import surface

    text = {
        surface.STATE_SHARING: "sharing Guard stats from this computer",
        surface.STATE_SHARING_PENDING: (
            "sharing; the org asked for more and the user has not chosen yet"
        ),
        surface.STATE_WAITING: "waiting for the user's choice; nothing shared yet",
        surface.STATE_NOT_SHARING: "the user chose not to share",
        surface.STATE_WILL_ASK: "not sharing; the user asked to be prompted again by the org",
        surface.STATE_PAUSED: f"paused ({_PAUSED_PLAIN.get(state.reason, 'no reason given')})",
    }.get(state.state, "unknown")
    return f"{_org_label(state.org)} (tenant {_tenant_label(state.tenant)}): {text}"


__all__ = [
    "ADMIN_ACTIONS",
    "MEMBER_ADVISORY_CODES",
    "ORG_ADVISORY_CODES",
    "GuardParams",
    "build_guard_tool",
    "execute_guard",
]
