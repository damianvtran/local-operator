"""The ONE client module for Guard background ingest (RFC v0.9 §5.3, §6.2, §9.2', §23).

THE CONTRACT IS AGENT-SERVER A3's. radient-ml/agent-server PR #519 (A3) body
``## Wire contract`` is the harness-agnostic ingest contract; lop is its first
producer and a golden test there (``internal/guard/ingest_test.go``) verifies a
batch this module's :func:`build_payload` + :func:`sign` produced. This module
was written against the RFC before A3 opened and is aligned to it here (the
five "Deltas for lop" in that section), so a custom harness and lop send the
same bytes:

* route ``POST /v1/guard/ingest`` (JWT + an install-key-signed body), same
  ``{payload, alg, key_id, signature}`` envelope and canonical JSON as A2's
  ``POST /v1/guard/consents`` (sorted keys, no whitespace, printable ASCII),
  signed over :data:`BATCH_SIGNING_DOMAIN` + canonical payload -- a distinct
  domain, so a batch signature can never verify as a grant or vice versa;
* ``payload`` = ``{schema, tenant, install_id, batch_id, collection_rev,
  revocation_gen, nonce, ts, <family>: [...]}`` carrying ONLY the families the
  live consent covers (§6.2). A3 binds ``settings_rev``, ``ent_gen``,
  ``key_gen`` and the consent identity server-side, so the batch carries only
  ``collection_rev`` and ``revocation_gen``;
* ``batch_id`` is derived from the tenant and the sorted record ids, so a
  retry of the same records is the same id (A3 matches it on the payload
  without ``nonce``/``ts`` and answers ``replayed: true``);
* a 200 ``result`` is ``{batch_id, replayed, accepted, refused_fields,
  <family>: {status, code?, accepted, duplicate, rejected: [{ref, code}]}}``.
  ``refused_fields`` is the per-family ``guard_scope_not_consented``; a
  per-RECORD ``guard_day_closed`` / ``guard_record_conflict`` /
  ``guard_posture_not_designated`` lives inside that 200, and such a record can
  never count, so it is retired with the rest of the batch.

WHAT IS ON THE WIRE. Enums, a UTC day or ISO week, random record ids, a
randomised posture bit, the install id and the consent revisions. No path,
argument, prompt, name, forge id, title, timestamp finer than a day, or true
posture value. :func:`build_payload` refuses any family it does not know and
re-checks EVERY record before signing -- its keys against the family's closed
key set AND its values against the closed vocabularies and shapes (enums, a
``YYYY-MM-DD`` day, a 32-hex id, an ISO week, a 0/1 bit; :func:`validate_record`)
-- so a producer bug, a custom adapter or a hand-edited local queue row cannot
put free text on the wire: it is refused before it is signed, not after A3
answers ``guard_invalid_request``.

WHAT ORGS CAN LINK (RFC v0.9 §10', S-5). A computer holds ONE install key and
A3 binds one ``install_id``/``key_id`` per account device, so every org this
member shares with sees the same ``install_id`` and ``key_id`` and the same
(account-memoised, by design) posture bits: two orgs that compare notes can tell
that two records came from one computer. Record ids are NOT shared: the
producers derive one per (tenant, record) with a local secret salt
(``producers.GuardProducers._wire_record_id``), so the same piece of work
carries a different id at each org and cannot be joined on it.
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import math
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Final, Protocol

from . import activity as _act
from . import decisions as _dec
from . import friction as _friction
from . import posture as _pst
from . import team_names as _team_names
from . import work_safety_approval as _wsa
from .consent import canonical_json

#: C4 work-only wire contract (frozen with agent-server).
BATCH_SCHEMA: Final = "guard_batch_v2"
BATCH_SIGNING_DOMAIN: Final = b"radient-guard-batch-v2\x00"

TRACE_SCHEMA: Final = "guard_trace_v2"
TRACE_SIGNING_DOMAIN: Final = b"radient-guard-trace-v2\x00"
MAX_TRACES_PER_BATCH: Final = 16

REPORT_ACTION_SCHEMA: Final = "guard_report_action_v2"
REPORT_ACTION_SIGNING_DOMAIN: Final = b"radient-guard-report-action-v2\x00"
REPORT_CONSUME_SCHEMA: Final = "guard_report_consume_v2"
REPORT_CONSUME_SIGNING_DOMAIN: Final = b"radient-guard-report-consume-v2\x00"
REPORT_ORIGIN_SETTINGS: Final = "settings_one_shot"

_MAX_EPOCH: Final = (1 << 63) - 1
_TRACE_MAX_SPANS: Final = 256
_TRACE_MAX_BYTES: Final = 64 * 1024
_TRACE_MAX_END_MS: Final = 86_400_000
_TRACE_NON_TOOL_KINDS: Final = frozenset({"model_call", "external_wait", "queue"})
_TRACE_RECORD_REQUIRED_KEYS: Final = frozenset(
    {"trace_id", "day", "workflow_class", "outcome", "spans"}
)

#: Enriched ``guard_trace_v2`` optional additive fields (frozen shared wire contract).
#: Strictly bounded slugs/enums/numbers/booleans — ZERO secrets, ZERO prompts, ZERO paths.
TRACE_EFFORTS: Final = frozenset({"", "none", "minimal", "low", "medium", "high", "xhigh", "max"})
TRACE_SURFACES: Final = frozenset({"", "tui", "desktop", "cli", "mobile", "mcp", "other"})
TRACE_BILLING_MODES: Final = frozenset({"", "billed", "subscription", "mixed", "local", "unknown"})
TRACE_ERROR_CATEGORIES: Final = frozenset(
    {
        "provider_rate_limit",
        "provider_overloaded",
        "provider_timeout",
        "provider_auth",
        "provider_server_error",
        "provider_context_overflow",
        "provider_network",
        "provider_other",
        "tool_shell_error",
        "tool_file_error",
        "tool_web_error",
        "tool_browser_error",
        "tool_mcp_error",
        "tool_validation_error",
        "tool_other_error",
    }
)
TRACE_RETRY_CATEGORIES: Final = frozenset(
    {
        "rate_limit",
        "overloaded",
        "timeout",
        "server_error",
        "network",
        "other",
    }
)
TRACE_CACHE_BREAK_CATEGORIES: Final = frozenset(
    {
        "system_changed",
        "tools_changed",
        "messages_changed",
        "model_changed",
        "thinking_config_changed",
        "response_format_changed",
        "tool_config_changed",
        "previous_message_not_found",
        "ttl_expired",
        "compaction",
        "unavailable",
        "other",
    }
)
TRACE_MCP_UNHEALTHY_STATUSES: Final = frozenset({"auth-required", "disconnected"})

#: Closed bounded vocabularies for optional report-action diagnostic context.
REPORT_DETECTION_CATEGORIES: Final = (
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
)
REPORT_RULE_SOURCES: Final = (
    "builtin_dangerous_delete",
    "builtin_policy_write",
    "builtin_credential",
    "user_rule",
    "org_rule",
    "model_self_report",
    "unknown",
)

_TRACE_PROVIDER_RE: Final = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
_TRACE_MODEL_ID_RE: Final = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,95}$")
_TRACE_TEAM_LABEL_RE: Final = re.compile(r"^[a-zA-Z0-9 _.-]{1,64}$")
_TRACE_CLIENT_VERSION_RE: Final = re.compile(r"^[a-zA-Z0-9.+_-]{1,32}$")
_TRACE_HARNESS_RE: Final = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
_TRACE_MCP_NAME_RE: Final = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
_TRACE_SKILL_SLUG_RE: Final = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

_TRACE_MAX_TOKENS: Final = 1_000_000_000
_TRACE_MAX_COUNT: Final = 1_000_000
_TRACE_MAX_SMALL_COUNT: Final = 500
_TRACE_MAX_USD_COST: Final = 100_000.0
# Rounding tolerance (10 microdollars = $0.00001) on billed + subscription vs estimated cost,
# matching agent-server's microdollar cost-split bound byte-for-byte (R1 + S-6).
_TRACE_COST_SPLIT_TOLERANCE_MICRODOLLARS: Final = 10
_TRACE_MAX_ERROR_BREAKDOWN_KEYS: Final = 16
_TRACE_MAX_RETRY_BREAKDOWN_KEYS: Final = 8
_TRACE_MAX_CACHE_BREAK_KEYS: Final = 16
_TRACE_MAX_MCP_UNHEALTHY_SERVERS: Final = 32
_TRACE_MAX_STALE_NAMES: Final = 16

_TRACE_USD_COST_FIELDS: Final = frozenset(
    {
        "estimated_usd_cost",
        "billed_usd_cost",
        "subscription_usd_cost",
    }
)
_TRACE_TOKEN_FIELDS: Final = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
        "cache_missed_tokens",
    }
)
_TRACE_COUNT_FIELDS: Final = frozenset(
    {
        "turn_count",
        "tool_call_count",
        "guardrail_allows",
        "guardrail_asks",
        "guardrail_blocks",
        "error_count",
        "retry_count",
        "compaction_count",
    }
)
_TRACE_SMALL_COUNT_FIELDS: Final = frozenset(
    {
        "guardrails_rule_count",
        "stale_teams_count",
        "stale_skills_count",
        "installed_skills_count",
        "mcp_unhealthy_count",
    }
)
_TRACE_BOOL_FIELDS: Final = frozenset(
    {
        "guardrails_enabled",
        "guardrails_critical_override",
        "team_up_to_date",
    }
)
_TRACE_RECORD_OPTIONAL_KEYS: Final = (
    frozenset(
        {
            "provider",
            "model_id",
            "effort",
            "billing_mode",
            "team_label",
            "client_version",
            "harness",
            "surface",
            "error_breakdown",
            "retry_breakdown",
            "cache_break_breakdown",
            "mcp_unhealthy_servers",
            "stale_team_names",
            "stale_skill_names",
            "friction_v1",
        }
    )
    | _TRACE_USD_COST_FIELDS
    | _TRACE_TOKEN_FIELDS
    | _TRACE_COUNT_FIELDS
    | _TRACE_SMALL_COUNT_FIELDS
    | _TRACE_BOOL_FIELDS
)
# Deliberately NOT an enrichment: a model/environment mapping cannot inject
# evidence and a legacy projection may not strip or repair a witness.
_TRACE_RECORD_KEYS: Final = (
    _TRACE_RECORD_REQUIRED_KEYS | _TRACE_RECORD_OPTIONAL_KEYS | {"work_safety_v1"}
)
# Only keys added after agent-server 7c73938d; trace attribution, counters
# and the estimated total already worked on that server.
_TRACE_ENRICHMENT_KEYS: Final = frozenset(
    {
        "billing_mode",
        "billed_usd_cost",
        "subscription_usd_cost",
        "cache_missed_tokens",
        "error_breakdown",
        "retry_breakdown",
        "cache_break_breakdown",
        "mcp_unhealthy_servers",
        "stale_team_names",
        "stale_skill_names",
        "friction_v1",
    }
)
_TRACE_SPAN_REQUIRED_KEYS: Final = frozenset({"span_id", "kind", "offset_ms", "duration_ms"})
_TRACE_SPAN_ALLOWED_KEYS: Final = _TRACE_SPAN_REQUIRED_KEYS | {"parent_span_id"}

_SEGMENT_SECRET_PREFIXES: Final = (
    "sk-",
    "ghp_",
    "gho_",
    "ghs_",
    "ghu_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxs-",
    "akia",
    "asia",
    "aiza",
    "rad_",
    "eyj",
    "-----begin",
    "npm_",
    "pypi-",
    "hf_",
)
_HEADER_SECRET_PREFIXES: Final = ("bearer ", "basic ")
_SECRET_PREFIXES: Final = _SEGMENT_SECRET_PREFIXES + _HEADER_SECRET_PREFIXES
_SECRET_SEGMENT_SPLIT_RE: Final = re.compile(r"[\s/+:,=]+")
_VERTEX_OBSERVABILITY_ID_RE: Final = re.compile(
    r"(?:(?:google(?:-vertex)?/)?models/|google(?:-vertex)?/|"
    r"publishers/(?:google|anthropic)/models/)?"
    r"((?:gemini|claude)-[A-Za-z0-9.-]+)(?:@(default|[0-9]{3}|[0-9]{8}))?"
)
_HEX_TOKEN_RUN_RE: Final = re.compile(r"[0-9a-fA-F]{24,}")
_OPAQUE_TOKEN_RUN_RE: Final = re.compile(r"[A-Za-z0-9_-]{32,}")
_URL_FORBIDDEN_SUBSTRINGS: Final = (
    "://",
    "http:",
    "https:",
    "www.",
    "file:",
    "?",
    "&",
    "#",
    "=",
    "@",
    "\\",
    "..",
)
_PATH_ROOT_SEGMENTS: Final = frozenset(
    {"users", "home", "etc", "var", "tmp", "private", "root", "windows"}
)

#: Per family per batch. The decisions outbox can hold at most
#: ``MAX_OUTBOX_ROWS`` = 2048 rows; 500 keeps one request small and drains a
#: full outbox in five requests. This is the DECISIONS cap and the default for
#: an unlisted family; :data:`FAMILY_CAPS` holds the per-family figures.
MAX_RECORDS_PER_FAMILY: Final = 500

FAMILY_DECISIONS: Final = "decisions"
FAMILY_TASK_TIME: Final = "task_time"
FAMILY_REVIEW_CYCLES: Final = "review_cycles"
FAMILY_POSTURE: Final = "posture"

_DECISION_REQUIRED_KEYS: Final = frozenset(
    {"record_id", "schema", "day", "outcome", "rule_class", "tool_class"}
)
_DECISION_OPTIONAL_KEYS: Final = frozenset(
    {
        "harness",
        "client_version",
        "team_label",
        "model_id",
        "guardrails_enabled",
        "critical_override",
    }
)

#: The exact keys each family record may carry. Anything else is a bug.
FAMILY_KEYS: Final[Mapping[str, frozenset[str]]] = {
    FAMILY_DECISIONS: _DECISION_REQUIRED_KEYS | _DECISION_OPTIONAL_KEYS,
    FAMILY_TASK_TIME: frozenset(
        {"record_id", "schema", "day", "workflow_class", "terminal_state", "active_duration_band"}
    ),
    FAMILY_REVIEW_CYCLES: frozenset(
        {"record_id", "schema", "day", "terminal_outcome", "rounds_band", "source"}
    ),
    FAMILY_POSTURE: frozenset({"schema", "fact", "bit", "week"}),
}

#: A3's per-batch record caps (PR #519 "Caps": 1024 decisions, 256 task_time,
#: 64 review_cycles, 16 posture, 256 KiB body; over any -> 413). The A3 text
#: says "lop's 500-per-family cap fits", which holds for decisions only: 500
#: task_time or review_cycles records would be a 413 every time. Each figure
#: here is at or under A3's; at ~200 bytes a record the largest batch
#: (500 + 256 + 64 + 6) stays well under 256 KiB.
FAMILY_CAPS: Final[Mapping[str, int]] = {
    FAMILY_DECISIONS: MAX_RECORDS_PER_FAMILY,
    FAMILY_TASK_TIME: 256,
    FAMILY_REVIEW_CYCLES: 64,
    FAMILY_POSTURE: 16,
}

# -- response classes ------------------------------------------------------
# Every code below is one A3 emits on POST /v1/guard/ingest (PR #519 "Batch-
# level refusals"). Codes the RFC draft named but A3 never emits
# (``guard_consent_revoked``, ``guard_settings_stale``, ``guard_namespace_reset``,
# ``day_closed``/``guard_batch_stale`` as batch codes) are gone: an unknown
# code is a backed-off retry, never a silent stop or a silent purge.

#: 409: a revoke landed first, on any surface. A STICKY stop: the consent is
#: recorded revoked (sticky, so no prompt re-queues on its own) and the queue
#: is discarded.
REVOKED_CODES: Final = frozenset({"guard_revocation_stale"})
#: The install's signing key was removed (Console "remove computer" or a
#: device revoke): it can never sign again. Every consent this install holds
#: stops, the dead key is retired, and the ONLY way back is a fresh,
#: person-admitted accept, which mints and enrols a NEW key. Never silently.
DEVICE_REVOKED_CODES: Final = frozenset({"guard_device_revoked"})
#: Authority no longer holds (org off, plan lapsed, membership gone, device
#: unknown, no live consent, a re-grant moved the binding): stop for this
#: consent, drop its queue, never re-send it under a later grant (§22).
PAUSED_CODES: Final = frozenset(
    {
        "guard_org_not_on",
        "guard_not_entitled",
        "guard_membership_inactive",
        "guard_device_unknown",
        "guard_device_signature_required",
        "guard_consent_not_live",
        "guard_binding_stale",
        "not_a_member",
    }
)
#: The records can never count: drop the batch (retire its records).
#: ``guard_invalid_request`` -- outside A3's grammar; ``guard_replay`` -- the
#: batch id was reused for a different record set (a producer bug; re-sending
#: the same bytes can only fail again); ``guard_scope_not_consented`` as a
#: WHOLE-batch 403 -- every family in it is outside consent ∩ ceiling (an org
#: narrowing), so those families' records can never count under this consent.
DROP_CODES: Final = frozenset(
    {"guard_invalid_request", "guard_replay", "guard_scope_not_consented"}
)
#: 413: over a cap. Split: send fewer records per family next time.
SPLIT_CODES: Final = frozenset({"guard_batch_too_large"})
#: 400: ``ts`` more than 15 min off. Re-sign now with the current clock; a
#: second refusal in a row means the local clock is off, and backs off.
RESIGN_CODES: Final = frozenset({"guard_request_expired"})
#: 404 ``guard_not_available``: no Guard on this deployment (A0), which is also
#: how a namespace loss surfaces. A3 says "no retry loop", so it is not a
#: retry at the normal cadence: the producers wait the full backoff cap.
#: It does NOT purge the queue -- a 404 during a deploy is not proof the
#: server's data is gone, and the queue's own 72 h TTL bounds what is kept.
UNAVAILABLE_CODES: Final = frozenset({"guard_not_available"})


class GuardIngestTransport(Protocol):
    def guard_ingest(self, envelope: Mapping[str, Any]) -> dict[str, Any]: ...


class GuardTraceTransport(Protocol):
    def guard_ingest_traces(self, envelope: Mapping[str, Any]) -> dict[str, Any]: ...


def _validate_epoch(namespace_epoch: int | None) -> int | None:
    if namespace_epoch is None:
        return None
    if type(namespace_epoch) is not int or not 1 <= namespace_epoch <= _MAX_EPOCH:
        raise ValueError("namespace_epoch must be a positive 64-bit integer")
    return namespace_epoch


def _valid_span_kind(kind: Any) -> bool:
    if not isinstance(kind, str):
        return False
    if kind in _TRACE_NON_TOOL_KINDS:
        return True
    if kind.startswith("tool_work:"):
        return kind[len("tool_work:") :] in _dec.TOOL_CLASSES
    return False


def _usd_to_microdollars(value: int | float) -> int:
    """Convert a validated non-negative USD cost into integer microdollars."""

    scaled = float(value) * 1_000_000.0
    whole = math.floor(scaled)
    # Go math.Round rounds away from zero. Test the fraction before adding 0.5
    # so the representable float immediately below 0.5 does not round up.
    return whole + int(scaled - whole >= 0.5)


def _valid_cost_split(record: Mapping[str, Any]) -> bool:
    est = record.get("estimated_usd_cost", 0.0)
    billed = record.get("billed_usd_cost", 0.0)
    sub = record.get("subscription_usd_cost", 0.0)
    if est == 0.0 and (billed > 0.0 or sub > 0.0):
        return False
    est_u = _usd_to_microdollars(est)
    split_u = _usd_to_microdollars(billed) + _usd_to_microdollars(sub)
    if est_u == 0:
        return split_u == 0
    return split_u <= est_u + _TRACE_COST_SPLIT_TOLERANCE_MICRODOLLARS


def _looks_like_secret_token(s: str) -> bool:
    """True when ``s`` carries a known credential prefix or opaque hex/base64-like token.

    Matches agent-server's S-4 ingest label guard: rejects known credential/auth prefixes
    (``sk-``, ``ghp_``, ``gho_``, ``ghu_``, ``ghs_``, ``xoxb-``, ``xoxp-``, ``akia``,
    ``aiza``, ``eyj``, ``glpat-``, ``rad_``, ``bearer ``, etc.) and long uninterrupted
    token-like strings (>= 24 pure hex chars, or >= 32 alphanumeric/underscore/dash chars
    without spaces containing both letters and digits).
    """

    if not s:
        return False
    lower = s.lower()
    if any(lower.startswith(prefix) for prefix in _HEADER_SECRET_PREFIXES) or any(
        f" {prefix}" in lower for prefix in _HEADER_SECRET_PREFIXES
    ):
        return True
    # Check issuer-prefixed tokens across EVERY segment split on common delimiters
    # (M-2/S-4: catches e.g. "openai/sk-..." or "team rad_..." as well as bare values).
    for segment in _SECRET_SEGMENT_SPLIT_RE.split(lower):
        if segment and any(segment.startswith(prefix) for prefix in _SEGMENT_SECRET_PREFIXES):
            return True
    # Match agent-server's run boundaries, including dots, without mistaking
    # normal long hyphenated slugs with one or two digits for opaque tokens.
    if _HEX_TOKEN_RUN_RE.search(s):
        return True
    for match in _OPAQUE_TOKEN_RUN_RE.finditer(s):
        seg = match[0]
        digits = sum(ch.isdigit() for ch in seg)
        letters = sum(ch.isalpha() for ch in seg)
        if (letters >= 4 and digits >= 4) or (digits and not seg.islower() and not seg.isupper()):
            return True
    return False


def _looks_like_secret_or_path(
    value: str,
    *,
    allow_slash: bool = False,
    allow_colon: bool = False,
) -> bool:
    """True when ``value`` resembles a credential, URL, control sequence, or filesystem path."""

    if not value:
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return True
    lower = value.lower()
    if value.startswith("~") or value.startswith("/"):
        return True
    if any(sub in lower for sub in _URL_FORBIDDEN_SUBSTRINGS):
        return True
    if not allow_colon and ":" in value:
        return True
    if not allow_slash and "/" in value:
        return True
    if allow_slash and "/" in value:
        # S-4 + M-2: allow at most ONE '/' in model_id (reject multi-segment URL/filesystem
        # paths), plus reject empty segments ("a/"), dot-prefixed segments ("foo/.env"),
        # and common OS root segments ("etc/passwd", "users/alice").
        if value.count("/") > 1:
            return True
        parts = value.split("/")
        if any(not part or part.startswith(".") for part in parts):
            return True
        if parts[0].lower() in _PATH_ROOT_SEGMENTS:
            return True
    if _looks_like_secret_token(value):
        return True
    # Check issuer-shaped credentials via the shared shape scrubber (stdlib-only).
    try:
        from local_operator.redaction_shapes import scrub_secrets

        if scrub_secrets(value) != value:
            return True
    except Exception:  # noqa: BLE001 -- explicit prefix/token checks still run above
        pass
    return False


def _valid_breakdown_map(value: Any, *, allowed_keys: frozenset[str], max_keys: int) -> bool:
    """Validate a bounded closed-enum counter map (values ``1.._TRACE_MAX_COUNT``)."""

    if not isinstance(value, Mapping) or len(value) > max_keys:
        return False
    for k, v in value.items():
        if not isinstance(k, str) or k not in allowed_keys:
            return False
        if type(v) is not int or not 1 <= v <= _TRACE_MAX_COUNT:
            return False
    return True


def _valid_mcp_unhealthy_servers(value: Any) -> bool:
    """Validate bounded, deduplicated unhealthy MCP server entries (slug + status only)."""

    if not isinstance(value, list) or len(value) > _TRACE_MAX_MCP_UNHEALTHY_SERVERS:
        return False
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping) or set(item) != {"name", "status"}:
            return False
        name = item.get("name")
        status = item.get("status")
        if (
            not isinstance(name, str)
            or _TRACE_MCP_NAME_RE.fullmatch(name) is None
            or _looks_like_secret_or_path(name)
            or name in seen
        ):
            return False
        if not isinstance(status, str) or status not in TRACE_MCP_UNHEALTHY_STATUSES:
            return False
        seen.add(name)
    return True


def _valid_stale_team_names(value: Any) -> bool:
    if not isinstance(value, list) or len(value) > _TRACE_MAX_STALE_NAMES:
        return False
    for item in value:
        if (
            not isinstance(item, str)
            or item != item.strip()
            or _TRACE_TEAM_LABEL_RE.fullmatch(item) is None
            or _looks_like_secret_or_path(item)
        ):
            return False
    return True


def _valid_stale_skill_names(value: Any) -> bool:
    if not isinstance(value, list) or len(value) > _TRACE_MAX_STALE_NAMES:
        return False
    for item in value:
        if (
            not isinstance(item, str)
            or _TRACE_SKILL_SLUG_RE.fullmatch(item) is None
            or _looks_like_secret_or_path(item)
        ):
            return False
    return True


def _valid_decision_optional_field(key: str, value: Any) -> bool:
    """Validate one optional attribution field on ``guard_decision_v1``."""

    if key in ("harness", "client_version", "team_label", "model_id"):
        return _valid_trace_optional_field(key, value)
    if key in ("guardrails_enabled", "critical_override"):
        return type(value) is bool
    return False


#: Public first-party model ids Guard may upload that the registry has no
#: ``static_models`` row for, keyed by the hosting whose catalogue they belong to.
#:
#: Why a supplement and not ``registry.py``: a registry row is a user-facing
#: model with a price, a window and a place in the pickers, and each of these is
#: reachable today only through a fallback (the Anthropic family resolver) or a
#: provider's live listing. Adding a picker row to unblock an observability label
#: would change what users can select and what the session band prices, on the
#: strength of a dashboard gap. This set changes ONLY which ids Guard will name.
#:
#: Entry bar for this reviewed static supplement: the id is published in the
#: vendor's OWN first-party models.dev listing plus a product table or measured
#: session. New public models need no code release: canonical model resolution
#: also reads the public models.dev model IDs already cached for pricing,
#: including aggregator listings. Arbitrary private deployment/fine-tune strings
#: still fail because they appear in no public catalogue.
#:
#: ``tests/unit/guard/test_guard_model_catalogue_drift.py`` fails when a row here
#: is also in ``static_models`` (the registry caught up, delete it) and when a
#: product-known id is neither accepted nor listed with a reason.
_GUARD_PUBLIC_MODEL_SUPPLEMENT: Final[Mapping[str, frozenset[str]]] = {
    "anthropic": frozenset({"claude-fable-5-1", "claude-fable-5-2"}),
    "openai": frozenset({"gpt-6.2-astra", "gpt-6.1-sol", "gpt-6.1-terra"}),
    "google": frozenset({"gemini-4-carbon", "gemini-4-hydrogen"}),
    "google-vertex": frozenset({"gemini-4-carbon", "gemini-4-hydrogen"}),
}

#: Aggregator router aliases the Guard server resolves as a model id on its own.
#: ``auto`` is the Radient gateway's synthetic automatic router (Local Operator's
#: radient sessions select ``model_id`` "auto", see ``registry.SUGGESTED_MODELS``).
#: The server's label catalogue admits "auto" and "radient/auto" as synthetic
#: router model ids, but this client allowlist had no entry for them, so the
#: upload path dropped the id and every such session read "radient/unknown"
#: (130 of 861 sessions on 2026-12-25). The served model varies per request, so
#: the router id is the honest session-level label; per-call served models stay
#: in local analytics.
_GUARD_ROUTER_MODEL_IDS: Final[frozenset[str]] = frozenset({"auto"})

#: An aggregator spells a dotted version where the vendor ships a dashed one
#: (``anthropic/claude-sonnet-5.5`` for ``claude-sonnet-5-5``); only a dot BETWEEN
#: two digits is rewritten, the same shape ``model.ids`` uses for the reverse.
_DOTTED_VERSION_TO_DASH_RE: Final = re.compile(r"(?<=\d)\.(?=\d)")

#: OpenRouter's free-tier routing suffix. It names a serving tier of the base
#: model rather than a distinct model id, so Guard strips it only when the base
#: itself is listed in OpenRouter's public catalogue.
_GATEWAY_FREE_VARIANT_SUFFIX: Final = ":free"


def _listed_model_ids_by_provider() -> Mapping[str, frozenset[str]]:
    """Public models.dev IDs on disk, cached by the document's identity.

    The price catalogue is already refreshed by the model picker and pricing
    path. Reading its identity keeps Guard current when that document changes
    without adding network I/O or a second cache lifecycle to the upload path.
    """

    from local_operator.model import prices

    try:
        identity = prices.models_dev_document_identity()
    except Exception:  # noqa: BLE001 — optional public catalogue; absence fails closed
        return {}
    return _listed_model_ids_for_identity(identity)


@lru_cache(maxsize=4)
def _listed_model_ids_for_identity(
    identity: tuple[str, int, int, int] | None,
) -> Mapping[str, frozenset[str]]:
    if identity is None:
        return {}
    from local_operator.model import prices

    try:
        return dict(prices.models_dev_listed_ids())
    except Exception:  # noqa: BLE001 — optional public catalogue; absence fails closed
        return {}


def _catalogue_ids(
    hosting: str, listed: Mapping[str, frozenset[str]] | None = None
) -> frozenset[str]:
    """Registry, reviewed supplement, and public models.dev ids for ``hosting``."""

    from local_operator.model.prices import models_dev_catalogue_ids
    from local_operator.model.registry import static_models

    public_listed = _listed_model_ids_by_provider() if listed is None else listed
    return (
        frozenset(static_models(hosting))
        | _GUARD_PUBLIC_MODEL_SUPPLEMENT.get(hosting, frozenset())
        | models_dev_catalogue_ids(hosting, listed=public_listed)
    )


def _shipped_model_ids(
    listed: Mapping[str, frozenset[str]] | None = None,
) -> frozenset[str]:
    from local_operator.model.registry import STATIC_MODEL_HOSTINGS

    public_listed = _listed_model_ids_by_provider() if listed is None else listed
    hostings = set(STATIC_MODEL_HOSTINGS) | set(_GUARD_PUBLIC_MODEL_SUPPLEMENT)
    ids = {model for hosting in hostings for model in _catalogue_ids(hosting, public_listed)}
    ids.update(_GUARD_ROUTER_MODEL_IDS)
    # Aggregator ids are already namespaced (``deepseek/deepseek-v4.1-flash``)
    # and have no vendor-host row; apply the same public-catalogue rule to them.
    for models in public_listed.values():
        ids.update(models)
    return frozenset(ids)


def _gateway_namespace_catalogues(
    listed: Mapping[str, frozenset[str]] | None = None,
) -> Mapping[str, frozenset[str]]:
    """Vendor namespace an aggregator uses (``openai``, ``x-ai``) -> that vendor's catalogue ids.

    Built from ``prices.OPENROUTER_NAMESPACE`` rather than a second hand-written
    map: its renames (``x-ai``, ``qwen``, ``moonshotai``, ``z-ai``) were verified
    against OpenRouter's live listing, and a guessed namespace would let an id
    claim a vendor that does not own it. ``google`` and ``google-vertex`` share
    one namespace and one Gemini catalogue, so their ids are unioned.
    """

    from local_operator.model.prices import OPENROUTER_NAMESPACE

    public_listed = _listed_model_ids_by_provider() if listed is None else listed
    merged: dict[str, set[str]] = {}
    for hosting, namespace in OPENROUTER_NAMESPACE.items():
        merged.setdefault(namespace, set()).update(_catalogue_ids(hosting, public_listed))
    return {namespace: frozenset(ids) for namespace, ids in merged.items()}


def _gateway_catalogue_spellings(
    candidate: str, listed: Mapping[str, frozenset[str]] | None = None
) -> list[str]:
    """Catalogue ids a ``<vendor>/<model>`` aggregator spelling names, else ``[]``.

    The result is always an exact id from that vendor's public catalogue, so a
    guessed namespace cannot rename a model into another vendor's catalogue.
    That is what keeps ``openai/ft:...``, ``acme/gpt-6.2-sol``,
    ``openai/claude-sonnet-5-5`` (wrong vendor) and multi-segment paths out: each
    either has no namespace entry, is not in THAT vendor's catalogue, or carries
    a second ``/``.
    """

    from local_operator.model.prices import OPENROUTER_NAMESPACE

    vendor, slash, model = candidate.partition("/")
    if not slash or "/" in model:
        return []
    catalogue = _gateway_namespace_catalogues(listed).get(vendor)
    if catalogue is None:
        return []
    spellings = [model, _DOTTED_VERSION_TO_DASH_RE.sub("-", model)]
    # OpenRouter sometimes prefixes a slug with the vendor's brand name where
    # the vendor's own catalogue spells it without it (e.g. OpenRouter's
    # ``moonshotai/kimi-k3.2-flash`` vs the ``kimi`` catalogue's ``k3.2-flash``).
    # Only prefixes derived from OPENROUTER_NAMESPACE (the namespace itself and
    # the local hosting(s) mapped to it) are tried, and only an exact hit in
    # THAT vendor's catalogue is returned; an exact literal match still wins.
    prefixes = {vendor}
    prefixes.update(
        hosting for hosting, namespace in OPENROUTER_NAMESPACE.items() if namespace == vendor
    )
    for prefix in sorted(prefixes):
        head = f"{prefix}-"
        if model.startswith(head) and len(model) > len(head):
            bare = model[len(head) :]
            spellings.extend((bare, _DOTTED_VERSION_TO_DASH_RE.sub("-", bare)))
    return list(dict.fromkeys(s for s in spellings if s in catalogue))


def canonical_observability_model(raw: Any) -> str | None:
    """Only advertise model IDs matched to a public catalogue (shipped or models.dev)."""

    if not isinstance(raw, str) or len(raw) > 192:
        return None
    candidate = raw.strip()
    # Vertex resource/version spellings may resolve to a known bare model. Do
    # not turn an arbitrary path or opaque deployment suffix into a trusted ID.
    match = _VERTEX_OBSERVABILITY_ID_RE.fullmatch(candidate)
    candidates = [candidate]
    if match is not None:
        base, version = match.groups()
        if version is not None and len(version) == 8:
            candidates.append(f"{base}-{version}")
        candidates.append(base)
    listed = _listed_model_ids_by_provider()
    # Aggregators (OpenRouter, the Radient gateway) report ``<vendor>/<model>``.
    # Prefer the vendor's own catalogue id when the gateway namespace maps one;
    # an aggregator-only public id falls back to the exact public spelling.
    gateway = _gateway_catalogue_spellings(candidate, listed)
    # OpenRouter ``:free`` ids route a public base model under a tier suffix.
    # Require the base itself in OpenRouter's public listing before stripping
    # so unlisted ``...:free`` or fine-tune ``ft:...`` shapes stay withheld.
    free_gateway: list[str] = []
    free_candidates: list[str] = []
    vendor, slash, model_part = candidate.partition("/")
    if (
        vendor
        and slash
        and "/" not in model_part
        and model_part.endswith(_GATEWAY_FREE_VARIANT_SUFFIX)
        and len(model_part) > len(_GATEWAY_FREE_VARIANT_SUFFIX)
    ):
        base = candidate[: -len(_GATEWAY_FREE_VARIANT_SUFFIX)]
        if base in listed.get("openrouter", frozenset()):
            free_gateway = _gateway_catalogue_spellings(base, listed)
            free_candidates.append(base)
    shipped = _shipped_model_ids(listed)
    for candidate in [*gateway, *free_gateway, *free_candidates, *candidates]:
        if candidate in shipped and _valid_trace_optional_field("model_id", candidate):
            return candidate
    return None


def _sanitize_model_id(raw: Any) -> str | None:
    """Normalize and validate one ``model_id`` slug, rejecting URLs, paths, and tokens."""

    if not isinstance(raw, str):
        return None
    norm = raw.strip()
    if norm and _valid_trace_optional_field("model_id", norm):
        return norm
    match = _VERTEX_OBSERVABILITY_ID_RE.fullmatch(norm)
    if match is not None and match.group(1) != norm:
        return canonical_observability_model(norm)
    return None


def valid_team_label(value: Any) -> bool:
    """The ``team_label`` grammar the server's ``ValidTeamLabel`` mirrors (no normalization)."""

    return _valid_trace_optional_field("team_label", value)


def _sanitize_team_label(raw: Any) -> str | None:
    """Normalize and validate one ``team_label``, forbidding slashes, colons, URLs, and tokens."""

    if not isinstance(raw, str) or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        return None
    norm = " ".join(raw.strip().split())
    if norm and _valid_trace_optional_field("team_label", norm):
        return norm
    return None


def _sanitize_mcp_server_name(raw: Any) -> str | None:
    """Normalize and validate one MCP server slug, forbidding slashes, colons, URLs, and tokens."""

    if not isinstance(raw, str):
        return None
    norm = raw.strip().lower()
    if (
        norm
        and _TRACE_MCP_NAME_RE.fullmatch(norm) is not None
        and not _looks_like_secret_or_path(norm)
    ):
        return norm
    return None


def _sanitize_stale_name(raw: Any, *, kind: str = "skill") -> str | None:
    """Normalize and validate one stale team label or skill slug (no slashes/colons/URLs/tokens)."""

    if kind == "team":
        return _sanitize_team_label(raw)
    if not isinstance(raw, str):
        return None
    norm = raw.strip().lower()
    if (
        norm
        and _TRACE_SKILL_SLUG_RE.fullmatch(norm) is not None
        and not _looks_like_secret_or_path(norm)
    ):
        return norm
    return None


def sanitize_decision_metadata(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Scrub optional ``guard_decision_v1`` / report attribution fields to the closed wire bounds.

    Accepts either ``critical_override`` or trace-shaped ``guardrails_critical_override``
    (mapping it to ``critical_override``) so callers can pass environment enrichment directly.
    Drops any secret-shaped, path-shaped, oversized, or wrong-typed value rather than echoing it.
    """

    if not isinstance(raw, Mapping):
        return {}
    clean: dict[str, Any] = {}
    harness = raw.get("harness")
    if isinstance(harness, str):
        norm = harness.strip().lower()
        if norm and _valid_trace_optional_field("harness", norm):
            clean["harness"] = norm
    client_version = raw.get("client_version")
    if isinstance(client_version, str):
        norm = client_version.strip()
        if norm and _valid_trace_optional_field("client_version", norm):
            clean["client_version"] = norm
    clean_team = _sanitize_team_label(raw.get("team_label"))
    if clean_team is not None:
        clean["team_label"] = clean_team
    clean_model = _sanitize_model_id(raw.get("model_id"))
    if clean_model is not None:
        clean["model_id"] = clean_model
    enabled = raw.get("guardrails_enabled")
    if type(enabled) is bool:
        clean["guardrails_enabled"] = enabled
    override = raw.get("critical_override")
    if override is None and "guardrails_critical_override" in raw:
        override = raw.get("guardrails_critical_override")
    if type(override) is bool:
        clean["critical_override"] = override
    return clean


def _valid_trace_optional_field(key: str, value: Any) -> bool:
    """Validate one optional ``guard_trace_v2`` enrichment field against strict S-2/S-6 bounds."""

    if key == "provider":
        return (
            isinstance(value, str)
            and _TRACE_PROVIDER_RE.fullmatch(value) is not None
            and not _looks_like_secret_or_path(value)
        )
    if key == "model_id":
        return (
            isinstance(value, str)
            and _TRACE_MODEL_ID_RE.fullmatch(value) is not None
            and not _looks_like_secret_or_path(value, allow_slash=True, allow_colon=True)
        )
    if key == "effort":
        return isinstance(value, str) and value in TRACE_EFFORTS
    if key == "surface":
        return isinstance(value, str) and value in TRACE_SURFACES
    if key == "billing_mode":
        return isinstance(value, str) and value in TRACE_BILLING_MODES
    if key == "harness":
        return (
            isinstance(value, str)
            and _TRACE_HARNESS_RE.fullmatch(value) is not None
            and not _looks_like_secret_or_path(value)
        )
    if key == "client_version":
        return (
            isinstance(value, str)
            and _TRACE_CLIENT_VERSION_RE.fullmatch(value) is not None
            and not _looks_like_secret_or_path(value)
        )
    if key == "team_label":
        return (
            isinstance(value, str)
            and value == value.strip()
            and _TRACE_TEAM_LABEL_RE.fullmatch(value) is not None
            and not _looks_like_secret_or_path(value)
        )
    if key in _TRACE_USD_COST_FIELDS:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and 0.0 <= float(value) <= _TRACE_MAX_USD_COST
        )
    if key == "error_breakdown":
        return _valid_breakdown_map(
            value,
            allowed_keys=TRACE_ERROR_CATEGORIES,
            max_keys=_TRACE_MAX_ERROR_BREAKDOWN_KEYS,
        )
    if key == "retry_breakdown":
        return _valid_breakdown_map(
            value,
            allowed_keys=TRACE_RETRY_CATEGORIES,
            max_keys=_TRACE_MAX_RETRY_BREAKDOWN_KEYS,
        )
    if key == "cache_break_breakdown":
        return _valid_breakdown_map(
            value,
            allowed_keys=TRACE_CACHE_BREAK_CATEGORIES,
            max_keys=_TRACE_MAX_CACHE_BREAK_KEYS,
        )
    if key == "mcp_unhealthy_servers":
        return _valid_mcp_unhealthy_servers(value)
    if key == "stale_team_names":
        return _valid_stale_team_names(value)
    if key == "stale_skill_names":
        return _valid_stale_skill_names(value)
    if key in _TRACE_TOKEN_FIELDS:
        return type(value) is int and 0 <= value <= _TRACE_MAX_TOKENS
    if key in _TRACE_COUNT_FIELDS:
        return type(value) is int and 0 <= value <= _TRACE_MAX_COUNT
    if key in _TRACE_SMALL_COUNT_FIELDS:
        return type(value) is int and 0 <= value <= _TRACE_MAX_SMALL_COUNT
    if key in _TRACE_BOOL_FIELDS:
        return type(value) is bool
    if key == "work_safety_v1":
        return (
            _wsa.validate_work_safety_v1(value)
            and len(canonical_json(dict(value))) <= _TRACE_MAX_BYTES
        )
    if key == "friction_v1":
        return _friction.validate_friction_v1(value)
    return False


def _sanitize_breakdown_map(
    raw: Any, *, allowed_keys: frozenset[str], max_keys: int
) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    cleaned: dict[str, int] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            continue
        norm_k = k.strip().lower()
        if norm_k not in allowed_keys or type(v) is not int or v <= 0:
            continue
        cleaned[norm_k] = min(cleaned.get(norm_k, 0) + v, _TRACE_MAX_COUNT)
    if len(cleaned) > max_keys:
        # Keep highest-count causes deterministically when over cap.
        top = sorted(cleaned.items(), key=lambda kv: (-kv[1], kv[0]))[:max_keys]
        cleaned = dict(top)
    return cleaned


def sanitize_trace_enrichment(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Scrub and clamp optional ``guard_trace_v2`` fields before wire assembly.

    Invalid, secret-shaped, path-shaped, or out-of-vocabulary strings are dropped
    rather than echoed; non-negative integer counters are clamped to wire bounds;
    ``None`` values are omitted so partial observations remain honest.
    """

    if not isinstance(raw, Mapping):
        return {}
    clean: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in _TRACE_RECORD_OPTIONAL_KEYS or value is None:
            continue
        if key in ("provider", "harness"):
            if isinstance(value, str):
                norm = value.strip().lower()
                if norm and _valid_trace_optional_field(key, norm):
                    clean[key] = norm
            continue
        if key == "model_id":
            clean_model = _sanitize_model_id(value)
            if clean_model is not None:
                clean[key] = clean_model
            continue
        if key == "client_version":
            if isinstance(value, str):
                norm = value.strip()
                if norm and _valid_trace_optional_field(key, norm):
                    clean[key] = norm
            continue
        if key == "team_label":
            clean_team = _sanitize_team_label(value)
            if clean_team is not None:
                clean[key] = clean_team
            continue
        if key == "effort":
            if isinstance(value, str):
                norm = value.strip().lower()
                if norm and norm in TRACE_EFFORTS:
                    clean[key] = norm
            continue
        if key == "surface":
            if isinstance(value, str):
                norm = value.strip().lower()
                if norm and norm in TRACE_SURFACES:
                    clean[key] = norm
            continue
        if key == "billing_mode":
            if isinstance(value, str):
                norm = value.strip().lower()
                if norm and norm in TRACE_BILLING_MODES:
                    clean[key] = norm
            continue
        if key in _TRACE_USD_COST_FIELDS:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                val = float(value)
                if math.isfinite(val) and val >= 0.0:
                    clean[key] = min(val, _TRACE_MAX_USD_COST)
            continue
        if key == "error_breakdown":
            bmap = _sanitize_breakdown_map(
                value,
                allowed_keys=TRACE_ERROR_CATEGORIES,
                max_keys=_TRACE_MAX_ERROR_BREAKDOWN_KEYS,
            )
            if bmap:
                clean[key] = bmap
            continue
        if key == "retry_breakdown":
            bmap = _sanitize_breakdown_map(
                value,
                allowed_keys=TRACE_RETRY_CATEGORIES,
                max_keys=_TRACE_MAX_RETRY_BREAKDOWN_KEYS,
            )
            if bmap:
                clean[key] = bmap
            continue
        if key == "cache_break_breakdown":
            bmap = _sanitize_breakdown_map(
                value,
                allowed_keys=TRACE_CACHE_BREAK_CATEGORIES,
                max_keys=_TRACE_MAX_CACHE_BREAK_KEYS,
            )
            if bmap:
                clean[key] = bmap
            continue
        if key == "mcp_unhealthy_servers":
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                by_name: dict[str, str] = {}
                for item in value:
                    if not isinstance(item, Mapping):
                        continue
                    norm_name = _sanitize_mcp_server_name(item.get("name"))
                    raw_status = item.get("status")
                    if norm_name is None or not isinstance(raw_status, str):
                        continue
                    norm_status = raw_status.strip().lower()
                    if norm_status not in TRACE_MCP_UNHEALTHY_STATUSES:
                        continue
                    # Deterministic dedup: keep auth-required over disconnected if both appear.
                    prev = by_name.get(norm_name)
                    if prev is None or (prev != "auth-required" and norm_status == "auth-required"):
                        by_name[norm_name] = norm_status
                if by_name:
                    clean[key] = [
                        {"name": n, "status": by_name[n]}
                        for n in sorted(by_name)[:_TRACE_MAX_MCP_UNHEALTHY_SERVERS]
                    ]
            continue
        if key == "stale_team_names":
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                names: set[str] = set()
                for item in value:
                    clean_name = _sanitize_stale_name(item, kind="team")
                    if clean_name is not None:
                        names.add(clean_name)
                if names:
                    clean[key] = sorted(names)[:_TRACE_MAX_STALE_NAMES]
            continue
        if key == "stale_skill_names":
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                slugs: set[str] = set()
                for item in value:
                    clean_slug = _sanitize_stale_name(item, kind="skill")
                    if clean_slug is not None:
                        slugs.add(clean_slug)
                if slugs:
                    clean[key] = sorted(slugs)[:_TRACE_MAX_STALE_NAMES]
            continue
        if key in _TRACE_TOKEN_FIELDS:
            if type(value) is int and value >= 0:
                clean[key] = min(value, _TRACE_MAX_TOKENS)
            continue
        if key in _TRACE_COUNT_FIELDS:
            if type(value) is int and value >= 0:
                clean[key] = min(value, _TRACE_MAX_COUNT)
            continue
        if key in _TRACE_SMALL_COUNT_FIELDS:
            if type(value) is int and value >= 0:
                clean[key] = min(value, _TRACE_MAX_SMALL_COUNT)
            continue
        if key in _TRACE_BOOL_FIELDS:
            if type(value) is bool:
                clean[key] = value
            continue
        if key == "friction_v1":
            if _friction.validate_friction_v1(value):
                clean[key] = dict(value)
            continue
    # Check the same raw-zero and microdollar rules as Go *before* rounding
    # erases evidence of a positive split. Never invent a smaller charge to fit.
    if not _valid_cost_split(clean):
        clean.pop("billed_usd_cost", None)
        clean.pop("subscription_usd_cost", None)
        clean.pop("billing_mode", None)
    for key in _TRACE_USD_COST_FIELDS & clean.keys():
        clean[key] = _usd_to_microdollars(clean[key]) / 1_000_000.0
    return clean


def validate_trace_record(record: Mapping[str, Any]) -> bool:
    """Validate one normalized ``guard_trace_v2`` trace entry against the closed grammar."""

    if not isinstance(record, Mapping):
        return False
    keys = set(record)
    if not (_TRACE_RECORD_REQUIRED_KEYS <= keys <= _TRACE_RECORD_KEYS):
        return False
    trace_id = record.get("trace_id")
    if not isinstance(trace_id, str) or not _HEX32.fullmatch(trace_id):
        return False
    if not _is_day(record.get("day")):
        return False
    if record.get("workflow_class") not in _act.WORKFLOW_CLASSES:
        return False
    if record.get("outcome") not in _act.TERMINAL_STATES:
        return False
    spans = record.get("spans")
    if not isinstance(spans, list) or not 0 < len(spans) <= _TRACE_MAX_SPANS:
        return False
    seen_ids: set[str] = set()
    bounds: dict[str, tuple[int, int]] = {}
    parents: dict[str, str | None] = {}
    for span in spans:
        if not isinstance(span, Mapping):
            return False
        skeys = set(span)
        if not (_TRACE_SPAN_REQUIRED_KEYS <= skeys <= _TRACE_SPAN_ALLOWED_KEYS):
            return False
        span_id = span.get("span_id")
        if not isinstance(span_id, str) or not _HEX32.fullmatch(span_id) or span_id in seen_ids:
            return False
        parent_id: str | None = None
        if "parent_span_id" in span:
            raw_parent = span["parent_span_id"]
            if not isinstance(raw_parent, str) or not _HEX32.fullmatch(raw_parent):
                return False
            parent_id = raw_parent
        if not _valid_span_kind(span.get("kind")):
            return False
        offset_ms = span.get("offset_ms")
        duration_ms = span.get("duration_ms")
        if (
            type(offset_ms) is not int
            or type(duration_ms) is not int
            or offset_ms < 0
            or duration_ms <= 0
            or offset_ms + duration_ms > _TRACE_MAX_END_MS
        ):
            return False
        seen_ids.add(span_id)
        bounds[span_id] = (offset_ms, offset_ms + duration_ms)
        parents[span_id] = parent_id
    for span_id, parent_id in parents.items():
        if parent_id is None:
            continue
        if parent_id not in bounds:
            return False
        p_start, p_end = bounds[parent_id]
        s_start, s_end = bounds[span_id]
        if not (p_start <= s_start <= s_end <= p_end):
            return False
    # Acyclic parent chain check.
    done: set[str] = set()
    for span_id in seen_ids:
        path: set[str] = set()
        node: str | None = span_id
        while node is not None and node not in done:
            if node in path:
                return False
            path.add(node)
            node = parents[node]
        done.update(path)
    if len(canonical_json(list(spans))) > _TRACE_MAX_BYTES:
        return False
    if "work_safety_v1" in record:
        from .work_safety import validated

        if validated(record["work_safety_v1"]) is None or not _valid_trace_optional_field(
            "work_safety_v1", record["work_safety_v1"]
        ):
            return False
    for opt_key in keys & _TRACE_RECORD_OPTIONAL_KEYS:
        if not _valid_trace_optional_field(opt_key, record[opt_key]):
            return False
    return _valid_cost_split(record)


def trace_batch_id_for(tenant: str, traces: Sequence[Mapping[str, Any]]) -> str:
    """Stable 32-hex batch id per (tenant, trace_id set)."""

    ids = sorted(f"trace:{item.get('trace_id')}" for item in traces)
    material = canonical_json({"tenant": tenant, "traces": ids})
    return hashlib.sha256(b"radient-guard-trace-batch-id-v2\x00" + material).hexdigest()[:32]


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def batch_id_for(tenant: str, families: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """Stable per (tenant, record set): a retry of the same records is the same batch."""

    ids: list[str] = []
    for family in sorted(families):
        for item in families[family]:
            ident = item.get("record_id") or f"{item.get('fact')}@{item.get('week')}"
            ids.append(f"{family}:{ident}")
    material = canonical_json({"tenant": tenant, "records": sorted(ids)})
    return hashlib.sha256(b"radient-guard-batch-id-v1\x00" + material).hexdigest()[:32]


_HEX32 = re.compile(r"[0-9a-f]{32}")
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_WEEK = re.compile(r"[0-9]{4}-W[0-9]{2}")


def _is_day(value: Any) -> bool:
    if not isinstance(value, str) or not _DAY.fullmatch(value):
        return False
    try:
        _dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def validate_record(family: str, record: Mapping[str, Any]) -> bool:
    """True when every KEY and VALUE of ``record`` is inside ``family``'s closed grammar.

    The same vocabularies the producers' record types enforce at creation
    (``decisions.GuardDecisionRecord``, ``activity.TaskTimeRecord`` /
    ``ReviewCycleRecord``, ``posture.FACTS``), re-applied here because a record
    is stored as JSON and read back unvalidated: this is the one place every
    producer's output passes, so it is where "enum-only" is actually enforced.
    Never raises.
    """

    allowed = FAMILY_KEYS.get(family)
    if allowed is None or not isinstance(record, Mapping):
        return False
    keys = set(record)
    if not keys <= allowed:
        return False
    try:
        if family == FAMILY_POSTURE:
            return (
                keys == allowed
                and record["schema"] == _pst.POSTURE_SCHEMA
                and record["fact"] in _pst.FACTS
                and isinstance(record["bit"], int)
                and not isinstance(record["bit"], bool)
                and record["bit"] in (0, 1)
                and isinstance(record["week"], str)
                and _WEEK.fullmatch(record["week"]) is not None
            )
        if not isinstance(record.get("record_id"), str) or not _HEX32.fullmatch(
            record["record_id"]
        ):
            return False
        if not _is_day(record.get("day")):
            return False
        if family == FAMILY_DECISIONS:
            if not (
                _DECISION_REQUIRED_KEYS <= keys <= allowed
                and record["schema"] == _dec.DECISION_SCHEMA
                and record["outcome"] in _dec.OUTCOMES
                and record["rule_class"] in _dec.RULE_CLASSES
                and record["tool_class"] in _dec.TOOL_CLASSES
            ):
                return False
            for opt_key in keys - _DECISION_REQUIRED_KEYS:
                if not _valid_decision_optional_field(opt_key, record[opt_key]):
                    return False
            return True
        if family == FAMILY_TASK_TIME:
            done = record.get("terminal_state") == _act.TERMINAL_DONE
            return (
                record["schema"] == _act.TASK_SCHEMA
                and record["workflow_class"] in _act.WORKFLOW_CLASSES
                and record["terminal_state"] in _act.TERMINAL_STATES
                # A completed task carries a band; every other state carries none.
                and (
                    record.get("active_duration_band") in _act.DURATION_BAND_NAMES
                    if done
                    else "active_duration_band" not in record
                )
            )
        if family == FAMILY_REVIEW_CYCLES:
            return (
                keys == allowed
                and record["schema"] == _act.REVIEW_SCHEMA
                and record["terminal_outcome"] in _act.REVIEW_OUTCOMES
                and record["rounds_band"] in _act.ROUNDS_BANDS
                and record["source"] == _act.REVIEW_SOURCE_HARNESS
            )
    except (KeyError, TypeError):
        # A missing key, or an unhashable value in a set test: not a record.
        return False
    return False


def legacy_event(family: str, record: Mapping[str, Any]) -> dict[str, Any]:
    if family == FAMILY_DECISIONS:
        return {k: v for k, v in record.items() if k not in _DECISION_OPTIONAL_KEYS}
    return dict(record)


def build_payload(
    *,
    tenant: str,
    install_id: str,
    collection_rev: int,
    revocation_gen: int,
    families: Mapping[str, Sequence[Mapping[str, Any]]],
    ts: int,
    namespace_epoch: int | None = None,
    nonce: str | None = None,
    observability_enrichment: bool = False,
    team_names: Mapping[str, _team_names.NameProof] | None = None,
) -> dict[str, Any]:
    """The signed v2 work-only payload. Refuses posture, unknown families, and bad values.

    Three decision projections, each keeping the same per-record IDs:
    NAMED (enrichment plus a proven ``team_label``/``team_grant`` pair), ENRICHED
    UNNAMED (the default when the server accepts enrichment) and LEGACY (the
    six-key core). ``team_names`` maps ``record_id`` to a name the caller has
    already proven equal to the eligible bound name; any queued ``team_label``
    text NOT backed by such a proof is discarded here, at signing, because the
    queued copy is only text the buffer happened to capture. With names
    disabled (:func:`team_names.names_enabled`) no proof is honoured, so the
    signed bytes are exactly what the enriched/legacy projections always were.
    """

    payload: dict[str, Any] = {
        "schema": BATCH_SCHEMA,
        "tenant": tenant,
        "install_id": install_id,
        "collection_rev": int(collection_rev),
        "revocation_gen": int(revocation_gen),
        "nonce": nonce or secrets.token_hex(16),
        "ts": int(ts),
    }
    epoch = _validate_epoch(namespace_epoch)
    if epoch is not None:
        payload["namespace_epoch"] = epoch
    clean: dict[str, list[dict[str, Any]]] = {}
    for family, records in families.items():
        if family == FAMILY_POSTURE:
            # Server refuses posture in work-only guard_batch_v2.
            raise ValueError("posture is not supported in guard_batch_v2")
        allowed = FAMILY_KEYS.get(family)
        if allowed is None:
            raise ValueError("unknown guard ingest family")
        rows = []
        for record in records:
            if not set(record) <= allowed:
                raise ValueError("guard ingest record carries a field outside its family")
            entry = dict(record)
            if family == FAMILY_DECISIONS:
                if observability_enrichment is True:
                    # A selected local team is not evidence its display name is in
                    # the tenant's Hub. Do not send it without a verified name match.
                    entry.pop("team_label", None)
                    entry.pop("model_id", None)
                    if (model := canonical_observability_model(record.get("model_id"))) is not None:
                        entry["model_id"] = model
                else:
                    entry = legacy_event(family, entry)
            if not validate_record(family, entry):
                # Never echo the value: it is exactly what must not travel.
                raise ValueError("guard ingest record carries a value outside its closed grammar")
            if family == FAMILY_DECISIONS and observability_enrichment is True and team_names:
                # Attached AFTER validation: the queue grammar never admits a
                # ``team_grant`` key, so a stored row cannot smuggle one in. Only a
                # decision that qualifies as a security event may carry a name.
                named = _team_names.team_name_wire_fields(team_names.get(str(entry["record_id"])))
                if named and _team_names.qualifies_as_security_event(
                    entry.get("outcome"), entry.get("rule_class")
                ):
                    entry.update(named)
            rows.append(entry)
        if rows:
            clean[family] = rows
    payload.update(clean)
    payload["batch_id"] = batch_id_for(tenant, clean)
    if carries_observability_enrichment(payload):
        payload["batch_id"] = _enriched_batch_id(payload)
    return payload


def signing_key_id(key: Any) -> str:
    """The ``key_id`` that :func:`sign` stamps for ``key`` (derived from its PUBLIC half only).

    The dispatcher compares it with the envelope's own ``key_id`` under the gate so
    a signature parked across a key change is never sent.
    """

    from local_operator.guard import install_key

    return hashlib.sha256(install_key.public_raw(key)).hexdigest()[:32]


def _sign_domain(key: Any, domain: bytes, payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "payload": dict(payload),
        "alg": "Ed25519",
        "key_id": signing_key_id(key),
        "signature": _b64(key.sign(domain + canonical_json(dict(payload)))),
    }


def sign(key: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    """``{payload, alg, key_id, signature}`` -- v2 batch signing domain."""

    return _sign_domain(key, BATCH_SIGNING_DOMAIN, payload)


def trace_for_upload(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Repair newly invalid optional fields from old queued rows, without changing IDs."""
    entry = dict(trace)
    for key in (_TRACE_ENRICHMENT_KEYS | {"model_id", "team_label"}) & (entry.keys()):
        if not _valid_trace_optional_field(key, entry[key]):
            del entry[key]
    if all(
        _valid_trace_optional_field(key, entry[key])
        for key in _TRACE_USD_COST_FIELDS & entry.keys()
    ) and not _valid_cost_split(entry):
        for key in ("billed_usd_cost", "subscription_usd_cost", "billing_mode"):
            entry.pop(key, None)
    return entry


def strip_work_safety(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``trace`` with ``work_safety_v1`` removed."""

    return {k: v for k, v in trace.items() if k != "work_safety_v1"}


def strip_friction(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``trace`` with ``friction_v1`` removed."""

    return {k: v for k, v in trace.items() if k != "friction_v1"}


def legacy_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in trace.items() if k not in _TRACE_ENRICHMENT_KEYS}


def _enriched_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    entry = dict(trace)
    entry.pop("model_id", None)
    if (model := canonical_observability_model(trace.get("model_id"))) is not None:
        entry["model_id"] = model
    # Local MCP configuration and Hub status labels aren't a trusted name
    # catalogue. Keep their existing health/freshness counts, not the names.
    for name_key in ("mcp_unhealthy_servers", "stale_team_names", "stale_skill_names"):
        entry.pop(name_key, None)
    return entry


def build_trace_payload(
    *,
    tenant: str,
    install_id: str,
    collection_rev: int,
    revocation_gen: int,
    traces: Sequence[Mapping[str, Any]],
    ts: int,
    namespace_epoch: int | None = None,
    nonce: str | None = None,
    observability_enrichment: bool = False,
) -> dict[str, Any]:
    """Build a signed ``guard_trace_v2`` payload for ``POST /v1/guard/traces``."""

    if not traces or len(traces) > MAX_TRACES_PER_BATCH:
        raise ValueError(
            f"guard trace batch must contain between 1 and {MAX_TRACES_PER_BATCH} traces"
        )
    clean: list[dict[str, Any]] = []
    projected_differently = False
    for raw in traces:
        legacy = legacy_trace(raw)
        trace = raw if observability_enrichment is True else legacy
        if not validate_trace_record(trace):
            raise ValueError("guard trace record carries a value outside its closed grammar")
        if observability_enrichment is True:
            trace = _enriched_trace(trace)
            projected_differently |= trace != legacy
        # Distinct batch_id whenever work_safety_v1 or friction_v1 is carried so
        # retries after stripping an optional block never collide with 409 guard_replay.
        projected_differently |= "work_safety_v1" in trace or "friction_v1" in trace
        entry: dict[str, Any] = {
            "trace_id": trace["trace_id"],
            "day": trace["day"],
            "workflow_class": trace["workflow_class"],
            "outcome": trace["outcome"],
            "spans": [dict(s) for s in trace["spans"]],
        }
        if "work_safety_v1" in trace:
            from .work_safety import validated

            evidence = validated(trace["work_safety_v1"])
            if evidence is None or namespace_epoch is None:
                raise ValueError("signed work safety requires valid evidence and namespace_epoch")
            # Fresh containers: nested counters cannot mutate between validation
            # and signing via the queue row or a producer's mutable dictionary.
            entry["work_safety_v1"] = evidence.wire()
        for opt_key in sorted(_TRACE_RECORD_OPTIONAL_KEYS):
            if opt_key in trace:
                val = trace[opt_key]
                if opt_key in _TRACE_USD_COST_FIELDS:
                    entry[opt_key] = float(val)
                elif opt_key in ("error_breakdown", "retry_breakdown", "cache_break_breakdown"):
                    entry[opt_key] = dict(val)
                elif opt_key == "mcp_unhealthy_servers":
                    entry[opt_key] = [dict(item) for item in val]
                elif opt_key in ("stale_team_names", "stale_skill_names"):
                    entry[opt_key] = list(val)
                elif opt_key == "friction_v1":
                    entry[opt_key] = dict(val)
                else:
                    entry[opt_key] = val
        clean.append(entry)
    epoch = _validate_epoch(namespace_epoch)
    if epoch is None and any("work_safety_v1" in item for item in clean):
        raise ValueError("work_safety_v1 requires a signed namespace_epoch")
    payload: dict[str, Any] = {
        "schema": TRACE_SCHEMA,
        "tenant": tenant,
        "install_id": install_id,
        "batch_id": trace_batch_id_for(tenant, clean),
        "collection_rev": int(collection_rev),
        "revocation_gen": int(revocation_gen),
        "nonce": nonce or secrets.token_hex(16),
        "ts": int(ts),
        "traces": clean,
    }
    if epoch is not None:
        payload["namespace_epoch"] = epoch
    if projected_differently:
        payload["batch_id"] = _enriched_batch_id(payload)
    return payload


build_trace_batch = build_trace_payload


def sign_trace(key: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    """``{payload, alg, key_id, signature}`` -- v2 trace signing domain."""

    return _sign_domain(key, TRACE_SIGNING_DOMAIN, payload)


def carries_observability_enrichment(payload: Mapping[str, Any]) -> bool:
    """Whether the actual signed payload (not the queued copy) used additive keys."""

    if payload.get("schema") == REPORT_ACTION_SCHEMA:
        return "model_id" in payload or "team_label" in payload
    return any(
        _DECISION_OPTIONAL_KEYS.intersection(row) for row in payload.get("decisions", ())
    ) or any(_TRACE_ENRICHMENT_KEYS.intersection(row) for row in payload.get("traces", ()))


def carries_team_name(payload: Mapping[str, Any]) -> bool:
    """Whether a signed batch carries any decision team name (or its grant handle)."""

    return any("team_label" in row or "team_grant" in row for row in payload.get("decisions", ()))


def _enriched_batch_id(payload: Mapping[str, Any]) -> str:
    # Go receipts bind the batch ID to the record bytes (excluding nonce/ts).
    # A lost response can be retried after a capability change. The two wire
    # projections need distinct receipts but keep the same per-record identities.
    stable = {k: v for k, v in payload.items() if k not in ("nonce", "ts", "batch_id")}
    return hashlib.sha256(
        b"guard-observability-enrichment-v1\x00" + canonical_json(stable)
    ).hexdigest()[:32]


def is_wire_rejection(status_code: int | None, code: str) -> bool:
    # Both supported Go parsers return this pair before accepting a malformed write.
    # Never use a timeout, generic 4xx/5xx, or permission error as a rollback signal.
    return status_code == 400 and code == "guard_invalid_request"


def _matches_batch_receipt(result: Any, envelope: Mapping[str, Any]) -> bool:
    return isinstance(result, Mapping) and result.get("batch_id") == envelope["payload"]["batch_id"]


def send_traces(transport: GuardTraceTransport, envelope: Mapping[str, Any]) -> IngestResult:
    """Send one trace batch; never raises (a failure is a classified result)."""

    try:
        result = transport.guard_ingest_traces(envelope)
    except Exception as exc:  # noqa: BLE001 -- classified, never propagated
        code = str(getattr(exc, "code", "") or "guard_trace_ingest_failed")
        return IngestResult(classify(code), code, status_code=getattr(exc, "status_code", None))
    if not _matches_batch_receipt(result, envelope):
        return IngestResult("retry", "guard_batch_receipt_missing")
    rejected = 0
    codes: list[tuple[str, str]] = []
    if isinstance(result, Mapping):
        raw_rejected = result.get("rejected")
        if isinstance(raw_rejected, list):
            rejected = len(raw_rejected)
            for entry in raw_rejected:
                if isinstance(entry, Mapping) and isinstance(entry.get("code"), str):
                    codes.append(("traces", entry["code"]))
    return IngestResult(
        "accepted",
        rejected=rejected,
        rejected_codes=tuple(sorted(set(codes))),
    )


def build_report_action_payload(
    *,
    tenant: str,
    install_id: str,
    revocation_gen: int,
    kind: str,
    ts: int,
    namespace_epoch: int | None = None,
    nonce: str | None = None,
    detection_category: str | None = None,
    rule_source: str | None = None,
    friction_kind: str | None = None,
    harness: str | None = None,
    client_version: str | None = None,
    team_label: str | None = None,
    model_id: str | None = None,
    guardrails_enabled: bool | None = None,
    critical_override: bool | None = None,
    observability_enrichment: bool = False,
) -> dict[str, Any]:
    """Build ``guard_report_action_v2`` payload for ``POST /v1/guard/report-actions``."""

    from .reports import REPORT_KINDS

    if kind not in REPORT_KINDS:
        raise ValueError("unknown guard report kind")
    if kind == "unnecessary_blocking":
        if friction_kind is None or friction_kind not in _friction.FRICTION_KIND_SET:
            raise ValueError("unnecessary_blocking guard report requires a valid friction_kind")
        if detection_category is not None or rule_source is not None:
            raise ValueError(
                "detection_category and rule_source are not allowed for unnecessary_blocking"
            )
    elif friction_kind is not None:
        raise ValueError("friction_kind is only allowed for unnecessary_blocking guard reports")
    payload: dict[str, Any] = {
        "schema": REPORT_ACTION_SCHEMA,
        "tenant": tenant,
        "install_id": install_id,
        "revocation_gen": int(revocation_gen),
        "kind": kind,
        "origin": REPORT_ORIGIN_SETTINGS,
        "nonce": nonce or secrets.token_hex(16),
        "ts": int(ts),
    }
    epoch = _validate_epoch(namespace_epoch)
    if epoch is not None:
        payload["namespace_epoch"] = epoch
    if friction_kind is not None:
        payload["friction_kind"] = friction_kind
    if detection_category is not None:
        if detection_category not in REPORT_DETECTION_CATEGORIES:
            raise ValueError("unknown guard report detection_category")
        payload["detection_category"] = detection_category
    if rule_source is not None:
        if rule_source not in REPORT_RULE_SOURCES:
            raise ValueError("unknown guard report rule_source")
        payload["rule_source"] = rule_source
    if harness is not None:
        if not _valid_trace_optional_field("harness", harness):
            raise ValueError("invalid guard report harness")
        payload["harness"] = harness
    if client_version is not None:
        if not _valid_trace_optional_field("client_version", client_version):
            raise ValueError("invalid guard report client_version")
        payload["client_version"] = client_version
    if observability_enrichment is True and team_label is not None:
        if not _valid_trace_optional_field("team_label", team_label):
            raise ValueError("invalid guard report team_label")
        payload["team_label"] = team_label
    if observability_enrichment is True and model_id is not None:
        if not _valid_trace_optional_field("model_id", model_id):
            raise ValueError("invalid guard report model_id")
        payload["model_id"] = model_id
    if guardrails_enabled is not None:
        if type(guardrails_enabled) is not bool:
            raise ValueError("invalid guard report guardrails_enabled")
        payload["guardrails_enabled"] = guardrails_enabled
    if critical_override is not None:
        if type(critical_override) is not bool:
            raise ValueError("invalid guard report critical_override")
        payload["critical_override"] = critical_override
    return payload


def sign_report_action(key: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    """``{payload, alg, key_id, signature}`` -- v2 report-action create domain."""

    return _sign_domain(key, REPORT_ACTION_SIGNING_DOMAIN, payload)


def build_report_consume_payload(
    *,
    install_id: str,
    action_id: str,
    digest: str,
    revocation_gen: int,
    ts: int,
    namespace_epoch: int | None = None,
    nonce: str | None = None,
) -> dict[str, Any]:
    """Build ``guard_report_consume_v2`` payload for ``POST /v1/guard/report-actions/consume``.

    Matches ``agent-server`` ``ConsumePayloadV2`` (``DecodeStrict``): carries no
    ``tenant`` field because ``action_id`` + ``digest`` already bind the tenant
    server-side.
    """

    if not isinstance(action_id, str) or not action_id:
        raise ValueError("report consume requires action_id")
    if not isinstance(digest, str) or not digest:
        raise ValueError("report consume requires digest")
    payload: dict[str, Any] = {
        "schema": REPORT_CONSUME_SCHEMA,
        "install_id": install_id,
        "action_id": action_id,
        "digest": digest,
        "revocation_gen": int(revocation_gen),
        "nonce": nonce or secrets.token_hex(16),
        "ts": int(ts),
    }
    epoch = _validate_epoch(namespace_epoch)
    if epoch is not None:
        payload["namespace_epoch"] = epoch
    return payload


def sign_report_consume(key: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    """``{payload, alg, key_id, signature}`` -- v2 report-action consume domain."""

    return _sign_domain(key, REPORT_CONSUME_SIGNING_DOMAIN, payload)


@dataclass(frozen=True)
class IngestResult:
    """How the producers must treat one send."""

    #: accepted | revoked | device_revoked | paused | drop | split | resign
    #: | unavailable | retry
    kind: str
    code: str = ""
    refused_families: tuple[str, ...] = field(default_factory=tuple)
    #: Records A3 rejected one by one inside the 200 (``<family>.rejected[]``:
    #: ``guard_day_closed`` and the like). Counted for the log only; they are
    #: retired with the rest of the batch because they can never count.
    rejected: int = 0
    #: ``(family, code)`` for each of those per-record rejections. The producers
    #: need the CODE for exactly one decision: a posture ``guard_day_closed`` is
    #: "too late", so that week is dropped rather than recorded as delivered.
    rejected_codes: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    status_code: int | None = None


def classify(code: str) -> str:
    if code in REVOKED_CODES:
        return "revoked"
    if code in DEVICE_REVOKED_CODES:
        return "device_revoked"
    if code in PAUSED_CODES:
        return "paused"
    if code in DROP_CODES:
        return "drop"
    if code in SPLIT_CODES:
        return "split"
    if code in RESIGN_CODES:
        return "resign"
    if code in UNAVAILABLE_CODES:
        return "unavailable"
    # 401, 429 guard_rate_limited, 5xx, transport errors and any code A3 does
    # not list: the records are still valid; back off and try again.
    return "retry"


def send(transport: GuardIngestTransport, envelope: Mapping[str, Any]) -> IngestResult:
    """Send one batch; never raises (a failure is a classified result)."""

    try:
        result = transport.guard_ingest(envelope)
    except Exception as exc:  # noqa: BLE001 -- classified, never propagated
        code = str(getattr(exc, "code", "") or "guard_ingest_failed")
        return IngestResult(classify(code), code, status_code=getattr(exc, "status_code", None))
    if not _matches_batch_receipt(result, envelope):
        return IngestResult("retry", "guard_batch_receipt_missing")
    refused: tuple[str, ...] = ()
    rejected = 0
    codes: list[tuple[str, str]] = []
    if isinstance(result, Mapping):
        raw = result.get("refused_fields")
        if isinstance(raw, list):
            refused = tuple(sorted(str(item) for item in raw if item in FAMILY_KEYS))
        for family in FAMILY_KEYS:
            detail = result.get(family)
            if isinstance(detail, Mapping) and isinstance(detail.get("rejected"), list):
                rejected += len(detail["rejected"])
                for entry in detail["rejected"]:
                    if isinstance(entry, Mapping) and isinstance(entry.get("code"), str):
                        codes.append((family, entry["code"]))
    return IngestResult(
        "accepted",
        refused_families=refused,
        rejected=rejected,
        rejected_codes=tuple(sorted(set(codes))),
    )


__all__ = [
    "BATCH_SCHEMA",
    "BATCH_SIGNING_DOMAIN",
    "DEVICE_REVOKED_CODES",
    "DROP_CODES",
    "FAMILY_CAPS",
    "FAMILY_DECISIONS",
    "FAMILY_KEYS",
    "FAMILY_POSTURE",
    "FAMILY_REVIEW_CYCLES",
    "FAMILY_TASK_TIME",
    "MAX_RECORDS_PER_FAMILY",
    "MAX_TRACES_PER_BATCH",
    "PAUSED_CODES",
    "REPORT_ACTION_SCHEMA",
    "REPORT_ACTION_SIGNING_DOMAIN",
    "REPORT_CONSUME_SCHEMA",
    "REPORT_CONSUME_SIGNING_DOMAIN",
    "REPORT_DETECTION_CATEGORIES",
    "REPORT_ORIGIN_SETTINGS",
    "REPORT_RULE_SOURCES",
    "RESIGN_CODES",
    "REVOKED_CODES",
    "SPLIT_CODES",
    "TRACE_BILLING_MODES",
    "TRACE_CACHE_BREAK_CATEGORIES",
    "TRACE_EFFORTS",
    "TRACE_ERROR_CATEGORIES",
    "TRACE_MCP_UNHEALTHY_STATUSES",
    "TRACE_RETRY_CATEGORIES",
    "TRACE_SCHEMA",
    "TRACE_SIGNING_DOMAIN",
    "TRACE_SURFACES",
    "UNAVAILABLE_CODES",
    "GuardIngestTransport",
    "GuardTraceTransport",
    "IngestResult",
    "batch_id_for",
    "build_payload",
    "build_report_action_payload",
    "build_report_consume_payload",
    "build_trace_batch",
    "build_trace_payload",
    "classify",
    "sanitize_decision_metadata",
    "sanitize_trace_enrichment",
    "send",
    "send_traces",
    "sign",
    "sign_report_action",
    "sign_report_consume",
    "sign_trace",
    "trace_batch_id_for",
    "validate_record",
    "validate_trace_record",
]
