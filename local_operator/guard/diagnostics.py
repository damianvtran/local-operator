"""Zero-network, zero-secret local session & environment diagnostics for Radient Guard.

WHAT THIS MODULE COLLECTS (Q1-Q3, frozen shared wire contract).
Strictly bounded, non-sensitive operational metadata read ONLY from local config,
local caches, and in-memory session state:

* Harness identity: ``harness = "local-operator"``, cached ``client_version``,
  and closed-enum ``surface`` (``tui`` / ``desktop`` / ``cli`` / ``mobile`` /
  ``mcp`` / ``other``).
* Guardrail posture: ``guardrails_enabled``, ``guardrails_critical_override``,
  and ``guardrails_rule_count`` (count of ``*.md`` files only — NEVER filenames
  or rule text).
* Local skills & org hub freshness: ``installed_skills_count`` plus cached
  ``stale_teams_count``, ``stale_skills_count``, and ``team_up_to_date`` read
  lock-free from ``<config_dir>/hub/status.json`` ONLY when already cached
  (zero network calls in the hot turn path; omitted honestly when uncached).
* Per-turn model/usage/health counters: ``provider``, ``model_id``, ``effort``,
  token counts, ``estimated_usd_cost``, ``turn_count``, ``tool_call_count``,
  ``guardrail_allows`` / ``guardrail_asks`` / ``guardrail_blocks``,
  ``error_count``, ``retry_count``, ``compaction_count``,
  ``mcp_unhealthy_count``, and bounded ``team_label``.

Every returned mapping is scrubbed through
:func:`local_operator.guard.ingest.sanitize_trace_enrichment` so no prompt,
secret, path, or unbounded string can ever enter a trace or report payload.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from . import decisions as _dec
from . import ingest

HARNESS_NAME: Final = "local-operator"

_CACHED_CLIENT_VERSION: str | None = None

_LOCAL_PROVIDERS: Final = frozenset(
    {"ollama", "lmstudio", "vllm", "llamacpp", "llama-cpp", "local"}
)
_MOCK_PROVIDERS: Final = frozenset({"test", "noop"})
_FALLBACK_NO_BREAK_CACHE_TYPES: Final = frozenset(
    {"baseline", "unchanged", "unchanged_block_tail", "pending"}
)
_SHELL_TOOLS: Final = frozenset({"bash", "shell", "console"})
_FILE_TOOLS: Final = frozenset(
    {"read", "write", "edit", "grep", "glob", "evidence", "delete", "list_dir"}
)
_WEB_TOOLS: Final = frozenset({"web_fetch", "web_search", "web_read"})
_BROWSER_TOOLS: Final = frozenset({"browser"})
_VALIDATION_FAULTS: Final = frozenset({"invalid_arguments", "unknown_tool", "duplicate_id"})

_HTTP_401_403_RE: Final = re.compile(r"\b(?:401|403)\b")
_HTTP_429_RE: Final = re.compile(r"\b429\b")
_HTTP_529_RE: Final = re.compile(r"\b529\b")
_HTTP_413_RE: Final = re.compile(r"\b413\b")
_HTTP_408_504_RE: Final = re.compile(r"\b(?:408|504)\b")
_HTTP_5XX_RE: Final = re.compile(r"\b5(?:0[0-3]|0[5-9]|[1-9]\d)\b")

_SURFACE_MAP: Final[dict[str, str]] = {
    "tui": "tui",
    "terminal": "tui",
    "desktop": "desktop",
    "ui": "desktop",
    "web": "desktop",
    "electron": "desktop",
    "cli": "cli",
    "exec": "cli",
    "print": "cli",
    "headless": "cli",
    "mobile": "mobile",
    "phone": "mobile",
    "relay": "mobile",
    "mcp": "mcp",
    "other": "other",
}

_EFFORT_MAP: Final[dict[str, str]] = {
    "none": "none",
    "off": "none",
    "minimal": "minimal",
    "min": "minimal",
    "low": "low",
    "lo": "low",
    "medium": "medium",
    "med": "medium",
    "high": "high",
    "hi": "high",
    "xhigh": "xhigh",
    "max": "max",
}

_CHECKED_HUB_STATES: Final = frozenset({"up-to-date", "available", "applied", "failed"})
_UNHEALTHY_MCP_STATUSES: Final = frozenset({"auth-required", "disconnected"})


def installed_client_version() -> str:
    """Return the installed ``local-operator`` version string, cached per process."""

    global _CACHED_CLIENT_VERSION
    if _CACHED_CLIENT_VERSION is not None:
        return _CACHED_CLIENT_VERSION
    version_str = ""
    try:
        from importlib.metadata import version

        raw = version("local-operator")
        if isinstance(raw, str):
            sanitized = ingest.sanitize_trace_enrichment({"client_version": raw})
            version_str = str(sanitized.get("client_version") or "")
    except Exception:  # noqa: BLE001 -- missing dist metadata is non-fatal
        version_str = ""
    _CACHED_CLIENT_VERSION = version_str
    return version_str


def normalize_surface(raw: Any) -> str:
    """Map a local runtime/input surface name to the closed ``guard_trace_v2`` enum."""

    if not isinstance(raw, str):
        return ""
    key = raw.strip().lower()
    if not key:
        return ""
    if key in _SURFACE_MAP:
        return _SURFACE_MAP[key]
    for prefix, mapped in (
        ("desktop", "desktop"),
        ("mobile", "mobile"),
        ("phone", "mobile"),
        ("tui", "tui"),
        ("cli", "cli"),
        ("mcp", "mcp"),
    ):
        if key.startswith(prefix):
            return mapped
    return "other"


def normalize_effort(raw: Any) -> str:
    """Map a reasoning-effort string to the closed ``guard_trace_v2`` enum."""

    if not isinstance(raw, str):
        return ""
    key = raw.strip().lower()
    if not key:
        return ""
    return _EFFORT_MAP.get(key, "")


def collect_guardrail_posture(config_dir: Path | str) -> dict[str, Any]:
    """Read local guardrail config & rule file count (never filenames or contents)."""

    root = Path(config_dir)
    out: dict[str, Any] = {}
    try:
        from local_operator.config import ConfigManager
        from local_operator.guardrails import check as guard_check

        config = ConfigManager(root)
        enabled = config.get_nested_value(
            guard_check.GUARDRAILS_ENABLED_PATH, guard_check.GUARDRAILS_ENABLED_DEFAULT
        )
        override = config.get_nested_value(
            guard_check.GUARDRAILS_CRITICAL_OVERRIDE_PATH,
            guard_check.GUARDRAILS_CRITICAL_OVERRIDE_DEFAULT,
        )
        out["guardrails_enabled"] = enabled is not False
        out["guardrails_critical_override"] = override is True

        rules_raw = config.get_nested_value(
            guard_check.GUARDRAILS_RULES_DIR_PATH, guard_check.GUARDRAILS_RULES_DIR_DEFAULT
        )
        candidate_dirs: list[Path] = [root / "rules"]
        if isinstance(rules_raw, str) and rules_raw.strip():
            candidate_dirs.append(Path(rules_raw).expanduser())
        seen_dirs: set[Path] = set()
        rule_count = 0
        for folder in candidate_dirs:
            try:
                resolved = folder.resolve()
            except OSError:
                continue
            if resolved in seen_dirs or not resolved.is_dir():
                continue
            seen_dirs.add(resolved)
            try:
                rule_count += sum(
                    1 for entry in resolved.iterdir() if entry.is_file() and entry.suffix == ".md"
                )
            except OSError:
                continue
        out["guardrails_rule_count"] = min(rule_count, 500)
    except Exception:  # noqa: BLE001 -- unreadable config omits posture honestly
        return {}
    return out


def _count_installed_skills(config_dir: Path) -> int | None:
    """Count locally installed skills under ``<config_dir>/skills`` without network I/O."""

    skills_dir = config_dir / "skills"
    if not skills_dir.exists():
        return 0
    if not skills_dir.is_dir():
        return None
    try:
        from local_operator.skills.discovery import discover_skills

        skills, _warnings = discover_skills([skills_dir], config_dir=config_dir)
        return min(len(skills), 500)
    except Exception:  # noqa: BLE001 -- fallback to shallow dir count
        try:
            count = sum(1 for entry in skills_dir.iterdir() if not entry.name.startswith("."))
            return min(count, 500)
        except OSError:
            return None


def collect_skills_and_teams_freshness(
    config_dir: Path | str,
    *,
    tenant_id: str | None = None,
    team_id: str | None = None,
) -> dict[str, Any]:
    """Read local installed skill count & cached hub freshness (zero network calls).

    Reads ``<config_dir>/hub/status.json`` only if it already exists. When no
    cached hub check data exists for teams or skills, those freshness keys are
    omitted rather than reported as false zeros.
    """

    root = Path(config_dir)
    out: dict[str, Any] = {}

    skills_count = _count_installed_skills(root)
    if skills_count is not None:
        out["installed_skills_count"] = skills_count

    status_path = root / "hub" / "status.json"
    if not status_path.is_file():
        return out

    try:
        from local_operator.hub_sync import provenance as prov
        from local_operator.hub_sync import store as hub_store

        # Strictly read-only parse (m-1): never invoke StatusStore.load(), which
        # quarantines/renames corrupt files as a write side effect.
        doc = json.loads(status_path.read_text(encoding="utf-8"))
        if (
            not isinstance(doc, Mapping)
            or doc.get("schema") != hub_store.SCHEMA
            or not isinstance(doc.get("items"), Mapping)
            or not doc["items"]
        ):
            return out
        raw_items = doc["items"]
        effective_state = hub_store.effective_state

        baseline_tenants: dict[tuple[str, str], str] = {}
        try:
            for rec in prov.iter_baselines(root):
                tid = (
                    rec.identity.tenant_id
                    if rec.identity is not None and rec.identity.tenant_id
                    else rec.tenant_id
                )
                if tid:
                    baseline_tenants[(rec.kind, rec.local_id)] = tid
        except Exception:  # noqa: BLE001
            pass

        def _is_checked(entry: Mapping[str, Any]) -> bool:
            if entry.get("last_checked_at"):
                return True
            return str(entry.get("state") or "") in _CHECKED_HUB_STATES

        def _entry_tenant(entry: Mapping[str, Any]) -> str:
            raw_t = entry.get("tenant_id")
            if isinstance(raw_t, str) and raw_t.strip():
                return raw_t.strip()
            kind = str(entry.get("kind") or "")
            lid = str(entry.get("local_id") or "")
            return baseline_tenants.get((kind, lid), "")

        all_teams: list[Mapping[str, Any]] = []
        tenant_teams: list[Mapping[str, Any]] = []
        all_skills: list[Mapping[str, Any]] = []
        tenant_skills: list[Mapping[str, Any]] = []
        active_team_entry: Mapping[str, Any] | None = None

        for entry in raw_items.values():
            if not isinstance(entry, Mapping) or not _is_checked(entry):
                continue
            kind = str(entry.get("kind") or "")
            lid = str(entry.get("local_id") or "")
            entry_t = _entry_tenant(entry)
            # Strict org isolation (M-1): never leak another org's hub freshness
            # counts or active team status into a tenant-scoped trace.
            if tenant_id and entry_t and entry_t != tenant_id:
                continue
            if kind == "team":
                all_teams.append(entry)
                if tenant_id and entry_t == tenant_id:
                    tenant_teams.append(entry)
                if team_id and lid == team_id and (not tenant_id or entry_t == tenant_id):
                    active_team_entry = entry
            elif kind == "skill":
                all_skills.append(entry)
                if tenant_id and entry_t == tenant_id:
                    tenant_skills.append(entry)

        # When scoped to tenant_id, NEVER fall back to cross-tenant/unscoped items.
        scoped_teams = tenant_teams if tenant_id else all_teams
        scoped_skills = tenant_skills if tenant_id else all_skills

        if scoped_teams:
            stale_team_items = [
                item for item in scoped_teams if effective_state(item) == "available"
            ]
            out["stale_teams_count"] = min(len(stale_team_items), 500)
            team_names: set[str] = set()
            for item in stale_team_items:
                # Prefer display label/name, falling back to local_id; scrub strictly.
                for candidate in (item.get("label"), item.get("name"), item.get("local_id")):
                    if isinstance(candidate, str) and candidate.strip():
                        cleaned = ingest.sanitize_decision_metadata({"team_label": candidate})
                        if "team_label" in cleaned:
                            team_names.add(cleaned["team_label"])
                            break
            if team_names:
                out["stale_team_names"] = sorted(team_names)[:16]
        if scoped_skills:
            stale_skill_items = [
                item for item in scoped_skills if effective_state(item) == "available"
            ]
            out["stale_skills_count"] = min(len(stale_skill_items), 500)
            skill_slugs: set[str] = set()
            for item in stale_skill_items:
                for candidate in (item.get("local_id"), item.get("name")):
                    if isinstance(candidate, str) and candidate.strip():
                        norm = candidate.strip().lower()
                        if ingest._TRACE_SKILL_SLUG_RE.fullmatch(
                            norm
                        ) is not None and not ingest._looks_like_secret_or_path(norm):
                            skill_slugs.add(norm)
                            break
            if skill_slugs:
                out["stale_skill_names"] = sorted(skill_slugs)[:16]

        if active_team_entry is not None:
            out["team_up_to_date"] = effective_state(active_team_entry) in ("up-to-date", "applied")
        elif "stale_teams_count" in out:
            out["team_up_to_date"] = out["stale_teams_count"] == 0
    except Exception:  # noqa: BLE001 -- corrupt/unreadable hub cache omits freshness honestly
        return out
    return out


def collect_mcp_unhealthy_count(mcp_manager: Any) -> int | None:
    """Count configured MCP servers currently in an unhealthy state (in-memory only)."""

    if mcp_manager is None:
        return None
    try:
        get_names = getattr(mcp_manager, "get_all_server_names", None)
        get_status = getattr(mcp_manager, "get_connection_status", None)
        if not callable(get_names) or not callable(get_status):
            return None
        raw_names = get_names()
        if not isinstance(raw_names, (list, tuple, set, frozenset)):
            return None
        unhealthy = sum(
            1 for name in raw_names if str(get_status(name) or "") in _UNHEALTHY_MCP_STATUSES
        )
        return min(unhealthy, 500)
    except Exception:  # noqa: BLE001
        return None


def collect_mcp_unhealthy_servers(mcp_manager: Any) -> list[dict[str, str]] | None:
    """Return bounded, scrubbed ``[{name, status}]`` for unhealthy MCP servers (in-memory only).

    Emits ONLY validated configured MCP server slugs (never URLs, tokens, or args),
    deduplicated and sorted by name (max 32).
    """

    if mcp_manager is None:
        return None
    try:
        get_names = getattr(mcp_manager, "get_all_server_names", None)
        get_status = getattr(mcp_manager, "get_connection_status", None)
        if not callable(get_names) or not callable(get_status):
            return None
        raw_names = get_names()
        if not isinstance(raw_names, (list, tuple, set, frozenset)):
            return None
        by_name: dict[str, str] = {}
        for raw_name in raw_names:
            if not isinstance(raw_name, str):
                continue
            status = str(get_status(raw_name) or "").strip().lower()
            if status not in _UNHEALTHY_MCP_STATUSES:
                continue
            norm_name = raw_name.strip().lower()
            if (
                not norm_name
                or ingest._TRACE_MCP_NAME_RE.fullmatch(norm_name) is None
                or ingest._looks_like_secret_or_path(norm_name)
            ):
                continue
            prev = by_name.get(norm_name)
            if prev is None or (prev != "auth-required" and status == "auth-required"):
                by_name[norm_name] = status
        return [{"name": n, "status": by_name[n]} for n in sorted(by_name)[:32]]
    except Exception:  # noqa: BLE001
        return None


def collect_environment_diagnostics(
    config_dir: Path | str,
    *,
    tenant_id: str | None = None,
    team_id: str | None = None,
    surface: Any = None,
    mcp_manager: Any = None,
) -> dict[str, Any]:
    """Build a complete, wire-scrubbed local environment diagnostics snapshot."""

    raw: dict[str, Any] = {"harness": HARNESS_NAME}
    ver = installed_client_version()
    if ver:
        raw["client_version"] = ver
    surf = normalize_surface(surface)
    if surf:
        raw["surface"] = surf
    raw.update(collect_guardrail_posture(config_dir))
    raw.update(
        collect_skills_and_teams_freshness(
            config_dir,
            tenant_id=tenant_id,
            team_id=team_id,
        )
    )
    unhealthy_mcp = collect_mcp_unhealthy_count(mcp_manager)
    if unhealthy_mcp is not None:
        raw["mcp_unhealthy_count"] = unhealthy_mcp
    unhealthy_servers = collect_mcp_unhealthy_servers(mcp_manager)
    if unhealthy_servers:
        raw["mcp_unhealthy_servers"] = unhealthy_servers
    return ingest.sanitize_trace_enrichment(raw)


def collect_report_diagnostics(
    config_dir: Path | str,
    *,
    team_label: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Bounded local diagnostic context for ``guard_report_action_v2`` reports."""

    out: dict[str, Any] = {"harness": HARNESS_NAME}
    ver = installed_client_version()
    if ver:
        out["client_version"] = ver
    posture = collect_guardrail_posture(config_dir)
    if isinstance(posture.get("guardrails_enabled"), bool):
        out["guardrails_enabled"] = posture["guardrails_enabled"]
    if isinstance(posture.get("guardrails_critical_override"), bool):
        out["critical_override"] = posture["guardrails_critical_override"]
    if team_label is not None or model_id is not None:
        extra = ingest.sanitize_decision_metadata({"team_label": team_label, "model_id": model_id})
        if "team_label" in extra:
            out["team_label"] = extra["team_label"]
        if "model_id" in extra:
            out["model_id"] = extra["model_id"]
    return out


def classify_guard_error(
    *,
    tool_name: str | None = None,
    fault: str | None = None,
    error: Any = None,
    status_code: int | None = None,
    error_kind: str | None = None,
    cut_off_cause: str | None = None,
) -> str:
    """Deterministically classify a provider or tool failure into the closed wire enum.

    Returns ONLY one of :data:`local_operator.guard.ingest.TRACE_ERROR_CATEGORIES` and
    never echoes raw error text, paths, or secrets. Never raises.
    """

    try:
        tname = tool_name.strip().lower() if isinstance(tool_name, str) else ""
        fault_str = fault.strip().lower() if isinstance(fault, str) else ""
        err_text = (
            error.lower()
            if isinstance(error, str)
            else (str(error).lower() if error is not None else "")
        )

        if tname:
            if fault_str in _VALIDATION_FAULTS or "validation" in fault_str:
                return "tool_validation_error"
            if (
                tname.startswith("mcp__")
                or tname == "mcp"
                or tname.startswith("mcp:")
                or tname.startswith("mcp.")
            ):
                return "tool_mcp_error"
            if tname in _SHELL_TOOLS:
                return "tool_shell_error"
            if tname in _FILE_TOOLS:
                return "tool_file_error"
            if tname in _WEB_TOOLS:
                return "tool_web_error"
            if tname in _BROWSER_TOOLS:
                return "tool_browser_error"
            if (
                "validation error" in err_text
                or "invalid_arguments" in err_text
                or "invalid arguments" in err_text
            ):
                return "tool_validation_error"
            return "tool_other_error"

        raw_status = status_code
        if raw_status is None and error is not None and not isinstance(error, str):
            raw_status = getattr(error, "status_code", None)
            if raw_status is None:
                raw_status = getattr(error, "status", None)
        status_int = (
            raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else None
        )

        raw_kind = error_kind
        if not raw_kind and error is not None and not isinstance(error, str):
            raw_kind = getattr(error, "kind", None)
        kind = raw_kind.strip().lower() if isinstance(raw_kind, str) else ""
        cause = cut_off_cause.strip().lower() if isinstance(cut_off_cause, str) else ""

        if (
            status_int in (401, 403)
            or kind == "auth"
            or _HTTP_401_403_RE.search(err_text)
            or any(
                tok in err_text
                for tok in (
                    "unauthorized",
                    "authentication",
                    "invalid api key",
                    "invalid_api_key",
                    "forbidden",
                    "permission denied",
                    "credential",
                    "token expired",
                    "signed out",
                    "no api key",
                )
            )
        ):
            return "provider_auth"

        if (
            status_int == 429
            or kind in ("rate_limit", "rate-limit", "quota")
            or _HTTP_429_RE.search(err_text)
            or any(
                tok in err_text
                for tok in (
                    "rate limit",
                    "rate_limit",
                    "too many requests",
                    "quota exceeded",
                    "resource_exhausted",
                    "throttl",
                )
            )
        ):
            return "provider_rate_limit"

        if (
            status_int == 529
            or kind == "overloaded"
            or _HTTP_529_RE.search(err_text)
            or any(
                tok in err_text
                for tok in ("overloaded", "high demand", "capacity", "temporarily overloaded")
            )
        ):
            return "provider_overloaded"

        if (
            status_int == 413
            or kind in ("context_length", "context_overflow", "prompt_too_long")
            or cause in ("context-overflow", "prompt-too-long")
            or _HTTP_413_RE.search(err_text)
            or any(
                tok in err_text
                for tok in (
                    "context length",
                    "context_length",
                    "context window",
                    "prompt is too long",
                    "too many tokens",
                    "maximum context",
                    "token limit",
                    "request too large",
                    "payload too large",
                )
            )
        ):
            return "provider_context_overflow"

        if (
            status_int in (408, 504)
            or kind == "timeout"
            or cause == "timeout"
            or isinstance(error, TimeoutError)
            or _HTTP_408_504_RE.search(err_text)
            or any(tok in err_text for tok in ("timed out", "timeout", "deadline exceeded"))
        ):
            return "provider_timeout"

        if (
            (status_int is not None and 500 <= status_int < 600)
            or kind in ("server", "server_error", "internal")
            or _HTTP_5XX_RE.search(err_text)
            or any(
                tok in err_text
                for tok in (
                    "internal server error",
                    "bad gateway",
                    "service unavailable",
                    "server error",
                    "upstream error",
                )
            )
        ):
            return "provider_server_error"

        if (
            kind in ("network", "connection", "transport")
            or isinstance(error, (ConnectionError, OSError))
            or any(
                tok in err_text
                for tok in (
                    "connection error",
                    "connection reset",
                    "connection refused",
                    "connection closed",
                    "broken pipe",
                    "dns",
                    "nodename nor servname",
                    "name or service not known",
                    "network",
                    "remoteprotocolerror",
                    "connecterror",
                    "stream closed",
                    "ssl",
                    "tls",
                    "eof",
                )
            )
        ):
            return "provider_network"

        return "provider_other"
    except Exception:  # noqa: BLE001 -- telemetry classifiers must never raise
        return "tool_other_error" if tool_name else "provider_other"


def classify_guard_retry(
    *,
    error: Any = None,
    reason: str | None = None,
    status_code: int | None = None,
    error_kind: str | None = None,
) -> str:
    """Deterministically classify a provider retry/failover cause into the closed wire enum.

    Returns ONLY one of :data:`local_operator.guard.ingest.TRACE_RETRY_CATEGORIES`. Never raises.
    """

    try:
        combined: Any = error
        if reason:
            if isinstance(error, str) and error:
                combined = f"{error} {reason}"
            elif error is None:
                combined = reason
        cat = classify_guard_error(
            error=combined,
            status_code=status_code,
            error_kind=error_kind,
        )
        return {
            "provider_rate_limit": "rate_limit",
            "provider_overloaded": "overloaded",
            "provider_timeout": "timeout",
            "provider_server_error": "server_error",
            "provider_network": "network",
        }.get(cat, "other")
    except Exception:  # noqa: BLE001 -- telemetry classifiers must never raise
        return "other"


def classify_guard_cache_break(miss_type: str | None) -> str | None:
    """Map a provider ``cache_miss_type`` to the closed ``cache_break_breakdown`` enum.

    Returns ``None`` when ``miss_type`` is absent or represents a non-break state
    (``baseline``, ``unchanged``, ``unchanged_block_tail``, ``pending``). Never raises.
    """

    if not isinstance(miss_type, str):
        return None
    norm = miss_type.strip().lower()
    if not norm:
        return None
    try:
        from local_operator.providers.clients import (
            ANTHROPIC_CACHE_DIAGNOSIS_NO_BREAK,
            GOOGLE_CACHE_DIAGNOSIS_NO_BREAK,
        )

        no_break = ANTHROPIC_CACHE_DIAGNOSIS_NO_BREAK | GOOGLE_CACHE_DIAGNOSIS_NO_BREAK
    except Exception:  # noqa: BLE001
        no_break = _FALLBACK_NO_BREAK_CACHE_TYPES
    if norm in no_break:
        return None
    if norm in ingest.TRACE_CACHE_BREAK_CATEGORIES:
        return norm
    if norm in ("evicted_or_rerouted", "partial_eviction"):
        return "ttl_expired"
    return "other"


def count_guardrail_decisions(decisions: Sequence[_dec.GuardDecisionRecord]) -> dict[str, int]:
    """Summarize captured turn guardrail decisions into allow / ask / block counters."""

    allows = 0
    asks = 0
    blocks = 0
    for rec in decisions:
        if rec.outcome in (_dec.OUTCOME_ALLOW, _dec.OUTCOME_PASS):
            allows += 1
        elif rec.outcome == _dec.OUTCOME_WARN:
            asks += 1
        elif rec.outcome == _dec.OUTCOME_BLOCK:
            blocks += 1
    return {
        "guardrail_allows": allows,
        "guardrail_asks": asks,
        "guardrail_blocks": blocks,
    }


def _usage_amount(usage: Any, field: str) -> float | None:
    val = getattr(usage, field, None)
    if isinstance(val, (int, float)) and not isinstance(val, bool) and 0 <= val < math.inf:
        return float(val)
    return None


def _classify_usage_billing_basis(raw_basis: Any, provider: str, receipt: float | None) -> str:
    """Map provider taxonomy + ``Usage.billing_basis`` onto Guard billing mode.

    Precedence:
    1. Self-hosted local providers → ``"local"`` ($0, never cloud spend).
    2. Mock/synthetic providers (``test``, ``noop``) → ``"unknown"`` (never billed).
    3. Strictly API-billed providers → ``"billed"`` (never subscription/unknown,
       even when auth is cloud OAuth/SA or pricing came from the catalogue).
    4. Plan-only providers → ``"subscription"``.
    5. Explicit ``subscription`` / ``subscription_api_equivalent`` stamp → ``"subscription"``.
    6. Explicit ``billed`` stamp → ``"billed"`` (catalogue-priced direct API calls
       have no provider receipt yet still represent metered API usage; generic
       ``openai-compatible`` gateways require a provider ``receipt`` to classify as
       ``"billed"`` because they may front local self-hosted servers).
    7. Everything else (``estimated``, ``not_tracked``, or unset on dual-mode /
       unknown providers) → ``"unknown"`` so costs stay honestly unattributed.
    """

    from local_operator.providers.registry import (
        API_ONLY_PROVIDER_IDS,
        PLAN_ONLY_PROVIDER_IDS,
    )
    from local_operator.session.channel_spend import (
        BASIS_BILLED,
        BASIS_SUBSCRIPTION,
        normalise_basis,
    )

    prov_key = provider.strip().lower() if isinstance(provider, str) else ""
    if prov_key in _LOCAL_PROVIDERS:
        return "local"
    if prov_key in _MOCK_PROVIDERS:
        return "unknown"
    if prov_key in API_ONLY_PROVIDER_IDS:
        return "billed"
    if prov_key in PLAN_ONLY_PROVIDER_IDS:
        return "subscription"

    norm = normalise_basis(raw_basis)
    if norm == BASIS_SUBSCRIPTION:
        return "subscription"
    if isinstance(raw_basis, str) and raw_basis.strip().lower().replace("-", "_") == "subscription":
        return "subscription"
    if norm == BASIS_BILLED:
        if prov_key == "openai-compatible" and receipt is None:
            return "unknown"
        return "billed"
    return "unknown"


def _trace_prompt_tokens(provider: str, input_tokens: int, cached: int) -> int:
    """Match Guard's TracePromptTokens before a mixed trace loses its provider label."""
    if not cached:
        return input_tokens

    from local_operator.providers.registry import (
        get_provider_definition,
        is_anthropic_messages_wire,
    )

    definition = get_provider_definition(provider)
    if definition is not None:
        exclusive = is_anthropic_messages_wire(definition.wire)
    else:
        # Guard also accepts older Claude/Bedrock wire aliases outside the registry.
        exclusive = bool(
            re.match(r"(?:anthropic|claude|bedrock)(?:[-_]|$)|(?:aws|amazon)-bedrock", provider)
        )
    return input_tokens + cached if exclusive else max(input_tokens, cached)


def extract_turn_telemetry(
    *,
    session: Any = None,
    new_messages: Sequence[Any] = (),
    tool_call_count: int = 0,
    error_count: int = 0,
    retry_count: int = 0,
    compaction_count: int = 0,
    guardrail_allows: int | None = None,
    guardrail_asks: int | None = None,
    guardrail_blocks: int | None = None,
    error_breakdown: Mapping[str, int] | None = None,
    retry_breakdown: Mapping[str, int] | None = None,
    cache_break_breakdown: Mapping[str, int] | None = None,
    cache_missed_tokens: int | None = None,
    team_label: str | None = None,
    surface: Any = None,
) -> dict[str, Any]:
    """Extract scrubbed per-turn model, usage, cost, and health counters for ``guard_trace_v2``."""

    from local_operator.harness.types import cache_diagnosis_of

    raw: dict[str, Any] = {}
    in_tok = 0
    prompt_tokens = 0
    out_tok = 0
    cache_read = 0
    cache_write = 0
    reasoning = 0
    cost_sum = 0.0
    has_cost = False
    billed_sum = 0.0
    has_billed_cost = False
    sub_sum = 0.0
    has_sub_cost = False
    seen_billing_modes: set[str] = set()
    usage_turns = 0
    providers: set[str] = set()
    models: set[str] = set()
    merged_cache_breaks: dict[str, int] = {}
    merged_cache_missed = 0

    eff_model = None
    session_provider = ""
    session_model = ""
    if session is not None:
        try:
            eff_model = getattr(session, "effective_model", None) or getattr(
                session, "_model", None
            )
        except Exception:  # noqa: BLE001
            eff_model = getattr(session, "_model", None)
    if eff_model is not None:
        m_prov = getattr(eff_model, "provider", None)
        if isinstance(m_prov, str):
            session_provider = m_prov.strip().lower()
        m_id = getattr(eff_model, "model_id", None)
        if isinstance(m_id, str):
            session_model = m_id.strip()

    for msg in new_messages:
        usage = getattr(msg, "usage", None)
        if usage is None:
            continue
        usage_turns += 1
        u_prov = getattr(usage, "provider", None)
        u_model = getattr(usage, "model_id", None)
        msg_provider = (
            u_prov.strip().lower()
            if isinstance(u_prov, str) and u_prov.strip()
            else session_provider
        )
        msg_model = u_model.strip() if isinstance(u_model, str) else ""
        if not msg_model and msg_provider == session_provider:
            msg_model = session_model
        # An unreported provider alongside a known one is not evidence that both
        # calls used the same route. Keep the empty value in the consensus check.
        providers.add(msg_provider)
        models.add(msg_model)

        msg_input = max(0, int(getattr(usage, "input_tokens", 0) or 0))
        msg_read = max(0, int(getattr(usage, "cache_read_tokens", 0) or 0))
        msg_write = max(0, int(getattr(usage, "cache_write_tokens", 0) or 0))
        in_tok += msg_input
        prompt_tokens += _trace_prompt_tokens(msg_provider, msg_input, msg_read + msg_write)
        out_tok += max(0, int(getattr(usage, "output_tokens", 0) or 0))
        cache_read += msg_read
        cache_write += msg_write
        reasoning += max(0, int(getattr(usage, "reasoning_tokens", 0) or 0))

        receipt = _usage_amount(usage, "usd_cost")
        estimate = _usage_amount(usage, "estimated_usd_cost")
        msg_basis = _classify_usage_billing_basis(
            getattr(usage, "billing_basis", None), msg_provider, receipt
        )
        seen_billing_modes.add(msg_basis)

        # Local models have $0 cloud cost; subscription amounts are API-equivalent
        # values, never a plan fee.
        if msg_basis == "local":
            msg_cost = 0.0 if (receipt is not None or estimate is not None) else None
        else:
            msg_cost = (
                estimate
                if receipt is None or (msg_basis == "subscription" and estimate is not None)
                else receipt
            )
        if msg_cost is not None:
            cost_sum += msg_cost
            has_cost = True
            if msg_basis == "billed":
                billed_sum += msg_cost
                has_billed_cost = True
            elif msg_basis == "subscription":
                sub_sum += msg_cost
                has_sub_cost = True

        miss_type, missed_toks = cache_diagnosis_of(usage)
        break_cat = classify_guard_cache_break(miss_type)
        if break_cat is not None:
            merged_cache_breaks[break_cat] = merged_cache_breaks.get(break_cat, 0) + 1
            if missed_toks > 0:
                merged_cache_missed += missed_toks

    if eff_model is not None:
        raw_effort = getattr(eff_model, "reasoning_effort", None) or getattr(
            eff_model, "reasoning_default_effort", None
        )
        effort = normalize_effort(raw_effort)
        if effort:
            raw["effort"] = effort

    # Guard applies a named provider's billing rules to the WHOLE trace. Only
    # claim a route shared by every call; the session is not a tie-breaker.
    mixed_providers = len(providers) > 1
    if not mixed_providers:
        raw["provider"] = next(iter(providers), session_provider)
        if len(models) <= 1:
            raw["model_id"] = next(iter(models), session_model)
    if usage_turns > 0:
        # Without a provider the server expects cache-inclusive input. Preserve
        # the original wire counts for single-provider traces.
        raw["input_tokens"] = prompt_tokens if mixed_providers else in_tok
        raw["output_tokens"] = out_tok
        raw["cache_read_tokens"] = cache_read
        raw["cache_write_tokens"] = cache_write
        raw["reasoning_tokens"] = reasoning
        raw["turn_count"] = usage_turns
        if has_cost:
            raw["estimated_usd_cost"] = cost_sum
        if has_billed_cost:
            raw["billed_usd_cost"] = billed_sum
        if has_sub_cost:
            raw["subscription_usd_cost"] = sub_sum
        if len(seen_billing_modes) == 1:
            raw["billing_mode"] = next(iter(seen_billing_modes))
        elif seen_billing_modes & {"billed", "subscription"}:
            raw["billing_mode"] = "mixed"
        elif seen_billing_modes:
            raw["billing_mode"] = "unknown"
    else:
        raw["turn_count"] = 1

    raw["tool_call_count"] = max(0, int(tool_call_count))
    raw["error_count"] = max(0, int(error_count))
    raw["retry_count"] = max(0, int(retry_count))
    raw["compaction_count"] = max(0, int(compaction_count))

    if guardrail_allows is not None:
        raw["guardrail_allows"] = max(0, int(guardrail_allows))
    if guardrail_asks is not None:
        raw["guardrail_asks"] = max(0, int(guardrail_asks))
    if guardrail_blocks is not None:
        raw["guardrail_blocks"] = max(0, int(guardrail_blocks))

    if isinstance(error_breakdown, Mapping) and error_breakdown:
        raw["error_breakdown"] = dict(error_breakdown)
    if isinstance(retry_breakdown, Mapping) and retry_breakdown:
        raw["retry_breakdown"] = dict(retry_breakdown)

    if isinstance(cache_break_breakdown, Mapping):
        for k, v in cache_break_breakdown.items():
            if isinstance(k, str) and type(v) is int and v > 0:
                merged_cache_breaks[k] = merged_cache_breaks.get(k, 0) + v
    if type(cache_missed_tokens) is int and cache_missed_tokens > 0:
        merged_cache_missed += cache_missed_tokens
    if merged_cache_breaks:
        raw["cache_break_breakdown"] = merged_cache_breaks
    if merged_cache_missed > 0:
        raw["cache_missed_tokens"] = merged_cache_missed

    if team_label:
        raw["team_label"] = team_label
    elif session is not None:
        active_team = getattr(session, "active_team", None)
        if active_team is not None:
            label = getattr(active_team, "label", None) or getattr(active_team, "name", None)
            if isinstance(label, str) and label.strip():
                raw["team_label"] = label.strip()

    raw_surface = surface
    if not raw_surface and session is not None:
        raw_surface = getattr(session, "_run_input_surface", None)
    surf = normalize_surface(raw_surface)
    if surf:
        raw["surface"] = surf

    if session is not None:
        mcp_mgr = getattr(session, "mcp_manager", None)
        unhealthy = collect_mcp_unhealthy_count(mcp_mgr)
        if unhealthy is not None:
            raw["mcp_unhealthy_count"] = unhealthy
        unhealthy_servers = collect_mcp_unhealthy_servers(mcp_mgr)
        if unhealthy_servers:
            raw["mcp_unhealthy_servers"] = unhealthy_servers

    return ingest.sanitize_trace_enrichment(raw)


__all__ = [
    "HARNESS_NAME",
    "classify_guard_cache_break",
    "classify_guard_error",
    "classify_guard_retry",
    "collect_environment_diagnostics",
    "collect_guardrail_posture",
    "collect_mcp_unhealthy_count",
    "collect_mcp_unhealthy_servers",
    "collect_report_diagnostics",
    "collect_skills_and_teams_freshness",
    "count_guardrail_decisions",
    "extract_turn_telemetry",
    "installed_client_version",
    "normalize_effort",
    "normalize_surface",
]
