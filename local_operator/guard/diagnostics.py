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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from . import decisions as _dec
from . import ingest

HARNESS_NAME: Final = "local-operator"

_CACHED_CLIENT_VERSION: str | None = None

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
            stale_teams = sum(1 for item in scoped_teams if effective_state(item) == "available")
            out["stale_teams_count"] = min(stale_teams, 500)
        if scoped_skills:
            stale_skills = sum(1 for item in scoped_skills if effective_state(item) == "available")
            out["stale_skills_count"] = min(stale_skills, 500)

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
    return ingest.sanitize_trace_enrichment(raw)


def collect_report_diagnostics(config_dir: Path | str) -> dict[str, Any]:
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
    return out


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


def _usage_cost(usage: Any) -> float | None:
    for attr in ("usd_cost", "estimated_usd_cost"):
        val = getattr(usage, attr, None)
        if (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        ):
            if float(val) >= 0.0:
                return float(val)
    return None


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
    team_label: str | None = None,
    surface: Any = None,
) -> dict[str, Any]:
    """Extract scrubbed per-turn model, usage, cost, and health counters for ``guard_trace_v2``."""

    raw: dict[str, Any] = {}
    in_tok = 0
    out_tok = 0
    cache_read = 0
    cache_write = 0
    reasoning = 0
    cost_sum = 0.0
    has_cost = False
    usage_turns = 0
    provider = ""
    model_id = ""

    for msg in new_messages:
        usage = getattr(msg, "usage", None)
        if usage is None:
            continue
        usage_turns += 1
        in_tok += max(0, int(getattr(usage, "input_tokens", 0) or 0))
        out_tok += max(0, int(getattr(usage, "output_tokens", 0) or 0))
        cache_read += max(0, int(getattr(usage, "cache_read_tokens", 0) or 0))
        cache_write += max(0, int(getattr(usage, "cache_write_tokens", 0) or 0))
        reasoning += max(0, int(getattr(usage, "reasoning_tokens", 0) or 0))
        msg_cost = _usage_cost(usage)
        if msg_cost is not None:
            cost_sum += msg_cost
            has_cost = True
        u_prov = getattr(usage, "provider", None)
        u_model = getattr(usage, "model_id", None)
        if isinstance(u_prov, str) and u_prov.strip():
            provider = u_prov.strip()
        if isinstance(u_model, str) and u_model.strip():
            model_id = u_model.strip()

    eff_model = None
    if session is not None:
        try:
            eff_model = getattr(session, "effective_model", None) or getattr(
                session, "_model", None
            )
        except Exception:  # noqa: BLE001
            eff_model = getattr(session, "_model", None)
    if eff_model is not None:
        if not provider:
            m_prov = getattr(eff_model, "provider", None)
            if isinstance(m_prov, str) and m_prov.strip():
                provider = m_prov.strip()
        if not model_id:
            m_id = getattr(eff_model, "model_id", None)
            if isinstance(m_id, str) and m_id.strip():
                model_id = m_id.strip()
        raw_effort = getattr(eff_model, "reasoning_effort", None) or getattr(
            eff_model, "reasoning_default_effort", None
        )
        effort = normalize_effort(raw_effort)
        if effort:
            raw["effort"] = effort

    if provider:
        raw["provider"] = provider
    if model_id:
        raw["model_id"] = model_id
    if usage_turns > 0:
        raw["input_tokens"] = in_tok
        raw["output_tokens"] = out_tok
        raw["cache_read_tokens"] = cache_read
        raw["cache_write_tokens"] = cache_write
        raw["reasoning_tokens"] = reasoning
        raw["turn_count"] = usage_turns
        if has_cost:
            raw["estimated_usd_cost"] = cost_sum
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
        unhealthy = collect_mcp_unhealthy_count(getattr(session, "mcp_manager", None))
        if unhealthy is not None:
            raw["mcp_unhealthy_count"] = unhealthy

    return ingest.sanitize_trace_enrichment(raw)


__all__ = [
    "HARNESS_NAME",
    "collect_environment_diagnostics",
    "collect_guardrail_posture",
    "collect_mcp_unhealthy_count",
    "collect_report_diagnostics",
    "collect_skills_and_teams_freshness",
    "count_guardrail_decisions",
    "extract_turn_telemetry",
    "installed_client_version",
    "normalize_effort",
    "normalize_surface",
]
