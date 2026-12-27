"""Metered API-key / token spend and run rate from lop's local analytics ledger.

Native vendor spend/balance endpoints (OpenRouter, Radient, DeepSeek, Moonshot)
remain primary where they exist. This module is the universal local complement
for every API-key / cloud-billed provider that has no public spend endpoint (or
sits alongside an OAuth plan): it reads ``calls`` in ``analytics.db`` READ-ONLY
and sums only rows whose payment relationship is ``billing_basis='billed'``.

Why ``billing_basis`` and not provider name alone: ``calls.provider`` is the
canonical storage provider id (``credential_provider_id``), so OpenAI API-key
and ChatGPT OAuth calls BOTH carry ``provider='openai'`` (Anthropic and xAI are
the same). Only ``billing_basis='billed'`` separates cash-billed API-key spend
from ``subscription_api_equivalent`` catalogue valuations of a flat-rate plan —
summing by provider would report hundreds of dollars of imaginary API burn to a
pure subscription user.

Why hourly segments for the kernel but exact per-call sums for the windows:
``estimate_spend_run_rate`` expects ``(start_ms, end_ms, usd)`` intervals, and
densifying missing hours with ``0.0`` from the first observed activity hour
onward gives real idle stretches weight without synthesizing pre-key hours that
would fake the 24h minimum span. Cumulative 24h/7d/30d figures instead sum exact
per-call micro-USD integers over half-open ``[t_ref - N, t_ref)`` windows so
partial-hour boundaries never shift a call into or out of a window.

Leaf module: imports no TUI code and never imports ``usage.py`` (row/report
assembly lives in ``usage.py``).
"""

from __future__ import annotations

import logging
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_operator.providers.registry import (
    LOCAL_BILLING_PROVIDER_IDS,
    credential_provider_id,
)
from local_operator.providers.spend_run_rate import (
    HOUR_MS,
    UTC_DAY_MS,
    SpendRunRate,
    estimate_spend_run_rate,
)
from local_operator.session.channel_spend import BASIS_BILLED, BASIS_SUBSCRIPTION

logger = logging.getLogger(__name__)

LEDGER_LOOKBACK_DAYS = 35
LEDGER_LOOKBACK_MS = LEDGER_LOOKBACK_DAYS * UTC_DAY_MS
RUN_RATE_MIN_SPAN_H = 24.0
BASIS_API_LEDGER = "api_ledger"

#: Unregistered alias spellings that ``credential_provider_id`` cannot resolve
#: because they have no ``ProviderDefinition`` row of their own. Each maps to a
#: single billing pool; none ever merges AI Studio with Vertex or AI Ultra.
_STORAGE_ALIASES: dict[str, str] = {
    "google-ai-studio": "google",
    "google-vertex-key": "google-vertex",
    "google-vertex-sa": "google-vertex",
    "vertexai": "google-vertex",
    "openai-api-key": "openai",
    "anthropic-key": "anthropic",
}

#: Additional ``calls.provider`` spellings that map to the same storage billing
#: pool (legacy/unstamped recorders that wrote a flavour id before canonicalizing).
#: Canonical ``calls.provider`` is already ``credential_provider_id(...)``; these
#: only widen the exact ``IN (...)`` match within one billing pool.
_EXTRA_SLUGS: dict[str, tuple[str, ...]] = {
    "google": ("google-ai-studio",),
    "google-vertex": ("google-vertex-key", "google-vertex-sa", "vertexai"),
    "openai": ("openai-api-key",),
    "anthropic": ("anthropic-key",),
}


def canonical_storage_provider(provider_id: str) -> str:
    """Storage provider id for row ``id`` prefixes and ledger lookup."""
    raw = str(provider_id or "").strip().lower()
    aliased = _STORAGE_ALIASES.get(raw, raw)
    return credential_provider_id(aliased) if aliased else raw


def ledger_provider_slugs(provider_id: str) -> tuple[str, ...]:
    """Exact ``calls.provider`` values belonging to ``provider_id``'s billing pool.

    AI Studio is ``("google", "google-ai-studio")`` and NEVER includes Vertex or
    ``google-ai-ultra``; Vertex is ``google-vertex`` (+ its credential flavours)
    and NEVER includes AI Studio ``google``. OAuth vs API-key split within a
    shared pool (OpenAI, Anthropic, xAI, Z.AI) is enforced by ``billing_basis``.
    """
    storage = canonical_storage_provider(provider_id)
    if not storage:
        return ()
    slugs = [storage]
    for extra in _EXTRA_SLUGS.get(storage, ()):
        if extra not in slugs:
            slugs.append(extra)
    return tuple(slugs)


@dataclass(frozen=True)
class MeteredLedgerSpend:
    """Trailing metered spend and optional run rate for one provider billing pool."""

    last_24h_usd: float
    last_7d_usd: float
    last_30d_usd: float
    #: ``(start_ms, end_ms, cost_usd)`` hourly segments from the first observed
    #: activity hour to ``t_ref`` (current partial hour clipped to ``t_ref``).
    segments: list[tuple[float, float, float]]
    first_activity_ms: int
    total_usd: float
    run_rate: SpendRunRate | None


def _default_db_path() -> Path:
    from local_operator.analytics.store import default_db_path

    return default_db_path()


def _token_priced_micro(
    prov: str,
    model_id: str,
    row: Sequence[Any],
    info_cache: dict[tuple[str, str], Any],
) -> int | None:
    """Price one token-only ledger row via published model rates (no network).

    Uses ``resolve_model_info_paint`` (memo hit or static registry row, never
    cold catalogue discovery / HTTP) and caches the resolved ``ModelInfo`` once
    per ``(provider, model_id)`` outside SQL for the whole batch. Returns integer
    micro-USD or ``None`` when the model has no known positive token price or the
    tariff rejects the row (e.g. unknown service tier).
    """
    from local_operator.model.configure import cost_for_usage, resolve_model_info_paint

    key = (prov, model_id)
    if key not in info_cache:
        try:
            info, _hit = resolve_model_info_paint(prov, model_id)
        except Exception:  # noqa: BLE001 — registry fallback must never break spend
            info = None
        info_cache[key] = info
    info = info_cache[key]
    if info is None or not (info.input_price or info.output_price):
        return None
    (
        _prov,
        _model,
        ts_ms,
        _cost_micro,
        _cost_known,
        _basis,
        input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write_tokens,
        cache_write_1h_tokens,
        openai_service_tier,
        openai_long_context,
    ) = row
    tier = openai_service_tier if isinstance(openai_service_tier, str) else None
    usage: dict[str, Any] = {
        "input_tokens": int(input_tokens or 0),
        "output_tokens": int(output_tokens or 0),
        "cache_read_tokens": int(cache_read_tokens or 0),
        "cache_write_tokens": int(cache_write_tokens or 0),
        "cache_write_1h_tokens": int(cache_write_1h_tokens or 0),
        "openai_long_context": bool(openai_long_context),
        "at_ms": int(ts_ms or 0),
    }
    if tier is not None:
        usage["openai_service_tier"] = tier
    try:
        dollars = cost_for_usage(prov, info, usage)
    except Exception:  # noqa: BLE001 — unpriceable tier/TTL shape is skipped
        return None
    if not math.isfinite(dollars) or dollars < 0.0:
        return None
    return int(round(dollars * 1_000_000))


def read_metered_ledger_spend(
    provider_slugs: Sequence[str],
    t_ref_ms: int | float,
    *,
    db_path: Path | str | None = None,
    allow_plan_label_for_priced: bool = False,
) -> MeteredLedgerSpend | None:
    """Read trailing metered spend + run rate from ``calls``, read-only.

    Queries only ``ts_ms >= ? AND ts_ms < ?`` over the trailing 35 days (bounded by
    ``idx_calls_ts``), never creates the database, never writes (``mode=ro``,
    ``PRAGMA query_only = ON``). All failures (missing/corrupt/locked DB, missing
    optional columns, unpriceable rows) degrade to ``None`` / skipped rows and log
    at debug only. Returns ``None`` when qualifying spend in the window is zero so
    providers the user never spent on never render a ``$0.00`` card.

    ``allow_plan_label_for_priced`` is ONLY for a verified Z.AI pay-as-you-go key:
    lop's ``inference_billing_labels`` stamps ``zai`` rows
    ``subscription_api_equivalent`` because ``zai`` is in ``PLAN_ONLY_PROVIDER_IDS``.
    When enabled, token-priced ``zai`` rows are priced from token counts via model
    rates; when False, strictly ``billing_basis='billed'`` rows are admitted.
    """
    try:
        if isinstance(provider_slugs, str):
            raw_slugs: Sequence[str] = (provider_slugs,)
        else:
            raw_slugs = provider_slugs
        slugs: list[str] = []
        for slug in raw_slugs:
            text = str(slug or "").strip().lower()
            if text and text not in slugs and text not in LOCAL_BILLING_PROVIDER_IDS:
                slugs.append(text)
        if not slugs:
            return None
        if isinstance(t_ref_ms, bool) or not isinstance(t_ref_ms, (int, float)):
            return None
        t_ref_f = float(t_ref_ms)
        if not math.isfinite(t_ref_f) or t_ref_f <= 0:
            return None
        t_ref_int = int(t_ref_f)
        lo_ms = t_ref_int - LEDGER_LOOKBACK_MS
        if t_ref_int <= lo_ms:
            return None

        path = Path(db_path) if db_path is not None else _default_db_path()
        if not path.is_file():
            return None

        # Only admit plan-labelled rows for zai slugs even if a caller mixes ids.
        allow_zai_plan = bool(allow_plan_label_for_priced) and all(
            slug in ("zai", "zai-oauth") for slug in slugs
        )
        placeholders = ", ".join("?" for _ in slugs)
        if allow_zai_plan:
            basis_sql = "AND billing_basis IN (?, ?)"
            basis_params: list[Any] = [BASIS_BILLED, BASIS_SUBSCRIPTION]
        else:
            basis_sql = "AND billing_basis = ?"
            basis_params = [BASIS_BILLED]
        sql = (
            "SELECT provider, model_id, ts_ms, cost_micro, cost_known, billing_basis, "
            "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, "
            "cache_write_1h_tokens, openai_service_tier, openai_long_context "
            "FROM calls "
            f"WHERE ts_ms >= ? AND ts_ms < ? AND provider IN ({placeholders}) "
            f"{basis_sql}"
        )
        params: list[Any] = [lo_ms, t_ref_int, *slugs, *basis_params]

        conn: sqlite3.Connection | None = None
        try:
            uri = f"{path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=0.5)
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA busy_timeout = 500")
            rows = conn.execute(sql, params).fetchall()
        finally:
            if conn is not None:
                conn.close()

        info_cache: dict[tuple[str, str], Any] = {}
        events: list[tuple[int, int]] = []  # (ts_ms, micro_usd)
        local_bases = LOCAL_BILLING_PROVIDER_IDS
        for row in rows:
            prov = str(row[0] or "").strip().lower()
            if prov in local_bases:
                continue
            ts_ms = row[2]
            if isinstance(ts_ms, bool) or not isinstance(ts_ms, int):
                continue
            if ts_ms < lo_ms or ts_ms >= t_ref_int:
                continue
            basis = row[5]
            cost_micro = row[3]
            cost_known = row[4]
            micro: int | None = None
            if (
                basis == BASIS_BILLED
                and cost_known == 1
                and isinstance(cost_micro, int)
                and cost_micro >= 0
            ):
                micro = int(cost_micro)
            elif basis == BASIS_BILLED or (allow_zai_plan and basis == BASIS_SUBSCRIPTION):
                # Unpriced billed rows price from tokens; Z.AI PAYG plan-labelled
                # rows prefer token pricing (cost_micro on them is plan catalogue).
                model_id = str(row[1] or "")
                if model_id:
                    micro = _token_priced_micro(prov, model_id, row, info_cache)
                if (
                    micro is None
                    and basis == BASIS_BILLED
                    and isinstance(cost_micro, int)
                    and cost_micro >= 0
                    and cost_known == 1
                ):
                    micro = int(cost_micro)
            if micro is None or micro < 0:
                continue
            events.append((int(ts_ms), int(micro)))

        total_micro = sum(m for _ts, m in events)
        if not events or total_micro <= 0:
            return None

        last_24h_micro = sum(m for ts, m in events if t_ref_int - UTC_DAY_MS <= ts < t_ref_int)
        last_7d_micro = sum(m for ts, m in events if t_ref_int - 7 * UTC_DAY_MS <= ts < t_ref_int)
        last_30d_micro = sum(m for ts, m in events if t_ref_int - 30 * UTC_DAY_MS <= ts < t_ref_int)
        first_activity_ms = min(ts for ts, _m in events)

        # Hourly grid from first observed activity hour up to t_ref, densified
        # with 0.0 in between; hours before first activity are never synthesized.
        hour_micro: dict[int, int] = {}
        for ts, m in events:
            h = (ts // HOUR_MS) * HOUR_MS
            hour_micro[h] = hour_micro.get(h, 0) + m
        first_hour = (first_activity_ms // HOUR_MS) * HOUR_MS
        segs: list[tuple[float, float, float]] = []
        cur = first_hour
        while cur < t_ref_f:
            seg_end = min(float(cur + HOUR_MS), t_ref_f)
            if seg_end <= float(cur):
                break
            segs.append((float(cur), seg_end, hour_micro.get(cur, 0) / 1_000_000.0))
            cur += HOUR_MS

        est = estimate_spend_run_rate(
            segs,
            t_ref_f,
            birth_censor=False,
            min_span_h=RUN_RATE_MIN_SPAN_H,
        )
        run_rate = (
            SpendRunRate(
                daily_usd=est["daily_usd"],
                monthly_usd=est["monthly_usd"],
                scope="key",
                basis=BASIS_API_LEDGER,
                sample_days=est["sample_days"],
                as_of_ms=t_ref_int,
            )
            if est is not None
            else None
        )
        return MeteredLedgerSpend(
            last_24h_usd=last_24h_micro / 1_000_000.0,
            last_7d_usd=last_7d_micro / 1_000_000.0,
            last_30d_usd=last_30d_micro / 1_000_000.0,
            segments=segs,
            first_activity_ms=first_activity_ms,
            total_usd=total_micro / 1_000_000.0,
            run_rate=run_rate,
        )
    except Exception:  # noqa: BLE001 — usage reporting must never break on ledger state
        logger.debug("metered ledger spend read failed", exc_info=True)
        return None
