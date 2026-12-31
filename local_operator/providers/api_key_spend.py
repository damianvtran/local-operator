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
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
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

_METERED_SPEND_SCHEMA_V = "1"
#: Maximum tail gap ``MAX(id) - watermark_id`` scanned row-by-row via the
#: primary-key range index before switching to the SQL-aggregated range query
#: (keeps mid-backfill reads fast while steady-state live tails take < 1 ms).
_TAIL_PK_SCAN_MAX_IDS = 50_000
#: Short-TTL read-through memo for live wall-clock reads (``abs(now - t_ref) < 15s``).
#: Historical/deterministic timestamps bypass the memo so tests and replays
#: never observe a bucketed cached entry.
_LEDGER_MEMO_LOCK = threading.RLock()
_LEDGER_MEMO_MAXSIZE = 64
_LEDGER_MEMO_TTL_S = 10.0
_LEDGER_MEMO_LIVE_WINDOW_MS = 15_000.0
_LEDGER_MEMO_BUCKET_MS = 5_000
_LEDGER_MEMO: OrderedDict[tuple[Any, ...], tuple[float, MeteredLedgerSpend | None]] = OrderedDict()

_RAW_CALL_SELECT = (
    "SELECT provider, model_id, ts_ms, cost_micro, cost_known, billing_basis, "
    "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, "
    "cache_write_1h_tokens, openai_service_tier, openai_long_context "
    "FROM calls "
)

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


def _is_shared_or_nonkey_ref(
    ref: str, rows: Sequence[Any], ref_row_ids: dict[str, set[int]]
) -> bool:
    """Whether ``ref`` is shared by multiple stored rows or is an OAuth account ref.

    Row-derived API-key ``account_ref``s hash ``(store_uid, credential_id, created_at)``
    so one stored key row owns its ref; OAuth refs hash ``(org_id or account_id)``
    and are account-level. Tests/dual-writes can still stamp a shared ref.
    """
    ids = ref_row_ids.get(ref, set())
    if len(ids) > 1:
        return True
    if len(ids) == 1:
        for row in rows:
            if int(getattr(row, "id", 0) or 0) in ids:
                return getattr(row, "credential_type", "api_key") != "api_key"
    return False


def resolve_metered_key_scope(
    storage_id: str,
    *,
    account_id: str | None = None,
    secret: str = "",
    account_ref: str | None = None,
    auth_store: Any = None,
    metered_oauth: bool = False,
) -> tuple[tuple[str, ...] | None, str]:
    """Resolve ``(account_ref filters, scope)`` for a metered ledger read.

    Scope is ``"key"`` ONLY when ``refs`` isolates one single-key ``account_ref``
    and SQL can filter ``calls.account_ref`` to it. ``(None, "account")`` means no
    stamped key identity could be established: callers must NOT render an
    unfiltered pool or ``account_ref IS NULL`` sum as ``scope="key"``. A tuple
    with ``scope == "account"`` groups multiple/shared refs whose sum belongs to
    an account/shared group rather than one API key.

    ``calls.account_ref`` semantics (``account_provenance.account_ref``):
    * stored API-key row: per-credential-row digest -> unique per stored key;
    * OAuth row with IdP identity: digest of ``(org_id or account_id)`` -> shared
      account/org id, never a single API key;
    * env/override credentials and legacy rows: ``NULL`` (never matches ``=``).
    """
    explicit_ref = account_ref.strip() if isinstance(account_ref, str) else ""
    aid = account_id.strip() if isinstance(account_id, str) else ""
    sec = secret if isinstance(secret, str) else ""

    rows: list[Any] = []
    store = auth_store
    try:
        if store is None:
            from local_operator.providers.auth_store import shared_auth_store

            store = shared_auth_store()
        if store is not None:
            rows = list(store.list_credentials(storage_id) or [])
    except Exception:  # noqa: BLE001 — identity lookup must never break usage reporting
        rows = []

    ref_row_ids: dict[str, set[int]] = {}
    row_ref: dict[int, str | None] = {}
    for r in rows:
        try:
            ref = store._account_ref_for_row(r) if store is not None else None
        except Exception:  # noqa: BLE001 — malformed row skips ref attribution
            ref = None
        ref = ref if isinstance(ref, str) and ref else None
        rid = int(getattr(r, "id", 0) or 0)
        row_ref[rid] = ref
        if ref:
            ref_row_ids.setdefault(ref, set()).add(rid)

    def _ref_scope(ref: str) -> str:
        return "account" if _is_shared_or_nonkey_ref(ref, rows, ref_row_ids) else "key"

    def _refs_for_ids(ids: set[int]) -> list[str]:
        out: list[str] = []
        for i in sorted(ids):
            ref = row_ref.get(i)
            if ref is not None and ref not in out:
                out.append(ref)
        return out

    if metered_oauth and (explicit_ref or rows):
        # An OAuth account digest can be shared across credentials. Only a
        # single verified stored row with its own ref is attributable; never
        # fall through to a key match or an unscoped account aggregate.
        matches = [
            r
            for r in rows
            if getattr(r, "credential_type", None) == "oauth"
            and (
                row_ref[r.id] == explicit_ref
                if explicit_ref
                else aid and isinstance(r.data, dict) and r.data.get("account_id") == aid
            )
        ]
        if len(matches) == 1:
            ref = row_ref[matches[0].id]
            if ref and len(ref_row_ids[ref]) == 1:
                return (ref,), "account"
        return None, "account"

    if explicit_ref:
        return (explicit_ref,), _ref_scope(explicit_ref)

    if sec and store is not None:
        matched: list[Any] = []
        for r in rows:
            try:
                if store._row_matches_key(r, sec):
                    matched.append(r)
            except Exception:  # noqa: BLE001 — skip unmatchable row
                continue
        if matched:
            m_ids = {int(getattr(r, "id", 0) or 0) for r in matched}
            m_refs = _refs_for_ids(m_ids)
            if (
                len(m_ids) == 1
                and len(m_refs) == 1
                and getattr(matched[0], "credential_type", "") == "api_key"
                and len(ref_row_ids.get(m_refs[0], ())) <= 1
            ):
                return (m_refs[0],), "key"
            if m_refs:
                return tuple(m_refs), "account"
            return None, "account"

    if aid:
        by_acct: list[Any] = []
        for r in rows:
            data = getattr(r, "data", None)
            if (
                isinstance(data, dict)
                and data.get("account_id")
                and str(data.get("account_id")) == aid
            ):
                by_acct.append(r)
        if by_acct:
            a_ids = {int(getattr(r, "id", 0) or 0) for r in by_acct}
            a_refs = _refs_for_ids(a_ids)
            if len(a_ids) > 1 or any(_ref_scope(ref) != "key" for ref in a_refs):
                return (tuple(a_refs) if a_refs else None), "account"
            if len(a_refs) == 1:
                return (a_refs[0],), "key"
            return None, "account"
        # ``account_id`` not a stored vendor account id: accept it as a ledger
        # ``account_ref`` identifier (callers such as tests pass the stamped ref).
        return (aid,), _ref_scope(aid)

    return None, "account"


@dataclass
class _SpendAccumulator:
    """Mutable per-read spend accumulator shared by rollup and raw paths."""

    total_micro: int = 0
    last_24h_micro: int = 0
    last_7d_micro: int = 0
    last_30d_micro: int = 0
    first_activity_ms: int | None = None
    has_events: bool = False
    hour_micro: dict[int, int] = field(default_factory=dict)

    def note_activity_ts(self, ts_ms: int) -> None:
        self.has_events = True
        if self.first_activity_ms is None or ts_ms < self.first_activity_ms:
            self.first_activity_ms = ts_ms


def _clone_spend(spend: MeteredLedgerSpend | None) -> MeteredLedgerSpend | None:
    if spend is None:
        return None
    return MeteredLedgerSpend(
        last_24h_usd=spend.last_24h_usd,
        last_7d_usd=spend.last_7d_usd,
        last_30d_usd=spend.last_30d_usd,
        segments=list(spend.segments),
        first_activity_ms=spend.first_activity_ms,
        total_usd=spend.total_usd,
        run_rate=spend.run_rate,
    )


def _db_stat_sig(path: Path) -> tuple[int, int, int, int, int] | None:
    """Stat signature across the DB file and its ``-wal`` sidecar."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    wal_mtime_ns = 0
    wal_size = 0
    try:
        wst = os.stat(f"{path}-wal")
        wal_mtime_ns = wst.st_mtime_ns
        wal_size = wst.st_size
    except OSError:
        pass
    return (st.st_ino, st.st_mtime_ns, st.st_size, wal_mtime_ns, wal_size)


def _clear_ledger_spend_memo() -> None:
    """Drop all cached ledger spend entries (used by tests)."""
    with _LEDGER_MEMO_LOCK:
        _LEDGER_MEMO.clear()


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and coalesce overlapping or adjacent half-open ``[s, e)`` ranges."""
    clean = sorted((s, e) for s, e in intervals if s < e)
    if not clean:
        return []
    merged: list[tuple[int, int]] = [clean[0]]
    for s, e in clean[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            if e > prev_e:
                merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))
    return merged


def _fold_raw_rows(
    rows: Sequence[Any],
    *,
    acc: _SpendAccumulator,
    lo_ms: int,
    t_ref_int: int,
    lo_24h_ms: int,
    lo_7d_ms: int,
    lo_30d_ms: int,
    allow_zai_plan: bool,
    info_cache: dict[tuple[str, str], Any],
) -> None:
    """Fold raw ``calls`` rows into ``acc`` with exact token-pricing fallback."""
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
            and not isinstance(cost_micro, bool)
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
                and not isinstance(cost_micro, bool)
                and cost_micro >= 0
                and cost_known == 1
            ):
                micro = int(cost_micro)
        if micro is None or micro < 0:
            continue
        ts_i = int(ts_ms)
        m_i = int(micro)
        acc.note_activity_ts(ts_i)
        acc.total_micro += m_i
        if ts_i >= lo_24h_ms:
            acc.last_24h_micro += m_i
        if ts_i >= lo_7d_ms:
            acc.last_7d_micro += m_i
        if ts_i >= lo_30d_ms:
            acc.last_30d_micro += m_i
        h = (ts_i // HOUR_MS) * HOUR_MS
        acc.hour_micro[h] = acc.hour_micro.get(h, 0) + m_i


def _fold_sql_aggregated_range(
    conn: sqlite3.Connection,
    *,
    acc: _SpendAccumulator,
    range_lo_ms: int,
    range_hi_ms: int,
    lo_ms: int,
    t_ref_int: int,
    lo_24h_ms: int,
    lo_7d_ms: int,
    lo_30d_ms: int,
    slugs: Sequence[str],
    refs: Sequence[str],
    allow_zai_plan: bool,
    info_cache: dict[tuple[str, str], Any],
    min_id_exclusive: int | None = None,
    max_id_inclusive: int | None = None,
) -> None:
    """Fold a ``calls`` range using one SQL aggregate for priced billed rows
    plus a narrow raw fetch ONLY for unpriced billed or Z.AI subscription rows.
    """
    if range_lo_ms >= range_hi_ms:
        return
    placeholders = ", ".join("?" for _ in slugs)
    ref_sql = ""
    ref_params: list[Any] = []
    if refs:
        ref_placeholders = ", ".join("?" for _ in refs)
        # Match ``AnalyticsStore.sweep_metered_spend_hourly`` normalization so
        # padded account refs read identically on raw and rollup paths.
        ref_sql = f" AND COALESCE(NULLIF(TRIM(account_ref), ''), '') IN ({ref_placeholders})"
        ref_params = list(refs)
    id_sql = ""
    id_params: list[Any] = []
    if min_id_exclusive is not None:
        id_sql += " AND id > ?"
        id_params.append(min_id_exclusive)
    if max_id_inclusive is not None:
        id_sql += " AND id <= ?"
        id_params.append(max_id_inclusive)

    # Query 1: all priced billed rows aggregated by UTC hour inside SQLite C.
    agg_sql = (
        f"SELECT (ts_ms / {HOUR_MS}) * {HOUR_MS} AS hr, "
        "SUM(cost_micro), "
        "SUM(CASE WHEN ts_ms >= ? THEN cost_micro ELSE 0 END), "
        "SUM(CASE WHEN ts_ms >= ? THEN cost_micro ELSE 0 END), "
        "SUM(CASE WHEN ts_ms >= ? THEN cost_micro ELSE 0 END), "
        "MIN(ts_ms), "
        "COUNT(*) "
        "FROM calls "
        "WHERE ts_ms >= ? AND ts_ms < ? "
        "AND typeof(ts_ms) = 'integer' AND ts_ms >= 0 "
        f"AND LOWER(TRIM(provider)) IN ({placeholders}) "
        "AND billing_basis = ? "
        "AND cost_known = 1 "
        "AND typeof(cost_micro) = 'integer' AND cost_micro >= 0"
        f"{ref_sql}{id_sql} "
        "GROUP BY hr"
    )
    agg_params: list[Any] = [
        lo_24h_ms,
        lo_7d_ms,
        lo_30d_ms,
        range_lo_ms,
        range_hi_ms,
        *slugs,
        BASIS_BILLED,
        *ref_params,
        *id_params,
    ]
    for row in conn.execute(agg_sql, agg_params).fetchall():
        cnt = int(row[6] or 0)
        if cnt <= 0 or row[5] is None:
            continue
        hr = int(row[0])
        c_all = int(row[1] or 0)
        c_24h = int(row[2] or 0)
        c_7d = int(row[3] or 0)
        c_30d = int(row[4] or 0)
        min_ts = int(row[5])
        acc.note_activity_ts(min_ts)
        acc.total_micro += c_all
        acc.last_24h_micro += c_24h
        acc.last_7d_micro += c_7d
        acc.last_30d_micro += c_30d
        acc.hour_micro[hr] = acc.hour_micro.get(hr, 0) + c_all

    # Query 2: narrow remainder (unpriced billed rows using NULL-safe SQL
    # negation, plus Z.AI plan-labelled rows when ``allow_zai_plan`` is set).
    if allow_zai_plan:
        rem_basis_sql = (
            "AND ((billing_basis = ? AND ("
            "cost_known IS NOT 1 OR typeof(cost_micro) != 'integer' OR cost_micro < 0"
            ")) OR billing_basis = ?)"
        )
        rem_basis_params: list[Any] = [BASIS_BILLED, BASIS_SUBSCRIPTION]
    else:
        rem_basis_sql = (
            "AND billing_basis = ? AND ("
            "cost_known IS NOT 1 OR typeof(cost_micro) != 'integer' OR cost_micro < 0"
            ")"
        )
        rem_basis_params = [BASIS_BILLED]

    rem_sql = (
        f"{_RAW_CALL_SELECT}"
        "WHERE ts_ms >= ? AND ts_ms < ? "
        "AND typeof(ts_ms) = 'integer' AND ts_ms >= 0 "
        f"AND LOWER(TRIM(provider)) IN ({placeholders}) "
        f"{rem_basis_sql}{ref_sql}{id_sql}"
    )
    rem_params: list[Any] = [
        range_lo_ms,
        range_hi_ms,
        *slugs,
        *rem_basis_params,
        *ref_params,
        *id_params,
    ]
    rem_rows = conn.execute(rem_sql, rem_params).fetchall()
    if rem_rows:
        _fold_raw_rows(
            rem_rows,
            acc=acc,
            lo_ms=lo_ms,
            t_ref_int=t_ref_int,
            lo_24h_ms=lo_24h_ms,
            lo_7d_ms=lo_7d_ms,
            lo_30d_ms=lo_30d_ms,
            allow_zai_plan=allow_zai_plan,
            info_cache=info_cache,
        )


def _read_via_hourly_rollup(
    conn: sqlite3.Connection,
    *,
    acc: _SpendAccumulator,
    watermark_id: int,
    pruned_through_hour_ms: int,
    lo_ms: int,
    t_ref_int: int,
    lo_24h_ms: int,
    lo_7d_ms: int,
    lo_30d_ms: int,
    slugs: Sequence[str],
    refs: Sequence[str],
    allow_zai_plan: bool,
    info_cache: dict[tuple[str, str], Any],
) -> None:
    """Bit-exact fast path using ``metered_spend_hourly`` for complete interior
    hours, ``idx_calls_ts`` 1-hour slices for boundary / pruned / unpriced
    hours, and primary-key ``id > watermark_id`` scan for the live tail.
    """
    placeholders = ", ".join("?" for _ in slugs)
    if allow_zai_plan:
        basis_sql = "AND billing_basis IN (?, ?)"
        basis_params: list[Any] = [BASIS_BILLED, BASIS_SUBSCRIPTION]
    else:
        basis_sql = "AND billing_basis = ?"
        basis_params = [BASIS_BILLED]
    ref_sql = ""
    calls_ref_sql = ""
    ref_params: list[Any] = []
    if refs:
        ref_placeholders = ", ".join("?" for _ in refs)
        ref_sql = f" AND account_ref IN ({ref_placeholders})"
        # ``metered_spend_hourly`` stores trimmed/coalesced ``account_ref``;
        # raw ``calls`` slices apply the exact same normalization for parity.
        calls_ref_sql = f" AND COALESCE(NULLIF(TRIM(account_ref), ''), '') IN ({ref_placeholders})"
        ref_params = list(refs)

    lo_35d_hr = (max(0, lo_ms) // HOUR_MS) * HOUR_MS
    lo_30d_hr = (max(0, lo_30d_ms) // HOUR_MS) * HOUR_MS
    lo_7d_hr = (max(0, lo_7d_ms) // HOUR_MS) * HOUR_MS
    lo_24h_hr = (max(0, lo_24h_ms) // HOUR_MS) * HOUR_MS
    hi_hr = (t_ref_int // HOUR_MS) * HOUR_MS
    boundary_hours = {lo_35d_hr, lo_30d_hr, lo_7d_hr, lo_24h_hr, hi_hr}

    fallback_ranges: list[tuple[int, int]] = []
    for b_hr in boundary_hours:
        s = max(lo_ms, b_hr)
        e = min(t_ref_int, b_hr + HOUR_MS)
        if s < e:
            fallback_ranges.append((s, e))
    if pruned_through_hour_ms >= lo_35d_hr:
        s = lo_ms
        e = min(t_ref_int, pruned_through_hour_ms + HOUR_MS)
        if s < e:
            fallback_ranges.append((s, e))

    # Step 1: complete interior hours strictly above max(lo_35d_hr, pruned_through_hour_ms)
    # and strictly below hi_hr, excluding all window boundary hours.
    rollup_min_hr = max(lo_35d_hr, pruned_through_hour_ms)
    if rollup_min_hr + HOUR_MS < hi_hr:
        rollup_sql = (
            "SELECT hour_ms, SUM(cost_micro), SUM(priced_calls), "
            "SUM(unpriced_calls), MIN(min_ts_ms) "
            "FROM metered_spend_hourly "
            f"WHERE provider IN ({placeholders}) "
            "AND hour_ms > ? AND hour_ms < ? "
            f"{basis_sql}{ref_sql} "
            "GROUP BY hour_ms"
        )
        rollup_params: list[Any] = [
            *slugs,
            rollup_min_hr,
            hi_hr,
            *basis_params,
            *ref_params,
        ]
        for row in conn.execute(rollup_sql, rollup_params).fetchall():
            hr = int(row[0])
            if hr in boundary_hours:
                continue
            unpriced = int(row[3] or 0)
            priced = int(row[2] or 0)
            if unpriced > 0:
                fallback_ranges.append((hr, hr + HOUR_MS))
                continue
            if priced <= 0 or row[4] is None:
                continue
            c_hr = int(row[1] or 0)
            min_ts = int(row[4])
            acc.note_activity_ts(min_ts)
            acc.total_micro += c_hr
            acc.hour_micro[hr] = acc.hour_micro.get(hr, 0) + c_hr
            if hr > lo_30d_hr:
                acc.last_30d_micro += c_hr
            if hr > lo_7d_hr:
                acc.last_7d_micro += c_hr
            if hr > lo_24h_hr:
                acc.last_24h_micro += c_hr

    # Step 2: boundary hours, pruned partial hour, and unpriced interior hours
    # restricted to ``id <= watermark_id``. Wrapping ``provider`` in
    # ``LOWER(TRIM(provider))`` matches ``metered_spend_hourly`` normalization
    # and prevents SQLite from choosing single-column ``idx_calls_provider``,
    # while ``+id <= ?`` guarantees ``idx_calls_ts`` is chosen for narrow slices.
    merged_fallbacks = _merge_intervals(fallback_ranges)
    narrow_sql = (
        f"{_RAW_CALL_SELECT}"
        "WHERE ts_ms >= ? AND ts_ms < ? AND +id <= ? "
        f"AND LOWER(TRIM(provider)) IN ({placeholders}) "
        f"{basis_sql}{calls_ref_sql}"
    )
    for s, e in merged_fallbacks:
        if (e - s) <= 48 * HOUR_MS or (
            pruned_through_hour_ms >= 0 and e <= pruned_through_hour_ms + HOUR_MS
        ):
            rows = conn.execute(
                narrow_sql, [s, e, watermark_id, *slugs, *basis_params, *ref_params]
            ).fetchall()
            if rows:
                _fold_raw_rows(
                    rows,
                    acc=acc,
                    lo_ms=lo_ms,
                    t_ref_int=t_ref_int,
                    lo_24h_ms=lo_24h_ms,
                    lo_7d_ms=lo_7d_ms,
                    lo_30d_ms=lo_30d_ms,
                    allow_zai_plan=allow_zai_plan,
                    info_cache=info_cache,
                )
        else:
            _fold_sql_aggregated_range(
                conn,
                acc=acc,
                range_lo_ms=s,
                range_hi_ms=e,
                lo_ms=lo_ms,
                t_ref_int=t_ref_int,
                lo_24h_ms=lo_24h_ms,
                lo_7d_ms=lo_7d_ms,
                lo_30d_ms=lo_30d_ms,
                slugs=slugs,
                refs=refs,
                allow_zai_plan=allow_zai_plan,
                info_cache=info_cache,
                max_id_inclusive=watermark_id,
            )

    # Step 3: live tail (``id > watermark_id``). O(1) rightmost PK seek first;
    # small live tails force the PK range scan with ``+ts_ms`` / ``+provider``
    # (< 1 ms), while mid-backfill gaps use the SQL-aggregated range query.
    max_row = conn.execute("SELECT MAX(id) FROM calls").fetchone()
    max_id = int(max_row[0]) if (max_row is not None and max_row[0] is not None) else 0
    if max_id > watermark_id:
        if max_id - watermark_id <= _TAIL_PK_SCAN_MAX_IDS:
            tail_sql = (
                f"{_RAW_CALL_SELECT}"
                "WHERE id > ? AND +ts_ms >= ? AND +ts_ms < ? "
                f"AND LOWER(TRIM(provider)) IN ({placeholders}) "
                f"{basis_sql}{calls_ref_sql}"
            )
            tail_rows = conn.execute(
                tail_sql,
                [watermark_id, lo_ms, t_ref_int, *slugs, *basis_params, *ref_params],
            ).fetchall()
            if tail_rows:
                _fold_raw_rows(
                    tail_rows,
                    acc=acc,
                    lo_ms=lo_ms,
                    t_ref_int=t_ref_int,
                    lo_24h_ms=lo_24h_ms,
                    lo_7d_ms=lo_7d_ms,
                    lo_30d_ms=lo_30d_ms,
                    allow_zai_plan=allow_zai_plan,
                    info_cache=info_cache,
                )
        else:
            _fold_sql_aggregated_range(
                conn,
                acc=acc,
                range_lo_ms=lo_ms,
                range_hi_ms=t_ref_int,
                lo_ms=lo_ms,
                t_ref_int=t_ref_int,
                lo_24h_ms=lo_24h_ms,
                lo_7d_ms=lo_7d_ms,
                lo_30d_ms=lo_30d_ms,
                slugs=slugs,
                refs=refs,
                allow_zai_plan=allow_zai_plan,
                info_cache=info_cache,
                min_id_exclusive=watermark_id,
            )


def read_metered_ledger_spend(
    provider_slugs: Sequence[str],
    t_ref_ms: int | float,
    *,
    db_path: Path | str | None = None,
    allow_plan_label_for_priced: bool = False,
    account_ref: str | Sequence[str] | None = None,
    scope: str = "key",
) -> MeteredLedgerSpend | None:
    """Read trailing metered spend + run rate from ``calls``, read-only.

    Uses ``metered_spend_hourly`` for complete interior hours when swept
    (falling back to ``idx_calls_ts`` 1-hour slices for window boundaries,
    pruned partial hours, and unpriced/Z.AI hours, plus a primary-key scan for
    live ``id > watermark_id`` tail rows) and a single SQL aggregate query when
    the rollup is absent or cold. Never creates the database and never writes
    (``mode=ro``, ``PRAGMA query_only = ON``). All failures (missing/corrupt/
    locked DB, missing optional columns, unpriceable rows) degrade to ``None``
    / skipped rows and log at debug only. Returns ``None`` when qualifying spend
    in the window is zero so providers the user never spent on never render a
    ``$0.00`` card.

    ``allow_plan_label_for_priced`` is ONLY for a verified Z.AI pay-as-you-go key:
    lop's ``inference_billing_labels`` stamps ``zai`` rows
    ``subscription_api_equivalent`` because ``zai`` is in ``PLAN_ONLY_PROVIDER_IDS``.
    When enabled, token-priced ``zai`` rows are priced from token counts via model
    rates; when False, strictly ``billing_basis='billed'`` rows are admitted.

    ``account_ref`` (a single ref or sequence of refs) restricts the SQL query to
    rows stamped with those exact non-null ``calls.account_ref`` values — rows
    with ``NULL`` or another key's ``account_ref`` never match. ``scope`` labels
    the resulting ``SpendRunRate`` (``"key"`` only when ``account_ref`` isolates a
    single key; ``"account"`` for account-level groups).
    """
    try:
        refs: list[str] = []
        raw_ref = account_ref
        if isinstance(raw_ref, str):
            raw_refs: Sequence[str] = (raw_ref,)
        elif raw_ref is None:
            raw_refs = ()
        else:
            raw_refs = raw_ref
        for item in raw_refs:
            text_ref = str(item or "").strip()
            if text_ref and text_ref not in refs:
                refs.append(text_ref)
        run_scope = scope if scope in ("key", "account") else "key"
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
        resolved = path.resolve()

        # Only admit plan-labelled rows for zai slugs even if a caller mixes ids.
        allow_zai_plan = bool(allow_plan_label_for_priced) and all(
            slug in ("zai", "zai-oauth") for slug in slugs
        )

        # Short-TTL read-through memo ONLY for live wall-clock timestamps so
        # deterministic historical-timestamp tests never hit a bucketed cache.
        # Capture the DB/WAL stat signature BEFORE opening/BEGINning the read
        # snapshot so any concurrent commit after our snapshot starts produces a
        # distinct stat signature on the next read and never serves a stale memo.
        use_memo = abs(time.time() * 1000.0 - t_ref_f) < _LEDGER_MEMO_LIVE_WINDOW_MS
        memo_key: tuple[Any, ...] | None = None
        if use_memo:
            sig = _db_stat_sig(resolved)
            if sig is not None:
                memo_key = (
                    str(resolved),
                    sig,
                    tuple(slugs),
                    tuple(refs),
                    allow_zai_plan,
                    run_scope,
                    t_ref_int // _LEDGER_MEMO_BUCKET_MS,
                )
                now_mono = time.monotonic()
                with _LEDGER_MEMO_LOCK:
                    entry = _LEDGER_MEMO.get(memo_key)
                    if entry is not None:
                        stored_at, cached_val = entry
                        if now_mono - stored_at <= _LEDGER_MEMO_TTL_S:
                            _LEDGER_MEMO.move_to_end(memo_key)
                            return _clone_spend(cached_val)
                        del _LEDGER_MEMO[memo_key]

        lo_24h_ms = t_ref_int - UTC_DAY_MS
        lo_7d_ms = t_ref_int - 7 * UTC_DAY_MS
        lo_30d_ms = t_ref_int - 30 * UTC_DAY_MS
        info_cache: dict[tuple[str, str], Any] = {}
        acc = _SpendAccumulator()

        conn: sqlite3.Connection | None = None
        try:
            uri = f"{resolved.as_uri()}?mode=ro"
            # ``isolation_level=None`` + explicit ``BEGIN`` pins a single SQLite
            # MVCC WAL read snapshot across ``metered_spend_meta``,
            # ``metered_spend_hourly``, boundary/unpriced ``calls`` slices, and
            # the ``id > watermark_id`` live tail so concurrent background
            # ``sweep_metered_spend_hourly()`` or ``prune()`` commits cannot
            # double-count rows or tear the watermark boundary mid-read.
            conn = sqlite3.connect(uri, uri=True, timeout=0.5, isolation_level=None)
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA busy_timeout = 500")
            conn.execute("BEGIN")

            meta: dict[str, str] = {}
            try:
                for k, v in conn.execute(
                    "SELECT key, value FROM metered_spend_meta "
                    "WHERE key IN ('watermark_id', 'pruned_through_hour_ms', 'schema_v')"
                ).fetchall():
                    meta[str(k)] = str(v)
            except sqlite3.OperationalError:
                meta = {}

            watermark_id = 0
            if meta.get("schema_v") == _METERED_SPEND_SCHEMA_V:
                try:
                    watermark_id = int(meta.get("watermark_id", "0") or 0)
                except ValueError:
                    watermark_id = 0

            used_rollup = False
            if watermark_id > 0:
                pruned_through_hour_ms = -1
                if "pruned_through_hour_ms" in meta:
                    try:
                        pruned_through_hour_ms = int(meta["pruned_through_hour_ms"])
                    except ValueError:
                        pruned_through_hour_ms = -1
                try:
                    _read_via_hourly_rollup(
                        conn,
                        acc=acc,
                        watermark_id=watermark_id,
                        pruned_through_hour_ms=pruned_through_hour_ms,
                        lo_ms=lo_ms,
                        t_ref_int=t_ref_int,
                        lo_24h_ms=lo_24h_ms,
                        lo_7d_ms=lo_7d_ms,
                        lo_30d_ms=lo_30d_ms,
                        slugs=slugs,
                        refs=refs,
                        allow_zai_plan=allow_zai_plan,
                        info_cache=info_cache,
                    )
                    used_rollup = True
                except sqlite3.OperationalError:
                    # Missing/partial ``metered_spend_hourly`` table: reset
                    # accumulator and fall back cleanly to the SQL-aggregated
                    # cold query on ``calls``.
                    acc = _SpendAccumulator()
                    used_rollup = False

            if not used_rollup:
                _fold_sql_aggregated_range(
                    conn,
                    acc=acc,
                    range_lo_ms=lo_ms,
                    range_hi_ms=t_ref_int,
                    lo_ms=lo_ms,
                    t_ref_int=t_ref_int,
                    lo_24h_ms=lo_24h_ms,
                    lo_7d_ms=lo_7d_ms,
                    lo_30d_ms=lo_30d_ms,
                    slugs=slugs,
                    refs=refs,
                    allow_zai_plan=allow_zai_plan,
                    info_cache=info_cache,
                )
        finally:
            if conn is not None:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                conn.close()

        result: MeteredLedgerSpend | None
        if not acc.has_events or acc.total_micro <= 0 or acc.first_activity_ms is None:
            result = None
        else:
            # Hourly grid from first observed activity hour up to t_ref, densified
            # with 0.0 in between; hours before first activity are never synthesized.
            first_hour = (acc.first_activity_ms // HOUR_MS) * HOUR_MS
            segs: list[tuple[float, float, float]] = []
            cur = first_hour
            while cur < t_ref_f:
                seg_end = min(float(cur + HOUR_MS), t_ref_f)
                if seg_end <= float(cur):
                    break
                segs.append((float(cur), seg_end, acc.hour_micro.get(cur, 0) / 1_000_000.0))
                cur += HOUR_MS

            est = estimate_spend_run_rate(
                segs,
                t_ref_f,
                birth_censor=False,
                min_span_h=RUN_RATE_MIN_SPAN_H,
                hourly_buckets=True,
            )
            run_rate = (
                SpendRunRate(
                    daily_usd=est["daily_usd"],
                    monthly_usd=est["monthly_usd"],
                    scope=run_scope,
                    basis=BASIS_API_LEDGER,
                    sample_days=est["sample_days"],
                    as_of_ms=t_ref_int,
                )
                if est is not None
                else None
            )
            result = MeteredLedgerSpend(
                last_24h_usd=acc.last_24h_micro / 1_000_000.0,
                last_7d_usd=acc.last_7d_micro / 1_000_000.0,
                last_30d_usd=acc.last_30d_micro / 1_000_000.0,
                segments=segs,
                first_activity_ms=acc.first_activity_ms,
                total_usd=acc.total_micro / 1_000_000.0,
                run_rate=run_rate,
            )

        if memo_key is not None:
            now_mono = time.monotonic()
            with _LEDGER_MEMO_LOCK:
                _LEDGER_MEMO[memo_key] = (now_mono, _clone_spend(result))
                _LEDGER_MEMO.move_to_end(memo_key)
                while len(_LEDGER_MEMO) > _LEDGER_MEMO_MAXSIZE:
                    _LEDGER_MEMO.popitem(last=False)

        return result
    except Exception:  # noqa: BLE001 — usage reporting must never break on ledger state
        logger.debug("metered ledger spend read failed", exc_info=True)
        return None
