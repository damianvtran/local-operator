"""Radient Maps cost accounting for ``places``.

Uses ``Decimal`` so summing geocode + search/details + staticmap legs never
drifts by a binary float epsilon and never double-counts staticmap PNG receipts.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from local_operator.session.channel_spend import (
    BASIS_BILLED,
    BASIS_ESTIMATED,
    COST_SOURCE_SERVER,
    STATUS_OK,
    ChannelSpendRecord,
    new_record_id,
    now_ms,
    usd_to_micro,
)

PRICE_VERSION_PLACES = "radient-places-v1"


def as_decimal(value: Any) -> Decimal:
    if value is None or isinstance(value, bool):
        return Decimal("0")
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return Decimal("0")
    if not d.is_finite() or d < 0:
        return Decimal("0")
    return d


def sum_usd(*amounts: Any) -> float:
    total = sum((as_decimal(a) for a in amounts), Decimal("0"))
    return float(total.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))


def extract_cost_usd(payload: Any) -> float | None:
    """Read ``cost.amount_usd`` (or ``cost_usd``) from wrapper JSON.

    Returns ``None`` (never ``0.0``) when upstream reported NO cost field — so
    callers never fabricate a ``$0`` billed cost on responses that omitted cost.
    """
    if not isinstance(payload, dict):
        return None
    cost = payload.get("cost")
    if isinstance(cost, dict):
        for key in ("amount_usd", "usd", "total_usd"):
            if cost.get(key) is not None:
                return float(as_decimal(cost.get(key)))
    for key in ("cost_usd", "amount_usd"):
        if payload.get(key) is not None:
            return float(as_decimal(payload.get(key)))
    return None


def extract_cost_basis(payload: Any, *, default: str = "billed") -> str:
    """Preserve upstream ``cost.basis`` verbatim (default only when absent)."""
    if isinstance(payload, dict):
        cost = payload.get("cost")
        if isinstance(cost, dict):
            b = cost.get("basis")
            if isinstance(b, str) and b.strip():
                return b.strip()[:32]
    return default


def extract_usage_record_id(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in ("usage_record_id", "request_id"):
        val = payload.get(key)
        if isinstance(val, str) and val:
            return val
    cost = payload.get("cost")
    if isinstance(cost, dict):
        val = cost.get("usage_record_id")
        if isinstance(val, str) and val:
            return val
    return ""


def staticmap_cost_from_headers(headers: Any) -> float | None:
    """Read ``X-Radient-Cost-Usd`` from staticmap response headers (once per PNG).

    Returns ``None`` when the header is absent so staticmap cost is never
    fabricated as ``0.0`` when upstream omitted it.
    """
    if headers is None:
        return None
    try:
        raw = headers.get("x-radient-cost-usd") or headers.get("X-Radient-Cost-Usd")
    except Exception:  # noqa: BLE001
        return None
    if raw is None or str(raw).strip() == "":
        return None
    return float(as_decimal(raw))


def emit_places_spend(
    callback: Any,
    *,
    amount_usd: float,
    basis: str = "billed",
    usage_record_id: str = "",
) -> None:
    """Emit at most ONE channel-spend record for a completed ``places`` tool call.

    Cost basis is preserved truthfully:
    - ``billed`` with positive amount -> ``BASIS_BILLED`` (server-settled charge).
    - ``estimated`` / ``quote`` / ``reservation`` -> ``BASIS_ESTIMATED`` with
      ``cost_source=server`` so the fold NEVER treats an unsettled quote as cash.
    - ``$0`` / negative amounts emit nothing (never a fabricated ``$0 billed`` row).

    Best-effort, mirroring ``emit_web_spend``: accounting never fails a Maps
    result the user already received.
    """
    if not callable(callback):
        return
    amt = float(as_decimal(amount_usd))
    if amt <= 0:
        return
    b_norm = str(basis or "billed").strip().lower()
    is_billed = b_norm == "billed"
    is_estimated = b_norm in ("estimated", "quote", "reservation")
    if not is_billed and not is_estimated:
        return
    try:
        record = ChannelSpendRecord(
            record_id=new_record_id("places"),
            ts_ms=now_ms(),
            channel="other",
            provider="google_maps",
            units=1,
            unit="places_calls",
            amount_micro=usd_to_micro(amt),
            billing_basis=BASIS_BILLED if is_billed else BASIS_ESTIMATED,
            cost_source=COST_SOURCE_SERVER,
            price_version="" if is_billed else PRICE_VERSION_PLACES,
            usage_record_id=(usage_record_id if (is_billed and usage_record_id) else ""),
            status=STATUS_OK,
            funding="usage_based" if is_billed else "",
            detail="google maps places",
        )
        callback(record)
    except Exception:  # noqa: BLE001 — spend accounting never fails the tool
        return
