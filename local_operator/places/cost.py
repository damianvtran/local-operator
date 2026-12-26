"""Radient Maps cost accounting for ``places``.

Uses ``Decimal`` so summing geocode + search/details + staticmap legs never
drifts by a binary float epsilon and never double-counts staticmap PNG receipts.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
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


def extract_cost_usd(payload: Any) -> float:
    """Read ``cost.amount_usd`` (or ``cost_usd``) from a wrapper JSON response."""
    if not isinstance(payload, dict):
        return 0.0
    cost = payload.get("cost")
    if isinstance(cost, dict):
        for key in ("amount_usd", "usd", "total_usd"):
            if cost.get(key) is not None:
                return float(as_decimal(cost.get(key)))
    for key in ("cost_usd", "amount_usd"):
        if payload.get(key) is not None:
            return float(as_decimal(payload.get(key)))
    return 0.0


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


def staticmap_cost_from_headers(headers: Any) -> float:
    """Read ``X-Radient-Cost-Usd`` from the staticmap response (once per PNG)."""
    if headers is None:
        return 0.0
    try:
        raw = headers.get("x-radient-cost-usd") or headers.get("X-Radient-Cost-Usd")
    except Exception:  # noqa: BLE001
        return 0.0
    return float(as_decimal(raw))


def emit_places_spend(
    callback: Any,
    *,
    amount_usd: float,
    basis: str = "billed",
    usage_record_id: str = "",
) -> None:
    """Emit at most ONE channel-spend record for a completed ``places`` tool call.

    Best-effort, mirroring ``emit_web_spend``: a missing host callback or a
    spend-fold failure must never fail a Maps result the user already received.
    """
    if not callable(callback):
        return
    try:
        record = ChannelSpendRecord(
            record_id=new_record_id("places"),
            ts_ms=now_ms(),
            channel="other",
            provider="google_maps",
            units=1,
            unit="places_calls",
            amount_micro=usd_to_micro(float(amount_usd)),
            billing_basis=BASIS_BILLED if basis == "billed" else BASIS_ESTIMATED,
            cost_source=COST_SOURCE_SERVER if basis == "billed" else "catalogue",
            price_version=PRICE_VERSION_PLACES if basis != "billed" else "",
            usage_record_id=usage_record_id if basis == "billed" else "",
            status=STATUS_OK,
            funding="usage_based",
            detail="google maps places",
        )
        callback(record)
    except Exception:  # noqa: BLE001 — spend accounting never fails the tool
        return
