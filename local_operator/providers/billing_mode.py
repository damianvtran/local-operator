"""Radient's unlimited billing modes, normalised in one place.

agent-server stamps ``billing_mode`` on every billing payload Local Operator
already fetches (``GET /tenants/{id}/billing/credits``,
``GET /me/billing-sources/capacity`` rows, ``GET /v1/tunnels/billing``, and
``account.billing_mode`` on ``GET /me``). Two values fund usage without a
prepaid balance — ``postpaid`` (metered, invoiced monthly) and ``comp``
(complimentary) — and every Local Operator surface that gates on "is there a
positive balance" must read the mode through this one predicate, so a
surfaced typo cannot unlock one gate while another stays prepaid.

FAIL-SAFE BY CONSTRUCTION. Only those two exact strings count as unlimited.
A missing field (an older agent-server that predates the mode), a ``null``, a
boolean, a number, or any other string — including a future mode this build
does not know — reads as ``""``, i.e. prepaid: the caller keeps today's
balance gate rather than granting access it cannot justify.
"""

from __future__ import annotations

from typing import Any

POSTPAID = "postpaid"
COMP = "comp"
#: The modes that fund usage without a prepaid balance.
UNLIMITED_MODES = (POSTPAID, COMP)


def normalize_mode(value: Any) -> str:
    """A raw ``billing_mode`` value normalised to a mode this build honours.

    Returns ``"postpaid"`` or ``"comp"`` for those exact strings and ``""``
    for everything else — prepaid, absent, null, non-string, unknown.
    """
    if isinstance(value, str) and value in UNLIMITED_MODES:
        return value
    return ""


def unlimited_mode(payload: Any) -> str:
    """The unlimited ``billing_mode`` named in ``payload``, else ``""``.

    ``payload`` is the mapping that carries the field — a billing read's
    ``result``, one capacity ``sources`` row, or the tunnel billing quote.
    Returns ``"postpaid"`` or ``"comp"`` for those exact values and ``""``
    for everything else (absent, null, non-string, ``"prepaid"``, unknown).
    """
    if not isinstance(payload, dict):
        return ""
    return normalize_mode(payload.get("billing_mode"))


def is_unlimited(payload: Any) -> bool:
    """Whether ``payload`` names an unlimited billing mode (fail-safe: False)."""
    return bool(unlimited_mode(payload))
