"""Lossless stat fields for SQLite-backed file identities.

Windows can return unsigned 64-bit volume serials and 128-bit file IDs; even
nanosecond timestamps can exceed SQLite's signed 64-bit range. Preserve the
INTEGER representation for values that fit, including every legacy row. For
wider values use a decimal ASCII BLOB: an INTEGER-affinity column would
round a decimal string to REAL instead. No schema migration is needed.
"""

from __future__ import annotations

import sqlite3


def encode_stat(value: int) -> int | bytes:
    """Bind the same canonical value for inserts and equality queries."""
    if -(1 << 63) <= value < (1 << 63):
        return value
    return str(value).encode("ascii")


def decode_stat(value: object) -> int:
    """Restore a native stat integer, never coercing a rounded REAL into a match.

    Raises ``sqlite3.DataError`` on a damaged value. Readers of many rows must
    confine that to the damaged row: it proves nothing about its neighbours.
    """
    if isinstance(value, int):
        return value
    if isinstance(value, bytes):
        try:
            number = int(value)
        except ValueError as exc:
            raise sqlite3.DataError("invalid file identity in SQLite") from exc
        # int() also accepts signs, whitespace, underscores and leading zeros.
        # A second spelling would disagree with SQL equality on the same key.
        if encode_stat(number) == value:
            return number
    raise sqlite3.DataError("invalid file identity in SQLite")
