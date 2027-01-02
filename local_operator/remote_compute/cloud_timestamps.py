"""Cloud timestamps shared by the client and the HTTP-free sidebar projections."""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping
from typing import NamedTuple


def timestamp_epoch(value: object) -> float:
    """Return positive epoch seconds, or 0 for absent/invalid Cloud timestamps."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return 0.0
    try:
        epoch = float(value)
    except OverflowError:
        return 0.0
    except ValueError:
        try:
            stamp = dt.datetime.fromisoformat(str(value).strip())
        except ValueError:
            return 0.0
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=dt.timezone.utc)
        epoch = stamp.timestamp()
    else:
        # Legacy summaries can carry JS milliseconds as numbers or numeric text.
        if epoch >= 1e11:
            epoch /= 1000.0
    # Exclude Go's zero time, non-finite values and dates beyond datetime's range.
    return epoch if 0.0 < epoch < 253_402_300_800 else 0.0


def timestamp_text(value: object) -> str | None:
    """Keep RFC3339 precision and the summary's string-or-null wire contract."""
    if isinstance(value, str):
        return value
    return str(value) if timestamp_epoch(value) else None


# fromisoformat also accepts dates, arbitrary separators and compact offsets.
# Only an explicit server clock can distinguish a conversation from a heartbeat.
_ZONED_RFC3339 = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?"
    r"(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def _conversation_clock(value: object) -> tuple[str | None, float]:
    if isinstance(value, str) and _ZONED_RFC3339.fullmatch(value):
        epoch = timestamp_epoch(value.upper())
        if epoch:
            return value, epoch
    return None, 0.0


def conversation_activity(value: object) -> str | None:
    """Preserve the server's zoned timestamp verbatim, never infer it from legacy clocks."""
    return _conversation_clock(value)[0]


class CloudTimes(NamedTuple):
    created: float
    last_activity: float
    mtime: float
    conversation_activity_at: str | None


def summary_times(summary: Mapping[str, object]) -> CloudTimes:
    created = timestamp_epoch(summary.get("created_at"))
    activity, epoch = _conversation_clock(summary.get("conversation_activity_at"))
    # An older corrected clock wins over a newer heartbeat. Retain the legacy
    # ordering for older servers, without turning it into conversation evidence.
    last_activity = epoch or timestamp_epoch(summary.get("last_activity_at"))
    # Maintenance also advances updated_at. Use it only for legacy summaries
    # without a better clock. A refresh is never evidence of conversation activity.
    mtime = last_activity or created or timestamp_epoch(summary.get("updated_at"))
    return CloudTimes(created, last_activity, mtime, activity)
