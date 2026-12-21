"""Read-only evidence from this machine's retained heavy-lease journal, never uploaded."""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median
from typing import Literal

from local_operator import heavy_audit
from local_operator.guard.ask_diagnosis import (
    MAX_ASKS_LOG_BYTES,
    _read_safe_regular_bytes,
)


@dataclass(frozen=True)
class QueuePressure:
    """Only aggregates may cross the tool boundary, including in structured details."""

    coverage: Literal["retained", "partial", "unavailable"]
    first_event_utc: str | None = None
    last_event_utc: str | None = None
    timeout_count: int | None = None
    median_waited_s: float | None = None
    peak_timeouts_during_successful_hold: int | None = None

    def render(self) -> str:
        source = "Local heavy-job queue · retained lease events"
        if self.coverage == "unavailable":
            return f"{source} unavailable. No usable events; timeout count and overlap unknown."
        window = f"{self.first_event_utc} to {self.last_event_utc}"
        if self.coverage == "partial":
            window += " (partial; readable events only)"
        lines = [f"{source}: {window}.", f"Lease timeout events: {self.timeout_count}."]
        if self.median_waited_s is not None:
            lines[-1] += f" Median wait before timeout: {self.median_waited_s} s."
        elif self.timeout_count:
            lines[-1] += " Median wait unavailable: incomplete wait durations."
        peak = self.peak_timeouts_during_successful_hold
        if peak is None:
            lines.append("Overlap unknown: no successful release interval recorded.")
        else:
            lines.append(
                f"Most timeouts during one successful hold (exit 0): {peak}. "
                "Counted timeout timestamps in [release − held duration, release)."
            )
        if self.timeout_count:
            lines.append(
                "Attempts can overlap; this is not time lost or proof of cause. "
                "Check heavy-job status, narrow or split affected jobs, and avoid duplicate "
                "waiters. Do not interrupt running work."
            )
        return "\n".join(lines)


def _seconds(value: object) -> float:
    # Journal values are JSON numbers, not bools or strings. Conversion, datetime and
    # timedelta can also reject huge integers and out-of-range finite values.
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError
    if not math.isfinite(value) or value < 0:
        raise ValueError
    return float(value)


def _timeout_wait(value: object) -> float | None:
    # A damaged duration removes the basis for the median, not the evidence
    # that this attempt timed out at a known instant.
    try:
        return timedelta(seconds=_seconds(value)).total_seconds()
    except (ValueError, OverflowError):
        return None


def diagnose_queue(root: Path) -> QueuePressure:
    """Count each retained inode once; never take the lease or its rotation lock."""
    live = heavy_audit.audit_path(root / "run" / "heavy-jobs")
    inodes: set[tuple[int, int]] = set()
    attempts: dict[bytes, tuple[datetime, float | None]] = {}
    holds: set[tuple[datetime, datetime]] = set()
    first = last = None
    partial = False
    for generation in range(heavy_audit.AUDIT_GENERATIONS + 1):
        path = live.with_name(f"{live.name}.{generation}") if generation else live
        # Rotation checks size *before* append. Reuse the larger local diagnostic
        # budget, with one probe byte to detect clipping even on a row boundary.
        loaded = _read_safe_regular_bytes(path, root=root, max_bytes=MAX_ASKS_LOG_BYTES + 1)
        if loaded is None:
            # Missing older generations are normal. An unreadable one or a gap
            # before another retained generation is not. Never follow a leaf link.
            if inodes:
                try:
                    path.lstat()
                except FileNotFoundError:
                    continue
                except OSError:
                    pass
                partial = True
            continue
        raw, inode = loaded
        if inode in inodes:  # rotation raced this scan
            partial = True
            continue
        if generation != len(inodes) or not raw or len(raw) > MAX_ASKS_LOG_BYTES:
            partial = True
        inodes.add(inode)
        for line in BytesIO(raw[:MAX_ASKS_LOG_BYTES]):
            # The writer appends the newline in the same write as the event.
            if not line.endswith(b"\n"):
                partial = True
                break
            try:
                row = json.loads(line.decode("utf-8"))
                if not isinstance(row, dict) or row.get("event") not in heavy_audit.EVENTS:
                    raise ValueError
                ts = datetime.fromtimestamp(_seconds(row.get("ts")), UTC)
                if row["event"] == "timeout":
                    waited = _timeout_wait(row.get("waited_s"))
                    if waited is None:
                        partial = True
                    # Distinct callers can time out in the same millisecond with
                    # identical waits. Deduplicate only copies of the whole event.
                    key = sha256(json.dumps(row, sort_keys=True).encode()).digest()
                    attempts[key] = ts, waited
                elif row["event"] == "release":
                    held = timedelta(seconds=_seconds(row.get("held_s")))
                    code = row.get("exit")
                    if code is not None and type(code) is not int:
                        raise ValueError
                    if code == 0:
                        holds.add((ts - held, ts))
            except (ValueError, OverflowError, OSError, RecursionError):
                partial = True
                continue
            first = ts if first is None else min(first, ts)
            last = ts if last is None else max(last, ts)

    if first is None or last is None:
        return QueuePressure("unavailable")
    # Count endpoints in [release - held_s, release), not intersections of
    # waits. Datetime arithmetic preserves the journal's millisecond boundaries.
    ends = sorted(ts for ts, _ in attempts.values())
    waits = [wait for _, wait in attempts.values() if wait is not None]
    peak = max(
        (bisect_left(ends, end) - bisect_left(ends, start) for start, end in holds),
        default=None,
    )
    return QueuePressure(
        "partial" if partial else "retained",
        first.isoformat().replace("+00:00", "Z"),
        last.isoformat().replace("+00:00", "Z"),
        len(attempts),
        median(waits) if waits and len(waits) == len(ends) else None,
        peak,
    )
