"""Per-device counts of guardrail judge calls: outcome, latency, model, shape.

WHY. On node2 (3 h of transcripts, 2026-12-10) about one dangerous-delete
review refusal in five was the judge answering outside the ALLOW/BLOCK form,
not a judgement, and nothing recorded per-call outcome, latency or model, so
the rate could only be reconstructed from refusal texts. ``guardrails/judge.py``
hands every judge call here (:func:`record`); the ``guard`` tool's
``diagnostics`` action reads it back (:func:`summary`).

COUNTS ONLY. A row is closed vocabulary plus a bounded model label and a UTC
day: never the brief, the command, the judge's answer or its reason. The
off-contract answer is reduced to a closed SHAPE class
(``judge.off_contract_shape``) before it gets here.

BOUNDED AND LOCAL. ``<config_dir>/guardrails/judge_outcomes.sqlite3``, beside
the guardrail's own per-device ledgers (``created.sqlite``, ``removed.sqlite``),
NOT under ``<config_dir>/guard/``: that directory is Radient Guard's, and a
non-Team install must build no Guard file. The file is 0600; a file that is
not SQLite or carries an unknown schema generation is refused (never
re-created over it). Rows older than :data:`RETENTION_DAYS` are pruned on
every write, and at most :data:`MAX_MODELS_PER_DAY` distinct model labels are
kept per day (the rest fold into ``other``), so it cannot grow without bound.
Nothing uploads, syncs or reports it: no Guard payload collector reads it.
"""

from __future__ import annotations

import datetime as _dt
import re
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from local_operator.guardrails.hostpath import os

SCHEMA_VERSION: Final = 1
#: Same rolling window as the local friction counter (``guard/activity.py``).
RETENTION_DAYS: Final = 30
#: Distinct model labels kept per UTC day; more fold into ``other``.
MAX_MODELS_PER_DAY: Final = 16
_MODEL_CAP: Final = 96
#: Both the SQLite lock timeout and the total time ``judge._emit`` will
#: await a count (queue included). The decision never reads it. Measured
#: (round-1 QA, 2026-12-10): uncontended ``record()`` median
#: 5.8 ms, p90 8.9 ms, max 10.8 ms (n=50); 0.25 s is ~23x that max, and a
#: 5 s wait (the previous value) added 5.0 s to a call when the lock was held.
_BUSY_TIMEOUT_S: Final = 0.25
_MODEL_RE: Final = re.compile(r"[^A-Za-z0-9._:/@+-]")

OUTCOMES: Final = frozenset(
    {"allow", "block", "timeout", "error", "off_contract", "unwired", "retry_skipped"}
)
SHAPES: Final = frozenset(
    {
        "",
        "empty",
        "refusal",
        "question",
        "verdict_with_text",
        "verdict_punctuated",
        "verdict_later_line",
        "verdict_in_prose",
        "other",
    }
)
PATHS: Final = frozenset({"forked", "context_free", "unknown"})
#: Latency bands (upper bounds, seconds), chosen around the measured judge
#: distribution (context-free median 2.3 s, p90 5.0 s; forks up to ~21 s) and
#: the 30 s default timeout.
_BANDS: Final = ((2.0, "lt2s"), (5.0, "2-5s"), (10.0, "5-10s"), (20.0, "10-20s"), (30.0, "20-30s"))
_BAND_LAST: Final = "ge30s"
BANDS: Final = tuple(label for _, label in _BANDS) + (_BAND_LAST,)

_DDL: Final = (
    "CREATE TABLE judge_calls (day TEXT NOT NULL, model TEXT NOT NULL, path TEXT NOT NULL,"
    " attempt INTEGER NOT NULL, outcome TEXT NOT NULL, shape TEXT NOT NULL,"
    " band TEXT NOT NULL, count INTEGER NOT NULL, latency_ms_sum INTEGER NOT NULL,"
    " latency_ms_max INTEGER NOT NULL,"
    " PRIMARY KEY (day, model, path, attempt, outcome, shape, band))",
)


def store_path(config_dir: Path | str) -> Path:
    return Path(config_dir) / "guardrails" / "judge_outcomes.sqlite3"


def _open(path: Path) -> sqlite3.Connection:
    """Open (creating on first use) the store in autocommit mode.

    The same house rules as ``guard/_sqlite.open_store`` (DDL once inside
    ``BEGIN IMMEDIATE`` so two lop processes cannot both initialise it; an
    unknown generation is refused), minus its 0700 chmod of the directory:
    ``guardrails/`` holds other ledgers whose mode is not this file's to set.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create-or-open with O_NOFOLLOW and set the mode on the fd: ``os.chmod``
    # on the path followed a symlink planted at the store's name and re-moded
    # its target (round-1 S-3). A symlinked store raises ELOOP here, before
    # sqlite opens anything; ``judge._emit`` swallows it and drops the count.
    fd = os.open(
        path,
        os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
        0o600,
    )
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        existed = os.fstat(fd).st_size > 0
    finally:
        os.close(fd)
    conn = sqlite3.connect(path, timeout=_BUSY_TIMEOUT_S, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        found = conn.execute("PRAGMA user_version").fetchone()[0]
        if existed and found != SCHEMA_VERSION:
            raise sqlite3.DatabaseError(f"{path.name}: unknown schema generation")
        if not found:
            conn.execute("BEGIN IMMEDIATE")
            if not conn.execute("PRAGMA user_version").fetchone()[0]:
                for statement in _DDL:
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute("COMMIT")
    except BaseException:
        conn.close()
        raise
    return conn


def _utc_today() -> _dt.date:
    return _dt.datetime.now(_dt.timezone.utc).date()


def _utc_day(today: _dt.date | None = None) -> str:
    return (today or _utc_today()).isoformat()


def _band(latency_s: float) -> str:
    for upper, label in _BANDS:
        if latency_s < upper:
            return label
    return _BAND_LAST


def model_label(raw: object) -> str:
    """A bounded, inert ``provider/model_id`` label; ``unknown`` when absent."""
    text = _MODEL_RE.sub("", str(raw or ""))[:_MODEL_CAP]
    return text or "unknown"


def record(
    config_dir: Path | str,
    attempts: Sequence[Any],
    *,
    today: _dt.date | None = None,
    deadline: float | None = None,
) -> None:
    """Count one judge call's attempts, dropping writes past a monotonic deadline."""
    rows = []
    for item in attempts:
        outcome = str(getattr(item, "outcome", ""))
        if outcome not in OUTCOMES:
            continue
        shape = str(getattr(item, "shape", "") or "")
        path = str(getattr(item, "path", "") or "unknown")
        latency = max(0.0, float(getattr(item, "latency_s", 0.0) or 0.0))
        rows.append(
            (
                model_label(getattr(item, "model", "")),
                path if path in PATHS else "unknown",
                1 if int(getattr(item, "attempt", 1) or 1) <= 1 else 2,
                outcome,
                shape if shape in SHAPES else "other",
                _band(latency),
                int(round(latency * 1000)),
            )
        )
    if not rows:
        return
    day = _utc_day(today)
    oldest = (today or _utc_today()) - _dt.timedelta(days=RETENTION_DAYS)
    conn = _open(store_path(config_dir))
    try:
        if deadline is not None:
            # Opening the file or waiting for a writer can outlive the async
            # caller. Don't restart the full busy wait at BEGIN or COMMIT.
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                return
            conn.execute(f"PRAGMA busy_timeout = {remaining_ms}")
        conn.execute("BEGIN IMMEDIATE")
        known = {
            r[0]
            for r in conn.execute("SELECT DISTINCT model FROM judge_calls WHERE day = ?", (day,))
        }
        for model, path, attempt, outcome, shape, band, ms in rows:
            if model not in known and len(known) >= MAX_MODELS_PER_DAY:
                model = "other"
            known.add(model)
            conn.execute(
                "INSERT INTO judge_calls (day, model, path, attempt, outcome, shape, band, count,"
                " latency_ms_sum, latency_ms_max) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)"
                " ON CONFLICT (day, model, path, attempt, outcome, shape, band) DO UPDATE SET"
                " count = count + 1, latency_ms_sum = latency_ms_sum + excluded.latency_ms_sum,"
                " latency_ms_max = max(latency_ms_max, excluded.latency_ms_max)",
                (day, model, path, attempt, outcome, shape, band, ms, ms),
            )
        conn.execute("DELETE FROM judge_calls WHERE day < ?", (oldest.isoformat(),))
        if deadline is not None:
            if time.monotonic() >= deadline:
                conn.execute("ROLLBACK")
                return
            # A reader may still prevent the lock upgrade at COMMIT. Never
            # park a finished transaction there to land after the deadline.
            conn.execute("PRAGMA busy_timeout = 0")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def summary(
    config_dir: Path | str, *, days: int = RETENTION_DAYS, today: _dt.date | None = None
) -> dict[str, Any]:
    """Aggregate the last ``days`` UTC days into a JSON-safe mapping of counts.

    ``calls`` counts judge calls (first attempts and unwired checks);
    ``attempts`` counts every model call by outcome; ``retries`` says how many
    off-contract answers were re-asked, how many of those came back in form,
    and how many were skipped for lack of budget.
    """
    out: dict[str, Any] = {
        "days": days,
        "calls": 0,
        "attempts": {},
        "retries": {"asked": 0, "recovered": 0, "skipped": 0},
        "off_contract_shapes": {},
        "latency_ms": {},
        "latency_bands": {},
        "models": {},
        "paths": {},
    }
    path = store_path(config_dir)
    if not path.is_file():
        return out
    since = ((today or _utc_today()) - _dt.timedelta(days=days - 1)).isoformat()
    conn = _open(path)
    try:
        rows = conn.execute(
            "SELECT model, path, attempt, outcome, shape, band, count, latency_ms_sum,"
            " latency_ms_max FROM judge_calls WHERE day >= ?",
            (since,),
        ).fetchall()
    finally:
        conn.close()
    latency: dict[str, list[int]] = {}
    for row in rows:
        outcome, count = row["outcome"], int(row["count"])
        if row["attempt"] == 1:
            out["calls"] += count
        if outcome == "retry_skipped":
            out["retries"]["skipped"] += count
            continue
        out["attempts"][outcome] = out["attempts"].get(outcome, 0) + count
        if row["attempt"] == 2:
            out["retries"]["asked"] += count
            if outcome in ("allow", "block"):
                out["retries"]["recovered"] += count
        if outcome == "off_contract":
            shape = row["shape"] or "other"
            out["off_contract_shapes"][shape] = out["off_contract_shapes"].get(shape, 0) + count
        if outcome == "unwired":
            continue
        per_model = out["models"].setdefault(row["model"], {})
        per_model[outcome] = per_model.get(outcome, 0) + count
        out["paths"][row["path"]] = out["paths"].get(row["path"], 0) + count
        agg = latency.setdefault(outcome, [0, 0, 0])
        agg[0] += count
        agg[1] += int(row["latency_ms_sum"])
        agg[2] = max(agg[2], int(row["latency_ms_max"]))
        bands = out["latency_bands"].setdefault(outcome, {})
        bands[row["band"]] = bands.get(row["band"], 0) + count
    for outcome, (count, total, peak) in latency.items():
        out["latency_ms"][outcome] = {"mean": round(total / count) if count else 0, "max": peak}
    return out


def format_summary(data: dict[str, Any]) -> str:
    """Model-facing lines for the ``guard`` tool. Labels are already inert."""
    days = data.get("days", RETENTION_DAYS)
    head = f"This device's guardrail judge (last {days} days, counts only):"
    if not data.get("calls"):
        return head + "\n- no judge calls recorded."
    lines = [head, f"- calls: {data['calls']}"]
    attempts = data.get("attempts") or {}
    lines.append(
        "- judge answers (every model call, before verification): "
        + ", ".join(f"{k}={attempts[k]}" for k in sorted(attempts))
    )
    r = data.get("retries") or {}
    lines.append(
        f"- off-contract retries: asked={r.get('asked', 0)}, answered in form="
        f"{r.get('recovered', 0)}, skipped (budget)={r.get('skipped', 0)}"
    )
    shapes = data.get("off_contract_shapes") or {}
    if shapes:
        lines.append(
            "- off-contract shapes: " + ", ".join(f"{k}={shapes[k]}" for k in sorted(shapes))
        )
    lat = data.get("latency_ms") or {}
    if lat:
        lines.append(
            "- latency ms (mean/max): "
            + ", ".join(f"{k}={lat[k]['mean']}/{lat[k]['max']}" for k in sorted(lat))
        )
    models = data.get("models") or {}
    for name in sorted(models)[:MAX_MODELS_PER_DAY]:
        per = models[name]
        lines.append(f"- model {name}: " + ", ".join(f"{k}={per[k]}" for k in sorted(per)))
    return "\n".join(lines)


__all__ = [
    "BANDS",
    "MAX_MODELS_PER_DAY",
    "OUTCOMES",
    "RETENTION_DAYS",
    "SHAPES",
    "format_summary",
    "model_label",
    "record",
    "store_path",
    "summary",
]
