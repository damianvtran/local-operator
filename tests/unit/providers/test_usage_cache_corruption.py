"""A corrupt ``usage_cache.db`` heals itself instead of failing silently forever.

Before the fix a damaged file ("database disk image is malformed" / "file is not
a database") made every read and write a DEBUG-only miss for as long as it
stayed on disk, so quota numbers stopped moving with no sign why. A writable
store now moves the bad file aside (kept as ``.corrupt-<ts>``, never deleted),
rebuilds an empty cache, and warns once. Fixtures here are synthetic and live in
``tmp_path``; no real ``~/.local-operator`` file is ever opened.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path

import pytest

from local_operator.providers.usage import UsageReport
from local_operator.providers.usage_cache import (
    USAGE_CACHE_MAX_HEALS,
    UsageCacheStore,
    is_corruption_error,
    leased_account_usage,
)

LOGGER = "local_operator.providers.usage_cache"
FAR_FUTURE_MS = int(time.time() * 1000) + 3_600_000
PAGE = 4096


def _report(provider: str = "anthropic") -> UsageReport:
    return UsageReport(provider=provider, fetched_at=int(time.time() * 1000), identity="a@b.c")


def _build_cache(path: Path, rows: int = 300) -> None:
    """A real, checkpointed cache with enough rows to span several pages."""
    store = UsageCacheStore(path)
    for i in range(rows):
        store.set(f"k{i}", "anthropic", [_report()], expires_at_ms=FAR_FUTURE_MS)
    store.close()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()


def _corrupt(path: Path, mode: str) -> bytes:
    data = bytearray(path.read_bytes())
    if mode == "page":  # garbage inside a b-tree page, valid header
        data[PAGE * 2 : PAGE * 2 + 400] = b"\xff" * 400
    elif mode == "header":  # not a sqlite file at all
        data[0:16] = b"NOT A SQLITE DB!"
    elif mode == "truncated":  # cut mid-page
        data = data[: PAGE * 3 + 100]
    else:  # pragma: no cover
        raise AssertionError(mode)
    path.write_bytes(bytes(data))
    return bytes(data)


def _quick_check_ok(path: Path) -> bool:
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA quick_check").fetchall() == [("ok",)]
    except sqlite3.DatabaseError:
        return False
    finally:
        conn.close()


def _main_quarantine(directory: Path) -> list[Path]:
    return [
        p
        for p in directory.glob("usage_cache.db.corrupt-*")
        if not p.name.endswith(("-wal", "-shm"))
    ]


MODES = ["page", "header", "truncated"]


@pytest.mark.parametrize("mode", MODES)
def test_corrupt_cache_is_quarantined_and_rebuilt_and_write_lands(tmp_path, mode, caplog) -> None:
    db = tmp_path / "usage_cache.db"
    _build_cache(db)
    damaged = _corrupt(db, mode)

    assert not _quick_check_ok(db)  # the fixture really is corrupt for sqlite itself

    store = UsageCacheStore(db)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        # The write that first meets the damage is retried against the rebuilt
        # cache, so it is NOT lost with the bad file.
        store.set("fresh", "anthropic", [_report()], expires_at_ms=FAR_FUTURE_MS)
        got = store.get("fresh")
    assert got is not None and got[0].provider == "anthropic"
    assert store.get("k0") is None  # old rows are gone, not half-readable
    store.close()

    # The cache is healthy again for everyone, including a brand-new process.
    other = UsageCacheStore(db)
    assert other.get("fresh") is not None
    other.close()
    assert _quick_check_ok(db)

    # The damaged file is KEPT, byte-for-byte, never deleted.
    kept = _main_quarantine(tmp_path)
    assert len(kept) == 1
    assert kept[0].read_bytes() == damaged

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and r.name == LOGGER]
    assert len(warnings) == 1
    assert str(kept[0]) in warnings[0].getMessage()


def test_read_that_meets_corruption_heals_for_the_next_call(tmp_path, caplog) -> None:
    """The page-corrupt file opens fine (header and schema intact); the damage
    only shows at the first query, so the heal must live on the read path too."""
    db = tmp_path / "usage_cache.db"
    _build_cache(db)
    _corrupt(db, "page")
    store = UsageCacheStore(db)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert store.get("k0") is None  # this call is a miss...
        store.set("after", "anthropic", [_report()], expires_at_ms=FAR_FUTURE_MS)
        assert store.get("after") is not None  # ...but the cache works right after.
    assert len(_main_quarantine(tmp_path)) == 1
    assert sum(1 for r in caplog.records if r.levelno == logging.WARNING) == 1
    store.close()


def test_many_calls_on_a_corrupt_file_warn_once(tmp_path, caplog) -> None:
    db = tmp_path / "usage_cache.db"
    _build_cache(db)
    _corrupt(db, "header")
    store = UsageCacheStore(db)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        for i in range(10):
            store.get(f"k{i}")
            store.try_lease(f"k{i}")
            store.fetched_at_ms(f"k{i}")
    assert sum(1 for r in caplog.records if r.levelno == logging.WARNING) == 1
    store.close()


def test_leased_preflight_write_survives_a_corrupt_cache(tmp_path) -> None:
    """The routing preflight's fetched report is persisted, not dropped, when the
    first write hits a corrupt file."""
    db = tmp_path / "usage_cache.db"
    _build_cache(db)
    _corrupt(db, "truncated")
    store = UsageCacheStore(db)

    async def fetch() -> UsageReport:
        return _report()

    import asyncio

    report = asyncio.run(leased_account_usage(store, "anthropic:pf:x", "anthropic", fetch))
    assert report is not None
    assert store.get("anthropic:pf:x") is not None
    store.close()


# -- what must NOT be treated as corruption --------------------------------------
def _err(cls: type[sqlite3.DatabaseError], msg: str, code: int | None) -> sqlite3.DatabaseError:
    exc = cls(msg)
    if code is not None:
        exc.sqlite_errorcode = code  # type: ignore[attr-defined]
    return exc


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_err(sqlite3.DatabaseError, "database disk image is malformed", 11), True),
        (_err(sqlite3.DatabaseError, "file is not a database", 26), True),
        (_err(sqlite3.DatabaseError, "x", 11 | (1 << 8)), True),  # extended CORRUPT_VTAB-style
        (_err(sqlite3.DatabaseError, "database disk image is malformed", None), True),
        (_err(sqlite3.OperationalError, "database is locked", 5), False),
        (_err(sqlite3.OperationalError, "database table is locked", 6), False),
        (_err(sqlite3.OperationalError, "disk I/O error", 10), False),
        (_err(sqlite3.OperationalError, "database or disk is full", 13), False),
        (_err(sqlite3.OperationalError, "unable to open database file", 14), False),
        (ValueError("database disk image is malformed"), False),
    ],
)
def test_only_file_damage_counts_as_corruption(exc, expected) -> None:
    assert is_corruption_error(exc) is expected


def test_a_healthy_file_is_never_quarantined_on_a_corruption_error(tmp_path) -> None:
    """Two sessions can hit the same damage at once; the loser must find the
    winner's rebuilt (healthy) file and leave it alone."""
    db = tmp_path / "usage_cache.db"
    store = UsageCacheStore(db)
    store.set("k", "anthropic", [_report()], expires_at_ms=FAR_FUTURE_MS)
    healed = store._heal_if_corrupt(sqlite3.DatabaseError("database disk image is malformed"))
    assert healed is True  # told to reconnect...
    assert _main_quarantine(tmp_path) == []  # ...but nothing was moved
    assert store.get("k") is not None  # and the data is intact
    store.close()


def test_locked_database_is_never_quarantined(tmp_path) -> None:
    db = tmp_path / "usage_cache.db"
    store = UsageCacheStore(db)
    store.set("k", "anthropic", [_report()], expires_at_ms=FAR_FUTURE_MS)
    assert store._heal_if_corrupt(sqlite3.OperationalError("database is locked")) is False
    assert _main_quarantine(tmp_path) == []
    assert store.get("k") is not None
    store.close()


@pytest.mark.parametrize("kwargs", [{"read_only": True}, {"read_only": True, "wal_aware": True}])
def test_read_only_stores_never_move_or_rewrite_a_corrupt_file(tmp_path, kwargs) -> None:
    db = tmp_path / "usage_cache.db"
    _build_cache(db)
    damaged = _corrupt(db, "header")
    before = sorted(p.name for p in tmp_path.iterdir())
    store = UsageCacheStore(db, **kwargs)
    assert store.get("k0") is None
    assert store._heal_if_corrupt(sqlite3.DatabaseError("file is not a database")) is False
    store.close()
    assert db.read_bytes() == damaged
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_quarantine_is_bounded_so_failing_storage_cannot_fill_the_config_dir(tmp_path) -> None:
    db = tmp_path / "usage_cache.db"
    store = UsageCacheStore(db)
    for _ in range(USAGE_CACHE_MAX_HEALS + 3):
        store.set("k", "anthropic", [_report()], expires_at_ms=FAR_FUTURE_MS)
        store.close()
        db.write_bytes(b"NOT A SQLITE DB!" + b"\x00" * 8192)
        time.sleep(0.002)  # distinct millisecond stamps
        store.set("k", "anthropic", [_report()], expires_at_ms=FAR_FUTURE_MS)
    assert len(_main_quarantine(tmp_path)) <= USAGE_CACHE_MAX_HEALS
    store.close()
