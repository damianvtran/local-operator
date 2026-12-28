"""A usage cache handle shared between threads survives a concurrent close.

Regression for the 2026-12-27 ``serve`` segfaults (22 crashes, ``SIGSEGV`` in
``_pysqlite_query_execute`` on the ``lop-auth-read`` lane, the ``lop-io-fast``
lanes and the ``asyncio_N`` loop threads).

After #6000 the shared ``AuthStore``'s usage-cache reader is opened, read and
``close()``d by the ``lop-auth-read`` lane worker (``_usage_ranked_order`` /
``_reset_candidates``) while a request path (``quota_eligibility`` ->
``_cached_quota_health`` -> ``get``) reads the SAME ``UsageCacheStore`` from
the event loop or an io lane. ``check_same_thread=False`` let both threads in
and nothing serialized the handle, so ``Connection.close`` ran
``sqlite3_close`` + ``db = NULL`` (and freed the connection's ``lru_cache``
statement cache) while the other thread's statement was in flight -- the GIL
is released inside ``sqlite3_step`` / ``sqlite3_prepare``. It then either
dereferenced the NULL ``sqlite3*`` in ``sqlite3_last_insert_rowid`` or ran the
freed statement cache's dict lookup.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import textwrap
import threading
import time

from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.providers.usage_cache import UsageCacheStore, account_preflight_key


def _report(identity: str, now: int, fraction: float) -> UsageReport:
    return UsageReport(
        "anthropic",
        fetched_at=now,
        identity=identity,
        limits=[
            UsageLimit(
                id="shared",
                label="5 hour",
                shared=True,
                window="5 hour",
                amount=UsageAmount(used_fraction=fraction),
                resets_at_ms=now + 3_600_000,
            )
        ],
    )


def _seed(path: pathlib.Path) -> str:
    """Write preflight and warmer rows; return one preflight key."""
    now = int(time.time() * 1000)
    writer = UsageCacheStore(path)
    key = account_preflight_key("anthropic", "synthetic@example.invalid")
    writer.set(
        key,
        "anthropic",
        [_report("synthetic@example.invalid", now, 0.1)],
        expires_at_ms=now + 600_000,
    )
    for i in range(12):
        writer.set(
            f"anthropic:warm-{i}",
            "anthropic",
            [_report(f"warm{i}@example.invalid", now, i / 100.0)],
            expires_at_ms=now + 600_000,
        )
    writer.close()
    return key


def test_close_cannot_pull_the_handle_out_from_under_an_in_flight_statement(tmp_path):
    path = tmp_path / "usage_cache.db"
    key = _seed(path)
    store = UsageCacheStore(path, read_only=True, wal_aware=True)
    assert store.get(key, include_expired=True) is not None  # opens the routing reader

    closer = threading.Thread(target=store.close, name="usage-cache-closer")
    # Hold the store's connection mutex the way a reader mid-statement does:
    # close() must wait for it rather than closing the handle under the query.
    with store._lock:
        closer.start()
        time.sleep(0.05)
        assert closer.is_alive(), "close() did not wait for the in-flight connection use"
        assert store.get(key, include_expired=True) is not None  # handle still intact
    closer.join(5)
    assert not closer.is_alive()
    assert store._conn is None


_HAMMER = textwrap.dedent(
    """
    import sys, threading, time

    from local_operator.providers.usage_cache import UsageCacheStore, account_preflight_key

    path = sys.argv[1]
    store = UsageCacheStore(path, read_only=True, wal_aware=True)
    stop = threading.Event()
    failures = []

    def reader(n):
        i = 0
        while not stop.is_set():
            i += 1
            try:
                store.get(
                    account_preflight_key("anthropic", "synthetic@example.invalid"),
                    include_expired=True,
                )
                store.latest_account_report("anthropic", {f"warm{i % 12}@example.invalid"})
            except Exception as exc:  # a miss is fine, a raised handle is not
                failures.append(type(exc).__name__)

    def closer():
        while not stop.is_set():
            try:
                store.close()
            except Exception as exc:
                failures.append("close:" + type(exc).__name__)

    threads = [threading.Thread(target=reader, args=(n,)) for n in range(3)]
    threads.append(threading.Thread(target=closer))
    for thread in threads:
        thread.start()
    time.sleep(1.5)
    stop.set()
    for thread in threads:
        thread.join(10)
    print("HAMMER-OK" if not failures else f"HAMMER-ERRORS {failures[:5]}")
    """
)


def test_concurrent_readers_against_a_closer_do_not_segfault(tmp_path):
    """The crash shape itself, in a subprocess so a recurrence is a test failure
    instead of a dead pytest worker."""
    path = tmp_path / "usage_cache.db"
    _seed(path)
    proc = subprocess.run(
        [sys.executable, "-c", _HAMMER, str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"hammer exited {proc.returncode} (negative = killed by signal): {proc.stderr[-800:]}"
    )
    assert "HAMMER-OK" in proc.stdout, proc.stdout[-400:]
