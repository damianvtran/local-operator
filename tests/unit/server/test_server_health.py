"""
Tests for the health endpoint of the FastAPI server.

This module contains tests for the health check endpoint to ensure
the server is responding correctly, and for the identity it reports: a 200
from ``/health`` used to be the ONLY way to recognise "the backend", and three
daemons on this machine (three builds) each produced one.
"""

import os
import sys
import time

import pytest

from local_operator.server.app import app
from local_operator.server.models.schemas import HealthCheckResponse


@pytest.mark.asyncio
async def test_health_check(test_app_client):
    """Test the health check endpoint using the test_app_client fixture."""
    response = await test_app_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data.get("status") == 200
    assert data.get("message") == "ok"


@pytest.mark.asyncio
async def test_health_check_identifies_the_answering_instance(test_app_client, monkeypatch):
    """The fields that tell one daemon from another, without a lifespan.

    ``instance_id`` comes from app state (minted by the lifespan) and is the
    value the serve rendezvous record also carries, so a discoverer can confirm
    that the process answering ``/health`` is the process it found. ``pid``,
    ``prefix`` and ``install_kind`` are read fresh here precisely because they
    can change under a running daemon: ``lop-update`` replaces the installed
    tree in place, and the install that is SERVING is the one to update.
    """
    monkeypatch.setattr(app.state, "instance_id", "minted-at-startup", raising=False)

    response = await test_app_client.get("/health")
    result = response.json()["result"]

    assert response.status_code == 200
    assert result["instance_id"] == "minted-at-startup"
    assert result["pid"] == os.getpid()
    assert result["prefix"] == sys.prefix
    assert result["install_kind"], "this venv is an editable install, not 'unknown' if empty"
    # Phase 18A positive capability advertisement: this build's `lop update`
    # accepts `--target-version <VERSION>` with fail-closed validation.
    assert result["update_target_version"] is True
    # The original field keeps its spelling and its meaning: it is what the
    # update banner reads, and an older client must keep working untouched.
    assert result["version"] == HealthCheckResponse(version=result["version"]).version


@pytest.mark.asyncio
async def test_health_check_still_answers_without_a_lifespan(test_app_client, monkeypatch):
    """A liveness probe must never be the route that breaks.

    The server suite builds this client WITHOUT running the lifespan, so there
    is no ``instance_id`` to read. An empty string is the truthful answer there
    — unidentified — and it must not become a 500: the field is additive, so a
    harness (or an older in-process caller) that has none still gets a usable
    response.
    """
    monkeypatch.delattr(app.state, "instance_id", raising=False)

    response = await test_app_client.get("/health")

    assert response.status_code == 200
    assert response.json()["result"]["instance_id"] == ""


def test_the_identity_fields_are_additive_for_an_older_client() -> None:
    """An older payload still parses, and the new one is a superset.

    Both directions matter during a rollout: a client written before these
    fields ignores them, and a server that predates them (whose payload has
    only ``version``) still validates here.
    """
    old_payload = HealthCheckResponse(version="0.54.32")
    assert old_payload.instance_id == ""
    assert old_payload.pid == 0
    assert old_payload.prefix == ""
    assert old_payload.install_kind == ""
    assert set(HealthCheckResponse(version="x").model_dump()) == {
        "version",
        "instance_id",
        "pid",
        "prefix",
        "install_kind",
        # The rolling-continuity contract, additive like the four above: an older
        # client drops the key, and a server that predates it (the old payload
        # asserted below) still validates. Pinned so the key cannot silently
        # disappear from the fresh-serving-process health report.
        "rolling_reload_contract",
        # The same-OS-user check's posture (follow-up D), additive and
        # defaulted to None: absent on older servers and under test clients.
        "peer_uid_check",
        # Phase 18A pinned `lop update --target-version <VERSION>` capability:
        # defaulted to False so older server payloads fail closed.
        "update_target_version",
    }
    assert old_payload.peer_uid_check is None
    assert old_payload.update_target_version is False


@pytest.mark.asyncio
async def test_a_probe_burst_reads_the_install_identity_once(test_app_client, monkeypatch):
    """Serve stalls, 2026-11-15 & 2026-12-30: stale-while-revalidate on ``/health``.

    A probe burst inside ``INSTALL_IDENTITY_TTL_S`` pays for one reading. Once
    the TTL expires, ``/health`` returns the warm cached identity immediately
    while triggering a single background refresh so an editable checkout or
    in-place ``lop-update`` appears on the very next poll without blocking.
    """
    import asyncio

    from local_operator import update
    from local_operator.server.routes import health

    calls = {"n": 0}

    def counted() -> str:
        calls["n"] += 1
        return f"9.9.{calls['n']}"

    clock = {"now": 1_000.0}
    monkeypatch.setattr(update, "installed_version", counted)
    monkeypatch.setattr(health.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(health, "_install_identity", None)
    monkeypatch.setattr(health, "_identity_read", None)

    first = (await test_app_client.get("/health")).json()["result"]
    clock["now"] += health.INSTALL_IDENTITY_TTL_S / 2
    second = (await test_app_client.get("/health")).json()["result"]
    assert calls["n"] == 1 and first["version"] == second["version"] == "9.9.1"

    clock["now"] += health.INSTALL_IDENTITY_TTL_S
    third = (await test_app_client.get("/health")).json()["result"]
    # Warm stale probe returns cached identity immediately while refreshing off-loop.
    assert third["version"] == "9.9.1"
    refresh_task = health._identity_read
    assert refresh_task is not None
    await asyncio.wait_for(refresh_task, timeout=2.0)

    fourth = (await test_app_client.get("/health")).json()["result"]
    assert calls["n"] == 2 and fourth["version"] == "9.9.2"


@pytest.fixture
def fresh_identity_reader(monkeypatch):
    """An empty identity cache, no shared read, no failing streak, a 0.2 s bound.

    The shared read is module state (one in flight per process), so a test that
    leaves a stuck read behind must not hand it to the next test. ``raising``
    is off only so the base-code proofs (which have no shared read) still run.
    """
    from local_operator.server.routes import health

    monkeypatch.setattr(health, "_install_identity", None)
    monkeypatch.setattr(health, "_identity_read", None, raising=False)
    monkeypatch.setattr(health, "_identity_read_failing", False, raising=False)
    monkeypatch.setattr(health, "INSTALL_IDENTITY_READ_TIMEOUT_S", 0.2)
    return health


@pytest.mark.asyncio
async def test_identity_refresh_does_not_queue_behind_session_work(
    test_app_client, monkeypatch, fresh_identity_reader
):
    """A responsive loop and disk must report the real build even under load."""
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from local_operator.server.utils.executors import ServerExecutors

    executors = ServerExecutors(interactive_workers=1, background_workers=1, snapshot_workers=1)
    monkeypatch.setattr(app.state, "executors", executors, raising=False)
    monkeypatch.setattr(
        fresh_identity_reader, "_read_install_identity_from_disk", lambda: ("9.9.9", "pipx")
    )
    release = threading.Event()
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as shared:
        monkeypatch.setattr(loop, "_default_executor", shared)
        try:
            for pool in (shared, executors.interactive, executors.background, executors.snapshot):
                pool.submit(release.wait, 5)
            response = await test_app_client.get("/health")
            assert response.json()["result"]["version"] == "9.9.9"
        finally:
            release.set()
            executors.shutdown()


@pytest.mark.asyncio
async def test_a_stuck_identity_read_does_not_stall_the_loop(
    test_app_client, monkeypatch, fresh_identity_reader
):
    """QA Q1 on #4143: ``/health`` read the install identity ON the loop.

    A disk that does not answer (the 145 s ``importlib.metadata`` read of
    2026-11-17) froze every coroutine with it, and ``/health`` -- the route
    pollers use to decide the daemon is alive -- was the one doing it. Now the
    read runs off the loop: a concurrent coroutine keeps ticking, and the probe
    answers within its bound with the last known identity, or ``unknown`` when
    there has never been one. The release timer only keeps the pre-fix code
    from hanging the suite; it fires long after every bound asserted here.
    """
    import asyncio
    import threading

    from local_operator import update

    health = fresh_identity_reader
    release = threading.Event()
    safety = threading.Timer(3.0, release.set)
    safety.start()
    entries = {"n": 0}

    def stuck() -> str:
        entries["n"] += 1
        release.wait()
        return "9.9.9"

    monkeypatch.setattr(update, "installed_version", stuck)

    gaps: list[float] = []

    async def ticker(stop: asyncio.Event) -> None:
        loop = asyncio.get_running_loop()
        last = loop.time()
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = loop.time()
            gaps.append(now - last)
            last = now

    try:
        stop = asyncio.Event()
        ticking = asyncio.create_task(ticker(stop))
        await asyncio.sleep(0.05)
        loop = asyncio.get_running_loop()

        started = loop.time()
        cold = await test_app_client.get("/health")
        cold_elapsed = loop.time() - started

        # A stale reading exists now: the stuck read must not withhold it.
        health._install_identity = (time.monotonic() - 100.0, "1.2.3", "uv-tool")
        started = loop.time()
        warm = await test_app_client.get("/health")
        warm_elapsed = loop.time() - started

        stop.set()
        await ticking
        # Read BEFORE releasing: the warm probe joined (or deferred to) the
        # stuck read rather than starting a second thread (review R1-2).
        reads_started = entries["n"]
    finally:
        release.set()
        safety.cancel()

    assert reads_started == 1, f"{reads_started} identity reads ran at once"

    assert cold_elapsed < 1.5 and warm_elapsed < 1.5, (cold_elapsed, warm_elapsed)
    assert max(gaps) < 0.5, f"the loop stalled for {max(gaps):.2f} s"
    assert cold.status_code == 200
    assert (cold.json()["result"]["version"], cold.json()["result"]["install_kind"]) == (
        "unknown",
        "unknown",
    )
    assert warm.status_code == 200
    assert (warm.json()["result"]["version"], warm.json()["result"]["install_kind"]) == (
        "1.2.3",
        "uv-tool",
    )


@pytest.mark.asyncio
async def test_a_fresh_identity_is_served_without_a_read(
    test_app_client, monkeypatch, fresh_identity_reader
):
    """The TTL still means what it said: inside it, no read at all."""
    from local_operator import update

    health = fresh_identity_reader

    def must_not_read() -> str:
        raise AssertionError("a TTL hit read the disk")

    monkeypatch.setattr(update, "installed_version", must_not_read)
    health._install_identity = (time.monotonic(), "4.5.6", "pipx")

    result = (await test_app_client.get("/health")).json()["result"]

    assert (result["version"], result["install_kind"]) == ("4.5.6", "pipx")
    assert not health._identity_read_failing


@pytest.mark.asyncio
async def test_a_cold_probe_reports_the_real_installed_version(
    test_app_client, fresh_identity_reader
):
    """The normal path, through the off-loop read, still reports this install."""
    import importlib.metadata

    from local_operator.update import install_kind, installed_version

    expected = installed_version() or importlib.metadata.version("local-operator")

    result = (await test_app_client.get("/health")).json()["result"]

    assert result["version"] == expected != "unknown"
    assert result["install_kind"] == install_kind().value
    assert fresh_identity_reader._install_identity is not None


@pytest.mark.asyncio
async def test_concurrent_cold_probes_join_one_healthy_read(
    test_app_client, monkeypatch, fresh_identity_reader, caplog
):
    """Review R1-1 on #4157: overlapping probes on a HEALTHY disk.

    The first cut gave the route a single-caller reader that refused a second
    read while one was in flight, so a probe arriving during another's ~50 ms
    read answered ``unknown`` at once and logged "did not answer" on a disk
    that was fine. Before it, the inline read made that probe wait. Both
    probes must now get the real reading, from ONE read, with no WARNING.
    """
    import asyncio
    import logging

    from local_operator import update

    health = fresh_identity_reader
    # The fixture's 0.2 s bound is 4x the read, so only a refusal (not a slow
    # CI box) can push the second probe off the real version.
    entries = {"n": 0}

    def healthy_but_not_instant() -> str:
        entries["n"] += 1
        time.sleep(0.05)
        return "9.9.9"

    monkeypatch.setattr(update, "installed_version", healthy_but_not_instant)
    caplog.set_level(logging.DEBUG)

    first, second = await asyncio.gather(
        test_app_client.get("/health"), test_app_client.get("/health")
    )

    versions = [r.json()["result"]["version"] for r in (first, second)]
    assert versions == ["9.9.9", "9.9.9"]
    assert entries["n"] == 1, f"{entries['n']} reads for one overlapping burst"
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings == []
    assert not getattr(health, "_identity_read_failing", False)


@pytest.mark.asyncio
async def test_warm_stale_probe_never_blocks_on_slow_disk_and_picks_up_editable_change(
    test_app_client, monkeypatch, fresh_identity_reader, caplog
):
    """Stale-while-revalidate: warm ``/health`` never stalls on a slow disk refresh.

    Even when the disk read takes longer than ``INSTALL_IDENTITY_READ_TIMEOUT_S``,
    a warm probe answers immediately with the cached identity, starts at most
    ONE background refresh without logging a 1 s timeout warning, and serves
    the updated version on the next poll once the background refresh lands.
    """
    import asyncio
    import logging
    import threading

    from local_operator import update

    health = fresh_identity_reader
    # Use a long cold-read timeout (10 s) while blocking the disk read on an
    # unreleased Event: returning before `release.set()` proves structurally
    # (independent of host CPU load) that warm `/health` never waits on disk.
    monkeypatch.setattr(health, "INSTALL_IDENTITY_READ_TIMEOUT_S", 10.0)

    entered = threading.Event()
    release = threading.Event()
    entries = {"n": 0}

    def slow_editable_read() -> str:
        entries["n"] += 1
        entered.set()
        release.wait(timeout=15.0)
        return "9.10.0"

    monkeypatch.setattr(update, "installed_version", slow_editable_read)
    # Seed a warm but TTL-expired cached identity.
    health._install_identity = (
        time.monotonic() - health.INSTALL_IDENTITY_TTL_S - 5.0,
        "9.9.0",
        "editable",
    )
    caplog.set_level(logging.WARNING, logger="local_operator.server.routes.health")

    loop = asyncio.get_running_loop()
    try:
        t0 = loop.time()
        resp1 = await test_app_client.get("/health")
        elapsed1 = loop.time() - t0
        # A second overlapping warm stale poll also returns immediately and joins
        # the same single-flight background refresh instead of spawning a second one.
        t1 = loop.time()
        resp2 = await test_app_client.get("/health")
        elapsed2 = loop.time() - t1

        assert resp1.status_code == 200 and resp2.status_code == 200
        assert resp1.json()["result"]["version"] == "9.9.0"
        assert resp2.json()["result"]["version"] == "9.9.0"
        # Both warm polls returned well below the 10 s cold timeout while the
        # background disk read is still blocked on `release`.
        assert elapsed1 < 2.0 and elapsed2 < 2.0, (elapsed1, elapsed2)
        # Yield the event loop so the scheduled background task enters the worker thread.
        deadline = loop.time() + 2.0
        while not entered.is_set() and loop.time() < deadline:
            await asyncio.sleep(0.01)
        assert entered.is_set(), "background refresh never entered the worker thread"
        assert not release.is_set()
        assert entries["n"] == 1
        assert caplog.records == []
    finally:
        release.set()

    refresh_task = health._identity_read
    assert refresh_task is not None
    await asyncio.wait_for(refresh_task, timeout=2.0)

    # Next poll serves the newly refreshed editable version immediately.
    resp3 = await test_app_client.get("/health")
    assert resp3.status_code == 200
    assert resp3.json()["result"]["version"] == "9.10.0"
    assert entries["n"] == 1
    assert caplog.records == []


@pytest.mark.asyncio
async def test_cold_probe_timeout_still_logs_warning_and_returns_unknown(
    test_app_client, monkeypatch, fresh_identity_reader, caplog
):
    """Cold probes with no cached identity still enforce the read timeout and warn once."""
    import asyncio
    import logging
    import threading

    from local_operator import update

    health = fresh_identity_reader
    monkeypatch.setattr(health, "INSTALL_IDENTITY_READ_TIMEOUT_S", 0.05)

    release = threading.Event()

    def stuck_cold() -> str:
        release.wait(timeout=5.0)
        return "9.11.0"

    monkeypatch.setattr(update, "installed_version", stuck_cold)
    caplog.set_level(logging.WARNING, logger="local_operator.server.routes.health")

    try:
        resp = await test_app_client.get("/health")
        assert resp.status_code == 200
        result = resp.json()["result"]
        assert (result["version"], result["install_kind"]) == ("unknown", "unknown")
        assert any("did not answer" in rec.getMessage() for rec in caplog.records)
        assert health._identity_read_failing is True
    finally:
        release.set()

    if health._identity_read is not None:
        await asyncio.wait_for(health._identity_read, timeout=2.0)
    assert health._identity_read_failing is False
    resp_after = await test_app_client.get("/health")
    assert resp_after.json()["result"]["version"] == "9.11.0"
