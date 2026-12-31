"""The daemon's lifecycle: the record goes up with the app, and comes down.

This drives the REAL ``lifespan`` (no uvicorn, but exactly the startup and
shutdown halves uvicorn runs), because that is where the record is published
and removed and the parts can only be checked together: what a reader sees is
a file that exists exactly while the daemon can answer, plus a ``/health`` that
names the same instance the file does. A unit test of either half alone would
pass while the pair disagreed, which is the failure this whole change exists to
end.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from local_operator.server import registry as serve_registry
from local_operator.server.app import app, lifespan
from tests.unit.server.app_state import restored_app_state


@pytest.fixture
def restore_app_state() -> Iterator[None]:
    """Give the process the app state it had before this test.

    ``app`` is a module-level singleton: the lifespan sets a dozen ``app.state``
    attributes to ``None`` on the way out, and the rest of the suite shares
    those attributes (that is why ``test_server_models`` documents the same
    hazard). Snapshotting the whole state is deliberately blunt — a
    hand-written list is exactly the thing that goes stale as the lifespan
    grows.

    Taken through Starlette's mapping interface (``__iter__`` +
    ``__getitem__``), NOT ``vars(app.state)``: that returns ``{'_state': …}``,
    whose value is the same dict the app keeps writing into, so a snapshot taken
    that way would restore the test's own changes. It matters here because
    ``advertised_address(app)`` reads the announced address off this state.
    """
    # The shared helper also detaches lifespan-closed hosts, so a lifespan run
    # here cannot hand a closed auth store back to the next test.
    with restored_app_state(app):
        yield


@pytest.mark.asyncio
async def test_lifespan_publishes_the_record_and_health_identifies_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_app_state: None
) -> None:
    """Published on startup, removed on shutdown, and the two halves agree.

    The address is announced the way ``serve_command`` announces it, including
    an ephemeral-looking port that is NOT the ``--port`` argument, which is the
    case the record exists for.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    serve_registry.announce_address(app, "127.0.0.1", 58474)
    path = serve_registry.record_path(os.getpid(), tmp_path)

    async with lifespan(app):
        assert path.exists(), "the record is published with the app"
        record = json.loads(path.read_text())
        assert (record["pid"], record["host"], record["port"]) == (os.getpid(), "127.0.0.1", 58474)
        assert record["install_kind"] and record["prefix"]
        assert record["instance_id"] == app.state.instance_id

        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport,
            base_url="http://test",
            headers={"Host": "127.0.0.1:1111"},
        ) as client:
            response = await client.get("/health")
        result = response.json()["result"]
        assert response.status_code == 200
        assert result["instance_id"] == record["instance_id"], "same process, same identity"
        assert result["pid"] == record["pid"]

    assert not path.exists(), "a clean exit leaves no record claiming a live daemon"
    assert app.state.serve_record is None


@pytest.mark.asyncio
async def test_idle_update_opt_in_closes_pairing_only_after_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_app_state: None
) -> None:
    from local_operator.network import pairing_attest
    from local_operator.server import desktop_idle_update, reload

    async def capture_listener(config_dir, *, admitting):
        assert config_dir == tmp_path
        app.state.pairing_admission_probe = admitting
        return None

    async def no_control_task(*args):
        pass

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(pairing_attest, "start_service", capture_listener)
    monkeypatch.setattr(desktop_idle_update, "run", no_control_task)
    setattr(app.state, desktop_idle_update.ATTACHED, object())
    async with lifespan(app):
        # The attestation listener is bound by a post-readiness task now
        # (_start_mesh_pairing_attest): give the loop a turn so it has run
        # before reading the admission callback it captured.
        for _ in range(200):
            if hasattr(app.state, "pairing_admission_probe"):
                break
            await asyncio.sleep(0.01)
        admits = app.state.pairing_admission_probe
        assert admits()
        setattr(app.state, reload.ADMISSION_ATTR, True)
        assert admits(), "an ordinary rolling reload may still roll back"
        setattr(app.state, desktop_idle_update.STOPPING, True)
        assert not admits(), "a committed private stop must admit no new pairing work"


@pytest.mark.asyncio
async def test_lifespan_removes_the_record_even_when_teardown_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_app_state: None
) -> None:
    """The removal is under ``finally:`` and is not skippable.

    A raise from any teardown step used to abort the rest of the shutdown half;
    for the record that would mean a file left behind claiming a daemon at a
    port nothing listens on — which is precisely the confusion a stale record
    must never cause, since a reader has no way to tell it from a live one until
    the heartbeat ages out.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    serve_registry.announce_address(app, "127.0.0.1", 58474)
    path = serve_registry.record_path(os.getpid(), tmp_path)

    with pytest.raises(RuntimeError, match="teardown exploded"):
        async with lifespan(app):
            assert path.exists()
            # The FIRST teardown step, so everything after it is skipped.
            #
            # Set directly rather than through ``monkeypatch.setattr`` on
            # purpose: the fixture's restore removes every key the test added,
            # and monkeypatch's undo (which does not run until AFTER that
            # restore) would then ``delattr`` a key that is already gone —
            # ``State.__delattr__`` raises ``KeyError`` for that, turning a
            # passing test into a fixture teardown error.
            app.state.desktop_auth = type("Boom", (), {"close": staticmethod(_raise_teardown)})()

    assert not path.exists()


async def _raise_teardown() -> None:
    raise RuntimeError("teardown exploded")


@pytest.mark.asyncio
async def test_a_boot_that_was_never_announced_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_app_state: None
) -> None:
    """A record is a claim that a daemon is listening at an address.

    An app started by something other than ``lop serve`` — a bare ``uvicorn
    local_operator.server.app:app``, a wrapper script — has no address to make
    that claim with, so it publishes NOTHING. A placeholder record (an empty
    host, port 0) would be the artefact this module exists to remove: a reader
    cannot dial it, and cannot tell it from a live daemon's until the heartbeat
    ages out.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv(serve_registry.SERVE_ANNOUNCE_ENV, raising=False)

    async with lifespan(app):
        assert serve_registry.scan(tmp_path) == [], "no announcer, no record"
        assert getattr(app.state, "serve_record", None) is None
        assert getattr(app.state, "serve_heartbeat", None) is None
        # Identity is not conditional on being discoverable: `/health` still
        # names this process.
        assert app.state.instance_id


@pytest.mark.asyncio
async def test_a_boot_that_only_INHERITED_an_announcement_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_app_state: None
) -> None:
    """The false-rendezvous leak: a nested boot must not advertise its parent.

    ``--reload`` is the only path that announces through the environment, and
    the value names the process that made it, so it is honoured only by a child
    that process spawned. A process that merely INHERITED the variable — an
    agent's shell tool running inside the daemon, a wrapper, a nested boot of the
    same app — reads it, takes nothing from it, and publishes no record. Before
    this rule it published one naming its PARENT's listener with its own pid:
    exactly the record that claims a daemon where none is listening.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    # A real announcement, in the real shape, addressed to a process that is not
    # our spawner: this process's own pid (alive, but it spawned nothing).
    monkeypatch.setenv(serve_registry.SERVE_ANNOUNCE_ENV, f"{os.getpid()} 10.0.0.1 9000")

    async with lifespan(app):
        assert serve_registry.scan(tmp_path) == []
        assert getattr(app.state, "serve_record", None) is None
        assert serve_registry.SERVE_ANNOUNCE_ENV not in os.environ, (
            "the inherited announcement is consumed, so nothing this process "
            "spawns can re-publish it"
        )


@pytest.mark.asyncio
async def test_lifespan_runs_the_retirement_poll_beside_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_app_state: None
) -> None:
    """The poll is started with the publisher, based BEFORE the record, and stopped.

    Driven against the REAL lifespan with the poll itself replaced, because what
    is under test here is the wiring: a poll that a shutdown forgets to stop
    would keep the event loop alive after the listener closed, one started
    without a record has no announcement channel at all (the next test), and one
    whose baseline is sampled AFTER the record is published misses the update
    that lands in between — the record is what a reader waits for, so it flips
    the marker the moment the file appears (QA round 1, Q2).

    So the baseline's ORDER is asserted, not just its presence: the stamp is
    read while the record does not exist yet.
    """
    import asyncio

    from local_operator import buildwatch
    from local_operator.server import retire as serve_retire

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    serve_registry.announce_address(app, "127.0.0.1", 58474)
    path = serve_registry.record_path(os.getpid(), tmp_path)

    stops: list[asyncio.Event] = []
    baselines: list[Any] = []

    async def poll(application, publisher, *, stop, exit_process=None, boot=None):  # noqa: ANN001
        stops.append(stop)
        await stop.wait()

    monkeypatch.setattr(serve_retire, "retirement_poll", poll)

    sampled = buildwatch.boot_build

    def _baseline() -> Any:
        baselines.append(path.exists())
        return sampled()

    monkeypatch.setattr(buildwatch, "boot_build", _baseline)

    async with lifespan(app):
        # One turn of the loop: ``create_task`` schedules the poll, and this is
        # what lets it reach its first line before the assertions read it.
        await asyncio.sleep(0)
        assert len(stops) == 1, "started once, beside the record publisher"
        assert baselines == [False], "the baseline is sampled BEFORE the record exists"
        assert path.exists(), "and the record it is compared against follows it"
        assert app.state.serve_retire is not None
        assert not stops[0].is_set()

    assert stops[0].is_set(), "the shutdown half ends the poll"
    assert app.state.serve_retire is None
    assert app.state.serve_retire_stop is None
    assert (
        app.state.serve_retiring is False
    ), "the one-way latch is cleared for the next boot in this process"


@pytest.mark.asyncio
async def test_lifespan_starts_no_retirement_poll_without_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_app_state: None
) -> None:
    """No record, no poll: a daemon nobody can discover has nobody to tell."""
    import asyncio

    from local_operator.server import retire as serve_retire

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    started: list[asyncio.Event] = []

    async def poll(application, publisher, *, stop, exit_process=None, boot=None):  # noqa: ANN001
        started.append(stop)

    monkeypatch.setattr(serve_retire, "retirement_poll", poll)

    # No announcement, so no record is published (see the inherited-announcement
    # test above for the whole rule).
    async with lifespan(app):
        await asyncio.sleep(0)
        assert started == []
        assert getattr(app.state, "serve_retire", None) is None


@pytest.mark.asyncio
async def test_request_independent_boot_work_runs_only_after_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_app_state: None
) -> None:
    """The boot keeps its load-bearing order before yield; the pairing-attest bind
    and the rolling-contract publish wait for readiness instead of delaying it.

    Measured 0.136.11 serve move: the lifespan spent 1.363 s before the yield,
    and the moving client's first fetch->headers waited behind it. Those two
    awaits are request-independent — a pairing card answer fails closed until
    the socket exists, and the record's contract reads "unknown" (refuse the
    reload) until published — so they must NOT delay the yield, while the steps
    whose order is load-bearing must still run, in order, before it.
    """
    from local_operator.network import pairing_attest
    from local_operator.scheduler_service import SchedulerService
    from local_operator.server import app as app_module
    from local_operator.server import reload as serve_reload
    from local_operator.session.runtime import registry as session_registry
    from local_operator.team_bridge import http_pool

    events: list[str] = []

    class FakeService:
        in_flight = 0
        closed = False

        async def close(self) -> None:
            self.closed = True

    service = FakeService()

    async def fake_start_service(config_dir: Any, **kwargs: Any) -> Any:
        events.append("attest")
        return service

    class FakeWatch:
        async def run(self) -> None:
            await asyncio.Event().wait()

    def fake_install(application: Any, stop: Any = None) -> Any:
        events.append("reload-install")
        return FakeWatch()

    original_start = SchedulerService.start

    async def spy_start(self: Any) -> None:
        events.append("scheduler")
        await original_start(self)

    original_publisher = serve_registry.publisher

    def spy_publisher(record: Any, root: Any = None) -> Any:
        events.append("record-publish")
        return original_publisher(record, root=root)

    original_heartbeat = session_registry.RecordPublisher.heartbeat

    def spy_heartbeat(self: Any, **updates: Any) -> None:
        if "rolling_reload_contract" in updates:
            events.append("rolling-contract")
        original_heartbeat(self, **updates)

    original_bind = http_pool.bind_hub_pool

    def spy_bind() -> None:
        events.append("hub-pool")
        original_bind()

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(pairing_attest, "start_service", fake_start_service)
    monkeypatch.setattr(SchedulerService, "start", spy_start)
    monkeypatch.setattr(serve_reload, "install", fake_install)
    monkeypatch.setattr(serve_registry, "publisher", spy_publisher)
    monkeypatch.setattr(session_registry.RecordPublisher, "heartbeat", spy_heartbeat)
    monkeypatch.setattr(http_pool, "bind_hub_pool", spy_bind)
    monkeypatch.setattr(
        app_module.desktop_sessions,
        "arm_boot_handoff_prewarm",
        lambda _app: events.append("handoff-arm") or (),
    )
    serve_registry.announce_address(app, "127.0.0.1", 58474)

    async with lifespan(app):
        assert events == [
            "handoff-arm",
            "scheduler",
            "reload-install",
            "record-publish",
            "hub-pool",
        ], f"load-bearing order changed or request-independent work awaited pre-yield: {events}"
        assert app.state.mesh_pairing_attest is None, "the listener bound before readiness"
        for _ in range(200):
            if "attest" in events and "rolling-contract" in events:
                break
            await asyncio.sleep(0.01)
        assert set(events[5:]) == {"attest", "rolling-contract"}, events
        assert app.state.mesh_pairing_attest is service, "the deferred listener still ran"
    assert service.closed is True, "shutdown closes the listener the deferred task bound"


@pytest.mark.asyncio
async def test_a_teardown_raise_still_settles_the_post_ready_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_app_state: None
) -> None:
    """An earlier teardown raise must not skip the post-ready settle.

    The pairing-attest listener is bound by a post-readiness task; a raise
    before the teardown's settle point (here ``desktop_auth.close``, the first
    host closed in the try block) used to skip the await entirely, leaving the
    listener socket open and its task unsettled.
    """
    from local_operator.network import pairing_attest

    closed: list[bool] = []

    class FakeService:
        in_flight = 0

        async def close(self) -> None:
            closed.append(True)

    async def fake_start_service(config_dir: Any, **kwargs: Any) -> Any:
        return FakeService()

    async def explode() -> None:
        raise RuntimeError("teardown exploded")

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(pairing_attest, "start_service", fake_start_service)
    with pytest.raises(RuntimeError, match="teardown exploded"):
        async with lifespan(app):
            app.state.desktop_auth = type("Boom", (), {"close": staticmethod(explode)})()
    assert closed == [True], "the listener the deferred task bound is still closed"
    assert getattr(app.state, "mesh_pairing_attest", None) is None


@pytest.mark.asyncio
async def test_a_slow_boot_logs_its_phases_at_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_app_state: None
) -> None:
    """Startup-complete timing must reach the desktop log.

    The daemon's console logging runs at WARNING by default (serve_logging), so
    an INFO phase line is invisible; the slow phases of the pre-yield lifespan
    are the second the moving client's first fetch->headers waits behind
    (0.136.11: 1.363 s between "Started server process" and the yield).

    Captured on the server logger itself: the lifespan replaces the ROOT
    handlers with its ServeLogHandler sink, which is exactly the WARNING-floor
    pipeline the line has to reach.
    """
    from local_operator.server import app as app_module

    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    server_logger = logging.getLogger("local_operator.server")
    capture = Capture(level=logging.WARNING)
    server_logger.addHandler(capture)
    try:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(app_module, "_BOOT_WARN_S", 0.0)
        async with lifespan(app):
            pass
        boot = [
            record.getMessage()
            for record in records
            if record.levelname == "WARNING" and "serve boot: lifespan ready" in record.getMessage()
        ]
        assert len(boot) == 1, f"one boot timing line, not one per phase: {records}"
        assert "scheduler start" in boot[0] and "warmup arm" in boot[0]

        records.clear()
        monkeypatch.setattr(app_module, "_BOOT_WARN_S", 3600.0)
        async with lifespan(app):
            pass
        assert not [
            r for r in records if "serve boot: lifespan ready" in r.getMessage()
        ], "a quiet boot writes nothing"
    finally:
        server_logger.removeHandler(capture)
