"""Interactive-first admission: a background cold build yields to an ``/events`` open.

WHY (2026-11-25, trace on v0.113.1): the slowest sidebar opens waited while a
DIFFERENT, non-resident session cold-built to serve a background
``GET .../history`` read; the build holds the GIL, so the click's first frame
stretched by 1-1.5 s. ``DesktopSessions.hold_interactive_open`` marks an
``/events`` open in flight from route entry to its snapshot frame, and a
``read=True`` acquire that would cold-build waits (bounded) for it.

These cells pin: the cold build starts after the open's snapshot; a resident
read is never delayed; the wait is bounded; an ``/events`` open never waits on
another; and the hold is released on error and disconnect.

Everything runs under the test's own ``tmp_path`` root with synthetic ids.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.server import retire
from local_operator.server.routes import desktop_sessions
from local_operator.server.utils import desktop_sessions as module
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.session import transcript_index as ti

TOKEN = "synthetic-admission-token"
CLICKED = "abcabc000001"
BACKGROUND = "abcabc000002"


@pytest_asyncio.fixture
async def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    ti._reset_for_tests()
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.serve_retiring = False
    app.state.desktop_sessions = DesktopSessions(
        tmp_path,
        retiring=lambda: bool(getattr(app.state, retire.RETIRING_STATE_ATTR, False)),
    )
    app.include_router(desktop_sessions.router)
    for sid in (CLICKED, BACKGROUND):
        _write_session(tmp_path, sid)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, app, tmp_path
    await app.state.desktop_sessions.close()
    ti._reset_for_tests()


def _write_session(root: Path, sid: str) -> None:
    session = root / "sessions" / sid
    session.mkdir(parents=True, exist_ok=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(root)}))
    rows = [
        {
            "id": "u1",
            "ts": 1.1,
            "type": "message",
            "payload": {"kind": "message", "role": "user", "content": [{"text": "hi"}]},
        },
        {
            "id": "a1",
            "ts": 1.2,
            "type": "message",
            "payload": {"kind": "message", "role": "assistant", "content": [{"text": "hello"}]},
        },
    ]
    with (session / "transcript.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def _record_builds(monkeypatch: pytest.MonkeyPatch, log: list[tuple[str, str]]) -> None:
    """Log ``("build", sid)`` whenever an acquire would construct a cold facade."""
    real = module.DesktopSessionBridge._ensure_facade

    async def recording(self, *args: Any, **kwargs: Any) -> Any:
        if self.remote is None:
            log.append(("build", self.session_id))
        return await real(self, *args, **kwargs)

    monkeypatch.setattr(module.DesktopSessionBridge, "_ensure_facade", recording)


def _gated_events(
    monkeypatch: pytest.MonkeyPatch,
    log: list[tuple[str, str]],
    gates: dict[str, asyncio.Event],
) -> None:
    """``bridge.events`` that waits on its session's gate before the snapshot."""

    async def frames(self, *_args: Any, **_kwargs: Any):
        yield {"type": "open", "session_id": self.session_id, "payload": {}}
        gate = gates.get(self.session_id)
        if gate is not None:
            await gate.wait()
        log.append(("snapshot", self.session_id))
        yield {"type": "snapshot", "session_id": self.session_id, "payload": {}}
        await asyncio.Event().wait()  # a live stream stays open

    monkeypatch.setattr(module.DesktopSessionBridge, "events", frames)


async def _open_until_snapshot(
    client: AsyncClient, sid: str, seen: asyncio.Event, *, paint: bool = True
) -> None:
    # httpx's ASGITransport may buffer a streamed body, so tests observe the
    # snapshot through the server-side ``log`` rather than through ``seen``.
    # A paint open is the renderer's ``open_frame=1`` request; a bare
    # ``/events`` (no query) is the desktop main process's headless lease.
    path = f"/v1/desktop/sessions/{sid}/events" + ("?open_frame=1" if paint else "")
    async with client.stream("GET", path) as response:
        assert response.status_code == 200
        async for line in response.aiter_lines():
            if '"snapshot"' in line:
                seen.set()


async def _cancel(task: asyncio.Task[Any]) -> None:
    task.cancel()
    with pytest.raises((asyncio.CancelledError, Exception)):
        await task


@pytest.mark.asyncio
async def test_background_cold_read_builds_only_after_the_open_snapshot(api, monkeypatch):
    client, app, _root = api
    log: list[tuple[str, str]] = []
    gates = {CLICKED: asyncio.Event()}
    _record_builds(monkeypatch, log)
    _gated_events(monkeypatch, log, gates)
    snap = asyncio.Event()
    opener = asyncio.create_task(_open_until_snapshot(client, CLICKED, snap))
    await asyncio.wait_for(_until(lambda: ("build", CLICKED) in log), 10)
    reader = asyncio.create_task(client.get(f"/v1/desktop/sessions/{BACKGROUND}/history"))
    # Long enough for an unheld read to build: on base it does, here it waits.
    await asyncio.sleep(0.4)
    assert ("build", BACKGROUND) not in log, f"background built during the open: {log}"
    gates[CLICKED].set()
    response = await asyncio.wait_for(reader, 10)
    assert response.status_code == 200, response.text
    assert response.json()["result"]["entries"], "the held read still answers rows"
    assert log.index(("build", BACKGROUND)) > log.index(("snapshot", CLICKED)), log
    await _cancel(opener)
    assert app.state.desktop_sessions._interactive_opens == 0


@pytest.mark.asyncio
async def test_a_resident_read_is_never_delayed(api, monkeypatch):
    client, app, _root = api
    monkeypatch.setattr(module, "INTERACTIVE_ADMISSION_WAIT_S", 5.0)
    log: list[tuple[str, str]] = []
    gates = {CLICKED: asyncio.Event()}  # never set: the open hangs before its snapshot
    _gated_events(monkeypatch, log, gates)
    pool: DesktopSessions = app.state.desktop_sessions
    async with pool.session(BACKGROUND, read=True) as bridge:
        assert bridge.remote is not None  # resident: its facade is built
        opener = asyncio.create_task(_open_until_snapshot(client, CLICKED, asyncio.Event()))
        await asyncio.wait_for(_until(lambda: pool._interactive_opens == 1), 10)
        started = time.monotonic()
        response = await client.get(f"/v1/desktop/sessions/{BACKGROUND}/history")
        elapsed = time.monotonic() - started
    assert response.status_code == 200, response.text
    assert elapsed < 2.0, f"a resident read waited {elapsed:.2f}s on an open"
    await _cancel(opener)


@pytest.mark.asyncio
async def test_the_wait_is_bounded_when_an_open_hangs(api, monkeypatch):
    client, app, _root = api
    monkeypatch.setattr(module, "INTERACTIVE_ADMISSION_WAIT_S", 0.5)
    log: list[tuple[str, str]] = []
    gates = {CLICKED: asyncio.Event()}  # never set
    _gated_events(monkeypatch, log, gates)
    pool: DesktopSessions = app.state.desktop_sessions
    opener = asyncio.create_task(_open_until_snapshot(client, CLICKED, asyncio.Event()))
    await asyncio.wait_for(_until(lambda: pool._interactive_opens == 1), 10)
    started = time.monotonic()
    response = await asyncio.wait_for(client.get(f"/v1/desktop/sessions/{BACKGROUND}/history"), 10)
    elapsed = time.monotonic() - started
    assert response.status_code == 200, response.text
    assert 0.45 <= elapsed < 5.0, f"held {elapsed:.2f}s against a 0.5 s bound"
    await _cancel(opener)


@pytest.mark.asyncio
async def test_an_events_open_never_waits_on_another_open(api, monkeypatch):
    client, app, _root = api
    monkeypatch.setattr(module, "INTERACTIVE_ADMISSION_WAIT_S", 5.0)
    log: list[tuple[str, str]] = []
    gates = {CLICKED: asyncio.Event()}  # the first open hangs; the second has no gate
    _gated_events(monkeypatch, log, gates)
    pool: DesktopSessions = app.state.desktop_sessions
    first = asyncio.create_task(_open_until_snapshot(client, CLICKED, asyncio.Event()))
    await asyncio.wait_for(_until(lambda: pool._interactive_opens == 1), 10)
    started = time.monotonic()
    second = asyncio.create_task(_open_until_snapshot(client, BACKGROUND, asyncio.Event()))
    await asyncio.wait_for(_until(lambda: ("snapshot", BACKGROUND) in log), 10)
    elapsed = time.monotonic() - started
    assert elapsed < 2.0, f"a cold /events open waited {elapsed:.2f}s on another open"
    await _cancel(second)
    await _cancel(first)


@pytest.mark.asyncio
async def test_a_failed_open_releases_the_admission_hold(api):
    client, app, _root = api
    response = await client.get("/v1/desktop/sessions/ffffffff9999/events?open_frame=1")
    assert response.status_code == 404
    pool: DesktopSessions = app.state.desktop_sessions
    assert pool._interactive_opens == 0
    assert pool._idle_event().is_set()


@pytest.mark.asyncio
async def test_a_client_gone_before_the_snapshot_releases_the_admission_hold(api, monkeypatch):
    client, app, _root = api

    async def no_frames(*_args: Any, **_kwargs: Any):
        if False:  # pragma: no cover - keeps this an async generator
            yield {}
        raise asyncio.CancelledError  # the client disconnected mid-open

    monkeypatch.setattr(module.DesktopSessionBridge, "events", no_frames)
    with pytest.raises(BaseException):
        await client.get(f"/v1/desktop/sessions/{CLICKED}/events?open_frame=1")
    pool: DesktopSessions = app.state.desktop_sessions
    assert pool._interactive_opens == 0, "a disconnected open leaked its admission hold"
    started = time.monotonic()
    response = await client.get(f"/v1/desktop/sessions/{BACKGROUND}/history")
    assert response.status_code == 200
    assert time.monotonic() - started < 1.5


@pytest.mark.asyncio
async def test_a_bare_lease_takes_the_admission_hold_until_its_snapshot(api, monkeypatch):
    """A bare ``/events`` (no open_frame/condensed) takes the admission hold too.

    0.136.34 live receipt (06:49:08 serve move): the desktop main reopens its
    computer-use lease stream ``GET .../events`` (no query) after every move and
    that bare open cold-builds its facade (b78fd6119b59: 456.5 ms of a 548.9 ms
    open). With the hold uncounted the boot handoff tail's patient prewarm ran
    its speculative build on top of it (handoff warm 227.3 -> 542.7 ms). What
    stays paint-only: the first-paint gate serial (``_interactive_served``,
    0.136.14 receipt), ``note_view_open`` and the transcript-index
    interactive-open activity window.
    """
    client, app, _root = api
    monkeypatch.setattr(module, "INTERACTIVE_ADMISSION_WAIT_S", 0.4)
    log: list[tuple[str, str]] = []
    gates = {CLICKED: asyncio.Event()}
    _record_builds(monkeypatch, log)
    _gated_events(monkeypatch, log, gates)
    pool: DesktopSessions = app.state.desktop_sessions
    opener = asyncio.create_task(
        _open_until_snapshot(client, CLICKED, asyncio.Event(), paint=False)
    )
    await asyncio.wait_for(_until(lambda: ("build", CLICKED) in log), 10)
    assert pool._interactive_opens == 1, "a bare lease must take the admission hold"
    # The lease's transcript-index paint hold is still live for its own frame's
    # scan pause, but it must NOT register interactive-open activity: with the
    # live-hold window that would defer unrelated background builders for the
    # whole watch stream.
    assert ti._PAINT_HOLDS.get(ti._key(pool.root, CLICKED)), "the lease dropped its scan hold"
    assert not ti.interactive_open_recent(), "a bare lease stamped interactive-open activity"
    # A cold background read on another session yields to the lease's frame,
    # bounded by the admission timeout (delay, never starve), and it answers.
    started = time.monotonic()
    response = await asyncio.wait_for(client.get(f"/v1/desktop/sessions/{BACKGROUND}/history"), 10)
    elapsed = time.monotonic() - started
    assert response.status_code == 200, response.text
    assert elapsed >= 0.35, f"a bare lease's frame must hold a cold read (held {elapsed:.2f}s)"
    gates[CLICKED].set()
    await asyncio.wait_for(_until(lambda: ("snapshot", CLICKED) in log), 10)
    await asyncio.sleep(0.05)
    assert pool._interactive_opens == 0, "the lease released its hold at the snapshot frame"
    assert pool._interactive_served == 0, "a bare lease must not credit the first-paint gate"
    await _cancel(opener)


@pytest.mark.asyncio
async def test_a_bare_lease_never_waits_on_its_own_admission_hold(api, monkeypatch):
    """The bare open's own hold must not delay its own acquire.

    ``own_admission_hold=True``: the route already took the hold at entry, so
    its ``session()`` acquire yields only to OTHER in-flight opens. Without the
    exemption a bare open waited the whole INTERACTIVE_ADMISSION_WAIT_S on
    itself before it could even build.
    """
    client, app, _root = api
    monkeypatch.setattr(module, "INTERACTIVE_ADMISSION_WAIT_S", 30.0)
    log: list[tuple[str, str]] = []
    _gated_events(monkeypatch, log, {})
    pool: DesktopSessions = app.state.desktop_sessions
    opener = asyncio.create_task(
        _open_until_snapshot(client, CLICKED, asyncio.Event(), paint=False)
    )
    started = time.monotonic()
    await asyncio.wait_for(_until(lambda: ("snapshot", CLICKED) in log), 2.0)
    assert time.monotonic() - started < 2.0
    await asyncio.wait_for(_until(lambda: pool._interactive_opens == 0), 2.0)
    assert pool._interactive_opens == 0
    assert pool._interactive_served == 0
    await _cancel(opener)


@pytest.mark.asyncio
async def test_a_patient_idle_wait_waits_for_a_bare_open_hold(api):
    """``_wait_for_interactive_idle(patient=True)`` counts a bare lease's hold.

    The boot handoff tail and every speculative prewarm wait on this signal
    (0.136.34 receipt): a bare lease reopen in flight must hold them until its
    snapshot frame is written, and its release credits no first-paint gate.
    """
    _client, app, _root = api
    pool: DesktopSessions = app.state.desktop_sessions
    release = pool.hold_interactive_open(BACKGROUND, paint=False)
    assert pool._interactive_opens == 1
    waiter = asyncio.create_task(pool._wait_for_interactive_idle(patient=True))
    await asyncio.sleep(0.15)
    assert not waiter.done(), "a patient prewarm wait must yield to a bare lease's frame"
    assert pool._interactive_served == 0
    release()
    await asyncio.wait_for(waiter, 2.0)
    assert pool._interactive_opens == 0
    assert pool._interactive_served == 0, "a bare release credits no first-paint gate"


@pytest.mark.asyncio
async def test_a_paint_open_still_takes_the_hold_and_credits_the_gate(api, monkeypatch):
    """``open_frame=1`` keeps the admission hold and opens the first-paint gate."""
    client, app, _root = api
    log: list[tuple[str, str]] = []
    gates = {CLICKED: asyncio.Event()}
    _record_builds(monkeypatch, log)
    _gated_events(monkeypatch, log, gates)
    pool: DesktopSessions = app.state.desktop_sessions
    opener = asyncio.create_task(_open_until_snapshot(client, CLICKED, asyncio.Event()))
    await asyncio.wait_for(_until(lambda: pool._interactive_opens == 1), 10)
    assert pool._interactive_served == 0
    assert ti.interactive_open_recent(), "a paint open must stamp interactive-open activity"
    gates[CLICKED].set()
    await asyncio.wait_for(_until(lambda: pool._interactive_served == 1), 10)
    assert pool._interactive_opens == 0
    await _cancel(opener)


@pytest.mark.asyncio
async def test_a_bare_lease_yields_to_an_in_flight_paint_open_instead_of_cold_building(
    api, monkeypatch
):
    """``interactive_open=False``: the lease waits behind the click instead of building."""
    client, app, _root = api
    monkeypatch.setattr(module, "INTERACTIVE_ADMISSION_WAIT_S", 5.0)
    log: list[tuple[str, str]] = []
    gates = {CLICKED: asyncio.Event()}
    _record_builds(monkeypatch, log)
    _gated_events(monkeypatch, log, gates)
    pool: DesktopSessions = app.state.desktop_sessions
    paint = asyncio.create_task(_open_until_snapshot(client, CLICKED, asyncio.Event()))
    await asyncio.wait_for(_until(lambda: pool._interactive_opens == 1), 10)
    lease = asyncio.create_task(
        _open_until_snapshot(client, BACKGROUND, asyncio.Event(), paint=False)
    )
    await asyncio.sleep(0.3)
    assert ("build", BACKGROUND) not in log, f"the lease cold-built behind the paint: {log}"
    gates[CLICKED].set()
    await asyncio.wait_for(_until(lambda: ("snapshot", CLICKED) in log), 10)
    await asyncio.wait_for(_until(lambda: ("build", BACKGROUND) in log), 10)
    await _cancel(lease)
    await _cancel(paint)
    assert pool._interactive_opens == 0


@pytest.mark.asyncio
async def test_two_bare_opens_behind_a_paint_open_do_not_block_each_other(api, monkeypatch):
    """Two bare opens parked behind one paint open must not wait on each other.

    Review round 1 MAJOR: every ``/events`` open takes an admission hold, and
    when a bare open's acquire excluded only its own count, two bare opens
    arriving behind an in-flight paint open each counted the OTHER's parked
    hold -- neither could reach its own snapshot frame until the bounded
    admission timeout (measured paint 0.24 s, bare1 2.01 s, bare2 2.02 s
    against INTERACTIVE_ADMISSION_WAIT_S = 2.0). Only opens PAST admission
    delay another bare open's acquire now.
    """
    client, app, root = api
    second_bare = "abcabc000003"
    _write_session(root, second_bare)
    log: list[tuple[str, str]] = []
    gates = {CLICKED: asyncio.Event()}
    _record_builds(monkeypatch, log)
    _gated_events(monkeypatch, log, gates)
    pool: DesktopSessions = app.state.desktop_sessions
    paint = asyncio.create_task(_open_until_snapshot(client, CLICKED, asyncio.Event()))
    await asyncio.wait_for(_until(lambda: pool._interactive_opens == 1), 10)
    bare1 = asyncio.create_task(
        _open_until_snapshot(client, BACKGROUND, asyncio.Event(), paint=False)
    )
    await asyncio.wait_for(_until(lambda: pool._interactive_opens == 2), 10)
    bare2 = asyncio.create_task(
        _open_until_snapshot(client, second_bare, asyncio.Event(), paint=False)
    )
    await asyncio.wait_for(_until(lambda: pool._interactive_opens == 3), 10)
    await asyncio.sleep(0.2)
    assert ("snapshot", BACKGROUND) not in log and (
        "snapshot",
        second_bare,
    ) not in log, f"a bare open framed inside the paint open's window: {log}"
    started = time.monotonic()
    gates[CLICKED].set()
    for sid in (CLICKED, BACKGROUND, second_bare):
        await asyncio.wait_for(_until(lambda sid=sid: ("snapshot", sid) in log), 5)
    elapsed = time.monotonic() - started
    assert elapsed < 1.5, f"the bare burst took {elapsed:.2f}s behind the paint release"
    await _cancel(bare1)
    await _cancel(bare2)
    await _cancel(paint)
    assert pool._interactive_opens == 0
    assert pool._interactive_admitted_opens == 0


async def _until(predicate: Any) -> None:
    while not predicate():
        await asyncio.sleep(0.01)
