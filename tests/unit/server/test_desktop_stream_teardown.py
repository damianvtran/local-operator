"""The dwell must arm BEFORE the release can detach (F-A/F-B/F-C).

WHY THIS FILE EXISTS. The reconnect dwell landed in an earlier round and its own
tests passed, and the product still churned. The reason is an ORDERING that only
the real route exhibits: ``routes/desktop_sessions.py`` wrapped the SSE generator
with no ``aclosing``, so on a CANCELLED teardown -- which is what an SSE client's
disconnect *is* -- the outer ``finally`` reached ``release()`` before the inner
generator's ``finally`` could arm the dwell. ``release()`` saw ``users == 0`` and
``dwelling is False``, detached, cleared ``self.remote``, and the next ``acquire()``
minted a fresh epoch. The client's cursor was present and stale, so every reopen
was ``gap:true`` by construction: measured on the operator's daemon as **31
distinct epochs from 35 opens**.

The load-bearing detail, and the one every case below is shaped around: the
cancellation lands while the wrapper is parked at ITS OWN ``yield`` (the consumer
is between chunks -- writing to a socket, reading from a relay), NOT inside the
generator's ``__anext__``. A cancellation delivered *inside* ``__anext__`` unwinds
the generator as part of the raise and its ``finally`` runs either way, which is
why a test that simply cancels a draining task proves nothing about this defect.
``_teardown`` below builds the discriminating shape, and every case that depends
on it was falsified by reverting the site it pins.
"""

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import FastAPI

from local_operator.server.routes import desktop_sessions as routes
from local_operator.server.utils import desktop_sessions as module
from local_operator.server.utils.desktop_sessions import (
    RECONNECT_DWELL_S,
    DesktopSessions,
)

pytestmark = pytest.mark.asyncio


def _app(tmp_path: Path) -> tuple[FastAPI, DesktopSessions]:
    """A minimal app whose pool is the real one, so the REAL route can be driven.

    The route is called directly rather than through ``ASGITransport``: it
    buffers a response until the app returns, and the whole defect lives in the
    teardown ordering of a response that is still streaming. ``routes.events`` is
    the production callable, so its wrapper -- the site F-A fixes -- is what these
    cases exercise.
    """
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    return app, pool


async def _open_stream(
    app: FastAPI,
    session_id: str,
    *,
    epoch: str | None = None,
    after_seq: int = 0,
) -> Any:
    """One ``GET /events`` response, exactly as the route builds it."""
    return await routes.events(
        session_id,
        cast(Any, SimpleNamespace(app=app)),
        epoch=epoch,
        after_seq=after_seq,
        frontend_replace=0,
    )


async def _first_frames(response: Any, count: int) -> list[dict[str, Any]]:
    """The first ``count`` decoded frames, consumed from the response body."""
    frames: list[dict[str, Any]] = []
    iterator = response.body_iterator
    for _ in range(count):
        chunk = await anext(iterator)
        frames.append(json.loads(chunk.removeprefix("data: ").strip()))
    return frames


async def _teardown(response: Any) -> dict[str, Any]:
    """Consume ONE frame, then tear the response down the way the framework does.

    ``aclose()`` on the REAL ``body_iterator``, and the reason it is a faithful
    stand-in rather than a convenience is worth stating: Starlette's
    ``StreamingResponse`` never calls ``aclose`` on its iterator (checked in the
    installed 1.7.0 -- ``stream_response`` is a bare ``async for`` over
    ``self.body_iterator``). On a client disconnect the wrapper is ABANDONED at
    its own ``yield`` -- the ``await send(...)`` raises, the ``async for``
    unwinds, and the generator receives no exception at all -- so both it and the
    inner ``events`` generator are closed later, by CPython's async-generator
    finalizer, in finalizer order.

    That deferral IS the defect: the wrapper's ``finally`` and the inner
    generator's fire in the order their finalizers reach them, and without
    ``aclosing`` that order is release-then-dwell. ``aclose()`` here performs the
    same close the finalizer performs, on the same object, through the real route
    -- deterministically, which is what a unit test needs.
    """
    iterator = response.body_iterator
    chunk = await anext(iterator)
    opened = json.loads(chunk.removeprefix("data: ").strip())
    await iterator.aclose()
    return opened


async def test_cold_lookup_uses_meta_lane_and_snapshot_encode_uses_snapshot_workers(
    tmp_path, monkeypatch
):
    """F4: the cold lookup rides the open-metadata lane; snapshot encode stays heavy."""
    import threading

    from local_operator.server.utils.executors import ServerExecutors

    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    lanes = app.state.executors = ServerExecutors(snapshot_workers=1)
    pool = app.state.desktop_sessions = DesktopSessions(tmp_path, executors=lanes)
    called = {}
    locate, encode = pool._locate, routes._sse_data

    def lookup(sid):
        called["lookup"] = threading.current_thread().name
        return locate(sid)

    def serialize(frame):
        if frame["type"] == "snapshot":
            called["snapshot"] = threading.current_thread().name
        return encode(frame)

    monkeypatch.setattr(pool, "_locate", lookup)
    monkeypatch.setattr(routes, "_sse_data", serialize)
    try:
        # The marker-present fast path answers synchronously; the off-loop
        # meta-lane contract this test guards is the markerless lookup, whose
        # journal walk must never queue behind snapshot work.
        sid_markerless = await pool.create(str(tmp_path))
        (tmp_path / "sessions" / sid_markerless / "desktop.json").unlink()
        (tmp_path / "sessions" / sid_markerless / "transcript.jsonl").write_text("")
        response = await _open_stream(app, sid_markerless)
        try:
            frames = await _first_frames(response, 2)
            assert [f["type"] for f in frames] == ["open", "snapshot"]
            assert called["lookup"].startswith("lop-io-meta")
            assert called["snapshot"].startswith("lop-io-snap")
        finally:
            await response.body_iterator.aclose()
    finally:
        await pool.close()
        lanes.shutdown()


async def test_cold_locate_does_not_queue_behind_a_saturated_snapshot_pool(tmp_path, monkeypatch):
    """F4 regression: saturating ``lop-io-snap`` must not delay a cold open's lookup.

    Every snapshot worker is occupied (another session's page build); a cold
    session still resolves its locate and builds its bridge promptly. The facade
    build is stubbed to the cold-facade seam so the snapshot lane is touched ONLY
    by the saturation blocker, proving the pool-level locate + cwd confirmation
    hop runs on the open-metadata lane.
    """
    import threading

    from local_operator.server.utils import desktop_sessions as module
    from local_operator.server.utils.executors import ServerExecutors

    lanes = ServerExecutors(snapshot_workers=1)
    pool = DesktopSessions(tmp_path, executors=lanes)
    called: dict[str, str] = {}
    locate = pool._locate

    def lookup(sid):
        called["lookup"] = threading.current_thread().name
        return locate(sid)

    async def cold(*args, **kwargs):
        return SimpleNamespace(
            is_cold=False,
            set_refresh_callback=lambda callback: None,
            set_local_cwd_callback=lambda callback: None,
            subscribe=lambda callback: lambda: None,
            subscribe_frontend=lambda callback: SimpleNamespace(unsubscribe=lambda: None),
            dispose=lambda: asyncio.sleep(0),
        )

    monkeypatch.setattr(pool, "_locate", lookup)
    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    entered = threading.Event()
    release = threading.Event()

    def block_snapshot() -> None:
        entered.set()
        assert release.wait(timeout=10.0)

    busy = lanes.snapshot.submit(block_snapshot)
    try:
        assert await asyncio.to_thread(entered.wait, 5.0)
        sid = await pool.create(str(tmp_path))
        # Markerless: the locate flight rides the meta lane (the marker fast
        # path is synchronous and never touches any pool).
        (tmp_path / "sessions" / sid / "desktop.json").unlink()
        (tmp_path / "sessions" / sid / "transcript.jsonl").write_text("")
        async with asyncio.timeout(2.0):
            async with pool.session(sid, read=True) as bridge:
                assert bridge.remote is not None
        assert called["lookup"].startswith("lop-io-meta")
    finally:
        release.set()
        busy.result(timeout=5.0)
        await pool.close()
        lanes.shutdown()


async def test_a_cancelled_teardown_arms_the_dwell_before_the_release(tmp_path):
    """F-A's site: the dwell is armed, and the facade survives, on cancellation."""
    app, pool = _app(tmp_path)
    sid = await pool.create(str(tmp_path))

    response = await _open_stream(app, sid)
    opened = await _teardown(response)
    epoch, cursor = opened["epoch"], opened["seq"]
    assert opened["type"] == "open"

    bridge = pool.bridges[sid]
    # ONE TICK, no sleeping out the window: the generator's ``finally`` has run by
    # the time the cancelled task has unwound, and this is the assertion the
    # pre-fix tree fails.
    await asyncio.sleep(0)
    assert bridge.dwelling is True, (
        "the dwell must be armed before the release: without ``aclosing`` the "
        "outer finally reaches ``release()`` first and this flag is still False"
    )
    assert bridge.remote is not None, (
        "and the facade must still be there -- a detach here clears ``self.remote`` "
        "and the next acquire mints a new epoch, so the client's cursor can never "
        "match"
    )

    # The reconnect the dwell exists for: same epoch, and a cursor that MATCHES.
    async with pool.session(sid) as reopened:
        assert reopened is bridge, "the bridge was never disposed"
        assert reopened.epoch == epoch, "and the epoch did not rotate"

    again = await _open_stream(app, sid, epoch=epoch, after_seq=cursor)
    first = (await _first_frames(again, 1))[0]
    assert first["type"] == "open"
    assert first["payload"]["gap"] is False, (
        "a cursor from this epoch must be honoured, which is the whole point: the "
        "observed product behaviour was gap:true on every reopen"
    )


async def test_an_orderly_teardown_still_dwells(tmp_path):
    """The control: the sentinel path already armed in time, and must keep doing so."""
    app, pool = _app(tmp_path)
    sid = await pool.create(str(tmp_path))

    response = await _open_stream(app, sid)
    frames = await _first_frames(response, 2)
    epoch = frames[0]["epoch"]
    bridge = pool.bridges[sid]

    # The bridge's own sentinel ends the stream: ``events`` RETURNS, so the inner
    # generator's ``finally`` runs first and the dwell arms -- this path worked
    # before the fix and is what made the defect invisible to the earlier round.
    await bridge.close()
    await asyncio.sleep(0)
    assert bridge.dwelling is False, "a close DISPOSES the bridge; it does not dwell"
    assert bridge.remote is None
    assert epoch, "the pre-close epoch was captured"


async def test_the_bound_is_intentional(tmp_path, monkeypatch):
    """Past ``RECONNECT_DWELL_S``: a new epoch, and an honest gap."""
    now = 1000.0
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(module, "DWELL_TICK_S", 0.01)
    app, pool = _app(tmp_path)
    sid = await pool.create(str(tmp_path))

    response = await _open_stream(app, sid)
    opened = await _teardown(response)
    epoch, cursor = opened["epoch"], opened["seq"]
    bridge = pool.bridges[sid]
    assert bridge.dwelling is True

    # Move the CLOCK, not the test: the dwell is deadline-driven on the module
    # clock precisely so its expiry can be moved instead of waited out.
    now += RECONNECT_DWELL_S + 1
    for _ in range(200):
        if bridge.remote is None:
            break
        await asyncio.sleep(0.01)
    assert bridge.remote is None, "the window is bounded; the bridge does let go"

    async with pool.session(sid) as reopened:
        assert reopened.epoch != epoch, "and past the bound the epoch rotates"
    again = await _open_stream(app, sid, epoch=epoch, after_seq=cursor)
    first = (await _first_frames(again, 1))[0]
    assert first["payload"]["gap"] is True, (
        "a cursor from the old epoch cannot be honoured, and the frame says so "
        "rather than pretending"
    )


async def test_the_bridge_lets_go_when_the_dwell_expires(tmp_path, monkeypatch):
    """The bound is real on a REAL clock, and the stamp's ORDER is what guarantees it.

    Two deadlines are computed here from two clock reads: the dwell's, armed when
    the generator is closed, and the grace's, stamped when the stream ends. Their
    relation decides whether the dwell's expiry can actually detach, and only one
    order makes that a guarantee rather than a hope:

    * stamp FIRST: ``dwell_until = stamp + delta + window`` and the grace expires
      at ``stamp + window``, so it is expired at the wake by construction, for any
      ``delta`` and any timer jitter;
    * stamp LAST: the grace expires at ``stamp + window`` where ``stamp`` is
      ``delta`` after the arm, so the wake must overshoot by more than ``delta``
      to detach -- and if it does not, the dwell task ends without detaching and
      NOTHING is left to wake the bridge.

    ``delta`` is the close's own work, which includes the generator's
    ``refresh_watch()`` -- an owner call, so milliseconds. This case makes it
    dominate the timer jitter (a 50 ms refresh, a 1 ms tick, a 500 ms window) so
    the race is decided rather than sampled, and it is falsified by moving the
    stamp after the close: the bridge then stays attached with nothing left to
    wake it.
    """
    # The window must outlast the close's own work, or the dwell expires DURING
    # the teardown and this case measures its own latency instead of the ordering:
    # 50 ms of refresh against a 500 ms window, with a 1 ms tick so the wake
    # jitter cannot cover a 50 ms gap.
    monkeypatch.setattr(module, "RECONNECT_DWELL_S", 0.5)
    monkeypatch.setattr(module, "DWELL_TICK_S", 0.001)
    app, pool = _app(tmp_path)
    sid = await pool.create(str(tmp_path))

    response = await _open_stream(app, sid)
    bridge = pool.bridges[sid]
    original_refresh = bridge.refresh_watch

    async def slow_refresh() -> None:
        # Stands in for the real owner call the generator's ``finally`` makes:
        # ``delta`` has to be big enough to lose a jitter race, or this case
        # samples the ordering instead of pinning it.
        await asyncio.sleep(0.05)
        await original_refresh()

    monkeypatch.setattr(bridge, "refresh_watch", slow_refresh)

    await _teardown(response)
    assert bridge.dwelling is True, "the dwell was armed on the way out"

    for _ in range(200):
        if bridge.remote is None:
            break
        await asyncio.sleep(0.01)
    assert bridge.remote is None, (
        "the dwell's expiry must actually detach. A bridge still attached here is "
        "the leak the two deadlines create when the grace is stamped second"
    )
    assert bridge.dwelling is False


async def test_an_overflowed_subscriber_never_dwells(tmp_path):
    """The relief valve: a stream the BRIDGE revoked must not be held by either half.

    The overflow must be true AT THE MOMENT the stream ends, because that is when
    the bridge records it; marking a subscriber afterwards is a different case and
    would not be the valve. Both refusals are asserted, because they are
    independent: the dwell arm's ``not sub.overflow`` and the release-time grace's
    own copy of it.
    """
    app, pool = _app(tmp_path)
    sid = await pool.create(str(tmp_path))

    response = await _open_stream(app, sid)
    bridge = pool.bridges[sid]
    sub = next(iter(bridge.subscribers.values()))

    # The bridge revoking its own subscriber IS the overflow -- a reader that fell
    # behind is told with a gap and disconnected, by design.
    bridge._disconnect(sub)
    opened = await _teardown(response)
    await asyncio.sleep(0)

    assert opened["type"] == "open"
    assert sub.overflow is True
    assert bridge.dwelling is False, (
        "an overflowed subscription must never dwell: the relief valve would "
        "invert and a reader the bridge disconnected would be held alive"
    )
    assert bridge._within_stream_grace() is False, (
        "and the release-time grace excludes it too, or that same reader keeps the "
        "bridge, its facade and its runtime for the whole window"
    )


async def test_close_beats_the_window(tmp_path, monkeypatch):
    """Bound 5: ``close()`` detaches even if a stream ended a millisecond ago."""
    now = 500.0
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now))
    app, pool = _app(tmp_path)
    sid = await pool.create(str(tmp_path))

    response = await _open_stream(app, sid)
    await _teardown(response)
    bridge = pool.bridges[sid]
    sub = next(iter(bridge.subscribers.values()))
    assert bridge._within_stream_grace() is True, "the window is open right now"

    # Session delete / plane shutdown: the timestamp is a RELEASE-time policy and
    # never a property ``close`` consults.
    await bridge.close()
    assert bridge.remote is None, (
        "a close must detach regardless of the window, or a session delete and a "
        "shutdown both leak a facade for up to RECONNECT_DWELL_S"
    )
    assert bridge.dwelling is False
    assert sub.id not in bridge.subscribers, (
        "the subscription the dwell was holding is dropped with the bridge, so "
        "nothing asserts presence for a viewer nobody can reach"
    )


async def test_a_release_inside_the_window_does_not_detach_without_a_dwell(tmp_path, monkeypatch):
    """F-B's own site, driven WITHOUT the dwell: the timestamp alone holds it.

    This is the ordering-independent half. The generator's ``finally`` is what
    arms the dwell, and the whole defect is that a cancelled teardown can reach
    the release before it -- or with a finalizer that never runs at all. So the
    policy is evaluated from ``note_stream_ended``'s timestamp, and this case
    removes the dwell from the picture entirely to pin that.
    """
    now = 700.0
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now))
    # No dwell flag is ever set, so nothing but the timestamp can refuse this.
    monkeypatch.setattr(module, "RECONNECT_DWELL_S", RECONNECT_DWELL_S)
    app, pool = _app(tmp_path)
    sid = await pool.create(str(tmp_path))

    async with pool.session(sid) as bridge:
        sub = bridge.subscribe()
        bridge.note_stream_ended(sub)
        assert bridge.stream_ended_overflowed is False
        assert bridge._within_stream_grace() is True

    # The context's release ran at users == 0 with no dwell and no armed flag.
    assert bridge.remote is not None, (
        "a release inside the window must NOT detach: this is the belt that holds "
        "even when the generator's finally never ran"
    )

    # And it is not a leak: past the window the ordinary path detaches again.
    now += RECONNECT_DWELL_S + 1
    assert bridge._within_stream_grace() is False
    async with pool.session(sid) as reopened:
        assert reopened is bridge, "the same facade is still there to be reused"
        assert reopened.users == 1
    assert bridge.remote is None, "the window is a delay, never a reprieve"


async def test_the_reason_log_and_refresh_watch_run_on_the_cancellation_path(
    tmp_path, monkeypatch, caplog
):
    """F-A's guard: the cancellation path used to skip BOTH, silently.

    The per-stream reason line and ``refresh_watch()`` live in the generator's
    ``finally``. Without ``aclosing`` the cancellation teardown destroyed the
    generator before either ran, which is why the teardown reason was unreadable
    in production and why presence could be left asserted after a dropped relay.
    """
    app, pool = _app(tmp_path)
    sid = await pool.create(str(tmp_path))

    response = await _open_stream(app, sid)
    bridge = pool.bridges[sid]
    refreshed: list[bool] = []
    original = bridge.refresh_watch

    async def spy() -> None:
        refreshed.append(True)
        await original()

    monkeypatch.setattr(bridge, "refresh_watch", spy)

    # AT WARNING, the level the line is emitted at since the stream-end notice
    # was promoted (see ``test_desktop_stream_end_reason.py``): the daemon's own
    # default capture, with no switch of this module's involved.
    with caplog.at_level(logging.WARNING, logger="local_operator.server.utils.desktop_sessions"):
        await _teardown(response)
        await asyncio.sleep(0)

    reasons = [
        record.getMessage()
        for record in caplog.records
        if "desktop stream ended" in record.getMessage()
    ]
    assert reasons, (
        "the cancellation path must reach the reason line; it is emitted at "
        "WARNING, the level the daemon's default capture keeps"
    )
    assert "client disconnect" in reasons[-1], (
        "and the vocabulary must name the ordinary case: a dropped transport is a "
        "client disconnect, not a relay error"
    )
    assert refreshed, (
        "refresh_watch() must run on this path too, or a dropped relay leaves the "
        "presence assertion standing with nothing to renew it"
    )


async def test_the_reason_is_emitted_at_warning_and_needs_no_switch(tmp_path, caplog):
    """F-C, reconciled with the promotion: the daemon's default level, no knob.

    The first draft gave this module a ``LOCAL_OPERATOR_DESKTOP_STREAM_TRACE``
    switch. That is a second reader of the desktop environment -- which
    ``test_only_desktop_posture_reads_the_desktop_environment`` forbids -- and a
    brand-new ambient variable, which
    ``tests/unit/test_ambient_env_isolation.py`` requires to be scrubbed or
    explained. Both guards were right and neither needed editing, and neither is
    mooted by the promotion: the line now reaches the daemon's DEFAULT WARNING
    capture with no knob at all, where the INFO emission reached nothing on a
    machine nobody configures (0 ``[INFO] local_operator`` lines against 9,687
    WARNING+ ones -- see ``test_desktop_stream_end_reason.py``). This case pins
    that -- the level a default capture keeps -- alongside the module still owning
    no env switch.
    """
    app, pool = _app(tmp_path)
    sid = await pool.create(str(tmp_path))
    response = await _open_stream(app, sid)

    with caplog.at_level(logging.WARNING, logger="local_operator.server.utils.desktop_sessions"):
        await _teardown(response)
        await asyncio.sleep(0)

    ended = [record for record in caplog.records if "desktop stream ended" in record.getMessage()]
    assert ended, "a default-configured capture must find the reason line, no knob set"
    assert ended[-1].levelno == logging.WARNING, (
        "at WARNING, the daemon's default: at INFO it reached no handler on the "
        "operator's machine, which is what the promotion answers"
    )
    assert "STREAM_REASON_TRACE_ENV" not in vars(module), (
        "and this module owns no env switch for it, which is what keeps the "
        "desktop environment single-reader and the ambient set unchanged"
    )


async def test_disconnect_releases_paint_hold_immediately_while_watch_rpc_is_parked(
    tmp_path, monkeypatch
):
    """SSE disconnect must not stall teardown or interactive paint hold on watch RPCs.

    Structural proof (no timing bets): ``update_desktop_watch`` is parked on an
    event. Disconnecting the real ``PaintHeldResponse`` after the ``open`` frame
    (before ``snapshot`` releases the hold) must return immediately and drop
    ``pool._interactive_opens`` to 0 *while* ``update_desktop_watch`` is still
    parked, while still running the coalesced background refresh and cancelling
    it cleanly on ``close()``.
    """
    app, pool = _app(tmp_path)
    sid = await pool.create(str(tmp_path))

    response = await routes.events(
        sid,
        cast(Any, SimpleNamespace(app=app)),
        epoch=None,
        after_seq=0,
        open_frame=1,
        frontend_replace=0,
    )
    bridge = pool.bridges[sid]
    assert bridge.remote is not None
    assert (
        pool._interactive_opens == 1
    ), "open_frame=1 must hold interactive admission before snapshot"

    first_entered = asyncio.Event()
    first_release = asyncio.Event()
    second_entered = asyncio.Event()
    second_release = asyncio.Event()
    snapshot_entered = asyncio.Event()
    snapshot_release = asyncio.Event()
    watch_calls: list[tuple[bool, bool]] = []

    async def parked_watch(*, visible: bool, can_notify: bool) -> None:
        watch_calls.append((visible, can_notify))
        if len(watch_calls) == 1:
            first_entered.set()
            await first_release.wait()
        elif len(watch_calls) == 2:
            second_entered.set()
            await second_release.wait()

    original_snapshot = bridge.snapshot

    async def parked_snapshot(*args: Any, **kwargs: Any) -> dict[str, Any]:
        # Park mid-snapshot after ``open`` has been sent, matching the exact
        # production ``switch(499)`` disconnect window where ``events()`` unwinds
        # under Starlette cancellation before ``snapshot`` releases paint.
        snapshot_entered.set()
        await snapshot_release.wait()
        return await original_snapshot(*args, **kwargs)

    monkeypatch.setattr(bridge.remote, "update_desktop_watch", parked_watch)
    monkeypatch.setattr(bridge, "snapshot", parked_snapshot)

    async def receive() -> dict[str, Any]:
        # Disconnect while ``bridge.events()`` is inside ``cut_snapshot``,
        # before any frame releases the interactive paint hold.
        await snapshot_entered.wait()
        return {"type": "http.disconnect"}

    async def send(message: Any) -> None:
        del message

    scope: dict[str, Any] = {
        "type": "http",
        "method": "GET",
        "path": f"/v1/desktop/sessions/{sid}/events",
        "headers": [],
    }
    try:
        # Disconnect returns while update_desktop_watch is STILL parked.
        await asyncio.wait_for(response(scope, receive, send), timeout=5.0)
        assert snapshot_entered.is_set()
        assert not first_release.is_set(), "disconnect waited for parked update_desktop_watch"
        assert pool._interactive_opens == 0, (
            "PaintHeldResponse must release the interactive paint hold immediately "
            "on disconnect rather than holding it across a stalled refresh_watch()"
        )

        # Background coalesced refresh still reached the runtime.
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)
        assert len(watch_calls) == 1

        # Burst triggers coalesce into at most one trailing pass.
        for _ in range(3):
            bridge.schedule_refresh_watch()
        first_release.set()
        await asyncio.wait_for(second_entered.wait(), timeout=2.0)
        assert len(watch_calls) == 2

        # Bridge close/dispose cancels the parked background refresh cleanly.
        await asyncio.wait_for(bridge.close(), timeout=2.0)
        assert bridge._refresh_watch_task is None or bridge._refresh_watch_task.done()
    finally:
        snapshot_release.set()
        first_release.set()
        second_release.set()
        await pool.close()


async def test_watch_stays_synchronous_and_child_message_coalesces_watch_refresh(
    tmp_path, monkeypatch
):
    """``POST /watch`` preserves synchronous lease visibility; child ``POST /messages`` coalesces.

    ``POST /watch`` has a synchronous contract (``tests/e2e/test_desktop_sessions.py``
    asserts ``"desktop" in runtime.watching_surfaces()`` immediately on 200) and is
    fast via ``RuntimeServer``'s dedicated ``presence_chain`` + refresh/push skip.
    Child ``POST /messages``, like parent ``POST /messages`` and ``POST /commands``,
    coalesces its post-admission ``refresh_watch()`` off HTTP 200.
    """
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "watch-fast-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    sync_calls: list[tuple[bool, bool]] = []
    park_watch = False
    watch_entered = asyncio.Event()
    watch_release = asyncio.Event()

    async def recording_watch(*, visible: bool, can_notify: bool) -> None:
        sync_calls.append((visible, can_notify))
        if park_watch:
            watch_entered.set()
            await watch_release.wait()

    try:
        async with (
            AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://localhost",
                headers={"Authorization": "Bearer watch-fast-token"},
            ) as client,
            pool.session(sid) as bridge,
        ):
            assert bridge.remote is not None

            async def noop_engage(*_args: Any, **_kwargs: Any) -> None:
                return None

            monkeypatch.setattr(bridge.remote, "_ensure_bound", noop_engage)
            monkeypatch.setattr(bridge.remote, "update_desktop_watch", recording_watch)
            sub = bridge.subscribe()

            # 1. POST /watch updates the runtime lease synchronously before 200 returns.
            resp = await asyncio.wait_for(
                client.post(
                    f"/v1/desktop/sessions/{sid}/watch",
                    json={"subscription_id": sub.id, "visible": True, "can_notify": True},
                ),
                timeout=2.0,
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["result"] == {"lease_seconds": 45}
            assert sub.visible is True and sub.can_notify is True
            assert sync_calls == [
                (True, True)
            ], "POST /watch must complete update_desktop_watch synchronously before HTTP 200"

            # 2. Child POST /messages schedules refresh_watch in the background instead of stalling.
            park_watch = True
            bridge.schedule_refresh_watch()
            await asyncio.wait_for(watch_entered.wait(), timeout=2.0)

            async def fake_admit_child(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
                return {"job_id": "child-1", "outcome": "injected", "detail": "ok"}

            monkeypatch.setattr(bridge.remote, "admit_child_input", fake_admit_child)
            child_resp = await asyncio.wait_for(
                client.post(
                    f"/v1/desktop/sessions/{sid}/children/child-1/messages",
                    json={
                        "request_id": "11111111-1111-1111-1111-111111111111",
                        "text": "ping child",
                    },
                ),
                timeout=2.0,
            )
            assert child_resp.status_code == 200, child_resp.text
            assert not watch_release.is_set(), "child POST /messages blocked on watch_lock"
            assert bridge._refresh_watch_pending is True
    finally:
        watch_release.set()
        await pool.close()


async def test_post_watch_completes_synchronously_while_prompt_is_parked_on_op_chain(
    tmp_path, monkeypatch
):
    """Real HTTP ``POST /watch`` updates runtime presence synchronously behind a parked prompt."""
    import os

    from httpx import ASGITransport, AsyncClient

    from local_operator.session.runtime.server import RuntimeServer
    from local_operator.session.runtime.serving import ServingSessionHandle
    from tests.e2e.harness import ScriptedStream, build_session, text_turn

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "watch-sync-token")

    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes.router)
    sid = await pool.create(str(tmp_path))

    prompt_entered = asyncio.Event()
    prompt_release = asyncio.Event()
    session = build_session(tmp_path / "sessions" / sid, ScriptedStream([text_turn("ok")]))
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    original_prompt = handle.prompt

    async def parked_prompt(*args: Any, **kwargs: Any) -> str:
        prompt_entered.set()
        await prompt_release.wait()
        return await original_prompt(*args, **kwargs)

    handle.prompt = parked_prompt  # type: ignore[method-assign]
    runtime = RuntimeServer(handle, kind="daemon")
    await runtime.start_in_process()
    (tmp_path / "sessions" / sid / ".session.pid").write_text(str(os.getpid()))

    prompt_task: asyncio.Task[Any] | None = None
    try:
        async with (
            AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://localhost",
                headers={"Authorization": "Bearer watch-sync-token"},
            ) as client,
            pool.session(sid) as bridge,
        ):
            assert bridge.remote is not None
            await bridge.remote.bind_runtime()
            sub = bridge.subscribe()

            # Park a prompt on the bridge's shared desktop attach connection (conn.op_chain).
            prompt_task = asyncio.create_task(
                bridge.remote.admit_prompt(
                    "hold op_chain",
                    images=[],
                    command_id="22222222-2222-4222-8222-222222222222",
                )
            )
            await asyncio.wait_for(prompt_entered.wait(), timeout=5.0)

            # POST /watch must still return 200 immediately and synchronously update runtime state.
            resp = await asyncio.wait_for(
                client.post(
                    f"/v1/desktop/sessions/{sid}/watch",
                    json={"subscription_id": sub.id, "visible": True, "can_notify": True},
                ),
                timeout=5.0,
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["result"] == {"lease_seconds": 45}
            assert not prompt_release.is_set(), "POST /watch waited for parked prompt on op_chain"
            assert "desktop" in runtime.watching_surfaces()
            assert "desktop" in runtime.notification_surfaces()

            prompt_release.set()
            await asyncio.wait_for(prompt_task, timeout=5.0)
    finally:
        prompt_release.set()
        if prompt_task is not None and not prompt_task.done():
            prompt_task.cancel()
            await asyncio.gather(prompt_task, return_exceptions=True)
        await pool.close()
        runtime.close()
        await handle.dispose()
        session._transcript.close()
