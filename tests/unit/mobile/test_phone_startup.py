"""A real child runtime, lease and control socket behind the phone's start API.

Only session construction is replaced: the fixture has no provider, tools or
credentials. Its residency predicate and reaper are the actual product code.
Assertions inspect that predicate and await process termination/publication;
no sleep followed by a timing assertion stands in for readiness.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import subprocess
import sys
import time
import uuid

import httpx
import pytest
from starlette.requests import Request

from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
from local_operator.mobile.daemon import MobileDaemon, build_app

CHILD = """
import asyncio, contextlib, json, os, signal
from local_operator.paths import config_dir
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.process import _reaper, _should_exit
from local_operator.session_lease import acquire_session_lease
from local_operator.session.transcript import Transcript
from tests.unit.mobile.test_daemon import FakeHandle

async def main():
    handle = FakeHandle()
    handle._projection.session_id = os.environ['LOP_MOBILE_CHILD_RESUME']
    handle._projection.cwd = os.environ['LOP_MOBILE_CHILD_CWD']
    handle._projection.model_label = os.environ.get('LOP_MOBILE_CHILD_MODEL', 'fixture/model')
    handle.is_busy = lambda: False
    async def dispose(): pass
    handle.dispose = dispose
    runtime = RuntimeServer(handle, kind='daemon')
    async def prompt(*args, **kwargs):
        transcript = Transcript(config_dir() / 'sessions' / handle._projection.session_id)
        await transcript.append_custom('fixture_prompt', {})
        return json.dumps({'idle_exit_eligible': _should_exit(handle, runtime),
            'viewers': runtime.attach_clients(),
            'all_remote': all(c.locality == 'remote' for c in runtime._clients.values()),
            'cwd': handle._projection.cwd, 'model': handle._projection.model_label})
    handle.prompt = prompt
    lease = acquire_session_lease(config_dir() / 'sessions' / handle._projection.session_id)
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    await runtime.start_in_process()
    reaper = asyncio.create_task(_reaper(handle, runtime, stop))
    try:
        await stop.wait()
    finally:
        reaper.cancel()
        with contextlib.suppress(asyncio.CancelledError): await reaper
        await runtime.aclose()
        lease.release()
asyncio.run(main())
"""


def _write_child_config() -> None:
    """Turn the residency window OFF for the child, in the CHILD's own config root.

    Written into the config dir the child will derive for itself (the suite's
    autouse isolation gives every test a fresh HOME, and the child resolves its
    root from the same environment) rather than exported as a process-wide
    override, so the setting travels with the isolation the suite already
    applies to child processes rather than becoming an exception to it.
    """
    from local_operator.paths import config_dir

    root = config_dir()
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yml").write_text(
        "values:\n  runtime:\n    keep_alive_seconds: 0\n", encoding="utf-8"
    )


@pytest.fixture
def fixture_children(monkeypatch):
    """Keep the real spawn API/env but run an inert session in each child.

    THE CHILD RUNS WITH THE KEEP-ALIVE WINDOW OFF, and that is a scoped choice
    rather than a weakened gate. These cells pin the DAEMON's release contract —
    "the relay may only ask the runtime to decide and must never send a process
    kill" — and several of them end by waiting for the child to exit after its
    last viewer leaves, as a hang guard inside a 15-20 s ``asyncio.timeout``. A
    phone attach counts as a VIEWER (``RuntimeServer._visible_attach_surfaces``),
    so with the shipped ``runtime.keep_alive_seconds`` (300 s) the child is
    deliberately kept resident past that guard: the cells would then be asserting
    the residency policy instead of the contract they are about, and their own
    intent is unchanged either way. The window itself is pinned where it lives —
    ``tests/unit/session/runtime/test_runtime_keep_alive.py`` (the 300 s grace,
    the machine-wide LRU cap, the stamp on detach) — so this fixture turns off a
    policy that is asserted elsewhere; it does not stop it being asserted.
    """
    # These child-lifecycle tests exercise immediate readiness release. The
    # production reconnect grace is pinned independently in test_stream_reliability.
    monkeypatch.setattr("local_operator.mobile.daemon.PHONE_VIEW_GRACE_S", 0)
    _write_child_config()
    from local_operator import macos_disclaim
    from local_operator.mobile import daemon as daemon_mod

    actual_spawn = macos_disclaim.spawn_disclaimed
    children = []

    def spawn(argv, **kwargs):
        # The PHONE-started runtime is named on both axes whenever a branded
        # image was planted, exactly as the viewer's spawn is (see
        # local_operator.procname), and is the bare interpreter with NO label
        # where one could not be — a labelled `argv[0]` there is what empties the
        # child's `sys.executable` on Linux, which is a worse outcome than an
        # unnamed row. It used to be the one session start with no branding at
        # all, so a session begun from the phone was a bare `python3.x` row for
        # the whole of its life. `-P` is part of the contract, not decoration:
        # without it the child imports whatever checkout happens to be the cwd
        # instead of the installed distribution (see local_operator.interpreter).
        if kwargs["executable"]:
            # A label with no `executable=` would be a PATH the kernel was asked
            # to execute, so the image always travels with the label.
            assert argv[0].startswith("Local Operator [session] id="), argv
        else:
            assert argv[0] == sys.executable, argv
        assert list(argv[1:]) == [
            "-P",
            "-m",
            "local_operator.session.runtime.process",
        ]
        # Detachment is now the disclaimed helper's job (own session AND out of
        # the spawner's macOS responsibility scope; Popen + detached_popen_kwargs
        # on its fallback), so the call must not smuggle a second detach spelling.
        assert "start_new_session" not in kwargs
        assert "creationflags" not in kwargs
        # Detached stdio: a pipe back to the daemon would die with the daemon.
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert kwargs["stdout"] is subprocess.DEVNULL
        assert kwargs["stderr"] is subprocess.DEVNULL
        assert "LOP_RUNTIME_DEFER_MATERIALISE" not in kwargs["env"]
        # The REAL helper spawns the inert fixture, so these cells run the
        # product's actual detach + disclaim path, not a stand-in.
        child = actual_spawn([sys.executable, "-c", CHILD], **{**kwargs, "executable": None})
        children.append(child)
        return child

    # Patched where the daemon imports it: that binding is the one spawn seam.
    monkeypatch.setattr(daemon_mod, "spawn_disclaimed", spawn)
    return children


async def wait_child(child, timeout: float = 10) -> int:
    """Await a spawned child's exit WITHOUT blocking the loop.

    The child is a ``Popen``/``DisclaimedProcess`` (synchronous ``wait``), not an
    asyncio ``Process``. Both serialise concurrent waiters on a lock, so this
    waiter and the daemon's own reaper thread each read the true status.
    """
    return await asyncio.to_thread(child.wait, timeout)


async def stop_fixture(daemon, children):
    await daemon.close_phone_views()
    for child in children:
        if child.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                child.terminate()
        await wait_child(child)
    for task in daemon._dial_tasks.values():
        task.cancel()
    await asyncio.gather(*daemon._dial_tasks.values(), return_exceptions=True)


async def session_stream_response(app, session_id):
    path = f"/api/sessions/{session_id}/events"
    endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/sessions/{session_id:str}/events"
    )
    response = await endpoint(
        Request(
            {
                "type": "http",
                "method": "GET",
                "path": path,
                "path_params": {"session_id": session_id},
                "query_string": b"",
                "headers": [
                    (b"host", b"fixture"),
                    (b"cookie", f"{COOKIE_NAME}={sign_cookie('pw')}".encode()),
                ],
                "scheme": "http",
                "server": ("fixture", 80),
            }
        )
    )
    return response


async def open_session_stream(app, session_id):
    response = await session_stream_response(app, session_id)
    frame = await anext(response.body_iterator)
    data_line = next(line for line in frame.splitlines() if line.startswith("data:"))
    assert json.loads(data_line[5:].strip())["session_id"] == session_id
    return response.body_iterator


@pytest.mark.asyncio
async def test_start_is_ready_by_durable_id_and_phone_viewers_hold_actual_child(
    tmp_path, monkeypatch, fixture_children
):
    monkeypatch.setenv("LOP_RUNTIME_DEFER_MATERIALISE", "1")
    daemon = MobileDaemon(password="pw")
    app = build_app(daemon)
    try:
        async with (
            asyncio.timeout(20),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://fixture",
                cookies={COOKIE_NAME: sign_cookie("pw")},
            ) as client,
        ):
            response = await client.post(
                "/api/sessions/start",
                json={
                    "cwd": str(tmp_path),
                    "provider": "radient",
                    "model_id": "fixture/chosen",
                },
            )
            assert response.status_code == 200, response.text
            receipt = response.json()
            session_id = receipt["session_id"]
            assert re.fullmatch(r"[0-9a-f]{12}", session_id)
            assert receipt["pid"] == fixture_children[0].pid
            assert daemon.table.entries[receipt["pid"]].ready.is_set()
            assert daemon.session_projections[session_id].model_label == "fixture/chosen"
            assert session_id in daemon._phone_handoffs

            first = await open_session_stream(app, session_id)
            second = await open_session_stream(app, session_id)
            assert session_id not in daemon._phone_handoffs
            await first.aclose()
            assert daemon._phone_attaches[session_id].connected
            # Inspect the ACTUAL child reaper's predicate after the response
            # and one viewer disconnect. False holds for any idle dwell,
            # including a phone taking longer than the 3 s drain to type.
            command = await client.post(
                f"/api/sessions/{session_id}/command",
                json={
                    "op": "prompt",
                    "text": "inspect residency",
                    "images": [],
                    "command_id": str(uuid.uuid4()),
                },
            )
            assert command.status_code == 200, command.text
            assert json.loads(command.json()["detail"]) == {
                "idle_exit_eligible": False,
                "viewers": 1,
                "all_remote": True,
                "cwd": str(tmp_path),
                "model": "fixture/chosen",
            }
            # Reopening a still-live conversation returns its verified owner,
            # with no second child and no process-ID route substitution.
            resumed = await client.post("/api/sessions/resume", json={"session_id": session_id})
            assert resumed.status_code == 200, resumed.text
            assert resumed.json() == receipt
            assert len(fixture_children) == 1
            await second.aclose()
            assert session_id not in daemon._phone_attaches
            # The real reaper publishes termination after the LAST viewer.
            # This wait is a hang guard, not an elapsed-time assertion.
            assert await wait_child(fixture_children[0]) == 0
    finally:
        await stop_fixture(daemon, fixture_children)


@pytest.mark.asyncio
async def test_a_daemon_that_inherited_a_warm_claim_does_not_pass_it_on(
    tmp_path, monkeypatch, fixture_children
):
    """The DAEMON's spawn scrubs the claim too (review round 1, M1).

    ``launch._spawn_runtime`` scrubs the claim from every non-warm spawn, and on
    its own that is not enough: the variable sits in a WARM child's environment,
    so every process descended from one inherits it — including this daemon when
    it was started from inside a session, which the updater documents as a
    supported way to run it. The daemon builds its session child's environment by
    hand (``dict(os.environ)`` plus the Start request's overrides) and already
    pops the sibling ``LOP_RUNTIME_DEFER_MATERIALISE`` for exactly this reason. A
    phone Start is a deliberate request for a runtime with real work to do, so
    without the same pop every session the daemon starts records an engage nobody
    made: the keep-alive window (``process._drain_window_s``) bought by a fact
    that is not true of it.

    The claim is set in the DAEMON's own environment and the child is inspected
    at the spawn boundary, so this asserts the environment the child is actually
    exec'd with rather than a helper's return value. The fixture's inert child
    still runs the product's registrant and reaper, and its own assertions on the
    argv contract run first.

    THE DESKTOP BEARER rides the same test (#3002 review r2, R2-1): this was the one
    runtime spawn that did not scrub it, so a mobile daemon inheriting it put it into
    the session runtime's exec-time environment, readable by ``ps -E``.
    """
    from local_operator.agent_shell import DAEMON_BEARER_ENVS
    from local_operator.mobile import daemon as daemon_mod
    from local_operator.session.runtime.types import ENGAGED_ENV

    inner = daemon_mod.spawn_disclaimed
    envs: list[dict[str, str]] = []

    def recording(argv, **kwargs):
        envs.append(dict(kwargs["env"]))
        return inner(argv, **kwargs)

    monkeypatch.setattr(daemon_mod, "spawn_disclaimed", recording)
    monkeypatch.setenv(ENGAGED_ENV, "1")
    for name in DAEMON_BEARER_ENVS:
        monkeypatch.setenv(name, "synthetic-bearer-r2-1")

    daemon = MobileDaemon(password="pw")
    app = build_app(daemon)
    try:
        async with (
            asyncio.timeout(20),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://fixture",
                cookies={COOKIE_NAME: sign_cookie("pw")},
            ) as client,
        ):
            response = await client.post(
                "/api/sessions/start",
                json={
                    "cwd": str(tmp_path),
                    "provider": "radient",
                    "model_id": "fixture/chosen",
                },
            )
            assert response.status_code == 200, response.text
            assert envs, "the daemon did not spawn a session child"
            child_env = envs[-1]
            assert child_env["LOP_MOBILE_CHILD_RESUME"] == response.json()["session_id"]
            assert ENGAGED_ENV not in child_env, "a phone-start child inherited a warm claim"
            leaked = [name for name in DAEMON_BEARER_ENVS if name in child_env]
            assert not leaked, f"a phone-start child inherited the desktop bearer: {leaked}"
    finally:
        await stop_fixture(daemon, fixture_children)


@pytest.mark.asyncio
async def test_abandoned_browser_handoff_releases_child(tmp_path, fixture_children):
    daemon = MobileDaemon(password="pw")
    try:
        async with asyncio.timeout(15):
            pid = await daemon.spawn_session(str(tmp_path), resume="handoff12345")
            assert pid == fixture_children[0].pid
            timer = daemon._phone_handoffs["handoff12345"]
            # Invoke the scheduled lease expiry itself, no 60-second sleep.
            timer._callback(*timer._args)
            assert timer.cancelled()
            assert "handoff12345" not in daemon._phone_attaches
            assert await wait_child(fixture_children[0]) == 0
    finally:
        await stop_fixture(daemon, fixture_children)


@pytest.mark.asyncio
async def test_dead_bootstrap_does_not_acknowledge_a_phone_start(tmp_path, monkeypatch):
    from local_operator import macos_disclaim
    from local_operator.session.runtime.launch import RuntimeStartupError

    monkeypatch.setattr(macos_disclaim, "bootstrap_port_dead", lambda: True)
    daemon = MobileDaemon(password="pw")
    spawned = []
    try:
        with pytest.raises(RuntimeStartupError, match="macos_bootstrap_dead"):
            await daemon.spawn_session(
                str(tmp_path), resume="failed123456", on_spawned=spawned.append
            )
        assert not spawned and not daemon._phone_attaches and not daemon._phone_handoffs
    finally:
        await stop_fixture(daemon, [])


@pytest.mark.asyncio
async def test_child_exit_before_registration_is_not_acknowledged(tmp_path, monkeypatch):
    from local_operator import macos_disclaim
    from local_operator.mobile import daemon as daemon_mod

    actual_spawn = macos_disclaim.spawn_disclaimed
    children = []

    def fail(argv, **kwargs):
        child = actual_spawn(
            [sys.executable, "-c", "raise SystemExit(2)"], **{**kwargs, "executable": None}
        )
        children.append(child)
        return child

    monkeypatch.setattr(daemon_mod, "spawn_disclaimed", fail)
    daemon = MobileDaemon(password="pw")
    try:
        async with asyncio.timeout(10):
            with pytest.raises(RuntimeError, match="exited before becoming ready"):
                await daemon.spawn_session(str(tmp_path), resume="failed123456")
        assert children[0].returncode == 2
        assert not daemon._phone_attaches
        assert not daemon._phone_handoffs
    finally:
        await stop_fixture(daemon, children)


@pytest.mark.asyncio
async def test_a_start_that_times_out_still_reaps_its_child(tmp_path, monkeypatch):
    """A wedged constructor costs the phone its Start, never a zombie.

    The spawn returns a synchronous ``Popen``/``DisclaimedProcess``, and nothing
    else owns the exit of a detached child: the daemon's exit watcher is the
    reaper. The child here never publishes a record, so the start times out and
    the relay -- by contract -- does not signal it (an unverifiable owner is left
    to its own residency predicate). When it then exits on its own, the daemon
    must still have reaped it. The test never calls ``wait``/``poll`` itself:
    ``returncode`` only becomes non-None when the PRODUCT's waiter collected it.
    """
    from local_operator import macos_disclaim
    from local_operator.mobile import daemon as daemon_mod

    actual_spawn = macos_disclaim.spawn_disclaimed
    children = []
    release = tmp_path / "release"

    def wedged(argv, **kwargs):
        script = (
            "import os, time\n" f"while not os.path.exists({str(release)!r}): time.sleep(0.02)\n"
        )
        child = actual_spawn([sys.executable, "-c", script], **{**kwargs, "executable": None})
        children.append(child)
        return child

    monkeypatch.setattr(daemon_mod, "spawn_disclaimed", wedged)
    monkeypatch.setattr(daemon_mod, "SESSION_START_TIMEOUT_S", 0.5)
    daemon = MobileDaemon(password="pw")
    try:
        async with asyncio.timeout(10):
            with pytest.raises(TimeoutError):
                await daemon.spawn_session(str(tmp_path), resume="wedged123456")
        assert not daemon._phone_attaches
        assert not daemon._phone_handoffs
        child = children[0]
        assert child.returncode is None, "the relay signalled an unverified constructor"
        release.write_text("go", encoding="utf-8")
        deadline = time.monotonic() + 10
        while child.returncode is None:
            assert time.monotonic() < deadline, "nobody reaped the exited child"
            await asyncio.sleep(0.02)
        assert child.returncode == 0
        # Reaped, not a zombie: the kernel holds no status for it any more.
        with pytest.raises(ChildProcessError):
            os.waitpid(child.pid, os.WNOHANG)
    finally:
        release.write_text("go", encoding="utf-8")
        await stop_fixture(daemon, children)


@pytest.mark.skipif(sys.platform != "darwin", reason="responsibility disclaim is macOS-only")
@pytest.mark.asyncio
async def test_a_phone_started_runtime_is_disclaimed_and_leads_its_own_session(
    tmp_path, fixture_children
):
    """The phone's runtime is out of the spawner's responsibility scope.

    2026-10-09: an Activity Monitor force-quit SIGTERMed nine runtimes within
    17 ms because they still sat inside the app's macOS responsibility scope.
    Every other runtime spawn already went through ``spawn_disclaimed``; this
    pins that the phone-started one does too, by the REAL helper's return type
    (a ``DisclaimedProcess`` only exists on the posix_spawn+disclaim path) and
    by the kernel's own session fact.
    """
    from local_operator.macos_disclaim import DisclaimedProcess, _fallback_reason

    if _fallback_reason() is not None:
        pytest.skip("responsibility disclaim unavailable on this host")
    daemon = MobileDaemon(password="pw")
    try:
        async with asyncio.timeout(15):
            pid = await daemon.spawn_session(str(tmp_path), resume="disclaim1234")
            child = fixture_children[0]
            assert pid == child.pid
            assert isinstance(child, DisclaimedProcess)
            assert os.getsid(pid) == pid
    finally:
        await stop_fixture(daemon, fixture_children)


@pytest.mark.asyncio
async def test_concurrent_resume_and_cancelled_http_share_one_bounded_handoff(
    tmp_path, fixture_children
):
    daemon = MobileDaemon(password="pw")
    first = asyncio.create_task(daemon.spawn_session(str(tmp_path), resume="shared123456"))
    second = asyncio.create_task(daemon.spawn_session(str(tmp_path), resume="shared123456"))
    try:
        async with asyncio.timeout(15):
            # Let both callers enter spawn_session, with no elapsed-time bet.
            await asyncio.sleep(0)
            owned = daemon._session_starts["shared123456"]
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            pid = await second
            assert await owned == pid
            assert len(fixture_children) == 1
            assert daemon._phone_attaches["shared123456"].connected
            assert "shared123456" in daemon._phone_handoffs
    finally:
        first.cancel()
        second.cancel()
        await asyncio.gather(first, second, return_exceptions=True)
        await stop_fixture(daemon, fixture_children)


@pytest.mark.asyncio
async def test_different_owner_is_never_acknowledged_as_spawned_pid(
    tmp_path, monkeypatch, fixture_children
):
    from local_operator.mobile import attach_client
    from local_operator.mobile.types import SessionRecord

    queries = 0

    def swapped_owner(_config, session_id, **_probe):
        nonlocal queries
        queries += 1
        # No owner before spawn; another owner wins its lease before our
        # candidate publishes. The response may not mix these two identities.
        if queries == 1:
            return None, None
        return (
            SessionRecord(
                pid=1,
                session_id=session_id,
                kind="daemon",
                control_port=1,
                control_key="unused",
                conversation_name="",
                cwd="",
                model_label="",
            ),
            1,
        )

    monkeypatch.setattr(attach_client, "find_runtime_record", swapped_owner)
    daemon = MobileDaemon(password="pw")
    try:
        async with asyncio.timeout(10):
            with pytest.raises(RuntimeError, match="another runtime acquired"):
                await daemon.spawn_session(str(tmp_path), resume="swapped12345")
        assert not daemon._phone_attaches
        assert not daemon._phone_handoffs
    finally:
        await stop_fixture(daemon, fixture_children)


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_message", ["http.response.start", "http.response.body"])
async def test_sse_send_failure_cannot_retain_a_phantom_viewer(
    tmp_path, fixture_children, failed_message
):
    daemon = MobileDaemon(password="pw")
    app = build_app(daemon)
    try:
        async with asyncio.timeout(15):
            await daemon.spawn_session(str(tmp_path), resume="sendfail1234")
            response = await session_stream_response(app, "sendfail1234")

            async def send(message):
                if message["type"] == failed_message:
                    raise OSError("fixture disconnected")

            with pytest.raises(OSError, match="fixture disconnected"):
                await response.stream_response(send)
            assert not daemon.table.session_subscribers.get("sendfail1234")
            if failed_message == "http.response.start":
                # Headers failed: viewing never began and the original
                # bounded startup handoff still owns readiness.
                assert "sendfail1234" in daemon._phone_handoffs
                daemon.release_phone_view("sendfail1234")
            assert "sendfail1234" not in daemon._phone_attaches
            assert await wait_child(fixture_children[0]) == 0
    finally:
        await stop_fixture(daemon, fixture_children)


@pytest.mark.asyncio
async def test_failed_start_cannot_signal_an_owner_that_accepted_work(
    tmp_path, monkeypatch, fixture_children
):
    daemon = MobileDaemon(password="pw")
    prepare = daemon._prepare_phone_record
    admitted = asyncio.Event()

    async def fail_after_work(record):
        await prepare(record)
        reply = await daemon.request(record.pid, "prompt", text="actual fixture admission")
        assert reply["op"] == "ack"
        child = fixture_children[0]
        monkeypatch.setattr(child, "terminate", lambda: pytest.fail("signalled a published owner"))
        monkeypatch.setattr(child, "kill", lambda: pytest.fail("killed a published owner"))
        admitted.set()
        raise RuntimeError("fixture readiness failure after admission")

    monkeypatch.setattr(daemon, "_prepare_phone_record", fail_after_work)
    try:
        async with asyncio.timeout(15):
            with pytest.raises(RuntimeError, match="readiness failure after admission"):
                await daemon.spawn_session(str(tmp_path), resume="admitted1234")
            assert admitted.is_set()
            assert not daemon._phone_attaches
            # Its own idle reaper may retire the inert fixture; the relay may
            # only ask the runtime to decide and must never send a process kill.
            assert await wait_child(fixture_children[0]) == 0
    finally:
        monkeypatch.undo()
        await stop_fixture(daemon, fixture_children)


@pytest.mark.asyncio
async def test_phone_callbacks_cannot_follow_rebind_or_overwrite_replacement(monkeypatch):
    from local_operator.mobile import attach_client
    from local_operator.mobile.types import SessionProjection, SessionRecord

    clients = []

    class CapturedClient:
        def __init__(self, repaint, _disconnected, *, locality, **extra):
            assert locality == "remote"
            # ``**extra`` and not a named parameter: the daemon passes
            # ``on_operator_prompt`` so a machine-side presence prompt names the
            # session and the effect in its log (UX round 6, U3). This double stands
            # in for the CLIENT, and the callback is the client's own plumbing —
            # nothing in these cells asserts on it, so absorbing it keeps the double
            # a double rather than a copy of the constructor's signature.
            self.extra = extra
            self.repaint = repaint
            self.connected = False
            clients.append(self)

        async def connect(self, record, session_id):
            self.connected = True
            self.repaint(
                SessionProjection(
                    session_id=session_id,
                    pid=record.pid,
                    kind="daemon",
                    conversation_name=record.control_key,
                    cwd="",
                    model_label="",
                )
            )

        def close(self):
            self.connected = False

    monkeypatch.setattr(attach_client, "AttachClient", CapturedClient)
    daemon = MobileDaemon(password="pw")
    daemon.table.session_subscribers["view12345678"] = {asyncio.Queue()}

    def record(key):
        return SessionRecord(
            pid=10001,
            session_id="view12345678",
            kind="daemon",
            control_key=key,
            control_port=1,
            conversation_name="",
            cwd="",
            model_label="",
        )

    try:
        first = daemon._schedule_phone_attach(record("old"))
        assert first is not None
        await first
        second = daemon._schedule_phone_attach(record("replacement"))
        assert second is not None
        await second
        assert len(clients) == 2
        assert not clients[0].connected
        entry = daemon.table.entries[10001]
        assert entry.record.control_key == "replacement"
        assert entry.projection is not None
        assert entry.projection.conversation_name == "replacement"
        clients[0].repaint(
            SessionProjection(
                session_id="view12345678",
                pid=10001,
                kind="daemon",
                conversation_name="late stale callback",
                cwd="",
                model_label="",
            )
        )
        assert entry.projection.conversation_name == "replacement"
        clients[1].repaint(
            SessionProjection(
                session_id="another12345",
                pid=10001,
                kind="daemon",
                conversation_name="wrong conversation",
                cwd="",
                model_label="",
            )
        )
        assert not clients[1].connected
        assert "view12345678" not in daemon._phone_attaches
        assert entry.projection.session_id == "view12345678"
    finally:
        await daemon.close_phone_views()


@pytest.mark.asyncio
async def test_the_resume_route_starts_the_session_in_its_recorded_move(tmp_path, monkeypatch):
    """A RECORDED MOVE SURVIVES BEING OPENED FROM THE PHONE (agent review M2).

    This route spawned at ``Path.home()``, so a session whose last runtime had
    recorded a move came back in ``$HOME`` and its boot reconcile settled the
    request ``superseded`` — a terminal state meaning "the caller asked to go
    somewhere else", which nobody did. The route now resolves the directory
    through the same function ``engage_runtime`` and ``lop exec`` use.
    """
    from local_operator.paths import config_dir
    from local_operator.resume import resolve_resume_id
    from local_operator.session import cwd_move

    session_id = "feedc0ffee01"
    source = tmp_path / "src"
    destination = tmp_path / "dest"
    source.mkdir()
    destination.mkdir()
    (config_dir() / "sessions" / session_id).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("local_operator.resume.resolve_resume_id", lambda *_a, **_k: session_id)
    intent = cwd_move.enqueue_self_move(
        config_dir(),
        session_id,
        requested_cwd=str(destination),
        effective_cwd=str(source),
        owner_pid=1,
    )
    assert cwd_move.accept_handoff(config_dir(), session_id, intent) is not None
    assert resolve_resume_id  # the route's own lookup is the patched one above

    daemon = MobileDaemon(password="pw")
    spawned: list[str] = []

    async def fake_spawn(
        cwd: str, provider=None, model_id=None, resume=None, effort=None, **_start
    ) -> int:
        spawned.append(cwd)
        return 4242

    monkeypatch.setattr(daemon, "spawn_session", fake_spawn)
    monkeypatch.setattr(
        "local_operator.resume.resume_dir", lambda *_a, **_k: config_dir() / "sessions" / session_id
    )
    app = build_app(daemon)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://fixture",
        cookies={COOKIE_NAME: sign_cookie("pw")},
    ) as client:
        response = await client.post("/api/sessions/resume", json={"session_id": session_id})
    assert response.status_code == 200, response.text
    assert spawned == [str(destination.resolve())], spawned


@pytest.mark.asyncio
async def test_a_message_to_a_stopped_session_engages_in_its_recorded_destination(
    tmp_path, monkeypatch
):
    """Omission must reach the spawn boundary, not become an explicit HOME.

    The helper has no caller cwd argument. Resolving here duplicated the spawn
    policy and left peer-send's separate producer uncovered (R3-1).
    """
    from local_operator.mobile import attach_client as attach_module
    from local_operator.paths import config_dir
    from local_operator.session import cwd_move

    session_id = "feedc0ffee02"
    source, destination = tmp_path / "src", tmp_path / "dest"
    source.mkdir()
    destination.mkdir()
    (config_dir() / "sessions" / session_id).mkdir(parents=True, exist_ok=True)
    intent = cwd_move.enqueue_self_move(
        config_dir(),
        session_id,
        requested_cwd=str(destination),
        effective_cwd=str(source),
        owner_pid=1,
    )
    cwd_move.accept_handoff(config_dir(), session_id, intent)

    # Only the spawn boundary resolves this pending move.
    seen: list[str] = []

    async def fake_engage(session_id: str, cwd: str, work, **kwargs):
        seen.append(cwd)
        raise TimeoutError("captured")

    # The helper imports ``engage_runtime`` INSIDE the function, from this module,
    # so this one patch is the whole seam.
    from local_operator.session.runtime import launch as launch_module

    monkeypatch.setattr(launch_module, "engage_runtime", fake_engage)
    with pytest.raises(TimeoutError):
        await attach_module.engage_session_client(
            config_dir(), session_id, object()  # type: ignore[arg-type]
        )
    assert seen == [""], seen
