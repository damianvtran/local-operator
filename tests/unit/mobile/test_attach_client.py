"""The attach client against a real registrant: discovery, gating, identity,
correlation, and the no-reconnect contract."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Coroutine, cast

import pytest

from local_operator.mobile import attach_client
from local_operator.mobile.attach_client import (
    ACK_TIMEOUT_S,
    ASIDE_DEADLINE_S,
    RETIRING_REASON,
    AttachClient,
    OwnerAckTimeout,
    dialable_record_exists,
    find_runtime_record,
)
from local_operator.mobile.types import (
    SessionProjection,
    SessionRecord,
    TranscriptEntry,
)
from local_operator.providers.clients import STREAM_READ_TIMEOUT_S
from local_operator.session.errors import RuntimeRetiring
from local_operator.session.inline_ui_text import (
    INLINE_UI_PROVIDER_LOGIN_V1,
    INLINE_UI_V1,
)
from local_operator.session.runtime import registry
from local_operator.session.runtime.server import RuntimeServer


class FakeHandle:
    def __init__(self, session_id: str = "sess-a") -> None:
        self._projection = SessionProjection(
            session_id=session_id,
            pid=0,
            kind="tui",
            conversation_name="owner chat",
            cwd="/tmp",
            model_label="test/model",
        )

    @property
    def session_projection_seed(self) -> SessionProjection:
        return self._projection

    def subscribe(self, on_projection):  # noqa: ANN001, ANN202
        return lambda: None

    async def refresh(self) -> None:
        pass

    async def prompt(self, text, images=None, command_id=None):  # noqa: ANN001, ANN202
        self._projection.transcript.append(
            TranscriptEntry(id=f"u{len(self._projection.transcript)}", kind="user", text=text)
        )
        return "prompt sent"

    async def steer(self, text, images=None):  # noqa: ANN001, ANN202
        return "steering queued"

    async def slash(self, command, args):  # noqa: ANN001, ANN202
        raise ValueError(f"/{command} is terminal-only here")

    # The rest of the SessionHandle surface the registrant's protocol demands;
    # these tests never drive them, but the protocol check is structural.
    async def abort(self):  # noqa: ANN202
        return "stopping"

    async def set_model(self, provider, model_id):  # noqa: ANN001, ANN202
        return "model"

    async def set_effort(self, effort):  # noqa: ANN001, ANN202
        return "effort"

    async def new_conversation(self):  # noqa: ANN202
        raise ValueError("not here")

    async def resume_session(self, session_id):  # noqa: ANN001, ANN202
        raise ValueError("not here")

    async def approval_answer(self, request_id, approved, remember):  # noqa: ANN001, ANN202
        return "done"

    async def ask_answer(self, request_id, value, question_index=None):  # noqa: ANN001, ANN202
        return "done"


async def _wait_record() -> registry.SessionRecord:
    deadline = asyncio.get_running_loop().time() + 5
    while asyncio.get_running_loop().time() < deadline:
        found = registry.scan()
        if found and found[0][1] == "live":
            return found[0][0]
        await asyncio.sleep(0.05)
    raise AssertionError("no live record")


def _marker(config: Path, session_id: str, pid: int) -> None:
    d = config / "sessions" / session_id
    d.mkdir(parents=True, exist_ok=True)
    (d / ".session.pid").write_text(str(pid))


# How long a structural wait here may take before the assertion, not the clock,
# decides. It is a backstop for a wedged setup — every wait below is released by an
# observed fact (the lock took, the send queued), never by this number elapsing.
_STRUCTURAL_WAIT_S = 5.0


def _lock_waiters(lock: asyncio.Lock) -> list[Any]:
    """The tasks queued on ``lock``, read from the lock itself.

    ``asyncio.Lock`` exposes no public "is anybody waiting" view, so this reads the
    implementation's ``_waiters``. It is the structural fact this file needs: "the
    send is genuinely blocked behind a holder", as opposed to "a broadcast probably
    happened to be in flight". If a future CPython renames it the read degrades to
    an empty list, which FAILS the assertion it feeds (a loud failure) rather than
    passing it (a silent one).
    """
    return list(getattr(lock, "_waiters", None) or [])


async def _on_runtime_loop(r: RuntimeServer, coro: Coroutine[Any, Any, Any]) -> Any:
    """Drive a runtime-owned coroutine from the runtime's OWN loop.

    ``RuntimeServer.start()`` hosts the runtime on a dedicated thread with its own
    loop, and the send path owns objects that belong to that loop — ``conn.writer``
    and ``conn.send_lock``. Awaiting such a coroutine from the TEST's loop is the
    defect that cancelled ten CI shard jobs (runs from 2026-09-15T22:49Z on): with
    ``send_lock`` contended, the test loop parks a waiter future of its own and the
    owner's ``Lock.release()`` completes it from the wrong thread, whose callback is
    scheduled with plain ``call_soon`` — no self-pipe write — so a loop already in
    ``select()`` is never woken and the await never returns. ``_send_to`` now refuses
    the cross-loop call outright; this is how a test is supposed to reach it.
    """
    loop = r._loop
    assert loop is not None, "start() publishes the runtime's loop"
    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))


async def _announce_under_a_held_send_lock(r: RuntimeServer, reason: str, **fields: Any) -> None:
    """``announce_retiring`` on the owner's loop, driving the CONTENDED lock branch.

    The park these tests were involved in exists only on the contended branch: an
    uncontended lock takes the fast path, creates no waiter, and cannot park
    anything. So the lock is held FOR REAL, by a coroutine on its own loop, and the
    announce is only released once its send has visibly queued behind that holder —
    a structural handshake (``_lock_waiters``) rather than a sleep long enough to
    usually overlap, which is how a test gets to look green while the branch it
    exists for is never taken.
    """
    loop = r._loop
    assert loop is not None, "start() publishes the runtime's loop"
    conn = next(c for c in r._clients.values() if c.kind == "attach")
    acquired = threading.Event()
    release = threading.Event()

    async def hold() -> None:
        async with conn.send_lock:
            acquired.set()
            while not release.is_set():
                await asyncio.sleep(0.01)

    holder = asyncio.run_coroutine_threadsafe(hold(), loop)
    try:
        took = await asyncio.get_running_loop().run_in_executor(
            None, acquired.wait, _STRUCTURAL_WAIT_S
        )
        assert took, "the runtime loop never took send_lock"
        sent = asyncio.run_coroutine_threadsafe(r.announce_retiring(reason, **fields), loop)
        try:
            deadline = asyncio.get_running_loop().time() + _STRUCTURAL_WAIT_S
            while asyncio.get_running_loop().time() < deadline and not _lock_waiters(
                conn.send_lock
            ):
                await asyncio.sleep(0.01)
            assert _lock_waiters(conn.send_lock), (
                "the send never queued behind the holder, so the contended branch "
                "was not exercised"
            )
        finally:
            release.set()
        await asyncio.wrap_future(sent)
    finally:
        release.set()
        holder.cancel()


@pytest.fixture
def config(tmp_path: Path, monkeypatch) -> Path:
    cfg = tmp_path / ".local-operator"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    return cfg


@pytest.mark.asyncio
async def test_discovery_finds_the_live_owner(config: Path) -> None:
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        _marker(config, "sess-a", os.getpid())
        found, owner = find_runtime_record(config, "sess-a")
        assert found is not None
        assert found.pid == record.pid
        assert owner == os.getpid()
    finally:
        r.close()


@pytest.mark.asyncio
async def test_discovery_without_owner_returns_none(config: Path) -> None:
    found, owner = find_runtime_record(config, "never-started")
    assert found is None
    assert owner is None


@pytest.mark.asyncio
async def test_discovery_owner_without_record_reports_pid_only(config: Path) -> None:
    # A live pid holds the claim but publishes nothing (old binary,
    # registrant failed): the caller needs the pid for the refusal copy.
    _marker(config, "sess-x", os.getpid())
    found, owner = find_runtime_record(config, "sess-x")
    assert found is None
    assert owner == os.getpid()


@pytest.mark.asyncio
async def test_discovery_without_the_full_scan_reads_only_the_owner_record(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engage grid's cheap probe: no record yet -> no scan; published -> found."""
    from local_operator.mobile import attach_client

    def no_scan(_config_dir: Path) -> Any:
        raise AssertionError("the full scan ran")

    monkeypatch.setattr(attach_client, "scan", no_scan)
    monkeypatch.setattr(attach_client, "_DEFAULT_REGISTRY_SCAN", no_scan)
    _marker(config, "sess-d", os.getpid())
    assert find_runtime_record(config, "sess-d", full_scan=False) == (None, os.getpid())
    r = RuntimeServer(FakeHandle("sess-d"), kind="tui")
    r.start()
    try:
        await _wait_record()
        found, owner = find_runtime_record(config, "sess-d", full_scan=False)
        assert found is not None and found.pid == owner == os.getpid()
    finally:
        r.close()


@pytest.mark.asyncio
async def test_protocol_gate_refuses_v1_records(config: Path) -> None:
    handle = FakeHandle("sess-old")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        _marker(config, "sess-old", os.getpid())
        # Degrade the published record to protocol 1, as an old binary would.
        record.protocol = 1
        registry.publish(record, root=config)
        found, owner = find_runtime_record(config, "sess-old")
        # The gate reports the owner (refusal copy needs the pid) but no
        # dialable record.
        assert found is None
        assert owner == os.getpid()
    finally:
        r.close()


@pytest.mark.asyncio
async def test_connect_rejects_protocol_one_before_dialing(config: Path) -> None:
    record = registry.SessionRecord(
        pid=1,
        kind="tui",
        session_id="s",
        conversation_name="",
        cwd="/tmp",
        model_label="",
        control_port=1,
        control_key="k",
        protocol=1,
    )
    client = AttachClient(lambda p: None, lambda reason: None)
    with pytest.raises(ConnectionError):
        await client.connect(record, "s")


@pytest.mark.asyncio
async def test_welcome_identity_mismatch_is_a_connection_error(config: Path) -> None:
    # The owner is hosting sess-a; the user asked for sess-b (a rebind raced
    # the heartbeat). The welcome projection must arbitrate against attaching.
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        client = AttachClient(lambda p: None, lambda reason: None)
        with pytest.raises(ConnectionError) as excinfo:
            await client.connect(record, "sess-b")
        assert "another conversation" in str(excinfo.value)
    finally:
        r.close()


@pytest.mark.asyncio
async def test_prompt_ack_and_repaint_flow(config: Path) -> None:
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        projections: list[SessionProjection] = []
        disconnected: list[str] = []
        client = AttachClient(projections.append, disconnected.append)
        await client.connect(record, "sess-a")
        assert projections and projections[0].session_id == "sess-a"
        detail = await client.prompt("hello owner")
        assert detail == "prompt sent"
        # The broadcast repaint carries the user row the owner folded.
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline:
            if any(e.kind == "user" for e in projections[-1].transcript):
                break
            await asyncio.sleep(0.05)
        assert any(e.kind == "user" and e.text == "hello owner" for e in projections[-1].transcript)
        await client.detach()
    finally:
        r.close()


@pytest.mark.asyncio
async def test_a_retiring_frame_reaches_the_hook_before_the_socket_closes(config: Path) -> None:
    """The op is an EVENT, not only a disconnect reason (review round 4, MINOR 1).

    Until this round the attach client recorded ``retiring`` as the REASON for a
    close it had not seen yet and told the host nothing; on the drain rung the
    EOF is ~26 s behind the frame, which is exactly why the notice the PR adds
    landed after the refusals it exists to warn about. These are the two
    properties the paint rests on and nothing above them — the frame reaches
    ``on_retiring`` when it is SENT, verbatim, so the ``draining`` the runtime
    decided crosses intact; and the same op still latches the reason the
    re-engage path reads when the socket does close.

    The frame is fed by the real emitter (``RuntimeServer.announce_retiring``),
    not by a hand-built dict: what is under test is the pair, and a stub on
    either side would pin the side that already works. It is driven on the
    OWNER'S loop and under a held ``send_lock`` — see
    :func:`_announce_under_a_held_send_lock` for why both of those matter.
    """
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        frames: list[dict[str, Any]] = []
        disconnected: list[str] = []
        client = AttachClient(lambda p: None, disconnected.append, on_retiring=frames.append)
        await client.connect(record, "sess-a")

        await _announce_under_a_held_send_lock(r, "stale-build", to="0.55.0@f4a70b9", draining=True)
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline and not frames:
            await asyncio.sleep(0.05)
        assert len(frames) == 1, frames
        assert frames[0]["op"] == "retiring"
        assert frames[0]["draining"] is True, frames[0]
        assert frames[0]["to"] == "0.55.0@f4a70b9", frames[0]
        assert not disconnected, "the frame is not the close, and must not be read as one"

        # The idle rung sends the SAME op with no drain; the client still
        # delivers it, because the gating belongs one level up
        # (``AttachedSession._on_retiring_frame`` reads ``draining``), which is
        # what makes a field-less frame from an older runtime harmless.
        await _on_runtime_loop(r, r.announce_retiring("stale-build", to="0.55.0@f4a70b9"))
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline and len(frames) < 2:
            await asyncio.sleep(0.05)
        assert len(frames) == 2, frames
        assert frames[1]["draining"] is False, frames[1]

        # The close still carries the reason the op latched: the re-engage path
        # is untouched by the hook.
        r.close()
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline and not disconnected:
            await asyncio.sleep(0.05)
        assert disconnected == [RETIRING_REASON], disconnected
    finally:
        r.close()


@pytest.mark.asyncio
async def test_a_pre_key_drain_frame_places_the_refusal_the_raiser_could_not_name(
    config: Path,
) -> None:
    """U14/M-1/D11: the refusal speaks for the departure the SAME wire announced.

    THE CROSS-VERSION WINDOW, and the one place round 5 found the two faces of
    one state disagreeing. ``error_trigger`` is new in this branch, so a runtime
    older than it crosses with ``error_code`` alone — and at least one of those
    runtimes, the rungs of this very branch that had the work-aware SIGTERM
    drain but not the phrase key, then SIGNAL-drained while its viewer painted
    "switching to a newer build". Reached with a build this old: the viewer held
    the phrase off the frame it had just read and the refusal knew nothing.

    So the client remembers the departure's own words and hands them to the
    decoder, and these three arms are the three populations that can arrive that
    way: a RELEASED build (its only draining announce is the stale-build
    handover, so the build sentence stays true), a pre-key rung of this branch
    (a signal drain, which must NOT be told about a build), and a phrase from a
    build newer than this one, which establishes nothing and so earns the
    sentence that names no departure.

    The drain frames come from the real emitter (``RuntimeServer`` over a real
    socket to a real ``AttachClient``); the refusal frame is the shape an older
    raiser sends, which was captured on the wire in round 5 — ``op``/``req``,
    ``error_code``, ``message``, and nothing naming the departure.
    """
    from local_operator.session.runtime.types import (
        LEAVING_ON_SIGNAL,
        drain_phrase_for_frame,
    )

    #: What a runtime too old to send ``error_trigger`` puts on the wire when its
    #: drain refuses a message. The ``message`` it composed is never read here
    #: (the category is), so an old build's own build-sentence wording is not a
    #: variable in this cell.
    older_raiser = {
        "op": "error",
        "req": 1,
        "error_code": RuntimeRetiring.code,
        "message": "the session runtime is retiring (runtime-retired)",
    }
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        frames: list[dict[str, Any]] = []
        client = AttachClient(lambda p: None, lambda reason: None, on_retiring=frames.append)
        await client.connect(record, "sess-a")

        async def announce(reason: str, **fields: Any) -> dict[str, Any]:
            before = len(frames)
            await _on_runtime_loop(r, r.announce_retiring(reason, **fields))
            deadline = asyncio.get_running_loop().time() + 5
            while asyncio.get_running_loop().time() < deadline and len(frames) == before:
                await asyncio.sleep(0.05)
            assert len(frames) == before + 1, frames
            return frames[-1]

        # A pre-key SIGNAL drain: no phrase key, the trigger only in the reason.
        signal_frame = await announce("shutdown-drain", to="", draining=True)
        assert signal_frame.get("leaving") == "", signal_frame
        with pytest.raises(RuntimeRetiring) as refused:
            client._raise_for_reply_error(older_raiser)
        assert refused.value.HEAD == RuntimeRetiring.HEAD_SIGNALLED, refused.value.HEAD
        assert "newer build" not in str(refused.value), str(refused.value)
        # And the phrase the app is handed for that SAME frame is the one the
        # notice paints from, so the two faces of one drain cannot disagree.
        assert drain_phrase_for_frame(signal_frame) == LEAVING_ON_SIGNAL

        # A RELEASED build's drain, which is the handover and nothing else.
        build_frame = await announce("stale-build", to="0.55.6@f4a70b9", draining=True)
        assert build_frame.get("leaving") == "", build_frame
        with pytest.raises(RuntimeRetiring) as handover:
            client._raise_for_reply_error(older_raiser)
        assert handover.value.HEAD == RuntimeRetiring.HEAD, handover.value.HEAD

        # A phrase this build has never heard of, off a NEWER runtime's frame:
        # the phrase is carried through untouched — the app looks its notice up
        # in a table keyed on exactly this string — and it places no departure at
        # the decoder, which is why the refusal may not borrow another's words.
        future_frame = await announce(
            "a-reason-from-the-future", draining=True, leaving="leaving for parts unknown"
        )
        assert future_frame["leaving"] == "leaving for parts unknown", future_frame
        with pytest.raises(RuntimeRetiring) as unplaced:
            client._raise_for_reply_error(older_raiser)
        assert unplaced.value.HEAD == RuntimeRetiring.HEAD_UNNAMED, unplaced.value.HEAD
    finally:
        r.close()


@pytest.mark.asyncio
async def test_owner_death_fires_on_disconnected_once(config: Path) -> None:
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        disconnected: list[str] = []
        client = AttachClient(lambda p: None, disconnected.append)
        await client.connect(record, "sess-a")
        # Kill the owner through its public synchronous seam. This call runs
        # on the attach client's loop, not the registrant thread, preserving
        # the hard socket-death path while exercising the cross-loop boundary.
        r.close()
        r.close()  # repeated host teardown must remain a no-op
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline:
            if disconnected:
                break
            await asyncio.sleep(0.05)
        assert len(disconnected) == 1
        assert not client.connected
    finally:
        r.close()


@pytest.mark.asyncio
async def test_request_error_raises_runtime_error(config: Path) -> None:
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        client = AttachClient(lambda p: None, lambda reason: None)
        await client.connect(record, "sess-a")
        with pytest.raises(RuntimeError) as excinfo:
            # An op the owned-handle rejects for every caller: the error
            # frame must surface as RuntimeError, not a silent None.
            await client.slash("nonexistent", "")
        assert "terminal-only" in str(excinfo.value)
        await client.detach()
    finally:
        r.close()


@pytest.mark.asyncio
async def test_a_refused_frame_is_not_reported_as_an_oversized_one(config: Path) -> None:
    """The pump's disconnect reason names what actually happened.

    ``StreamReader.readline`` raises ``ValueError`` on a line overrun, and the
    pump's ``except ValueError`` was written for that. But the frame callbacks
    raise ``ValueError`` too — a follower store refusing an update as "not the
    next state sequence", pydantic validating a frame — and every one of those
    was logged as "owner sent a frame larger than the 1048576-byte line
    limit" for a frame of a few hundred bytes (#573's viewer, whose store was
    still the cold one because the sync had been refused). Only the READ can
    be oversized; a callback failure carries its own reason.
    """
    from local_operator.mobile.attach_client import OVERSIZED_FRAME_REASON
    from tests.unit.session.runtime.test_server import FakeHandle as RelayHandle

    # The relay-capable fake (session_id "s1"): this test needs an owner that
    # actually pushes an event frame at the client.
    handle = RelayHandle()
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        disconnected: list[str] = []

        def refuse(_data):  # noqa: ANN001, ANN202
            raise ValueError("frontend update is not the next state sequence")

        # The real shape: the sync installs, then the follower's store refuses
        # the next ordered update (a viewer left at the wrong epoch).
        synced = asyncio.Event()
        client = AttachClient(
            lambda p: None,
            disconnected.append,
            frontend_state=True,
            on_frontend_sync=lambda _data: synced.set(),
            on_frontend_update=refuse,
        )
        await client.connect(record, "s1")
        # ``connect()`` returns at the WELCOME frame, but the server subscribes
        # this connection to the frontend only afterwards. A mutation landing in
        # that gap is folded into the sync snapshot instead of being relayed as
        # an update, so ``refuse`` never fires and no amount of waiting on the
        # deadline below can produce the frame. Gate on the sync itself.
        await asyncio.wait_for(synced.wait(), timeout=5)
        handle._frontend.mutate(goal="anything that publishes an update")
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline and not disconnected:
            await asyncio.sleep(0.05)
        assert len(disconnected) == 1
        assert disconnected[0] != OVERSIZED_FRAME_REASON
        assert "not the next state sequence" in disconnected[0]
        assert not client.connected
    finally:
        r.close()


@pytest.mark.asyncio
async def test_abandon_closes_without_reporting_owner_loss(config: Path) -> None:
    """``abandon`` is the close for a host that is abandoning a connection it
    judged unusable and intends to keep running: the pump's ``finally`` must
    not report it as a disconnect, or the host's recovery loop would redial
    the very runtime it just gave up on."""
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        disconnected: list[str] = []
        client = AttachClient(lambda p: None, disconnected.append)
        await client.connect(record, "sess-a")
        client.abandon()
        await asyncio.sleep(0.2)
        assert disconnected == []
        assert not client.connected
        for _ in range(50):
            if r.attach_clients() == 0:
                break
            await asyncio.sleep(0.02)
        assert r.attach_clients() == 0
    finally:
        r.close()


@pytest.mark.asyncio
async def test_a_connection_reset_keeps_the_reset_reason_not_the_generic_one(
    config: Path,
) -> None:
    """Locks the pump's clause ORDER, which is load-bearing and invisible.

    ``ConnectionResetError`` and ``BrokenPipeError`` are ``ConnectionError``
    subclasses, and ``ConnectionError`` is an ``OSError``. So the pump's three
    handlers are ordered reset -> ConnectionError -> OSError, and every one of
    them is reachable only because of that order: hoisting the bare
    ``ConnectionError`` clause above the reset clause would silently retag a
    dead transport as "a frame this client refused", which is the opposite
    diagnosis — the host redials for a fresh snapshot instead of reporting the
    owner as gone. Nothing about the source says that, so this pins it
    (review round 1, F4).
    """
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        disconnected: list[str] = []
        client = AttachClient(lambda p: None, disconnected.append)
        await client.connect(record, "sess-a")
        # A transport death, raised out of the pump's read exactly as a peer
        # RST would surface it.
        assert client._reader is not None
        client._reader.set_exception(ConnectionResetError("peer reset"))
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline and not disconnected:
            await asyncio.sleep(0.05)
        assert disconnected == ["owner connection reset"]
        assert not client.connected
    finally:
        r.close()


class SlowEffortHandle(FakeHandle):
    """An owner that is alive and healthy but slow to answer.

    Both ops are real dispatched wire ops whose ack is sent only after the
    handle returns, so sleeping here reproduces exactly the shape of the
    reported bug: nothing wrong with the socket, the answer simply has not
    arrived yet. ``set_effort`` routes through ``_request_frame`` and
    ``fork_snapshot`` through ``_request_payload`` (``server.py``
    ``_PAYLOAD_OPS``) — the two helpers carry SEPARATE copies of the
    ``except`` ladder, so each needs its own behavioural cover.
    """

    #: Long enough to outlast the 0.05 s deadlines these tests use by an order
    #: of magnitude, short enough that the owner's inline dispatch drains
    #: inside the test rather than being torn down mid-await.
    ANSWER_AFTER_S = 0.5

    async def set_effort(self, effort):  # noqa: ANN001, ANN202
        await asyncio.sleep(self.ANSWER_AFTER_S)
        return "effort"

    async def fork_snapshot(self, message):  # noqa: ANN001, ANN202
        await asyncio.sleep(self.ANSWER_AFTER_S)
        return {"parent_id": "sess-a"}


class ParkedEffortHandle(SlowEffortHandle):
    """A slow owner that answers only when the test releases it.

    ``SlowEffortHandle``'s fixed 0.5 s answer races the client's 0.05 s
    deadline, which is armed only after the request's write drains: a >= 0.5 s
    scheduler pause on a loaded CI worker lets the reply land first and the
    timeout test fails with DID NOT RAISE (base ``457abed0`` behaves the same).
    Parking the op on a ``threading.Event`` the test sets only AFTER its
    assertions makes "no answer inside the deadline" true by construction,
    whatever the scheduler does. A ``threading.Event`` because the owner runs
    on the RuntimeServer's own thread and loop, not the test's.
    """

    def __init__(self, session_id: str) -> None:
        super().__init__(session_id)
        self.release = threading.Event()
        self.answered = threading.Event()

    async def _park(self) -> None:
        try:
            while not self.release.is_set():
                await asyncio.sleep(0.01)
        finally:
            self.answered.set()

    async def set_effort(self, effort):  # noqa: ANN001, ANN202
        await self._park()
        return "effort"

    async def fork_snapshot(self, message):  # noqa: ANN001, ANN202
        await self._park()
        return {"parent_id": "sess-a"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("helper", "op", "fields"),
    [
        ("_request_frame", "set_effort", {"effort": "hi"}),
        ("_request_payload", "fork_snapshot", {"message": ""}),
    ],
)
async def test_an_unanswered_request_is_a_timeout_not_a_lost_connection(
    config: Path, helper: str, op: str, fields: dict[str, str]
) -> None:
    """A slow owner is not a dead one, and it must not be reported as one.

    ``asyncio.wait_for`` raises ``TimeoutError``, which subclasses ``OSError``
    on 3.11+ and whose ``str()`` is ``''``. Caught by the arm meant for dead
    sockets it rendered as the dangling ``owner connection lost:`` this fix
    removes. See docs/design-aside-deadline.md §2.

    Parametrized over BOTH request helpers on purpose. They hold two separate
    copies of the same ``except`` ladder, so cover on one proves nothing about
    the other: an ``OSError`` arm inserted above ``_request_payload``'s
    ``TimeoutError`` arm restores the bug for all eight payload ops
    (``server.py`` ``_PAYLOAD_OPS``) while every frame-side test stays green.
    Asserting the ORDER by source offset does not catch it either — a broader
    ``except OSError`` sits above both arms without disturbing the offsets of
    either pinned substring. Only driving each helper to a real timeout does.
    This is design §7 risk 2, and it is what makes this a regression test.

    The owner never answers until the assertions are done (``ParkedEffortHandle``):
    a fixed reply delay raced the post-write deadline on loaded CI workers.
    """
    handle = ParkedEffortHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        client = AttachClient(lambda p: None, lambda reason: None)
        await client.connect(record, "sess-a")
        request = getattr(client, helper)
        with pytest.raises(OwnerAckTimeout) as caught:
            await request(op, deadline_s=0.05, **fields)
        assert isinstance(caught.value, OwnerAckTimeout)
        assert isinstance(caught.value, ConnectionError)
        assert isinstance(caught.value, TimeoutError)
        assert str(caught.value)
        assert "owner connection lost" not in str(caught.value)
        assert op in str(caught.value)
        # Release the parked op and wait for it to return, so teardown does
        # not cancel a dispatch mid-await and emit a pending-task warning.
        handle.release.set()
        deadline = asyncio.get_running_loop().time() + 5
        while not handle.answered.is_set() and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert handle.answered.is_set()
        await client.detach()
    finally:
        # Also on failure: a still-parked op would hold the owner's shutdown.
        handle.release.set()
        r.close()


@pytest.mark.asyncio
async def test_ack_with_duplicate_honours_its_own_deadline(config: Path) -> None:
    """``request_ack_with_duplicate(deadline_s=…)`` bounds the waiter, not the wire.

    Live voice admission's short ack budget rides this keyword; without it the
    waiter would hold the generic 15 s ``ACK_TIMEOUT_S`` (the 2026-12-25 stall).
    The parked owner never answers, so only the passed deadline can end the wait.
    """
    handle = ParkedEffortHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        client = AttachClient(lambda p: None, lambda reason: None)
        await client.connect(record, "sess-a")
        loop = asyncio.get_running_loop()
        started = loop.time()
        with pytest.raises(OwnerAckTimeout) as caught:
            await client.request_ack_with_duplicate("set_effort", deadline_s=0.05, effort="hi")
        elapsed = loop.time() - started
        assert "within 0.05s" in str(caught.value)
        assert "set_effort" in str(caught.value)
        assert elapsed < 5.0, elapsed
        assert not client._pending
        handle.release.set()
        deadline = loop.time() + 5
        while not handle.answered.is_set() and loop.time() < deadline:
            await asyncio.sleep(0.01)
        assert handle.answered.is_set()
        await client.detach()
    finally:
        handle.release.set()
        r.close()


@pytest.mark.asyncio
async def test_only_the_aside_waits_longer_than_the_ack_budget(config: Path) -> None:
    """The long deadline is scoped to one op; the other 18 keep the 15 s budget.

    Asserted on the deadline PASSED, never by waiting one out: a test that
    really waited 15 s or 180 s would hang the suite (there is no
    ``pytest-timeout`` here).

    The stub below deliberately declares NO default for ``deadline_s``. A stub
    that repeats the production default answers for it: an op calling
    ``_request`` without the argument then records the STUB's value, so
    widening ``_request``'s own default to 180 s would leak the long deadline
    to all 19 ops with this test still green. Without a default the omission
    is a ``TypeError``, and the real default is asserted directly from the
    production signature.
    """
    assert ACK_TIMEOUT_S == 15.0
    assert ASIDE_DEADLINE_S == 180.0
    # Pin the DERIVATION, not just the number: the constant's comment says it
    # is matched to the provider layer's own budget for silence on a stream in
    # flight (design §3). Importing it here is free; importing it in
    # production would couple the transport to the provider package.
    assert ASIDE_DEADLINE_S == STREAM_READ_TIMEOUT_S
    # The seam every non-aside op relies on. Read from the signature because
    # no call site passes it, so nothing else can observe a change to it.
    assert inspect.signature(AttachClient._request).parameters["deadline_s"].default == (
        ACK_TIMEOUT_S
    )

    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        client = AttachClient(lambda p: None, lambda reason: None)
        await client.connect(record, "sess-a")

        seen: list[tuple[str, float]] = []

        # Recorded BELOW ``_request``, not in place of it. ``_request`` is
        # where the default lives and it forwards ``deadline_s`` to
        # ``_request_frame`` explicitly, so intercepting here observes the
        # value production actually chose. Stubbing ``_request`` itself would
        # substitute the stub's own signature for the one under test.
        async def recorder(op: str, *, deadline_s: float, **fields) -> dict[str, object]:
            seen.append((op, deadline_s))
            return {"op": "ack", "detail": "recorded"}

        client._request_frame = recorder  # type: ignore[assignment]

        await client.complete_aside([])
        await client.abort()
        await client.request_stop()
        await client.set_effort("hi")

        deadlines = dict(seen)
        assert deadlines["complete_aside"] == ASIDE_DEADLINE_S == 180.0
        for op in ("abort", "stop", "set_effort"):
            assert deadlines[op] == ACK_TIMEOUT_S == 15.0
    finally:
        r.close()


@pytest.mark.asyncio
async def test_a_real_reset_still_reports_a_lost_connection(config: Path) -> None:
    """The disconnect path is untouched: a dead socket still says why.

    The complement of the timeout test — proving the new arm narrowed what the
    ``OSError`` arm catches without taking anything from it.
    """
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        client = AttachClient(lambda p: None, lambda reason: None)
        await client.connect(record, "sess-a")

        assert client._writer is not None

        async def dead_drain() -> None:
            raise ConnectionResetError("peer reset")

        client._writer.drain = dead_drain  # type: ignore[method-assign]

        with pytest.raises(ConnectionError) as caught:
            await client._request_frame("set_effort", effort="hi")
        assert not isinstance(caught.value, OwnerAckTimeout)
        assert "owner connection lost:" in str(caught.value)
        assert str(caught.value).split("owner connection lost:", 1)[1].strip()
    finally:
        r.close()


@pytest.mark.asyncio
async def test_a_late_reply_for_an_abandoned_request_is_logged(
    config: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A completed provider answer being discarded must not be invisible.

    The waiter gave up and its future was popped, so the owner's ack arrives
    for a ``req`` nobody is holding. Dropping it is correct; dropping it
    silently loses the only trace that the work was paid for (design §4).
    """
    handle = SlowEffortHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        client = AttachClient(lambda p: None, lambda reason: None)
        await client.connect(record, "sess-a")

        with caplog.at_level(logging.WARNING, logger="local_operator.mobile.attach_client"):
            with pytest.raises(OwnerAckTimeout):
                await client._request_frame("set_effort", deadline_s=0.05, effort="hi")
            abandoned_req = client._req_seq
            assert not client._pending
            # The owner is still working; its ack lands once the handle
            # returns. Wait for the pump to see it rather than sleeping a
            # fixed span.
            deadline = asyncio.get_running_loop().time() + 5
            while asyncio.get_running_loop().time() < deadline:
                if "unknown request" in caplog.text:
                    break
                await asyncio.sleep(0.05)

        assert "unknown request" in caplog.text
        assert str(abandoned_req) in caplog.text
        await client.detach()
    finally:
        r.close()


def _synthetic(pid: int, session_id: str, protocol: int = 5) -> registry.SessionRecord:
    return registry.SessionRecord(
        pid=pid,
        kind="tui",
        session_id=session_id,
        conversation_name="",
        cwd="/tmp",
        model_label="",
        control_port=1,
        control_key="k",
        protocol=protocol,
    )


@pytest.mark.parametrize(
    ("records", "expected"),
    [
        # The m3 case: a LIVE, dialable record for this pid under ANOTHER
        # session_id — the rebind race `find_runtime_record` reports as
        # `(None, pid)`. It is dialable, so no caller may call the process old.
        ([(_synthetic(91234, "sess-previous"), "live")], True),
        # A WEDGED record is dialable as well (review round 3, MINOR-2): the pid
        # is alive and `scan` keeps the record for the recovery the redial exists
        # to outlast, so a caller must pace this owner rather than age it.
        ([(_synthetic(91234, "sess-previous"), "wedged")], True),
        # A v1 record is not dialable at all, whatever it names.
        ([(_synthetic(91234, "sess-other", protocol=1), "live")], False),
        # Not live: the pid holds no record this build could talk to.
        ([(_synthetic(91234, "sess-other"), "stale")], False),
        # A live record for a DIFFERENT pid says nothing about this one.
        ([(_synthetic(1, "sess-other"), "live")], False),
        ([], False),
    ],
)
def test_dialable_record_exists_answers_for_the_pid_not_the_session(
    monkeypatch, tmp_path: Path, records, expected
) -> None:
    """The question `(None, pid)` cannot answer, asked where it can be.

    `find_runtime_record` collapses "no usable record" and "a live dialable
    record stamped with the previous session_id" into the same tuple, so the
    `/resume` refusal has to ask the registry itself before it names a cause
    (review m3). The session_id is deliberately NOT part of the question: the pid
    is what a caller refuses about.
    """
    monkeypatch.setattr(attach_client, "scan", lambda _root: list(records))

    assert dialable_record_exists(tmp_path, 91234) is expected


def test_dialable_record_exists_is_unknown_when_the_registry_cannot_be_read(
    monkeypatch, tmp_path: Path
) -> None:
    """A failed read is not evidence of absence, so it is not a `bool`.

    The refusal it gates names a cause ("open in an older Local Operator
    process"); a scan that raised has established nothing about the process, so
    the tri-state is what keeps the caller from printing that sentence anyway.
    """

    def unreadable(_root: Path):
        raise OSError("registry unreadable")

    monkeypatch.setattr(attach_client, "scan", unreadable)

    assert dialable_record_exists(tmp_path, 91234) is None


def test_the_report_frame_carries_the_handshake_proof() -> None:
    """The CLIENT half of agent R3-1: a report says who it is written for.

    ``slash_result`` returns reports whose wording depends on whether the READER
    may loosen, and the runtime cannot know that from an ordinary frame — the
    proof it verifies is bound to the frame it is on. So a console that proved
    the runtime holds its capability sends the HANDSHAKE proof on those frames:
    the same value it was already sent, bound to this connection's nonce and
    salt, and authorising nothing (a frame that needed authority would still have
    to carry ``operator_cap`` for itself).

    Nothing is sent by a connection that never completed the handshake, and
    nothing is sent on any other op — an ordinary frame stays byte-identical to
    what an older runtime served, which is why no ``PROTOCOL_VERSION`` moves.
    """
    from local_operator.harness.approval import (
        handshake_proof,
        mint_operator_cap,
        operator_nonce,
    )
    from local_operator.mobile.attach_client import AttachClient

    cap = mint_operator_cap()
    client = object.__new__(AttachClient)
    client._operator_cap = cap
    client._operator_nonce = operator_nonce()
    client._operator_salt = operator_nonce()
    client._authority_bearing = True

    report = {"op": "slash_result", "command": "approvals", "args": ""}
    presented = client._present_authority(dict(report))
    assert presented["operator_handshake"] == handshake_proof(
        cap, client_nonce=client._operator_nonce, server_salt=client._operator_salt
    )
    # The report is ORDINARY: it carries no authority of its own.
    assert "operator_cap" not in presented

    # `/approvals default auto` is authority-INCREASING, so the same kind of
    # frame DOES carry the capability; the handshake proof alone is never
    # authority (agent review round 4 / the classification seam).
    loosening = {"op": "slash_result", "command": "approvals", "args": "default auto"}
    presented_loosening = client._present_authority(dict(loosening))
    assert "operator_cap" in presented_loosening
    assert presented_loosening["operator_cap"] is not None

    # Any other op carries nothing.
    assert "operator_handshake" not in client._present_authority({"op": "prompt", "text": "hi"})

    # And a connection that never verified the runtime's proof presents nothing.
    client._authority_bearing = False
    assert "operator_handshake" not in client._present_authority(dict(report))

    # The capability itself never travels on this path.
    import json as _json

    assert cap.hex() not in _json.dumps(presented)


@pytest.mark.asyncio
async def test_the_client_signs_instead_of_prompting_when_it_has_no_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revision 2's client half: ask the owner for a challenge, sign it, attach it.

    Three properties, and the first is the one a regression would hurt most:

    * a connection that PROVED the spawn capability presents it and asks for no
      challenge at all — the interactive console must stay prompt-free, and a
      prompt there is a regression in the one surface that already worked;
    * a connection with no capability asks for a challenge and attaches
      ``operator_sig``/``operator_key_id`` to the increasing frame only;
    * a frame the owner advertises no support for is returned BYTE-IDENTICAL, so
      an old runtime keeps working for ordinary control and answers the frame
      with its own typed refusal.

    ``sign_challenge`` is monkeypatched because a real signature needs the
    operator's private half, which by design lives behind a presence gesture (or,
    in tests, a key file this test has no business creating). What is pinned here
    is the CLIENT's protocol behaviour: which frames get a signature, which get a
    prompt, and which get nothing.
    """
    from local_operator.mobile.attach_client import AttachClient
    from local_operator.operator.sign import Signature

    calls: list[dict[str, Any]] = []

    async def fake_request_frame(op: str, **fields: Any) -> dict[str, Any]:
        calls.append({"op": op, **fields})
        return {"op": "ack", "req": fields.get("req"), "challenge": "cd" * 32, "expires_s": 30}

    def fake_sign_challenge(**kwargs: Any) -> Signature:
        calls.append({"signed": kwargs})
        return Signature(sig="aa" * 71, key_id="0f" * 16)

    monkeypatch.setattr("local_operator.mobile.attach_client.sign_challenge", fake_sign_challenge)

    def client(*, bearing: bool, supported: bool) -> Any:
        made = object.__new__(AttachClient)
        made._operator_cap = b"\x01" * 32 if bearing else None
        made._operator_nonce = "n" * 64 if bearing else ""
        made._operator_salt = "s" * 64 if bearing else ""
        made._authority_bearing = bearing
        made._operator_signature_supported = supported
        made._operator_signatures = {}
        made._session_id = "sess-9"
        made._on_operator_prompt = prompts.append
        made._request_frame = fake_request_frame
        return made

    prompts: list[str] = []
    frame = {"op": "slash_result", "command": "approvals", "args": "auto", "req": "r1"}

    # 1. The console that proved the capability: no challenge, no prompt.
    capable = client(bearing=True, supported=True)
    out = await capable._present_operator_signature(dict(frame))
    assert calls == [], f"a capable console asked for a challenge: {calls}"
    assert prompts == []
    assert "operator_sig" not in out

    # 2. No capability, owner supports signing: one challenge, one prompt, one sig.
    follower = client(bearing=False, supported=True)
    out = await follower._present_operator_signature(dict(frame))
    asked = [c for c in calls if "op" in c]
    assert [c["op"] for c in asked] == ["operator_challenge"], calls
    assert asked[0]["action"] == "loosen" and asked[0]["request_id"] == "", calls
    assert out["operator_sig"] == "aa" * 71 and out["operator_key_id"] == "0f" * 16
    # An ack without `presence_window_s` (old runtime) passes window_s=0 to the
    # signer and attaches NO `operator_window_cert` even when none was signed.
    signed_calls = [c["signed"] for c in calls if "signed" in c]
    assert signed_calls and signed_calls[-1]["window_s"] == 0, signed_calls
    assert "operator_window_cert" not in out
    # The prompt NAMES the session and the effect — the OS dialog cannot, so this
    # copy is the operator's only statement of what they are approving.
    assert prompts and "sess-9" in prompts[0] and "LOOSEN" in prompts[0], prompts
    # ...and the signature is spent: a second frame for the same action asks again
    # rather than replaying a signature whose challenge the owner already used.
    calls.clear()
    await follower._present_operator_signature(dict(frame))
    assert [c["op"] for c in calls if "op" in c] == ["operator_challenge"], calls

    # 3. An owner that does not advertise the feature: the frame is untouched, so
    # an older runtime serves ordinary control exactly as it did before.
    legacy = client(bearing=False, supported=False)
    calls.clear()
    assert await legacy._present_operator_signature(dict(frame)) == frame
    assert calls == [] and legacy._operator_signatures == {}

    # 4. An ORDINARY frame never asks for anything, whatever the owner supports.
    calls.clear()
    ordinary = client(bearing=False, supported=True)
    ordinary_frame = {"op": "prompt", "text": "hi", "req": "r2"}
    assert await ordinary._present_operator_signature(dict(ordinary_frame)) == ordinary_frame
    assert calls == []


@pytest.mark.asyncio
async def test_the_parent_hint_carries_the_proof_across_a_redirector_spawn(
    config: Path,
) -> None:
    """Issue #6215: a Windows venv redirector publishes the launcher as parent.

    On Windows a real venv's ``Scripts\\python.exe`` is a launcher: the console's
    ``Popen`` pid is the launcher, which starts the real interpreter as its
    CHILD, and the runtime record is keyed by the child's own pid. The console
    registered the capability under the launcher pid, so a lookup that tried
    only ``record.pid`` found nothing and every desktop answer was stamped
    unverified. This drives the REAL runtime handshake with the capability held
    ONLY under the record's parent hint:

    * the client resolves the candidate, the runtime proves it holds the same
      value in the welcome, and the connection becomes authority-bearing --
      observable with ``operator_ask_proof_held()`` and with proofs presented
      for an ask answer and for the operator's own chat (still per-call opt-in);
    * a candidate the endpoint cannot prove grants nothing: a successor owned by
      another console, a wrong capability, or a capability-free endpoint leaves
      the connection unverified and presents no proof (fail-closed).
    """
    from local_operator.harness.approval import (
        mint_operator_cap,
        remember_operator_cap,
        reset_operator_caps_for_tests,
    )

    cap = mint_operator_cap()
    wrong_cap = mint_operator_cap()
    reset_operator_caps_for_tests()

    runtime = RuntimeServer(FakeHandle("sess-a"), kind="tui", operator_cap=cap)
    runtime.start()
    try:
        record = await _wait_record()
        assert record.parent_pid == os.getppid(), (
            "the runtime record must publish its OS parent as the lookup hint, got "
            f"parent_pid={record.parent_pid} (os.getppid()={os.getppid()})"
        )
        assert record.parent_pid != os.getpid(), "this test needs the two-stage shape"
        # ONLY the parent hint is keyed -- the record's own pid misses here,
        # exactly as it does on a real Windows redirector spawn.
        remember_operator_cap(record.parent_pid, cap)

        client = AttachClient(lambda p: None, lambda reason: None)
        await client.connect(record, "sess-a")
        try:
            assert client.operator_ask_proof_held() is True, (
                "the capability keyed under the record's parent hint did not make the "
                "handshake authority-bearing"
            )
            ask_proof = client.authority_proof(
                "ask_respond", {"ask_id": "a-1", "answers": {}}, operator_ask=True
            )
            assert (
                isinstance(ask_proof, str) and ask_proof
            ), "a proved local connection must present an ask-answer proof"
            chat_proof = client.authority_proof("prompt", {"text": "hi"}, operator_ask=True)
            assert (
                isinstance(chat_proof, str) and chat_proof
            ), "a proved local connection must present a chat proof when the surface opts in"
            # The per-call opt-in still decides: a relayed phone prompt carries none.
            assert client.authority_proof("prompt", {"text": "hi"}, operator_ask=False) is None
        finally:
            await client.detach()
    finally:
        runtime.close()
    assert not [r for r, _state in registry.scan()], "the closed runtime left a record"

    # A SUCCESSOR runtime the same console engaged: its own fresh capability
    # under the same parent hint is re-resolved on the new dial.
    successor_cap = mint_operator_cap()
    successor = RuntimeServer(FakeHandle("sess-a"), kind="tui", operator_cap=successor_cap)
    successor.start()
    try:
        successor_record = await _wait_record()
        remember_operator_cap(successor_record.parent_pid, successor_cap)
        successor_client = AttachClient(lambda p: None, lambda reason: None)
        await successor_client.connect(successor_record, "sess-a")
        try:
            assert successor_client.operator_ask_proof_held() is True
        finally:
            await successor_client.detach()
    finally:
        successor.close()
    assert not [r for r, _state in registry.scan()], "the closed successor left a record"

    # A record naming our parent hint whose endpoint holds a DIFFERENT capability:
    # the table still holds the successor's value under that hint, the welcome
    # proves another one, so the handshake fails and NOTHING is presented.
    other = RuntimeServer(FakeHandle("sess-a"), kind="tui", operator_cap=wrong_cap)
    other.start()
    try:
        other_record = await _wait_record()
        stale_client = AttachClient(lambda p: None, lambda reason: None)
        await stale_client.connect(other_record, "sess-a")
        try:
            assert stale_client.operator_ask_proof_held() is False
            assert (
                stale_client.authority_proof(
                    "ask_respond", {"ask_id": "a-1", "answers": {}}, operator_ask=True
                )
                is None
            ), "no proof may be presented to an endpoint that failed the handshake"
            assert stale_client.authority_proof("prompt", {"text": "hi"}, operator_ask=True) is None
        finally:
            await stale_client.detach()
    finally:
        other.close()
    assert not [r for r, _state in registry.scan()], "the closed runtime left a record"

    # And a capability-free runtime behind the same hint proves nothing either.
    bare = RuntimeServer(FakeHandle("sess-a"), kind="tui", operator_cap=None)
    bare.start()
    try:
        bare_record = await _wait_record()
        bare_client = AttachClient(lambda p: None, lambda reason: None)
        await bare_client.connect(bare_record, "sess-a")
        try:
            assert bare_client.operator_ask_proof_held() is False
            assert (
                bare_client.authority_proof(
                    "ask_respond", {"ask_id": "a-1", "answers": {}}, operator_ask=True
                )
                is None
            )
        finally:
            await bare_client.detach()
    finally:
        bare.close()
    reset_operator_caps_for_tests()


# =============================================================================
# Streamed asides: the delta channel on the request's own connection
# =============================================================================


async def _wait_until(predicate, *, timeout_s: float = 2.0) -> None:
    """Wait for an OBSERVED fact, never for a span of time (the file's rule).

    Bounded by a backstop so a wedged pump fails the assertion rather than
    hanging the suite.
    """
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the frame never reached the client")


class _NullWriter:
    """The write half of a connection that goes nowhere (sink tests only)."""

    def write(self, _data: bytes) -> None:
        pass

    async def drain(self) -> None:
        pass


class _RecordingWriter:
    """The write half, kept: the frames the client actually put on the wire."""

    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []

    def write(self, data: bytes) -> None:
        self.frames.append(json.loads(data.decode()))

    async def drain(self) -> None:
        pass


class _RawRecordingWriter:
    """The write half, kept as the exact BYTES that reached the socket."""

    def __init__(self) -> None:
        self.raw: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.raw.append(bytes(data))

    async def drain(self) -> None:
        pass


async def _answered_aside_frame(client: AttachClient, **kwargs: Any) -> dict[str, Any]:
    """Send one ``complete_aside`` and return the frame that went out.

        The ack is delivered by hand so the request settles: the frame's SHAPE is
    the subject, and a task left parked on a future would fail the test's own
    "something was written but nothing answered" rule.
    """
    task = asyncio.create_task(client.complete_aside([], **kwargs))
    await _wait_until(lambda: bool(client._pending))
    ((req, future),) = client._pending.items()
    future.set_result({"op": "ack", "req": req, "detail": "answer."})
    await task
    assert isinstance(client._writer, _RecordingWriter)
    return client._writer.frames[-1]


def _feed(reader: asyncio.StreamReader, frame: dict[str, Any]) -> None:
    reader.feed_data(json.dumps(frame).encode() + b"\n")


@pytest.mark.asyncio
async def test_buffered_frames_take_turns_with_other_loop_work() -> None:
    """One socket read can fill the reader with an entire burst. Nothing here
    waits for more bytes: the pump itself must give the serve loop a turn,
    including after a callback exception takes a ``continue`` path.
    """
    loop = asyncio.get_running_loop()
    order: list[str] = []

    def update(data: dict[str, Any]) -> None:
        order.append(f"delta {data['sequence']}")
        loop.call_soon(order.append, "ready")

    def failed_event(data: dict[str, Any]) -> None:
        order.append("event")
        loop.call_soon(order.append, "recovered")
        raise ValueError("bad event")

    client = AttachClient(
        lambda p: None, order.append, on_frontend_update=update, on_event=failed_event
    )
    reader = client._reader = asyncio.StreamReader()
    ack = client._pending[7] = loop.create_future()
    ack.add_done_callback(lambda _: order.append("ack"))
    _feed(reader, {"op": "frontend_sync", "data": {"epoch": "e", "sequence": 0}})
    _feed(reader, {"op": "frontend_update", "data": {"epoch": "e", "sequence": 1}})
    _feed(reader, {"op": "event"})
    _feed(reader, {"op": "frontend_update", "data": {"epoch": "e", "sequence": 2}})
    _feed(reader, {"op": "ack", "req": 7})
    _feed(reader, {"op": "retiring"})
    reader.feed_eof()

    await client._pump()
    assert await ack == {"op": "ack", "req": 7}
    assert order == [
        "delta 1",
        "ready",
        "event",
        "recovered",
        "delta 2",
        "ready",
        "ack",
        RETIRING_REASON,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "announcement, expected",
    [
        ("retiring", RETIRING_REASON),
        ("stopping", attach_client.STOPPED_REASON),
        (None, "owner connection reset"),
    ],
)
async def test_reset_during_buffered_burst_preserves_complete_frames(
    announcement: str | None, expected: str
) -> None:
    """A RST in the fairness turn must not overtake already received replies."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    seen: list[str] = []

    def event(data: dict[str, Any]) -> None:
        seen.append(data["name"])
        if data["name"] == "first":
            loop.call_soon(reader.set_exception, ConnectionResetError("peer reset"))
        else:
            # Keep sharing the loop even while draining the reset stream.
            loop.call_soon(seen.append, "ready")

    client = AttachClient(
        lambda p: None, seen.append, on_event=event, on_retiring=lambda f: seen.append(f["op"])
    )
    client._reader = reader
    reply = client._pending[7] = loop.create_future()
    partial = client._pending[8] = loop.create_future()
    _feed(reader, {"op": "event", "data": {"name": "first"}})
    _feed(reader, {"op": "event", "data": {"name": "second"}})
    if announcement == "stopping":  # request_stop: announcement before receipt
        _feed(reader, {"op": "stopping"})
    _feed(reader, {"op": "ack", "req": 7})
    if announcement == "retiring":
        _feed(reader, {"op": "retiring"})
    # Even valid JSON isn't a complete wire frame without the newline on RST.
    reader.feed_data(b'{"op":"ack","req":8}')

    await client._pump()
    with pytest.raises(ConnectionError) as lost:
        await partial
    assert await reply == {"op": "ack", "req": 7}
    assert str(lost.value) == expected
    callbacks = ["retiring"] if announcement == "retiring" else []
    assert seen == ["first", "second", "ready", *callbacks, expected]
    assert not client._pending


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", [False, True])
async def test_buffered_line_limit_excludes_only_the_newline(reset: bool) -> None:
    """Exactly at the limit is allowed; a byte over is terminal even on RST."""
    seen: list[str] = []
    client = AttachClient(lambda p: None, seen.append, on_event=lambda _: seen.append("event"))
    event = b'{"op":"event"}'
    reader = client._reader = asyncio.StreamReader(limit=len(event))
    reader.feed_data(event + b"\n" + event + b" \n" + event + b"\n")
    if reset:
        reader.set_exception(ConnectionResetError("peer reset"))
    else:
        reader.feed_eof()

    await client._pump()
    assert seen == ["event", attach_client.OVERSIZED_FRAME_REASON]


@pytest.mark.asyncio
async def test_buffered_frontend_gap_still_ends_delivery_before_reset() -> None:
    seen: list[str] = []
    client = AttachClient(lambda p: None, seen.append)
    reader = client._reader = asyncio.StreamReader()
    _feed(reader, {"op": "frontend_sync", "data": {"epoch": "e", "sequence": 0}})
    _feed(reader, {"op": "frontend_update", "data": {"epoch": "e", "sequence": 2}})
    _feed(reader, {"op": "stopping"})
    reader.set_exception(BrokenPipeError("peer closed"))

    await client._pump()
    assert seen == ["frontend state gap: expected e/1, got e/2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", [False, True])
async def test_close_during_buffered_burst_stops_delivery_and_settles_waiters(reset: bool) -> None:
    loop = asyncio.get_running_loop()
    seen: list[int] = []
    disconnected: list[str] = []

    def event(data: dict[str, Any]) -> None:
        seen.append(data["index"])
        loop.call_soon(client.close)

    client = AttachClient(lambda p: None, disconnected.append, on_event=event)
    reader = client._reader = asyncio.StreamReader()
    pending = client._pending[8] = loop.create_future()
    for index in range(3):
        _feed(reader, {"op": "event", "data": {"index": index}})
    if reset:
        reader.set_exception(ConnectionResetError("peer reset"))
    else:
        reader.feed_eof()
    task = client._reader_task = asyncio.create_task(client._pump())
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ConnectionError, match="owner exited"):
        await pending
    assert seen == [0]
    assert disconnected == ["owner exited"]
    assert not client._pending


@pytest.mark.asyncio
async def test_a_delta_frame_reaches_the_request_that_asked_for_it() -> None:
    """The pump routes an ``aside_delta`` to its request's sink, by req id.

    Driven through ``_pump`` against a reader the test feeds, which is exactly
    what a socket hands it, so the branch under test is the production one
    rather than a re-implementation of it.
    """
    client = AttachClient(lambda p: None, lambda reason: None)
    reader = asyncio.StreamReader()
    client._reader = reader
    chunks: list[str] = []
    client._delta_sinks[7] = chunks.append
    pump = asyncio.create_task(client._pump())

    _feed(reader, {"op": "aside_delta", "req": 7, "data": {"delta": "part one. "}})
    await _wait_until(lambda: chunks == ["part one. "])

    reader.feed_eof()
    await pump


@pytest.mark.asyncio
async def test_a_delta_for_an_unknown_request_is_dropped_without_killing_the_pump() -> None:
    """A stray chunk is not an error, and the pump keeps reading afterwards.

    A card the user closed, or a request this connection never issued, must not
    take the connection down — the frame is simply not for anyone here. The
    SECOND frame is what proves the pump survived rather than merely not
    raising.
    """
    client = AttachClient(lambda p: None, lambda reason: None)
    reader = asyncio.StreamReader()
    client._reader = reader
    chunks: list[str] = []
    client._delta_sinks[7] = chunks.append
    pump = asyncio.create_task(client._pump())

    _feed(reader, {"op": "aside_delta", "req": 999, "data": {"delta": "not mine"}})
    _feed(reader, {"op": "aside_delta", "req": 7, "data": {"delta": "mine"}})
    await _wait_until(lambda: chunks == ["mine"])

    reader.feed_eof()
    await pump


@pytest.mark.asyncio
async def test_a_raising_delta_sink_does_not_kill_the_pump() -> None:
    """A host callback that throws is logged, not fatal — same as the relay's.

    The aside's chunks are PROGRESS: a renderer that fails to paint one must
    not cost the user the connection (and with it the answer the receipt is
    still carrying).
    """
    client = AttachClient(lambda p: None, lambda reason: None)
    reader = asyncio.StreamReader()
    client._reader = reader
    seen: list[str] = []

    def explode(chunk: str) -> None:
        seen.append(chunk)
        raise RuntimeError("the card is gone")

    client._delta_sinks[7] = explode
    pump = asyncio.create_task(client._pump())

    _feed(reader, {"op": "aside_delta", "req": 7, "data": {"delta": "boom"}})
    await _wait_until(lambda: seen == ["boom"])
    _feed(reader, {"op": "aside_delta", "req": 7, "data": {"delta": "still here"}})
    await _wait_until(lambda: seen == ["boom", "still here"])
    assert not pump.done(), "a rejected chunk took the connection down"

    reader.feed_eof()
    await pump


@pytest.mark.asyncio
async def test_an_answered_aside_deregisters_its_delta_sink() -> None:
    """The sink is popped when the request SETTLES, on both exits.

    ``complete_aside`` deregisters in a ``finally``, so a receipt that landed
    cannot leave a sink behind for a later stray frame to feed — the discipline
    ``_pending`` already follows. Both exits are pinned (this one answered, the
    next timed out) because a ``finally`` that only ran on the happy path looks
    identical from the success test.
    """
    client = AttachClient(lambda p: None, lambda reason: None)
    client._connected = True
    # A writer-shaped object, not a StreamWriter: this test only needs the send
    # half to be somewhere, and ``cast`` is how the tree's other doubles say so.
    client._writer = cast(Any, _NullWriter())
    chunks: list[str] = []
    task = asyncio.create_task(
        client._request_frame("complete_aside", on_delta=chunks.append, turns=[])
    )
    await _wait_until(lambda: bool(client._delta_sinks))
    ((req, future),) = client._pending.items()

    future.set_result({"op": "ack", "req": req, "detail": "answer."})
    reply = await task

    assert reply["detail"] == "answer."
    assert client._delta_sinks == {}


@pytest.mark.asyncio
async def test_the_aside_instruction_flag_is_omitted_unless_the_caller_supplied_it() -> None:
    """The default body is the PRE-PR body, byte for byte; ``False`` is the addition.

    Both compatibility directions live in this one assertion. An owner that
    predates the field neither reads the key nor accepts the keyword, and it
    reaches the wrap its caller asked for (the default) — so a body that says
    "wrap" is a body that must not change, and the key is therefore omitted
    rather than sent as ``True``. A client that predates it sends exactly what
    the first case sends, so today's behaviour is what it keeps.
    """
    client = AttachClient(lambda p: None, lambda reason: None)
    client._connected = True
    client._writer = cast(Any, _RecordingWriter())

    default_frame = await _answered_aside_frame(client)
    declared_frame = await _answered_aside_frame(client, aside_instruction=False)

    assert set(default_frame) == {"op", "req", "turns"}
    assert default_frame["op"] == "complete_aside"
    assert default_frame["turns"] == []
    assert declared_frame["aside_instruction"] is False
    # ONLY the flag differs: everything else about the request is unchanged.
    assert {k: v for k, v in declared_frame.items() if k not in ("req", "aside_instruction")} == {
        k: v for k, v in default_frame.items() if k != "req"
    }


@pytest.mark.asyncio
async def test_a_timed_out_aside_deregisters_its_delta_sink() -> None:
    """The give-up path deregisters too, or a dead card keeps a live sink."""
    client = AttachClient(lambda p: None, lambda reason: None)
    client._connected = True
    client._writer = cast(Any, _NullWriter())
    chunks: list[str] = []
    task = asyncio.create_task(
        client._request_frame("complete_aside", deadline_s=0.02, on_delta=chunks.append, turns=[])
    )
    await _wait_until(lambda: bool(client._delta_sinks))

    with pytest.raises(OwnerAckTimeout):
        await task

    assert client._delta_sinks == {}


# ---------------------------------------------------------------------------
# The input-mode annotation carriage (mobile STT, input-mode-v1)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_provider_login_auth_requires_viewer_owner_and_base(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    handle = FakeHandle("sess-provider")
    server = RuntimeServer(handle, kind="tui")
    await server.start_in_process()
    original_capabilities = set(server.record.capabilities)
    auth_frames: list[dict[str, Any]] = []
    original_loads = json.loads

    def capture_loads(value: Any) -> Any:
        frame = original_loads(value)
        if isinstance(frame, dict) and frame.get("key") == server.record.control_key:
            auth_frames.append(frame)
        return frame

    try:
        # A runtime advertises both strings by default, so "the owner lacks the
        # provider capability" is built by removing it from the baseline; the
        # matrix below then re-adds it only for the owner-capable rows.
        assert {INLINE_UI_V1, INLINE_UI_PROVIDER_LOGIN_V1} <= original_capabilities
        original_capabilities.discard(INLINE_UI_PROVIDER_LOGIN_V1)
        monkeypatch.setattr(
            attach_client, "operator_cap_for_runtime", lambda *_args, **_kwargs: None
        )
        monkeypatch.setattr(json, "loads", capture_loads)
        cases = (
            (True, True, True, True, True),
            (True, False, True, True, False),
            (False, True, True, True, False),
            (True, True, True, False, False),
            (True, True, False, True, False),
        )
        for viewer_base, viewer_provider, owner_base, owner_provider, expected in cases:
            capabilities = set(original_capabilities)
            if not owner_base:
                capabilities.discard(INLINE_UI_V1)
            if owner_provider:
                capabilities.add(INLINE_UI_PROVIDER_LOGIN_V1)
            server.record.capabilities = [*capabilities]
            before = {id(conn) for conn in server._clients.values()}
            client = AttachClient(
                lambda _projection: None,
                lambda _reason: None,
                inline_ui=viewer_base,
                inline_ui_provider_login=viewer_provider,
            )
            await client.connect(server.record, server.record.session_id)
            try:
                conn = next(conn for conn in server._clients.values() if id(conn) not in before)
                base_expected = viewer_base and owner_base
                assert conn.inline_ui is base_expected
                assert conn.inline_ui_provider_login is expected
                assert client._inline_ui_provider_login_supported is expected
                assert client.inline_ui_provider_login_capable is expected
                auth = auth_frames[-1]
                # False and unsupported declarations never reach the auth wire.
                assert ("inline_ui" in auth) is base_expected
                assert ("inline_ui_provider_login" in auth) is expected
            finally:
                await client.detach()
    finally:
        server.close()


def _annotation_token() -> str:
    """The frozen token from its one home (cf9f's constant), or the spelling.

    On a pre-carriage tree the constant is absent and the module fails closed
    (never sends the annotation); this test supplies the frozen spelling to
    exercise the carriage logic BEFORE that merge, and reads the constant once
    it lands — both spell the same string.
    """
    return attach_client.INPUT_MODE_CAPABILITY or "input-mode-v1"


@pytest.mark.asyncio
async def test_the_annotation_never_rides_to_an_owner_that_did_not_advertise_it(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absence is the legacy reading: an old owner sees the pre-feature frame."""
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        client = AttachClient(lambda _p: None, lambda _r: None)
        await client.connect(record, "sess-a")
        assert client._input_mode_supported is False
        sent: list[tuple[str, dict[str, Any]]] = []
        original = client._request

        async def spy(op: str, **fields: Any) -> Any:
            sent.append((op, fields))
            return await original(op, **fields)

        monkeypatch.setattr(client, "_request", spy)
        await client.prompt("a", input_mode="dictated", input_path="provider_stt_radient")
        assert "input_mode" not in sent[-1][1]
        assert "input_path" not in sent[-1][1]
        await client.steer("b", input_mode="typed")
        assert "input_mode" not in sent[-1][1]
        await client.detach()
    finally:
        r.close()


@pytest.mark.asyncio
async def test_a_capable_owner_gets_the_annotation_on_prompt_steer_and_send_command(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = _annotation_token()
    monkeypatch.setattr(attach_client, "INPUT_MODE_CAPABILITY", token)
    handle = FakeHandle("sess-b")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        # The advertisement cf9f's carriage adds to the record; appended here so
        # the client-side gate has a capable owner to answer.
        record.capabilities = [*record.capabilities, token]
        client = AttachClient(lambda _p: None, lambda _r: None)
        await client.connect(record, "sess-b")
        assert client._input_mode_supported is True
        sent: list[tuple[str, dict[str, Any]]] = []
        original = client._request

        async def spy(op: str, **fields: Any) -> Any:
            sent.append((op, fields))
            return await original(op, **fields)

        monkeypatch.setattr(client, "_request", spy)

        await client.prompt("a", input_mode="mixed", input_path="provider_stt_elevenlabs")
        assert sent[-1][1]["input_mode"] == "mixed"
        assert sent[-1][1]["input_path"] == "provider_stt_elevenlabs"

        # Empty stays off the wire even here: absence is the legacy reading, and
        # an explicit empty means nothing a consumer should have to interpret.
        await client.prompt("b")
        assert "input_mode" not in sent[-1][1]
        await client.steer("c", input_mode="typed")
        assert sent[-1][1]["input_mode"] == "typed"

        from local_operator.mobile.types import ContinuationCommand

        command = ContinuationCommand.from_json(
            {
                "command_id": "12345678-1234-4678-9234-567812345678",
                "session_id": "sess-b",
                "text": "through send_command",
                "input_mode": "dictated",
                "input_path": "provider_stt_radient",
            }
        )
        await client.send_command(command, streaming=False)
        assert sent[-1][1]["input_mode"] == "dictated"
        assert sent[-1][1]["input_path"] == "provider_stt_radient"
        await client.detach()
    finally:
        r.close()


class _WireTee:
    """A writer proxy recording every JSON frame a client writes to the socket.

    Delegates everything else (``close``, ``is_closing``, ``wait_closed`` …)
    to the real ``StreamWriter`` through ``__getattr__``, so the teardown paths
    run unchanged and the tap stays transparent.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.frames: list[dict[str, Any]] = []

    def write(self, data: bytes) -> None:
        self.frames.append(json.loads(data.decode()))
        self._inner.write(data)

    async def drain(self) -> None:
        await self._inner.drain()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _TeeingAttach(AttachClient):
    """The real attach client with its post-handshake writes recorded.

    ``launch._deliver`` builds its own client, so a test cannot reach the
    instance it dialed — it can replace the CLASS instead (launch.py imports
    it lazily on every call) with this subclass, whose ``connect`` installs
    the tee once the welcome handshake is done. Frames then land in
    ``wires[-1].frames`` exactly as ``writer.write`` saw them.
    """

    wires: list[_WireTee] = []

    async def connect(self, record: SessionRecord, session_id: str) -> None:
        await super().connect(record, session_id)
        tee = _WireTee(self._writer)
        self._writer = cast(asyncio.StreamWriter, tee)
        _TeeingAttach.wires.append(tee)


@pytest.mark.asyncio
async def test_the_wake_path_sends_no_annotation_to_a_non_advertising_owner(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``launch._deliver`` against an old owner: the WIRE frame is byte-identical.

    The wake path calls ``request_ack_with_duplicate`` rather than
    ``prompt``/``steer``, so it never passes ``_annotation_fields`` — the strip
    must therefore live where the frame is written (agent review round 1,
    R1-1). This drives the REAL client against a REAL runtime over the real
    socket and reads the frames off the writer, which is the one vantage the
    client-fake tests cannot see.
    """
    from local_operator.session.runtime import launch
    from local_operator.session.runtime.launch import PromptErrand

    _TeeingAttach.wires = []
    monkeypatch.setattr(attach_client, "AttachClient", _TeeingAttach)
    handle = FakeHandle("sess-wake")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        assert (
            not attach_client.INPUT_MODE_CAPABILITY
            or attach_client.INPUT_MODE_CAPABILITY not in record.capabilities
        ), "this test needs a non-advertising owner"

        await launch._deliver(
            record,
            "sess-wake",
            PromptErrand(
                text="hi",
                command_id="12345678-1234-4678-9234-567812345678",
                input_mode="dictated",
                input_path="provider_stt_radient",
            ),
        )

        frames = [f for f in _TeeingAttach.wires[-1].frames if f.get("op") == "prompt"]
        assert frames, "the wake path wrote no prompt frame"
        assert frames[-1]["text"] == "hi"
        assert "input_mode" not in frames[-1]
        assert "input_path" not in frames[-1]
    finally:
        r.close()


@pytest.mark.asyncio
async def test_the_wake_path_carries_the_annotation_to_a_capable_owner(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other direction: a carriage owner still receives the pair, wake path included."""
    token = _annotation_token()
    monkeypatch.setattr(attach_client, "INPUT_MODE_CAPABILITY", token)

    from local_operator.session.runtime import launch
    from local_operator.session.runtime.launch import PromptErrand

    _TeeingAttach.wires = []
    monkeypatch.setattr(attach_client, "AttachClient", _TeeingAttach)
    handle = FakeHandle("sess-wake2")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        record.capabilities = [*record.capabilities, token]

        await launch._deliver(
            record,
            "sess-wake2",
            PromptErrand(
                text="more",
                command_id="22345678-1234-4678-9234-567812345678",
                input_mode="mixed",
                input_path="provider_stt_elevenlabs",
            ),
        )

        frame = [f for f in _TeeingAttach.wires[-1].frames if f.get("op") == "prompt"][-1]
        assert frame["input_mode"] == "mixed"
        assert frame["input_path"] == "provider_stt_elevenlabs"
    finally:
        r.close()


@pytest.mark.asyncio
async def test_a_fork_refusal_frame_reaches_the_raiser_as_a_typed_refusal() -> None:
    """The frame → exception half of the fork classification.

    THIS IS WHERE THE OUTAGE WAS INVENTED. An error frame with no recognised
    ``error_code`` is re-raised here as a plain ``RuntimeError`` carrying the
    owner's sentence, and the control plane's ladder has no way to read that as
    anything but an unreachable owner — a 503 whose remedy is to reconnect, for a
    request the owner answered promptly and deliberately. With the code and its
    closed-set reason on the frame, the raise is typed and the route can answer
    the refusal.

    The two halves are pinned separately on purpose: this cell is what THIS side
    does with the fields, and
    ``tests/unit/session/runtime/test_server_fork_refusal_facts.py`` is what the
    owner puts in them. A construction-free double is enough — the decoder reads
    the frame and nothing else, and the one member it may consult
    (``_drain_phrase``) is absent here exactly as it is on the frame path that
    names a category.
    """
    from local_operator.session.errors import ForkRefused

    client = object.__new__(AttachClient)

    with pytest.raises(ForkRefused) as refused:
        client._raise_for_reply_error(
            {
                "op": "error",
                "req": 1,
                "error_code": ForkRefused.code,
                "error_reason": "entry_unknown",
                # Never read: the sentence is rebuilt from the reason, so an
                # owner's prose cannot reach the surface through it.
                "message": "IGNORED - the sentence is rebuilt from the reason",
            }
        )
    assert refused.value.reason == "entry_unknown"
    assert str(refused.value) == (
        "that message is not part of this conversation; "
        "pick a message from this session to fork from"
    )

    # A reason this build does not know (a NEWER owner) and a bare raise land on
    # the same generic sentence rather than rendering or raising.
    for reason in (None, "a-cause-from-the-future"):
        frame = {"op": "error", "req": 2, "error_code": ForkRefused.code}
        if reason is not None:
            frame["error_reason"] = reason
        with pytest.raises(ForkRefused) as degraded:
            client._raise_for_reply_error(frame)
        assert degraded.value.reason == ""
        assert str(degraded.value) == ForkRefused.fallback

    # FAIL-SAFE: an un-enumerated frame keeps today's path exactly — the owner's
    # own sentence, as a plain RuntimeError. This is the arm the route's 503
    # owner-outage answer still rests on.
    with pytest.raises(RuntimeError) as plain:
        client._raise_for_reply_error({"op": "error", "req": 3, "message": "the owner's own words"})
    assert str(plain.value) == "the owner's own words"


# ---------------------------------------------------------------------------
# Image answers on a queued ask (ask-attachments-v1): refuse, never strip
# ---------------------------------------------------------------------------


def _wire_image(question_id: str = "q1") -> dict[str, str]:
    return {"question_id": question_id, "data_b64": "QUJD", "mime_type": "image/png"}


async def _sent_ask_frame(client: AttachClient, **kwargs: Any) -> dict[str, Any]:
    """Send one ``ask_respond`` and return the frame that reached the wire."""
    task = asyncio.create_task(client.ask_respond("a-1", {"q1": ["yes"]}, **kwargs))
    await _wait_until(lambda: bool(client._pending))
    ((req, future),) = client._pending.items()
    future.set_result({"op": "ack", "req": req, "detail": "answered"})
    await task
    assert isinstance(client._writer, _RecordingWriter)
    return client._writer.frames[-1]


@pytest.mark.asyncio
async def test_a_queued_send_to_an_old_owner_is_refused_never_downgraded() -> None:
    """REFUSE, NEVER STRIP: ``queue``/``both`` without the capability writes no frame."""
    from local_operator.mobile.types import ContinuationCommand
    from local_operator.session.runtime.types import BUSY_DELIVERY_UNSUPPORTED

    client = AttachClient(lambda p: None, lambda reason: None)
    client._connected = True
    client._session_id = "sess-a"
    client._writer = cast(Any, _RecordingWriter())
    assert client._busy_delivery_supported is False

    command = ContinuationCommand(
        command_id="12345678-1234-4678-9234-567812345678",
        session_id="sess-a",
        text="held",
        delivery="queue",
    )
    with pytest.raises(ValueError) as refused:
        await client.send_command(command)
    assert str(refused.value) == BUSY_DELIVERY_UNSUPPORTED
    with pytest.raises(ValueError):
        await client.steer("held", delivery="both")
    frames = cast(Any, client._writer).frames
    assert frames == [], "a refused delivery must not be written to the owner"
    assert client._pending == {}


@pytest.mark.asyncio
async def test_a_steer_to_an_old_owner_stays_byte_identical() -> None:
    """OLD owner, legacy mode: no ``delivery`` key reaches the wire."""
    client = AttachClient(lambda p: None, lambda reason: None)
    client._connected = True
    client._writer = cast(Any, _RawRecordingWriter())
    for delivery in ("", "steer"):
        task = asyncio.create_task(client.steer("hi", delivery=delivery))
        await _wait_until(lambda: bool(client._pending))
        ((req, future),) = client._pending.items()
        future.set_result({"op": "ack", "req": req, "detail": "steering queued"})
        await task
    assert len(cast(Any, client._writer).raw) == 2
    assert b'"delivery"' not in b"".join(cast(Any, client._writer).raw)


@pytest.mark.asyncio
async def test_a_capable_owner_gets_delivery_on_both_ops() -> None:
    from local_operator.mobile.types import ContinuationCommand

    client = AttachClient(lambda p: None, lambda reason: None)
    client._connected = True
    client._session_id = "sess-a"
    client._busy_delivery_supported = True
    client._writer = cast(Any, _RecordingWriter())
    command = ContinuationCommand(
        command_id="12345678-1234-4678-9234-567812345678",
        session_id="sess-a",
        text="held",
        delivery="both",
    )

    async def drive(coro: Any) -> dict[str, Any]:
        task = asyncio.create_task(coro)
        await _wait_until(lambda: bool(client._pending))
        ((req, future),) = client._pending.items()
        future.set_result({"op": "ack", "req": req, "detail": "queued"})
        await task
        return cast(Any, client._writer).frames[-1]

    prompt_frame = await drive(client.send_command(command))
    assert prompt_frame["op"] == "prompt" and prompt_frame["delivery"] == "both"


@pytest.mark.asyncio
async def test_the_prompt_fallback_keeps_delivery() -> None:
    """``TurnInFlight`` reconciles the prompt as a steer under the same id AND mode."""
    from local_operator.mobile.types import ContinuationCommand
    from local_operator.session.errors import TurnInFlight

    client = AttachClient(lambda p: None, lambda reason: None)
    client._session_id = "sess-a"
    client._busy_delivery_supported = True
    calls: list[dict[str, Any]] = []

    async def fake_request_frame(op: str, **fields: Any) -> dict[str, Any]:
        calls.append({"op": op, **fields})
        if op == "prompt":
            raise TurnInFlight()
        return {"op": "ack"}

    client._request_frame = fake_request_frame  # type: ignore[assignment]
    command = ContinuationCommand(
        command_id="12345678-1234-4678-9234-567812345678",
        session_id="sess-a",
        text="held",
        delivery="queue",
    )
    await client.send_command(command)
    assert [(c["op"], c.get("delivery")) for c in calls] == [
        ("prompt", "queue"),
        ("steer", "queue"),
    ]


@pytest.mark.asyncio
async def test_an_owner_without_the_capability_refuses_images_and_writes_no_frame() -> None:
    """NEW core -> OLD owner runtime. Unlike ``input_mode`` this must NOT strip: the
    text would be recorded as a terminal answer and the picture lost without a word."""
    from local_operator.session.runtime.types import ASK_ATTACHMENTS_UNSUPPORTED

    client = AttachClient(lambda p: None, lambda reason: None)
    client._connected = True
    client._writer = cast(Any, _RecordingWriter())
    assert client._ask_attachments_supported is False

    with pytest.raises(ValueError) as refused:
        await client.ask_respond("a-1", {"q1": ["yes"]}, images=[_wire_image()])

    assert str(refused.value) == ASK_ATTACHMENTS_UNSUPPORTED
    # The authored sentence, pinned verbatim: it is the user-facing contract (D4).
    assert str(refused.value) == (
        "this session's runtime predates image answers; update the runtime or send "
        "the answer as text"
    )
    frames = cast(Any, client._writer).frames
    assert frames == [], "a refused answer must not be written to the owner"
    assert client._pending == {}, "nothing may be left parked for a frame that never went out"


@pytest.mark.asyncio
async def test_an_old_owner_still_gets_a_text_only_answer_byte_for_byte() -> None:
    """OLD UI -> NEW core: the frame is exactly the pre-feature frame (no ``images`` key,
    not even an empty one), to a capable owner and an incapable one alike.

    BYTES, not a parsed key set (review round 1, R6): the literal below is the line
    ``origin/main`` writes for this call, captured from the pre-change client, so a
    reordered key, an extra ``"images": []`` or a changed separator fails here --
    exactly what "old UI -> new core is byte-identical" claims, and what a parsed
    comparison would have let through.
    """
    expected = (
        b'{"op": "ask_respond", "req": 1, "ask_id": "a-1", "answers": {"q1": ["yes"]}, '
        b'"by": "desktop"}\n'
    )
    for supported in (False, True):
        for empty in (None, []):
            client = AttachClient(lambda p: None, lambda reason: None)
            client._connected = True
            client._ask_attachments_supported = supported
            writer = _RawRecordingWriter()
            client._writer = cast(Any, writer)

            task = asyncio.create_task(
                client.ask_respond("a-1", {"q1": ["yes"]}, by="desktop", images=empty)
            )
            await _wait_until(lambda: bool(client._pending))
            ((req, future),) = client._pending.items()
            future.set_result({"op": "ack", "req": req, "detail": "answered"})
            await task

            assert writer.raw == [expected], (supported, empty, writer.raw)


@pytest.mark.asyncio
async def test_a_capable_owner_gets_the_flat_images_list_unchanged() -> None:
    client = AttachClient(lambda p: None, lambda reason: None)
    client._connected = True
    client._ask_attachments_supported = True
    client._writer = cast(Any, _RecordingWriter())
    images = [_wire_image("q1"), _wire_image("q1")]

    frame = await _sent_ask_frame(client, by="desktop", images=images)

    assert frame["images"] == images
    assert set(frame) == {"op", "req", "ask_id", "answers", "by", "images"}


@pytest.mark.asyncio
async def test_the_capability_is_resolved_per_dial_from_the_record(
    config: Path,
) -> None:
    """Resolved from the owner's RECORD at connect, like its neighbours -- a real
    registrant whose handle takes the keyword advertises it; one that does not, doesn't."""
    from local_operator.session.runtime.types import ASK_ATTACHMENTS_CAPABILITY

    class Keeping(FakeHandle):
        async def ask_respond(
            self, ask_id, answers, by="", attachments=None
        ) -> str:  # noqa: ANN001
            return "answered"

    for handle, expected in ((Keeping("sess-k"), True), (FakeHandle("sess-n"), False)):
        r = RuntimeServer(handle, kind="tui")
        r.start()
        try:
            record = await _wait_record()
            assert (ASK_ATTACHMENTS_CAPABILITY in record.capabilities) is expected
            client = AttachClient(lambda p: None, lambda reason: None)
            await client.connect(record, handle._projection.session_id)
            assert client._ask_attachments_supported is expected
            await client.detach()
        finally:
            r.close()


@pytest.mark.asyncio
async def test_a_reset_after_the_retiring_frame_keeps_the_retiring_reason() -> None:
    """A reset that follows a read ``retiring`` frame must not erase it.

    This is the CI witness's sequence (gate 42969069065): the owner retired with
    exit 0, and the viewer heard ``'owner connection reset'``. The owner is
    loopback TCP, so a close with unread inbound bytes is an RST. Before the fix
    the pump's reset clause overwrote ``reason`` unconditionally, and the viewer
    recovered a planned refresh as owner death.
    """
    disconnected: list[str] = []
    client = AttachClient(lambda p: None, disconnected.append)
    reader = asyncio.StreamReader()
    client._reader = reader
    retiring: list[dict[str, Any]] = []
    client._on_retiring = retiring.append
    pump = asyncio.create_task(client._pump())

    _feed(reader, {"op": "retiring", "session_id": "s", "reason": "stale-build"})
    # The frame is consumed BEFORE the reset lands, the ordering under test.
    await _wait_until(lambda: bool(retiring))
    reader.set_exception(ConnectionResetError("peer reset"))
    await asyncio.wait_for(pump, timeout=5)

    assert disconnected == [RETIRING_REASON], disconnected


@pytest.mark.asyncio
async def test_a_reset_with_no_announcement_is_still_a_reset() -> None:
    """Control: an unannounced reset still reports owner loss, unchanged."""
    disconnected: list[str] = []
    client = AttachClient(lambda p: None, disconnected.append)
    reader = asyncio.StreamReader()
    client._reader = reader
    pump = asyncio.create_task(client._pump())

    _feed(reader, {"op": "aside_delta", "req": 1, "data": {"delta": "x"}})
    await asyncio.sleep(0)
    reader.set_exception(ConnectionResetError("peer reset"))
    await asyncio.wait_for(pump, timeout=5)

    assert disconnected == ["owner connection reset"], disconnected


# ---------------------------------------------------------------------------
# bind_failed carries its cause (2026-11-12)
# ---------------------------------------------------------------------------
#
# A coordinator on a mesh node was refused with "owner could not prepare this
# view" and no cause: the client dropped the owner's message and the owner's
# traceback lived only in a rotating shared log. These pin both halves — the
# viewer surfaces the (sanitised, redacted) message, and the owner keeps a
# bounded per-session record.


async def _bind_fail_then_drop(
    r: RuntimeServer, messages: list[BaseException] | None, *, raw: dict[str, Any] | None = None
) -> None:
    """On the owner's loop: announce each failure (or send ``raw``), then drop.

    The real emitter (``_announce_bind_failure``) and the real drop, in the order
    ``_serve_frontend_sync``'s failure branch runs them.
    """
    conn = next(c for c in r._clients.values() if c.kind == "attach")

    async def run() -> None:
        if raw is not None:
            await r._send_to(conn, raw)
        for exc in messages or ():
            await r._announce_bind_failure(conn, exc)
        r._drop_client(conn, reason="frontend bind failed")

    await _on_runtime_loop(r, run())


async def _await_disconnect(disconnected: list[str]) -> None:
    deadline = asyncio.get_running_loop().time() + _STRUCTURAL_WAIT_S
    while asyncio.get_running_loop().time() < deadline and not disconnected:
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_bind_failed_reason_names_the_owner_cause(config: Path) -> None:
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        disconnected: list[str] = []
        client = AttachClient(lambda p: None, disconnected.append)
        await client.connect(record, "sess-a")
        secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        await _bind_fail_then_drop(
            r,
            [RuntimeError(f"profile store locked\x1b[2J\nby pid 4242 token {secret}" + "x" * 900)],
        )
        await _await_disconnect(disconnected)
        assert len(disconnected) == 1, disconnected
        reason = disconnected[0]
        assert reason.startswith("owner could not prepare this view: profile store locked"), reason
        assert "by pid 4242" in reason
        assert reason.endswith("; the session is alive — reconnect to retry"), reason
        # Untrusted text: no control bytes, no line break, no credential, bounded.
        assert "\x1b" not in reason and "\n" not in reason
        assert secret not in reason
        detail = reason.split(": ", 1)[1].rsplit("; the session is alive", 1)[0]
        assert len(detail) <= attach_client._BIND_FAILED_DETAIL_LIMIT
    finally:
        r.close()


@pytest.mark.asyncio
async def test_bind_failed_without_message_keeps_the_old_reason(config: Path) -> None:
    """An older owner sends the op with no ``message``: the sentence is unchanged."""
    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        disconnected: list[str] = []
        client = AttachClient(lambda p: None, disconnected.append)
        await client.connect(record, "sess-a")
        await _bind_fail_then_drop(r, None, raw={"op": "bind_failed"})
        await _await_disconnect(disconnected)
        assert disconnected == [attach_client.BIND_FAILED_REASON], disconnected
        # Blank/non-string messages are the same "absent" case.
        assert attach_client.bind_failed_reason("  ") == attach_client.BIND_FAILED_REASON
        assert attach_client.bind_failed_reason(None) == attach_client.BIND_FAILED_REASON
        assert attach_client.bind_failed_reason(42) == attach_client.BIND_FAILED_REASON
    finally:
        r.close()


@pytest.mark.asyncio
async def test_owner_records_bind_failures_bounded(config: Path, tmp_path: Path) -> None:
    """Each bind failure lands in ``bind-failures.json``; only the newest N are kept."""
    from types import SimpleNamespace

    from local_operator.session.runtime import journal

    conv = tmp_path / "conv" / "sess-a"
    conv.mkdir(parents=True)
    handle = FakeHandle("sess-a")
    handle._session = SimpleNamespace(  # type: ignore[attr-defined]
        session_id="sess-a", _transcript=SimpleNamespace(directory=conv)
    )
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        disconnected: list[str] = []
        client = AttachClient(lambda p: None, disconnected.append)
        await client.connect(record, "sess-a")
        secret = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
        failures: list[BaseException] = []
        for i in range(journal.BIND_FAILURES_KEEP + 2):
            try:
                raise ValueError(f"bind failure {i} with {secret}")
            except ValueError as exc:  # a real traceback, as the bind path has
                failures.append(exc)
        await _bind_fail_then_drop(r, failures)
        await _await_disconnect(disconnected)

        path = conv / journal.BIND_FAILURES_NAME
        data = json.loads(path.read_text())
        assert data["kind"] == journal.BIND_FAILURES_KIND
        assert data["session_id"] == "sess-a"
        rows = data["failures"]
        assert len(rows) == journal.BIND_FAILURES_KEEP
        # Newest last; the two oldest were dropped.
        assert [row["message"].split(" with ")[0] for row in rows] == [
            f"bind failure {i}" for i in range(2, journal.BIND_FAILURES_KEEP + 2)
        ]
        for row in rows:
            assert row["exc_type"] == "ValueError"
            assert isinstance(row["ts"], float)
            assert "Traceback" in row["traceback"] and "ValueError" in row["traceback"]
        assert secret not in path.read_text()
        assert (path.stat().st_mode & 0o777) == 0o600
        assert journal.read_bind_failures(conv) == rows
    finally:
        r.close()


class _UnprintableError(RuntimeError):
    """An exception whose ``str()`` itself raises (bad args, a broken override).

    Third-party and unpickled exceptions do this. ``str(exc)`` on the failure
    path must not be what stops the owner dropping the connection.
    """

    def __str__(self) -> str:
        raise ValueError("broken __str__")


@pytest.mark.asyncio
async def test_unprintable_bind_failure_still_refuses_and_drops(config: Path) -> None:
    """Review M1 / QA Q1: a raising ``__str__`` must not skip the drop.

    Drives the REAL failure branch of ``_serve_frontend_sync`` (announce, then
    drop). Before the fix ``str(exc)`` ran outside the announce's guard, the
    announce raised, ``_drop_client`` never ran, and the viewer sat on a dead,
    still-registered connection until its sync timeout.
    """

    handle = FakeHandle("sess-a")
    r = RuntimeServer(handle, kind="tui")
    r.start()
    try:
        record = await _wait_record()
        disconnected: list[str] = []
        client = AttachClient(lambda p: None, disconnected.append)
        await client.connect(record, "sess-a")
        conn = next(c for c in r._clients.values() if c.kind == "attach")

        def subscribe_frontend(*_args: Any, **_kwargs: Any) -> Any:
            raise _UnprintableError("unprintable")

        await _on_runtime_loop(r, r._serve_frontend_sync(conn, {}, subscribe_frontend))
        await _await_disconnect(disconnected)
        assert disconnected, "viewer was never refused"
        reason = disconnected[0]
        assert reason.startswith("owner could not prepare this view"), reason
        # The fallback names the exception type rather than its (unprintable) text.
        assert "_UnprintableError" in reason, reason
        assert conn not in r._clients.values(), "owner kept the dead connection registered"
    finally:
        r.close()


@pytest.mark.asyncio
async def test_owner_masks_ledger_secret_before_wire_and_record(
    config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review m2: the OWNER masks a ledger-only secret, not just the viewer.

    The value has no credential shape, so the viewer's ``scrub_shapes`` cannot
    mask it; only the owner's retrieved-secret ledger pass can. Asserted on the
    frame the owner hands to ``_send_to`` and on the record it writes.
    """
    from types import SimpleNamespace

    from local_operator.secrets import runtime as secrets_runtime
    from local_operator.session.runtime import journal

    ledger = secrets_runtime._RedactionLedger()
    monkeypatch.setattr(secrets_runtime, "_LEDGER", ledger)
    # Shape-less on purpose: no credential prefix or entropy pattern, so only
    # the ledger pass can mask it. Built from parts so no literal sits here.
    secret = "-".join(["ledger", "only", "mango", "tangerine", "41"])
    ledger.register(secret)

    conv = tmp_path / "conv" / "sess-a"
    conv.mkdir(parents=True)
    handle = FakeHandle("sess-a")
    handle._session = SimpleNamespace(  # type: ignore[attr-defined]
        session_id="sess-a", _transcript=SimpleNamespace(directory=conv)
    )
    r = RuntimeServer(handle, kind="tui")
    sent: list[dict[str, Any]] = []
    real_send = r._send_to

    async def capture(conn: Any, frame: dict[str, Any]) -> Any:
        if frame.get("op") == "bind_failed":
            sent.append(frame)
        return await real_send(conn, frame)

    monkeypatch.setattr(r, "_send_to", capture)
    r.start()
    try:
        record = await _wait_record()
        disconnected: list[str] = []
        client = AttachClient(lambda p: None, disconnected.append)
        await client.connect(record, "sess-a")
        try:
            raise RuntimeError(f"store refused key {secret}\x1b[2J\nsecond line")
        except RuntimeError as exc:
            failure = exc
        await _bind_fail_then_drop(r, [failure])
        await _await_disconnect(disconnected)

        assert len(sent) == 1, sent
        assert secret not in sent[0]["message"], sent[0]
        assert "[redacted]" in sent[0]["message"], sent[0]
        raw = (conv / journal.BIND_FAILURES_NAME).read_text()
        assert secret not in raw
        (row,) = journal.read_bind_failures(conv)
        assert "[redacted]" in row["message"] and "[redacted]" in row["traceback"]
        # QA Q2: the record's message is one sanitised line, like the reason.
        assert "\n" not in row["message"] and "\x1b" not in row["message"], row
        assert disconnected and secret not in disconnected[0], disconnected
    finally:
        r.close()


@pytest.mark.asyncio
async def test_a_reset_after_a_cause_bearing_bind_failed_keeps_the_cause() -> None:
    """A reset after a ``bind_failed`` that names its cause must not erase it.

    Convergence of this PR with #3797: ``_ANNOUNCED_REASONS`` matches exact
    strings, and the cause makes the bind-failure reason dynamic, so the RST that
    follows the owner's ``_drop_client`` replaced the cause with
    ``"owner connection reset"``. Same sequence as the retiring witness above.
    """
    disconnected: list[str] = []
    client = AttachClient(lambda p: None, disconnected.append)
    reader = asyncio.StreamReader()
    client._reader = reader
    # ``bind_failed`` records its reason in a pump local, so nothing on the
    # client observes its consumption. A sentinel ``aside_delta`` queued behind
    # it does: the pump reads frames in order, so the sentinel's sink firing
    # proves ``bind_failed`` was already consumed (the delta leaves ``reason``
    # untouched, as the no-announcement control below shows).
    consumed: list[str] = []
    client._delta_sinks[1] = consumed.append
    pump = asyncio.create_task(client._pump())

    _feed(reader, {"op": "bind_failed", "message": "profile store locked"})
    _feed(reader, {"op": "aside_delta", "req": 1, "data": {"delta": "sentinel"}})
    # The reset lands only after the frame has been consumed.
    await _wait_until(lambda: consumed == ["sentinel"])
    reader.set_exception(ConnectionResetError("peer reset"))
    await asyncio.wait_for(pump, timeout=5)

    expected = attach_client.bind_failed_reason("profile store locked")
    assert expected.startswith("owner could not prepare this view: profile store locked")
    assert disconnected == [expected], disconnected
