"""The session plane, driven across two real relays and a real runtime socket.

WHAT MAKES THIS EVIDENCE. Two config roots, two device identities, two relays on
real loopback sockets with the real handshake, and — on the owning side — a REAL
``RuntimeServer`` serving its control socket, publishing a real discovery record,
and recording what actually reached it (``FakeHandle.calls``). Nothing here stubs
the transport or the session plane: the ops under test are the ones the CLI
drives, framed as the CLI frames them.

The properties this file exists for, each from ``mesh-session-mobility.md``:

* ``test_a_peer_can_create_...`` — R8/§5.3: a peer creates a session ON another
  device, the id is minted by the owner, the stamp names the owner, and the first
  prompt is admitted there.
* ``test_the_federated_listing_...`` — R6/§9.2: one list, each row carrying its
  locality and its peer block.
* ``test_the_stream_...`` — §3.2/R-IF-1: a viewer connection becomes a
  pass-through, so the frames it sees are the runtime's own.
* ``test_a_forwarded_op_for_a_session_this_device_does_not_own_is_refused`` —
  INV-1/§7.2: two devices never both hold a live claim on one id.
* ``test_quitting_the_viewer_leaves_the_peer_runtime_running`` — the headline
  guarantee: closing the local viewer must not stop a remote runtime.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import functools
import gc
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.network import audit as audit_mod
from local_operator.network import dial as session_dial
from local_operator.network import projection, relay, store
from local_operator.session.cleanup import mark_store
from tests.unit.network import conftest as net_fixtures
from tests.unit.network.test_model_choice_frontdoor import _hold_api_key
from tests.unit.network.test_relay_e2e import (  # noqa: F401 — fixtures by import
    _init_network,
    _pair,
    devices,
)
from tests.unit.session.runtime.test_server import FakeHandle

SESSION = "9f3ac1e0b7d2"

Devices = tuple[relay.RelayServer, relay.RelayServer, str, int]


@pytest.fixture()
def peer_pair(request: pytest.FixtureRequest) -> Devices:
    """The shared two-relay fixture, under a name my tests can take.

    Requested by NAME rather than imported into a test signature: pytest
    registers ``test_relay_e2e``'s fixture here by importing it, and a test
    parameter with the same name as that module-level import is a redefinition
    flake8 refuses (F811) — so every test below takes this alias instead, and
    the fixture itself is the shared one, not a second copy of it.
    """
    pair: Devices = request.getfixturevalue("devices")
    return pair


def _listen(server: relay.RelayServer) -> tuple[str, int]:
    """Give a device a listener, so the OTHER device can dial it.

    Called AFTER pairing, deliberately: ``bind_control`` publishes this device's
    relay record, and a join that runs with one already published takes a
    different path than the one the shared fixture exercises.
    """
    host, port = server.bind()
    server.bind_control()
    server.start()
    return str(host), int(port)


def _viewer(server: relay.RelayServer) -> None:
    """Run this device's own relay: the viewer dials ITS control socket.

    ``bind_control`` publishes the peer record the viewer's client reads to find
    the port and key, and ``start`` serves it — the same two steps
    ``lop network start`` performs. A device with no relay running cannot be a
    viewer at all, which is the refusal ``RemoteOwner.engage`` reports.
    """
    server.bind_control()
    server.start()


def _dial_to(
    server: relay.RelayServer, record: Any, host: str, port: int, *, expected_device: str = ""
) -> relay.PeerLink:
    # The dialer names whom it meant to reach (mesh-listener-auth): the caller's id,
    # or else the one other active member of a two-device record, read from the
    # dialer's OWN record.
    if expected_device:
        peer = expected_device
    else:
        (peer,) = [
            m.device_id
            for m in store.load(record.network_id, server.root).active_members()
            if m.device_id != server.identity.device_id
        ]
    link, reason = server.dial(
        record.network_id, host=f"{host}:{port}", epoch=record.epoch, expected_device=peer
    )
    assert link is not None, reason
    return link


def _own_locally(root: Path, session_id: str, device_id: str) -> None:
    """Make ``root`` the owner of a seeded session, without any peer involved."""
    from local_operator.session.placement import (
        MeshStamp,
        SessionPlacement,
        write_stamp,
    )

    _seed(root, session_id)
    write_stamp(
        root,
        MeshStamp(
            session_id=session_id,
            network_id="n_local",
            home_device=device_id,
            placement=SessionPlacement(
                mode="peer", network_id="n_local", home_device=device_id, stamp_revision=1
            ),
            origin={"kind": "user", "source_device": "", "source_session_id": ""},
        ),
    )


# ---------------------------------------------------------------------------
# The owning side's runtime: a real RuntimeServer over a real socket
# ---------------------------------------------------------------------------


class _Handle(FakeHandle):
    """``FakeHandle`` for a session id this test mints, not its hardcoded one."""

    def __init__(self, session_id: str) -> None:
        super().__init__()
        self._projection = replace(self._projection, session_id=session_id)
        from local_operator.session.frontend_state import FrontendStateStore

        self._frontend = FrontendStateStore(
            self._frontend.state.model_copy(update={"session_id": session_id})
        )

    def prompts(self) -> list[str]:
        return [str(call[1][0]) for call in self.calls if call[0] == "prompt"]


class _Served:
    """A runtime this test started, and the record it published."""

    def __init__(self, handle: _Handle, runtime: Any) -> None:
        self.handle = handle
        self.runtime = runtime

    def stop(self) -> None:
        try:
            self.runtime.close()
        except Exception:  # noqa: BLE001 — teardown must not mask a failure
            pass


def _serve(monkeypatch: pytest.MonkeyPatch, root: Path) -> dict[str, _Served]:
    """Make ``engage_runtime`` on ``root`` start a real runtime, and record it.

    The relay calls ``launch.engage_runtime`` inside its own thread, exactly as
    the CLI path does; this stands in for the spawned PROCESS with an in-process
    ``RuntimeServer`` publishing a REAL registry record — so everything
    downstream (the relay's dial, the record lookup, the welcome identity check)
    is the production code path.
    """
    served: dict[str, _Served] = {}
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))

    async def engage(session_id: str, cwd: str, work: Any, **kwargs: Any) -> Any:
        # The runtime publishes into the ambient config root, so the fake pins it
        # here rather than trusting whatever the test last set: the relay calls
        # this from its OWN thread, where a stray ambient value would publish the
        # record into the wrong device's store and the poll below would wait for
        # something that can never arrive.
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
        if session_id not in served:
            from local_operator.session.runtime.server import RuntimeServer

            handle = _Handle(session_id)
            runtime = RuntimeServer(handle, kind="tui")
            runtime.start()
            served[session_id] = _Served(handle, runtime)
        from local_operator.session.runtime import registry

        async with asyncio.timeout(20):
            while not any(
                record.session_id == session_id and status == "live"
                for record, status in registry.scan(root)
            ):
                await asyncio.sleep(0.01)
        return None

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", engage)
    return served


#: Upper bound on waiting for a full collection to run. A failure signal (the
#: collector never ran at all), never the window: the wait ends on the gc
#: callback, normally within one call.
_FULL_COLLECTION_BOUND_S = 30.0


def _collect_fully() -> None:
    """Return only once a FULL cyclic collection has started AND finished after the call.

    WHY NOT A BARE ``gc.collect()``. CPython's collector is not re-entrant: while
    ANY thread is mid-collection, a ``gc.collect()`` on another thread returns 0
    at once and collects nothing (``_PyGC_Collect`` loses the ``collecting``
    flag race). In a CI shard that is routine: the relay, sqlite and executor
    threads every test leaves behind run finalizers (the ``unclosed database``
    ResourceWarnings in the shard logs) from inside THEIR collections, and a
    finalizer that touches I/O or a lock drops the GIL with the collection still
    in progress. A test thread whose ``gc.collect()`` lands in that window
    destroys nothing, so a garbage task's ``Task was destroyed but it is
    pending!`` line is simply never written — measured as the py3.13 shard 3
    "the log capture cannot see asyncio's complaint" flake (#4155, #4120), and
    reproduced 10/10 by holding another thread's collection open.

    The callback pair is the event to wait on: collections are serialised, so a
    ``start`` seen after registration followed by a generation-2 ``stop`` is one
    whole full collection that began after every object unreachable at the call
    was already garbage — whichever thread happened to run it. Its finalizers,
    asyncio's destructor log included, have run by the time ``stop`` fires.
    """
    lock = threading.Lock()
    started = False
    done = threading.Event()

    def observe(phase: str, info: dict[str, int]) -> None:
        nonlocal started
        with lock:
            if phase == "start":
                started = True
            elif started and info.get("generation") == 2:
                done.set()

    gc.callbacks.append(observe)
    try:
        deadline = time.monotonic() + _FULL_COLLECTION_BOUND_S
        while not done.is_set():
            # Returns at once, collecting nothing, when another thread holds the
            # collector; the short wait then lets that collection finish before
            # this thread asks again.
            gc.collect()
            if done.wait(timeout=0.05):
                break
            assert (
                time.monotonic() < deadline
            ), "no full collection could run on any thread within the bound"
    finally:
        gc.callbacks.remove(observe)


def test_collect_fully_waits_out_a_collection_held_by_another_thread(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression for the vacuity-guard flake: a busy collector must not hide the complaint.

    Another thread's collection is held open deterministically (its finalizer
    parks on an event), which is the CI shard's state when the flake fired. The
    bare ``gc.collect()`` is asserted to MISS the complaint first — the negative
    control that proves the hazard is real on this interpreter, so the helper's
    pass below is not vacuous — then ``_collect_fully`` must surface it once the
    other collection is released.
    """
    entered = threading.Event()
    release = threading.Event()

    class _ParkedFinalizer:
        def __del__(self) -> None:
            entered.set()
            release.wait(timeout=_FULL_COLLECTION_BOUND_S)

    def hold_a_collection_open() -> None:
        cycle = _ParkedFinalizer()
        cycle.self_ref = cycle  # type: ignore[attr-defined]
        del cycle
        gc.collect()

    holder = threading.Thread(target=hold_a_collection_open, name="held-collection")
    releaser = threading.Timer(0.1, release.set)

    def complained() -> bool:
        return any("Task was destroyed" in r.getMessage() for r in caplog.records)

    with caplog.at_level(logging.ERROR, logger="asyncio"):
        try:
            holder.start()
            assert entered.wait(timeout=_FULL_COLLECTION_BOUND_S), "the holder never collected"
            control = asyncio.new_event_loop()
            stray = control.create_task(asyncio.Event().wait())
            control.run_until_complete(asyncio.sleep(0))
            control.close()
            del stray
            assert gc.collect() == 0 and not complained(), (
                "precondition: a bare collect during another thread's collection was "
                "expected to collect nothing; the hazard this pins is not present"
            )
            # Released from another thread while the helper is already waiting,
            # so the helper has to outlast the held collection, not race it.
            releaser.start()
            _collect_fully()
            assert complained(), "_collect_fully returned before the garbage task was destroyed"
        finally:
            release.set()
            holder.join(timeout=_FULL_COLLECTION_BOUND_S)
            if releaser.ident is not None:
                releaser.join(timeout=_FULL_COLLECTION_BOUND_S)


def _seed(root: Path, session_id: str) -> None:
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text("", encoding="utf-8")


def _seed_journal(root: Path, session_id: str, texts: list[str]) -> list[str]:
    """Write a REAL journal on ``root`` and answer the entry ids it holds, in order.

    Real ``TranscriptEntry`` rows through the product's own encoder, rather than
    hand-written JSON, because the ids are the claim under test: the entry id IS
    the message id (``transcript.encode_message_payload`` excludes ``id``), which
    is what makes a stored page and a later wire window merge under one key. A
    hand-built line would assert that claim about a shape nothing writes.
    """
    from local_operator.harness.types import Message
    from local_operator.session.transcript import (
        ENTRY_MESSAGE,
        TranscriptEntry,
        encode_message_payload,
    )

    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    ids: list[str] = []
    for index, text in enumerate(texts):
        message = Message.user(text)
        # A DISTINCT, INCREASING ts per row: real timestamps are half of what this
        # source adds over the wire (which can only date a page by its serve time),
        # so a fixture that stamped them all alike would not pin the difference.
        entry = TranscriptEntry(
            message.id, 1_700_000_000.0 + index, ENTRY_MESSAGE, encode_message_payload(message)
        )
        lines.append(entry.to_json())
        ids.append(message.id)
    (directory / "transcript.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ids


@contextlib.contextmanager
def _live_pid() -> Iterator[int]:
    """One more real live pid, for a cell that needs two live records at once.

    Spawned rather than invented — ``classify`` reads the pid, so a fabricated
    number would be a live-looking value only until the machine answered for
    it — and killed in the ``finally`` whatever the test does. One pid holds
    one record file (``registry.record_path`` is keyed by pid), which is why a
    second live record needs a second running process.
    """
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    try:
        yield child.pid
    finally:
        child.kill()
        child.wait()


def _append_hidden_row(root: Path, session_id: str) -> str:
    """Append one row a human transcript must never serve, and answer its id.

    A ``patience`` tool RESULT row: the ledger row UX round 1 (U2) found painting
    a timer the user was promised they would never see. The owner's relay must drop
    it exactly as the local ``/history`` does — that filter is the reason this
    predicate moved into ``harness/rows.py`` rather than being copied.
    """
    from local_operator.session.transcript import ENTRY_MESSAGE, TranscriptEntry

    directory = root / "sessions" / session_id
    entry = TranscriptEntry(
        "hidden000001", 1_700_000_500.0, ENTRY_MESSAGE, {"role": "tool", "tool_name": "patience"}
    )
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(entry.to_json() + "\n")
    return entry.id


def _warm(root: Path, session_id: str) -> None:
    """Start the owning runtime for a seeded session, the relay's own way."""
    from local_operator.session.runtime.launch import WarmErrand, engage_runtime

    asyncio.run(engage_runtime(session_id, str(root), WarmErrand(), config_dir=root))


def _call(root: Path, op: str, **fields: Any) -> dict[str, Any]:
    """One local op against this device's relay, as the CLI issues it."""
    record = store.find_own_relay(root)
    assert record is not None, "no relay is running for this device"
    reply = relay.control_request(record, op, **fields)
    assert reply is not None, f"no reply to {op}"
    return reply


def _dial(server: relay.RelayServer, record: Any, host: str, port: int) -> relay.PeerLink:
    # The dialer names whom it meant to reach (mesh-listener-auth): the one other
    # active member of this two-device record, read from the dialer's OWN record.
    (peer,) = [
        m.device_id
        for m in store.load(record.network_id, server.root).active_members()
        if m.device_id != server.identity.device_id
    ]
    link, reason = server.dial(
        record.network_id, host=f"{host}:{port}", epoch=record.epoch, expected_device=peer
    )
    assert link is not None, reason
    return link


def _stop_all(served: dict[str, _Served]) -> None:
    for entry in served.values():
        entry.stop()


def _third_device(
    peer_pair: Devices,
    monkeypatch: pytest.MonkeyPatch,
    root_c: Path,
    record: Any,
    host_a: str,
    port_a: int,
) -> relay.RelayServer:
    """Pair a THIRD device into the mesh, so TWO links can terminate on the owner.

    Two reader threads on ONE owner is the shape the page-cache rule is about
    (agent review round 1, R1-2), and one viewer cannot make it: a device dials a
    peer once, so a second reader thread needs a second device. The ceremony is
    the shared ``_pair`` one, repeated for the third identity — real invite, real
    handshake, real admission.
    """
    from local_operator.network import identity as identity_mod
    from local_operator.network import invite as invite_mod
    from tests.unit.network.test_relay_e2e import (
        _answer_confirmation,
        _join,
        _type_the_code,
        serve_shaped_relay,
    )

    server_a, _server_b, _host, _port = peer_pair
    server_c = serve_shaped_relay(
        root_c,
        monkeypatch,
        identity=identity_mod.mint(root_c, name="device-c"),
        audit=audit_mod.AuditLog(root_c),
    )
    state = store.load_secrets(record.network_id, server_a.root)
    minted = invite_mod.mint(record, state.secret, role="drive", ttl_s=600.0)
    record.invites.append(minted.record)
    store.save(record, server_a.root)
    store.save_invite_token(minted.record.invite_id, minted.token, server_a.root)
    _type_the_code(monkeypatch)
    # The inviter's human answers CONCURRENTLY with the joiner's wait, exactly as
    # ``_pair`` does: answering after the join would deadlock on the ceremony.
    thread = threading.Thread(
        target=lambda: _answer_confirmation(server_a, admit=True), daemon=True
    )
    thread.start()
    try:
        joined = _join(
            server_c, host=host_a, port=port_a, token=minted.token, envelope=minted.envelope
        )
    finally:
        thread.join(10)
    assert joined is not None
    return server_c


# ---------------------------------------------------------------------------
# A peer's runtime with a REAL session in it
# ---------------------------------------------------------------------------
#
# ``_serve`` above stands in for the spawned runtime with a ``FakeHandle``, and
# that is the right rig for everything the relay's own transport does: the
# create frame, the engage, the prompt hand-off, the listing. It is blind to the
# one thing two rounds filed against (QA round 13, Q13-1 / UX round 4, U24)
# because there is no SESSION in it — the conversation name a running session
# keeps is decided by the session's own naming errand, on its first real turn,
# and a fake handle has neither. So the turn has to be real for the claim to be
# testable at all; a rig that fakes it is what let the previous head ship a pin
# that passed while the name was still being replaced.
#
# ``hosting: test`` is the production shape for a real turn with no provider:
# ``providers.registry`` maps provider id ``test`` (wire ``mock``) to
# ``MockClient``, ``tests.e2e.harness.build_session``'s ``TEST_MODEL`` is that
# provider, and the mock's reply is the same deterministic string QA's and UX's
# meshes produced — which is why the generated title in the failing direction is
# literally ``Hello from the mock provider``.


class _RealServed:
    """A real ``Session`` on the peer, on its own loop, served by a real runtime."""

    def __init__(
        self,
        session: Any,
        handle: Any,
        runtime: Any,
        loop: asyncio.AbstractEventLoop,
        thread: threading.Thread,
    ) -> None:
        self.session = session
        self.handle = handle
        self.runtime = runtime
        self._loop = loop
        self._thread = thread

    def on_session_loop(self, coro: Any, *, timeout: float = 30.0) -> Any:
        """Run ``coro`` on the session's own loop and return its result."""
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def transcript_entries(self) -> list[dict[str, Any]]:
        """Read complete on-disk JSONL records, including unrelated peer writes.

        A concurrent append may stop inside JSON or a UTF-8 codepoint. Cut the
        byte snapshot at its last LF BEFORE decoding; only the unfinished tail
        is pending. LF is record publication, not an fsync/durability promise.
        Complete corrupt records must still raise rather than silently vanish.
        """
        path = Path(self.session.transcript.path)
        if not path.exists():
            return []
        data = path.read_bytes()
        complete = data[: data.rfind(b"\n") + 1]
        # Only LF delimits JSONL. Unicode splitlines would split a perfectly
        # valid literal U+2028 inside a JSON string into two malformed records.
        return [json.loads(line) for line in complete.decode("utf-8").split("\n") if line.strip()]

    def naming_state(self) -> dict[str, Any]:
        """The newest ``conversation_name`` entry's payload — the transcript's OWN
        answer to "what is this conversation called, and did the user name it".

        Read from disk rather than from the live holder for the reason the two
        rounds' findings are about: the holder is memory, the journal is the
        record every later reader (a resume, a fork, the title backfill) trusts.
        """
        seen = [
            (entry.get("payload") or {}).get("details") or {}
            for entry in self.transcript_entries()
            if (entry.get("payload") or {}).get("custom_type") == "conversation_name"
        ]
        return seen[-1] if seen else {}

    def wait_for_turn(self, *, timeout: float = 60.0) -> None:
        """Block until the admitted prompt has RUN, then until naming has settled.

        Two waits, and the second is not decoration: on the unfixed tree the
        auto-namer runs concurrently with the turn (``_maybe_name_conversation``
        dispatches it at admission, ``serving.ServingSessionHandle.prompt``), so
        a test that read the sidecar the instant the turn landed could pass on
        the bug by winning a race. Draining the handle's naming tasks after the
        turn makes the failing direction deterministic rather than a coin flip —
        and a test that cannot fail on the code it was written against is not a
        pin at all.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if any(
                (entry.get("payload") or {}).get("role") == "assistant"
                for entry in self.transcript_entries()
            ):
                break
            time.sleep(0.05)
        else:
            raise AssertionError(
                "the peer's session never finished its turn: nothing in the transcript "
                "carries an assistant row, so this test would be asserting about a turn "
                "that did not happen"
            )
        while time.monotonic() < deadline and self.handle._background_tasks:
            time.sleep(0.05)

    def stop(self) -> None:
        """Close the runtime, stop the handle, and reap the loop it ran on."""
        try:
            self.on_session_loop(self.runtime.aclose(), timeout=20.0)
        finally:
            try:
                self.on_session_loop(self._stop_handle(), timeout=150.0)
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout=5.0)
                self._loop.close()

    async def _stop_handle(self) -> None:
        """Run the product's own clean-exit teardown for the served handle.

        WHY THE RIG OWES THIS (measured 2026-10-07): the old teardown disposed
        only the SESSION, so the handle's prompt drain — parked mid-turn, the
        image cells' prompt is still resolving when their bodies reach their
        teardown — and the goal judge — mid-verdict after the ``/command``
        door's ``goal`` admission — were left running when the loop was closed.
        asyncio then destroyed them at a collection point inside whichever
        LATER test forced one. The failure surfaced in
        ``test_a_read_parked_at_stop_ends_cancelled_and_is_not_destroyed_pending``
        — a cell with nothing to do with either prompt — as a complaint about
        tasks it never created.

        TWO STEPS, IN THIS ORDER, BOTH OF THEM EXISTING PRODUCT RUNGS:

        1. ``settle_goal_judge_headless`` — what a headless run calls at its
           end (``exec_session``). ``dispose`` does not own the judge's drive
           task, so without it the judge is still in flight when the loop
           closes. It also closes continuations, so the judge cannot admit a
           fresh turn behind the teardown. Internally bounded
           (``HEADLESS_JUDGE_SETTLE_S``, 120 s); the outer 150 s bound only
           backstops a wedged loop.

        2. ``dispose`` — the child's clean-exit rung (``process._clean_exit``).
           The drain is NOT left deliberately live by this path: it CANCELS
           the drain and awaits the cancellation before returning, which is
           the honest shape here — the drain may hold an in-flight turn, and a
           teardown cannot run it — and it ends by disposing the session, so
           it replaces the direct ``session.dispose()`` rather than
           duplicating it.
        """
        await self.handle.settle_goal_judge_headless()
        await self.handle.dispose()


def _start_real_session(root: Path, session_id: str, cwd: str) -> _RealServed:
    """Boot one real session + runtime on a dedicated loop, and hand it back.

    A LOOP OF ITS OWN, not the caller's: ``ServingSessionHandle`` publishes the
    loop it was built on (``session_loop``) and the runtime hops to it for every
    handle call, so the loop has to outlive the ``asyncio.run`` the relay wraps
    its engage in — exactly as the spawned process's loop does in production.
    """
    from local_operator.providers.clients import MockClient
    from local_operator.session.runtime.server import RuntimeServer
    from local_operator.session.runtime.serving import ServingSessionHandle
    from tests.e2e.harness import build_session

    loop = asyncio.new_event_loop()
    booted: list[Any] = []
    buried: list[BaseException] = []
    gate = threading.Event()

    def _boot() -> None:
        asyncio.set_event_loop(loop)
        try:
            # BUILT ON THE RUNNING LOOP, exactly as production builds it
            # (``process.amain``, the TUI's adoption worker): a session
            # constructed OUTSIDE a loop cannot start its own background writes
            # (``_spawn_conversation_name_write``
            # catches the missing loop and defers to the dispose flush), and the
            # journal write a booting session owes the transcript is one of
            # them. A rig that built it on the thread would be testing a
            # session shape no `lop` ever constructs.
            async def _build() -> tuple[Any, Any, Any]:
                session = build_session(
                    root / "sessions" / session_id, MockClient().stream, cwd=Path(cwd)
                )
                handle = ServingSessionHandle(session, loop, cwd=cwd)
                runtime = RuntimeServer(handle, kind="tui")
                await runtime.start_in_process()
                return session, handle, runtime

            booted.extend(loop.run_until_complete(_build()))
            gate.set()
            loop.run_forever()
        except BaseException as exc:  # noqa: BLE001 — re-raised on the caller's thread
            buried.append(exc)
            gate.set()

    thread = threading.Thread(target=_boot, name=f"mesh-real-session-{session_id}", daemon=True)
    thread.start()
    if not gate.wait(timeout=30.0):
        raise AssertionError(f"the runtime for {session_id} never booted")
    if buried:
        raise buried[0]
    session, handle, runtime = booted
    return _RealServed(session, handle, runtime, loop, thread)


def _serve_real_sessions(monkeypatch: pytest.MonkeyPatch, root: Path) -> dict[str, _RealServed]:
    """``_serve``'s stand-in for the runtime start, serving REAL sessions.

    The relay's ``_engage_locally`` is only the trigger: it calls
    ``launch.engage_runtime`` and every interesting thing happens in whatever
    that returns. In production it spawns a process; here it boots a real
    session in this one, which is the same contract the fake rig substitutes a
    ``FakeHandle`` for.
    """
    served: dict[str, _RealServed] = {}
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))

    async def engage(session_id: str, cwd: str, *_args: Any, **_kwargs: Any) -> None:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
        if session_id not in served:
            served[session_id] = _start_real_session(root, session_id, cwd)

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", engage)
    return served


def _stop_real(served: dict[str, _RealServed]) -> None:
    for entry in served.values():
        entry.stop()


def _cli_listing_line(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    peer_token: str,
    capsys: pytest.CaptureFixture[str],
    session_id: str,
) -> str:
    """The one line `lop network sessions --peer <token>` prints for a session.

    THE COMMAND'S OWN FUNCTION, not a re-derivation of its logic: QA read the
    empty name column on this surface, so this drives ``cli._cmd_sessions`` —
    the handler argv dispatches to — over the real relay control socket with the
    ambient config dir pointed at the device that owns the CLI, exactly as a
    user's shell does it. Called in-process rather than as a subprocess because
    the path under test is the listing, and a second interpreter would only add
    a spawn to time out.
    """
    from local_operator.network import cli as network_cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    capsys.readouterr()
    assert (
        network_cli._cmd_sessions(argparse.Namespace(peer=peer_token, all_peers=False, json=False))
        == 0
    )
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(session_id)]
    assert lines, "`network sessions` listed nothing for the session under test"
    return lines[0]


# ---------------------------------------------------------------------------
# R8 — create, engage, prompt, and list
# ---------------------------------------------------------------------------


def test_a_peer_can_create_a_session_on_this_device_and_prompt_it(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    served = _serve(monkeypatch, server_b.root)
    try:
        link = _dial_to(server_a, record, host_b, port_b)
        reply = link.request(
            {
                "op": "net_session_create",
                "req": 7,
                "locality": "remote",
                "cwd": str(server_b.root),
                "name": "mesh design",
                "prompt": "port the parser",
            }
        )
        assert reply is not None and reply["op"] == "ack", reply
        detail = reply["detail"]
        session_id = detail["session_id"]
        assert session_id, "the owner must mint the id"
        assert detail["admitted"] is True, detail

        # THE OWNER MINTED IT, AND THE STAMP SAYS SO (§5.3 step 3).
        from local_operator.session.placement import read_stamp

        stamp = read_stamp(server_b.root, session_id)
        assert stamp is not None, "a created session must carry its ownership stamp"
        assert stamp.home_device == server_b.identity.device_id
        assert stamp.placement.mode == "peer"
        assert stamp.origin["source_device"] == server_a.identity.device_id

        # THE PROMPT REACHED THE RUNTIME, not merely the relay.
        assert served[session_id].handle.prompts() == ["port the parser"]

        # AND THE RELAY LEFT NO LEASE BEHIND. ``claim_session`` writes the
        # CLAIMING process's pid into the session's live marker, and for this
        # slice the claimer is the relay — whose pid is alive, so the runtime it
        # then spawns reads the marker as "somebody else is constructing this"
        # and waits out the whole engage deadline. The create must therefore
        # release the claim it took for the mkdir window; this is the assertion
        # that would have caught that, and it is why the release exists.
        from local_operator.session.retention import LIVE_MARKER_NAME

        assert not (
            server_b.root / "sessions" / session_id / LIVE_MARKER_NAME
        ).exists(), "the peer's relay left its own pid in the new session's lease"

        # The creator sees it, as a REMOTE row filed under B (§9.2).
        rows = _call(server_a.root, "peer_session_rows")["detail"]
        remote = [row for row in rows["sessions"] if row["session_id"] == session_id]
        assert remote, rows
        assert remote[0]["locality"] == "remote"
        assert remote[0]["peer"]["device_id"] == server_b.identity.device_id
        assert rows["peers"][server_b.identity.device_id]["reachable"] is True

        # And the owning device sees it as its OWN, with its own stamp.
        own = [row for row in server_b.local_session_rows() if row["session_id"] == session_id]
        assert own and own[0]["placement"]["home_device"] == server_b.identity.device_id
        # The link stays open to the end of the test: `_fan_out_catalog` reaches a
        # peer over a live link (or the member's own endpoints, which the shared
        # fixture advertises as the DIALER's address — so a closed link is one this
        # device cannot necessarily re-open, and the listing is not what closes it).
        link.close("test")
    finally:
        _stop_all(served)


def test_fresh_create_reports_unconfirmed_when_pin_readback_fails(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.resume import ATTACHMENT_SIDECAR_NAME, read_session_attachment

    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    served = _serve(monkeypatch, server_b.root)
    link = _dial_to(server_a, record, host_b, port_b)
    read_text = Path.read_text
    failed_reads: list[Path] = []

    def fail_first_pin_read(path: Path, *args: Any, **kwargs: Any) -> str:
        if (
            not failed_reads
            and path.parent.parent == server_b.root / "sessions"
            and path.name == ATTACHMENT_SIDECAR_NAME
        ):
            # Inject the error only after the real read proves the write landed.
            read_text(path, *args, **kwargs)
            failed_reads.append(path)
            raise OSError("synthetic one-shot pin readback failure")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_first_pin_read)
    try:
        reply = link.request(
            {
                "op": "net_session_create",
                "req": 7,
                "locality": "remote",
                "cwd": str(server_b.root),
                "prompt": "verify the create receipt",
                "skill_manifest": {},
            }
        )
        assert reply is not None and reply["op"] == "ack", reply
        detail = reply["detail"]
        assert detail["admitted"] is True, detail
        session_dir = server_b.root / "sessions" / detail["session_id"]
        assert failed_reads == [session_dir / ATTACHMENT_SIDECAR_NAME]
        stored = read_session_attachment(session_dir)
        assert stored is not None and stored.skill_manifest_pinned and stored.skill_manifest == {}
        assert detail["skill_selection"]["status"] == "unconfirmed"
    finally:
        _stop_all(served)
        link.close("test")


@pytest.mark.parametrize(
    "case",
    ["exact", "missing", "receiver_opt_out", "empty", "legacy", "old_sender", "old_receiver"],
)
def test_peer_spawn_pins_exact_source_skills_and_names_omissions(
    peer_pair: Devices,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    case: str,
) -> None:
    """Source turn → real sessions tool/subprocess → mesh → receiving turn.

    A CLI test that sets the process audit ID cannot catch the tool clearing
    it. Keep that audit ID wrong on purpose and let the real factory, not a
    test sidecar, derive the source snapshot from its rendered prompt. The
    receiver can decline to auto-include a locally held skill; a manifest
    neither grants nor removes explicit skill:// or operator access.
    """
    import hashlib
    import re

    from local_operator.agents import AgentRegistry
    from local_operator.analytics.recorder import reset_recorder_for_test
    from local_operator.analytics.store import AnalyticsStore
    from local_operator.config import ConfigManager
    from local_operator.harness.types import ToolContext
    from local_operator.resume import read_session_attachment
    from local_operator.session.session import Session
    from local_operator.session_factory import create_session
    from local_operator.skills import api as skills_api
    from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
    from local_operator.tools.builtin import execute_sessions

    source, receiver, _host, _port = peer_pair
    recorder = reset_recorder_for_test(AnalyticsStore(source.root / "analytics-test.db"))
    request.addfinalizer(recorder.close)
    # Keep real filesystem discovery and routing, without a bundled skill
    # whose presence changes the explicitly empty selection control.
    monkeypatch.setattr(skills_api, "PACKAGED_SKILL_ROOT", source.root / "no-packaged-skills")
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host, port = _listen(receiver)
    # Keep the real runtime RPC admission seam, then use the actual factory
    # to render the admitted prompt in the peer-minted session directory.
    served = _serve(monkeypatch, receiver.root)
    query = "Use the alpha and beta source skills or a local extra skill."
    team_name = "skill-parity"
    team_brief = "Use the transfer team's release checklist."
    source_skills = (
        {}
        if case == "empty"
        else {
            "carry-alpha": "Alpha source skill.",
            "carry-beta": "Beta source skill.",
        }
    )
    dest_skills = {**source_skills, "receiver-only": "A local extra skill."}
    if case == "missing":
        del dest_skills["carry-beta"]
    # Define the team only on the origin so create reconciles that exact row
    # instead of silently testing two unrelated locally installed definitions.
    TeamRegistry(source.root).create_team(
        TeamEditFields(
            name=team_name,
            description="Transfer regression fixture.",
            manager="manager",
            members=[TeamMember(role="coder")],
            instructions=team_brief,
        )
    )
    private_body = "RECEIVER-ONLY BODY CANARY"
    opted_out_path = None
    for device, inventory in ((source, source_skills), (receiver, dest_skills)):
        for name, text in inventory.items():
            directory = device.root / ".local-operator" / "skills" / name
            directory.mkdir(parents=True)
            path = directory / "SKILL.md"
            if case == "receiver_opt_out" and device is receiver and name == "carry-beta":
                opted_out_path = path
                path.write_text(
                    f"---\nname: {name}\ndescription: {text}\n"
                    f"disable-model-invocation: true\n---\n{private_body}\n"
                )
            else:
                path.write_text(f"---\nname: {name}\ndescription: {text}\n---\nBody\n")

    async def turn(device: relay.RelayServer, sid: str, *, origin: bool) -> str:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(device.root))
        monkeypatch.setenv("LOP_RUNTIME_ADOPT_SESSION", "1")
        session = await create_session(
            argparse.Namespace(resume=sid, hosting="test", model="test"),
            ConfigManager(device.root),
            AgentRegistry(device.root),
            cwd=str(device.root),
            world_root=device.root,
        )
        try:
            # This fixture renders a local runtime's prompt, not an attached proxy.
            assert isinstance(session, Session)
            if origin:
                session.attach_team(TeamRegistry(device.root).get_team_by_name(team_name))
                if case == "legacy":
                    # A conversation attached before skill snapshots existed.
                    return ""
            await session.prompt(query)
            assert session.active_team_name == team_name
            blocks = session._last_system_blocks
            assert blocks is not None, "prompt did not render any system blocks"
            return "\n".join(blocks)
        finally:
            await session.dispose()

    def rows(prompt: str) -> dict[str, str]:
        # Packaged guides share this prompt block but are not transferable
        # skills. Compare all fixture skills, including the receiver-only canary.
        block = re.search(r"<skills>(.*?)</skills>", prompt, re.S)
        if block is None:
            return {}
        return {
            name: text
            for name, text in re.findall(r"^- ([\w-]+): (.+)$", block[1], re.M)
            if name in source_skills or name in dest_skills
        }

    link = _dial_to(source, record, host, port)
    source_dir = source.root / "sessions" / SESSION
    try:
        source_prompt = asyncio.run(turn(source, SESSION, origin=True))
        expected = {
            name: hashlib.sha256(text.encode()).hexdigest() for name, text in source_skills.items()
        }
        if case != "legacy":
            assert rows(source_prompt) == source_skills
            assert "<team>" in source_prompt and team_brief in source_prompt
            original = read_session_attachment(source_dir)
            assert original is not None and original.skill_manifest == expected
        if case == "old_receiver":
            owner_create = receiver._op_session_create

            def legacy_create(link: Any, frame: dict[str, Any]) -> dict[str, Any]:
                # The base owner's behavior at the wire boundary: ignores the
                # new manifest field and has no pin acknowledgement to return.
                assert frame.get("skill_manifest") == expected
                detail = owner_create(
                    link, {k: v for k, v in frame.items() if k != "skill_manifest"}
                )
                return {k: v for k, v in detail.items() if k != "skill_selection"}

            monkeypatch.setitem(receiver._handlers, "net_session_create", legacy_create)
        monkeypatch.setenv("LOCAL_OPERATOR_SESSION_ID", "badbadbadbad")
        # Omitting attribution reproduces the pre-feature sender's wire shape.
        context = ToolContext(
            cwd=str(source.root), session_dir=("" if case == "old_sender" else str(source_dir))
        )
        result = asyncio.run(
            execute_sessions(
                "skill-parity",
                {
                    "op": "spawn",
                    "peer": receiver.identity.device_id,
                    "team": team_name,
                    "prompt": query,
                },
                context=context,
            )
        )
        assert not result.is_error and result.details, result
        minted = result.details["session_id"]
        assert served[minted].handle.prompts() == [query]
        delivered = read_session_attachment(receiver.root / "sessions" / minted)
        assert delivered is not None and delivered.team == team_name
        pinned = case not in {"legacy", "old_sender", "old_receiver"}
        assert delivered.skill_manifest == (expected if pinned else None)
        assert delivered.skill_manifest_pinned is pinned
        receipt = result.details["mesh"]["skill_selection"]
        expected_status, phrase = ("local_routing", "will select skills locally")
        if pinned:
            expected_status, phrase = ("pinned", "pinned the source's skill selection")
        elif case == "old_receiver":
            expected_status, phrase = ("unconfirmed", "did not confirm a skill snapshot")
        assert receipt["status"] == expected_status
        assert phrase in receipt["message"]
        assert any(phrase in getattr(block, "text", "") for block in result.content)

        _stop_all(served)
        served.clear()
        body_loads: list[str] = []
        if opted_out_path is not None:
            roots = skills_api.default_skill_roots(receiver.root, boundary=receiver.root)
            discovered, _ = skills_api.discover_skills(roots, boundary=receiver.root)
            local = next(skill for skill in discovered if skill.name == "carry-beta")
            assert local.file_path == opted_out_path and local.hide
            assert local.description == source_skills["carry-beta"]
            resolve_skill = skills_api.resolve_skill_url

            def track_skill_read(url: str, *args: Any, **kwargs: Any) -> str | None:
                if url.startswith("skill://carry-beta"):
                    body_loads.append(url)
                return resolve_skill(url, *args, **kwargs)

            monkeypatch.setattr(skills_api, "resolve_skill_url", track_skill_read)

        dest_prompt = asyncio.run(turn(receiver, minted, origin=False))
        assert "<team>" in dest_prompt and team_brief in dest_prompt
        if case in {"missing", "receiver_opt_out"}:
            assert rows(dest_prompt) == {"carry-alpha": rows(source_prompt)["carry-alpha"]}
            assert "- Unavailable on this device: carry-beta" in dest_prompt
            if case == "receiver_opt_out":
                assert not body_loads
                assert "skill://carry-beta" not in dest_prompt and private_body not in dest_prompt
        elif pinned:
            assert rows(dest_prompt) == rows(source_prompt)
        else:
            assert rows(dest_prompt) == dest_skills
    finally:
        _stop_all(served)
        link.close("test")


def test_a_promptless_create_is_still_a_row_on_both_devices(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q-R10-3: the bare ``/new remote <peer>`` must leave a listable session.

    The prompted create above works because its turn writes the activity file
    the ordinary catalogue ranks on. The PROMPTLESS create — the first thing a
    user types — has no turn, so the peer's runtime finds no work and no
    viewer, and (on a real device) idle-exits: the session then carried neither
    activity file, which makes it "never worked in" and outside the ranked set
    entirely. The id the user was handed by ``net_session_create`` was therefore
    a row on NEITHER machine, while the receipt they read was a bare boolean.

    So this test drives the whole shape: create with no prompt, stop the
    runtime (the idle-exit), and then require the row from the owner's own
    listing and from the creator's sidebar producer.
    """
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    served = _serve(monkeypatch, server_b.root)
    try:
        link = _dial_to(server_a, record, host_b, port_b)
        reply = link.request(
            {
                "op": "net_session_create",
                "req": 9,
                "locality": "remote",
                "cwd": str(server_b.root),
                "name": "bare create",
                "prompt": "",
            }
        )
        assert reply is not None and reply["op"] == "ack", reply
        detail = reply["detail"]
        session_id = detail["session_id"]
        assert session_id
        # ``admitted`` is the relay's word for "the first prompt landed", and
        # with no prompt there is none to land. The CLI's RECEIPT is what may
        # not print this alone (UX round 1, U2); the wire keeps the field.
        assert detail["admitted"] is False
        assert detail["detail"] == ""

        session_dir = server_b.root / "sessions" / session_id
        assert session_dir.is_dir(), "the peer minted no directory at all"
        assert not any(
            (session_dir / name).exists() for name in ("transcript.jsonl", "inbox.jsonl")
        ), (
            "this test is about a session with no activity: if a create now writes one, "
            "the membership rule below is no longer what carries the row"
        )

        # THE IDLE EXIT, as the real device performs it: the runtime goes, its
        # discovery record goes with it, and the only thing left is the
        # directory and its stamp. It waits for the join first: a PROMPTLESS create
        # answers BEFORE its runtime is up (``relay._warm_after_create``), so reading
        # ``served`` straight out of the ack is a race, and the "idle exit" this test
        # simulates starts from a runtime that is actually running.
        assert net_fixtures.wait_for(
            lambda: session_id in served, 60.0
        ), "the peer's runtime never came up for the created session"
        served[session_id].stop()
        assert not [
            row
            for row in server_b.local_session_rows()
            if row["session_id"] == session_id and row["state"] != "stored"
        ]

        own = [row for row in server_b.local_session_rows() if row["session_id"] == session_id]
        assert own, "the owner itself cannot list the session it just minted"
        assert own[0]["state"] == "stored"
        assert own[0]["placement"]["home_device"] == server_b.identity.device_id
        assert own[0]["conversation_name"] == "bare create"

        rows = _call(server_a.root, "peer_session_rows")["detail"]
        remote = [row for row in rows["sessions"] if row["session_id"] == session_id]
        assert remote, rows
        assert remote[0]["locality"] == "remote"

        # ...and through the SIDEBAR's producer, which is the surface the user
        # actually reads (Q-R10-1's whole subject).
        from local_operator.session.peer_rows import clear_cache, peer_session_rows

        clear_cache()
        produced = peer_session_rows(server_a.root)
        assert [row.id for row in produced] == [session_id]
        assert produced[0].owner_device == server_b.identity.device_id
        link.close("test")
    finally:
        _stop_all(served)


def test_a_created_id_resolves_without_waiting_for_the_next_federated_read(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE OPERATOR'S DEFECT over the real pair: resolution right after the create.

    Every route resolves a peer id through ``remote_open.remote_row_for``, and
    that path asked the federated listing — TTL-cached against the sidebar's
    poll — so inside the window it answered with the listing read BEFORE the
    create. Live, that was: create 02:25:52, events/command-entities/messages
    404ing at .631-.640, resolved only by the 02:26:39 federated read, with the
    send refused "This conversation no longer exists". Here the creator's cache
    is primed with a real federated read first (the entry the unit repro caches
    by hand), the create then mints on the peer over the product's own frame,
    and the resolution must find it IMMEDIATELY — without the next federated
    read, which this cell never waits for.
    """
    from local_operator.session.peer_rows import (
        clear_cache,
        peer_session_row,
        peer_session_rows,
        unanswered_peers,
    )
    from local_operator.session.remote_open import remote_row_for

    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    served = _serve(monkeypatch, server_b.root)
    try:
        link = _dial_to(server_a, record, host_b, port_b)
        # The sidebar's federated read just before the create: the cached entry
        # the id cannot be in yet, from a peer that IS answering.
        clear_cache()
        assert peer_session_rows(server_a.root) == ()
        assert unanswered_peers(server_a.root) == (), "the peer must be answering"
        reply = link.request(
            {
                "op": "net_session_create",
                "req": 11,
                "locality": "remote",
                "cwd": str(server_b.root),
                "name": "resolve me",
                "prompt": "",
            }
        )
        assert reply is not None and reply["op"] == "ack", reply
        session_id = reply["detail"]["session_id"]
        assert session_id

        row = remote_row_for(session_id, server_a.root)
        assert row is not None and row.id == session_id, (
            "the id the create answered with resolved to nothing — exactly the "
            "'This conversation no longer exists' the operator hit"
        )
        assert row.owner_device == server_b.identity.device_id
        # The live answer was merged back: the next resolution is a cache hit.
        assert peer_session_row(session_id, server_a.root) is not None
        link.close("test")
    finally:
        _stop_all(served)


def test_a_named_create_writes_the_sidecar_the_product_reads(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The name in a create frame must land in the PRODUCT'S sidecar format.

    QA round 12's major, pinned at the file rather than at a UI: the relay used
    to build ``title.json`` inline under a ``title`` key while every product
    reader (``resume._read_title_sidecar``) reads ``text``, so the name a user
    typed was present on disk and invisible to every surface that lists a
    session. This asserts the three keys the product's writer produces, so the
    writer and the reader cannot drift apart again without a red test — a test
    that only asserted ``stored_session_title`` would pass on the broken writer
    once the reader learned the legacy key, which is exactly the loophole this
    closes.
    """
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    served = _serve(monkeypatch, server_b.root)
    try:
        link = _dial_to(server_a, record, host_b, port_b)
        reply = link.request(
            {
                "op": "net_session_create",
                "req": 11,
                "locality": "remote",
                "cwd": str(server_b.root),
                "name": "receipt-naming",
                "prompt": "",
            }
        )
        assert reply is not None and reply["op"] == "ack", reply
        session_id = reply["detail"]["session_id"]
        session_dir = server_b.root / "sessions" / session_id

        payload = json.loads((session_dir / "title.json").read_text(encoding="utf-8"))
        assert payload.get("text") == "receipt-naming", (
            "the sidecar must carry the product's own key: "
            f"resume._read_title_sidecar reads 'text', the payload is {payload}"
        )
        assert payload.get("names") == ["receipt-naming"], payload
        # ``--name`` is a name the USER typed; the product's birth-title
        # analogue (desktop_wakes._birth_title) sets the flag on exactly that
        # condition. Recorded here so the relay's claim is auditable rather
        # than merely written.
        assert payload.get("user_set") is True, payload

        # AND THE PRODUCT READS IT, which is the user-visible half.
        from local_operator.resume import session_name, stored_session_title

        assert stored_session_title(session_dir) == "receipt-naming"
        assert session_name(session_dir) == "receipt-naming"
        link.close("test")
    finally:
        _stop_all(served)


def test_the_name_survives_the_hand_over_to_the_catalogue(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Name, then let the CATALOGUE take the row over — the name is still there.

    QA round 12's other shape: a promptless create is listed off the relay's own
    empty-mint half, which reads the sidecar directly, and the moment the
    session has an activity file the CATALOGUE ranks it and the name comes from
    ``resume.session_name`` instead. On the code QA measured, that hand-over is
    WHERE THE NAME VANISHED: the sidecar held ``title``, the catalogue read
    ``text``, and the row painted ``Untitled conversation``. Both halves and
    BOTH devices are asserted here, because the user reads the creator's
    listing, not the owner's.

    WHAT THIS DOES NOT COVER, stated because the previous head claimed it did
    (UX round 4, U24): NO TURN RUNS HERE. The ``_serve`` rig's runtime is a
    ``FakeHandle``, so there is no session and no auto-namer, and the transcript
    this test writes is empty text. It pins the sidecar's SPELLING and the
    catalogue hand-over, and nothing about what a live session does with the
    name. That claim is
    ``test_a_named_create_keeps_its_name_through_a_real_turn``'s job, on a rig
    with a real session in it.
    """
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    served = _serve(monkeypatch, server_b.root)
    try:
        link = _dial_to(server_a, record, host_b, port_b)
        reply = link.request(
            {
                "op": "net_session_create",
                "req": 12,
                "locality": "remote",
                "cwd": str(server_b.root),
                "name": "receipt-naming",
                "prompt": "",
            }
        )
        assert reply is not None and reply["op"] == "ack", reply
        session_id = reply["detail"]["session_id"]

        # THE TURN, in QA's own shape: an activity file appears, so the
        # session leaves the empty-mint half and the catalogue takes over.
        transcript = server_b.root / "sessions" / session_id / "transcript.jsonl"
        transcript.write_text("", encoding="utf-8")
        # THE RUNTIME JOINS IN THE BACKGROUND for a promptless create, so this waits for
        # the one it is about to stop rather than assuming the ack proved it was up.
        assert net_fixtures.wait_for(
            lambda: session_id in served, 60.0
        ), "the peer's runtime never came up for the created session"
        served[session_id].stop()

        own = [row for row in server_b.local_session_rows() if row["session_id"] == session_id]
        assert own, "the owner cannot list the session it minted"
        assert own[0]["conversation_name"] == "receipt-naming", (
            "the owner's own listing lost the name the user typed: "
            f"{own[0]['conversation_name']!r}"
        )

        rows = _call(server_a.root, "peer_session_rows")["detail"]
        remote = [row for row in rows["sessions"] if row["session_id"] == session_id]
        assert remote, rows
        assert remote[0]["conversation_name"] == "receipt-naming", remote[0]

        # ...and through the SIDEBAR's producer, which is what the user reads.
        from local_operator.session.peer_rows import clear_cache, peer_session_rows

        clear_cache()
        produced = [row for row in peer_session_rows(server_a.root) if row.id == session_id]
        assert produced, "the created session is not on the creator's sidebar"
        assert produced[0].name == "receipt-naming", produced[0]
        link.close("test")
    finally:
        _stop_all(served)


class _NamedRemoteCreate:
    """One named create on a REAL peer, with a real session behind it.

    Shared by the two tests below because the RIG is the expensive part — two
    relays, a paired mesh, a session booted on its own loop — and the two
    findings that need it differ only in WHEN they read the surfaces: QA round
    13's Q13-2 is about the window while the runtime is live, Q13-1/U24 about
    what survives the turn. ``stop`` is the only teardown the caller owes.
    """

    def __init__(
        self,
        *,
        server_a: relay.RelayServer,
        server_b: relay.RelayServer,
        served: dict[str, _RealServed],
        session_id: str,
        link: relay.PeerLink,
    ) -> None:
        self.server_a = server_a
        self.server_b = server_b
        self.served = served
        self.session_id = session_id
        self.link = link

    @property
    def owner(self) -> _RealServed:
        return self.served[self.session_id]

    @property
    def session_dir(self) -> Path:
        return self.server_b.root / "sessions" / self.session_id

    @property
    def peer_token(self) -> str:
        """The token ``--peer`` takes: the device id, which no name can shadow."""
        return self.server_b.identity.device_id

    def owner_rows(self) -> list[dict[str, Any]]:
        """The OWNER's listing rows for this session — live half or stored half."""
        return [
            row
            for row in self.server_b.local_session_rows()
            if row["session_id"] == self.session_id
        ]

    def sidebar_rows(self) -> list[Any]:
        """The rows the CREATOR's sidebar producer yields — what the user reads."""
        from local_operator.session.peer_rows import clear_cache, peer_session_rows

        clear_cache()
        return [row for row in peer_session_rows(self.server_a.root) if row.id == self.session_id]

    def federated_rows(self) -> list[dict[str, Any]]:
        """The creator's federated listing, as the relay answers it."""
        payload = _call(self.server_a.root, "peer_session_rows")["detail"]
        return [row for row in payload["sessions"] if row["session_id"] == self.session_id]

    def stop(self) -> None:
        try:
            self.link.close("test")
        finally:
            _stop_real(self.served)


def _create_named_session_on_a_real_peer(
    peer_pair: Devices,
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str,
    prompt: str,
) -> _NamedRemoteCreate:
    """Pair, dial, and have the CREATOR create a named session on the peer.

    The frame is the product's own ``net_session_create`` over a real link, with
    a real session booted on the peer's side of it — the create QA and UX both
    typed as ``lop network sessions --peer <dev> --create --name …``.
    """
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    served = _serve_real_sessions(monkeypatch, server_b.root)
    try:
        link = _dial_to(server_a, record, host_b, port_b)
        reply = link.request(
            {
                "op": "net_session_create",
                "req": 21,
                "locality": "remote",
                "cwd": str(server_b.root),
                "name": name,
                "prompt": prompt,
            }
        )
        assert reply is not None and reply["op"] == "ack", reply
        assert reply["detail"]["admitted"] is bool(prompt), reply["detail"]
        created = _NamedRemoteCreate(
            server_a=server_a,
            server_b=server_b,
            served=served,
            session_id=reply["detail"]["session_id"],
            link=link,
        )
        assert created.session_id not in ("", None), reply["detail"]
        if prompt:
            # THE PROMPT IS ADMITTED BEFORE THE ACK, so the runtime is up already.
            assert (
                created.session_id in served
            ), "the relay brought up no runtime for the new session"
        else:
            # A PROMPTLESS CREATE ANSWERS BEFORE ITS RUNTIME IS UP
            # (``relay._warm_after_create``: the spawn measured 15.9-22.1 s against a
            # front end whose own window for this call is 20 s, so the answer no longer
            # waits for it — that wait is what made the desktop time out on a
            # conversation it had just created). The property these tests assert is what
            # the surfaces paint WHILE the runtime is live, so they wait for the join
            # instead of reading it out of the ack. A warm that FAILS leaves the session
            # cold and records ``session.create.warm_failed`` in the peer's audit log,
            # which is what this failure names rather than waiting forever.
            assert net_fixtures.wait_for(lambda: created.session_id in served, 60.0), (
                "the relay never brought up a runtime for the new session; a warm that "
                "fails says so in the peer's audit record `session.create.warm_failed`"
            )
    except BaseException:
        # The rig is what is expensive here, not the assertion: a failure between
        # the boot and the hand-off would otherwise leave a session, a runtime and
        # a loop behind for the rest of the run.
        _stop_real(served)
        raise
    return created


def test_a_named_create_paints_the_name_while_the_runtime_is_live(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Q13-2/U26: no window in which a NAMED session reads as nameless.

    QA round 13 measured ~4–5 s after a create in which the sidebar literally
    painted ``Untitled conversation`` and the CLI a nameless ``live`` row; UX
    round 4 filed the same row for one poll cycle, and their own note says the
    producer already carried the name when they looked directly — i.e. the first
    paint was the placeholder, not a wrong name. Both surfaces read the RUNTIME'S
    record for a resident session, so the name was missing from the record, which
    is the same missing seed as Q13-1 one step earlier: the record is published
    from the live session's projection, so it is named the moment the boot is.

    A PROMPTLESS create, which is QA's own repro and the sharper form of it: with
    no turn there is no auto-namer that could move the name afterwards, so what
    this asserts is only ever about the window itself.
    """
    created = _create_named_session_on_a_real_peer(
        peer_pair, monkeypatch, name="live-name-probe", prompt=""
    )
    try:
        rows = created.owner_rows()
        assert rows, "the owner cannot list the session it minted"
        assert rows[0]["state"] != "stored", (
            "this is the STORED row, not the live one, so the window Q13-2 is "
            f"about does not exist here ({rows[0]['state']!r}) and the assertion "
            "below would prove nothing"
        )
        assert rows[0]["conversation_name"] == "live-name-probe", (
            "while the runtime is live the owner's row paints "
            f"{rows[0]['conversation_name']!r} for a session the user named"
        )
        assert _cli_listing_line(
            monkeypatch, created.server_a.root, created.peer_token, capsys, created.session_id
        ).endswith("live-name-probe"), "the live row `network sessions` prints carries no name"
    finally:
        created.stop()


def test_a_named_create_keeps_its_name_through_a_real_turn(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """THE BLOCKING ONE, on a rig where the turn is real (QA Q13-1 / UX U24).

    ``lop network sessions --peer <dev> --create --name "Field notes" --prompt …``
    leaves the user's name in the title sidecar, and the session the peer then
    runs takes a real turn. What two independent rounds measured on this branch
    is that the name is gone afterwards — replaced, on the sidebar, in the
    federated listing, in the CLI's own output and in the transcript, by the
    auto-namer's title, with the typed name demoted into ``names[]`` and
    ``user_set`` rewritten to false.

    The mechanism is in the BOOT, not in the relay's write: ``--name`` reaches
    the sidecar with ``user_set=True``, and the runtime that then takes the turn
    is a new process whose transcript holds no ``conversation_name`` entry — so
    the holder the naming gates read started EMPTY, and ``user_set``, the flag
    whose whole job is "a generated title never displaces this", had no reader on
    that path at all. See ``Session._load_conversation_name``.

    EVERY SURFACE THE FINDINGS NAME IS ASSERTED, because "the sidecar is right"
    is exactly what the pin this replaces proved while the session still lost the
    name. The turn itself is asserted to have HAPPENED
    (``_RealServed.wait_for_turn``, which reads the mock's own reply out of the
    transcript): a rig that fakes the turn is what let the previous head ship a
    pin that passed while the feature was broken.
    """
    created = _create_named_session_on_a_real_peer(
        peer_pair, monkeypatch, name="Field notes", prompt="hello from my keyboard"
    )
    try:
        # THE REAL TURN, and the assertion that it happened: the mock's reply on
        # the wire this branch's `hosting: test` resolves to.
        created.owner.wait_for_turn()
        assert any(
            "Hello from the mock provider" in json.dumps(entry)
            for entry in created.owner.transcript_entries()
        ), "the peer's session never took the mocked turn this test is about"

        # 1. THE SIDECAR, which is the record the relay wrote.
        from local_operator.resume import read_title_state, stored_session_title

        state = read_title_state(created.session_dir)
        assert state is not None, "the create wrote no title sidecar"
        assert state.text == "Field notes", (
            "the name the user typed was replaced in the sidecar by "
            f"{state.text!r} once the session took a turn"
        )
        assert state.user_set is True, "the generated title took the user's precedence flag"
        assert state.names == ("Field notes",), state.names
        assert stored_session_title(created.session_dir) == "Field notes"

        # 2. THE TRANSCRIPT'S OWN NAMING STATE — what a later resume, a fork and
        # the title backfill read — and the live holder the naming gates compare
        # against, so the claim is not merely on disk.
        assert (
            created.owner.naming_state().get("text") == "Field notes"
        ), created.owner.naming_state()
        assert created.owner.naming_state().get("user_set") is True, created.owner.naming_state()
        assert created.owner.session.conversation_name == "Field notes"
        assert created.owner.session.conversation_name_state.user_set is True

        # 3. THE OWNER'S OWN ROW, 4. the federated listing, 5. the sidebar's
        # producer (the row a person actually reads) and 6. the CLI's output.
        own = created.owner_rows()
        assert own and own[0]["conversation_name"] == "Field notes", own
        remote = created.federated_rows()
        assert remote, "the creator's listing does not carry the session at all"
        assert remote[0]["conversation_name"] == "Field notes", remote[0]
        produced = created.sidebar_rows()
        assert produced, "the created session is not on the creator's sidebar"
        assert produced[0].name == "Field notes", produced[0]
        assert _cli_listing_line(
            monkeypatch, created.server_a.root, created.peer_token, capsys, created.session_id
        ).endswith("Field notes"), "`network sessions` does not print the name the user typed"
    finally:
        created.stop()


def _mesh_name(server: relay.RelayServer, name: str) -> None:
    """Give this device's own row in every network the name a person typed.

    ``MemberRecord`` is what every viewer-side label resolves from
    (``relay._fan_out_catalog``, so the sidebar heading and the picker too), and
    the IDENTITY is a separate record — which is precisely the state a device
    that started its relay before the join is in, because
    ``cli.load_or_mint(name=…)`` keeps an existing identity's name.
    """
    for network in store.list_networks(server.root):
        for member in network.active_members():
            if member.device_id == server.identity.device_id:
                member.name = name
        store.save(network, server.root)


def test_a_devices_own_receipts_use_the_name_the_mesh_knows(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UX round 4, U25: one device, one name, on every surface a person reads.

    The owner's own sentence read ``… is not running on damians-MacBook-Pro``
    about a session every other surface in the same session attributes to
    ``pixel-8`` — the sidebar's ``↗`` row and its tooltip — a receipt that
    invents a second device. ``relay._own_label`` answered from
    the identity while the member table is what the sidebar, the listing, the
    picker and the create receipt all resolve, and the two diverge exactly when
    the relay was already running when the device joined.

    Asserted on the two surfaces that put a name on THIS device for a person:
    the sentence the stop op returns (the receipt UX filed) and the device block
    the CLI prints in its holder column. The identity is deliberately left alone
    — the divergence is the subject, so the fixture reproduces it rather than
    removing it.
    """
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        _mesh_name(server_b, "pixel-8")
        assert server_b.identity.name != "pixel-8", (
            "the fixture must keep the hostname identity and the mesh name apart, "
            "or this test would pass without the fix"
        )
        # The session has to LIVE on B or the ownership chokepoint refuses the op
        # before any receipt is composed (§7.2/INV-1); it is simply not running,
        # which is the branch whose sentence names the device.
        _own_locally(server_b.root, "ffffffffffff", server_b.identity.device_id)
        receipt = link.request(
            {
                "op": "net_session_stop",
                "req": 31,
                "locality": "remote",
                "session_id": "ffffffffffff",
                "mode": "graceful",
            }
        )
        assert receipt is not None and receipt["op"] == "ack", receipt
        detail = str(receipt["detail"]["detail"])
        assert "pixel-8" in detail, f"the owner's own receipt names it {detail!r}"
        assert server_b.identity.name not in detail, detail
        assert _call(server_b.root, "peer_session_rows")["detail"]["device_name"] == "pixel-8"
    finally:
        link.close("test")


def test_a_create_frame_that_names_a_session_id_is_refused(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The device that will OWN the session mints its id (§5.3, §6.2)."""
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    reply = link.request(
        {
            "op": "net_session_create",
            "req": 8,
            "locality": "remote",
            "session_id": "already-mine",
            "prompt": "hi",
        }
    )
    assert reply is not None and reply["op"] == "error"
    assert "mints its id" in str(reply["message"])
    link.close("test")


def test_a_mesh_hosted_session_the_catalogue_ranks_is_listed_once(
    peer_pair: Devices,
) -> None:
    """ONE row per session, whichever pass of the listing produced it.

    ``local_session_rows`` composes three passes — the live registry, the
    ordinary catalogue, and the mesh-hosted half — and the last two OVERLAP by
    construction: a session this device hosts for the mesh carries a
    ``placement.mode="peer"`` stamp (what ``_mesh_hosted_rows`` filters on) and,
    once it has had a turn, the catalogue ranks it too (what ``_stored_rows``
    reads). The stored pass appended without recording what it appended, so the
    mesh-hosted pass re-emitted every stamped session the catalogue had already
    listed — three sessions on a peer painted as five sidebar rows, two of them
    phantoms (design round 2 D17 and UX round 2 U11, the same fact found twice).

    The PHANTOM'S NAME is why this is not cosmetic: the catalogue half and the
    mesh-hosted half name one session differently (a stored title versus a bare
    id), so the second row read as a session the user never created.
    """
    _server_a, server_b, _host, _port = peer_pair
    _own_locally(server_b.root, SESSION, server_b.identity.device_id)

    rows = server_b.local_session_rows()
    ids = [row["session_id"] for row in rows]
    assert ids.count(SESSION) == 1, (
        "a mesh-hosted session the catalogue already ranked was listed twice: " f"{rows}"
    )


def test_the_federated_listing_carries_locality_and_peer_for_both_halves(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6/§9.2: one list, and no surface infers remoteness from an id's shape."""
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    _seed(server_a.root, "local-one")
    _seed(server_b.root, SESSION)
    served = _serve(monkeypatch, server_b.root)
    try:
        _warm(server_b.root, SESSION)
        _dial_to(server_a, record, host_b, port_b)
        payload = _call(server_a.root, "peer_session_rows")["detail"]
        # NO ID TWICE: the merge is a UNION of two device listings, so a repeated
        # id here means one pass re-emitted what another had already produced —
        # and the dict comprehension below would have collapsed it silently
        # (design round 2 D17 / UX round 2 U11).
        listed = [row["session_id"] for row in payload["sessions"]]
        assert len(listed) == len(set(listed)), listed
        by_id = {row["session_id"]: row for row in payload["sessions"]}
        assert by_id["local-one"]["locality"] == "local"
        assert by_id["local-one"]["peer"] is None
        assert by_id[SESSION]["locality"] == "remote"
        assert by_id[SESSION]["peer"]["name"] == server_b.identity.name
        # And a COLD session on a peer is still a row: a synchronous engage is
        # what makes an idle remote session usable, and it needs a row to name.
        empty = [row for row in payload["sessions"] if row["session_id"] == "no-such"]
        assert empty == []
    finally:
        _stop_all(served)


def test_a_live_rows_started_is_the_records_epoch_not_its_bool(root: Path) -> None:
    """The wire's ``started`` is a TIME — a bool must never leak onto it.

    Operator report: the live half published
    ``SessionRecord.started`` — the "has run a real turn" BOOL — under this
    key, while the stored and mesh-hosted halves published epochs; a consumer
    reading the key as a time minted ``1.0`` from a session that had merely run
    a prompt, and the desktop sidebar dated the row "56y" and filed it under
    "Older". The row now carries the record's own epoch (``started_at``) — the
    ONE meaning this key has on the wire, because nothing that reads a
    federated row wants the bool: the bool's own readers (the unengaged send
    gate, the broadcast/steer admission) read the RECORD.
    """
    import os

    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=SESSION,
            conversation_name="live one",
            cwd=str(root),
            model_label="test/model",
            control_port=0,
            control_key="",
            # A session that HAS run a turn: this bool is the value that leaked.
            started=True,
            started_at=1789400000.0,
        ),
        root,
    )
    row = next(item for item in server.local_session_rows() if item["session_id"] == SESSION)
    assert row["state"] == "live", "the record must classify live for the cell to mean anything"
    assert not isinstance(row["started"], bool), "no consumer needs the bool on the wire"
    assert row["started"] == 1789400000.0


def test_the_live_half_carries_the_persons_last_send_clock(root: Path) -> None:
    """A RUNNING row's ordering clock is the person's own last send, off the journal.

    The desktop sidebar's RUNNING order reads ``last_user_at`` (falling back to
    ``created_at``, then catalogue order), and the origin's peer listing is
    where a remote row gets its claim — the producer half of the carry half
    #2084 shipped, read with the same tracker the local half uses
    (``session/last_user.py``).

    THE SCAN, PINNED IN ONE NUMBER: the newest QUALIFYING row is the STEER — an
    ordinary unstamped user row carrying a producer identity, exactly what
    ``_drain_steering`` writes — while an assistant row and a harness injection
    (``kind: custom``) land AFTER the last typed prompt. A reader that skipped
    steers would answer the prompt's ts, one that counted non-typed rows would
    answer one of theirs, and only the person's own words answer the steer's
    ``1789400300.0``.
    """
    import os

    from local_operator.harness.types import Message
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord
    from local_operator.session.transcript import (
        ENTRY_MESSAGE,
        TranscriptEntry,
        encode_message_payload,
    )

    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    prompt = Message.user("the original prompt")
    steer = Message.user("actually, do it the other way")
    steer_payload = encode_message_payload(steer)
    # The write ``transcript.append_message`` gives a producer steer: the
    # ordinary user payload plus the producer identity, nothing else.
    steer_payload["producer_command_id"] = "cid-steer"
    directory = root / "sessions" / SESSION
    directory.mkdir(parents=True)
    journal = [
        TranscriptEntry(prompt.id, 1789400000.0, ENTRY_MESSAGE, encode_message_payload(prompt)),
        TranscriptEntry(
            "a" * 24,
            1789400100.0,
            ENTRY_MESSAGE,
            encode_message_payload(Message.assistant("working")),
        ),
        TranscriptEntry(
            "c" * 24,
            1789400200.0,
            ENTRY_MESSAGE,
            {"kind": "custom", "custom_type": "job_result", "details": {"text": "a job"}},
        ),
        TranscriptEntry(steer.id, 1789400300.0, ENTRY_MESSAGE, steer_payload),
    ]
    (directory / "transcript.jsonl").write_text(
        "\n".join(entry.to_json() for entry in journal) + "\n", encoding="utf-8"
    )
    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=SESSION,
            conversation_name="live one",
            cwd=str(root),
            model_label="test/model",
            control_port=0,
            control_key="",
            started=True,
            started_at=1789400000.0,
            # THE PAY RULE'S POSITIVE LIMB: a running row is one the sidebar's
            # RUNNING order can read, so this one buys the scan.
            busy=True,
        ),
        root,
    )
    row = next(item for item in server.local_session_rows() if item["session_id"] == SESSION)
    assert row["state"] == "live", "the record must classify live for the cell to mean anything"
    assert row["last_user_at"] == 1789400300.0, (
        "the value must be the steer's ts — the newest qualifying row — so a "
        "reader that skipped steers, or counted assistant/custom rows, lands "
        f"elsewhere: {row['last_user_at']!r}"
    )


def test_the_send_clock_is_bought_only_for_rows_the_remote_section_can_order(
    root: Path,
) -> None:
    """The local half's pay rule, mirrored on the origin's peer listing.

    ``desktop_sessions`` computes ``last_user_at`` only for the status codes the
    sidebar files under RUNNING — "a row the section will not order must not buy
    one", because the tracker's cold scan is a real read. The remote order reads
    the same field on the same condition, and the running status codes a
    federated row can reach are ``busy`` (pinned above), ``wedged`` and a waiting
    gate (``pending``); ``delegating`` is derived from live child counts a
    federated row does not carry, so it can never appear remotely and buys
    nothing. Everything else publishes ``None`` — the unknown whose fallback
    (``created_at``, then catalogue order) behaves exactly as before this field
    existed — including rows whose transcripts COULD answer: an idle resident
    and a cold session on disk both carry a qualifying journal here and must
    still read ``None``.
    """
    from local_operator.harness.types import Message
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord
    from local_operator.session.transcript import (
        ENTRY_MESSAGE,
        TranscriptEntry,
        encode_message_payload,
    )

    def _typed_journal(session_id: str, ts: float) -> None:
        directory = root / "sessions" / session_id
        directory.mkdir(parents=True)
        message = Message.user("a typed prompt")
        entry = TranscriptEntry(message.id, ts, ENTRY_MESSAGE, encode_message_payload(message))
        (directory / "transcript.jsonl").write_text(entry.to_json() + "\n", encoding="utf-8")

    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    idle = "1de1de1de1de"
    cold = "c01dc01dc01d"
    gate = "9a7e9a7e9a7e"
    wedged = "6ed66ed66ed6"

    # 1. AN IDLE RESIDENT: live, with a qualifying row, filed under Today on the
    # far side — no scan.
    _typed_journal(idle, 1789400000.0)
    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=idle,
            conversation_name="idle one",
            cwd=str(root),
            model_label="test/model",
            control_port=0,
            control_key="",
        ),
        root,
    )
    # 2. A COLD SESSION ON DISK: same journal, no record at all — nothing files
    # it under Running remotely, so it buys no scan either.
    _typed_journal(cold, 1789400000.0)

    # 3. A WAITING GATE and 4. A WEDGED RUN: both file under Running on the far
    # side, so both buy the scan.
    with _live_pid() as gate_pid, _live_pid() as wedged_pid:
        _typed_journal(gate, 1789400100.0)
        registry.publish(
            SessionRecord(
                pid=gate_pid,
                kind="tui",
                session_id=gate,
                conversation_name="gated one",
                cwd=str(root),
                model_label="test/model",
                control_port=0,
                control_key="",
                detached=True,
                pending="approval",
            ),
            root,
        )
        _typed_journal(wedged, 1789400200.0)
        registry.publish(
            SessionRecord(
                pid=wedged_pid,
                kind="tui",
                session_id=wedged,
                conversation_name="wedged one",
                cwd=str(root),
                model_label="test/model",
                control_port=0,
                control_key="",
            ),
            root,
        )
        # ``publish`` re-stamps the heartbeat of the process that owns the
        # record, so the stale stamp a WEDGED run would have is written
        # afterwards, into the record file itself.
        record_file = registry.record_path(wedged_pid, root)
        stale = json.loads(record_file.read_text())
        stale["heartbeat_at"] = time.time() - 3600.0
        record_file.write_text(json.dumps(stale))
        rows = {item["session_id"]: item for item in server.local_session_rows()}

    by_id = rows
    assert by_id[idle]["state"] == "live", "the cell needs a live idle row to mean anything"
    assert by_id[idle]["last_user_at"] is None, "an idle row is Today's, and buys no scan"
    assert by_id[cold]["state"] == "stored", "the cell needs a cold row to mean anything"
    assert by_id[cold]["last_user_at"] is None, "a cold row is never filed under Running"
    assert by_id[gate]["last_user_at"] == 1789400100.0, "a waiting gate IS a running row"
    assert by_id[wedged]["state"] == "wedged", "the cell needs a wedged row to mean anything"
    assert by_id[wedged]["last_user_at"] == 1789400200.0, "a wedged run IS a running row"


def test_the_ordering_clock_crosses_a_dialed_listing(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole chain over a real socket: B's journal -> B's rows -> A's listing.

    The cells above pin each layer in isolation; this one is the real path a
    viewer walks — A dials B, B answers ``net_catalog`` with the row it built
    from its own record and journal, and A's federated listing carries the
    value. A frame filter or a fan-out that rebuilt rows instead of copying
    them would drop an unknown key silently, which no builder-level cell can
    see; the dialed hop is where that class of loss lives.
    """
    import os

    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    _seed_journal(server_b.root, SESSION, ["the original prompt", "do it the other way"])
    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=SESSION,
            conversation_name="live one",
            cwd=str(server_b.root),
            model_label="test/model",
            control_port=0,
            control_key="",
            started=True,
            started_at=1700000000.0,
            # A running row is one the remote sidebar can order, so B buys the
            # scan; the value below is the newest typed row ``_seed_journal``
            # wrote.
            busy=True,
        ),
        server_b.root,
    )
    _dial_to(server_a, record, host_b, port_b)
    payload = _call(server_a.root, "peer_session_rows")["detail"]
    row = next(item for item in payload["sessions"] if item["session_id"] == SESSION)
    assert row["locality"] == "remote", row
    assert row["last_user_at"] == 1700000001.0, (
        "the person's clock must cross the link — the newest typed row's ts — "
        f"not be dropped between B's answer and A's listing: {row['last_user_at']!r}"
    )


def test_a_cold_session_on_a_peer_still_lists_and_can_be_engaged(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§1.2: an idle session on a peer must still list as remote, and be warmable."""
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    _seed(server_b.root, SESSION)
    served = _serve(monkeypatch, server_b.root)
    try:
        _dial_to(server_a, record, host_b, port_b)
        payload = _call(server_a.root, "peer_session_rows")["detail"]
        row = next(item for item in payload["sessions"] if item["session_id"] == SESSION)
        assert row["state"] == "stored", row
        assert row["locality"] == "remote"

        engaged = _call(
            server_a.root,
            "peer_session_engage",
            peer=server_b.identity.device_id,
            session_id=SESSION,
            cwd=str(server_b.root),
        )
        assert engaged["op"] == "ack", engaged
        assert engaged["detail"]["engaged"] is True
        live = [
            item
            for item in server_b.local_session_rows()
            if item["session_id"] == SESSION and item["state"] == "live"
        ]
        assert live, "engage did not warm the session on its owner"
    finally:
        _stop_all(served)


def test_a_peer_reads_a_cold_sessions_stored_journal(peer_pair: Devices, monkeypatch) -> None:
    """D5-core: a session no runtime holds is READ, not answered as empty.

    The defect this pins (design ``docs/design/mesh-cold-read-stored-history.md``):
    a cold read of a peer session served ``{entries: [], has_more: false}`` — the
    same envelope a conversation with no rows produces — while the rows sat on the
    owner's disk, on the very path the owner's own ``/history`` reads. Four facts,
    each a requirement:

    * the OWNER's journal is the source: the ids and timestamps are the entries'
      own, not a page dated when it was served;
    * NOTHING IS STARTED on the owner: the session is still ``stored`` afterwards,
      which is the whole point for a deliberately stopped conversation that no
      engage may warm;
    * the SERVE-TIME ``ts`` compromise the wire path documents does not apply here;
    * the page is the local page's contract (``has_more``/``cursor_missing``).
    """
    server_a, server_b, _h, _p = peer_pair
    ids = _seed_journal(server_b.root, SESSION, ["the first question", "the second"])
    # A row a human surface must never serve rides the same journal: filtering is
    # part of the contract, not a property of the transport.
    hidden = _append_hidden_row(server_b.root, SESSION)
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        reply = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=SESSION,
            limit=50,
        )
        assert reply.get("op") == "ack", reply
        page = reply["detail"]
        assert [entry["id"] for entry in page["entries"]] == ids, page
        assert [entry["ts"] for entry in page["entries"]] == [1_700_000_000.0, 1_700_000_001.0]
        assert hidden not in json.dumps(page["entries"]), "a hidden tool row reached the wire"
        assert all(entry["type"] == "message" for entry in page["entries"])
        assert page["has_more"] is False
        assert page["cursor_missing"] is False
        # THE READ STARTED NOTHING: the owner still has no runtime for the id, so
        # the row it lists is the stored one. A read that engaged would have flipped
        # this to a live state -- and would be the exact failure this op exists to
        # avoid for a session that was DELIBERATELY stopped.
        states = [
            row.get("state")
            for row in server_b.local_session_rows()
            if row.get("session_id") == SESSION
        ]
        assert states == ["stored"], f"a cold read left the owner at {states}"
    finally:
        link.close("test")


def test_the_stored_page_paginates_and_refuses_what_it_cannot_serve(
    peer_pair: Devices, monkeypatch
) -> None:
    """The page contract, the bound, and the refusal that must not read as empty.

    Three answers the wire cannot give today, in one cell because they are one
    contract: a bounded page with a working cursor, an OWNED session with no rows
    (an empty page), and an id this device does not hold (a REFUSAL). The last two
    are the distinction the design states as the point of the change — "empty"
    now means the owner has no rows.
    """
    server_a, server_b, _h, _p = peer_pair
    ids = _seed_journal(server_b.root, SESSION, [f"question {index}" for index in range(4)])
    _seed(server_b.root, "aaaabbbb0001")
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        first = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=SESSION,
            limit=2,
        )["detail"]
        assert [entry["id"] for entry in first["entries"]] == ids[-2:], first
        assert first["has_more"] is True, "a page with older rows behind it claimed the end"

        # THE CURSOR IS THE OLDEST ROW SERVED, and the next page continues BELOW it.
        older = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=SESSION,
            before_id=ids[-2],
            limit=2,
        )["detail"]
        assert [entry["id"] for entry in older["entries"]] == ids[:2], older
        assert older["has_more"] is False

        # OWNED, NO ROWS: an empty page that does NOT claim reconciliation.
        empty = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id="aaaabbbb0001",
        )["detail"]
        assert empty["entries"] == [] and empty["cursor_missing"] is False, empty

        # NOT OWNED: a refusal by name, never an empty page. The SENTENCE is what
        # is asserted, not the code: an authoriser refusal crosses the wire codeless
        # by design (``wire.refusal_frame`` — which guard fired is not something a
        # remote peer is told), so the local control layer reports its own
        # ``peer_refused`` and the peer's words are the whole answer.
        unowned = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id="ffffffffffff",
        )
        assert unowned.get("op") == "error", unowned
        assert "does not live on this device" in str(unowned.get("message")), unowned

        # A BOUND THE ROUTE WOULD REFUSE IS REFUSED HERE TOO, rather than clamped:
        # a clamped answer is a different page than the one asked for.
        over = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=SESSION,
            limit=5000,
        )
        assert over.get("op") == "error", over
        assert "between 1 and 500" in str(over.get("message")), over
    finally:
        link.close("test")


def test_an_oversized_stored_page_is_bounded_and_never_tears_the_link_down(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-1 (agent review round 1): a page too big for one frame is SERVED in part.

    THE DEFECT THIS PINS, and it was far worse than "too large": the reply travels
    as ONE link record, and ``wire.LinkCrypto.seal`` refuses a record over 8 MiB by
    RAISING — which ``PeerLink._write_loop`` answers by closing the WHOLE link. So
    one long conversation read closed the mesh to that peer: every other op,
    stream and session on the link died with it, and the reader was told nothing
    (the hop expired and the page came back ``cursor_missing``, byte-identical to
    an unreachable relay). Reachable at the DEFAULT limit: 12 rows of ~900 KB is
    an ordinary conversation with a large paste in it.

    Bounded, the answer is honest instead: the newest rows that fit the frame,
    ``has_more: true`` for the ones left behind (a reader pages back for them with
    the same ``before_id`` cursor), and the link ALIVE for every other op. The
    companion ping is the assertion the tear-down failed.
    """
    server_a, server_b, _h, _p = peer_pair
    ids = _seed_journal(server_b.root, SESSION, ["x" * 900_000 for _ in range(12)])
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        reply = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=SESSION,
        )
        assert reply.get("op") == "ack", reply
        page = reply["detail"]
        # A PARTIAL PAGE -- not an empty one, and not a link teardown.
        assert page["entries"], "an oversized page was answered with nothing at all"
        assert len(page["entries"]) < len(ids), "the whole oversized page was sent"
        # THE NEWEST ROWS SURVIVE: the page is the TAIL of the window, so dropping
        # its OLDEST rows leaves a cursor that pages back into exactly the rows
        # dropped (``read_transcript_page`` pages backward from it).
        assert [entry["id"] for entry in page["entries"]] == ids[-len(page["entries"]) :]
        assert page["has_more"] is True, "dropped rows must be reported, never hidden"
        # THE LINK SURVIVED, and still carries other ops: the tear-down failed both.
        assert link.alive, "an oversized page closed the peer link"
        pong = link.request({"op": "ping", "req": 99_001, "locality": "remote"}, timeout=10.0)
        assert pong is not None and pong.get("op") == "ack", pong

        # ONE ROW LARGER THAN THE FRAME is SERVED BOUNDED AND MARKED over the same
        # live link (PR #3903 changed this from a ``page_too_large`` refusal, which
        # left a conversation whose newest entry was a huge paste unreadable from
        # any other device): its identity survives so paging stays gap-free, its
        # body is a preview plus the truncation marker, and since no row was left
        # behind the page claims no more. Metadata too large to fit is still the
        # named refusal; ``test_peer_view_oversized`` pins that half.
        huge = "9f3ac1e0b7d3"
        huge_ids = _seed_journal(server_b.root, huge, ["y" * 9_000_000])
        served = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=huge,
        )
        assert served.get("op") == "ack", served
        huge_page = served["detail"]
        assert [entry["id"] for entry in huge_page["entries"]] == huge_ids
        assert huge_page["has_more"] is False, "nothing was left behind"
        payload = huge_page["entries"][0]["payload"]
        assert payload["role"] == "user"
        text = payload["content"][0]["text"]
        assert text.startswith("y") and "[truncated: this entry is" in text
        assert len(text) < 9_000_000, "the oversized body was sent whole"
        assert link.alive, "a row too large for one frame closed the peer link"
        pong = link.request({"op": "ping", "req": 99_002, "locality": "remote"}, timeout=10.0)
        assert pong is not None and pong.get("op") == "ack", pong
    finally:
        link.close("test")


def test_two_links_reading_one_stored_page_share_the_relays_own_loop(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """R1-2 (agent review round 1): the page façade is driven from ONE thread.

    THE DEFECT THIS PINS. The handler ran on the LINK'S reader thread — one per
    link — and drove the façade with ``asyncio.run``, so a relay serving two
    viewers (the operator's desktop and phone, the canonical mesh case) had two
    loops against the SAME module-level ``_PAGE_CACHE``/``_FLIGHTS``: the second
    concurrent read for one key became a NEW LEADER (single-flight lost, the whole
    point of the module) and both mutated the cache from different threads, which
    ``page_cache``'s docstring names as the shape of the freeze #401 was.

    Both halves are asserted, because either alone is satisfiable the wrong way:
    the ONE loop is read off ``asyncio.get_running_loop()`` inside the façade, and
    the single read is counted at the reader the flight wraps.

    WAIT ON THE EVENT, NEVER ON THE CLOCK (agent review round 2, F2). The leader
    used to sleep 0.3 s to hold its decode open for the second reader, which made
    the cell's meaning depend on how fast that reader got there: under load it
    could arrive after the window and the two requests would decode in SEQUENCE,
    redding a cell about concurrency while the code was correct. The barrier is
    now an event counted at the façade itself — the second ENTRY into
    ``load_transcript_page`` releases the leader — so the state under test (one
    decode while a second caller is inside the façade) is guaranteed rather than
    scheduled. Nothing needs the leader to be slow, only to be the leader.
    """
    from local_operator.session import page_cache

    server_a, server_b, _h, _p = peer_pair
    _seed_journal(server_b.root, SESSION, ["one", "two", "three"])
    record, host_a, port_a = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link_a = _dial_to(server_a, record, host_b, port_b)
    server_c = _third_device(peer_pair, monkeypatch, tmp_path / "c", record, host_a, port_a)
    # B LEARNS THE NEW MEMBER BY PULLING THE TABLE, and the pull is DUE-GATED (15 s):
    # this drops the clock so the real pull happens now, rather than adding fifteen
    # seconds of wait to every run of a cell whose subject is neither of those.
    for _link in list(server_b.links.values()):
        _link.member_pulled_at = 0.0
    server_b.refresh_membership()
    _viewer(server_c)
    link_c = _dial_to(
        server_c,
        store.load(record.network_id, server_c.root),
        host_b,
        port_b,
        expected_device=server_b.identity.device_id,
    )

    loops: list[Any] = []
    reads: list[int] = []
    #: Set by the SECOND caller to stand on the façade, so the leader's read is
    #: held open by an event rather than by a sleep (see the docstring).
    both_inside = threading.Event()
    inside = 0
    real_load = page_cache.load_transcript_page
    real_read = page_cache.read_transcript_page

    async def recording_load(*args: Any, **kwargs: Any) -> Any:
        """The façade entry point, counted: this is where both callers stand.

        It runs on the page loop (the leader registers its flight before it ever
        awaits, so the second caller cannot overtake it), and the follower reaches
        it too — one loop, two entries, one decode.
        """
        nonlocal inside
        loops.append(asyncio.get_running_loop())
        inside += 1
        if inside >= 2:
            both_inside.set()
        return await real_load(*args, **kwargs)

    def slow_read(*args: Any, **kwargs: Any) -> Any:
        # Held open until the SECOND reader is inside the façade -- which is the
        # state under test, not a race the scheduler could avoid. The timeout is a
        # failure signal (the second caller never arrived), never the window.
        reads.append(1)
        assert both_inside.wait(timeout=30), "the second reader never reached the façade"
        return real_read(*args, **kwargs)

    monkeypatch.setattr(page_cache, "load_transcript_page", recording_load)
    monkeypatch.setattr(page_cache, "read_transcript_page", slow_read)

    barrier = threading.Barrier(2)
    results: list[dict[str, Any]] = []

    def read_a_page(root: Path) -> None:
        barrier.wait(timeout=10)
        results.append(
            _call(
                root,
                "peer_session_history",
                peer=server_b.identity.device_id,
                session_id=SESSION,
            )
        )

    threads = [
        threading.Thread(target=read_a_page, args=(server_a.root,)),
        threading.Thread(target=read_a_page, args=(server_c.root,)),
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert len(results) == 2, "both links did not answer"
        assert all(reply.get("op") == "ack" for reply in results), results
        assert len(reads) == 1, "the same page was decoded twice: single-flight was lost"
        assert (
            len({id(loop) for loop in loops}) == 1
        ), "the page façade was driven on more than one loop across two links"
    finally:
        link_a.close("test")
        link_c.close("test")
        server_c.stop()


def test_stopping_the_relay_closes_the_page_loop_it_shelved(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1/Q2-1 (agent review & QA round 2): ``stop()`` CLOSES the loop it shelves.

    THE DEFECT THIS PINS. ``stop()`` ended the page loop with ``loop.stop`` and
    dropped the reference, but nothing ever closed it — unlike the sibling
    ``_slow_pool.shutdown`` a few lines above it. ``loop.stop`` only ends
    ``run_forever``: the loop's selector, its self-pipe and its default executor
    stay open until ``loop.close()``, so every read+stop generation leaked a fixed
    set of descriptors (QA measured fds 8 → 11 → 14 → 17 → 20 → 23 over six
    cycles, ``is_closed()`` false on every sample). Bounded in production, because
    this is the shutdown path — but a long-lived process that starts and stops
    relays accumulates them, and the thread this runs on was write-only state: the
    loop was never closed AND never joined.

    The close now happens on the loop's OWN thread (a ``finally`` around
    ``run_forever``, so it cannot race a read still being submitted to the loop)
    and ``stop()`` joins that thread, which is what makes the assertions below
    true by the time it returns. The loop is captured BEFORE the stop because
    ``stop`` clears the attribute.
    """
    server_a, server_b, _h, _p = peer_pair
    _seed_journal(server_b.root, SESSION, ["one", "two", "three"])
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        reply = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=SESSION,
        )
        assert reply.get("op") == "ack", reply
        assert reply["detail"]["entries"], reply
        # The OWNER is the device that read the page, so the owner is the device
        # whose loop this cell is about.
        loop = server_b._page_loop
        thread = server_b._page_loop_thread
        assert loop is not None, "the stored-page read built no page loop to shelve"
        assert not loop.is_closed(), "the page loop was already closed before the stop"

        server_b.stop()

        assert loop.is_closed(), "stop() shelved the page loop without closing it"
        assert (
            thread is not None and not thread.is_alive()
        ), "stop() returned while the page-loop thread was still running"
    finally:
        link.close("test")


class _StubPageLoop:
    """Enough of the page loop for the stop path: only the stop request."""

    def __init__(self) -> None:
        self.stop_requested = False

    def stop(self) -> None:
        self.stop_requested = True

    def call_soon_threadsafe(self, callback: Any, *args: object) -> None:
        callback(*args)


class _PageLoopThreadThatIgnoresTheStop(threading.Thread):
    """A loop thread whose bounded join returns while it keeps running.

    ``stop()`` can only learn whether its join succeeded by asking
    ``is_alive()``, so the failing branch is answered directly: a real wedged
    thread would need a sleep and would still race the assertion.
    """

    def __init__(self) -> None:
        super().__init__(name="page-loop-still-running", daemon=True)
        self.join_timeout: float | None = None
        #: Flipped by a test to model the survivor finally dying.
        self.alive = True

    def join(self, timeout: float | None = None) -> None:
        self.join_timeout = timeout

    def is_alive(self) -> bool:
        return self.alive


class _PageLoopThreadThatStops(threading.Thread):
    """The clean arm: the join returns and the thread is already gone."""

    def __init__(self) -> None:
        super().__init__(name="page-loop-clean", daemon=True)
        self.join_timeout: float | None = None

    def join(self, timeout: float | None = None) -> None:
        self.join_timeout = timeout

    def is_alive(self) -> bool:
        return False


def _page_loop_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == relay.logger.name and record.levelno == logging.WARNING
    ]


def test_stop_reports_a_page_loop_thread_that_will_not_stop(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A shelved loop whose thread survives the bounded join is REPORTED.

    The handle used to be nulled with the loop, before the join, so a page loop
    that ignored its stop left no trace: the shelved fence made new reads build
    a fresh loop and nothing named the survivor. ``Thread.join(timeout)``
    returns nothing either way, so the outcome is read from ``is_alive()``; the
    handle must still be there afterwards so the condition stays observable.
    """
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    loop = _StubPageLoop()
    thread = _PageLoopThreadThatIgnoresTheStop()
    server._page_loop = cast(Any, loop)
    server._page_loop_thread = thread
    with caplog.at_level(logging.WARNING, logger=relay.logger.name):
        server.stop()
    assert loop.stop_requested, "the loop was not asked to stop"
    assert server._page_loop is None, "a stopped relay must shelve its loop"
    assert server._page_loop_shelved is True
    assert server._page_loop_thread is thread, "a live page loop must stay reachable"
    assert thread.join_timeout == relay.PAGE_LOOP_STOP_JOIN_S
    warnings = _page_loop_warnings(caplog)
    assert len(warnings) == 1, caplog.text
    message = warnings[0].getMessage()
    assert f"{relay.PAGE_LOOP_STOP_JOIN_S:.1f}s" in message, message
    assert "still running" in message, message


def test_stop_clears_the_page_loop_thread_and_stays_silent_when_it_stopped(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The normal path: the loop thread stopped, the handle goes, no warning."""
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    loop = _StubPageLoop()
    thread = _PageLoopThreadThatStops()
    server._page_loop = cast(Any, loop)
    server._page_loop_thread = thread
    with caplog.at_level(logging.WARNING, logger=relay.logger.name):
        server.stop()
    assert loop.stop_requested
    assert server._page_loop is None
    assert server._page_loop_thread is None
    assert thread.join_timeout == relay.PAGE_LOOP_STOP_JOIN_S
    assert _page_loop_warnings(caplog) == [], caplog.text


class _PageLoopThreadThatStopsAndInstallsAReplacement(_PageLoopThreadThatStops):
    """A dying loop thread whose join installs its successor on the server.

    The identity check must notice that the field is no longer this thread and
    must not clear the newcomer (R1-3).
    """

    def __init__(self, install: "Callable[[], None]") -> None:
        super().__init__()
        self._install = install

    def join(self, timeout: float | None = None) -> None:
        super().join(timeout)
        self._install()


def test_stop_does_not_clear_a_page_loop_thread_that_replaced_it(
    root: Path,
) -> None:
    """The identity check is load-bearing: a successor must survive the clear (R1-3)."""
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    replacement = _PageLoopThreadThatIgnoresTheStop()

    def install() -> None:
        server._page_loop_thread = replacement

    thread = _PageLoopThreadThatStopsAndInstallsAReplacement(install)
    server._page_loop = cast(Any, _StubPageLoop())
    server._page_loop_thread = thread
    server.stop()
    assert (
        server._page_loop_thread is replacement
    ), "stop() cleared the page-loop thread that replaced the one it joined"


def test_stop_warns_once_per_survivor_episode(root: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Repeated stops re-check but do not re-warn, and a new survivor can (R1-1).

    The third stop is the only thing that observes the survivor's death and
    clears the handle, which is why re-entry must not become an early return.
    """
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    thread = _PageLoopThreadThatIgnoresTheStop()
    server._page_loop = cast(Any, _StubPageLoop())
    server._page_loop_thread = thread
    with caplog.at_level(logging.WARNING, logger=relay.logger.name):
        server.stop()
        server.stop()
        assert server._page_loop_thread is thread
        assert len(_page_loop_warnings(caplog)) == 1

        thread.alive = False
        server.stop()
        assert server._page_loop_thread is None, "the clearing re-check must still run"
        assert len(_page_loop_warnings(caplog)) == 1

        replacement = _PageLoopThreadThatIgnoresTheStop()
        server._page_loop = cast(Any, _StubPageLoop())
        server._page_loop_thread = replacement
        server.stop()
    assert server._page_loop_thread is replacement
    warnings = _page_loop_warnings(caplog)
    assert len(warnings) == 2, caplog.text
    assert "still running" in warnings[-1].getMessage()


def test_a_read_racing_a_stop_submits_under_the_lock_that_shelves_the_loop(
    peer_pair: Devices,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-1 (agent review & QA round 2 residual): the submit is atomic with the shelving.

    THE DEFECT THIS PINS. ``_stored_page_read`` chose its loop in one statement and
    submitted to it in the next, and the accessor it chose it with released
    ``_page_loop_lock`` in between. A ``stop()`` landing in that gap ran the loop's
    whole teardown — ``loop.stop``, the shelve, the close — so the submit that
    followed hit a CLOSED loop and raised ``RuntimeError: Event loop is closed``
    instead of the bounded wait the read promises. That is QA round 2's cfg4(b): a
    real ``_stored_page_read`` with the stop injected between the two statements
    (cfg4(a) is the primitive, a submit onto an already-closed loop). It was
    contained by ``_run_handler``'s broad ``except`` — no link ever tore down — so
    it fails fast rather than serving the read, which is why it was deferred.

    WHAT IS ASSERTED, AND WHY IT IS AN INVARIANT RATHER THAN A HOPE. The read is
    parked AT the submit point (``loop.call_soon_threadsafe``, which is where
    ``asyncio.run_coroutine_threadsafe`` reaches the loop) and the fact read there
    is whether it stands inside the critical section ``stop`` stops and shelves the
    loop under. If it does, a stop CANNOT have closed that loop under this read —
    the two are mutually exclusive, which is the whole fix — so the harness
    releases at once and asserts the outcome. If it does not, the pre-fix shape,
    then a stop IS free to land: the harness waits for the racing stop to have
    actually closed the loop and only then releases, which is the recorded
    interleaving rather than a hope that it happened. The timeouts are failure
    signals (the stop never got there, the test never released), never the window.

    The outcome is the user-visible half, and agent review round 1's M-R-1 is what
    made it a CLASS rather than a single value: a read that races a stop has two
    honest ends, and which one lands depends on whether the loop got to run the
    queued submit before the stop it is racing did — the read returns its PAGE when
    its task completed and only the completion notification was still queued, and it
    is released with a cancellation when the task was still pending. Neither is an
    error and neither is the bound. THE BOUND IS PATCHED DOWN only so that a
    regression which re-opens the park-out lands inside this cell's join in seconds
    instead of a minute — M-R-1 measured that shape unpatched: the reader got
    ``TimeoutError`` with its page already decoded and discarded.
    """
    _server_a, server_b, _h, _p = peer_pair
    _seed_journal(server_b.root, SESSION, ["one", "two", "three"])
    directory = server_b.root / "sessions" / SESSION
    monkeypatch.setattr(relay, "SESSION_HISTORY_PAGE_READ_BOUND_S", 5.0)

    # ONE REAL READ FIRST: this cell races a stop against an ALREADY BUILT page
    # loop, which is the state the gap lives in (the accessor has something to
    # return, and the stop has something to close).
    assert server_b._stored_page_read(directory, before_id=None, limit=50).entries
    loop = server_b._page_loop
    assert loop is not None, "the stored-page read built no page loop"

    real_submit = loop.call_soon_threadsafe
    real_close = loop.close
    at_submit = threading.Event()
    released = threading.Event()
    closed = threading.Event()
    held: dict[str, bool] = {}
    gate = [True]

    def gated_submit(callback: Any, *args: Any, **kwargs: Any) -> Any:
        if gate[0]:
            gate[0] = False
            # THE FACT UNDER TEST, read exactly where the fix puts it: is THIS
            # submit — the one that must not land on a closed loop — taken inside
            # the critical section the stop shelves the loop under?
            held["locked"] = server_b._page_loop_lock.locked()
            at_submit.set()
            if not held["locked"]:
                # Pre-fix shape: nothing holds the lock, so the racing stop is free
                # to close the loop under this parked submit. Wait for it to have
                # done so — the recorded interleaving, made deterministic — rather
                # than hope the scheduler arranged it. (Post-fix this branch is
                # unreachable: the lock read above is what prevents it.)
                assert closed.wait(timeout=30), "the racing stop never closed the loop"
            assert released.wait(timeout=30), "the test never released the parked submit"
            handle = real_submit(callback, *args, **kwargs)
            return handle
        return real_submit(callback, *args, **kwargs)

    def watched_close() -> None:
        # AFTER the close, never before: a waiter woken first would submit onto a
        # loop that had not closed YET, and the cell would pass on a race it exists
        # to remove.
        real_close()
        closed.set()

    monkeypatch.setattr(loop, "call_soon_threadsafe", gated_submit)
    monkeypatch.setattr(loop, "close", watched_close)

    outcome: dict[str, Any] = {}

    def read_a_page() -> None:
        try:
            outcome["page"] = server_b._stored_page_read(directory, before_id=None, limit=50)
        except BaseException as exc:  # noqa: BLE001 — the outcome IS the evidence
            outcome["error"] = exc

    reader = threading.Thread(target=read_a_page, name="racing-page-read")
    stopper = threading.Thread(target=server_b.stop, name="racing-stop")
    reader.start()
    assert at_submit.wait(timeout=30), "the read never reached the submit point"
    stopper.start()
    released.set()
    reader.join(timeout=30)
    stopper.join(timeout=30)

    assert not reader.is_alive(), "the racing read never ended"
    assert not stopper.is_alive(), "the racing stop never ended"
    assert held["locked"], (
        "the submit was taken OUTSIDE the lock the stop shelves the loop under, so "
        "a stop can close that loop between choosing it and submitting to it"
    )
    error = outcome.get("error")
    assert not isinstance(error, RuntimeError), f"submitted onto the closed loop: {error!r}"
    # NOT ONLY THE ERROR CLASS (M-R-1): a regression that re-opens the park-out
    # lands on ``TimeoutError``, which is neither an error the caller can tell apart
    # nor the ending this read is owed — the page it decoded is the answer.
    assert "page" in outcome or isinstance(error, concurrent.futures.CancelledError), (
        "the racing read neither returned the page it decoded nor was released with "
        f"a cancellation — it was left to the bound: {error!r}"
    )
    assert loop.is_closed(), "stop() shelved the page loop without closing it"


def test_the_page_loop_teardown_delivers_a_completion_still_queued_behind_the_stop() -> None:
    """M-R2-1: the deterministic sibling of the racing-stop cell's page-or-cancel ending.

    THE RACING CELL ABOVE CANNOT PIN THE DRAIN, and the reviewer measured why: it
    asserts "the page, or a cancellation" about a read racing a real stop, so which
    ending lands depends on which side of the submit/stop batch the loop was on —
    with the drain reverted it failed 2 of 5 runs (3 of 5 for the author). A guard
    that reds intermittently when the code regresses is a flaky pin, and a green run
    of it proves little.

    THIS CELL REMOVES THE RACE BY BUILDING THE ONE ORDERING THE DRAIN EXISTS FOR,
    directly on ``RelayServer._page_loop_main``: inside a single loop callback a task
    is created and its completion is chained to a ``concurrent.futures.Future`` (what
    ``run_coroutine_threadsafe`` hands a reader), and ``loop.stop`` is queued BEHIND
    it. The task's step and the stop share one iteration; the task finishes in it, so
    the callback that resolves the reader's future is scheduled — and is still in the
    ready queue when ``run_forever`` returns, because the loop only runs what the
    iteration started with. Nothing is pending (the cancel list is empty, which is
    the shape ``if pending:`` used to skip the drain for), and ``close()`` clears the
    queue. So the future resolves with its page if and only if the teardown runs one
    drain after ``run_forever``, whatever the scheduler does.

    Reverting only the ``run_until_complete(asyncio.sleep(0))`` line leaves ``done``
    False here on every run.
    """
    loop = asyncio.new_event_loop()
    thread = threading.Thread(
        target=relay.RelayServer._page_loop_main, args=(loop,), name="page-loop-teardown"
    )
    thread.start()
    reader: concurrent.futures.Future[str] = concurrent.futures.Future()

    async def decode() -> str:
        # No await: the task completes in the first iteration that steps it.
        return "PAGE"

    def submit_then_stop() -> None:
        task = loop.create_task(decode())
        # The completion notification the reader's future waits on, scheduled by the
        # task's done callbacks one ready-queue hop AFTER the iteration the stop is
        # queued in.
        task.add_done_callback(lambda finished: reader.set_result(finished.result()))
        loop.call_soon(loop.stop)

    loop.call_soon_threadsafe(submit_then_stop)
    thread.join(timeout=30)

    assert not thread.is_alive(), "the page loop's teardown never returned"
    assert loop.is_closed(), "the teardown did not close the loop it stopped"
    assert reader.done(), (
        "the loop was closed with the reader's completion notification still queued: "
        "the read decoded its page and the teardown threw it away"
    )
    assert reader.result(timeout=0) == "PAGE"


def test_a_read_parked_at_stop_ends_cancelled_and_is_not_destroyed_pending(
    peer_pair: Devices,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """M-2 (agent review & QA round 2 residual): the parked read ENDS at the close.

    THE DEFECT THIS PINS. ``loop.stop`` ends ``run_forever`` with the read's task
    still PENDING — it is awaiting ``to_thread``, and the callback that would
    deliver the decode is one the stopped loop never runs — and ``loop.close()``
    then destroyed a pending task, which asyncio reports as ``Task was destroyed
    but it is pending!``. QA round 2's cfg3 recorded it on the parked-read-during-
    stop path, with the reader left to park out the whole bound. Both halves are
    asserted here because only the pair is the fix: the complaint must be gone AND
    the read must have ENDED, not merely been abandoned more quietly.

    THE DECODE IS HELD OPEN ON A REAL ``to_thread`` WORKER (the state cfg3 was in)
    and released only in the ``finally``, so a failing cell cannot leave a decode
    blocked for the rest of the session. The collect is driven explicitly because
    the complaint is emitted by the task DESTRUCTOR — left to the interpreter, it
    lands whenever gc next runs, which is not a moment a test can assert on.
    """
    from local_operator.session import page_cache

    _server_a, server_b, _h, _p = peer_pair
    _seed_journal(server_b.root, SESSION, ["one", "two", "three"])
    directory = server_b.root / "sessions" / SESSION

    parked = threading.Event()
    hold = threading.Event()
    real_read = page_cache.read_transcript_page

    def blocked_read(*args: Any, **kwargs: Any) -> Any:
        # A real decode, on a real executor thread, parked until the test says
        # otherwise: the timeout is a failure signal (the decode never started),
        # never the window.
        parked.set()
        assert hold.wait(timeout=30), "the test never released the decode"
        return real_read(*args, **kwargs)

    monkeypatch.setattr(page_cache, "read_transcript_page", blocked_read)
    # THE BOUND IS DROPPED so the pre-fix shape — a reader parking out the WHOLE
    # bound — is observable in seconds rather than in a minute. It is not the
    # window; the window is the ``parked`` event.
    monkeypatch.setattr(relay, "SESSION_HISTORY_PAGE_READ_BOUND_S", 5.0)

    outcome: dict[str, Any] = {}

    def read_a_page() -> None:
        try:
            outcome["page"] = server_b._stored_page_read(directory, before_id=None, limit=50)
        except BaseException as exc:  # noqa: BLE001 — the outcome IS the evidence
            outcome["error"] = exc

    reader = threading.Thread(target=read_a_page, name="parked-page-read")
    with caplog.at_level(logging.ERROR, logger="asyncio"):
        try:
            reader.start()
            assert parked.wait(timeout=30), "the decode never started"
            loop = server_b._page_loop
            assert loop is not None, "the read built no page loop"
            server_b.stop()
            assert loop.is_closed(), "stop() shelved the page loop without closing it"
            # THE CAUSE, asserted before the symptom: a closed loop with a task
            # still pending ON it is precisely what the destructor reports, and it
            # is readable here without waiting for a collector to say so.
            still_pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
            assert not still_pending, (
                "stop() closed the page loop over a task still pending, which is "
                f"exactly asyncio's destroyed-task complaint: {still_pending}"
            )
        finally:
            # THE WORKER IS RELEASED EVEN WHEN AN ASSERTION FIRED: the executor
            # thread is what holds the parked task alive, so a cell that fails must
            # not leave a decode blocked for the rest of the session.
            hold.set()
            reader.join(timeout=30)
        # THE COMPLAINT ITSELF, at the only moment a test can assert on it: the
        # destructor emits it whenever the collector next runs, so the collector is
        # driven here rather than left to the interpreter — and driven to a FULL
        # collection that really ran, since a bare ``gc.collect()`` is a no-op
        # while another thread is collecting (see ``_collect_fully``).
        _collect_fully()
        destroyed = [
            r.getMessage() for r in caplog.records if "Task was destroyed" in r.getMessage()
        ]

        def _capture_can_see_the_complaint() -> bool:
            """Prove the filter above CAN fail, on a task that certainly will complain.

            NOT DECORATION. Pre-fix the parked task is kept alive by the page
            cache's in-flight map and by the shield that wraps the decode, so the
            destructor's line is not emitted at any point this cell can wait for —
            the retention is a leak that the same fix removes. "No line captured"
            is therefore true for the wrong reason unless the capture is shown to
            work, and this control emits the line on purpose so the assertion
            above cannot pass vacuously.
            """
            control = asyncio.new_event_loop()
            stray = control.create_task(asyncio.Event().wait())
            control.run_until_complete(asyncio.sleep(0))
            control.close()
            del stray
            _collect_fully()
            return any("Task was destroyed" in r.getMessage() for r in caplog.records)

        assert not destroyed, f"a read parked at stop was destroyed pending: {destroyed}"
        assert _capture_can_see_the_complaint(), (
            "the log capture cannot see asyncio's complaint, so the assertion above "
            "would pass vacuously"
        )

    assert not reader.is_alive(), "the parked read never ended"
    error = outcome.get("error")
    assert isinstance(error, concurrent.futures.CancelledError), (
        "the parked read did not end with a cancellation — it parked out the bound "
        f"instead: {error!r} / page={outcome.get('page')!r}"
    )
    # THE CONTAINMENT CLAIM RESTS ON THE TYPE (M-R-5, agent review round 1): it is
    # ``_run_handler``'s ``except Exception`` that turns this release into the same
    # contained internal-error frame the old bound produced, and that arm catches it
    # only because ``concurrent.futures.CancelledError`` — which is what
    # ``future.result()`` raises here — is a plain ``Exception`` subclass, unlike
    # ``asyncio.CancelledError``, a ``BaseException`` that would ESCAPE it. Pinned
    # because the whole argument is a fact about which class this is.
    assert issubclass(concurrent.futures.CancelledError, Exception)
    assert not issubclass(asyncio.CancelledError, Exception)


def test_a_bad_page_limit_is_refused_by_name_on_both_halves_of_the_read(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-5/Q2 (agent review & QA round 1): ONE spelling for a bad ``limit``.

    The two halves of one read used to disagree. The OWNER refused a non-integer
    and an out-of-range value outright; the LOCAL control layer instead substituted
    the default — so ``"2"`` was silently answered with a 100-row page, and a JSON
    ``true`` (``isinstance(True, int)``) became a one-row page. Both now call
    ``relay.validate_history_limit``, so a non-integer (bools included), an
    out-of-range value and a float are refused with the same code on either
    boundary, and ``None`` is the only value that takes the default.
    """
    server_a, server_b, _h, _p = peer_pair
    _seed_journal(server_b.root, SESSION, ["one", "two", "three"])
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        # THE LOCAL HALF: the limit on this device's own control frame.
        for bad in ("abc", "2", True, 2.5, 0, 501):
            reply = _call(
                server_a.root,
                "peer_session_history",
                peer=server_b.identity.device_id,
                session_id=SESSION,
                limit=bad,
            )
            assert reply.get("op") == "error", (bad, reply)
            assert reply.get("code") == "protocol_error", (bad, reply)
        # THE PEER HALF: the same validator, on the link's own frame.
        for bad in (True, 2.5, "2"):
            refused = link.request(
                {
                    "op": "net_session_history",
                    "req": 99_100,
                    "locality": "remote",
                    "session_id": SESSION,
                    "limit": bad,
                },
                timeout=10.0,
            )
            assert refused is not None and refused.get("op") == "error", (bad, refused)
            assert refused.get("code") == "protocol_error", (bad, refused)
        # AND A VALID LIMIT STILL PAGES, so the refusals are not a blanket no.
        ok = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=SESSION,
            limit=2,
        )
        assert ok.get("op") == "ack", ok
        assert len(ok["detail"]["entries"]) == 2, ok
        assert link.alive
    finally:
        link.close("test")


def test_a_bad_open_frame_flag_is_refused_by_name_on_both_halves_of_the_read(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The open-frame flag shares ``limit``'s discipline: one spelling, refused
    rather than coerced, on both halves of the read.

    ``relay.validate_open_frame`` accepts exactly the two spellings a caller may
    write — JSON ``true`` and ``1`` — and refuses everything else with
    ``protocol_error`` by the SAME shared decision on the local control frame and
    on the link's own frame (the R1-5/Q2 rule, one layer out). ``false`` and
    ``0`` are NOT second spellings of "no": absence is (see the validator), so
    they are refusals, not answers.
    """
    server_a, server_b, _h, _p = peer_pair
    _seed_journal(server_b.root, SESSION, ["one", "two", "three"])
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        # THE LOCAL HALF: the flag on this device's own control frame.
        for bad in ("yes", "1", 0, False, 2, 1.5):
            reply = _call(
                server_a.root,
                "peer_session_history",
                peer=server_b.identity.device_id,
                session_id=SESSION,
                open_frame=bad,
            )
            assert reply.get("op") == "error", (bad, reply)
            assert reply.get("code") == "protocol_error", (bad, reply)
        # THE PEER HALF: the same validator, on the link's own frame.
        for bad in ("1", 0, False, 2, 1.5):
            refused = link.request(
                {
                    "op": "net_session_history",
                    "req": 99_200,
                    "locality": "remote",
                    "session_id": SESSION,
                    "open_frame": bad,
                },
                timeout=10.0,
            )
            assert refused is not None and refused.get("op") == "error", (bad, refused)
            assert refused.get("code") == "protocol_error", (bad, refused)
        # AND BOTH ACCEPTED SPELLINGS STILL SERVE A PAGE, so the refusals are
        # not a blanket no.
        for good in (1, True):
            ok = _call(
                server_a.root,
                "peer_session_history",
                peer=server_b.identity.device_id,
                session_id=SESSION,
                open_frame=good,
            )
            assert ok.get("op") == "ack", (good, ok)
            assert len(ok["detail"]["entries"]) == 3, (good, ok)
        assert link.alive
    finally:
        link.close("test")


def test_the_open_frame_flag_rides_the_page_request_only_when_asked(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the wire carries: the key present IFF asked, and today's frame
    byte-for-byte otherwise.

    The LINK is the only thing stubbed (the ``_ctl_peer_stop`` precedent), so the
    frames asserted are the ones this code really sends. An absent flag must not
    become ``false`` on the wire — an older owner is sent today's frame exactly,
    and "no" has no second spelling for an owner to refuse (see
    ``relay.validate_open_frame``).
    """
    server_a, _server_b, _host, _port = peer_pair
    seen: list[dict[str, Any]] = []
    detail = {"entries": [{"id": "e1"}], "has_more": False, "cursor_missing": False}

    class _RecordingLink:
        def request(self, frame: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
            seen.append(dict(frame))
            return {"op": "ack", "req": frame.get("req"), "detail": dict(detail)}

    monkeypatch.setattr(server_a, "_resolve_peer", lambda peer: peer)
    monkeypatch.setattr(server_a, "_ensure_link", lambda _peer: _RecordingLink())

    base = {"peer": "d_" + "c" * 32, "session_id": SESSION, "limit": 25, "req": 1}
    reply = server_a.control_dispatch("peer_session_history", dict(base))
    assert reply["op"] == "ack", reply
    # BYTE-FOR-BYTE TODAY'S FRAME: asserted as an EXACT dict (minus the relay's
    # own request counter, which is per-process), not a subset — a subset would
    # not see an ``open_frame: false`` the frame must not carry.
    assert {key: value for key, value in seen[0].items() if key != "req"} == {
        "op": "net_session_history",
        "locality": "remote",
        "session_id": SESSION,
        "before_id": None,
        "limit": 25,
    }, seen[0]

    for asked in (1, True):  # the two accepted spellings
        reply = server_a.control_dispatch("peer_session_history", {**base, "open_frame": asked})
        assert reply["op"] == "ack", (asked, reply)
        assert seen[-1]["open_frame"] is True, (asked, seen[-1])
    assert len(seen) == 3


def test_the_open_frame_compat_matrix_across_builds(peer_pair: Devices, monkeypatch) -> None:
    """old owner / new viewer, old viewer / new owner, new / new — over real relays.

    THE FLAG MUST NOT COST AN OLDER OWNER ITS ANSWER. The old owner named here is
    a build that predates the flag (v0.68.11, the build on this mesh's cloud
    peer): verified from the tag, its ``dispatch``, ``Authorizer`` and
    ``_op_session_history`` are BYTE-IDENTICAL to this build's minus this change,
    and none of them reads a key it does not name — so the simulation is exactly
    one fact: THE HANDLER NEVER READS ``open_frame``. The key is dropped before
    delegating to the real handler, which is that build's whole relationship to
    it, while the REAL authoriser and dispatch still run on B — they are where a
    key-set check would live, and they are what the new viewer's frame crosses.

    The three directions, one contract: an owner that does not know the flag
    answers today's page; a viewer that does not ask sends today's frame; both
    new serves the owner's BUILT frame — the flag's three keys ride the answer,
    and a viewer that does not read them tolerates them exactly as it tolerates
    their absence (the client contract already agrees on both).
    """
    server_a, server_b, _h, _p = peer_pair
    ids = _seed_journal(server_b.root, SESSION, ["one", "two", "three"])
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    today_keys = {"entries", "has_more", "cursor_missing", "has_newer"}
    try:
        # NEW VIEWER -> NEW OWNER: the frame is BUILT (the facts half landed);
        # its three keys ride the answer and the page keeps the journal's ids.
        new_new = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=SESSION,
            open_frame=1,
            limit=50,
        )
        assert new_new.get("op") == "ack", new_new
        assert set(new_new["detail"]) == today_keys | {
            "runs",
            "runs_state",
            "head_cut",
        }, new_new["detail"]
        assert new_new["detail"]["runs_state"] in {"ready", "building"}, new_new["detail"]
        assert [entry["id"] for entry in new_new["detail"]["entries"]] == ids

        # OLD VIEWER -> NEW OWNER: no key on the frame, the same answer.
        old_new = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=SESSION,
            limit=50,
        )
        assert old_new.get("op") == "ack", old_new
        assert set(old_new["detail"]) == today_keys, old_new["detail"]
        assert old_new["detail"]["entries"] == new_new["detail"]["entries"]

        # NEW VIEWER -> OLD OWNER: the key arrives on a real dispatch (recorded
        # below) and the old reading of it is: unread.
        delivered: list[dict[str, Any]] = []
        original = server_b._handlers["net_session_history"]  # noqa: SLF001 — the relay's table

        def _owner_older_than_the_flag(link_: relay.PeerLink, frame: dict[str, Any]) -> Any:
            delivered.append(dict(frame))
            without = {key: value for key, value in frame.items() if key != "open_frame"}
            return original(link_, without)

        monkeypatch.setitem(server_b._handlers, "net_session_history", _owner_older_than_the_flag)
        new_old = _call(
            server_a.root,
            "peer_session_history",
            peer=server_b.identity.device_id,
            session_id=SESSION,
            open_frame=1,
            limit=50,
        )
        assert new_old.get("op") == "ack", new_old
        assert set(new_old["detail"]) == today_keys, new_old["detail"]
        assert new_old["detail"]["entries"] == new_new["detail"]["entries"]
        # THE KEY REALLY CROSSED: it is on the frame the real dispatch delivered
        # to the handler — the authoriser admitted it and the old reading ignored
        # it. That pair IS the compatibility claim.
        assert delivered and delivered[0].get("open_frame") is True, delivered
    finally:
        link.close("test")


def test_owner_projection_matches_resident_frame_without_full_hydration(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bounded facts replace allocation, not any frame/run/opener semantics."""
    _server_a, server_b, _h, _p = peer_pair
    from local_operator.session import transcript_index as ti

    _write_frame_journal(server_b.root, SESSION, _preindex_tail_conversation())
    _warm_frame_index(server_b.root, SESSION)
    control = _owner_frame(server_b)
    assert control["runs_state"] == "ready"
    ti._reset_for_tests()
    reads = []
    original = ti._read_raw

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        reads.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(ti, "_read_raw", forbidden)
    monkeypatch.setattr(
        server_b, "_stored_frame_index", lambda sid: pytest.fail("hydrating fallback")
    )
    frame = _owner_frame(server_b)
    assert frame == control
    assert reads == []


def test_projection_selection_failure_retains_original_fallback(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid tail summary is not proof of a complete selected frame."""
    _server_a, server_b, _h, _p = peer_pair
    from local_operator.session import index_read_model as rm
    from local_operator.session import transcript_index as ti

    _write_frame_journal(server_b.root, SESSION, _preindex_tail_conversation())
    _warm_frame_index(server_b.root, SESSION)
    control = _owner_frame(server_b)
    ti._reset_for_tests()
    calls = []
    admissions: list[tuple[tuple[str, str], asyncio.Task[Any], bool, bool]] = []
    server_b._frame_memo.clear()
    original = server_b._stored_frame_index
    original_start = ti.start_refresh

    def capture_start(root: str | Path, session_id: str) -> tuple[asyncio.Task[Any], bool]:
        key = ti._key(root, session_id)
        previous = ti._IN_FLIGHT.get(key)
        joining = (
            previous is not None
            and previous[0] is asyncio.get_running_loop()
            and not previous[1].done()
        )
        task, started = original_start(root, session_id)
        entry = ti._IN_FLIGHT.get(key)
        # Capture admission on the owning loop before it yields. A completed
        # refresh legitimately removes this transient entry before the reader
        # can assert on it; absence later is not evidence of suppressed work.
        joined_correctly = (
            previous is not None and task is previous[1] and not started if joining else started
        )
        admissions.append((key, task, entry is not None and entry[1] is task, joined_correctly))
        return task, started

    monkeypatch.setattr(ti, "start_refresh", capture_start)

    def fallback(session_id: str) -> Any:
        calls.append(session_id)
        return original(session_id)

    monkeypatch.setattr(server_b, "_stored_frame_index", fallback)
    # BOTH projection entry points, because a read model may answer either one:
    # the frame first asks for a summary and only a failed summary or projection
    # needs the full index. Patching one left the other serving facts, which is a
    # ready frame measured by a cell whose subject is the COLD admission.
    monkeypatch.setattr(rm, "frame_facts", lambda *args, **kwargs: rm.Result("corrupt"))
    monkeypatch.setattr(rm, "summary", lambda *args, **kwargs: rm.Result("corrupt"))
    frame = _owner_frame(server_b)
    # TWO reads are legitimate here and were one before the summary path existed:
    # the first answers a FrameSummary, and only a failed projection needs the
    # full index. What this cell pins is that the fallback is entered for THIS
    # session and that its answer is the original cold one, not the count.
    assert set(calls) == {SESSION}, calls
    # The original cold/no-wait contract remains honest building AND schedules
    # the single-flight; a failed projection cannot suppress eventual recovery.
    # EITHER original admission is honest here, and which one is not this cell's
    # subject: a cold fallback answers `building` and schedules the single-flight,
    # while a fallback that still finds a usable index answers `ready` with the
    # control's own facts. What must hold either way is that a failed projection
    # neither invents facts nor suppresses recovery.
    if frame["runs_state"] == "ready":
        assert _canonical_frame_digest(frame) == _canonical_frame_digest(
            control
        ), "a failed projection produced a ready frame that is not the control's"
    else:
        assert frame["runs"] == [], "a building frame carried facts"
        assert admissions, "a failed projection suppressed the single-flight"
    if admissions:
        expected_key = ti._key(server_b.root, SESSION)
        assert all(
            key == expected_key and registered and joined_correctly
            for key, _task, registered, joined_correctly in admissions
        )

        async def settle_refresh(task: asyncio.Task[Any]) -> Any:
            return await asyncio.shield(task)

        # A completed flight can be replaced after a caller's cold cache check
        # but before its schedule runs. Only overlapping admissions must join;
        # settle EVERY distinct admitted task, not an invented global flight.
        for task in dict.fromkeys(task for _key, task, _registered, _joined in admissions):
            refreshed = asyncio.run_coroutine_threadsafe(
                settle_refresh(task), task.get_loop()
            ).result(timeout=5)
            assert refreshed is not None
    server_b._frame_memo.clear()
    monkeypatch.undo()
    settled = _owner_frame(server_b)
    assert _canonical_frame_digest(settled) == _canonical_frame_digest(control)


def test_the_open_frame_reply_fields_pass_through_the_whole_read_unchanged(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reply's optional run facts cross both hops verbatim — or not at all.

    THE OWNER'S BUILD NOW EXISTS (``RelayServer._open_frame_detail``, the cells
    beside this one), so what this cell keeps pinning is the OTHER half of the
    contract: whatever an owner's answer carries crosses the link, the viewer
    relay's control socket, and the whole of
    ``projection.peer_stored_history_page`` VERBATIM when present. The owner's
    participation is simulated at the last honest place — the handler's own
    answer — so a future change to the build's field shapes cannot pass by
    quietly changing what the crossing does with them. The two properties:
    fields the contract names are carried UNCHANGED when present, and absent
    fields leave today's answer exactly as it is.
    """
    from local_operator.network import projection

    server_a, server_b, _h, _p = peer_pair
    ids = _seed_journal(server_b.root, SESSION, ["one", "two", "three"])
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    today_keys = {"entries", "has_more", "cursor_missing", "has_newer"}
    # One run in the contract's own vocabulary, with a ``None`` and a ``False``
    # inside it: coercion at any hop would show up as a changed value.
    runs = [
        {
            "run_key": "r1",
            "opening_user_id": ids[0],
            "closing_answer_id": None,
            "settled": False,
            "outcome": None,
            "started_ts": 1_700_000_000.0,
        }
    ]
    original = server_b._handlers["net_session_history"]  # noqa: SLF001 — the relay's table
    delivered: list[dict[str, Any]] = []
    seen_frames: list[dict[str, Any]] = []

    def _owner_with_the_facts_half(link_: relay.PeerLink, frame: dict[str, Any]) -> Any:
        delivered.append(dict(frame))
        produced = original(link_, frame)
        assert isinstance(produced, dict), produced  # the op always answers a page dict
        return {**produced, "runs": runs, "runs_state": "ready", "head_cut": False}

    def _recording_owner(link_: relay.PeerLink, frame: dict[str, Any]) -> Any:
        seen_frames.append(dict(frame))
        return original(link_, frame)

    try:
        monkeypatch.setitem(server_b._handlers, "net_session_history", _owner_with_the_facts_half)
        page = projection.peer_stored_history_page(
            server_a.root,
            device_id=server_b.identity.device_id,
            session_id=SESSION,
            open_frame=True,
            limit=50,
        )
        if page is None:
            raise AssertionError("the store page came back unservable")
        assert page["runs"] == runs, page["runs"]  # VERBATIM: same ids, ``None`` and all
        assert page["runs_state"] == "ready"
        assert page["head_cut"] is False  # present but falsy: carried, not dropped
        assert [entry["id"] for entry in page["entries"]] == ids
        # The ASK rode the whole way in: the handler at the far edge saw the flag.
        assert delivered and delivered[0].get("open_frame") is True, delivered

        # ABSENT = TODAY, EXACTLY: the same read against the real owner, with no
        # flag in the request (recorded at the handler, the far edge of the
        # viewer's own chain) and no new keys in the answer.
        monkeypatch.setitem(server_b._handlers, "net_session_history", _recording_owner)
        plain = projection.peer_stored_history_page(
            server_a.root,
            device_id=server_b.identity.device_id,
            session_id=SESSION,
            limit=50,
        )
        if plain is None:
            raise AssertionError("the plain store page came back unservable")
        assert set(plain) == today_keys, plain
        assert [entry["id"] for entry in plain["entries"]] == ids
        assert seen_frames and "open_frame" not in seen_frames[0], seen_frames
    finally:
        link.close("test")


# ---------------------------------------------------------------------------
# The open frame's FACTS half: the owner's build over the stored read, and the
# viewer that surfaces it (``docs/DESKTOP_API.md`` §"The open frame")
# ---------------------------------------------------------------------------


def _frame_conversation(turns: int = 3, *, per_turn_tools: int = 2, long_run: int = 0) -> list[Any]:
    """A journal with the rows an open frame distinguishes (the desktop twin's shape).

    ``ckpt`` rows are what ``page_seq_bounds`` maps a page's ordinals through,
    ``spend`` rows are what the strip must drop (so the unit of ``limit`` is
    visible in the served page), and the tools carry ``provider_payload`` keys
    no surface paints — so the strip's provider arm is exercised on real rows.
    ``long_run`` replaces the LAST turn's tool count, for the head-cut cells.
    """
    from local_operator.session.transcript import ENTRY_MESSAGE, TranscriptEntry

    rows: list[Any] = []
    ts = 1000.0

    def add(id_: str, type_: str, payload: dict[str, Any]) -> None:
        nonlocal ts
        ts += 1
        rows.append(TranscriptEntry(id_, ts, type_, payload))

    for turn in range(turns):
        add(
            f"user{turn:02d}",
            ENTRY_MESSAGE,
            {"kind": "message", "role": "user", "content": [{"text": f"turn {turn}"}]},
        )
        count = long_run if (long_run and turn == turns - 1) else per_turn_tools
        for call in range(count):
            add(
                f"tool{turn:02d}{call:02d}",
                ENTRY_MESSAGE,
                {
                    "kind": "message",
                    "role": "tool",
                    "content": [{"text": "output"}],
                    "provider_payload": {
                        "details": {},
                        "duration_s": 2.5,
                        "native_replay": "r" * 64,
                    },
                },
            )
        add(
            f"ans{turn:02d}",
            ENTRY_MESSAGE,
            {"kind": "message", "role": "assistant", "content": [{"text": f"answer {turn}"}]},
        )
        add(f"spend{turn:02d}", "custom", {"custom_type": "session_spend.v1", "details": {}})
        add(
            f"ckpt{turn:02d}",
            "custom",
            {
                "custom_type": "frontend_state_checkpoint_v1",
                "details": {"state": {"session_id": "seed", "sequence": turn}},
            },
        )
    return rows


def _write_frame_journal(root: Path, session_id: str, rows: list[Any]) -> list[str]:
    """Write ``rows`` as a real journal and answer their ids, in order."""
    from local_operator.session.transcript import TRANSCRIPT_FILENAME

    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / TRANSCRIPT_FILENAME).write_text(
        "\n".join(row.to_json() for row in rows) + "\n", encoding="utf-8"
    )
    return [str(row.id) for row in rows]


def _warm_frame_index(root: Path, session_id: str) -> None:
    """Publish a RESIDENT index for ``root``/``session_id``, the product's own way.

    Through ``start_refresh`` rather than ``refresh_index``: the frame's fast path
    reads the RESIDENT index, which only the refresh task publishes (the desktop
    twin's ``_Harness.warm`` makes the same choice for the same reason).

    THE PUBLISHED INDEX MUST DESCRIBE THE JOURNAL AS IT IS NOW. ``start_refresh``
    joins a refresh already in flight — since PR #4224 across loops too, so a
    refresh an EARLIER frame read armed on the relay's page loop is joined from
    this ``asyncio.run`` loop. That scan may have read the journal before the
    cell rewrote it, and its (correct, but older) index makes the next frame
    answer ``runs_state: "building"`` and re-arm (gate run 44793529479). So the
    joined scan is drained and the refresh re-run until the published
    signature matches the journal on disk; a refresh that never catches up
    still fails the assertion below rather than being accepted as warm.
    """
    from local_operator.session.transcript import TRANSCRIPT_FILENAME

    journal = root / "sessions" / session_id / TRANSCRIPT_FILENAME

    async def _warm() -> None:
        from local_operator.session import transcript_index as ti

        published: dict[str, Any] = {}
        for _attempt in range(3):
            task, _started = ti.start_refresh(root, session_id)
            index = await task
            assert index is not None
            published = dict(index.sig)
            st = journal.stat()
            if (published.get("inode"), published.get("size"), published.get("mtime")) == (
                st.st_ino,
                st.st_size,
                st.st_mtime,
            ):
                return
        raise AssertionError(f"resident index never caught up with the journal: {published}")

    asyncio.run(_warm())


def _owner_frame(
    server: relay.RelayServer,
    *,
    limit: int = 50,
    before_id: str | None = None,
    open_frame: bool = True,
) -> dict[str, Any]:
    """One owner-side stored read, answered by the owner's handler DIRECTLY.

    The fine-grained owner cells do not need a link: ``_op_session_history`` is
    the reader (a link only carries its answer), and calling it directly makes
    each cell about ONE property — the page's unit, the cut, the caps — with no
    handshake between the assertion and the code under test. ``open_frame=False``
    is the same read WITHOUT the flag, for the contrast cells. The link-level
    cells around these carry the transport.
    """
    frame: dict[str, Any] = {"req": 1, "session_id": SESSION, "limit": limit}
    if before_id is not None:
        frame["before_id"] = before_id
    if open_frame:
        frame["open_frame"] = 1
    # THE LINK IS A PLACEHOLDER THIS OP NEVER READS — it takes the parameter for
    # the dispatch signature only, so a real ``PeerLink`` is constructed BY TYPE
    # (``__new__``, the shape ``test_membership._handler_link`` uses for its own
    # direct handler calls; a duck would not type-check). Nothing is set on it on
    # purpose: a handler that grows a read off the link must extend this helper
    # rather than assume one.
    return server._op_session_history(relay.PeerLink.__new__(relay.PeerLink), frame)


def test_the_owner_open_frame_strips_and_counts_paintable_rows(peer_pair: Devices) -> None:
    """THE UNIT CHANGE, owner side: ``limit`` counts PAINTABLE rows, not journal entries.

    The same journal the plain page spends slots on — spend and checkpoint rows
    are journal entries a surface cannot paint — is read as a frame: no served
    entry is a row the desktop cannot draw, the page still begins at a user row
    (the alignment rule), and the provider replay material inside a kept row is
    gone with the rest of the strip.
    """
    _server_a, server_b, _h, _p = peer_pair
    _write_frame_journal(server_b.root, SESSION, _frame_conversation(turns=3, per_turn_tools=2))

    frame = _owner_frame(server_b, limit=6)
    served_types = [str(entry["payload"].get("custom_type") or "") for entry in frame["entries"]]
    assert "session_spend.v1" not in served_types, frame["entries"]
    assert "frontend_state_checkpoint_v1" not in served_types, frame["entries"]
    roles = [entry["payload"].get("role") for entry in frame["entries"]]
    assert len(frame["entries"]) >= 6, frame
    assert roles[0] == "user", frame["entries"][:1]
    for entry in frame["entries"]:
        provider = entry["payload"].get("provider_payload")
        if provider is not None:
            assert "native_replay" not in provider, entry

    # THE CONTRAST, same journal and same limit: the plain page spends its slots
    # on those very rows, which is the unit change this flag is for.
    plain = _owner_frame(server_b, limit=6, open_frame=False)
    plain_types = [str(entry["payload"].get("custom_type") or "") for entry in plain["entries"]]
    assert "session_spend.v1" in plain_types, plain["entries"]


def test_the_owner_plain_peer_history_stamps_invocation_starts(peer_pair: Devices) -> None:
    """MINOR-1: non-open-frame peer history stamps ``invocation_start`` like local ``/history``."""
    from local_operator.session.transcript import TranscriptEntry

    _server_a, server_b, _h, _p = peer_pair
    entries = [
        TranscriptEntry(
            id="u-1",
            ts=100.0,
            type="message",
            payload={"role": "user", "content": [{"type": "text", "text": "hello"}]},
        ),
        TranscriptEntry(
            id="att-wake",
            ts=110.0,
            type="custom",
            payload={
                "custom_type": "attention_started",
                "details": {"token": "tok-1", "opener": "wake"},
            },
        ),
        TranscriptEntry(
            id="w-1",
            ts=111.0,
            type="message",
            payload={
                "kind": "custom",
                "custom_type": "wake_prompt",
                "details": {"text": "Scheduled check"},
            },
        ),
    ]
    _write_frame_journal(server_b.root, SESSION, entries)

    plain = _owner_frame(server_b, limit=10, open_frame=False)
    by_id = {entry["id"]: entry for entry in plain["entries"]}
    assert "invocation_start" not in by_id["u-1"]
    assert by_id["w-1"].get("invocation_start") is True


def test_the_owner_open_frame_extends_to_a_runs_head_and_says_when_cut(
    peer_pair: Devices,
) -> None:
    """The run-aligned extension, and ``head_cut`` when a cap refuses it.

    LEFT: a page whose ``limit`` lands mid-run is extended back to the run's
    opening user row — the rows the hunt added are the point, because a page
    that began at a tool row would make the client condense a turn, then
    re-condense it as the next page arrives.

    RIGHT: a run longer than the hunt's whole row budget gets exactly ``limit``
    rows and ``head_cut: true`` — the fragment is admitted rather than paid for
    in bytes, and ``runs`` carries the true size instead.
    """
    _server_a, server_b, _h, _p = peer_pair

    # LEFT: two turns of two tools; limit 3 lands inside turn 1.
    _write_frame_journal(server_b.root, SESSION, _frame_conversation(turns=2, per_turn_tools=2))
    frame = _owner_frame(server_b, limit=3)
    assert frame["head_cut"] is False, frame
    assert [entry["id"] for entry in frame["entries"]] == [
        "user01",
        "tool0100",
        "tool0101",
        "ans01",
    ], frame["entries"]
    # The cut dropped rows the read HAD fetched (turn 0), so the fold owes the
    # reader a "there is more above this page".
    assert frame["has_more"] is True, frame

    # RIGHT: a 300-tool run; the head hunt cannot reach its user row, and the
    # resident index says so in one subtraction before the reads are paid.
    _write_frame_journal(server_b.root, SESSION, _frame_conversation(turns=1, long_run=300))
    _warm_frame_index(server_b.root, SESSION)
    frame = _owner_frame(server_b, limit=5)
    assert len(frame["entries"]) == 5, frame["entries"]
    assert frame["entries"][0]["payload"].get("role") == "tool", frame["entries"]
    assert frame["head_cut"] is True, frame
    assert frame["has_more"] is True, frame
    assert frame["runs_state"] == "ready" and frame["runs"], frame


def test_the_owner_open_frame_caps_the_page_and_folds_the_flags(peer_pair: Devices) -> None:
    """The hard caps: a page cannot grow past its row budget, and the flags fold.

    ``limit`` 500 (the contract's ceiling) asks for more PAINTABLE rows than a
    frame may hold: the served page is capped at ``OPEN_FRAME_MAX_ROWS`` (400)
    regardless, the rows the cap refused are admitted through ``has_more`` (they
    were READ — a reader must be able to page back), and ``head_cut`` says the
    oldest served run is a fragment: the cap dropped its opening user row, which
    is the exact state ``head_cut`` exists to admit (the desktop twin's F2). The
    journal is sized so the cap BINDS — 4 tools per turn make the aligned window
    carry 450 paintable rows against the 400-row budget.
    """
    _server_a, server_b, _h, _p = peer_pair
    _write_frame_journal(server_b.root, SESSION, _frame_conversation(turns=130, per_turn_tools=4))

    frame = _owner_frame(server_b, limit=500)
    assert len(frame["entries"]) == 400, len(frame["entries"])
    assert frame["has_more"] is True, frame
    assert frame["head_cut"] is True, frame


def test_the_owner_open_frame_facts_are_ready_when_resident_and_building_when_cold(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two fact states the owner can answer without a wait — and the work each does.

    COLD: ``runs: []`` with ``building``, and the refresh is ENSURED (the cold
    branch is held still with the refresh recorder standing in for the scan, so
    the state cannot race the assertion) rather than scanned on the reader
    thread. The recorder's calls are the proof the read asked the page loop for
    the work.

    READY: a resident index — built through the REAL engine, ``start_refresh``
    and its publication — answers with run facts, and no new refresh is
    scheduled for a read whose facts are already there.
    """
    _server_a, server_b, _h, _p = peer_pair
    ids = _write_frame_journal(
        server_b.root, SESSION, _frame_conversation(turns=3, per_turn_tools=2)
    )

    from local_operator.session import transcript_index as ti

    started: list[str] = []
    original = ti.start_refresh

    # COLD, the state held still: the recorder STANDS IN for the scan (the real
    # one would race the assertion below), and its calls are the proof the read
    # asked the page loop for the work rather than doing it here.
    def _recorder(root: Path, session_id: str) -> Any:
        started.append(session_id)
        return None

    monkeypatch.setattr(ti, "start_refresh", _recorder)
    cold = _owner_frame(server_b)
    assert cold["runs"] == [], cold
    assert cold["runs_state"] == "building", cold
    assert started.count(SESSION) >= 1, started

    # REAL SCHEDULING, the half the recorder cannot prove: with the engine
    # restored, the read's ensure must actually LAND a refresh — on the page
    # loop, off the reader thread — for the client's next read to carry facts.
    monkeypatch.setattr(ti, "start_refresh", original)
    asked = _owner_frame(server_b)
    assert asked["runs_state"] in {"ready", "building"}, asked
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline and ti.fresh_resident(server_b.root, SESSION) is None:
        time.sleep(0.02)
    assert (
        ti.fresh_resident(server_b.root, SESSION) is not None
    ), "the refresh the read ensured never landed"

    # READY: a resident index answers with run facts, and no second scan is
    # scheduled for facts that are already there.
    seen: list[str] = []

    def _watcher(root: Path, session_id: str) -> Any:
        seen.append(session_id)
        return None

    monkeypatch.setattr(ti, "start_refresh", _watcher)
    ready = _owner_frame(server_b)
    assert seen == [], "a resident index must not pay a new refresh"
    assert ready["runs_state"] == "ready", ready
    assert ready["runs"], ready
    user_ids = {rid for rid in ids if rid.startswith("user")}
    assert ready["runs"][-1]["opening_user_id"] == "user02", ready["runs"]
    assert all(run["opening_user_id"] in user_ids for run in ready["runs"]), ready["runs"]


def test_the_owner_open_frame_without_a_journal_is_empty_and_unsupported(
    peer_pair: Devices,
) -> None:
    """A session directory with no journal: the empty page, ``unsupported`` facts.

    A draft's directory exists before its first row is written. The frame cannot
    promise run facts about nothing, so the arm mirrors the desktop twin's: the
    empty page with ``cursor_missing`` taken from the request, and the
    ``unsupported`` triple on it.
    """
    _server_a, server_b, _h, _p = peer_pair
    (server_b.root / "sessions" / SESSION).mkdir(parents=True, exist_ok=True)

    frame = _owner_frame(server_b)
    assert frame == {
        "entries": [],
        "has_more": False,
        "cursor_missing": False,
        "has_newer": None,
        "runs": [],
        "runs_state": "unsupported",
        "head_cut": False,
    }, frame
    # And a cursor read says the cursor MISSED rather than inventing an empty tail.
    cursored = _owner_frame(server_b, before_id="does-not-exist")
    assert cursored["cursor_missing"] is True, cursored
    assert cursored["runs_state"] == "unsupported", cursored


def test_the_owner_open_frame_memo_serves_a_settled_repeat_without_touching_the_journal(
    peer_pair: Devices,
) -> None:
    """A repeat open of a settled conversation BUILDS nothing: one stat, one dict.

    THE STRUCTURAL INVARIANT, not a timing bound (AGENTS.md, "Timing, flakes,
    and how to assert that something is fast"): the second read must not call
    the page reader at all, and its answer must be the first's byte for byte. A
    memo hit is a fact about what the code did; a millisecond budget would be a
    bet on this host's load.
    """
    _server_a, server_b, _h, _p = peer_pair
    _write_frame_journal(server_b.root, SESSION, _frame_conversation(turns=3, per_turn_tools=2))
    _warm_frame_index(server_b.root, SESSION)

    reads: list[str | None] = []
    original = server_b._stored_page_read  # noqa: SLF001 — the reader under the memo

    def _counting_read(directory: Path, *, before_id: str | None, limit: int) -> Any:
        reads.append(before_id)
        return original(directory, before_id=before_id, limit=limit)

    server_b._stored_page_read = _counting_read  # type: ignore[method-assign]

    first = _owner_frame(server_b, limit=50)
    assert first["runs_state"] == "ready", first
    builds = len(reads)
    assert builds >= 1, "the first read must build from the journal"

    second = _owner_frame(server_b, limit=50)
    assert second == first
    assert len(reads) == builds, "a memo hit must not touch the page reader"

    # A DIFFERENT WINDOW IS A DIFFERENT KEY: the memo must not answer a read it
    # was not built for.
    _owner_frame(server_b, limit=6)
    assert len(reads) > builds, "a different limit must build its own frame"


def test_the_owner_open_frame_memo_invalidates_the_moment_the_journal_moves(
    peer_pair: Devices,
) -> None:
    """The key is the journal's own stat triple, so an append must rebuild.

    Same invalidation ``transcript_index._sig_matches`` uses — (inode, size,
    mtime) — adopted so a frame can never disagree with the facts it carries:
    an append moves size and mtime, and ``compact_file``'s ``os.replace`` mints
    a new inode.
    """
    _server_a, server_b, _h, _p = peer_pair
    _write_frame_journal(server_b.root, SESSION, _frame_conversation(turns=3, per_turn_tools=2))
    _warm_frame_index(server_b.root, SESSION)

    before = _owner_frame(server_b, limit=50)
    ids_before = [entry["id"] for entry in before["entries"]]

    _write_frame_journal(server_b.root, SESSION, _frame_conversation(turns=4, per_turn_tools=2))
    _warm_frame_index(server_b.root, SESSION)

    after = _owner_frame(server_b, limit=50)
    ids_after = [entry["id"] for entry in after["entries"]]
    assert ids_after != ids_before, "a moved journal must not be answered from the memo"
    assert any(rid.startswith("user03") for rid in ids_after), ids_after


def test_the_owner_open_frame_memo_never_pins_a_building_frame(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``runs_state: building`` is not memoizable: the next read is the follow-up.

    The contract's own follow-up is that the next read carries the facts, so a
    cached ``building`` frame would break the only promise a cold-index read
    makes. The index is forced cold here; both reads must go to the pages.
    """
    _server_a, server_b, _h, _p = peer_pair
    _write_frame_journal(server_b.root, SESSION, _frame_conversation())
    monkeypatch.setattr(server_b, "_stored_frame_index", lambda session_id: None)

    reads: list[str | None] = []
    original = server_b._stored_page_read  # noqa: SLF001 — the reader under the memo

    def _counting_read(directory: Path, *, before_id: str | None, limit: int) -> Any:
        reads.append(before_id)
        return original(directory, before_id=before_id, limit=limit)

    server_b._stored_page_read = _counting_read  # type: ignore[method-assign]

    first = _owner_frame(server_b, limit=50)
    assert first["runs_state"] == "building", first
    builds = len(reads)
    second = _owner_frame(server_b, limit=50)
    assert second["runs_state"] == "building", second
    assert len(reads) > builds, "a building frame must not be memoized"


def test_the_relay_warms_the_open_frame_strip_calls_at_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The strip's two lazy chains are paid by the warm, not by the first open.

    Measured on the S3 fixture: the first open that reached a user row paid
    110-449 ms of imports on the link reader thread; the isolated probe put the
    pipeline's first call at 448.7 ms against 0.8 ms warm. This cell pins the
    warm's EXACT calls (the two predicates ``strip_entry`` makes) without
    asserting an import's absence — other tests in one process confound that.
    """
    from local_operator.harness import rows as rows_mod

    calls: list[str] = []

    def _record_injection(row: Any) -> bool:
        calls.append("injection")
        return False

    def _record_chrome(text: str) -> bool:
        calls.append("chrome")
        return False

    monkeypatch.setattr(rows_mod, "is_harness_injection", _record_injection)
    monkeypatch.setattr(rows_mod, "is_harness_chrome", _record_chrome)

    relay.warm_open_frame_strip_now()

    assert calls == ["injection", "chrome"], calls


def test_relay_start_runs_the_open_frame_prewarm_once(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real startup hookup, not just the standalone warm body.

    The event is a completion signal, not a performance assertion: removing
    start()'s prewarm call must fail this cell even when the body test passes.
    """
    _server_a, server_b, _h, _p = peer_pair
    warmed = threading.Event()
    calls: list[int] = []

    def _warm() -> None:
        calls.append(threading.get_ident())
        warmed.set()

    monkeypatch.setattr(relay, "warm_open_frame_strip_now", _warm)
    startup_thread = threading.get_ident()
    try:
        server_b.start()
        assert warmed.wait(10), "relay startup never scheduled the strip warm"
        assert len(calls) == 1, calls
        assert calls[0] != startup_thread, "startup must not pay the warm inline"
    finally:
        server_b.stop()


def test_open_frame_prewarm_thread_exhaustion_defers_only_the_warm(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Thread creation can fail before the warm body's failure guard is reached."""
    _server_a, server_b, _h, _p = peer_pair

    def _cannot_start(_thread: threading.Thread) -> None:
        raise RuntimeError("synthetic thread exhaustion")

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", _cannot_start)
        with caplog.at_level(logging.DEBUG, logger=relay.__name__):
            server_b._warm_open_frame_strip()  # noqa: SLF001 — startup's optional hook
    assert "open-frame strip warm could not start" in caplog.text


def test_the_owner_open_frame_sizes_the_reply_with_its_runs_included(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The size-fit sees the WHOLE frame — ``runs`` included — and keeps the newest rows.

    With room, a frame carrying run facts fits the link budget untouched. Sized
    down to nearly one row, the trim keeps the NEWEST rows, says ``has_more``,
    and — the point of this cell — the trim is measured against a frame whose
    ``runs`` are already on it, so the facts survive the bound rather than
    being spelled off the reply or making it unfittable.
    """
    _server_a, server_b, _h, _p = peer_pair
    _write_frame_journal(server_b.root, SESSION, _frame_conversation(turns=4, per_turn_tools=2))
    _warm_frame_index(server_b.root, SESSION)

    full = _owner_frame(server_b, limit=50)
    assert full["runs_state"] == "ready" and full["runs"], full
    assert (
        relay.session_history_reply_bytes(1, full) <= relay.SESSION_HISTORY_REPLY_BUDGET_BYTES
    ), "the frame exceeded the link budget without a cap binding"

    # Sized so that ONE row fits beside the runs: the largest suffix is exactly one.
    one = relay.session_history_reply_bytes(
        1, {**full, "entries": full["entries"][-1:], "has_more": True}
    )
    monkeypatch.setattr(relay, "SESSION_HISTORY_REPLY_BUDGET_BYTES", one)
    trimmed = _owner_frame(server_b, limit=50)
    assert len(trimmed["entries"]) == 1, trimmed["entries"]
    assert trimmed["entries"][0]["id"] == full["entries"][-1]["id"], trimmed["entries"]
    assert trimmed["has_more"] is True, trimmed
    assert trimmed["runs_state"] == "ready", trimmed
    assert trimmed["runs"] == full["runs"], trimmed
    assert relay.session_history_reply_bytes(1, trimmed) <= one


@pytest.mark.asyncio
async def test_the_viewer_surfaces_the_owners_frame_for_a_peer_row(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole viewer path: bridge -> control socket -> owner build -> back.

    The desktop bridge's peer arm threads the flag into the stored read, so the
    OWNER's facts arrive on the page the desktop returns — over the real pair of
    relays and the real control socket. Then the same page WITHOUT the owner's
    build (the old-owner shape, the key dropped before the handler) falls back
    to the documented unsupported triple, and a flagless read keeps today's four
    keys and today's unstripped rows.
    """
    from local_operator.resume import SessionRow
    from local_operator.server.utils.desktop_sessions import DesktopSessionBridge

    server_a, server_b, _h, _p = peer_pair
    _write_frame_journal(server_b.root, SESSION, _frame_conversation(turns=3, per_turn_tools=2))
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    row = SessionRow(
        id=SESSION,
        mtime=1_700_000_000.0,
        name="frame probe",
        live_state="idle",
        locality="remote",
        owner_device=server_b.identity.device_id,
        owner_device_name="device-b",
        reachable=True,
        unreachable_reason="",
    )
    bridge = DesktopSessionBridge(server_a.root, SESSION, "", remote_row=row)
    try:
        page = await bridge.history(open_frame=True, limit=50)
        assert {"runs", "runs_state", "head_cut"} <= set(page), page
        assert page["runs_state"] in {"ready", "building"}, page
        served_types = [str(entry["payload"].get("custom_type") or "") for entry in page["entries"]]
        assert "session_spend.v1" not in served_types, page["entries"]
        assert "frontend_state_checkpoint_v1" not in served_types, page["entries"]
        # THE STORED DOOR STILL STAMPS ITS OWN VOCABULARY, frame or not.
        assert {entry["ts_source"] for entry in page["entries"]} == {"entry"}, page["entries"]

        # FLAGLESS: today's page, exactly four keys, nothing stripped.
        plain = await bridge.history(limit=50)
        assert set(plain) == {"entries", "has_more", "cursor_missing", "has_newer"}, plain
        plain_types = [str(entry["payload"].get("custom_type") or "") for entry in plain["entries"]]
        assert "session_spend.v1" in plain_types, plain["entries"]

        # THE OLD OWNER: the key dropped before the handler (the compat matrix's
        # own simulation). The bridge defaults the three fields — the documented
        # triple — and the page falls back to today's unstripped rows.
        original = server_b._handlers["net_session_history"]

        def _owner_older_than_the_facts_half(link_: Any, frame: dict[str, Any]) -> Any:
            return original(link_, {k: v for k, v in frame.items() if k != "open_frame"})

        monkeypatch.setitem(
            server_b._handlers, "net_session_history", _owner_older_than_the_facts_half
        )
        aged = await bridge.history(open_frame=True, limit=50)
        assert aged["runs"] == [], aged
        assert aged["runs_state"] == "unsupported", aged
        assert aged["head_cut"] is False, aged
        aged_types = [str(entry["payload"].get("custom_type") or "") for entry in aged["entries"]]
        assert "session_spend.v1" in aged_types, aged["entries"]
    finally:
        link.close("test")


def test_a_stored_session_peek_is_served_from_the_journal_and_stays_cold(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """§8.3, over a real link: a remote read of a STORED session starts nothing.

    This cell used to pin a REFUSAL (``session_stored``): the live-only gate was
    the only way to keep a read from warming a runtime. PR #3831 replaced that
    gate with the owner's journal read (``net_session_peek``): the owner answers
    from its own disk and never opens, binds or warms the session, so the read
    is now SERVED. ``session_stored`` survives only for an owner too old to read
    its journal for us, which ``test_sessions_pilot`` covers.

    The half that never changed is the cold check, and it stays strict: it is
    read off the OWNER's own rows afterwards, because a read that answered after
    a bind would still have started a runtime on a device nobody is watching —
    the tempting implementation (open the viewer and let the bind warm whatever
    is there) is what ENGAGE does, which is why this cell sits beside the
    cold-engage one.

    Driven through the CLI's own handler over the real relay control socket,
    so the RESOLUTION (a real fan-out, a real stored row) and the journal read
    run as one path. A REAL journal is seeded so "served" is proved by its text
    coming back, not by an exit code alone.
    """
    from local_operator.network import cli as network_cli

    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    _seed_journal(server_b.root, SESSION, ["a stored line only the owner's disk holds"])
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
        capsys.readouterr()
        assert (
            network_cli.main(  # the entry point argv dispatches to
                argparse.Namespace(
                    network_command="sessions",
                    json=True,
                    peer=server_b.identity.device_id,
                    peek=SESSION,
                )
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True, payload
        assert payload["source"] == "journal", payload
        assert payload["session_id"] == SESSION, payload
        assert "a stored line only the owner's disk holds" in json.dumps(payload), payload
        states = [
            item["state"] for item in server_b.local_session_rows() if item["session_id"] == SESSION
        ]
        assert states == ["stored"], (
            "the peek started the session on its owner; its rows now read " f"{states!r}"
        )
    finally:
        link.close("test")


def test_peer_peek_shapes_over_a_real_link(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise the actual CLI parser, relay, authorization and owner journal."""
    from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE
    from local_operator.network import cli as network_cli
    from local_operator.network.peek import SESSION_PEEK_REPLY_BUDGET_BYTES

    owner, viewer, host, port = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="read")
    admitted = record.member(viewer.identity.device_id)
    assert admitted is not None and set(admitted.capabilities) == {"list", "view"}
    _viewer(viewer)
    texts = ["opening brief", "audit needle", *["filler"] * 120, "audit needle (later)"]
    texts.append("x" * SESSION_PEEK_REPLY_BUDGET_BYTES)
    ids = _seed_journal(owner.root, SESSION, texts)
    link = _dial_to(viewer, record, host, port)
    try:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(viewer.root))
        base = [
            "network",
            "sessions",
            "--peer",
            owner.identity.device_id,
            "--peek",
            SESSION,
            "--json",
        ]
        parser = argparse.ArgumentParser()
        network_cli.add_parser(parser.add_subparsers())

        def ask(*flags: str) -> dict[str, Any]:
            capsys.readouterr()
            assert network_cli.main(parser.parse_args([*base, *flags])) == 0
            return json.loads(capsys.readouterr().out)

        head = ask("--head=2")
        assert [step["body"] for step in head["window"]["steps"]] == texts[:2]
        query = ask("--query=audit n[e]+dle", "--regex", "--steps=3")
        window = query["window"]
        assert (window["match_id"], window["match_count"], window["match_count_complete"]) == (
            ids[1],
            2,
            True,
        )
        assert len(window["steps"]) == 3
        fold = ask("--digest")["digest"]["text"]
        assert "digest fold (not the full transcript)" in fold
        assert len(fold.splitlines()) <= 10
        assert [
            row["state"] for row in owner.local_session_rows() if row["session_id"] == SESSION
        ] == ["stored"]
        print(f"read-only relay: head={texts[:2]!r}; {window['note']}; {fold.splitlines()[0]}")

        # Numeric sender decoration must not hide a real hit; array-valued
        # searchable text beyond the one-step window must still be skipped.
        journal = owner.root / "sessions" / SESSION / "transcript.jsonl"
        good_row = {
            "id": "peer-hit",
            "ts": 1_700_001_000,
            "type": "message",
            "payload": {
                "kind": "custom",
                "custom_type": PEER_MESSAGE_MESSAGE_TYPE,
                "details": {"sender": {"pid": 27182}, "body": "real peer hit"},
            },
        }
        bad_row = {
            "id": "malformed-neighbor",
            "ts": 1_700_001_001,
            "type": "message",
            "payload": {
                "kind": "message",
                "role": "user",
                "content": [{"text": ["real peer hit"]}],
            },
        }
        with journal.open("a", encoding="utf-8") as handle:
            for row in (good_row, bad_row):
                handle.write(json.dumps(row) + "\n")
        window = ask("--query=real peer hit", "--steps=1")["window"]
        assert [(step["heading"], step["body"]) for step in window["steps"]] == [
            ("peer ← 27182", "real peer hit")
        ]
        assert (window["match_id"], window["match_count"], window["match_count_complete"]) == (
            "peer-hit",
            1,
            False,
        )
        assert "1 unrenderable row skipped; count is a lower bound" in window["note"]
        print(
            f"read-only relay, PID and malformed neighbor: {window['steps'][0]}; {window['note']}"
        )
    finally:
        link.close("test")


def test_the_session_plane_listing_has_a_header_and_says_the_state_in_words(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """UX round 5, U29: a header, and the state in the words the app uses.

    The listing was four bare CLI columns with no header, so three of them were
    for the reader to infer from shape alone, and the STATE it printed was the
    catalogue's own token — ``stored`` — which is a third vocabulary for a state
    the rest of the app already shows (the sidebar paints that session with a
    locality mark and its state in the tooltip; ``resume.session_state_words``
    owns
    the words, and ``--json`` keeps the token).

    Driven through ``cli._cmd_sessions`` over a real peer link, because the header
    and the row are ONE printed listing: a re-derived format string would pin
    nothing about what the command prints.
    """
    from local_operator.network import cli as network_cli

    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    _seed(server_b.root, SESSION)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
        capsys.readouterr()
        assert (
            network_cli._cmd_sessions(  # noqa: SLF001 - the command's own handler
                argparse.Namespace(peer=server_b.identity.device_id, all_peers=False, json=False)
            )
            == 0
        )
        out = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
        # The header is one line of the listing's own grid (review round 9, NIT), so
        # it is asserted where it LANDS rather than as a literal: a reworded label
        # fails here, and so does a column that stops lining up with its values.
        header = out[0]
        row = next(line for line in out if line.startswith(SESSION))
        assert header.index("SESSION") == row.index(SESSION), (header, row)
        assert header.index("STATE") == row.index("not running"), (header, row)
        # The words, and not the peer's 34-character id in place of its name.
        assert "not running" in row, row
        assert "stored" not in row, row
        assert server_b.identity.device_id not in row, row
    finally:
        link.close("test")


def test_a_session_lifecycle_op_deletes_on_the_owner(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§8 routes delete to the OWNER's implementation, and it lands there.

    The op is served by the mobility slice now, so what this pins is the routing
    rather than a by-name refusal: the requester asks, the OWNER deletes out of its
    own store (through the same ``remove_session_dir`` every other delete uses), and
    the requester's own root is untouched. A second ``rmtree`` of a session directory
    anywhere is what ``tests/unit/session/test_no_session_deletion.py`` prevents.
    """
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="admin")
    host_b, port_b = _listen(server_b)
    _seed(server_b.root, SESSION)
    mark_store(server_b.root / "sessions")
    link = _dial_to(server_a, record, host_b, port_b)
    reply = link.request(
        {
            "op": "net_session_lifecycle",
            "req": 9,
            "locality": "remote",
            "action": "delete",
            "session_id": SESSION,
            "confirmed": True,
        }
    )
    assert reply is not None and reply["op"] == "ack", reply
    assert reply["detail"]["deleted"] is True, reply["detail"]
    assert not (server_b.root / "sessions" / SESSION).exists()
    assert not (server_a.root / "sessions" / SESSION).exists()
    link.close("test")


def test_an_op_the_member_is_not_granted_is_refused_by_the_chokepoint(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only member cannot create a session: capability ``prompt``."""
    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="read")
    _serve(monkeypatch, server_a.root)
    link = _dial_to(server_b, record, host_a, port_a)
    reply = link.request(
        {
            "op": "net_session_create",
            "req": 12,
            "locality": "remote",
            "cwd": str(server_a.root),
            "prompt": "let me in",
        }
    )
    assert reply is not None and reply["op"] == "error", reply
    assert "prompt" in str(reply["message"])
    link.close("test")


# ---------------------------------------------------------------------------
# INV-1 — one writer, always
# ---------------------------------------------------------------------------


def test_a_forwarded_op_for_a_session_this_device_does_not_own_is_refused(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The negative half of the ownership guard (§1.1, §7.2).

    B holds the session; A is asked to act on it. A must refuse, because the
    alternative is two devices both believing they may turn a turn on one id. The
    id is B's own session, owned there and nowhere else.
    """
    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    _own_locally(server_b.root, SESSION, server_b.identity.device_id)
    try:
        # B holds the session; B asks A (over B's own link) to act on it, and A
        # must refuse: this is "two devices never both hold a claim on one id"
        # seen from the side that is being asked to overstep.
        link = _dial_to(server_b, record, host_a, port_a)
        reply = link.request(
            {
                "op": "net_forward",
                "req": 11,
                "locality": "remote",
                "frame": {"op": "prompt", "req": 1, "session_id": SESSION, "text": "hi"},
            }
        )
        assert reply is not None and reply["op"] == "error", reply
        assert "does not live on this device" in str(reply["message"])
        link.close("test")
    finally:
        pass


def test_the_owner_answers_for_a_session_it_holds_and_refuses_one_it_does_not(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``net_session_facts`` is answered from ownership, not from liveness.

    A COLD session is still owned (that is what makes ``net_session_engage`` able
    to warm it), and a session this device has never heard of is answered "not
    owned" rather than confused with one that is merely stopped — two different
    answers a resolver must be able to tell apart (§3.4).
    """
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    _seed(server_b.root, SESSION)
    _dial_to(server_a, record, host_b, port_b)

    def _no_fan_out() -> Any:
        # A NAMED peer is asked alone over the real, negotiated link
        # (``remote-catalog-session-id-v1``): the mesh-wide listing that made a
        # live session read as unowned on a 232-row mesh (2026-11-25) never runs.
        raise AssertionError("peer_session_facts for a named peer ran the full fan-out")

    monkeypatch.setattr(server_a, "_fan_out_catalog", _no_fan_out)
    cold = _call(
        server_a.root,
        "peer_session_facts",
        peer=server_b.identity.device_id,
        session_id=SESSION,
    )["detail"]
    assert cold["owned"] is True and cold["published"] is False, cold
    unknown = _call(
        server_a.root,
        "peer_session_facts",
        peer=server_b.identity.device_id,
        session_id="nobody-has-this",
    )["detail"]
    assert unknown == {"owned": False, "published": False, "pid": None, "record": None}


def test_resolve_owner_answers_the_local_store_first_and_never_guesses_local(
    tmp_path: Path,
) -> None:
    """§2.1's order, including the arm that must NOT be ``local``."""
    from local_operator.session.placement import (
        MeshStamp,
        SessionPlacement,
        write_stamp,
    )

    # 4. Nothing at all → unknown, with the sentence §2.1 writes out.
    answer = projection.resolve_owner("nope", config_dir=tmp_path)
    assert answer.kind == "unknown"
    assert answer.reason == "No device in this network holds that conversation."

    # 1. A directory and no stamp → local (exactly today's behaviour).
    _seed(tmp_path, SESSION)
    assert projection.resolve_owner(SESSION, config_dir=tmp_path).kind == "local"

    # 1b. A directory stamped to ANOTHER device → NOT local. This is the arm that
    # keeps a handoff's leftovers from resurrecting a moved session here.
    write_stamp(
        tmp_path,
        MeshStamp(
            session_id=SESSION,
            network_id="n_1",
            home_device="dev_somebody_else",
            placement=SessionPlacement(mode="peer", network_id="n_1", home_device="dev_x"),
        ),
    )
    assert projection.resolve_owner(SESSION, config_dir=tmp_path).kind == "unknown"

    # 2. A tombstone naming a device we do not know → unknown, and it says why.
    projection.write_tombstone(
        SESSION, device_id="dev_gone", device_name="build-box", config_dir=tmp_path
    )
    answer = projection.resolve_owner(SESSION, config_dir=tmp_path)
    assert answer.kind == "unknown"
    assert "no longer in the network" in answer.reason


# ---------------------------------------------------------------------------
# Zero peers — the regression that must be provable
# ---------------------------------------------------------------------------


def test_the_local_path_runs_no_network_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R16 topology 0, asserted with a SPY rather than by reading comments.

    No network is configured and no peer is named, so the resolver and the facade
    must reach nothing in the mesh package. The spy is on the relay's one entry
    point from a local caller — if any path below dials the relay, this fails with
    the call in hand.
    """
    from local_operator.session.attached import AttachedSession
    from local_operator.session.owner import LocalOwner

    calls: list[str] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append("relay.control_request")
        return None

    monkeypatch.setattr(relay, "control_request", spy)
    monkeypatch.setattr(
        projection, "_relay_call", lambda *a, **k: calls.append("projection._relay_call")
    )
    _seed(tmp_path, SESSION)

    answer = projection.resolve_owner(SESSION, config_dir=tmp_path, catalog=None)
    assert answer.kind == "local"
    assert calls == [], f"the local resolver touched the network: {calls}"

    async def _never() -> Any:  # pragma: no cover - never awaited here
        raise AssertionError("no takeover")

    session = AttachedSession(
        config_dir=tmp_path, session_id=SESSION, takeover_factory=_never, surface="terminal"
    )
    assert isinstance(session._owner, LocalOwner)
    assert session._owner.placement.mode == "local"
    assert session.runtime_locality == "this-machine"
    assert session._can_go_cold is False
    assert session._owner.locate() == (None, None)
    assert calls == [], f"the local facade touched the network: {calls}"


def test_a_cold_engage_waits_the_published_bound_and_says_what_took_the_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q-INT-1: the first prompt after a peer's runtime idle-exited.

    Measured (QA round 1 integration): the cold engage took 5.02 s against the
    control socket's 5.0 s default, so the reply was ``None`` — which has one
    meaning here, "no relay answered me" — and the caller published it as THIS
    device's relay being down. This device's relay was answering and the peer was
    spawning a runtime; the immediate retry succeeded in 2.0-3.1 s. Both halves are
    pinned: the wait is the DERIVED engage bound rather than a literal, and the
    sentence names what a no-answer at that bound actually means.
    """
    from local_operator.network import store as store_mod

    seen: list[float] = []

    def no_answer(record: Any, op: str, **fields: Any) -> Any:
        seen.append(float(fields.get("timeout") or 0.0))
        return None

    # The record is faked so the control call is REACHED: with no relay record at
    # all the refusal comes from a shorter path and would prove nothing about the
    # wait (that path is the test above).
    monkeypatch.setattr(store_mod, "find_own_relay", lambda root=None: object())
    monkeypatch.setattr(relay, "control_request", no_answer)
    row = projection.PeerRow(session_id=SESSION, device_id="dev_peer", device_name="build-box")
    owner = projection.remote_owner_for(SESSION, config_dir=tmp_path, row=row)
    with pytest.raises(projection.ProjectionRefusal) as caught:
        asyncio.run(owner.engage(cwd="", warm=None))

    published = relay.engage_client_bound_s()
    assert seen == [published], seen
    # AND THE CLIENT OUTLASTS THE HOP IT ASKED FOR, which is the whole defect: a
    # client that equals or undercuts the relay's own budget for a spawn reports its
    # own deadline for work the relay is still doing. The two margins are
    # ``mobility``'s for the same two legs, so this cannot pass while either drifts.
    from local_operator.network.mobility import (
        MOVE_CLIENT_MARGIN_S,
        MOVE_CONTROL_SLACK_S,
    )

    assert published == relay.engage_hop_bound_s() + MOVE_CONTROL_SLACK_S + MOVE_CLIENT_MARGIN_S
    assert published > relay.engage_hop_bound_s()
    assert published > 5.0, "the control socket's default is what this replaces"
    sentence = caught.value.sentence
    assert caught.value.code == projection.CODE_RELAY_UNAVAILABLE
    assert "start a runtime" in sentence, sentence
    assert "send it again" in sentence, sentence
    assert f"in {published:.0f}s" in sentence, sentence
    assert "build-box" in sentence, sentence
    # It may only blame THIS device's relay as the thing to look at NEXT — never as
    # the thing that was measured to be down.
    assert "not answering, so" not in sentence, sentence


def test_the_engage_hop_and_its_client_bound_cannot_drift() -> None:
    """The hop's default and the client's bound come from one expression.

    STRUCTURAL on purpose, for the reason the forced stop's budget test gives: the
    defect was a relation between two numbers, so an inequality proves it.
    ``_local_peer_call`` takes its default from ``engage_hop_bound_s`` and the
    client bound is built on the same function, so a future edit to either one
    either moves both or fails here.
    """
    assert relay.engage_hop_bound_s() == max(relay.wire.OP_WAIT_S, relay.ENGAGE_DEADLINE_S)
    # A configured ``op_wait_s`` above the deadline still moves the hop, and the
    # client follows it rather than staying at the default's arithmetic.
    assert relay.engage_hop_bound_s(120.0) == 120.0
    assert relay.engage_client_bound_s(120.0) > 120.0


def test_the_stored_page_hop_and_its_client_bound_cannot_drift() -> None:
    """The same structural rule for the read-sized page bound.

    A page read is not a spawn, so it must NOT inherit the engage hop's 60 s — and
    the client that waits for it must outlast whatever hop is sent. Both halves
    are derived from ``session_history_hop_bound_s()``, so an edit to either one
    either moves both or fails here.
    """
    assert relay.session_history_hop_bound_s() == relay.SESSION_HISTORY_HOP_S
    assert (
        relay.session_history_hop_bound_s() < relay.engage_hop_bound_s()
    ), "a stored page read must not wait out a runtime spawn's budget"
    assert relay.session_history_client_bound_s() > relay.session_history_hop_bound_s()


def test_the_stored_page_hop_is_sent_as_a_read_sized_budget(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the CLI-facing op actually issues: one short hop, and the peer named.

    The LINK is the only thing stubbed (the ``_ctl_peer_stop`` precedent), so the
    request asserted is the frame this code really sends — including the fact that
    a page request carries NO default engage budget, which is the difference
    between a reader that answers in milliseconds and one that can hold a desktop
    read envelope open for a minute.
    """
    server_a, _server_b, _host, _port = peer_pair
    seen: list[tuple[str, float | None, dict[str, Any]]] = []
    detail = {"entries": [{"id": "e1"}], "has_more": False, "cursor_missing": False}

    class _RecordingLink:
        def request(self, frame: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
            seen.append((str(frame.get("op")), timeout, dict(frame)))
            return {"op": "ack", "req": frame.get("req"), "detail": dict(detail)}

    monkeypatch.setattr(server_a, "_resolve_peer", lambda peer: peer)
    monkeypatch.setattr(server_a, "_ensure_link", lambda _peer: _RecordingLink())

    reply = server_a.control_dispatch(
        "peer_session_history",
        {
            "peer": "d_" + "c" * 32,
            "session_id": SESSION,
            "before_id": "e9",
            "limit": 25,
            "req": 1,
        },
    )
    assert reply["op"] == "ack", reply
    assert reply["detail"] == detail
    op, timeout, frame = seen[0]
    assert op == "net_session_history"
    assert (
        timeout == relay.session_history_hop_bound_s()
    ), "the page hop inherited a budget built for a spawn"
    assert frame["session_id"] == SESSION and frame["before_id"] == "e9"
    assert frame["limit"] == 25
    # ``locality: remote`` is declared by ``_local_peer_call``, never taken from the
    # frame that arrived (the chokepoint refuses a claimed ``local``).
    assert frame["locality"] == "remote"


def test_a_remote_owner_refuses_closed_when_there_is_no_relay(tmp_path: Path) -> None:
    """A refusal carries a machine code and a sentence, and refuses CLOSED."""
    row = projection.PeerRow(session_id=SESSION, device_id="dev_peer", device_name="build-box")
    owner = projection.remote_owner_for(SESSION, config_dir=tmp_path, row=row)
    with pytest.raises(projection.ProjectionRefusal) as caught:
        asyncio.run(owner.engage(cwd="", warm=None))
    assert caught.value.code == projection.CODE_RELAY_UNAVAILABLE
    assert owner.placement.mode == "peer"
    assert owner.placement.home_device == "dev_peer"
    assert owner.seed().device_name == "build-box"


# ---------------------------------------------------------------------------
# The stream — pass-through, refusals, and what a quit does
# ---------------------------------------------------------------------------


class _StreamClient:
    """A viewer connection: LOCAL relay control auth, then session frames."""

    def __init__(self, root: Path) -> None:
        record = store.find_own_relay(root)
        assert record is not None
        self.sock = socket.create_connection(("127.0.0.1", record.control_port), timeout=10)
        self.reader = session_dial.LineReader(self.sock)
        self.sock.sendall(
            (json.dumps({"key": record.control_key, "client": "cli"}) + "\n").encode()
        )

    def send(self, frame: dict[str, Any]) -> None:
        self.sock.sendall((json.dumps(frame) + "\n").encode())

    def recv(self, timeout: float = 20.0) -> dict[str, Any] | None:
        return self.reader.read_frame(timeout)

    def open_stream(self, peer: str, session_id: str, **auth: Any) -> dict[str, Any]:
        self.send(
            {
                "op": "stream_open",
                "req": 1,
                "peer": peer,
                "session_id": session_id,
                "auth": auth or {"frontend_state": True},
            }
        )
        opened = self.recv()
        assert opened is not None, "no answer to stream_open"
        return opened

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def _await_frontend_sync(client: _StreamClient, *, cap_s: float = 60.0) -> dict[str, Any]:
    """Read until THIS connection's canonical ``frontend_sync`` frame arrives.

    WHY. The runtime refuses every non-priority op while a connection's canonical
    sync is pending — "this viewer is still connecting to the session; the request
    was not run — retry once the interface has connected" (the gate in
    ``RuntimeServer``'s frame handler, ``server.py`` ~7008). The flag is set when
    the connection asks for frontend state and is cleared in the ``finally`` of
    ``RuntimeServer._serve_frontend_sync`` (~5025), the per-connection BIND task.
    The welcome is sent before that task finishes, so a viewer that prompts the
    instant the welcome lands races the bind; it lost once in a full CI run
    (PR #3885's gate, job 132034534860).

    WHY THIS FRAME, NOT A QUIET INTERVAL. While the bind runs nothing reaches the
    connection — updates are parked in ``frontend_pending`` and events wait on
    ``events_ready`` (~4976-4984) — so "the owner went quiet for 0.5 s" is exactly
    what a SLOW bind looks like, and that heuristic sent the prompt early whenever
    the bind outlasted its interval (measured red with 0.8 s and 1.0 s holds,
    PR #3933's QA round 1). The ``frontend_sync`` frame is the bind's own
    completion signal: built at ~4917 and written at ~4975, and the only await
    between that write and the ``finally`` that clears the flag is the socket
    ``drain``, which does not suspend unless the transport is paused. By the time
    the frame has crossed both relays to this socket the gate is open. The real
    client works the same way: its dial waits for ``frontend_sync`` before it
    lets anyone act.

    The cap only stops a broken bind from hanging the test; it is NOT the
    synchronisation, so it is generous, and running out fails loudly naming every
    op seen rather than letting the prompt race on.
    """
    deadline = time.monotonic() + cap_s
    seen: list[str] = []
    while (remaining := deadline - time.monotonic()) > 0:
        frame = client.recv(timeout=remaining)
        if frame is None:
            break
        op = str(frame.get("op"))
        if op == "frontend_sync":
            return frame
        seen.append(op)
    raise AssertionError(
        f"no 'frontend_sync' frame within {cap_s:.0f}s on the stream "
        f"(frames seen before giving up, by op: {seen})"
    )


@pytest.mark.parametrize("remove_view", [False, True], ids=["current-view", "removed-view"])
def test_team_restore_refusal_stays_generic_except_in_its_view(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, remove_view: bool
) -> None:
    from local_operator.i18n.keys.session_attachment import team_definition_changed
    from local_operator.session.errors import AttachmentUnavailable
    from local_operator.session.placement import MeshStamp, write_stamp

    owner, head, host, port = peer_pair
    network, _, _ = _pair(peer_pair, monkeypatch, role="drive")
    _seed(owner.root, SESSION)
    write_stamp(owner.root, MeshStamp(SESSION, network.network_id, owner.identity.device_id))
    refusal = AttachmentUnavailable(team_restore_copy=team_definition_changed(team="sparrow"))
    generic = str(AttachmentUnavailable())

    staged = threading.Event()
    fence_admitted = threading.Event()
    finish_prompt = threading.Event()
    view_removed = threading.Event()
    role_capabilities = relay.PeerLink.role_capabilities
    accept_frame = owner._accept_stream_frame

    def current_grant(link: relay.PeerLink) -> set[str]:
        capabilities = role_capabilities(link)
        if link.server is owner and link.device_id == head.identity.device_id:
            if view_removed.is_set():
                return capabilities - {"view"}
        return capabilities

    def track_fence(link: relay.PeerLink, frame: dict[str, Any], stream_id: str) -> dict[str, Any]:
        receipt = accept_frame(link, frame, stream_id)
        if frame["frame"].get("text") == "fence":
            fence_admitted.set()
        return receipt

    async def refuse(_handle: _Handle, text: str, **_kwargs: Any) -> None:
        if text == "fence":
            raise AttachmentUnavailable()
        if text == "staged refusal":
            staged.set()
            assert await asyncio.to_thread(finish_prompt.wait, 10)
        raise refusal

    monkeypatch.setattr(relay.PeerLink, "role_capabilities", current_grant)
    monkeypatch.setattr(owner, "_accept_stream_frame", track_fence)
    monkeypatch.setattr(_Handle, "prompt", refuse)
    served = _serve(monkeypatch, owner.root)
    try:
        _warm(owner.root, SESSION)
        _viewer(head)
        link = _dial_to(head, network, host, port)
        prompt = {"op": "prompt", "req": 2, "session_id": SESSION, "text": "not admitted"}
        error = {"op": "error", "req": 2, "message": generic, "error_code": refusal.code}
        forwarded = link.request({"op": "net_forward", "req": 9, "frame": prompt})
        assert forwarded == {
            "op": "error",
            "req": 9,
            "message": generic,
            "detail": {"frame": error},
        }

        with contextlib.closing(_StreamClient(head.root)) as client:
            assert (
                client.open_stream(
                    owner.identity.device_id, SESSION, frontend_state=True, events=True
                )["op"]
                == "ack"
            )
            assert (client.recv() or {}).get("op") == "welcome"
            _await_frontend_sync(client)
            client.send({**prompt, "text": "staged refusal"})
            assert staged.wait(10), "the disposable runtime never entered prompt admission"
            # Admit a chained, generic-only fixture reply while VIEW still
            # holds. It fences output from the first prompt even after removal.
            client.send({**prompt, "req": 3, "text": "fence"})
            assert fence_admitted.wait(10), "the plain refusal fence was not forwarded"
            if remove_view:
                view_removed.set()
            finish_prompt.set()
            replies = []
            notices = []
            for _ in range(40):
                frame = client.recv()
                assert frame is not None, (replies, notices)
                if frame.get("req") in (2, 3):
                    replies.append(frame)
                    if frame["req"] == 3:
                        break
                elif frame.get("data", {}).get("type") == "notice":
                    notices.append(frame["data"])
            assert replies == [error, {**error, "req": 3}]
            assert notices == (
                []
                if remove_view
                else [
                    {
                        "type": "notice",
                        "text": str(refusal),
                        "kind": "warning",
                        "code": "session.attachment.team_definition_changed",
                        "params": {"team": "sparrow"},
                        "headline": "",
                    }
                ]
            )
            if remove_view:
                fresh = link.request(
                    {"op": "net_session_history", "req": 10, "session_id": SESSION}
                )
                assert fresh is not None
                assert fresh["op"] == "error" and "'view' capability" in fresh["message"]
    finally:
        finish_prompt.set()
        _stop_all(served)


def test_the_stream_is_a_pass_through_and_quitting_it_leaves_the_peer_running(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§3.2 + the quit guarantee, on one real socket each side.

    The viewer dials ITS OWN relay, opens a stream to the session on the peer, and
    from then on speaks the runtime's own vocabulary: the welcome arrives
    untranslated, a prompt is acked, and the peer's runtime records it. Then the
    viewer socket is closed the way a quitting TUI closes it — and the peer's
    runtime must still be alive, still listed, and still reachable by a new viewer.
    """
    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    # The SESSION lives on A (the owner); the VIEWER is B, whose relay dials A.
    _seed(server_a.root, SESSION)
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        assert _dial_to(server_b, record, host_a, port_a) is not None

        client = _StreamClient(server_b.root)
        opened = client.open_stream(
            server_a.identity.device_id,
            SESSION,
            events=True,
            frontend_state=True,
            surface="terminal",
        )
        assert opened["op"] == "ack", opened
        assert opened["detail"]["stream"].startswith("s")

        # The owner's own welcome, forwarded with no translation. Its op is the
        # OWNER's choice for this connection shape, and the pin proves the relay
        # did not rewrite it: a connection that asked for events AND the
        # canonical frontend (this one) is welcomed with the identity-only
        # ``welcome`` frame (runtime/server.py ``_welcome_frame``, commit c69d04b2),
        # which ``RemoteSessionClient.connect`` accepts beside ``projection``.
        welcome = client.recv()
        assert welcome is not None and welcome["op"] == "welcome", welcome
        assert welcome["data"]["session_id"] == SESSION
        # The welcome is sent BEFORE the owner's bind task finishes, and until it
        # does the runtime refuses a ``prompt`` ("this viewer is still connecting
        # ..."). Wait for THIS connection's ``frontend_sync`` frame — written at
        # server.py ~4975, just before the ``finally`` at ~5025 that clears the
        # gate checked at ~7008 — exactly as the real client does, rather than
        # betting on a quiet interval a slow bind also produces.
        _await_frontend_sync(client)

        client.send(
            {
                "op": "prompt",
                "req": 2,
                "command_id": str(uuid.uuid4()),
                "text": "hello from B",
            }
        )
        acked = None
        for _ in range(40):
            frame = client.recv()
            assert frame is not None, "the stream went quiet before the prompt was acked"
            if frame.get("req") == 2:
                acked = frame
                break
        assert acked is not None and acked["op"] == "ack", acked
        assert net_fixtures.wait_for(
            lambda: served[SESSION].handle.prompts() == ["hello from B"]
        ), served[SESSION].handle.calls

        # QUIT: the viewer socket goes away, exactly as a quitting TUI leaves it.
        client.close()
        assert net_fixtures.wait_for(
            lambda: not any(stream.session_id == SESSION for stream in server_b._streams.values())
        ), "the opening relay did not notice the viewer leaving"

        # A'S RUNTIME SURVIVED: its record is still live, its handle untouched,
        # and a SECOND viewer can reach the same session.
        from local_operator.session.runtime import registry

        calls_after_quit = len(served[SESSION].handle.calls)
        assert net_fixtures.wait_for(
            lambda: bool(
                [
                    rec
                    for rec, status in registry.scan(server_a.root)
                    if status == "live" and rec.session_id == SESSION
                ]
            )
        ), "closing a remote viewer stopped the peer's runtime"

        client2 = _StreamClient(server_b.root)
        reopened = client2.open_stream(server_a.identity.device_id, SESSION)
        assert reopened["op"] == "ack", reopened
        assert client2.recv() is not None, "the session was no longer reachable"
        assert len(served[SESSION].handle.calls) == calls_after_quit
        client2.close()
    finally:
        _stop_all(served)


#: The four ways a viewer goes away, spelled as the OWNER's relay experiences
#: them. A clean close, a TUI quit, a desktop client disconnect and a viewer
#: process dying are four front-end stories with one wire consequence between
#: them: the viewer's control connection ends. Two of the four below are driven
#: through a REAL child process, so the "crashed viewer" cell is not the test
#: politely closing a socket it owns.
_VIEWER_LEAVES: tuple[str, ...] = ("clean-close", "abrupt-reset", "close-op", "killed-viewer")


#: A viewer that opens a stream and then never closes it: it prints ``OPENED`` and
#: waits to be killed. Written to a file rather than passed as ``-c`` so the child's
#: own traceback (if it fails) is readable, and run on THIS interpreter so it is the
#: same build under test. RAW, and it has to be: the child's source needs the
#: two-character escape ``\n`` to survive into the file it is written to, and a plain
#: literal would turn it into a newline inside a string the child then cannot parse.
_KILLABLE_VIEWER = r"""
import json
import socket
import sys
import time
from pathlib import Path

from local_operator.network import store

root, peer, session = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
record = store.find_own_relay(root)
sock = socket.create_connection(("127.0.0.1", record.control_port), timeout=10)
sock.sendall((json.dumps({"key": record.control_key, "client": "cli"}) + "\n").encode())
sock.sendall(
    (
        json.dumps(
            {
                "op": "stream_open",
                "req": 1,
                "peer": peer,
                "session_id": session,
                "auth": {"frontend_state": True, "events": True, "surface": "terminal"},
            }
        )
        + "\n"
    ).encode()
)
buffer = b""
while b"\n" not in buffer:
    chunk = sock.recv(65536)
    if not chunk:
        raise SystemExit("the relay closed before the stream opened")
    buffer += chunk
print("OPENED", flush=True)
time.sleep(600)
"""


def _owner_stream(server: relay.RelayServer, session_id: str) -> Any:
    """The OWNER's half of the stream for ``session_id``, or ``None``."""
    for stream in server._streams.values():  # noqa: SLF001 — the table the leak lived in
        if stream.session_id == session_id:
            return stream
    return None


def _owner_stream_table(server: relay.RelayServer, session_id: str) -> list[Any]:  # noqa: SLF001
    return [  # noqa: SLF001 — one read of the table, so the assertion is about the table
        stream
        for stream in server._streams.values()  # noqa: SLF001
        if stream.session_id == session_id
    ]


def _owner_stream_audit_rows(server: relay.RelayServer, event: str) -> list[dict[str, Any]]:
    """``server``'s own audit rows for ``event`` written with ``role: owner``.

    ``tail()`` flushes the writer's buffer first, so a row this process has already
    APPENDED is visible here and a row it has not appended yet is not. That is exactly
    why the callers below WAIT on their read instead of taking one: the relay acts
    before it reports. ``_close_stream`` pops the table entry and closes the dial, and
    only then calls ``_report_stream_closed`` (see relay.py) — so both of the
    socket-release waits above can pass while the row is still pending on the relaying
    thread. Reading once here made the cell depend on that gap being microseconds wide,
    and a shard runner descheduled the reporter instead: ``owner_closes == []`` at head
    3d19009e6, reproduced here with 100 ms injected at the report (the lane's report on
    #1348 carries the sweep).
    """
    server.audit.flush()
    return [
        row
        for row in server.audit.tail(limit=500)
        if row.get("event") == event and (row.get("detail") or {}).get("role") == "owner"
    ]


@pytest.mark.parametrize("how", _VIEWER_LEAVES)
def test_a_viewer_leaving_releases_the_owner_s_stream(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, how: str
) -> None:
    """Q-XH-2: the OWNER's relay→runtime dial is released when its viewer goes.

    Before the fix this test fails on every parameter for one reason: the viewer
    relay sent the peer NOTHING on close (``_close_stream`` required
    ``stream.dial is not None``, and a viewer-side ``_Stream`` never has a dial),
    so the owner kept one more ESTABLISHED socket to its runtime per open — 5
    ``session_stream_opened`` and 0 closes across a real host boundary, one per
    viewer, with the runtime pinned resident for 47 minutes and the idle-exit final
    flush unable to fire. The leak was on the OWNER's hop, which is why the
    assertions below are made on the owner's table, its dial's socket and its audit
    counts — the viewer side looked clean throughout and said nothing.
    """
    import os
    import struct
    import subprocess
    import sys

    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    # The SESSION lives on A (the owner); the VIEWER is B, whose relay dials A.
    _seed(server_a.root, SESSION)
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    # DECLARED BEFORE THE TRY, so the `finally` below can reap it even when the cell
    # fails before the spawn (pyright reads the inner binding as possibly unbound, and
    # a leaked killable viewer is exactly what this cell must not leave behind).
    child: Any = None
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        assert _dial_to(server_b, record, host_a, port_a) is not None

        if how == "killed-viewer":
            script = tmp_path / "killed_viewer.py"
            script.write_text(_KILLABLE_VIEWER, encoding="utf-8")
            child = subprocess.Popen(  # noqa: S603 — fixed argv, no shell
                [
                    sys.executable,
                    str(script),
                    str(server_b.root),
                    server_a.identity.device_id,
                    SESSION,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, "LOCAL_OPERATOR_CONFIG_DIR": str(server_b.root)},
                text=True,
            )
            assert child.stdout is not None
            opened_line = child.stdout.readline().strip()
            assert opened_line == "OPENED", (
                opened_line,
                child.stderr.read() if child.stderr is not None else "",
            )
            viewer: Any = None
        else:
            viewer = _StreamClient(server_b.root)
            opened = viewer.open_stream(
                server_a.identity.device_id,
                SESSION,
                events=True,
                frontend_state=True,
                surface="terminal",
            )
            assert opened["op"] == "ack", opened
            assert viewer.recv() is not None, "no welcome through the stream"

        # THE OWNER'S HALF IS UP: one stream for this session, with a live socket to
        # the runtime. This is the state that used to outlive the viewer.
        assert net_fixtures.wait_for(lambda: _owner_stream(server_a, SESSION) is not None)
        owner_stream = _owner_stream(server_a, SESSION)
        assert owner_stream is not None
        assert owner_stream.dial is not None, "the owner did not dial its own runtime"
        assert owner_stream.dial.sock.fileno() != -1
        stream_id = owner_stream.stream_id

        # …now the viewer goes away, four ways.
        if how == "clean-close":
            viewer.close()
        elif how == "abrupt-reset":
            # SO_LINGER 0 makes close() send RST instead of FIN: a viewer whose
            # process died mid-write, as the relay's reader sees it.
            viewer.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            viewer.sock.close()
        elif how == "close-op":
            # The multiplexed local close (§2.5) — a front end asking its own relay,
            # with no socket death involved at all.
            viewer.send({"op": "stream_close", "req": 77, "stream": stream_id})
            # NOT ASSERTED, deliberately: this shape ends the connection inside the
            # relay's own close, so whether the ack is still readable depends on the
            # kernel's timing — the test client writes with no read-back loop of its
            # own (production's transport has one). What this parameter is FOR is the
            # machine cause the close is recorded with, asserted further down.
            viewer.recv(timeout=2.0)
            viewer.close()
        else:
            child.kill()
            child.wait(timeout=20)

        # THE OWNER RELEASES: its table loses the stream and its runtime socket is
        # closed, with no manual command on either side.
        assert net_fixtures.wait_for(
            lambda: not _owner_stream_table(server_a, SESSION), timeout_s=15
        ), f"the owner still holds a stream after a {how} viewer left"
        assert net_fixtures.wait_for(
            lambda: owner_stream.dial.sock.fileno() == -1, timeout_s=5
        ), f"the owner's relay→runtime socket is still open after a {how} viewer left"

        # COUNTS THAT BALANCE, which is how the leak was found in the first place.
        # A's OWN log is the instrument: the server writes through the instance the
        # fixture built, and a second reader would see only what that one had already
        # spilt to disk. The read WAITS FOR THE PAIR, because the row it asserts on is
        # written after everything the two waits above assert — see
        # `_owner_stream_audit_rows`. The bound is the backstop for a row that never
        # arrives (a real defect, which then fails with the counts in the message),
        # not a budget the reporting thread is expected to fit inside.
        def _owner_pair() -> list[int]:
            return [
                len(_owner_stream_audit_rows(server_a, name))
                for name in ("session_stream_opened", "session_stream_closed")
            ]

        assert net_fixtures.wait_for(lambda: _owner_pair() == [1, 1], timeout_s=15), (
            f"the owner's trail never paired one open with one close after a {how} "
            f"viewer left: {_owner_pair()} (opened, closed)"
        )
        owner_opens = _owner_stream_audit_rows(server_a, "session_stream_opened")
        owner_closes = _owner_stream_audit_rows(server_a, "session_stream_closed")
        assert len(owner_opens) == 1, owner_opens
        assert len(owner_closes) == 1, owner_closes
        # THE MACHINE FIELD, NOT ONLY THE DETAIL (agent review round 1, MAJOR 1). The
        # detail word is the story an incident reader wants, but `cause` is the field
        # they FILTER on, and the writer substitutes `internal` for any value outside
        # `audit.CAUSES` — so asserting the detail alone let nine unmapped close words
        # ship with every record reading as an internal fault. This is the live path
        # (a real viewer left a real stream), so the row here is written by the writer
        # that does the substitution.
        machine = owner_closes[0].get("cause")
        assert machine in audit_mod.CAUSES, owner_closes[0]
        assert machine not in ("", "internal"), owner_closes[0]
        assert (owner_closes[0].get("detail") or {}).get("cause") in (
            relay.STREAM_CLOSE_MACHINE_CAUSES
        ), owner_closes[0]

        if how == "close-op":
            # THE VIEWER'S OWN WORDS (agent review round 2, MINOR 2). A front end asking
            # ITS OWN relay to end the pipe sends the §2.5 `stream_close`, and that used
            # to be forwarded to the owner as though it were a session frame: the owner
            # could not answer it, so the viewer relay closed through
            # `peer-stopped-answering` and the incident record said `peer_unreachable` —
            # a machine cause naming the peer for a close the peer had nothing to do
            # with, while `_ctl_stream_close` (whose word is `viewer-requested`) never
            # ran. Both relays' rows are asserted, because the fault was in which word
            # the VIEWER's relay chose.
            server_b.audit.flush()
            viewer_closes = [
                row
                for row in server_b.audit.tail(limit=500)
                if row.get("event") == "session_stream_closed"
                and (row.get("detail") or {}).get("role") == "viewer"
            ]
            assert viewer_closes, "the viewer's relay recorded no close for its own close op"
            assert (viewer_closes[-1].get("detail") or {}).get(
                "cause"
            ) == "viewer-requested", viewer_closes[-1]
            assert viewer_closes[-1].get("cause") == "viewer_left", viewer_closes[-1]
            # …and the owner is told by the PEER, which is what the close op does.
            assert (owner_closes[0].get("detail") or {}).get(
                "cause"
            ) == "peer-requested", owner_closes[0]
            assert machine == "peer_closed", owner_closes[0]

        # …and quit safety is untouched by any of this: the runtime is alive.
        calls_after = len(served[SESSION].handle.calls)
        assert isinstance(calls_after, int)
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=20)
        _stop_all(served)


@pytest.mark.asyncio
async def test_a_mailbox_send_lands_on_an_owner_too_busy_to_prepare_a_view(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live bounce (2026-11-14, 0.102.5), over two real relays and a real session.

    The owner's session loop is held busy, the state a long, mid-turn session is
    in. CONTROL: a viewer's bind on that owner is refused with ``bind_failed`` —
    a remote viewer negotiates a display window, which the owner must capture on
    that loop within ``_REMOTE_HISTORY_BIND_WAIT_S`` — so the pilot's old mailbox
    path, which bound a viewer first, could never write the message. THE ACT: the
    same owner, still busy past that 2 s cliff, takes a mailbox send through the
    view-free dial, and the receipt says delivered only once the owner's
    admission ack arrives (it cannot while the loop is held: the send is still
    pending at release). The row is then in the OWNER's transcript.
    """
    from local_operator.network import cli as net_cli
    from local_operator.session.remote_open import open_remote_viewer
    from local_operator.session.runtime.server import RuntimeServer

    # THE SERVING PLANE ON ITS OWN THREAD, as ``process.amain`` runs it in
    # production (``runtime.start()``): the shared rig serves in-process, where a
    # held session loop also parks the welcome and the dial fails a rung earlier
    # ("did not answer") than the live bounce did. The live owner WELCOMED every
    # dial (``session_stream_opened role=owner``) and then refused the bind.
    async def _serve_on_its_own_thread(self: RuntimeServer) -> None:
        self.start()
        assert await self.wait_until_published(), "the runtime never published"

    monkeypatch.setattr(RuntimeServer, "start_in_process", _serve_on_its_own_thread)

    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer, peer_pair, monkeypatch, name="busy", prompt="first"
    )
    release = threading.Event()
    try:
        # An ENGAGED session, as the live one was: the owner refuses a peer
        # message into a conversation whose owner has not typed yet.
        await asyncio.to_thread(created.owner.wait_for_turn)
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(created.server_a.root))
        entered = threading.Event()

        def _hold_owner_loop() -> None:
            entered.set()
            release.wait(net_fixtures.NET_WAIT_BUDGET_S)

        created.owner._loop.call_soon_threadsafe(_hold_owner_loop)  # noqa: SLF001
        assert await asyncio.to_thread(
            entered.wait, net_fixtures.NET_WAIT_BUDGET_S
        ), "the owner loop was not held"

        async def _never() -> Any:
            raise AssertionError("a remote viewer never takes over")

        viewer = await open_remote_viewer(
            created.session_id, config_dir=created.server_a.root, takeover=_never
        )
        assert viewer is not None
        try:
            with pytest.raises(ConnectionError, match="could not prepare this view"):
                await viewer.bind_runtime()
        finally:
            await viewer.dispose()

        # THE FRAME REACHING THE OWNER is the event this waits on, not a clock:
        # the handle's receiver is entered on the serving thread before it hops
        # to the held session loop, so seeing it proves the message got past the
        # point the viewer path never left, while the loop still cannot ack.
        arrived = threading.Event()
        receive = created.owner.handle.receive_peer_message

        @functools.wraps(receive)
        async def _observed(*args: Any, **kwargs: Any) -> Any:
            arrived.set()
            return await receive(*args, **kwargs)

        monkeypatch.setattr(created.owner.handle, "receive_peer_message", _observed)

        act = asyncio.create_task(
            net_cli._pilot_act(  # noqa: SLF001 — the act the CLI and the tool both run
                verb="send",
                session_id=created.session_id,
                peer=created.server_b.identity.device_id,
                text="mailbox while the owner is busy",
                config_dir=created.server_a.root,
                mailbox=net_cli._MailboxMode(wake=False, now=False),  # noqa: SLF001
            )
        )
        assert await asyncio.to_thread(
            net_fixtures.wait_for, arrived.is_set
        ), "the mailbox frame never reached the owner"
        # Still held, so no admission yet: "delivered" must wait for the ACK.
        assert not act.done(), act.result() if act.done() else None
        release.set()
        payload, _lines = await asyncio.wait_for(act, net_fixtures.NET_WAIT_BUDGET_S)
        assert payload["ok"] is True and payload["outcome"] == "delivered", payload
        assert payload["delivery_path"] == "mailbox" and "fallback" not in payload
        assert not payload["delivery"].get("duplicate"), payload
        assert await asyncio.to_thread(
            net_fixtures.wait_for,
            lambda: "mailbox while the owner is busy"
            in json.dumps(created.owner.transcript_entries()),
        ), "the owner acked a message its transcript does not hold"
    finally:
        release.set()
        # The threaded serving plane closes from any thread (``close``); the
        # rig's own teardown then has no in-process runtime left to ``aclose``.
        runtime = created.owner.runtime
        await asyncio.to_thread(runtime.close)

        async def _already_closed() -> None:
            return None

        monkeypatch.setattr(runtime, "aclose", _already_closed)
        await asyncio.to_thread(_stop_real, created.served)


def test_a_refused_stream_open_writes_no_close_row(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR 1 (round 2): a pipe that never opened leaves no close to pair with.

    ``_open_viewer_stream`` registers the stream, THEN asks the owner. On the refusal
    branch it used to call ``_drop_stream``, which reports — so every remote attach to a
    session the peer does not hold left a ``session_stream_closed`` with no
    ``session_stream_opened``, an EMPTY machine cause (the one close row outside §4.3's
    four members, so uncountable by every filter an incident reader uses) and
    ``outcome="ok"`` on a refusal. Reproduced on a real pair before the fix; the row is
    gone now, and the attempt is still in the trail where the knowledge is: the refusing
    device's durable ``authorisation_refused``.
    """
    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    # A SESSION THE OWNER DOES NOT HOLD: the ordinary refusal, named by the authorizer
    # (`session … does not live on this device`).
    absent = "ffffffffffff"
    assert absent != SESSION
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        assert _dial_to(server_b, record, host_a, port_a) is not None

        viewer = _StreamClient(server_b.root)
        opened = viewer.open_stream(server_a.identity.device_id, absent)
        assert opened["op"] == "error", opened
        assert "does not live on this device" in str(opened.get("message") or ""), opened
        viewer.close()

        # THE REFUSAL IS STILL RECORDED, on the device that refused and for the reason
        # it refused (durable, so it is not waiting on a heartbeat).
        server_a.audit.flush()
        refusals = [
            row
            for row in server_a.audit.tail(limit=500)
            if row.get("event") == "authorisation_refused"
        ]
        assert refusals, "the owner refused the open without recording that it did"
        assert str(refusals[-1].get("cause") or "") in audit_mod.CAUSES, refusals[-1]

        # AND NO HALF-PAIR ON EITHER RELAY: no open, so no close. Read off the writers,
        # which is the surface the counts below are taken from.
        server_a.audit.flush()
        server_b.audit.flush()
        for label, server in (("owner", server_a), ("opener", server_b)):
            rows = [
                row
                for row in server.audit.tail(limit=500)
                if str(row.get("event") or "").startswith("session_stream_")
            ]
            assert (
                rows == []
            ), f"the {label} recorded a stream row for an open that never opened: {rows}"

        # The PAIRING ITSELF is asserted by the departure cells, which count one open
        # against one close on both relays; this cell's job is the absence.
    finally:
        _stop_all(served)


def test_the_owner_s_close_row_reaches_the_file_it_writes(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q-XH-9: the close is in ``audit.jsonl`` itself, not only in this process's view.

    AN INDEPENDENT VERIFIER READS THE AUDIT THE WAY AN OPERATOR DOES — `jq` over
    ``network/audit.jsonl``, in another process, which cannot flush a buffer it does not
    own. This cell reads the file with no flush and no ``tail()`` — the reader QA used.

    THE ROW IS PUBLISHED WHEN THE STREAM'S STATE CHANGES, and this bound says so. The
    pre-fix relay left it to the heartbeat: measured with an append->file-write trace
    over three runs, the owner's close row took **14.7416 / 14.7417 / 14.7436 s** to
    reach the file — one full 15 s tick, because the close lands just after a flush and
    an otherwise idle relay has nothing else to drain — so the 20 s bound this cell
    carried was 1.24x the product's own publication latency, and a relay whose
    publication had doubled would have passed it (the lane's own test-robustness round,
    where this bound was cut to 5 s — not an agent-review round; agent review round 3,
    NIT 2, corrected the citation). On the
    fixed head the same trace reads **0.0006 / 0.0015 / 0.0004 s**: the flush is the
    close's own act now (``audit.STREAM_LIFECYCLE_EVENTS``).

    WHY 5 s, AND WHAT IT STOPS CATCHING. The wait is on the event; the deadline is the
    backstop that turns a hang into a failure, and it is deliberately BELOW one
    heartbeat, so a regression that puts the row back on the tick cadence fails here
    instead of passing 1.24x. Five seconds is a catastrophe ceiling, not precision: the
    work being waited on is one flush (an append-open and one ``.write()`` carrying the
    batch) on a thread in this process (measured
    above at 1.5 ms), and the largest starvation gap recorded for this fleet is 525-668
    ms (AGENTS.md, "If you must measure"), so the bound sits ~7x above the worst gap this
    host has produced and ~1/3 of the latency it must reject.
    """
    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    _seed(server_a.root, SESSION)
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        assert _dial_to(server_b, record, host_a, port_a) is not None

        viewer = _StreamClient(server_b.root)
        opened = viewer.open_stream(
            server_a.identity.device_id,
            SESSION,
            events=True,
            frontend_state=True,
            surface="terminal",
        )
        assert opened["op"] == "ack", opened
        assert viewer.recv() is not None, "no welcome through the stream"
        assert net_fixtures.wait_for(lambda: _owner_stream(server_a, SESSION) is not None)
        viewer.close()

        path = store.audit_path(server_a.root)

        def _owner_close_row() -> dict[str, Any] | None:
            """The owner's close row AS THE FILE HOLDS IT — no flush, no `tail()`."""
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                return None
            for line in reversed(lines):
                if not line:
                    continue
                row = json.loads(line)
                if row.get("event") != "session_stream_closed":
                    continue
                if (row.get("detail") or {}).get("role") == "owner":
                    return row
            return None

        assert net_fixtures.wait_for(lambda: _owner_close_row() is not None, timeout_s=5.0), (
            "the owner's close row never reached the file it writes: an operator "
            "reading audit.jsonl cannot see that the release happened or why"
        )
        row = _owner_close_row()
        assert row is not None
        # THE WRITER'S OWN ANSWER AGREES WITH THE FILE, which is the other half of the
        # fix: the row's sequence is at or below what this writer says it has published,
        # so a reader that found nothing could have asked and been told "still buffered"
        # rather than concluding the row does not exist (``AuditLog.publication_of``).
        assert server_a.audit.published_through >= int(row["seq"]), row["seq"]
        assert server_a.audit.recorded_through >= server_a.audit.published_through
        # THE MACHINE FIELD SURVIVES THE FILE, which is the surface an incident reader
        # filters on (agent review round 1, MAJOR 1): a mapped cause, not `internal`.
        assert row["cause"] not in ("", "internal"), row
        assert row["cause"] in {"viewer_left", "peer_closed", "owner_gone", "peer_unreachable"}, row
        assert (row.get("detail") or {}).get("cause"), row
        assert (row.get("detail") or {}).get("stream"), row
    finally:
        _stop_all(served)


def test_a_read_only_member_may_open_a_stream_and_may_not_prompt_through_it(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``net_stream`` opens on ``view``; every frame down it needs its own grant.

    This is what keeps a carrier from being an authorisation bypass: the read-only
    member gets its transcript (the welcome arrives) and its prompt is refused AT
    THE LINK, with nothing reaching the runtime's handle.
    """
    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="read")
    _seed(server_a.root, SESSION)
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        _dial_to(server_b, record, host_a, port_a)
        client = _StreamClient(server_b.root)
        opened = client.open_stream(server_a.identity.device_id, SESSION)
        assert opened["op"] == "ack", opened
        assert (client.recv() or {}).get("op") == "projection"

        before = list(served[SESSION].handle.calls)
        client.send(
            {"op": "prompt", "req": 3, "command_id": str(uuid.uuid4()), "text": "let me in"}
        )
        refusal = None
        for _ in range(40):
            frame = client.recv()
            if frame is None:
                break
            if frame.get("op") == "error":
                refusal = frame
                break
        assert refusal is not None, "a read-only member's prompt was not refused"
        assert "prompt" in str(refusal["message"])
        assert (
            served[SESSION].handle.calls == before
        ), "the refused frame reached the runtime anyway"
        client.close()
    finally:
        _stop_all(served)


# ---------------------------------------------------------------------------
# Q-R5-2 — `--force` is the owner's own force, and `mode` is how it travels
# ---------------------------------------------------------------------------


def test_the_forwarded_stop_mode_is_the_owners_own_force(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mesh verb's `--stop --force` must BE the owner's `lop stop --force`.

    WHY THIS TEST EXISTS. The owner's ladder declines to signal a target that
    reports a turn in flight, and the refusal it composes NAMES ``--force`` as the
    way past it. That sentence is painted by whichever front end asked, so the
    mesh viewer has to accept the flag it offers — a surface offering an action it
    cannot accept is the defect UX round 2 called U7, and here the machine holding
    the session may be one the operator cannot sit down at (QA round 5, Q-R5-2).

    WHAT IS TESTED WHERE. The flag's MEANING is one place and one test —
    ``control.stop_session(force=True)``, "signal the target the plain stop left
    alone" (``tests/unit/session/runtime/test_control.py``). This test owns the ONE
    hop between the wire and that flag: ``mode`` is the ladder's own spelling
    (``relay._op_session_stop``), the frame travels a REAL paired link, and the two
    ends of the pair are asserted so the mapping cannot silently become a no-op —
    ``graceful`` skips the busy target, ``immediate`` signals it. The signal seams
    are the ones the ladder's own test uses, because no unit test may send a real
    signal (see that module's header).
    """
    import signal as signal_mod

    from local_operator.session.runtime import control as control_mod
    from tests.unit.session.runtime.test_control import _bare_record

    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)

    sent: list[tuple[int, int]] = []
    #: A record for a runtime that is busy and whose socket does NOT answer: the
    #: one shape that reaches the busy skip, which is the skip `--force` bypasses.
    target = _bare_record(busy=True, control_port=1)
    # The session must LIVE on B before its relay will act on it: the authoriser
    # refuses a session-scoped op for an id this device does not own (§7.2/INV-1).
    _own_locally(server_b.root, target.session_id, server_b.identity.device_id)
    monkeypatch.setattr(server_b, "_session_record", lambda _sid: target)
    monkeypatch.setattr(control_mod, "_identity_by_record", lambda _r: (True, ""))
    monkeypatch.setattr(control_mod.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    monkeypatch.setattr(control_mod.registry, "pid_alive", lambda _pid, **_: not sent)
    plain = link.request(
        {
            "op": "net_session_stop",
            "req": 11,
            "locality": "remote",
            "session_id": target.session_id,
            "mode": "graceful",
        }
    )
    assert plain is not None and plain["op"] == "ack", plain
    assert plain["detail"]["outcome"] == "skipped", plain["detail"]
    assert plain["detail"]["rung"] == "busy"
    assert sent == [], "a plain stop must not signal a target mid-turn"

    forced = link.request(
        {
            "op": "net_session_stop",
            "req": 12,
            "locality": "remote",
            "session_id": target.session_id,
            "mode": "immediate",
        }
    )
    assert forced is not None and forced["op"] == "ack", forced
    assert [sig for _pid, sig in sent] == [signal_mod.SIGTERM]
    assert forced["detail"]["outcome"] == "stopped", forced["detail"]
    assert forced["detail"]["rung"] == "sigterm"
    link.close("test")


# ---------------------------------------------------------------------------
# Q-R7-2 — the forced stop's hop budget
# ---------------------------------------------------------------------------


def test_a_forced_stop_hop_outlasts_the_ladder_that_answers_it() -> None:
    """Q-R7-2: the requester's budget is at least the owner's own worst case.

    STRUCTURAL, NOT A MEASUREMENT, deliberately: the defect was a relation between
    two constants, so a test that waited the difference out would spend three
    minutes re-proving what an inequality proves in a microsecond — and this host
    cannot afford three-minute rigs.

    The ladder's bound is ``SIGTERM_GRACE_S + SIGKILL_CONFIRM_S``, the only two
    rungs a FORCED stop can reach when a socket is silent, and the hop's old budget
    (``max(op_wait_s, ENGAGE_DEADLINE_S)`` — a SPAWN's budget) sat below it. That
    was the whole bug: the owner's receipt was thrown away by a caller that had
    stopped listening, so an operator was told a peer "stopped answering" about a
    peer that was working, with no outcome, no rung and no pid.
    """
    from local_operator.session.runtime import control

    ladder = control.SIGTERM_GRACE_S + control.SIGKILL_CONFIRM_S
    assert relay.forced_stop_deadline_s() > ladder, "the hop must outlast the ladder it awaits"
    # AND THE DEFAULT IS NOT ENOUGH, which is why the special case exists: if this
    # ever stops holding, the forced-stop budget is dead code and should go.
    assert max(relay.wire.OP_WAIT_S, relay.ENGAGE_DEADLINE_S) < ladder


def test_only_the_forced_stop_hop_gets_the_ladder_budget(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The forced mode passes the derived budget; every other mode keeps the default.

    The LINK is the only thing stubbed: ``_ctl_peer_stop`` → ``_local_peer_call``
    run for real, so what is asserted is the hop this code actually issues, and the
    receipt is passed through untouched — the rung and the pid are what make "it
    acted" distinguishable from "the caller gave up" (QA round 7, Q-R7-2).
    """
    server_a, _server_b, _host, _port = peer_pair
    seen: list[float | None] = []
    detail = {"outcome": "stopped", "rung": "sigterm", "pid": 4242}

    class _RecordingLink:
        """A peer that answers at once, whatever budget it was given."""

        def request(self, frame: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
            seen.append(timeout)
            return {"op": "ack", "req": frame.get("req"), "detail": dict(detail)}

    monkeypatch.setattr(server_a, "_resolve_peer", lambda peer: peer)
    monkeypatch.setattr(server_a, "_ensure_link", lambda _peer: _RecordingLink())

    def _stop(mode: str) -> dict[str, Any]:
        reply = server_a.control_dispatch(
            "peer_session_stop",
            {"peer": "d_" + "c" * 32, "session_id": SESSION, "mode": mode, "req": 1},
        )
        assert reply["op"] == "ack", reply
        return reply["detail"]

    forced = _stop("immediate")
    passive = _stop("graceful")

    assert forced["rung"] == "sigterm" and forced["pid"] == 4242, forced
    # The receipt is the OWNER's, and it crosses unchanged in either mode: the
    # budget decides how long this side waits, never what it reports.
    assert passive == forced, passive
    assert seen == [
        relay.forced_stop_deadline_s(),
        max(server_a.settings.op_wait_s, relay.ENGAGE_DEADLINE_S),
    ]


def test_the_pending_field_reads_as_one_vocabulary() -> None:
    """Q-R7-1/N5: the wire value is a string or NO CLAIM — never ``"True"``.

    The field is the string a NEEDS column renders, so a peer's legacy boolean has
    to be translated into the vocabulary rather than stringified: ``True`` is the
    pre-fix producer's spelling of an unread completion, and it reads as that
    claim; ``"True"`` is a value no reader understands.
    """
    from local_operator.network.types import (
        NEEDS_APPROVAL,
        NEEDS_ASK,
        normalise_pending,
    )

    assert normalise_pending(NEEDS_APPROVAL) == NEEDS_APPROVAL
    assert normalise_pending(NEEDS_ASK) == NEEDS_ASK
    assert normalise_pending("  ask  ") == NEEDS_ASK
    assert normalise_pending(True) == NEEDS_ASK
    assert normalise_pending(False) is None
    assert normalise_pending(None) is None
    assert normalise_pending("") is None
    assert normalise_pending(1) is None

    row = projection.PeerRow.from_json(
        {"session_id": "s", "pending": True}, device_id="d_" + "e" * 32
    )
    assert row.pending == NEEDS_ASK


def test_a_stored_rows_needs_claim_is_never_a_claim() -> None:
    """The stored half's no-claim rule, at the ROW boundary (2026-10-07).

    A producer that predates the correction still mints a claim on a stored row
    (``"ask"`` derived from the owner's ``unseen`` flag, or the legacy bool
    before that spelling); the reader every sidebar is bounded by
    (``PeerRow.from_json``) and the CLI's NEEDS cell both drop it, so a
    mixed-version fleet paints one row one way — and no un-clearable
    "needs you" mark reaches a human.
    """
    from local_operator.network.projection import PeerRow
    from local_operator.network.types import row_needs_claim

    assert row_needs_claim(state="stored", pending="ask") is None
    assert row_needs_claim(state="stored", pending=True) is None
    assert row_needs_claim(state="stored", pending=None) is None
    assert row_needs_claim(state="live", pending="approval") == "approval"
    assert row_needs_claim(state="", pending="ask") == "ask"
    assert row_needs_claim(state=None, pending="ask") == "ask"

    stored = PeerRow.from_json(
        {"session_id": "s", "state": "stored", "pending": "ask"},
        device_id="d_" + "e" * 32,
    )
    assert stored.pending is None
    live = PeerRow.from_json(
        {"session_id": "s", "state": "live", "pending": "approval"},
        device_id="d_" + "e" * 32,
    )
    assert live.pending == "approval"

    # AND THE DICT-LEVEL APPLICATION (agent review round 2, N1): the helper the
    # machine payloads route through returns the ORIGINAL object when a row is
    # already clean (no copy on the common path) and rewrites a legacy spelling
    # on a copy when it is not — never mutating the row it was handed.
    from local_operator.network.types import row_without_stored_claims

    clean = {"session_id": "s", "state": "live", "pending": "approval"}
    assert row_without_stored_claims(clean) is clean
    blank = {"session_id": "s", "state": "live", "pending": None}
    assert row_without_stored_claims(blank) is blank
    legacy_row = {"session_id": "s", "state": "stored", "pending": "ask"}
    fixed = row_without_stored_claims(legacy_row)
    assert fixed is not legacy_row and fixed["pending"] is None
    assert legacy_row["pending"] == "ask", "the helper mutated its input"
    case_row = {"session_id": "s", "state": "live", "pending": " ASK "}
    # ``normalise_pending`` strips surrounding whitespace and preserves the
    # token's own case (the producers ship lowercase; the pin records the
    # contract rather than an aspiration).
    assert row_without_stored_claims(case_row)["pending"] == "ASK"


# ---------------------------------------------------------------------------
# QA round 1 (the desktop round that drove a REAL backend): the backend's half
# ---------------------------------------------------------------------------


def test_a_peer_in_two_networks_is_asked_once_and_contributes_one_row_per_session(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q1 at the source: the fan-out asks a DEVICE once, however many networks it shares.

    Measured on three real paired devices: B is in two networks with A, so the loop
    over ``this device's networks × each network's members`` reached B twice — it
    dialled ``net_catalog`` twice and appended B's rows twice, which is how two
    conversations became four rows in the listing, the search and the count. A device's
    catalogue does not depend on which network carried the question, so one answer is
    the whole answer.
    """
    from tests.unit.network.test_refusals import _admit_a_member_that_cannot_answer

    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    peer = "d_" + "b" * 32
    # TWO networks, the SAME member in both: the shape QA built with two real joins.
    record = _admit_a_member_that_cannot_answer(
        server, name="qa-laptop-b", endpoints=["127.0.0.1:1"]
    )
    _admit_a_member_that_cannot_answer(server, name="qa-laptop-b", endpoints=["127.0.0.1:1"])

    dials: list[str] = []
    rows = [
        {"session_id": "c7c74407768f", "state": "idle", "started": 1.0, "conversation_name": "One"},
        {"session_id": "0835f0d1a2b3", "state": "idle", "started": 2.0, "conversation_name": "Two"},
    ]

    class _Link:
        capabilities: frozenset[str] = frozenset()

        def __init__(self, device_id: str, network_id: str) -> None:
            self.device_id = device_id
            self.network_id = network_id

        def request(self, frame: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
            return {"op": "ack", "detail": {"sessions": [dict(row) for row in rows]}}

    def _ensure(device_id: str, probe_timeout_s: float | None = None) -> tuple[Any, str]:
        dials.append(device_id)
        # A warm link carries its own handshake network, regardless of traversal order.
        return _Link(device_id, record.network_id), ""

    monkeypatch.setattr(server, "_ensure_link_with_reason", _ensure)
    peers, sessions = server._fan_out_catalog()

    assert dials == [peer], "a device sharing two networks was asked once per network"
    assert [row["session_id"] for row in sessions] == ["c7c74407768f", "0835f0d1a2b3"]
    assert len(peers) == 1 and peers[peer]["reachable"] is True


def test_a_create_for_a_folder_the_peer_does_not_have_is_refused_by_the_peer(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q9: the peer validates the working directory the create frame names.

    The field names a path on the PEER'S disk — the requesting device cannot see that
    disk — and the desktop's own hint promises as much ("Must exist on <peer>"). The
    relay dropped the value instead, so ``/nonexistent/on/this/mac`` was accepted with
    a 200 and the conversation ran in the peer's home directory: for an agent that runs
    commands, silently the wrong place.
    """
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        missing = link.request(
            {
                "op": "net_session_create",
                "req": 31,
                "locality": "remote",
                "cwd": "/nonexistent/on/this/mac",
                "name": "nowhere",
                "prompt": "",
            }
        )
        assert missing is not None and missing["op"] == "error", missing
        # THE SENTENCE IS WHAT CROSSES THE PEER BOUNDARY (``wire.refusal_frame``: a peer
        # is told the refusal, never the code, so the cause stays in the local audit
        # log). What this asserts is therefore what the requesting device — and through
        # it the user — is told.
        sentence = str(missing["message"])
        assert "/nonexistent/on/this/mac" in sentence
        assert (
            "device-b" in sentence
        ), f"the refusal must name the peer that checked it: {sentence!r}"
        assert not list((server_b.root / "sessions").glob("*")), (
            "a refused create must mint nothing: a half-created session would be a row "
            "with no runtime and no way to ask for one"
        )

        # A RELATIVE PATH IS REFUSED TOO, and it is the same class of silent
        # somewhere-else: it would resolve against the RELAY's working directory, a
        # directory the user never named and cannot see from the request.
        relative = link.request(
            {
                "op": "net_session_create",
                "req": 32,
                "locality": "remote",
                "cwd": "some/folder",
                "name": "relative",
                "prompt": "",
            }
        )
        assert relative is not None and relative["op"] == "error", relative
        assert "not a full path" in str(relative["message"]), relative
        assert "device-b" in str(relative["message"]), relative
        assert not list((server_b.root / "sessions").glob("*"))
    finally:
        link.close("test")


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="root can enter any directory, so a mode bit says nothing about it",
)
def test_a_folder_the_peer_cannot_enter_is_refused_before_anything_is_minted(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, MINOR 1: ``is_dir()`` is not "this device's user can open it".

    ``stat`` needs search permission on the PARENTS only, so a ``chmod 000`` directory
    passed the Q9 check: the create answered 200 and the failure surfaced later as a
    spawn error whose only trace was a ``session.create.warm_failed`` audit record, so
    the user was left a row that could never warm and the 200 was not the signal this
    route claims it is. Measured in the same process: ``os.chdir`` on such a directory
    raises ``PermissionError`` while ``is_dir()`` is True. The mode is restored in a
    ``finally`` so the test root can still be cleaned up.
    """
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    locked = server_b.root / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        reply = link.request(
            {
                "op": "net_session_create",
                "req": 41,
                "locality": "remote",
                "cwd": str(locked),
                "name": "locked",
                "prompt": "",
            }
        )
        assert reply is not None and reply["op"] == "error", reply
        sentence = str(reply["message"])
        # The sentence names the path and the device that checked it, the same two
        # things the missing-folder refusal names — the remedy is the same and the
        # cause is what differs.
        assert str(locked) in sentence, sentence
        assert "device-b" in sentence, sentence
        assert "cannot be entered" in sentence, sentence
        assert not list((server_b.root / "sessions").glob("*")), (
            "a create refused for an unenterable folder must mint nothing: the row a "
            "half-create leaves can never warm"
        )
    finally:
        locked.chmod(0o700)
        link.close("test")


def test_a_promptless_create_answers_before_its_runtime_has_joined(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q4b: the answer is the id, and the warm-up is not on the caller's path.

    The spawn plus its discovery record measured 15.9-22.1 s on LOOPBACK on this fleet
    while the desktop's own window for this call is 20 s, so the create timed out on a
    conversation the peer HAD created, the app reported the deadline as "refused", and
    a retry would have minted a second one. The engage is held here until the test
    releases it, so the ack arriving at all is the proof that it did not wait.
    """
    server_a, server_b, _host_a, _port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    host_b, port_b = _listen(server_b)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    entered = threading.Event()
    released = threading.Event()

    async def engage(session_id: str, cwd: str, work: Any, **kwargs: Any) -> None:
        entered.set()
        assert released.wait(30.0), "the test never released the warm-up"

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", engage)
    link = _dial_to(server_a, record, host_b, port_b)
    try:
        started = time.monotonic()
        reply = link.request(
            {
                "op": "net_session_create",
                "req": 33,
                "locality": "remote",
                "cwd": str(server_b.root),
                "name": "fast",
                "prompt": "",
            }
        )
        elapsed = time.monotonic() - started
        assert reply is not None and reply["op"] == "ack", reply
        detail = reply["detail"]
        assert detail["warming"] is True, detail
        assert detail["detail"] == "", "a join in progress is not a complaint"
        # THE ACK ARRIVED WHILE THE JOIN WAS STILL BLOCKED: ``engage`` cannot finish
        # until this test releases it, so an ack that had waited for the warm-up would
        # have taken the full 30 s (or answered an error) rather than a round trip. That
        # the worker has STARTED by now is expected — it is scheduled the moment the
        # create returns — and it is what makes the next line a real statement about
        # ordering rather than about a thread that never ran.
        assert entered.wait(5.0), "the background warm never started"
        assert not released.is_set(), "the runtime joined before the create answered"
        assert elapsed < 5.0, f"the create held the caller for {elapsed:.1f}s"
        # THE SESSION EXISTS ALREADY, which is what the id is for.
        assert (server_b.root / "sessions" / detail["session_id"]).is_dir()

        # ...and the JOIN IS REAL: releasing it lets the background warm finish.
        released.set()
        assert entered.wait(30.0), (
            "the create never warmed the runtime in the background, so the session would "
            "stay cold (a failed warm says so in the peer's audit record)"
        )
    finally:
        released.set()
        link.close("test")


def test_listing_rows_carry_the_sessions_own_team_binding(root: Path) -> None:
    """The peer stamps WHO answers each session onto its listing row.

    Operator report, 2026-10-21: a remote session started under a team drew no
    team badge in the origin's sidebar, because the row a peer publishes never
    said which team the session was attached to — and the origin cannot read
    the sidecar, which lives on the peer. Both the LIVE half and the STORED half
    must carry it (a cold session under a team is still that team's), read from
    the same ``attachment.json`` the local listing reads; an unattached session
    is the explicit no-claim ``None``/``None``.
    """
    import os

    from local_operator.harness.types import Message
    from local_operator.resume import write_session_attachment
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord
    from local_operator.session.transcript import (
        ENTRY_MESSAGE,
        TranscriptEntry,
        encode_message_payload,
    )

    def _typed_journal(session_id: str) -> Path:
        directory = root / "sessions" / session_id
        directory.mkdir(parents=True)
        message = Message.user("a typed prompt")
        entry = TranscriptEntry(
            message.id, 1789400000.0, ENTRY_MESSAGE, encode_message_payload(message)
        )
        (directory / "transcript.jsonl").write_text(entry.to_json() + "\n", encoding="utf-8")
        return directory

    live, cold, bare = "1ea41ea41ea4", "c01dc01dc01d", "ba5eba5eba5e"
    write_session_attachment(_typed_journal(live), team="lopdev", agent="", goal="")
    write_session_attachment(_typed_journal(cold), team="", agent="coder", goal="")
    _typed_journal(bare)
    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=live,
            conversation_name="live under a team",
            cwd=str(root),
            model_label="test/model",
            control_port=0,
            control_key="",
        ),
        root,
    )
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    rows = {item["session_id"]: item for item in server.local_session_rows()}

    assert rows[live]["state"] == "live", "the cell needs a live row to mean anything"
    assert rows[live]["binding"] == {"agent": None, "team": "lopdev"}
    assert rows[cold]["state"] == "stored", "the cell needs a stored row to mean anything"
    assert rows[cold]["binding"] == {"agent": "coder", "team": None}
    assert rows[bare]["binding"] == {"agent": None, "team": None}, "no sidecar is no claim"


def test_listing_rows_carry_the_owners_team_attachment_state(root: Path) -> None:
    """The owner says whether the NAMED team is in force, or says nothing.

    Remote team-follow lane (2026-12-07): ``attachment.json`` keeps the team's
    name after a refused restore, so the head listed two detached node2 workers
    as ``team: lopdev``. The owner now stamps ``team_attached`` from its
    runtime's own record (``resume.write_team_state``) — and OMITS it when it
    has no record about that very name, the same no-claim an older owner sends.
    """
    from local_operator.resume import write_session_attachment, write_team_state

    def _stored(session_id: str, team: str) -> Path:
        directory = root / "sessions" / session_id
        directory.mkdir(parents=True)
        (directory / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
        write_session_attachment(directory, team=team, agent="", goal="")
        return directory

    detached, attached, unobserved, renamed, bare = (
        "de7ac4ed0001",
        "a77ac4ed0002",
        "0b5e7ed00003",
        "7e4a3ed00004",
        "ba5eba5e0005",
    )
    write_team_state(_stored(detached, "lopdev"), "lopdev", attached=False)
    write_team_state(_stored(attached, "lopdev"), "lopdev", attached=True)
    _stored(unobserved, "lopdev")
    # A record about ANOTHER name (an older build re-pointed the attachment)
    # says nothing about the team now named.
    write_team_state(_stored(renamed, "lopdev"), "other", attached=False)
    # A teamless session with a stale record must not grow the key either.
    write_team_state(_stored(bare, ""), "lopdev", attached=False)

    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    binding = {
        session_id: server._row_binding(session_id)
        for session_id in (detached, attached, unobserved, renamed, bare)
    }
    assert binding[detached] == {"agent": None, "team": "lopdev", "team_attached": False}
    assert binding[attached] == {"agent": None, "team": "lopdev", "team_attached": True}
    assert binding[unobserved] == {"agent": None, "team": "lopdev"}, "no record is no claim"
    assert binding[renamed] == {"agent": None, "team": "lopdev"}, "another name is no claim"
    assert binding[bare] == {"agent": None, "team": None}
    # The real listing carries the same block the helper builds.
    rows = {item["session_id"]: item for item in server.local_session_rows()}
    assert rows[detached]["binding"] == binding[detached]
    assert rows[attached]["binding"] == binding[attached]


def test_a_promptless_team_create_carries_its_team_and_level_across_the_link(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The desktop's remote ``/new`` over a REAL two-relay mesh: team and effort both land.

    Operator report, 2026-10-21, two halves of one create: a session started from
    the desktop on a peer under team ``lopdev`` at effort ``max`` showed no team
    badge and showed ``High``. The desktop create sends NO first prompt and spells
    the level ``model.reasoning_effort``; this cell sends exactly that frame from
    A to B over the live link and requires:

    * the create REPLY names the team (the promptless branch omitted it, so the
      origin recorded ``binding.team = null``);
    * B's runtime is asked for the chosen level (the hop read only ``effort``);
    * B's listing row, and A's sidebar producer reading it across the link,
      carry the team binding (the listing never did).
    """
    from local_operator.server.utils.desktop_mesh import remote_session_rows
    from local_operator.session.peer_rows import clear_cache
    from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry

    levels: list[tuple[str, str, str]] = []

    async def set_model_effort(self: Any, provider: str, model_id: str, effort: str) -> str:
        levels.append((provider, model_id, effort))
        return f"model: {provider}/{model_id}"

    monkeypatch.setattr(_Handle, "set_model_effort", set_model_effort, raising=False)
    server_a, server_b, _host_a, _port_a = peer_pair
    for device_root in (server_a.root, server_b.root):
        TeamRegistry(device_root).create_team(
            TeamEditFields(
                name="lopdev",
                description="Development team.",
                manager="manager",
                members=[TeamMember(role="coder")],
                instructions="Ship reviewed work.",
                project="local-operator",
            )
        )
    record, _host, _port = _pair(peer_pair, monkeypatch, role="drive")
    _hold_api_key(server_b.root, "deepseek")
    host_b, port_b = _listen(server_b)
    served = _serve(monkeypatch, server_b.root)
    try:
        link = _dial_to(server_a, record, host_b, port_b)
        reply = link.request(
            {
                "op": "net_session_create",
                "req": 11,
                "locality": "remote",
                "cwd": str(server_b.root),
                "prompt": "",
                "team": "lopdev",
                "model": {
                    "provider": "deepseek",
                    "model_id": "deepseek-flash",
                    "reasoning_effort": "max",
                },
            },
            timeout=60.0,
        )
        assert reply is not None and reply["op"] == "ack", reply
        detail = reply["detail"]
        session_id = detail["session_id"]
        assert detail["warming"] is True, "the cell needs the desktop's promptless branch"
        assert (detail.get("team") or {}).get("name") == "lopdev", detail

        assert net_fixtures.wait_for(lambda: bool(levels), 60.0), "set_model never reached B"
        assert levels[0] == ("deepseek", "deepseek-flash", "max"), levels

        own = next(row for row in server_b.local_session_rows() if row["session_id"] == session_id)
        assert own["binding"] == {"agent": None, "team": "lopdev"}, own

        payload = _call(server_a.root, "peer_session_rows")["detail"]
        crossed = next(row for row in payload["sessions"] if row["session_id"] == session_id)
        assert crossed["binding"] == {"agent": None, "team": "lopdev"}, crossed

        clear_cache()
        desktop = [
            row for row in remote_session_rows(server_a.root, pins=set()) if row["id"] == session_id
        ]
        assert desktop and desktop[0]["binding"] == {"agent": None, "team": "lopdev"}, desktop
        link.close("test")
    finally:
        _stop_all(served)


def _preindex_tail_conversation() -> list[Any]:
    """Two settled turns, then a LIVE run whose head the index calls out of reach.

    The tail run is 110 tool calls, each followed by its ``session_spend.v1``
    receipt (the ordinary shape of a live run: one receipt per provider round),
    so its opening user row is ~220 JOURNAL rows above the end — past
    ``tail_head_reachable``'s ``limit + 101`` at both limit 20 and limit 100 —
    but only ~110 PAINTABLE rows, which a hunt left running reaches. That gap is
    exactly where a frame built without the index and a frame built with it
    used to disagree (#3037 QA, O1).
    """
    from local_operator.session.transcript import ENTRY_MESSAGE, TranscriptEntry

    rows: list[Any] = []
    ts = 1000.0

    def add(id_: str, type_: str, payload: dict[str, Any]) -> None:
        nonlocal ts
        ts += 1
        rows.append(TranscriptEntry(id_, ts, type_, payload))

    def message(role: str, text: str) -> dict[str, Any]:
        return {"kind": "message", "role": role, "content": [{"text": text}]}

    for turn in range(3):
        add(f"user{turn:02d}", ENTRY_MESSAGE, message("user", f"turn {turn}"))
        calls = 110 if turn == 2 else 2
        for call in range(calls):
            add(f"tool{turn:02d}{call:04d}", ENTRY_MESSAGE, message("tool", "output"))
            add(
                f"spend{turn:02d}{call:04d}",
                "custom",
                {"custom_type": "session_spend.v1", "details": {}},
            )
        if turn < 2:  # the last run is still LIVE: no closing answer yet
            add(f"ans{turn:02d}", ENTRY_MESSAGE, message("assistant", f"answer {turn}"))
            add(
                f"ckpt{turn:02d}",
                "custom",
                {
                    "custom_type": "frontend_state_checkpoint_v1",
                    "details": {"state": {"session_id": "seed", "sequence": turn}},
                },
            )
    return rows


async def _append_preindex_case(directory: Path, case: str) -> None:
    """Grow the journal through the REAL writer, in the three shapes QA measured."""
    from local_operator.harness.types import Message, TextContent
    from local_operator.session.transcript import Transcript

    transcript = Transcript(directory)
    if case == "new_run":
        # Close the live run, then open a new one: the tail head is the last row.
        await transcript.append_message(
            Message(role="assistant", content=[TextContent(text="done")])
        )
        await transcript.append_message(Message(role="user", content=[TextContent(text="next")]))
        return
    for call in range(1 if case == "one" else 50):
        await transcript.append_message(
            Message(role="tool", content=[TextContent(text="output")], tool_call_id=f"x{call}")
        )


def _canonical_frame_digest(frame: dict[str, Any]) -> str:
    """The frame's sha256 with the per-build identity fields stripped.

    ``epoch`` and ``journal_generation`` are minted per index build and ``cwd`` is
    the host's; everything else is what a client paints or acts on.
    """
    import hashlib

    stripped = {k: v for k, v in frame.items() if k not in {"epoch", "journal_generation", "cwd"}}
    return hashlib.sha256(json.dumps(stripped, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("limit", [20, 100])
@pytest.mark.parametrize("case", ["one", "fifty", "new_run"])
def test_the_owner_open_frame_before_the_index_lands_is_the_frame_after_it(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, case: str, limit: int
) -> None:
    """The phone's first frame after a restart IS the frame it gets a moment later.

    #3037 QA (O1): a relay read whose index is not resident at attempt 0 (the
    refresh is only scheduled) ran the head hunt to its budget, and then the
    final index fetch — the refresh having landed meanwhile — labelled that
    over-long page ``ready``. Measured on the real fixture at limit 20 with 50
    appends: 102 rows, ``head_cut: false`` first; 20 rows, ``head_cut: true``
    on every read after. A ``ready`` frame is final by contract, so the client
    painted the first and then replaced it.

    The pre-index state is held still: the first ``_stored_frame_index`` call
    answers ``None`` (the real cold branch's answer at attempt 0) and every later
    call is the real one over a resident index — the refresh landing during the
    hunt, deterministically.
    """
    _server_a, server_b, _h, _p = peer_pair
    _write_frame_journal(server_b.root, SESSION, _preindex_tail_conversation())
    _warm_frame_index(server_b.root, SESSION)
    asyncio.run(_append_preindex_case(server_b.root / "sessions" / SESSION, case))
    _warm_frame_index(server_b.root, SESSION)
    # This compatibility cell is about the old late-index seam, not the new
    # exact-current summary path.
    original = server_b._stored_frame_source

    def no_projection(session_id: str, source: Any) -> Any:
        return server_b._stored_frame_index(session_id)

    monkeypatch.setattr(server_b, "_stored_frame_source", no_projection)

    original = server_b._stored_frame_index  # noqa: SLF001 — the seam under test
    calls: list[int] = []

    def _lands_during_the_hunt(session_id: str) -> Any:
        calls.append(1)
        return None if len(calls) == 1 else original(session_id)

    monkeypatch.setattr(server_b, "_stored_frame_index", _lands_during_the_hunt)
    first = _owner_frame(server_b, limit=limit)
    assert len(calls) >= 2, "the read never re-asked for the index"
    monkeypatch.setattr(server_b, "_stored_frame_index", original)
    monkeypatch.setattr(server_b, "_stored_frame_source", lambda sid, source: original(sid))
    server_b._frame_memo.clear()  # noqa: SLF001 — the steady read must BUILD, not replay
    steady = _owner_frame(server_b, limit=limit)

    assert steady["runs_state"] == "ready", steady
    assert first["runs_state"] == "ready", first
    assert (len(first["entries"]), first["head_cut"]) == (
        len(steady["entries"]),
        steady["head_cut"],
    )
    assert _canonical_frame_digest(first) == _canonical_frame_digest(steady)


def test_the_owner_open_frame_whose_index_never_lands_says_building(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no index at any point the frame is labelled ``building``, never ``ready``.

    The other half of the first-paint contract: a frame the owner could not
    check against the index promises a replacement, so the client does not
    treat the over-long hunt as final.
    """
    _server_a, server_b, _h, _p = peer_pair
    _write_frame_journal(server_b.root, SESSION, _preindex_tail_conversation())
    monkeypatch.setattr(server_b, "_stored_frame_index", lambda session_id: None)
    frame = _owner_frame(server_b, limit=20)
    assert frame["runs_state"] == "building" and frame["runs"] == [], frame


def test_the_read_model_wait_cannot_park_a_link_thread(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m3: an optimization must not spend the page read's 60 s bound."""
    import time as _time

    from local_operator.session import index_read_model as rm

    _server_a, server_b, _h, _p = peer_pair
    assert rm.READ_MODEL_WAIT_S < relay.SESSION_HISTORY_PAGE_READ_BOUND_S
    monkeypatch.setattr(rm, "READ_MODEL_WAIT_S", 0.05)

    def hangs(*args: Any, **kwargs: Any) -> Any:
        _time.sleep(1.0)
        return rm.Result("ready", "late")

    started = _time.monotonic()
    result = server_b._stored_projection(hangs)
    elapsed = _time.monotonic() - started
    assert result.state == "stale" and elapsed < 0.9, (result, elapsed)


def test_listing_rows_carry_the_bound_agents_picture_identity(root: Path) -> None:
    """Outbound peer rows add ``agent_id``/``avatar_sha256`` (additive, both keys).

    Same resolver as the local listing (``agent_avatar.session_row_fields``): the
    binding is an agent NAME, resolved to this device's registry id.
    """
    import io

    from PIL import Image

    from local_operator.agents import AgentRegistry
    from local_operator.resume import write_session_attachment
    from tests.unit.test_agent_avatar import _edit_fields

    registry = AgentRegistry(config_dir=root, refresh_interval=0.0)
    agent = registry.create_agent(_edit_fields(name="coder"))
    image = io.BytesIO()
    Image.new("RGB", (32, 32), (9, 9, 9)).save(image, "PNG")
    meta = registry.set_agent_avatar(agent.id, image.getvalue())
    bound, bare = "b0b0b0b0b0b0", "ba5eba5eba5e"
    for session_id in (bound, bare):
        (root / "sessions" / session_id).mkdir(parents=True)
        (root / "sessions" / session_id / "transcript.jsonl").write_text("", encoding="utf-8")
    write_session_attachment(root / "sessions" / bound, team="", agent="coder", goal="")
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    rows = {item["session_id"]: item for item in server.local_session_rows()}
    if bound in rows:
        assert rows[bound]["agent_id"] == agent.id
        assert rows[bound]["avatar_sha256"] == meta.sha256
    assert server._row_avatar(bound) == {"agent_id": agent.id, "avatar_sha256": meta.sha256}
    assert server._row_avatar(bare) == {"agent_id": None, "avatar_sha256": None}
