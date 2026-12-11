"""The relay owns the credential slice's loops (relay-stops-broker-loops).

TWO OWNERS BUILT A ``_BrokerLoop`` — ``MeshCredentialBroker`` and
``SyncEngine._broker_loop`` — and NEITHER had a production teardown caller. The
relay's ``on_stop`` seam existed and worked (#2914's five loops use it), but the
credentials slice registered no hook, so every relay generation that served a
borrow or scheduled a sync left a ``mesh-broker-loop-*`` thread for the life of
the process. That is the thread leak this file pins shut: the fixture-level cell
at the bottom is the one that says the CI thread number should move, because it
observes the device AFTER the ``devices`` fixture's own teardown has run.

Cells, and the brief's letter:

* (a) a real relay that served a real borrow stops with the broker loop dead and
  its thread name gone from ``threading.enumerate()``;
* (b) a loop that ignores its stop produces ONE warning and keeps its handle,
  and a wedged broker does not strand the sync engine's teardown beside it;
* (c) a second ``close`` neither warns again nor drops a survivor;
* (d) ``SyncEngine.close`` on an engine that never started a loop is a no-op;
* (e) the autouse fixture below asserts no ``mesh-broker-loop-*`` thread was
  added by the test once every fixture — including ``devices`` — has torn down.
"""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.network.credentials import owner as owner_mod
from local_operator.network.credentials import sync as sync_mod
from local_operator.network.credentials.types import Grant
from tests.unit.network.test_credentials_owner import (  # noqa: F401 — fixtures by import
    idp,
    stub_provider,
)
from tests.unit.network.test_credentials_real_link import (  # noqa: F401
    STUB_PROVIDER,
    _borrower_client,
    _pull,
    _share,
    mesh,
)
from tests.unit.network.test_relay_e2e import devices  # noqa: F401 — fixture by import

LOGGER = "local_operator.network.credentials.owner"


def _is_broker_loop(name: str) -> bool:
    """True for the thread family this file is about."""
    return name.startswith("mesh-broker-loop-")


def _broker_loop_names() -> set[str]:
    return {thread.name for thread in threading.enumerate() if _is_broker_loop(thread.name)}


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == LOGGER and record.levelno == logging.WARNING
    ]


async def _never() -> None:
    """A coroutine that starts nothing and returns at once (the submit path)."""
    return None


class _PausingLock:
    """A real lock that parks ONE thread's first acquire until the test releases it.

    R1-1's window is between an accessor's ``_stop`` check and the critical
    section; this holds a driver thread exactly there. The stop hook's acquire
    runs on the main thread and is let straight through, which is what makes the
    interleaving deterministic rather than a timing gamble.
    """

    def __init__(self, paused: threading.Thread) -> None:
        self._real = threading.Lock()
        self._paused_thread = paused
        self.arrived = threading.Event()
        self.release = threading.Event()
        self._parked = False

    def __enter__(self) -> "_PausingLock":
        if threading.current_thread() is self._paused_thread and not self._parked:
            self._parked = True
            self.arrived.set()
            if not self.release.wait(10.0):
                raise AssertionError("the test never released the parked accessor")
        self._real.acquire()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._real.release()


class _WedgedLoop:
    """Accepts ``loop.stop`` and never acts on it: the thread stays alive."""

    def stop(self) -> None:
        """The callback ``close`` queues — a wedged loop never runs it."""

    def call_soon_threadsafe(self, callback: Any, *args: Any) -> None:
        """Queue nothing: the whole point is that the stop is never acted on."""

    def is_closed(self) -> bool:
        return False


class _WedgedThread:
    name = "mesh-broker-loop-wedged"

    def __init__(self) -> None:
        self.joins: list[float | None] = []

    def join(self, timeout: float | None = None) -> None:
        self.joins.append(timeout)

    def is_alive(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _no_broker_loop_thread_survives_teardown() -> Any:
    """(e) THE CI-NUMBER CELL: observe the process AFTER the fixtures are gone.

    Autouse fixtures are set up before an explicitly requested one at the same
    scope and are finalised in reverse setup order, so this generator resumes
    AFTER ``devices`` has called ``server_a.stop()``/``server_b.stop()`` — the
    same teardown the shared fixture performs for its eleven consumers. A set
    difference rather than a count, so a loop leaked by an earlier test in this
    worker cannot mask a new one here.
    """
    before = _broker_loop_names()
    yield
    after = _broker_loop_names()
    left = sorted(after - before)
    assert after <= before, f"a mesh-broker-loop-* thread outlived its fixture's teardown: {left}"


def test_a_real_relay_stop_reaps_the_broker_loop_it_served_with(
    mesh: Any,  # noqa: F811 — the parameter shadows the fixture import (house pattern)
) -> None:
    """(a) A real borrow starts the owner's loop; ``stop()`` returns with it dead.

    The borrow is the production path: ``_share`` writes the placement document,
    ``_pull`` learns it, and ``request_grant_sync`` drives ``net_broker`` over a
    real link, which is what calls ``MeshCredentialBroker.submit`` and starts the
    loop. Asserting the thread is GONE after ``stop()`` — not merely that close
    was called — is the post-condition ``stop()`` promises.
    """
    _share(mesh)
    _pull(mesh)
    grant = _borrower_client(mesh).request_grant_sync(STUB_PROVIDER, session_id="sess-teardown")
    assert isinstance(grant, Grant), grant
    assert grant.access_token, grant

    suffix = mesh.a.identity.device_id[-8:]
    owner_thread = f"mesh-broker-loop-{suffix}"
    assert owner_thread in _broker_loop_names(), "the real borrow never started the broker loop"

    broker = getattr(mesh.a, owner_mod._BROKER_ATTR)
    assert broker._loop._thread is not None  # noqa: SLF001 — the handle under test

    mesh.a.stop()

    assert owner_thread not in _broker_loop_names()
    assert broker._loop._thread is None, "a clean stop must clear the handle"  # noqa: SLF001
    assert broker._loop._closed is True  # noqa: SLF001


def test_a_wedged_loop_is_reported_once_and_keeps_its_handle(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """(b)+(c) One warning per survivor episode; a second close does not re-warn.

    A thread that ignores its stop cannot be killed from here, so the contract is
    visibility: the handle is retained (the only thing that can observe or retry
    it), the warning names the loop and the timeout, and re-entry still joins and
    re-checks but stays silent. This is #2913's latch shape on the instance.
    """
    loop = owner_mod._BrokerLoop("wedged")  # noqa: SLF001 — the class under test
    loop._loop = _WedgedLoop()  # type: ignore[assignment]  # noqa: SLF001
    wedged = _WedgedThread()
    loop._thread = wedged  # type: ignore[assignment]  # noqa: SLF001

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        loop.close(timeout=0.05)
        assert loop._thread is wedged  # noqa: SLF001 — retained, not dropped
        loop.close(timeout=0.05)

    warnings = _warnings(caplog)
    assert len(warnings) == 1, warnings
    assert "mesh-broker-loop-wedged" in warnings[0]
    assert "did not stop within" in warnings[0]
    assert wedged.joins == [0.05, 0.05], "a second close must still join and re-check"
    assert loop._survivor is wedged  # noqa: SLF001


def test_a_wedged_broker_does_not_strand_the_sync_engine(
    devices: tuple[Any, Any, str, int],  # noqa: F811 — the parameter shadows the import
    caplog: pytest.LogCaptureFixture,
) -> None:
    """(b) One slice's bad close must not stop the other owner's teardown.

    The relay runs stop hooks inline and per-hook: the broker's survivor warning
    is the broker's, and the sync engine must still be closed and joined beside
    it. A fake broker stands in for the wedged one so the test does not park a
    real wedged thread in the process; the engine's loop is REAL, because joining
    it is the behaviour under test.
    """
    server_a, _server_b, _host, _port = devices
    engine = sync_mod.sync_for_relay(server_a)
    assert engine is not None
    engine_loop = engine._broker_loop()  # noqa: SLF001 — start the real loop
    engine_loop.loop()
    engine_thread = engine_loop._thread
    assert engine_thread is not None and engine_thread.is_alive()

    wedged_loop = owner_mod._BrokerLoop("wedged")  # noqa: SLF001
    wedged_loop._loop = _WedgedLoop()  # type: ignore[assignment]  # noqa: SLF001
    wedged_loop._thread = _WedgedThread()  # type: ignore[assignment]  # noqa: SLF001
    setattr(server_a, owner_mod._BROKER_ATTR, SimpleNamespace(close=wedged_loop.close))

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        server_a.stop()
        # A REPEATED STOP IS THE LATCH TEST (#2913 shape): it still joins and
        # re-checks the survivor, but the same episode is named only once.
        server_a.stop()

    assert not engine_thread.is_alive(), "the wedged broker stranded the sync engine's loop"
    assert engine_loop._closed is True  # noqa: SLF001
    assert len(_warnings(caplog)) == 1


def test_the_devices_fixture_teardown_reaps_both_slice_loops(
    devices: tuple[Any, Any, str, int],  # noqa: F811 — the parameter shadows the import
) -> None:
    """(e) The shared fixture's OWN teardown must reap both loops, no help from us.

    This cell deliberately does NOT call ``stop()``: the ``devices`` fixture's
    finally does, exactly as it does for its eleven consumers. The autouse
    fixture is finalised after that finally, so a slice that forgot its
    ``on_stop`` leaves a live ``mesh-broker-loop-*`` name for the assertion to
    catch — which is the pre-fix state of this tree, and the reason the CI thread
    count should move rather than merely look tidier.
    """
    server_a, server_b, _host, _port = devices
    broker = owner_mod.MeshCredentialBroker(
        root=server_a.root,
        self_device=server_a.identity.device_id,
        server=server_a,
    )
    setattr(server_a, owner_mod._BROKER_ATTR, broker)
    broker._loop.submit(_never(), timeout=5.0)  # noqa: SLF001 — the submit path starts it

    engine = sync_mod.sync_for_relay(server_b)
    assert engine is not None
    engine._broker_loop().loop()  # noqa: SLF001 — the engine's own lazy starter

    assert f"mesh-broker-loop-{server_a.identity.device_id[-8:]}" in _broker_loop_names()
    assert f"mesh-broker-loop-{server_b.identity.device_id[-8:]}" in _broker_loop_names()


def test_an_accessor_parked_after_its_check_cannot_build_behind_stop(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-1: the broker window, reproduced by parking the accessor before the lock.

    The accessor passes the stop check, parks, and the stop hook completes while
    it is parked. On the old body the resumed accessor built and stashed a broker
    after ``stop()`` — its caller's ``submit`` then started a loop that no later
    hook could ever visit. With the check inside the shared lock it resumes, sees
    ``_stop`` and creates nothing.
    """
    stop = threading.Event()
    server = SimpleNamespace(
        root=tmp_path,
        identity=SimpleNamespace(device_id="d_" + "b" * 32, name="race-broker"),
        _stop=stop,
    )
    built = owner_mod.MeshCredentialBroker(
        root=tmp_path, self_device=server.identity.device_id, server=server
    )
    monkeypatch.setattr(
        owner_mod.MeshCredentialBroker, "for_relay", classmethod(lambda cls, srv: built)
    )
    result: list[Any] = []
    thread = threading.Thread(target=lambda: result.append(owner_mod.broker_for_relay(server)))
    lock = _PausingLock(thread)
    monkeypatch.setattr(owner_mod, "_BROKER_LOCK", lock)
    try:
        thread.start()
        assert lock.arrived.wait(10.0), "the accessor never reached the lock"
        stop.set()
        owner_mod.stop_broker_for_relay(server)
        assert getattr(server, owner_mod._BROKER_ATTR, None) is None
        lock.release.set()
        thread.join(10.0)
        assert result == [None], "the accessor built a broker after the stop hook ran"
        assert getattr(server, owner_mod._BROKER_ATTR, None) is None
        assert server.identity.device_id[-8:] not in {
            name.removeprefix("mesh-broker-loop-") for name in _broker_loop_names()
        }
    finally:
        lock.release.set()
        thread.join(10.0)
        built.close()


def test_a_sync_accessor_parked_after_its_check_cannot_build_behind_stop(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-1: the engine window — same parking, same shared-lock requirement."""
    stop = threading.Event()
    server = SimpleNamespace(
        root=tmp_path,
        identity=SimpleNamespace(device_id="d_" + "c" * 32, name="race-sync"),
        _stop=stop,
    )
    result: list[Any] = []
    thread = threading.Thread(target=lambda: result.append(sync_mod.sync_for_relay(server)))
    lock = _PausingLock(thread)
    monkeypatch.setattr(sync_mod, "_SYNC_CREATE_LOCK", lock)
    try:
        thread.start()
        assert lock.arrived.wait(10.0), "the accessor never reached the lock"
        stop.set()
        sync_mod.stop_engine_for_relay(server)
        assert getattr(server, sync_mod._SYNC_ATTR, None) is None
        lock.release.set()
        thread.join(10.0)
        assert result == [None], "the accessor built an engine after the stop hook ran"
        assert getattr(server, sync_mod._SYNC_ATTR, None) is None
    finally:
        lock.release.set()
        thread.join(10.0)


def test_a_close_issued_on_the_loop_thread_does_not_deadlock() -> None:
    """R1-4: the self-join guard. A task that closes its own loop must return.

    ``Thread.join`` on one's own thread raises ``RuntimeError``; the guard turns
    that into a queued stop plus an immediate return, and the loop thread's own
    ``finally`` closes the loop. A later close from this thread clears the handle.
    """
    loop = owner_mod._BrokerLoop("self")  # noqa: SLF001 — the class under test
    seen: list[str] = []

    async def _close_self() -> None:
        loop.close(timeout=0.01)  # noqa: SLF001
        seen.append("returned")

    loop.submit(_close_self(), timeout=10.0)
    deadline = time.monotonic() + 10.0
    while loop._thread is not None and loop._thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)

    assert seen == ["returned"], "close() inside the loop did not return"
    assert loop._thread is not None and not loop._thread.is_alive(), "the loop thread outlived"
    loop.close(timeout=0.01)  # a later close clears the retained handle
    assert loop._thread is None  # noqa: SLF001


def test_neither_accessor_builds_an_owner_once_the_relay_is_stopping(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The resurrection guard: a late request must refuse, not start a fresh loop.

    ``stop()`` sets ``_stop`` BEFORE it runs the slice hooks, and the accessors are
    reachable while the hooks run (links are not torn down yet). Without this
    guard, a broker or engine built in that window would start a loop behind the
    hook that exists to reap one — the leak, restored. The refusal is the same
    by-name ``None`` an owning-nothing device already gets.
    """
    stop = threading.Event()
    stop.set()
    server = SimpleNamespace(
        root=tmp_path,
        identity=SimpleNamespace(device_id="d_" + "f" * 32, name="stopping"),
        _stop=stop,
    )
    built: list[Any] = []

    def _would_build(cls: Any, _server: Any) -> Any:
        built.append(_server)
        raise AssertionError("the broker was built after _stop was set")

    monkeypatch.setattr(owner_mod.MeshCredentialBroker, "for_relay", classmethod(_would_build))

    assert owner_mod.broker_for_relay(server) is None
    assert built == []
    assert sync_mod.sync_for_relay(server) is None


def test_sync_engine_close_without_a_loop_is_a_noop(
    root: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """(d) An engine that never scheduled anything has no loop, so close is silent.

    This is the common case for ``server.stop()``: most relays never sync a
    credential, and teardown must not create the loop it was asked to reap.
    """
    server = SimpleNamespace(
        root=root,
        identity=SimpleNamespace(device_id="d_" + "e" * 32, name="idle-device"),
    )
    engine = sync_mod.sync_for_relay(server)
    assert engine is not None
    assert engine._loop is None  # noqa: SLF001

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        engine.close()
        engine.close()

    assert engine._loop is None  # noqa: SLF001
    assert engine._closed is True  # noqa: SLF001
    assert _warnings(caplog) == []
    assert not any(name.endswith("eeeeeeee") for name in _broker_loop_names())


def test_broker_close_closes_owned_auth_store_and_preserves_injected_store(
    tmp_path: Any,
) -> None:
    """``MeshCredentialBroker.close()`` closes only its self-created ``AuthStore``.

    * A lazily constructed store is closed once the loop stops, repeat closes
      are idempotent, and a late ``_auth_store_instance()`` does not open a
      fresh leaking database connection.
    * A caller-injected ``auth_store`` remains owned by the caller.
    * While the broker loop thread is still alive (wedged survivor), the store
      stays open until a later ``close()`` sees the thread gone.
    """
    from local_operator.providers.auth_store import AuthStore

    # 1. Self-created store is closed cleanly and never reopened after close.
    owned_root = tmp_path / "owned"
    owned_root.mkdir()
    owned_broker = owner_mod.MeshCredentialBroker(root=owned_root, self_device="d_" + "1" * 32)
    owned_store = owned_broker._auth_store_instance()
    assert not owned_store.closed
    owned_broker.close()
    assert owned_store.closed
    owned_broker.close()
    assert owned_broker._auth_store_instance() is owned_store

    # 2. Caller-injected store is NOT closed by broker teardown.
    injected_root = tmp_path / "injected"
    injected_root.mkdir()
    injected_store = AuthStore(injected_root / "auth.db", config_dir=injected_root)
    try:
        injected_broker = owner_mod.MeshCredentialBroker(
            root=injected_root,
            self_device="d_" + "2" * 32,
            auth_store=injected_store,
        )
        assert injected_broker._auth_store_instance() is injected_store
        injected_broker.close()
        assert not injected_store.closed
    finally:
        injected_store.close()

    # 3. Wedged loop thread keeps the owned store open until the thread exits.
    import asyncio

    wedged_root = tmp_path / "wedged"
    wedged_root.mkdir()
    wedged_broker = owner_mod.MeshCredentialBroker(root=wedged_root, self_device="d_" + "3" * 32)
    wedged_store = wedged_broker._auth_store_instance()
    release = threading.Event()
    started = threading.Event()

    async def _block_loop() -> None:
        started.set()
        release.wait(timeout=5.0)

    try:
        fut = wedged_broker._loop.loop()
        asyncio.run_coroutine_threadsafe(_block_loop(), fut)
        assert started.wait(timeout=5.0)
        wedged_broker.close(timeout=0.05)
        assert not wedged_broker._loop.is_stopped()
        assert not wedged_store.closed
    finally:
        release.set()
        wedged_broker.close(timeout=5.0)
    assert wedged_broker._loop.is_stopped()
    assert wedged_store.closed

    # 4. Closing an uninitialised broker refuses late store construction.
    from local_operator.network.credentials import placement as placement_mod

    uninit_root = tmp_path / "uninit"
    uninit_root.mkdir()
    uninit_owner = "d_" + "4" * 32
    uninit_borrower = "d_" + "5" * 32
    with placement_mod.mutate("net-uninit", self_device=uninit_owner, root=uninit_root) as doc:
        doc.declare(
            "openai",
            owner_device=uninit_owner,
            owner_device_name="uninit-owner",
            provider="openai",
            identity_label="owner@example.test",
            by=uninit_owner,
        )
        doc.grant("openai", uninit_borrower, by=uninit_owner, scope="device")
    uninit_broker = owner_mod.MeshCredentialBroker(
        root=uninit_root,
        self_device=uninit_owner,
        network_id="net-uninit",
    )
    uninit_broker.close()
    assert uninit_broker._auth_store is None
    with pytest.raises(owner_mod._BrokerLoopClosed):
        uninit_broker._auth_store_instance()
    assert uninit_broker._auth_store is None
    # A late grant carrying exclude_credential_ids must still refuse cleanly as
    # unavailable without opening a fresh AuthStore.
    response = uninit_broker.grant(
        SimpleNamespace(device_id=uninit_borrower, network_id="net-uninit", epoch=1),
        {
            "key": "openai",
            "for_session": "sess-1",
            "exclude_credential_ids": [1],
        },
    )
    assert response["code"] == "unavailable"
    assert uninit_broker._auth_store is None
