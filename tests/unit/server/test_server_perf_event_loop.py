"""Regression tests for Workstream 2: event-loop blocks, GIL convoy, peer_check, off-loop JSON."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import socket
import struct
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.testclient import TestClient

from local_operator import gc_policy
from local_operator.network import store as network_store
from local_operator.network.types import NetworkRecord
from local_operator.server import app as app_module
from local_operator.server import peer_check as pc
from local_operator.server.models.desktop_sessions import (
    HistoryPage,
    SessionList,
    SessionSnapshot,
)
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes import desktop_sessions as desktop_sessions_routes
from local_operator.server.utils import desktop_sessions as desktop_sessions_utils
from local_operator.server.utils.executors import (
    ServerExecutors,
    _default_interactive_workers,
)
from local_operator.session.frontend_state import (
    FrontendSessionState,
    FrontendUpdate,
    JobState,
    _job_summary,
    freeze_raw_jobs,
)
from tests.unit.server.app_state import restored_app_state


def test_server_executors_right_sized_default_worker_counts() -> None:
    expected_interactive = min(4, max(3, (os.cpu_count() or 4) // 2))
    assert _default_interactive_workers() == expected_interactive
    executors = ServerExecutors()
    try:
        assert executors.interactive._max_workers == expected_interactive
        assert executors.snapshot._max_workers == 3
        assert executors.background._max_workers == 4
        assert executors.meta._max_workers == 3
        assert executors.search._max_workers == 2
        assert executors.mesh._max_workers == 2
        assert executors.health._max_workers == 1
    finally:
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_lifespan_installs_bounded_default_loop_executor_and_restores_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lifespan caps asyncio.to_thread to 8 lop-io-default workers and restores prior on exit.

    Hot interactive routes, buildwatch, and heavy disk/SHA256 reads run on
    dedicated ``ServerExecutors`` pools, so 8 bounded fallback workers prevent
    blocking peer-network ``sock_recv`` calls (which release the GIL while in
    ``poll()``) from starving the default pool without recreating CPython's
    18-thread GIL convoy.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    # Never freeze or retune the pytest worker's GC heap during a lifespan test.
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda *, force=False: False)

    loop = asyncio.get_running_loop()
    prior_pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="prior-test-pool"
    )
    loop.set_default_executor(prior_pool)
    try:
        with restored_app_state(app_module.app):
            async with app_module.lifespan(app_module.app):
                installed = getattr(loop, "_default_executor", None)
                assert isinstance(installed, concurrent.futures.ThreadPoolExecutor)
                assert installed is app_module.app.state.default_executor
                assert installed._max_workers == 8
                thread_name = await asyncio.to_thread(lambda: threading.current_thread().name)
                assert thread_name.startswith("lop-io-default")

            assert getattr(loop, "_default_executor", None) is prior_pool
            assert app_module.app.state.default_executor is None
            alive_default = [
                t
                for t in threading.enumerate()
                if t.name.startswith("lop-io-default") and t.is_alive()
            ]
            assert alive_default == []
    finally:
        loop._default_executor = None  # type: ignore[attr-defined]
        prior_pool.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_peer_checked_protocol_connection_lost_cancels_task_and_releases_slot() -> None:
    """Closing a transport mid-lookup cancels _peer_check_task and leaves zero leaked slots."""
    entered = threading.Event()
    release = threading.Event()

    class BlockingLookup:
        mechanism = "blocking-test"
        admits_root = False
        stoppable = True

        def owner_uid(
            self,
            client: pc.Endpoint,
            server: pc.Endpoint,
            should_stop: Any = None,
        ) -> int | None:
            entered.set()
            while not release.is_set():
                if should_stop is not None and should_stop():
                    raise pc.LookupAbandoned("cancelled")
                release.wait(0.01)
            return os.getuid() if hasattr(os, "getuid") else 1000

    gate = pc.PeerGate(pc.GateStatus("enforcing", mechanism="blocking-test"), BlockingLookup())
    fut: concurrent.futures.Future[pc.PeerGate] = concurrent.futures.Future()
    fut.set_result(gate)

    class DummyBase(asyncio.Protocol):
        def connection_made(self, transport: asyncio.BaseTransport) -> None:
            self.transport = transport

        def connection_lost(self, exc: Exception | None) -> None:
            self.lost = True

    class FakeTransport:
        def __init__(self) -> None:
            self.paused = False
            self.resumed = False
            self.closed = False
            self.written: list[bytes] = []

        def get_extra_info(self, name: str, default: Any = None) -> Any:
            if name == "sockname":
                return ("127.0.0.1", 1111)
            if name == "peername":
                return ("127.0.0.1", 54321)
            return default

        def pause_reading(self) -> None:
            self.paused = True

        def resume_reading(self) -> None:
            self.resumed = True

        def is_closing(self) -> bool:
            return self.closed

        def write(self, data: bytes) -> None:
            self.written.append(data)

        def close(self) -> None:
            self.closed = True

    proto_cls = pc.make_gated_protocol(DummyBase, gate_source=lambda: fut)
    proto: Any = proto_cls()
    transport = FakeTransport()
    proto.connection_made(transport)
    task = proto._peer_check_task
    assert task is not None
    assert await asyncio.to_thread(entered.wait, 5.0)
    assert gate._live_full_scans == 1

    # Simulate transport teardown while the lookup is still running.
    transport.closed = True
    proto.connection_lost(None)
    assert proto._peer_check_task is None
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)

    # Give the worker pass callback a moment to observe should_stop() and finish.
    deadline = asyncio.get_running_loop().time() + 2.0
    while gate._live_full_scans > 0 and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    release.set()
    assert gate._live_full_scans == 0
    assert transport.written == []
    assert getattr(proto, "lost", False) is True


@pytest.mark.asyncio
async def test_peer_gate_does_not_retry_error_scans_when_peer_gone() -> None:
    """When a lookup errors and peer closes mid-attempt, stop immediately without retrying."""
    calls = 0
    gone = False

    class FailingLookup:
        mechanism = "failing-test"
        admits_root = False
        stoppable = False

        def owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:
            nonlocal calls, gone
            calls += 1
            gone = True  # client closes while attempt 1 is failing
            raise OSError("transient")

    gate = pc.PeerGate(pc.GateStatus("enforcing", mechanism="failing-test"), FailingLookup())
    decision = await gate.check(
        pc.normalize_endpoint("127.0.0.1", 50001),
        pc.normalize_endpoint("127.0.0.1", 1111),
        peer_gone=lambda: gone,
    )
    assert decision.admit is False
    assert decision.response == b""
    assert calls == 1, "dead client must not queue retry attempts 2..N"


@pytest.mark.asyncio
async def test_peer_gate_aborted_peer_triggers_zero_scans_and_drops_from_queues() -> None:
    """Already-closed peers trigger 0 hint/full scans; queued peers closing before pass drop out."""
    hint_batches: list[list[tuple[pc.Endpoint, pc.Endpoint]]] = []
    scan_batches: list[list[tuple[pc.Endpoint, pc.Endpoint]]] = []
    first_scan_entered = threading.Event()
    release_first_scan = threading.Event()
    my_uid = os.getuid() if hasattr(os, "getuid") else 1000

    class BatchLookup:
        mechanism = "batch-abort-test"
        admits_root = False
        stoppable = True
        hinted_progress = False

        def hinted_owner_uids(
            self, pairs: list[tuple[pc.Endpoint, pc.Endpoint]]
        ) -> list[int | None]:
            hint_batches.append(list(pairs))
            return [None for _ in pairs]

        def owner_uids(
            self,
            pairs: list[tuple[pc.Endpoint, pc.Endpoint]],
            should_stop: Any = None,
        ) -> list[int | None]:
            scan_batches.append(list(pairs))
            if len(scan_batches) == 1:
                first_scan_entered.set()
                release_first_scan.wait(timeout=5.0)
            return [my_uid for _ in pairs]

        def owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:
            return self.owner_uids([(client, server)])[0]

    gate = pc.PeerGate(pc.GateStatus("enforcing", mechanism="batch-abort-test"), BatchLookup())
    srv = pc.normalize_endpoint("127.0.0.1", 1111)

    # 1. Already-closed socket before check(): 0 hint scans, 0 full scans, fail-closed.
    dec_aborted = await gate.check(
        pc.normalize_endpoint("127.0.0.1", 50100), srv, peer_gone=lambda: True
    )
    assert dec_aborted.admit is False
    assert dec_aborted.response == b""
    assert hint_batches == []
    assert scan_batches == []

    # 2. A second connection closes while queued behind an active full scan:
    # _start_scan_pass drops it before invoking owner_uids and releases its slot.
    queued_gone = False
    first_pair = pc.normalize_endpoint("127.0.0.1", 50101)
    second_pair = pc.normalize_endpoint("127.0.0.1", 50102)
    t1 = asyncio.create_task(gate.check(first_pair, srv, peer_gone=lambda: False))
    assert await asyncio.to_thread(first_scan_entered.wait, 5.0)
    # Queue second_pair directly into _scan_queue (hint pass already missed for it).
    t2 = asyncio.create_task(gate.check(second_pair, srv, peer_gone=lambda: queued_gone))
    # Let t2 pass through hint lane and enqueue onto _scan_queue behind running pass 1.
    deadline = asyncio.get_running_loop().time() + 2.0
    while len(gate._scan_queue) == 0 and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    assert len(gate._scan_queue) == 1
    queued_gone = True
    release_first_scan.set()

    d1, d2 = await asyncio.gather(t1, t2)
    assert d1.admit is True
    assert d2.admit is False
    assert d2.response == b""
    assert gate._live_full_scans == 0
    assert scan_batches == [[(first_pair, srv)]], "queued dead peer must never reach owner_uids"


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
async def test_peer_gone_probe_direct_socket_ipv4_and_ipv6_without_fromfd(
    host: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_peer_gone_probe peeks directly on TransportSocket._sock for IPv4 and IPv6 without fromfd."""
    if host == "::1" and not socket.has_ipv6:
        pytest.skip("IPv6 unavailable")

    # Prove direct peek never invokes socket.fromfd on standard asyncio transports.
    def _no_fromfd(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("socket.fromfd should not be called when direct recv peek works")

    monkeypatch.setattr(socket, "fromfd", _no_fromfd)

    accepted: list[asyncio.Transport] = []
    ready = asyncio.Event()

    class CaptureProtocol(asyncio.Protocol):
        def connection_made(self, transport: asyncio.BaseTransport) -> None:
            assert isinstance(transport, asyncio.Transport)
            transport.pause_reading()
            accepted.append(transport)
            ready.set()

    try:
        server = await asyncio.get_running_loop().create_server(CaptureProtocol, host, 0)
    except OSError:
        if host == "::1":
            pytest.skip("IPv6 loopback bind unavailable")
        raise

    try:
        port = server.sockets[0].getsockname()[1]

        # Case 1: Alive silent peer -> False, then FIN -> True.
        ready.clear()
        client_fin = socket.create_connection((host, port))
        try:
            await asyncio.wait_for(ready.wait(), timeout=2.0)
            transport = accepted[-1]
            probe = pc._peer_gone_probe(transport)
            assert probe is not None
            assert probe() is False  # alive and silent (BlockingIOError)
            client_fin.close()
            # Wait briefly for loopback FIN delivery.
            deadline = asyncio.get_running_loop().time() + 2.0
            while not probe() and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.01)
            assert probe() is True
            transport.close()
        finally:
            client_fin.close()

        # Case 2: Client sent bytes then half-closed -> unread bytes still present -> False.
        ready.clear()
        client_data = socket.create_connection((host, port))
        try:
            await asyncio.wait_for(ready.wait(), timeout=2.0)
            transport = accepted[-1]
            probe = pc._peer_gone_probe(transport)
            assert probe is not None
            client_data.sendall(b"G")
            client_data.shutdown(socket.SHUT_WR)
            await asyncio.sleep(0.05)
            assert probe() is False  # buffered request byte means peer was NOT empty FIN
            transport.close()
        finally:
            client_data.close()

        # Case 3: Client sends RST -> True.
        ready.clear()
        client_rst = socket.create_connection((host, port))
        try:
            await asyncio.wait_for(ready.wait(), timeout=2.0)
            transport = accepted[-1]
            probe = pc._peer_gone_probe(transport)
            assert probe is not None
            client_rst.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            client_rst.close()
            deadline = asyncio.get_running_loop().time() + 2.0
            while not probe() and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.01)
            assert probe() is True
            transport.close()
        finally:
            client_rst.close()
    finally:
        server.close()
        await server.wait_closed()


def test_mac_libproc_lookup_hint_lru_size_and_defers_self_pid() -> None:
    """_HINT_LRU_SIZE >= 64 and MacLibprocLookup.owner_uids checks os.getpid() last."""
    assert pc._HINT_LRU_SIZE >= 64

    lookup = object.__new__(pc.MacLibprocLookup)
    lookup._uid = os.getuid() if hasattr(os, "getuid") else 501
    lookup._hints = pc.OrderedDict()
    lookup._hints_store = None
    lookup._hints_lock = threading.Lock()
    lookup._store_lock = threading.Lock()
    lookup._local = threading.local()

    self_pid = os.getpid()
    ppid = os.getppid()
    other_pid = self_pid + 1000
    target_pair = (
        pc.normalize_endpoint("127.0.0.1", 51000),
        pc.normalize_endpoint("127.0.0.1", 1111),
    )

    walked: list[int] = []
    lookup._list_pids = lambda: [self_pid, other_pid]  # type: ignore[method-assign]

    def fake_pairs(pid: int, ports: Any, tick: Any = None) -> Any:
        walked.append(pid)
        if pid == other_pid:
            yield target_pair

    lookup._pid_tcp_pairs = fake_pairs  # type: ignore[method-assign]
    uids = lookup.owner_uids([target_pair])
    assert uids == [lookup._uid]
    # Parent pid (when > 1) is prioritized first; os.getpid() is deferred and
    # never walked because other_pid matched first.
    expected_prefix = [ppid] if ppid > 1 and ppid != self_pid else []
    assert walked == [*expected_prefix, other_pid]

    # When no other pid matches, os.getpid() IS walked as the final fallback.
    walked.clear()
    lookup._hints.clear()

    def fake_pairs_self_only(pid: int, ports: Any, tick: Any = None) -> Any:
        walked.append(pid)
        if pid == self_pid:
            yield target_pair

    lookup._pid_tcp_pairs = fake_pairs_self_only  # type: ignore[method-assign]
    uids_self = lookup.owner_uids([target_pair])
    assert uids_self == [lookup._uid]
    assert walked == [*expected_prefix, other_pid, self_pid]


def test_off_loop_crud_json_encoding_matches_fastapi_byte_for_byte() -> None:
    """_encode_crud_json matches FastAPI's serialize_response byte-for-byte on all 3 routes."""
    probe = FastAPI()

    history_payload = {
        "entries": [
            {
                "id": "e1",
                "ts": 1700000000.0,
                "type": "message",
                "payload": {"role": "user", "content": "hello"},
                "ts_source": "entry",
                "journal_seq": None,
                "invocation_start": False,
                "truncated": None,
            },
            {
                "id": "e2",
                "ts": None,
                "type": "message",
                "payload": {"role": "assistant", "content": "world"},
                "ts_source": "unstated",
                "journal_seq": 7,
                "invocation_start": True,
                "truncated": {
                    "bytes_total": 4096,
                    "shown_bytes": 256,
                    "ref": "row-ref-1",
                    "reason": "history_cap",
                    "omitted": None,
                },
            },
        ],
        "has_more": True,
        "cursor_missing": False,
        "forked_at": None,
        "runs": None,
    }
    list_payload = {
        "sessions": [
            {
                "id": "sess-1",
                "name": "Chat 1",
                "mtime": 1700000001.0,
                "pinned": False,
                "archived": False,
                "workspace_rest": None,
                "tags_revision": None,
                "jobs_running": "not-a-number",
            }
        ],
        "truncated": False,
        "limit": 100,
        "degraded": [],
        "next_cursor": None,
        "cursor_missing": False,
        "scope": None,
        "counts": None,
        "delegated_cleanup_notice": None,
    }
    snapshot_payload = {
        "session_id": "sess-1",
        "epoch": "ep-1",
        "seq": 1,
        "type": "snapshot",
        "payload": {
            "frontend": {
                "epoch": "ep-1",
                "sequence": 1,
                "snapshot": FrontendSessionState(session_id="sess-1", epoch="ep-1").model_dump(
                    mode="json"
                ),
            },
            "history": history_payload,
            "cold": True,
            "temporary": None,
        },
    }

    @probe.get("/h-default", response_model=CRUDResponse[HistoryPage])
    def _h_default() -> Any:
        return desktop_sessions_routes.reply(history_payload)

    @probe.get("/h-direct", response_model=CRUDResponse[HistoryPage])
    def _h_direct() -> Response:
        raw = desktop_sessions_routes._encode_crud_json(
            desktop_sessions_routes._history_crud_adapter(), history_payload
        )
        return Response(content=raw, media_type="application/json")

    @probe.get("/l-default", response_model=CRUDResponse[SessionList])
    def _l_default() -> Any:
        return desktop_sessions_routes.reply(list_payload)

    @probe.get("/l-direct", response_model=CRUDResponse[SessionList])
    def _l_direct() -> Response:
        raw = desktop_sessions_routes._encode_crud_json(
            desktop_sessions_routes._session_list_crud_adapter(), list_payload
        )
        return Response(content=raw, media_type="application/json")

    @probe.get("/s-default", response_model=CRUDResponse[SessionSnapshot])
    def _s_default() -> Any:
        return desktop_sessions_routes.reply(snapshot_payload)

    @probe.get("/s-direct", response_model=CRUDResponse[SessionSnapshot])
    def _s_direct() -> Response:
        raw = desktop_sessions_routes._encode_crud_json(
            desktop_sessions_routes._snapshot_crud_adapter(), snapshot_payload
        )
        return Response(content=raw, media_type="application/json")

    client = TestClient(probe)
    for prefix in ("h", "l", "s"):
        r_default = client.get(f"/{prefix}-default")
        r_direct = client.get(f"/{prefix}-direct")
        assert r_default.status_code == 200
        assert r_direct.status_code == 200
        assert r_direct.content == r_default.content
    # Verify exclude_if fields were stripped on HistoryEntry & RowTruncation.
    parsed_h = json.loads(client.get("/h-direct").content)
    e1, e2 = parsed_h["result"]["entries"]
    assert "journal_seq" not in e1
    assert "invocation_start" not in e1
    assert "truncated" not in e1
    assert e2["journal_seq"] == 7
    assert e2["invocation_start"] is True
    assert "omitted" not in e2["truncated"]
    # Verify SessionRow validator normalized invalid jobs_running -> None.
    parsed_l = json.loads(client.get("/l-direct").content)
    assert parsed_l["result"]["sessions"][0]["jobs_running"] is None
    assert "workspace_rest" not in parsed_l["result"]["sessions"][0]


@pytest.mark.asyncio
async def test_frontend_skips_state_snapshot_when_job_deltas_present_and_offloads_large_rollover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_frontend avoids state() with job_deltas and offloads >32-job rollovers in FIFO order."""
    jobs = freeze_raw_jobs(
        [
            {"id": f"j-{i}", "type": "subagent", "status": "running", "description": f"job {i}"}
            for i in range(40)
        ]
    )
    state = FrontendSessionState(session_id="s-frontend", epoch="ep-1", sequence=1, jobs=list(jobs))

    class FakeRemote:
        is_cold = False
        verified_at = 1.0
        cold_reason = None
        attaching = False
        frontend_state = state

        def frontend_state_reference(self) -> tuple[Any, FrontendSessionState]:
            return None, state

    executors = ServerExecutors()
    try:
        bridge = desktop_sessions_utils.DesktopSessionBridge(
            tmp_path,
            "s-frontend",
            cwd=str(tmp_path),
            retiring=lambda: False,
            executors=executors,
        )
        bridge.remote = FakeRemote()  # type: ignore[assignment]
        published: list[dict[str, Any]] = []
        monkeypatch.setattr(
            bridge, "publish", lambda kind, payload, **kw: published.append(payload)
        )

        # 1. Non-rollover update carrying BOTH changes["jobs"] and job_deltas:
        # must NEVER call bridge.state() on MainThread.
        def _forbid_state() -> dict[str, Any]:
            raise AssertionError("state() must not be called when job_deltas is already present")

        monkeypatch.setattr(bridge, "state", _forbid_state)
        bridge._frontend(
            FrontendUpdate(
                epoch="ep-1",
                sequence=2,
                changes={"jobs": [_job_summary(jobs[0])]},
                job_deltas={"upserted": [_job_summary(jobs[0])], "roster_size": 40},
            )
        )
        assert len(published) == 1
        assert published[-1]["sequence"] == 2

        # 2. Full roster rollover with 40 (>32) jobs followed immediately by a
        # small streaming update: rollover runs off MainThread on lop-io-snap
        # and publishes strictly BEFORE the follow-up update.
        main_thread_id = threading.get_ident()
        rollover_threads: list[tuple[int, str]] = []
        orig_build = bridge._build_frontend_payload

        def _spy_build(update: FrontendUpdate, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("wire_capture") is not None:
                rollover_threads.append((threading.get_ident(), threading.current_thread().name))
            return orig_build(update, **kwargs)

        monkeypatch.setattr(bridge, "_build_frontend_payload", _spy_build)
        bridge._frontend(
            FrontendUpdate(
                epoch="ep-1",
                sequence=3,
                changes={"jobs": [_job_summary(job) for job in jobs]},
            )
        )
        bridge._frontend(
            FrontendUpdate(
                epoch="ep-1",
                sequence=4,
                changes={"streaming": True},
            )
        )
        drain_task = getattr(bridge, "_frontend_drain_task", None)
        assert drain_task is not None
        await asyncio.wait_for(drain_task, timeout=5.0)

        assert [frame["sequence"] for frame in published[-2:]] == [3, 4]
        assert len(rollover_threads) == 1
        assert rollover_threads[0][0] != main_thread_id
        assert rollover_threads[0][1].startswith("lop-io-snap")
    finally:
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_frontend_drain_cancelled_on_close_never_advances_past_terminal_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing a bridge mid-rollover cancels _frontend_drain_task and freezes sequence."""
    jobs = freeze_raw_jobs(
        [
            {"id": f"j-{i}", "type": "subagent", "status": "running", "description": f"job {i}"}
            for i in range(40)
        ]
    )
    state = FrontendSessionState(
        session_id="s-close", epoch="ep-close", sequence=1, jobs=list(jobs)
    )

    class FakeRemote:
        is_cold = False
        verified_at = 1.0
        cold_reason = None
        attaching = False
        frontend_state = state

        def frontend_state_reference(self) -> tuple[Any, FrontendSessionState]:
            return None, state

        async def dispose(self) -> None:
            return None

    executors = ServerExecutors()
    worker_entered = threading.Event()
    release_worker = threading.Event()
    try:
        bridge = desktop_sessions_utils.DesktopSessionBridge(
            tmp_path,
            "s-close",
            cwd=str(tmp_path),
            retiring=lambda: False,
            executors=executors,
        )
        bridge.remote = FakeRemote()  # type: ignore[assignment]
        published: list[tuple[str, dict[str, Any]]] = []
        orig_publish = bridge.publish
        orig_build = bridge._build_frontend_payload

        def _spy_publish(kind: str, payload: dict[str, Any], **kw: Any) -> None:
            published.append((kind, payload))
            orig_publish(kind, payload, **kw)

        def _slow_build(update: FrontendUpdate, **kwargs: Any) -> dict[str, Any]:
            worker_entered.set()
            release_worker.wait(timeout=5.0)
            return orig_build(update, **kwargs)

        monkeypatch.setattr(bridge, "publish", _spy_publish)
        monkeypatch.setattr(bridge, "_build_frontend_payload", _slow_build)

        bridge._frontend(
            FrontendUpdate(
                epoch="ep-close",
                sequence=2,
                changes={"jobs": [_job_summary(job) for job in jobs]},
            )
        )
        drain_task = getattr(bridge, "_frontend_drain_task", None)
        assert drain_task is not None
        assert await asyncio.to_thread(worker_entered.wait, 5.0)

        await bridge.close(terminal_frame=("session.deleted", {"session_id": "s-close"}))
        assert bridge._closing is True
        assert getattr(bridge, "_frontend_drain_task", None) is None
        assert drain_task.done()
        assert bridge.sequence == 1

        # Let the worker thread finish and yield to the loop; stale frame must not emit.
        release_worker.set()
        await asyncio.sleep(0.05)
        assert published == []
        assert bridge.sequence == 1

        # Calling _frontend after close is a silent no-op and spawns no task.
        bridge._frontend(
            FrontendUpdate(
                epoch="ep-close",
                sequence=3,
                changes={"jobs": [_job_summary(job) for job in jobs]},
            )
        )
        assert getattr(bridge, "_frontend_drain_task", None) is None
        assert published == []
        assert bridge.sequence == 1
    finally:
        release_worker.set()
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_frontend_drain_drops_stale_epoch_frames_on_detach_and_epoch_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_detach(), _forget_remote_view(), and epoch rotation never leak epoch-A into epoch-B."""
    jobs = freeze_raw_jobs(
        [
            {"id": f"j-{i}", "type": "subagent", "status": "running", "description": f"job {i}"}
            for i in range(40)
        ]
    )
    state = FrontendSessionState(session_id="s-epoch", epoch="ep-a", sequence=1, jobs=list(jobs))

    class FakeRemote:
        is_cold = False
        verified_at = 1.0
        cold_reason = None
        attaching = False
        frontend_state = state

        def frontend_state_reference(self) -> tuple[Any, FrontendSessionState]:
            return None, state

        async def dispose(self) -> None:
            return None

    executors = ServerExecutors()
    try:
        # Case A: _detach() cancels in-flight rollover + clears queued follow-up.
        worker_entered = threading.Event()
        release_worker = threading.Event()
        bridge = desktop_sessions_utils.DesktopSessionBridge(
            tmp_path,
            "s-epoch-detach",
            cwd=str(tmp_path),
            retiring=lambda: False,
            executors=executors,
        )
        bridge.remote = FakeRemote()  # type: ignore[assignment]
        bridge.epoch = "epoch-A"
        published: list[tuple[str, int]] = []
        orig_build = bridge._build_frontend_payload

        def _slow_build(update: FrontendUpdate, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("wire_capture") is not None:
                worker_entered.set()
                release_worker.wait(timeout=5.0)
            return orig_build(update, **kwargs)

        monkeypatch.setattr(bridge, "_build_frontend_payload", _slow_build)
        monkeypatch.setattr(
            bridge,
            "publish",
            lambda kind, payload, **kw: published.append((bridge.epoch, payload["sequence"])),
        )

        bridge._frontend(
            FrontendUpdate(
                epoch="ep-a",
                sequence=2,
                changes={"jobs": [_job_summary(job) for job in jobs]},
            )
        )
        bridge._frontend(FrontendUpdate(epoch="ep-a", sequence=3, changes={"streaming": True}))
        drain_task = getattr(bridge, "_frontend_drain_task", None)
        assert drain_task is not None
        assert await asyncio.to_thread(worker_entered.wait, 5.0)

        await bridge._detach()
        bridge.epoch = "epoch-B"
        release_worker.set()
        await asyncio.sleep(0.05)
        assert drain_task.done()
        assert getattr(bridge, "_frontend_drain_task", None) is None
        assert not getattr(bridge, "_frontend_pending", None)
        assert published == [], f"pre-detach epoch-A frames leaked into epoch-B: {published}"

        # Case B: _forget_remote_view() cancels in-flight rollover & rotates epoch.
        worker_entered_b = threading.Event()
        release_worker_b = threading.Event()
        bridge_b = desktop_sessions_utils.DesktopSessionBridge(
            tmp_path,
            "s-epoch-forget",
            cwd=str(tmp_path),
            retiring=lambda: False,
            remote_row=object(),  # type: ignore[arg-type]
            executors=executors,
        )
        bridge_b.remote = FakeRemote()  # type: ignore[assignment]
        bridge_b.epoch = "epoch-A"
        published_b: list[tuple[str, int]] = []
        orig_build_b = bridge_b._build_frontend_payload

        def _slow_build_b(update: FrontendUpdate, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("wire_capture") is not None:
                worker_entered_b.set()
                release_worker_b.wait(timeout=5.0)
            return orig_build_b(update, **kwargs)

        monkeypatch.setattr(bridge_b, "_build_frontend_payload", _slow_build_b)
        monkeypatch.setattr(
            bridge_b,
            "publish",
            lambda kind, payload, **kw: published_b.append((bridge_b.epoch, payload["sequence"])),
        )

        bridge_b._frontend(
            FrontendUpdate(
                epoch="ep-a",
                sequence=2,
                changes={"jobs": [_job_summary(job) for job in jobs]},
            )
        )
        drain_task_b = getattr(bridge_b, "_frontend_drain_task", None)
        assert drain_task_b is not None
        assert await asyncio.to_thread(worker_entered_b.wait, 5.0)

        bridge_b._forget_remote_view()
        assert bridge_b.epoch != "epoch-A"
        release_worker_b.set()
        await asyncio.sleep(0.05)
        assert drain_task_b.done()
        assert getattr(bridge_b, "_frontend_drain_task", None) is None
        assert published_b == [], f"pre-forget epoch-A frames leaked: {published_b}"
        if bridge_b._disposals:
            await asyncio.gather(*bridge_b._disposals, return_exceptions=True)

        # Case C: Direct epoch rotation while rollover is in flight drops stale frame.
        worker_entered_c = threading.Event()
        release_worker_c = threading.Event()
        bridge_c = desktop_sessions_utils.DesktopSessionBridge(
            tmp_path,
            "s-epoch-rotate",
            cwd=str(tmp_path),
            retiring=lambda: False,
            executors=executors,
        )
        bridge_c.remote = FakeRemote()  # type: ignore[assignment]
        bridge_c.epoch = "epoch-A"
        published_c: list[tuple[str, int]] = []
        orig_build_c = bridge_c._build_frontend_payload

        def _slow_build_c(update: FrontendUpdate, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("wire_capture") is not None:
                worker_entered_c.set()
                release_worker_c.wait(timeout=5.0)
            return orig_build_c(update, **kwargs)

        monkeypatch.setattr(bridge_c, "_build_frontend_payload", _slow_build_c)
        monkeypatch.setattr(
            bridge_c,
            "publish",
            lambda kind, payload, **kw: published_c.append((bridge_c.epoch, payload["sequence"])),
        )

        bridge_c._frontend(
            FrontendUpdate(
                epoch="ep-a",
                sequence=2,
                changes={"jobs": [_job_summary(job) for job in jobs]},
            )
        )
        drain_task_c = getattr(bridge_c, "_frontend_drain_task", None)
        assert drain_task_c is not None
        assert await asyncio.to_thread(worker_entered_c.wait, 5.0)

        # Rotate epoch without calling _detach; epoch check must drop stale frame.
        bridge_c.epoch = "epoch-B"
        release_worker_c.set()
        await asyncio.wait_for(drain_task_c, timeout=5.0)
        assert getattr(bridge_c, "_frontend_drain_task", None) is None
        assert published_c == [], f"stale epoch-A frame emitted into epoch-B: {published_c}"
    finally:
        executors.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_assert_resident_watch_and_warm_bounds_wedged_update_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wedged update_desktop_watch times out cleanly and releases bridge.watch_lock."""
    pool = desktop_sessions_utils.DesktopSessions(tmp_path)
    monkeypatch.setattr(pool, "_RESIDENT_WATCH_TIMEOUT_S", 0.05)

    class WedgedRemote:
        is_cold = False

        async def update_desktop_watch(self, *, visible: bool, can_notify: bool) -> None:
            await asyncio.sleep(60.0)

    bridge = desktop_sessions_utils.DesktopSessionBridge(
        tmp_path, "s-wedged", cwd=str(tmp_path), retiring=lambda: False
    )
    bridge.remote = WedgedRemote()  # type: ignore[assignment]

    result = await asyncio.wait_for(pool._assert_resident_watch_and_warm(bridge), timeout=1.0)
    assert result == "warm"
    assert not bridge.watch_lock.locked()


def test_network_store_stat_cache_avoids_reparsing_and_invalidates_on_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """list_networks / _read_json cache unchanged files, reflect edits, and isolate mutations."""
    net_dir = tmp_path / "network" / "networks"
    net_dir.mkdir(parents=True)
    record = NetworkRecord(network_id="net_1", name="Alpha", self_device_id="dev_1")
    rec_path = net_dir / "net_1.json"
    rec_path.write_text(json.dumps(record.to_json()), encoding="utf-8")

    # Clear shared cache so our count starts clean.
    network_store._JSON_FILE_CACHE.clear()
    load_calls = 0
    orig_loader = network_store._load_json_dict

    def _counting_loader(path: Path) -> dict[str, Any] | None:
        nonlocal load_calls
        load_calls += 1
        return orig_loader(path)

    monkeypatch.setattr(network_store, "_load_json_dict", _counting_loader)

    first = network_store.list_networks(tmp_path)
    assert len(first) == 1 and first[0].name == "Alpha"
    assert load_calls == 1

    # Mutate returned record to ensure cache isolation.
    first[0].removed_ids.append("poisoned")
    second = network_store.list_networks(tmp_path)
    assert load_calls == 1, "unchanged file must hit StatFileCache without disk re-parse"
    assert second[0].removed_ids == []

    # In-place update (changes size/mtime) must invalidate immediately.
    record.name = "Beta-Updated"
    rec_path.write_text(json.dumps(record.to_json()), encoding="utf-8")
    third = network_store.list_networks(tmp_path)
    assert load_calls == 2
    assert third[0].name == "Beta-Updated"

    # Corrupt file is still quarantined without poisoning cache.
    bad_path = net_dir / "bad.json"
    bad_path.write_text("{not-json", encoding="utf-8")
    fourth = network_store.list_networks(tmp_path)
    assert len(fourth) == 1
    assert not bad_path.exists()
    assert (net_dir / f"bad.json{network_store.CORRUPT_SUFFIX}").exists()


def test_freeze_raw_jobs_produces_frozen_job_states() -> None:
    raw = [
        {"id": f"job-{i}", "type": "subagent", "status": "running", "description": f"d{i}"}
        for i in range(5)
    ]
    frozen = freeze_raw_jobs(raw)
    assert len(frozen) == 5
    assert all(isinstance(j, JobState) for j in frozen)
    # Second pass returns identical frozen instances by identity.
    assert freeze_raw_jobs(frozen) == frozen
    assert all(a is b for a, b in zip(frozen, freeze_raw_jobs(frozen), strict=True))
