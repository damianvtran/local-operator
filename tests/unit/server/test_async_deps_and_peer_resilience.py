"""Regression tests for Phase 2 (WS D+E): async FastAPI dependencies and peer_check resilience."""

from __future__ import annotations

import asyncio
import ctypes
import errno
import inspect
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import anyio.to_thread
import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.server import dependencies as server_deps
from local_operator.server import desktop as desktop_mod
from local_operator.server import peer_check as pc
from local_operator.server.routes import static as static_route


def test_fast_path_dependencies_are_async_coroutines_in_place() -> None:
    """All pure in-memory FastAPI dependencies stay the same symbols as async def."""
    for fn in (
        desktop_mod.require_desktop,
        static_route._require_sign_auth,
        server_deps.get_config_manager,
        server_deps.get_agent_registry,
        server_deps.get_job_manager,
        server_deps.get_event_broker,
        server_deps.get_env_config,
        server_deps.get_scheduler_service,
    ):
        assert inspect.iscoroutinefunction(fn), f"{fn.__qualname__} must be async def"


@pytest.mark.asyncio
async def test_fastapi_resolves_async_dependencies_with_zero_anyio_threadpool_hops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure in-memory Depends() resolve on the event loop; sync dependency_overrides still work."""
    token = "synthetic-async-deps-token"
    monkeypatch.setattr(desktop_mod, "_SPAWN_BEARER", None)
    monkeypatch.setattr(desktop_mod, "_CLAIMED", None)
    monkeypatch.setenv(desktop_mod.TOKEN_ENV, token)
    monkeypatch.delenv(desktop_mod.ORIGINS_ENV, raising=False)

    probe = FastAPI()
    probe.state.config_manager = object()
    probe.state.agent_registry = object()
    probe.state.job_manager = object()
    probe.state.event_broker = object()
    probe.state.env_config = object()
    probe.state.scheduler_service = object()

    @probe.get("/probe", dependencies=[Depends(desktop_mod.require_desktop)])
    async def _probe(
        cfg: Any = Depends(server_deps.get_config_manager),
        reg: Any = Depends(server_deps.get_agent_registry),
        jm: Any = Depends(server_deps.get_job_manager),
        eb: Any = Depends(server_deps.get_event_broker),
        env: Any = Depends(server_deps.get_env_config),
        sched: Any = Depends(server_deps.get_scheduler_service),
    ) -> dict[str, bool]:
        return {
            "all_matched": (
                cfg is probe.state.config_manager
                and reg is probe.state.agent_registry
                and jm is probe.state.job_manager
                and eb is probe.state.event_broker
                and env is probe.state.env_config
                and sched is probe.state.scheduler_service
            )
        }

    @probe.get("/sign-auth", dependencies=[Depends(static_route._require_sign_auth)])
    async def _sign_auth() -> dict[str, bool]:
        return {"ok": True}

    async def _forbid_threadpool(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"unexpected anyio.to_thread.run_sync call: {args[:1]}")

    monkeypatch.setattr(anyio.to_thread, "run_sync", _forbid_threadpool)

    async with AsyncClient(
        transport=ASGITransport(app=probe),
        base_url="http://127.0.0.1:1111",
    ) as client:
        unauth = await client.get("/probe")
        assert unauth.status_code == 401

        ok = await client.get("/probe", headers={"Authorization": f"Bearer {token}"})
        assert ok.status_code == 200
        assert ok.json() == {"all_matched": True}

        sign_ok = await client.get("/sign-auth", headers={"Authorization": f"Bearer {token}"})
        assert sign_ok.status_code == 200
        assert sign_ok.json() == {"ok": True}

    # Verify dependency_overrides keyed by exact function identity still works
    # with both sync and async override callables.
    override_cfg = object()
    override_calls: list[str] = []
    probe.dependency_overrides[desktop_mod.require_desktop] = lambda: override_calls.append("sync")
    probe.dependency_overrides[server_deps.get_config_manager] = lambda: override_cfg

    @probe.get("/override-check", dependencies=[Depends(desktop_mod.require_desktop)])
    async def _override_check(
        cfg: Any = Depends(server_deps.get_config_manager),
    ) -> dict[str, bool]:
        return {"overridden": cfg is override_cfg}

    # Restore run_sync because FastAPI runs sync lambda overrides on threadpool.
    monkeypatch.undo()
    async with AsyncClient(
        transport=ASGITransport(app=probe),
        base_url="http://127.0.0.1:1111",
    ) as client:
        resp = await client.get("/override-check")
        assert resp.status_code == 200
        assert resp.json() == {"overridden": True}
        assert override_calls == ["sync"]


def test_mac_libproc_prunes_dead_pids_on_walk_and_preserves_live_zero_fd_pid(
    tmp_path: Path,
) -> None:
    """ESRCH/EPERM prunes dead hints and persists to store; got==0 errno==0 stays alive."""
    store = tmp_path / pc.HINTS_STORE_FILENAME
    lookup = object.__new__(pc.MacLibprocLookup)
    lookup._uid = os.getuid() if hasattr(os, "getuid") else 501
    lookup._hints_store = store
    lookup._hints_lock = threading.Lock()
    lookup._store_lock = threading.Lock()
    lookup._local = threading.local()

    dead_esrch = 700_001
    foreign_eperm = 700_002
    live_zero_fd = 700_003
    lookup._hints = pc.OrderedDict(
        [(dead_esrch, None), (foreign_eperm, None), (live_zero_fd, None)]
    )

    def fake_pidinfo(pid: int, flavor: int, arg: int, buf: Any, size: int) -> int:
        if pid == dead_esrch:
            ctypes.set_errno(errno.ESRCH)
            return 0
        if pid == foreign_eperm:
            ctypes.set_errno(errno.EPERM)
            return 0
        # Live process with 0 open FDs returns got == 0 and errno == 0.
        ctypes.set_errno(0)
        return 0

    lookup._pidinfo = fake_pidinfo  # type: ignore[method-assign]
    pair = (
        pc.normalize_endpoint("127.0.0.1", 52000),
        pc.normalize_endpoint("127.0.0.1", 1111),
    )

    assert lookup.hinted_owner_uids([pair]) == [None]
    assert list(lookup._hints) == [live_zero_fd]
    persisted = json.loads(store.read_text(encoding="utf-8"))
    assert persisted["pids"] == [live_zero_fd]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS dead-pid hint store pruning")
def test_mac_libproc_load_hint_pids_prunes_reaped_child_and_rewrites_store(
    tmp_path: Path,
) -> None:
    """Starting MacLibprocLookup drops dead pids from peer-check-hints.json immediately."""
    child = subprocess.Popen([sys.executable, "-I", "-S", "-c", "pass"])
    dead_pid = child.pid
    child.wait(timeout=5)

    live_pid = os.getpid()
    store = tmp_path / pc.HINTS_STORE_FILENAME
    store.write_text(
        json.dumps({"version": 1, "uid": os.getuid(), "pids": [dead_pid, live_pid]}),
        encoding="utf-8",
    )

    lookup = pc.MacLibprocLookup(hints_store=store)
    assert list(lookup._hints) == [live_pid]
    rewritten = json.loads(store.read_text(encoding="utf-8"))
    assert rewritten["pids"] == [live_pid]


def test_mac_libproc_owner_uids_prioritizes_ppid_before_list_pids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold start resolves parent-owned connections via os.getppid() without calling _list_pids."""
    lookup = object.__new__(pc.MacLibprocLookup)
    lookup._uid = os.getuid() if hasattr(os, "getuid") else 501
    lookup._hints = pc.OrderedDict()
    lookup._hints_store = None
    lookup._hints_lock = threading.Lock()
    lookup._store_lock = threading.Lock()
    lookup._local = threading.local()

    fake_ppid = os.getpid() + 2000
    monkeypatch.setattr(os, "getppid", lambda: fake_ppid)

    target_pair = (
        pc.normalize_endpoint("127.0.0.1", 53000),
        pc.normalize_endpoint("127.0.0.1", 1111),
    )
    wrong_pair = (
        pc.normalize_endpoint("127.0.0.1", 53001),
        pc.normalize_endpoint("127.0.0.1", 1111),
    )

    list_called = False

    def _no_list_pids() -> list[int]:
        nonlocal list_called
        list_called = True
        return []

    def fake_pairs(pid: int, ports: Any, tick: Any = None) -> Any:
        if pid == fake_ppid:
            yield target_pair

    lookup._list_pids = _no_list_pids  # type: ignore[method-assign]
    lookup._pid_tcp_pairs = fake_pairs  # type: ignore[method-assign]

    # Exact 4-tuple match on ppid resolves immediately with 0 _list_pids calls.
    assert lookup.owner_uids([target_pair]) == [lookup._uid]
    assert list_called is False
    assert fake_ppid in lookup._hints

    # Wrong 4-tuple still does NOT match ppid (security invariant preserved).
    lookup._hints.clear()
    assert lookup.owner_uids([wrong_pair]) == [None]
    assert list_called is True


@pytest.mark.asyncio
async def test_peer_gate_two_step_rescan_admits_on_second_rescan_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounded 2-step rescan (0.02s, 0.08s) recovers transient misses and stays fail-closed."""
    my_uid = os.getuid() if hasattr(os, "getuid") else 501
    recorded_sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def spy_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", spy_sleep)
    monkeypatch.setattr(pc, "NOT_FOUND_RESCAN_S", 0.02)

    client = pc.normalize_endpoint("127.0.0.1", 54000)
    server = pc.normalize_endpoint("127.0.0.1", 1111)

    class SequenceLookup:
        mechanism = "seq-test"
        admits_root = False
        stoppable = False

        def __init__(self, outcomes: list[int | None]) -> None:
            self._outcomes = list(outcomes)
            self.calls = 0

        def owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:
            self.calls += 1
            return self._outcomes.pop(0) if self._outcomes else None

    # 1. Recovers on the 2nd rescan (None -> 0.02 s -> None -> 0.08 s -> my_uid).
    rec_lookup = SequenceLookup([None, None, my_uid])
    rec_gate = pc.PeerGate(pc.GateStatus("enforcing", mechanism="seq-test"), rec_lookup)
    dec_ok = await rec_gate.check(client, server, peer_gone=lambda: False)
    assert dec_ok.admit is True
    assert rec_lookup.calls == 3
    assert recorded_sleeps == [0.02, 0.08]

    # 2. Foreign uid on pass 1 returns immediate 403 without any rescan sleep.
    recorded_sleeps.clear()
    foreign_lookup = SequenceLookup([my_uid + 1])
    foreign_gate = pc.PeerGate(pc.GateStatus("enforcing", mechanism="seq-test"), foreign_lookup)
    dec_403 = await foreign_gate.check(client, server, peer_gone=lambda: False)
    assert dec_403.admit is False
    assert dec_403.response.startswith(b"HTTP/1.1 403 ")
    assert foreign_lookup.calls == 1
    assert recorded_sleeps == []

    # 3. Persistent None makes 3 scans (initial + 2 rescans) and refuses 503 peer_uid_unknown.
    recorded_sleeps.clear()
    miss_lookup = SequenceLookup([None, None, None])
    miss_gate = pc.PeerGate(pc.GateStatus("enforcing", mechanism="seq-test"), miss_lookup)
    dec_503 = await miss_gate.check(client, server, peer_gone=lambda: False)
    assert dec_503.admit is False
    assert dec_503.response.startswith(b"HTTP/1.1 503 ")
    assert b"peer_uid_unknown" in dec_503.response
    assert miss_lookup.calls == 3
    assert recorded_sleeps == [0.02, 0.08]
