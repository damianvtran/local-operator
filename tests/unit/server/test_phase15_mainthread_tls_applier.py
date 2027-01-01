"""Phase 15 regression tests: off-loop TLS/config reads and pooled frontend applier.

Covers both MainThread stall fixes captured in ``serve-stall-58556.log``:

1. **Zero per-call ``ssl.create_default_context()`` on the event loop** across all
   5 remaining ``httpx.AsyncClient(trust_env=False)`` sites
   (``tunnels.report.probe``, ``tunnels.setup.observe``, ``tunnels.service.run``,
   ``mobile.doctor._list_device_tunnels``, ``mobile.push_transport._default_client``),
   reusing ``async_http.tls_options()`` / ``bundled_ssl_context()`` while
   continuing to respect ``SSL_CERT_FILE`` overrides, plus off-loop execution of
   synchronous disk/SQLite reads in ``tunnels.setup.observe_local`` and
   ``tunnels.setup.observe``.
2. **Zero MainThread ``threading.Thread.start()`` stalls in
   ``_FrontendApplyPump``** via the dedicated bounded
   ``ServerExecutors.frontend_apply`` (``lop-io-frontend``) lane wired through
   ``DesktopSessions`` -> ``DesktopSessionBridge`` -> ``AttachedSession``.
"""

from __future__ import annotations

import concurrent.futures
import json
import socket
import ssl
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from local_operator import async_http
from local_operator.mobile import doctor as mobile_doctor
from local_operator.mobile import push_transport
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    DesktopSessions,
    write_desktop_marker,
)
from local_operator.server.utils.executors import ServerExecutors
from local_operator.session.attached import (
    AttachedSession,
    _FailedFrontendApply,
    _FrontendApplyPump,
    _FrontendApplyWork,
)
from local_operator.session.frontend_state import (
    FrontendModelSpec,
    FrontendSessionState,
    FrontendStateStore,
    FrontendUpdate,
    JobState,
)
from local_operator.tunnels import report as tunnel_report
from local_operator.tunnels import service as tunnel_service
from local_operator.tunnels import setup as tunnel_setup

SID_LOCAL = "112233445566"


def _sample_state(jobs: int = 2) -> FrontendSessionState:
    return FrontendSessionState(
        session_id=SID_LOCAL,
        epoch="owner",
        selected_model=FrontendModelSpec(provider="anthropic", model_id="m-1"),
        jobs=[JobState(id=f"child-{idx}", type="task", status="running") for idx in range(jobs)],
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _fake_attachments() -> Any:
    return object()


def _track_ssl_parses(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count every fresh CA-bundle parse inside ``ssl.create_default_context``."""
    real_create = ssl.create_default_context
    parses: list[int] = []

    def counting_create(*args: Any, **kwargs: Any) -> ssl.SSLContext:
        parses.append(1)
        return real_create(*args, **kwargs)

    monkeypatch.setattr(ssl, "create_default_context", counting_create)
    return parses


# ---------------------------------------------------------------------------
# Fix 1A: All 5 remaining httpx.AsyncClient(trust_env=False) sites use tls_options()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_report_probe_reuses_cached_ssl_context_and_respects_ssl_cert_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``tunnels.report.probe`` reuses ``bundled_ssl_context()`` and honors ``SSL_CERT_FILE``."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    async_http.bundled_ssl_context.cache_clear()
    cached_ctx = async_http.bundled_ssl_context()

    seen_kwargs: list[dict[str, Any]] = []
    real_client = httpx.AsyncClient

    async def respond(self: Any, request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"ok": True, "connected": True, "transport": "relay", "cloudflared": False},
            request=request,
        )

    def spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        seen_kwargs.append(dict(kwargs))
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    monkeypatch.setattr(tunnel_report.httpx, "AsyncClient", spy_client)
    parses = _track_ssl_parses(monkeypatch)

    for _ in range(3):
        result = await tunnel_report.probe({"gateway_port": 18080})
        assert result["state"] == "connected"
        assert result["transport"] == "relay"

    assert len(seen_kwargs) == 3
    assert all(kw.get("trust_env") is False for kw in seen_kwargs)
    assert all(kw.get("verify") is cached_ctx for kw in seen_kwargs)
    assert parses == [], f"expected zero ssl.create_default_context() parses, got {len(parses)}"

    # SSL_CERT_FILE override: tls_options() returns {} so httpx does not receive the cached ctx.
    monkeypatch.setenv("SSL_CERT_FILE", "/synthetic/custom-ca.pem")
    seen_kwargs.clear()
    result = await tunnel_report.probe({"gateway_port": 18080})
    assert result["state"] == "connected"
    assert len(seen_kwargs) == 1
    assert "verify" not in seen_kwargs[0]


@pytest.mark.asyncio
async def test_setup_observe_reuses_cached_ssl_context_and_respects_ssl_cert_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``tunnels.setup.observe`` passes ``tls_options()`` to ``httpx.AsyncClient``."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    async_http.bundled_ssl_context.cache_clear()
    cached_ctx = async_http.bundled_ssl_context()

    monkeypatch.setattr(tunnel_setup, "credential_id", lambda selected=None: selected or 42)
    monkeypatch.setattr(tunnel_setup, "_identity_label", lambda selected: "o***@example.com")
    monkeypatch.setattr(tunnel_setup.supervisors, "supervisor", lambda: "launchctl")
    monkeypatch.setattr(tunnel_setup.config, "relay_offered", lambda: True)
    monkeypatch.setattr(tunnel_setup, "_mobile_preflight", lambda value, pending: True)

    seen_kwargs: list[dict[str, Any]] = []
    real_client = httpx.AsyncClient

    def spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        seen_kwargs.append(dict(kwargs))
        return real_client(*args, **kwargs)

    async def fake_account_id(self: Any) -> str:
        return "acct-phase15"

    async def fake_request(self: Any, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if path == "/billing":
            return {"eligible": True, "active": True, "balance_usd": 10.0, "monthly_price_usd": 5}
        return {}

    monkeypatch.setattr(tunnel_setup.httpx, "AsyncClient", spy_client)
    monkeypatch.setattr(tunnel_setup.RadientTunnels, "account_id", fake_account_id)
    monkeypatch.setattr(tunnel_setup.RadientTunnels, "request", fake_request)
    parses = _track_ssl_parses(monkeypatch)

    for _ in range(3):
        plan = await tunnel_setup.observe(42)
        assert plan["step"] == "apply"

    assert len(seen_kwargs) == 3
    assert all(kw.get("trust_env") is False for kw in seen_kwargs)
    assert all(kw.get("verify") is cached_ctx for kw in seen_kwargs)
    assert parses == [], f"expected zero ssl.create_default_context() parses, got {len(parses)}"

    # SSL_CERT_FILE override omits the cached verify context.
    monkeypatch.setenv("SSL_CERT_FILE", "/synthetic/custom-ca.pem")
    seen_kwargs.clear()
    plan = await tunnel_setup.observe(42)
    assert plan["step"] == "apply"
    assert len(seen_kwargs) == 1
    assert "verify" not in seen_kwargs[0]


@pytest.mark.asyncio
async def test_mobile_doctor_list_device_tunnels_reuses_cached_ssl_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``mobile.doctor._list_device_tunnels`` passes ``tls_options()`` and honors overrides."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    async_http.bundled_ssl_context.cache_clear()
    cached_ctx = async_http.bundled_ssl_context()

    monkeypatch.setattr(mobile_doctor, "_pinned_bearer", lambda cred: ("tok-synthetic", ""))
    seen_kwargs: list[dict[str, Any]] = []
    real_client = httpx.AsyncClient

    async def respond(self: Any, request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"result": [{"device_id": "dev-1"}]},
            request=request,
        )

    def spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        seen_kwargs.append(dict(kwargs))
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    monkeypatch.setattr(httpx, "AsyncClient", spy_client)
    parses = _track_ssl_parses(monkeypatch)
    value = {"credential_id": 7, "record": {"device_id": "dev-1", "name": "box"}}

    for _ in range(3):
        count, reason = await mobile_doctor._list_device_tunnels(value)
        assert (count, reason) == (1, "")

    assert len(seen_kwargs) == 3
    assert all(kw.get("trust_env") is False for kw in seen_kwargs)
    assert all(kw.get("verify") is cached_ctx for kw in seen_kwargs)
    assert parses == [], f"expected zero ssl.create_default_context() parses, got {len(parses)}"

    monkeypatch.setenv("SSL_CERT_FILE", "/synthetic/custom-ca.pem")
    seen_kwargs.clear()
    count, reason = await mobile_doctor._list_device_tunnels(value)
    assert (count, reason) == (1, "")
    assert len(seen_kwargs) == 1
    assert "verify" not in seen_kwargs[0]


@pytest.mark.asyncio
async def test_push_transport_default_client_reuses_cached_ssl_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``mobile.push_transport._default_client`` reuses cached TLS roots and respects overrides."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    async_http.bundled_ssl_context.cache_clear()
    cached_ctx = async_http.bundled_ssl_context()

    seen_kwargs: list[dict[str, Any]] = []
    real_client = httpx.AsyncClient

    def spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        seen_kwargs.append(dict(kwargs))
        return real_client(*args, **kwargs)

    monkeypatch.setattr(push_transport.httpx, "AsyncClient", spy_client)
    parses = _track_ssl_parses(monkeypatch)

    for _ in range(3):
        async with push_transport._default_client():
            pass

    assert len(seen_kwargs) == 3
    assert all(kw.get("trust_env") is False for kw in seen_kwargs)
    assert all(kw.get("verify") is cached_ctx for kw in seen_kwargs)
    assert parses == [], f"expected zero ssl.create_default_context() parses, got {len(parses)}"

    monkeypatch.setenv("SSL_CERT_FILE", "/synthetic/custom-ca.pem")
    seen_kwargs.clear()
    async with push_transport._default_client():
        pass
    assert len(seen_kwargs) == 1
    assert "verify" not in seen_kwargs[0]


@pytest.mark.asyncio
async def test_tunnel_service_run_reuses_cached_ssl_context_and_respects_ssl_cert_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``tunnels.service.run`` passes ``tls_options()`` to its ``httpx.AsyncClient``."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    async_http.bundled_ssl_context.cache_clear()
    cached_ctx = async_http.bundled_ssl_context()

    port = _free_port()
    tunnel_dir = tmp_path / "tunnel"
    tunnel_dir.mkdir(parents=True, exist_ok=True)
    (tunnel_dir / "config.json").write_text(
        json.dumps(
            {
                "tunnel_id": "tun-phase15",
                "credential_id": 11,
                "gateway_port": port,
                "record": {"id": "tun-phase15", "harnesses": []},
            }
        )
    )

    monkeypatch.setattr(tunnel_service.install, "heal_pin_at_start", lambda: None)
    monkeypatch.setattr(tunnel_service.config, "transport_override", lambda: "")
    monkeypatch.setattr(tunnel_service, "cloudflared_binary", lambda _path=None: "/synthetic/cf")

    class _StopAfterClientBuild(Exception):
        pass

    seen_kwargs: list[dict[str, Any]] = []
    real_client = httpx.AsyncClient

    def spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        seen_kwargs.append(dict(kwargs))
        return real_client(*args, **kwargs)

    async def stop_at_connect(self: Any, method: str, path: str, **kwargs: Any) -> Any:
        raise _StopAfterClientBuild()

    monkeypatch.setattr(tunnel_service.httpx, "AsyncClient", spy_client)
    monkeypatch.setattr(tunnel_service.RadientTunnels, "request", stop_at_connect)
    parses = _track_ssl_parses(monkeypatch)

    for _ in range(2):
        with pytest.raises(_StopAfterClientBuild):
            await tunnel_service.run()

    assert len(seen_kwargs) == 2
    assert all(kw.get("trust_env") is False for kw in seen_kwargs)
    assert all(kw.get("verify") is cached_ctx for kw in seen_kwargs)
    assert parses == [], f"expected zero ssl.create_default_context() parses, got {len(parses)}"

    monkeypatch.setenv("SSL_CERT_FILE", "/synthetic/custom-ca.pem")
    seen_kwargs.clear()
    with pytest.raises(_StopAfterClientBuild):
        await tunnel_service.run()
    assert len(seen_kwargs) == 1
    assert "verify" not in seen_kwargs[0]


# ---------------------------------------------------------------------------
# Fix 1B: Off-loop sync config/AuthStore reads in tunnels/setup.py
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_setup_observe_local_runs_sync_reads_off_loop_and_propagates_corrupt_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``setup.observe_local`` executes config/AuthStore reads off MainThread."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    tunnel_dir = tmp_path / "tunnel"
    tunnel_dir.mkdir(parents=True, exist_ok=True)
    (tunnel_dir / "config.json").write_text(
        json.dumps({"credential_id": 9, "gateway_port": 18080, "stopped": True})
    )

    loop_thread = threading.current_thread()
    recorded_threads: dict[str, threading.Thread] = {}
    real_load = tunnel_setup.config.load
    real_pending = tunnel_setup._pending_intent

    def spy_load() -> dict[str, Any]:
        recorded_threads["config.load"] = threading.current_thread()
        return real_load()

    def spy_pending(*, configured: bool) -> dict[str, Any]:
        recorded_threads["_pending_intent"] = threading.current_thread()
        return real_pending(configured=configured)

    def spy_successor(value: dict[str, Any], pin: object) -> int | None:
        recorded_threads["_read_only_successor"] = threading.current_thread()
        return None

    def spy_choices() -> list[dict[str, Any]]:
        recorded_threads["local_credential_choices"] = threading.current_thread()
        return [{"id": 9, "identity_label": "o***@example.com"}]

    monkeypatch.setattr(tunnel_setup.config, "load", spy_load)
    monkeypatch.setattr(tunnel_setup, "_pending_intent", spy_pending)
    monkeypatch.setattr(tunnel_setup, "_read_only_successor", spy_successor)
    monkeypatch.setattr(tunnel_setup, "local_credential_choices", spy_choices)

    plan = await tunnel_setup.observe_local()
    assert plan["step"] == "stopped"
    assert set(recorded_threads) == {
        "config.load",
        "_pending_intent",
        "_read_only_successor",
        "local_credential_choices",
    }
    for name, thread in recorded_threads.items():
        assert thread is not loop_thread, f"{name} ran synchronously on the event loop thread"

    # CorruptSetupIntent must still propagate cleanly out of await observe_local().
    def raise_corrupt(*, configured: bool) -> dict[str, Any]:
        raise tunnel_setup.CorruptSetupIntent("corrupt create.json")

    monkeypatch.setattr(tunnel_setup, "_pending_intent", raise_corrupt)
    with pytest.raises(tunnel_setup.CorruptSetupIntent, match="corrupt create.json"):
        await tunnel_setup.observe_local()


@pytest.mark.asyncio
async def test_setup_observe_runs_sync_preamble_off_loop_and_propagates_corrupt_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``setup.observe`` executes config/AuthStore preamble reads off MainThread."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    tunnel_dir = tmp_path / "tunnel"
    tunnel_dir.mkdir(parents=True, exist_ok=True)
    (tunnel_dir / "config.json").write_text(
        json.dumps({"credential_id": 15, "gateway_port": 18080, "stopped": True})
    )

    loop_thread = threading.current_thread()
    recorded_threads: dict[str, threading.Thread] = {}
    real_load = tunnel_setup.config.load
    real_pending = tunnel_setup._pending_intent

    def spy_load() -> dict[str, Any]:
        recorded_threads["config.load"] = threading.current_thread()
        return real_load()

    def spy_pending(*, configured: bool) -> dict[str, Any]:
        recorded_threads["_pending_intent"] = threading.current_thread()
        return real_pending(configured=configured)

    def spy_usable(pin: object, *, owner_account: str | None = None) -> int | None:
        recorded_threads["usable_credential_id"] = threading.current_thread()
        return 15

    def spy_credential_id(selected: int | None = None) -> int:
        recorded_threads["credential_id"] = threading.current_thread()
        return 15

    def spy_identity_label(selected: int) -> str:
        recorded_threads["_identity_label"] = threading.current_thread()
        return "o***@example.com"

    monkeypatch.setattr(tunnel_setup.config, "load", spy_load)
    monkeypatch.setattr(tunnel_setup, "_pending_intent", spy_pending)
    monkeypatch.setattr(tunnel_setup, "usable_credential_id", spy_usable)
    monkeypatch.setattr(tunnel_setup, "credential_id", spy_credential_id)
    monkeypatch.setattr(tunnel_setup, "_identity_label", spy_identity_label)
    monkeypatch.setattr(
        tunnel_setup.report, "login_verdict", AsyncMock(return_value={"state": "ok"})
    )

    plan = await tunnel_setup.observe()
    assert plan["step"] == "stopped"
    assert set(recorded_threads) == {
        "config.load",
        "_pending_intent",
        "usable_credential_id",
        "credential_id",
        "_identity_label",
    }
    for name, thread in recorded_threads.items():
        assert thread is not loop_thread, f"{name} ran synchronously on the event loop thread"

    def raise_corrupt(*, configured: bool) -> dict[str, Any]:
        raise tunnel_setup.CorruptSetupIntent("corrupt observe intent")

    monkeypatch.setattr(tunnel_setup, "_pending_intent", raise_corrupt)
    with pytest.raises(tunnel_setup.CorruptSetupIntent, match="corrupt observe intent"):
        await tunnel_setup.observe()


# ---------------------------------------------------------------------------
# Fix 2: _FrontendApplyPump shared-executor contract + ServerExecutors wiring
# ---------------------------------------------------------------------------


def test_pooled_pump_preserves_strict_fifo_and_single_concurrency_across_bursts() -> None:
    """A pooled ``_FrontendApplyPump`` runs strictly serial FIFO across multiple bursts."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="test-fe-fifo")
    try:
        store = FrontendStateStore(_sample_state())
        applied_order: list[int] = []
        active = 0
        max_active = 0
        guard = threading.Lock()
        original_apply = FrontendStateStore.apply_update_for_publish

        class _InstrumentedPump(_FrontendApplyPump):
            def _process(self, work: _FrontendApplyWork) -> Any:
                nonlocal active, max_active
                with guard:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    # Slight yield increases overlap pressure across pool workers.
                    time.sleep(0.001)
                    result = super()._process(work)
                    applied_order.append(int(work.payload["sequence"]))
                    return result
                finally:
                    with guard:
                        active -= 1

        pump = _InstrumentedPump("fifo-test", on_ready=lambda: None, executor=pool)
        seq = 0
        # 5 distinct bursts separated by idle drains so _scheduled flips False->True repeatedly.
        for _burst in range(5):
            for _ in range(12):
                seq += 1
                refusal = pump.submit(
                    _FrontendApplyWork(
                        "update",
                        store,
                        {
                            "epoch": "owner",
                            "sequence": seq,
                            "changes": {"conversation_title": f"title-{seq}"},
                        },
                        attachment_store=_fake_attachments(),
                    )
                )
                assert refusal is None
            pump.wait_idle()

        assert original_apply is FrontendStateStore.apply_update_for_publish
        assert applied_order == list(range(1, 61))
        assert max_active == 1, f"pump ran {max_active} workers concurrently for one session"
        assert store.state.sequence == 60
        assert store.state.conversation_title == "title-60"
        pump.close()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def test_pooled_pump_never_starts_new_threads_on_main_thread_after_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After pool warmup, burst->drain cycles call ``threading.Thread.start`` ZERO times."""
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="test-fe-nostart"
    )
    try:
        # Warm both pool workers once before arming the Thread.start guard.
        barrier = threading.Barrier(2)
        futs = [pool.submit(barrier.wait, 5.0) for _ in range(2)]
        for fut in futs:
            fut.result(timeout=5.0)

        caller_thread = threading.current_thread()
        started_from_caller: list[str] = []
        real_start = threading.Thread.start

        def guarded_start(self: threading.Thread) -> None:
            if threading.current_thread() is caller_thread:
                started_from_caller.append(self.name)
            real_start(self)

        monkeypatch.setattr(threading.Thread, "start", guarded_start)

        store = FrontendStateStore(_sample_state())
        pump = _FrontendApplyPump("nostart-test", on_ready=lambda: None, executor=pool)
        for seq in range(1, 21):
            refusal = pump.submit(
                _FrontendApplyWork(
                    "update",
                    store,
                    {
                        "epoch": "owner",
                        "sequence": seq,
                        "changes": {"conversation_title": f"burst-{seq}"},
                    },
                    attachment_store=_fake_attachments(),
                )
            )
            assert refusal is None
            # Drain completely between every single frame to prove re-scheduling
            # never spawns a burst thread on MainThread.
            pump.wait_idle()

        assert (
            started_from_caller == []
        ), f"unexpected Thread.start on loop thread: {started_from_caller}"
        assert store.state.sequence == 20
        pump.close()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def test_pooled_pump_discard_drops_queued_and_stale_inflight_completions() -> None:
    """``discard()`` bumps generation so stale in-flight work produces no completion."""
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="test-fe-discard"
    )
    try:
        store = FrontendStateStore(_sample_state())
        entered = threading.Event()
        release = threading.Event()

        class _GatedPump(_FrontendApplyPump):
            def _process(self, work: _FrontendApplyWork) -> Any:
                if work.payload.get("block"):
                    entered.set()
                    assert release.wait(5.0)
                return super()._process(work)

        pump = _GatedPump("discard-test", on_ready=lambda: None, executor=pool)
        pump.submit(
            _FrontendApplyWork(
                "update",
                store,
                {
                    "epoch": "owner",
                    "sequence": 1,
                    "changes": {"conversation_title": "stale"},
                    "block": True,
                },
                attachment_store=_fake_attachments(),
            )
        )
        assert entered.wait(5.0)
        # Queue a second item behind the blocked one, then discard both.
        pump.submit(
            _FrontendApplyWork(
                "update",
                store,
                {"epoch": "owner", "sequence": 2, "changes": {"conversation_title": "dropped"}},
                attachment_store=_fake_attachments(),
            )
        )
        pump.discard()
        release.set()
        pump.wait_idle()

        assert pump.take_completion() is None
        # Fresh work after discard still succeeds normally.
        fresh_store = FrontendStateStore(_sample_state())
        pump.submit(
            _FrontendApplyWork(
                "update",
                fresh_store,
                {"epoch": "owner", "sequence": 1, "changes": {"conversation_title": "fresh"}},
                attachment_store=_fake_attachments(),
            )
        )
        pump.wait_idle()
        completion = pump.take_completion()
        assert completion is not None
        assert fresh_store.state.conversation_title == "fresh"
        pump.close()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def test_pooled_pump_mid_apply_failure_and_backlog_bounds() -> None:
    """Pooled pump reports ``_FailedFrontendApply`` on errors and enforces backlog limits."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-fe-fail")
    try:
        # 1. Mid-apply failure stops queue and delivers _FailedFrontendApply.
        store = FrontendStateStore(_sample_state())
        pump = _FrontendApplyPump("fail-test", on_ready=lambda: None, executor=pool)
        sentinel_client = object()
        # Sequence 99 fails strict sequence+1 check; sequence 100 behind it must be dropped.
        pump.submit(
            _FrontendApplyWork(
                "update",
                store,
                {"epoch": "owner", "sequence": 99, "changes": {"conversation_title": "bad"}},
                attachment_store=_fake_attachments(),
                client=sentinel_client,
            )
        )
        pump.submit(
            _FrontendApplyWork(
                "update",
                store,
                {"epoch": "owner", "sequence": 100, "changes": {"conversation_title": "behind"}},
                attachment_store=_fake_attachments(),
                client=sentinel_client,
            )
        )
        pump.wait_idle()
        comp = pump.take_completion()
        assert isinstance(comp, _FailedFrontendApply)
        assert comp.client is sentinel_client
        assert pump.take_completion() is None
        # Subsequent submits while failed are dropped silently.
        assert (
            pump.submit(
                _FrontendApplyWork(
                    "update",
                    store,
                    {"epoch": "owner", "sequence": 1, "changes": {"conversation_title": "ignored"}},
                    attachment_store=_fake_attachments(),
                )
            )
            is None
        )
        pump.wait_idle()
        assert store.state.sequence == 0
        pump.close()

        # 2. Backlog bounds (max_frames + max_age_s) enforced on pooled pump.
        entered = threading.Event()
        release = threading.Event()

        class _SlowPump(_FrontendApplyPump):
            def _process(self, work: _FrontendApplyWork) -> Any:
                entered.set()
                assert release.wait(5.0)
                return None

        bp = _SlowPump(
            "backlog-test",
            on_ready=lambda: None,
            max_frames=2,
            max_age_s=0.5,
            executor=pool,
        )
        bp.submit(_FrontendApplyWork("fold", store, {}))
        assert entered.wait(5.0)
        # Queue 2 items: fits under max_frames=2 (in-flight item is not counted).
        assert bp.submit(_FrontendApplyWork("fold", store, {})) is None
        assert bp.submit(_FrontendApplyWork("fold", store, {})) is None
        refusal = bp.submit(_FrontendApplyWork("fold", store, {}))
        assert refusal is not None and "2 frames queued" in refusal
        # Age bound check when queue has 1 aged frame.
        bp.discard()
        aged = _FrontendApplyWork("fold", store, {})
        aged.enqueued_at = time.monotonic() - 5.0
        with bp._cond:
            bp._queue.append(aged)
        age_refusal = bp.submit(_FrontendApplyWork("fold", store, {}))
        assert age_refusal is not None and "oldest queued frame waited" in age_refusal
        release.set()
        bp.close()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def test_pooled_pump_close_is_bounded_and_does_not_join_pool_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``close()`` waits boundedly on ``_busy`` and NEVER calls ``Thread.join`` on a pool worker."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-fe-close")
    entered = threading.Event()
    release = threading.Event()
    try:
        store = FrontendStateStore(_sample_state())

        class _BlockingPump(_FrontendApplyPump):
            def _process(self, work: _FrontendApplyWork) -> Any:
                entered.set()
                release.wait(5.0)
                return None

        pump = _BlockingPump("close-test", on_ready=lambda: None, executor=pool)
        pump.submit(_FrontendApplyWork("fold", store, {}))
        assert entered.wait(5.0)

        join_calls: list[str] = []
        real_join = threading.Thread.join

        def spy_join(self: threading.Thread, timeout: float | None = None) -> None:
            if self.name.startswith("test-fe-close"):
                join_calls.append(self.name)
            real_join(self, timeout=timeout)

        monkeypatch.setattr(threading.Thread, "join", spy_join)

        t0 = time.monotonic()
        pump.close()
        elapsed = time.monotonic() - t0

        assert join_calls == [], f"close() must never join a shared pool thread: {join_calls}"
        assert elapsed < 1.5, f"close() waited unexpectedly long: {elapsed:.2f}s"
        # Pool stays healthy for other tasks after pump.close().
        assert pool.submit(lambda: "ok").result(timeout=5.0) == "ok"
    finally:
        release.set()
        pool.shutdown(wait=True, cancel_futures=True)


def test_pooled_pump_handles_executor_shutdown_runtime_error_cleanly() -> None:
    """Submitting after executor shutdown drops work cleanly without raising or hanging."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-fe-shut")
    pool.shutdown(wait=True, cancel_futures=True)

    store = FrontendStateStore(_sample_state())
    pump = _FrontendApplyPump("shutdown-test", on_ready=lambda: None, executor=pool)
    refusal = pump.submit(
        _FrontendApplyWork(
            "update",
            store,
            {"epoch": "owner", "sequence": 1, "changes": {"conversation_title": "late"}},
            attachment_store=_fake_attachments(),
        )
    )
    assert refusal is None
    assert pump._scheduled is False
    assert list(pump._queue) == []
    # Neither wait_idle() nor close() hangs.
    pump.wait_idle()
    pump.close()


@pytest.mark.asyncio
async def test_server_executors_wires_frontend_apply_through_desktop_sessions_with_zero_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ServerExecutors.frontend_apply`` wires into ``DesktopSessions`` -> ``AttachedSession``."""
    session_dir = tmp_path / "sessions" / SID_LOCAL
    session_dir.mkdir(parents=True, exist_ok=True)
    write_desktop_marker(session_dir, tmp_path)

    executors = ServerExecutors(
        interactive_workers=1,
        background_workers=1,
        snapshot_workers=1,
        meta_workers=1,
        search_workers=1,
        mesh_workers=1,
        frontend_apply_workers=2,
    )
    pool = DesktopSessions(tmp_path, executors=executors)
    seen_threads: list[str] = []
    original_apply = FrontendStateStore.apply_update_for_publish

    def spy_apply(self: FrontendStateStore, update: FrontendUpdate) -> Any:
        seen_threads.append(threading.current_thread().name)
        return original_apply(self, update)

    monkeypatch.setattr(FrontendStateStore, "apply_update_for_publish", spy_apply)

    try:
        async with pool.session(SID_LOCAL, read=True) as bridge:
            remote = bridge.remote
            assert isinstance(remote, AttachedSession)
            assert remote._frontend_apply_executor is executors.frontend_apply

            remote._install_frontend(_sample_state())
            remote._on_frontend_update(
                {
                    "epoch": "owner",
                    "sequence": 1,
                    "changes": {"conversation_title": "from-pooled-lane"},
                }
            )
            remote._flush_frontend_applies()

            assert remote._frontend_apply_pump is not None
            assert remote._frontend_apply_pump._executor is executors.frontend_apply
            assert remote._frontend_store is not None
            assert remote._frontend_store.state.conversation_title == "from-pooled-lane"
            assert seen_threads, "expected apply_update_for_publish to run"
            assert all(name.startswith("lop-io-frontend") for name in seen_threads), seen_threads
    finally:
        await pool.close()
        executors.shutdown(wait=True, cancel_futures=True)

    assert executors.closed is True
    with pytest.raises(RuntimeError):
        executors.frontend_apply.submit(lambda: None)
    leaked = [
        t.name
        for t in threading.enumerate()
        if t.is_alive()
        and (t.name.startswith("lop-io-frontend") or t.name.startswith("frontend-apply-"))
    ]
    assert leaked == [], f"leaked frontend apply threads after shutdown: {leaked}"


@pytest.mark.asyncio
async def test_desktop_bridge_remote_peer_facade_forwards_frontend_apply_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remote-peer facades opened via ``DesktopSessionBridge`` also receive ``frontend_apply``."""
    from types import SimpleNamespace

    from local_operator.session import remote_open

    captured: dict[str, Any] = {}

    async def spy_open(session_id: str, **kwargs: Any) -> Any:
        captured.update(kwargs)

        async def _never() -> None:
            raise AssertionError("no takeover")

        return await AttachedSession.cold(
            session_id,
            config_dir=kwargs["config_dir"],
            cwd="",
            takeover_factory=_never,
            surface=kwargs["surface"],
            frontend_apply_executor=kwargs.get("frontend_apply_executor"),
        )

    monkeypatch.setattr(remote_open, "open_remote_viewer", spy_open)
    executors = ServerExecutors(frontend_apply_workers=1)
    peer_row: Any = SimpleNamespace(id="peer-sid-1234", owner_device="dev-peer")
    bridge = DesktopSessionBridge(
        tmp_path,
        "peer-sid-1234",
        "",
        remote_row=peer_row,
        executors=executors,
    )
    try:
        remote = await bridge._ensure_facade()
        assert captured.get("frontend_apply_executor") is executors.frontend_apply
        assert remote._frontend_apply_executor is executors.frontend_apply
    finally:
        await bridge.close()
        executors.shutdown(wait=True, cancel_futures=True)
