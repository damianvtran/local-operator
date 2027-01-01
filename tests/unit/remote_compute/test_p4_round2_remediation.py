"""Round 2 remediation regression tests for PR #6017 (P4 cloud).

Covers real-path contracts that unit-only doubles missed in round 2:
- canonical `/watch` and `/warm` `cloud:` branches on a real FastAPI TestClient;
- live `projection` SSE stream (`STREAMED_LIVE_TOKEN` -> `STREAMED_LIVE_TOKEN tail`)
  through real `CloudComputeClient.stream` + `StreamEpochTracker` +
  `CloudSessionFacade._pump_loop`, plus stale `turn_end` `/history` refetch races;
- CLI `lop sessions --cloud` / `lop cloud resume` refusal copy, table labels and
  401 `LoginRequired` handling with zero tracebacks (capsys + real subprocess);
- locked refusal copy fidelity, slash `/network cloud` grammar and `/new` refusal;
- `/resume` picker cloud locality and preview `muted` contrast;
- TUI `/new c`, `/network cloud ` autocomplete, interactive `NetworkScreen` cloud
  entry, sign-in (never "busy") on `LoginRequired`/401, no fake `Opened` receipt on
  failed auth open, and cached bare-id `/resume`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator import cli
from local_operator.remote_compute import cloud_client as cc_mod
from local_operator.remote_compute import runner as runner_mod
from local_operator.remote_compute.cloud_client import (
    CloudComputeClient,
    CloudSessionSummary,
    CloudStreamEvent,
    StreamEpochTracker,
)
from local_operator.remote_compute.cloud_tiers import (
    CLOUD_COPY_EN,
    CLOUD_NETWORK_CHOICES,
    cloud_network_rows_line,
    cloud_refusal_action_hint,
    cloud_refusal_copy_text,
    tui_cloud_listing_summary,
)
from local_operator.remote_compute.errors import RemoteComputeError
from local_operator.server.desktop import require_desktop
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes import desktop_cloud_sessions as bff
from local_operator.server.routes import desktop_sessions as ds_routes
from local_operator.server.utils import cloud_facade as cf
from local_operator.slash_commands import (
    NETWORK_SUBCOMMAND_HELP,
    command_argument_is_used,
    command_argument_refusal,
    slash_command_for,
    whole_draft_command,
)
from local_operator.tunnels.errors import LoginRequired


def _mtexts(fac: Any) -> list[str]:
    return [str(m.text) for m in fac.history()]


# Exact literal P3 stream from cross_lane_api_contract.md §3.2 item 5 (+ turn_end v5
# appended by the gated harness after the v4 assertion to prove mirror-race safety).
CONTRACT_V1_V3_SSE = (  # fmt: off
    b'event: snapshot\ndata: {"type":"snapshot","epoch":"e1","version":1,"session":{"session_id":"c_test","status":"running","compute_mode":"cheap"},"messages_tail":[],"pending_queue":[]}\n\n'  # noqa: E501
    b'event: session_status\ndata: {"type":"session_status","epoch":"e1","version":2,"status":"running"}\n\n'  # noqa: E501
    b'event: projection\ndata: {"type":"projection","epoch":"e1","version":3,"session_id":"c_test","projection":{"kind":"session","session_id":"c_test","messages":[{"id":"m1","role":"assistant","text":"STREAMED_LIVE_TOKEN"}]}}\n\n'  # noqa: E501
    b": heartbeat\n\n"
)  # fmt: on
CONTRACT_V4_SSE = b'event: projection\ndata: {"type":"projection","epoch":"e1","version":4,"session_id":"c_test","projection":{"kind":"session","session_id":"c_test","messages":[{"id":"m1","role":"assistant","text":"STREAMED_LIVE_TOKEN tail"}]}}\n\n'  # noqa: E501
CONTRACT_TURN_END_SSE = b'event: turn_end\ndata: {"type":"turn_end","epoch":"e1","version":5}\n\n'


@pytest.fixture(autouse=True)
def _reset_cloud_cache():
    cf.reset_cloud_listing_cache_for_tests()
    yield
    cf.reset_cloud_listing_cache_for_tests()


@pytest.fixture(autouse=True)
def _cloud_default_mock_transport(monkeypatch: pytest.MonkeyPatch):
    """Inject an offline MockTransport into default `CloudComputeClient()` instances.

    Remote-compute conftest forbids constructing a bare `httpx.AsyncClient()` without
    an injected transport; `open_cloud_facade`/`_create_and_open_cloud` construct
    their client internally, so route their default HTTP client through MockTransport.
    """
    # These fixtures substitute the upstream transport, including explicit
    # local/HTTP sign-in refusals. Pin the synthetic login the client represents.
    login = cf.CloudLogin(1, "fixture", "generation", "https://api.radienthq.com")
    monkeypatch.setattr(cf, "cloud_login", lambda: login)
    orig_init = CloudComputeClient.__init__

    def _init(self: Any, client: Any = None, **kwargs: Any) -> None:
        use_fixture_transport = client is None
        if use_fixture_transport:
            client = httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda req: httpx.Response(503, json={"code": "capacity_unavailable"})
                )
            )
        orig_init(self, client=client, **kwargs)
        if use_fixture_transport:
            # Attach also reads /requests. Pair the synthetic login with its
            # offline transport: the empty test OAuth store would otherwise
            # expire the viewer before the transport can return its 503.
            # Stub only credential acquisition, not the client's login guards.
            self._auth._headers = AsyncMock(return_value={})
        self._owns_client = True

    monkeypatch.setattr(CloudComputeClient, "__init__", _init)


# ---------------------------------------------------------------------------
# MAJOR-1: canonical `/watch` and `/warm` on `cloud:` rows
# ---------------------------------------------------------------------------


def test_canonical_watch_and_warm_cloud_never_touch_local_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host_calls: list[str] = []

    def _host_spy(request: Any) -> Any:
        host_calls.append("host")

        class _Pool:
            def bump_list_epoch(self) -> None:
                return None

        return _Pool()

    monkeypatch.setattr(ds_routes, "host", _host_spy)

    fake = _BffFakeClient()
    login = cf.CloudLogin(1, "fixture", "generation", "https://api.radienthq.com")
    monkeypatch.setattr(bff, "cloud_login", lambda: login)
    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: fake)
    app = FastAPI()
    app.include_router(ds_routes.router)
    app.dependency_overrides[require_desktop] = lambda: None

    with TestClient(app, raise_server_exceptions=False) as tc:
        rw = tc.post(
            "/v1/desktop/sessions/cloud:abc/watch",
            json={"subscription_id": "a" * 32, "visible": True, "can_notify": False},
        )
        assert rw.status_code == 200, rw.text
        CRUDResponse[ds_routes.WatchReceipt].model_validate(rw.json())
        assert rw.json()["result"]["lease_seconds"] == 45
        assert host_calls == []

        rm = tc.post("/v1/desktop/sessions/cloud:abc/warm", json={})
        assert rm.status_code == 200, rm.text
        CRUDResponse[ds_routes.WarmReceipt].model_validate(rm.json())
        assert rm.json()["result"]["state"] in ("warm", "warming", "cold")
        assert host_calls == []

        # Neighbouring canonical cloud actions still work.
        assert (
            tc.post("/v1/desktop/sessions/cloud:abc/pin", json={"pinned": True}).status_code == 200
        )
        assert (
            tc.request(
                "DELETE", "/v1/desktop/sessions/cloud:abc", json={"confirmed": True}
            ).status_code
            == 200
        )
        ev = tc.get("/v1/desktop/sessions/cloud:abc/events")
        assert ev.status_code == 200 and ev.headers["content-type"].startswith("text/event-stream")
        assert ": connected" in ev.text


class _BffFakeClient:
    async def get_session(self, session_id: str) -> dict[str, Any]:
        return {"session_id": session_id}

    async def patch_session(self, session_id: str, **kw: Any) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "title": "t",
            "status": "running",
            "compute_mode": "cheap",
            "pinned": bool(kw.get("pinned", False)),
        }

    async def delete_session(self, session_id: str) -> dict[str, Any]:
        return {"deleted": True, "session_id": session_id}

    async def stream(self, session_id: str, **kw: Any) -> AsyncIterator[Any]:
        yield CloudStreamEvent(
            event="snapshot",
            data={"type": "snapshot", "epoch": "e1", "version": 1, "messages_tail": []},
            event_id="1",
        )

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------------------
# MAJOR-2: live projection stream contract + monotonic mirror merge
# ---------------------------------------------------------------------------


def test_stream_epoch_tracker_literal_contract_dispositions() -> None:
    raw = CONTRACT_V1_V3_SSE + CONTRACT_V4_SSE
    blocks = [b for b in raw.split(b"\n\n") if b.strip()]
    t = StreamEpochTracker()
    dispositions: list[str] = []
    for blk in blocks:
        lines = blk.decode("utf-8").splitlines()
        ev = cc_mod._decode_sse_block(lines)
        if ev is None:
            continue  # `: heartbeat` never reaches version tracker
        dispositions.append(t.accept(ev))
    assert dispositions == ["snapshot", "apply", "apply", "apply"]


@pytest.mark.asyncio
async def test_live_projection_stream_tokens_and_turn_end_mirror_race() -> None:
    v3_written = asyncio.Event()
    v4_written = asyncio.Event()
    release_v4 = asyncio.Event()
    release_turn_end = asyncio.Event()
    history_calls = {"n": 0}

    class _GatedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield CONTRACT_V1_V3_SSE
            v3_written.set()
            await asyncio.wait_for(release_v4.wait(), timeout=8.0)
            yield CONTRACT_V4_SSE
            v4_written.set()
            await asyncio.wait_for(release_turn_end.wait(), timeout=8.0)
            yield CONTRACT_TURN_END_SSE
            # Keep stream open briefly like a live daemon SSE stream (no EOF cut).
            await asyncio.sleep(30)

    async def _handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/stream"):
            return httpx.Response(
                200, stream=_GatedStream(), headers={"Content-Type": "text/event-stream"}
            )
        if path.endswith("/history"):
            history_calls["n"] += 1
            # Stale mirror: either empty (runner `/sync` not committed) or missing `tail`.
            return httpx.Response(
                200,
                json={
                    "messages": [{"id": "m1", "role": "assistant", "text": "STREAMED_LIVE_TOKEN"}]
                },
            )
        return httpx.Response(
            200,
            json={
                "session_id": "c_test",
                "title": "Live cloud",
                "status": "running",
                "compute_mode": "cheap",
            },
        )

    class _Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return await _handle(request)

    http = httpx.AsyncClient(transport=_Transport(), base_url="https://api.radienthq.com")
    client = CloudComputeClient(client=http, base_url="https://api.radienthq.com")
    client._headers = AsyncMock(  # type: ignore[method-assign]
        return_value={"Authorization": "Bearer test-token"}
    )

    fac = cf.CloudSessionFacade("cloud:c_test", client=client)
    seen_events: list[Any] = []
    unsubscribe = fac.subscribe(seen_events.append)
    try:
        await asyncio.wait_for(v3_written.wait(), timeout=5.0)
        # v3 `STREAMED_LIVE_TOKEN` MUST be visible live BEFORE the stream ends / v4 arrives.
        deadline = asyncio.get_running_loop().time() + 4.0
        while asyncio.get_running_loop().time() < deadline:
            texts = _mtexts(fac)
            if "STREAMED_LIVE_TOKEN" in texts:
                break
            await asyncio.sleep(0.02)
        texts_v3 = _mtexts(fac)
        assert "STREAMED_LIVE_TOKEN" in texts_v3, f"v3 token missing live: {texts_v3}"
        assert not v4_written.is_set(), "v3 assertion must run before v4 frame is emitted"

        release_v4.set()
        await asyncio.wait_for(v4_written.wait(), timeout=5.0)
        deadline = asyncio.get_running_loop().time() + 4.0
        while asyncio.get_running_loop().time() < deadline:
            texts = _mtexts(fac)
            if "STREAMED_LIVE_TOKEN tail" in texts:
                break
            await asyncio.sleep(0.02)
        texts_v4 = _mtexts(fac)
        assert "STREAMED_LIVE_TOKEN tail" in texts_v4, f"v4 update missing: {texts_v4}"
        assert sum(1 for t in texts_v4 if "STREAMED_LIVE_TOKEN" in t) == 1, texts_v4
        assert len([e for e in fac._history_entries if e["id"] == "m1"]) == 1
        # Summary applied from frame, `session_status` did not clobber it badly.
        assert fac.summary is not None and fac.summary.compute_mode == "cheap"

        before_h = history_calls["n"]
        release_turn_end.set()
        # Let `turn_end` background `/history` refetch complete (stale mirror response).
        deadline = asyncio.get_running_loop().time() + 4.0
        while asyncio.get_running_loop().time() < deadline and history_calls["n"] <= before_h:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.1)
        texts_end = _mtexts(fac)
        assert (
            "STREAMED_LIVE_TOKEN tail" in texts_end
        ), f"turn_end refetch clobbered tokens: {texts_end}"
        assert sum(1 for t in texts_end if "STREAMED_LIVE_TOKEN" in t) == 1
        assert unsubscribe is not None
    finally:
        unsubscribe()
        await fac.dispose()


@pytest.mark.asyncio
async def test_snapshot_and_outer_convenience_projection_applied_from_frame() -> None:
    class _NoHttp:
        async def history(self, *a: Any, **k: Any) -> dict[str, Any]:
            raise AssertionError("snapshot with messages_tail must not need HTTP /history")

        async def get_session(self, *a: Any, **k: Any) -> dict[str, Any]:
            raise AssertionError("snapshot must apply from frame without HTTP")

    fac = cf.CloudSessionFacade("cloud:cs-snap", client=_NoHttp())  # type: ignore[arg-type]
    fac._handlers.append(lambda e: None)  # non-empty so pump/handler guards see subscribers
    snap = CloudStreamEvent(
        event="snapshot",
        data={
            "type": "snapshot",
            "epoch": "e1",
            "version": 1,
            "session": {"session_id": "cs-snap", "title": "Frame title", "status": "running"},
            "messages_tail": [{"id": "m0", "role": "user", "text": "from frame snapshot"}],
        },
    )
    fac._handle_stream_event(snap)
    assert _mtexts(fac) == ["from frame snapshot"]
    assert fac.summary is not None and fac.summary.title == "Frame title"

    # Outer convenience `messages` on projection frame updates existing id in place.
    p3 = CloudStreamEvent(
        event="projection",
        data={
            "type": "projection",
            "epoch": "e1",
            "version": 2,
            "messages": [{"id": "m0", "role": "assistant", "text": "hello"}],
        },
    )
    fac._handle_stream_event(p3)
    p4 = CloudStreamEvent(
        event="projection",
        data={
            "type": "projection",
            "epoch": "e1",
            "version": 3,
            "messages": [{"id": "m0", "role": "assistant", "text": "hello world"}],
        },
    )
    fac._handle_stream_event(p4)
    assert _mtexts(fac) == ["hello world"]
    assert len(fac.history()) == 1


# ---------------------------------------------------------------------------
# Copy C2-C6, C8 + SEC-MINOR-R2-1
# ---------------------------------------------------------------------------


def test_network_cloud_grammar_help_and_new_refusal() -> None:
    net = slash_command_for("/network")
    new_spec = slash_command_for("/new")
    assert net is not None and new_spec is not None
    for tail in (
        "cloud",
        "cloud new",
        "cloud cheap",
        "cloud fast",
        "cloud new cheap",
        "cloud cheap my prompt",
        "cloud new fast write a haiku",
    ):
        assert command_argument_refusal(net, tail) is None, tail
        assert command_argument_is_used(net, tail), tail
        assert whole_draft_command(f"/network {tail}") is not None, tail
    assert len(NETWORK_SUBCOMMAND_HELP["cloud"]) <= 42

    ref = command_argument_refusal(new_spec, "bogus peer extra words")
    assert ref == "Use /new, /new remote <peer>, or /new cloud [cheap|fast] [prompt]"
    assert "—" not in ref and "/new cloud" in ref

    # Word-safe truncation never cuts `Radient Cloud` mid-brand.
    for w in (32, 42, 50, 54, 60):
        s = cloud_network_rows_line(w)
        for partial in ("Radient C", "Radient Cl", "Radient Clo", "Radient Clou"):
            assert not s.endswith(partial), (w, s)


def test_refusal_copy_locked_strings_images_session_running_and_bff_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    e402 = RemoteComputeError("srv", code="insufficient_credits", status=402)
    s402 = cloud_refusal_copy_text(e402, operation="create")
    assert s402 == CLOUD_COPY_EN["refusal.insufficient_credits"]
    assert s402.count("Add credits") == 1 and "https://" not in s402
    assert cloud_refusal_action_hint(e402) == "https://console.radienthq.com"

    ebil = RemoteComputeError("srv", code="billing_exhausted_running", status=402)
    assert (
        cloud_refusal_copy_text(ebil, operation="steer")
        == CLOUD_COPY_EN["refusal.billing_exhausted_running"]
    )

    run8 = RemoteComputeError("srv", code="run_limit", status=409)
    run8.limit = 8  # type: ignore[attr-defined]
    assert "limit of 8 " in cloud_refusal_copy_text(run8, operation="steer")
    assert "{limit}" not in cloud_refusal_copy_text(run8, operation="steer")
    run_none = RemoteComputeError("srv", code="run_limit", status=409)
    assert "{limit}" not in cloud_refusal_copy_text(run_none)

    # `session_running` on steer never renders the settings label.
    sr = RemoteComputeError("srv", code="session_running", status=409)
    sr_txt = cloud_refusal_copy_text(sr, operation="steer")
    assert sr_txt != CLOUD_COPY_EN["compute.next_wake"]
    assert sr_txt != CLOUD_COPY_EN["refusal.generic"]
    assert cloud_refusal_copy_text(sr, operation="patch_compute_mode") == (
        CLOUD_COPY_EN["compute.next_wake"]
    )

    # Facade image copy carries recovery sentence and steer `session_running` is silent.
    class _Client:
        async def steer(self, *a: Any, **k: Any) -> dict[str, Any]:
            raise RemoteComputeError("srv", code="session_running", status=409)

    async def _check_facade() -> None:
        fac = cf.CloudSessionFacade("cs-1", client=_Client())  # type: ignore[arg-type]
        with pytest.raises(RemoteComputeError) as ei:
            await fac.prompt("hello", images=[object()])
        assert str(ei.value) == CLOUD_COPY_EN["images.unsupported"]
        assert "Remove the image or choose a computer." in str(ei.value)
        res = await fac.prompt("hello again")
        assert res is None  # silent session_running on steer, never settings label

    asyncio.run(_check_facade())

    # BFF `/steer` and `/prompt` empty-text share identical body with NO refusal.generic.
    async def _check_bff() -> None:
        r1 = await bff.steer_cloud_session("cs_abc", bff.SteerCloudSessionBody(text="  "))
        r2 = await bff.proxy_cloud_prompt("cs_abc", "   ")
        assert r1.status_code == r2.status_code == 400
        e1 = json.loads(bytes(r1.body))["error"]
        e2 = json.loads(bytes(r2.body))["error"]
        assert e1 == e2
        assert e1["code"] == "invalid_request"
        assert "Message text is required" in e1["message"]
        assert "refusal_key" not in e1 and "remedy_key" not in e1

    asyncio.run(_check_bff())

    fsize = json.loads(
        bytes(
            bff._refusal(
                RemoteComputeError("x", code="file_too_large", status=413),
                operation="upload_file",
            ).body
        )
    )["error"]
    assert "File exceeds the 25\u00a0MB limit." in fsize["message"]
    assert "refusal_key" not in fsize
    uinv = json.loads(
        bytes(
            bff._refusal(
                RemoteComputeError("x", code="invalid_request", status=400),
                operation="upload_file",
            ).body
        )
    )["error"]
    assert "upload that file" in uinv["message"]
    assert "refusal_key" not in uinv and "remedy_key" not in uinv


def test_validate_cloud_server_base_url_rejects_127_dotted_dns_name() -> None:
    assert (
        runner_mod.validate_cloud_server_base_url("http://127.0.0.1:18080")
        == "http://127.0.0.1:18080"
    )
    assert (
        runner_mod.validate_cloud_server_base_url("http://127.1.2.3:9000")
        == "http://127.1.2.3:9000"
    )
    assert (
        runner_mod.validate_cloud_server_base_url("http://localhost:8080")
        == "http://localhost:8080"
    )
    for bad in ("http://127.0.evil.com", "http://127.evil.com", "http://2130706433"):
        with pytest.raises(runner_mod.RunnerBootError):
            runner_mod.validate_cloud_server_base_url(bad)


# ---------------------------------------------------------------------------
# CLI C4/C5/C6 + U4: capsys + real subprocess `main()`
# ---------------------------------------------------------------------------


class _CliFakeClient:
    fail_with: BaseException | None = None
    rows: list[dict[str, Any]] = []

    def __init__(self, *a: Any, **k: Any) -> None:
        pass

    async def aclose(self) -> None:
        return None

    async def list_sessions(self, **kw: Any) -> Any:
        if self.fail_with is not None:
            raise self.fail_with
        return type("Page", (), {"sessions": self.rows, "next_cursor": ""})()

    async def steer(self, *a: Any, **k: Any) -> dict[str, Any]:
        if self.fail_with is not None:
            raise self.fail_with
        return {"command_id": "cmd-1", "status": "queued"}


@pytest.mark.parametrize(
    ("exc", "must_contain", "must_not_contain"),
    [
        (
            RemoteComputeError("raw", code="capacity_unavailable", status=503),
            "Radient Cloud",
            ("capacity_unavailable", "Traceback", "("),
        ),
        (
            RemoteComputeError("raw", code=None, status=500),
            "We could not load your Radient Cloud sessions",
            ("cloud_listing_failed", "Traceback"),
        ),
        (
            RemoteComputeError("raw", code="insufficient_credits", status=402),
            "Your Radient balance is too low",
            ("insufficient_credits", "Traceback"),
        ),
        (
            LoginRequired("The Radient login was refused (HTTP 401)"),
            "Sign in with Radient",
            ("Traceback", "Stack Trace", "Please review"),
        ),
    ],
)
def test_cli_sessions_cloud_human_stderr_never_raw_codes_or_tracebacks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc: BaseException,
    must_contain: str,
    must_not_contain: tuple[str, ...],
) -> None:
    monkeypatch.setattr(cc_mod, "has_radient_login", lambda: True)
    monkeypatch.setattr(_CliFakeClient, "fail_with", exc)
    monkeypatch.setattr(cc_mod, "CloudComputeClient", _CliFakeClient)
    try:
        rc = cli.sessions_cloud_command(argparse.Namespace(json=False))
        cap = capsys.readouterr()
        assert rc == 1
        assert must_contain in cap.err
        for bad in must_not_contain:
            assert bad not in cap.err, f"{bad!r} leaked in {cap.err!r}"

        # `--json` keeps structured machine codes intact and clean.
        rcj = cli.sessions_cloud_command(argparse.Namespace(json=True))
        capj = capsys.readouterr()
        assert rcj == 1 and "Traceback" not in capj.err
        doc = json.loads(capj.out)
        assert "error" in doc and isinstance(doc["error"]["code"], str)
        if isinstance(exc, LoginRequired):
            assert doc["error"]["code"] == "login_required"
    finally:
        _CliFakeClient.fail_with = None


def test_cli_sessions_cloud_table_human_labels_cost_and_width(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from local_operator.remote_compute.cloud_client import CloudSessionSummary

    rows = [
        CloudSessionSummary.from_dict(
            {
                "session_id": "cs_1234567890abcdef",
                "title": "My project",
                "status": "provisioning",
                "compute_mode": "cheap",
                "observed_pool": "spot",
                "cost": {"amount_usd": 0.13029},
            }
        ),
        CloudSessionSummary.from_dict(
            {
                "session_id": "cs_fedcba0987654321",
                "title": "Second chat",
                "status": "capacity_unavailable",
                "compute_mode": "fast",
                "observed_pool": "on_demand",
                "cost": {"amount_usd": 0},
            }
        ),
        CloudSessionSummary.from_dict(
            {
                "session_id": "cs_emptytitle",
                "title": "",
                "status": "reclaiming",
                "compute_mode": "cheap",
            }
        ),
    ]
    monkeypatch.setattr(cc_mod, "has_radient_login", lambda: True)
    monkeypatch.setattr(_CliFakeClient, "rows", rows)
    monkeypatch.setattr(cc_mod, "CloudComputeClient", _CliFakeClient)
    monkeypatch.setenv("COLUMNS", "80")
    rc = cli.sessions_cloud_command(argparse.Namespace(json=False))
    out = capsys.readouterr().out
    assert rc == 0
    lines = [line for line in out.splitlines() if line.strip()]
    for tok in ("POOL", "spot", "on_demand", "provisioning", "capacity_unavailable", "reclaiming"):
        assert all(tok not in line for line in lines), f"{tok} in {lines}"
    assert "$0.13" in out and "$0.00" in out and "$0.13029" not in out
    assert "cloud:cs_1234567890abcdef" in out
    assert "Cheaper" in out and "Faster" in out
    assert "Starting…" in out and "Unavailable right now" in out
    assert "Untitled" in out
    table_lines = lines[: 1 + len(rows)]
    for tl in table_lines:
        assert len(tl) <= 80, (len(tl), tl)
    # STATUS column begins at the exact header offset on every row.
    head = table_lines[0]
    st_pos = head.index("STATUS")
    for rl in table_lines[1:]:
        assert rl[:st_pos].strip().startswith("cloud:")
        assert rl[st_pos:].startswith(("Starting", "Unavailable", "Asleep", "Running")), rl

    # Wide terminal: untitled fallback is never ellipsized away.
    monkeypatch.setenv("COLUMNS", "120")
    assert cli.sessions_cloud_command(argparse.Namespace(json=False)) == 0
    wide_out = capsys.readouterr().out
    assert "Untitled conversation" in wide_out


def test_cli_cloud_resume_run_limit_and_401_clean_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cc_mod, "has_radient_login", lambda: True)
    monkeypatch.setattr(cc_mod, "CloudComputeClient", _CliFakeClient)
    try:
        r8 = RemoteComputeError("x", code="run_limit", status=409)
        r8.limit = 8  # type: ignore[attr-defined]
        for exc, want in (
            (r8, "limit of 8 "),
            (RemoteComputeError("x", code="run_limit", status=409), "active cloud sessions"),
            (LoginRequired("refused 401"), "Sign in with Radient"),
        ):
            monkeypatch.setattr(_CliFakeClient, "fail_with", exc)
            rc = cli.cloud_command(
                argparse.Namespace(
                    cloud_command="resume", session_id="cs-abc", prompt="keep going", json=False
                )
            )
            cap = capsys.readouterr()
            assert rc == 1
            assert "{limit}" not in cap.err
            assert "Traceback" not in cap.err and "Please review" not in cap.err
            assert want in cap.err
    finally:
        _CliFakeClient.fail_with = None


def test_cli_real_main_subprocess_401_no_rich_traceback(tmp_path: Path) -> None:
    wt = str(Path(__file__).resolve().parents[3])
    boot = tmp_path / "boot_cli_401.py"
    boot.write_text(
        "import sys, httpx\n"
        "from local_operator.remote_compute import cloud_client as cc\n"
        "class _C:\n"
        "    def __init__(self, *a, **k): pass\n"
        "    async def aclose(self): pass\n"
        "    async def list_sessions(self, **kw):\n"
        "        raise cc._cloud_failed(httpx.Response(401, json={'code': 'unauthorized'}))\n"
        "    async def steer(self, *a, **k):\n"
        "        raise cc._cloud_failed(httpx.Response(401, json={'code': 'unauthorized'}))\n"
        "cc.CloudComputeClient = _C\n"
        "cc.has_radient_login = lambda: True\n"
        "from local_operator.cli import main\n"
        "sys.exit(main())\n"
    )
    home = tmp_path / "home"
    cfg = tmp_path / "cfg"
    (home / ".local-operator").mkdir(parents=True)
    cfg.mkdir()
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": wt,
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": str(home),
            "LOCAL_OPERATOR_CONFIG_DIR": str(cfg),
            "TERM": "xterm-256color",
        }
    )
    for argv in (
        ["sessions", "--cloud"],
        ["cloud", "resume", "cs-abc", "keep going"],
    ):
        proc = subprocess.Popen(
            [sys.executable, "-B", str(boot), *argv],
            cwd=wt,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            import signal

            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise AssertionError(f"CLI subprocess timed out for {argv}")
        assert proc.returncode == 1, (argv, proc.returncode, out, err)
        combined = out + "\n" + err
        assert "Sign in with Radient" in err, combined
        for bad in ("Traceback", "Stack Trace", "Please review", "local_operator.cli"):
            assert bad not in combined, (argv, bad, combined)


def test_tui_listing_summary_rows_fit_80_cols_and_no_empty_header() -> None:
    items = [
        {
            "session_id": f"cs-{i}",
            "title": "Holiday budget plan with a fairly long descriptive title",
            "status": "capacity_unavailable" if i == 0 else "provisioning",
            "compute_mode": "cheap" if i % 2 == 0 else "fast",
        }
        for i in range(4)
    ]
    text = tui_cloud_listing_summary(items, width=80)
    lines = text.splitlines()
    table_rows = [ln for ln in lines if ln.startswith("  ") and "cs-" in ln]
    assert len(table_rows) == 4
    for r in table_rows:
        assert len(r) <= 76, (len(r), r)
    assert "Unavailable right now" in text
    empty = tui_cloud_listing_summary([], width=80)
    assert "ID" not in empty.splitlines()[1]
    assert "Radient Cloud (0):" in empty


# ---------------------------------------------------------------------------
# Design M1 / M3: picker locality + muted contrast + untitled title
# ---------------------------------------------------------------------------


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rel_lum(rgb: tuple[int, int, int]) -> float:
    vals = []
    for c in rgb:
        v = c / 255.0
        vals.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]


def _contrast_ratio(a: str, b: str) -> float:
    la, lb = _rel_lum(_hex_rgb(a)), _rel_lum(_hex_rgb(b))
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def test_picker_cloud_rows_locality_in_id_col_and_local_rows_unchanged() -> None:
    from local_operator.tui import theme as theme_mod
    from local_operator.tui.widgets.session_picker import (
        SessionPickerScreen,
        render_rows,
    )

    cloud_row = cf.cloud_summary_to_session_row(
        {
            "session_id": "cs-holiday01",
            "title": "Holiday budget plan",
            "status": "running",
            "compute_mode": "cheap",
        }
    )
    local_row = cf.cloud_summary_to_session_row(
        {
            "session_id": "cs-local-x",
            "title": "Draft checklist",
            "status": "running",
            "compute_mode": "cheap",
        }
    )
    local_row = local_row._replace(id="01JLOCALULID00000000001", locality="local", kind="session")
    rows = render_rows([cloud_row, local_row], 0, 100, 1700000000.0)
    plains = [r.plain for r in rows]
    assert "on Radient Cloud" in plains[0]
    assert "☁" in plains[0] and "☁" not in plains[1]
    assert "01JLOCALULID00000000001" in plains[1]
    assert "on Radient Cloud" not in plains[1]
    assert "cs-holiday01" not in plains[0]
    # Both locality labels/ids start at the same `id_col` x offset.
    assert plains[0].index("on Radient Cloud") == plains[1].index("01JLOCALULID00000000001")

    # `_cloud_preview_text` lines all use `muted` (>=4.5:1 on card ground), not `dim`.
    screen = SessionPickerScreen.__new__(SessionPickerScreen)
    screen._pane_width = lambda: 80  # type: ignore[method-assign]
    screen._content_rows = lambda: 20  # type: ignore[method-assign]
    txt = screen._cloud_preview_text(cloud_row)
    plain_lines = txt.plain.split("\n")
    assert "Press Enter to open and continue this conversation" in txt.plain
    assert len(plain_lines) >= 4
    # Span coverage: every non-title line's style must be `muted` color.
    muted_hex = theme_mod.semantic_color("muted")
    dim_hex = theme_mod.semantic_color("dim")
    for span in txt.spans:
        if span.start >= len(plain_lines[0]) + 1:
            style_obj: Any = span.style
            assert style_obj is not None
            col: Any = style_obj.color
            assert col is not None and col.triplet is not None
            hex_val = f"#{col.triplet.red:02x}{col.triplet.green:02x}{col.triplet.blue:02x}".lower()
            assert hex_val == muted_hex.lower(), (hex_val, muted_hex)
            assert hex_val != dim_hex.lower()
    assert _contrast_ratio(muted_hex, "#302a20") >= 4.5


@pytest.mark.asyncio
async def test_attach_request_discovery_distinguishes_unavailability_from_login_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sid = "cs-provisioning"
    viewer = cf.CloudSessionFacade(
        sid, summary={"session_id": sid, "title": "Provisional", "status": "provisioning"}
    )
    seen: list[tuple[str, str, int]] = []

    async def record(response: httpx.Response) -> None:
        req = response.request
        seen.append((req.method, req.url.path, response.status_code))

    try:
        client = viewer._get_client()
        client.client.event_hooks["response"].append(record)
        await viewer.refresh_requests()
        assert seen == [("GET", f"{cc_mod.CLOUD_BASE_PATH}/sessions/{sid}/requests", 503)]
        assert viewer.conversation_name == "Provisional" and not viewer.cloud_requests.cards

        # Losing local authorization must still clear the viewer before dispatch.
        monkeypatch.setattr(client._auth, "_headers", AsyncMock(side_effect=LoginRequired("gone")))
        await viewer.refresh_requests()
        assert viewer.summary is None and not viewer.conversation_name
        assert len(seen) == 1
    finally:
        await viewer.dispose()


@pytest.mark.asyncio
async def test_new_cloud_fast_untitled_never_tier_label_when_detail_fetch_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.remote_compute.cloud_client import CloudComputeClient

    creates: list[dict[str, Any]] = []

    async def _create(self: Any, **kw: Any) -> dict[str, Any]:
        creates.append(kw)
        return {
            "session_id": "cs-fastnew9",
            "compute_mode": kw.get("compute_mode", "fast"),
            "status": "provisioning",
        }

    async def _get_fail(self: Any, sid: str) -> dict[str, Any]:
        raise RemoteComputeError("unavailable", code="capacity_unavailable", status=503)

    async def _hist_empty(self: Any, sid: str, **kw: Any) -> dict[str, Any]:
        return {"messages": []}

    async def _stream_idle(self: Any, sid: str, **kw: Any):
        yield CloudStreamEvent(
            event="snapshot",
            data={"type": "snapshot", "epoch": "e1", "version": 1, "messages_tail": []},
        )
        await asyncio.sleep(30)

    monkeypatch.setattr(CloudComputeClient, "create_session", _create)
    monkeypatch.setattr(CloudComputeClient, "get_session", _get_fail)
    monkeypatch.setattr(CloudComputeClient, "history", _hist_empty)
    monkeypatch.setattr(CloudComputeClient, "stream", _stream_idle)
    monkeypatch.setattr(CloudComputeClient, "aclose", lambda self: asyncio.sleep(0))

    app = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        await _submit_real(pilot, app, "/new cloud fast")
        for _ in range(40):
            await pilot.pause(0.05)
            sess = app._session
            if isinstance(sess, cf.CloudSessionFacade) and not getattr(
                app, "transition_pending", False
            ):
                break
        sess = app._session
        assert isinstance(sess, cf.CloudSessionFacade), type(sess)
        assert sess.summary is not None and sess.summary.compute_mode == "fast"
        assert "Cheaper" not in sess.conversation_name and "Faster" not in sess.conversation_name
        assert sess.conversation_name == "Untitled conversation"
        assert creates and creates[0]["compute_mode"] == "fast"


# ---------------------------------------------------------------------------
# UX U2 / U3 / U1 real-key TUI flows
# ---------------------------------------------------------------------------


def _make_app() -> Any:
    from local_operator.tui.app import OperatorApp
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    return OperatorApp(lambda: _factory(FakeSession()))


async def _boot(pilot: Any, app: Any) -> None:
    for _ in range(40):
        await pilot.pause()
        if app._session is not None:
            return


async def _type(pilot: Any, text: str) -> None:
    await pilot.press(*("space" if ch == " " else ch for ch in text))


async def _submit_real(pilot: Any, app: Any, text: str) -> None:
    from local_operator.tui.widgets.editor import Editor

    editor = app.query_one(Editor)
    editor.text = text
    await pilot.pause()
    if editor._picker.is_open():
        await pilot.press("escape")
        await pilot.pause()
    await pilot.press("enter")
    await pilot.pause()
    await pilot.pause()


def _offered_names(app: Any) -> list[str]:
    from local_operator.tui.widgets.editor import Editor

    picker = app.query_one(Editor)._picker
    return [name for name, _item in picker._matches]


def _picker_is_open(app: Any) -> bool:
    from local_operator.tui.widgets.editor import Editor

    return bool(app.query_one(Editor)._picker.is_open())


def _notices_text(app: Any) -> str:
    from local_operator.tui.widgets.transcript import NoticeBlock, TranscriptView

    out: list[str] = []
    for block in app.query_one(TranscriptView).blocks():
        if isinstance(block, NoticeBlock):
            out.append(str(getattr(block, "_text", "")))
    return "\n".join(out)


@pytest.mark.asyncio
async def test_cloud_picker_never_launches_for_a_replacement_login(monkeypatch, tmp_path):
    from local_operator.network import peers

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(peers, "known_peers", lambda: [])
    original = cf.CloudLogin(1, "a", "first", "https://a.invalid")
    other = cf.CloudLogin(1, "b", "second", original.api_url)
    switched_origin = cf.CloudLogin(1, "a", "first", "https://b.invalid")
    login = original
    monkeypatch.setattr(cf, "cloud_login", lambda: login)
    create = AsyncMock(return_value={"session_id": "unexpected"})
    monkeypatch.setattr(CloudComputeClient, "create_session", create)
    app = _make_app()
    adopt = AsyncMock()
    monkeypatch.setattr(app, "_adopt_built_viewer", adopt)
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one("Editor")
        for command, row, replacement in (
            ("/new c", "cloud cheap", other),
            ("/new c", "cloud", other),
            ("/network cloud ", "cloud fast", switched_origin),
        ):
            login = original
            editor.text = ""
            editor.focus()
            await pilot.pause()
            await _type(pilot, command)
            await pilot.pause()
            index = _offered_names(app).index(row)
            for _ in range(index):
                await pilot.press("down")
            login = replacement
            await pilot.press("enter")
            if editor.text:
                await pilot.press("enter")
            transitions = [w for w in app.workers if w.group == "session"]
            if transitions:
                await app.workers.wait_for_complete(transitions)
            await pilot.pause()
            assert not editor.text and not app._session_transition_pending
            create.assert_not_awaited()
            adopt.assert_not_awaited()
            assert not (tmp_path / "cloud-speed").exists()


@pytest.mark.asyncio
async def test_new_c_autocomplete_offers_cloud_and_enters_cloud_not_mesh_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import local_operator.network.peers as peers_mod
    from local_operator.remote_compute.cloud_client import CloudComputeClient

    monkeypatch.setattr(peers_mod, "known_peers", lambda *a, **k: [])
    creates: list[dict[str, Any]] = []

    async def _create(self: Any, **kw: Any) -> dict[str, Any]:
        creates.append(kw)
        return {
            "session_id": "cs-newc1",
            "compute_mode": kw["compute_mode"],
            "status": "provisioning",
        }

    monkeypatch.setattr(CloudComputeClient, "create_session", _create)
    monkeypatch.setattr(
        CloudComputeClient,
        "get_session",
        AsyncMock(
            return_value={
                "session_id": "cs-newc1",
                "title": "Untitled conversation",
                "status": "provisioning",
                "compute_mode": "fast",
            }
        ),
    )
    monkeypatch.setattr(CloudComputeClient, "history", AsyncMock(return_value={"messages": []}))
    monkeypatch.setattr(CloudComputeClient, "aclose", lambda self: asyncio.sleep(0))

    app = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one("Editor")
        editor.focus()
        await _type(pilot, "/new c")
        await pilot.pause()
        await pilot.pause()
        assert _picker_is_open(app), "expected /new c argument picker to be open"
        offered = _offered_names(app)
        assert "cloud" in offered, offered

        # First Enter completes to `/new cloud` (never runs mesh-invite notice);
        # second Enter runs `/new cloud` (Faster on first use).
        await pilot.press("enter")
        await pilot.pause()
        assert editor.text.startswith("/new cloud"), editor.text
        assert "No peers yet" not in _notices_text(app)
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if creates:
                break
        assert creates and creates[0]["compute_mode"] == "fast", creates

        # Also `/new ` with trailing space offers `Radient Cloud` rows.
        editor2 = app.query_one("Editor")
        editor2.text = ""
        await pilot.pause()
        await _type(pilot, "/new ")
        await pilot.pause()
        await pilot.pause()
        assert "cloud" in _offered_names(app)


@pytest.mark.asyncio
async def test_network_cloud_space_opens_subcommand_picker_and_c_runs_cheap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.remote_compute.cloud_client import CloudComputeClient

    creates: list[dict[str, Any]] = []

    async def _create(self: Any, **kw: Any) -> dict[str, Any]:
        creates.append(kw)
        return {
            "session_id": "cs-netc1",
            "compute_mode": kw.get("compute_mode", "cheap"),
            "status": "provisioning",
        }

    monkeypatch.setattr(CloudComputeClient, "create_session", _create)
    monkeypatch.setattr(
        CloudComputeClient,
        "get_session",
        AsyncMock(
            return_value={
                "session_id": "cs-netc1",
                "title": "c",
                "status": "provisioning",
                "compute_mode": "cheap",
            }
        ),
    )
    monkeypatch.setattr(CloudComputeClient, "history", AsyncMock(return_value={"messages": []}))
    monkeypatch.setattr(CloudComputeClient, "aclose", lambda self: asyncio.sleep(0))

    app = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one("Editor")
        editor.focus()
        await _type(pilot, "/network cloud ")
        await pilot.pause()
        await pilot.pause()
        assert _picker_is_open(
            app
        ), f"picker must open after '/network cloud ': {_offered_names(app)}"
        offered = set(_offered_names(app))
        expected = {f"cloud {w}" for w, _ in CLOUD_NETWORK_CHOICES}
        assert expected <= offered, (offered, expected)
        rows_plain = "\n".join(r.plain for r in editor._picker.render_rows(90))
        assert "Cheaper" in rows_plain and "Faster" in rows_plain

        # Typing `c` narrows to `cloud cheap` and one Enter runs `/network cloud cheap`.
        await _type(pilot, "c")
        await pilot.pause()
        assert _offered_names(app) == ["cloud cheap"], _offered_names(app)
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if creates:
                break
        assert creates and creates[0]["compute_mode"] == "cheap", creates


@pytest.mark.asyncio
@pytest.mark.parametrize("num_mesh", [0, 1])
async def test_network_screen_cloud_entry_keyboard_reachable_opens_cheaper_faster(
    monkeypatch: pytest.MonkeyPatch, num_mesh: int
) -> None:
    from local_operator.remote_compute.cloud_client import CloudComputeClient
    from local_operator.tui.widgets.editor import Editor
    from local_operator.tui.widgets.network_panel import (
        NetworkEntry,
        NetworkLocal,
        NetworkScreen,
    )

    creates: list[dict[str, Any]] = []

    async def _create(self: Any, **kw: Any) -> dict[str, Any]:
        creates.append(kw)
        return {
            "session_id": "cs-nps1",
            "compute_mode": kw.get("compute_mode", "fast"),
            "status": "provisioning",
        }

    monkeypatch.setattr(CloudComputeClient, "create_session", _create)
    monkeypatch.setattr(
        CloudComputeClient,
        "get_session",
        AsyncMock(
            return_value={
                "session_id": "cs-nps1",
                "title": "n",
                "status": "provisioning",
                "compute_mode": "fast",
            }
        ),
    )
    monkeypatch.setattr(CloudComputeClient, "history", AsyncMock(return_value={"messages": []}))
    monkeypatch.setattr(CloudComputeClient, "aclose", lambda self: asyncio.sleep(0))

    async def _quiet_stream(self: Any, sid: str, **kw: Any):
        await asyncio.sleep(3600)
        if False:
            yield None

    monkeypatch.setattr(CloudComputeClient, "stream", _quiet_stream)

    app = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        mesh = (
            [NetworkEntry(network_id="n_01", name="devmesh", role="owner", members=2)]
            if num_mesh
            else []
        )
        local = NetworkLocal(
            device_id="d_self", device_name="mbp", identity_present=bool(num_mesh), networks=mesh
        )
        screen = NetworkScreen(local)
        app.push_screen(screen)
        await pilot.pause()
        await pilot.pause()

        entries = screen._entries()
        assert len(entries) == num_mesh + 1
        cloud_idx = next(i for i, e in enumerate(entries) if e.kind == "cloud")
        assert cloud_idx == num_mesh

        # Navigate to cloud via real `down` key(s) then `enter`.
        for _ in range(cloud_idx):
            await pilot.press("down")
            await pilot.pause()
        assert screen.selected == cloud_idx
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()

        editor = app.query_one(Editor)
        for _ in range(20):
            await pilot.pause(0.05)
            if editor.text == "/network cloud " and _picker_is_open(app):
                break
        assert editor.text == "/network cloud ", editor.text
        assert _picker_is_open(app), (
            f"cloud picker should be open: {_offered_names(app)} "
            f"choices={[c.name for c in editor._picker._choices]} "
            f"arg_cmd={editor.argument_command!r}"
        )
        assert {f"cloud {w}" for w, _ in CLOUD_NETWORK_CHOICES} <= set(_offered_names(app))

        # Choose Faster through the real picker and run.
        await _type(pilot, "fast")
        await pilot.pause()
        assert _offered_names(app) == ["cloud fast"], _offered_names(app)
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if creates:
                break
        assert creates and creates[0]["compute_mode"] == "fast", creates


@pytest.mark.asyncio
async def test_network_cloud_login_required_and_http401_show_signin_never_busy_or_cta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.remote_compute.cloud_client import CloudComputeClient

    # Case 1: local OAuth missing -> LoginRequired inside listing.
    async def _headers_login_fail(self: Any) -> dict[str, str]:
        raise LoginRequired("no local OAuth")

    monkeypatch.setattr(CloudComputeClient, "_headers", _headers_login_fail)
    monkeypatch.setattr(CloudComputeClient, "aclose", lambda self: asyncio.sleep(0))

    app = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        await _submit_real(pilot, app, "/network cloud")
        for _ in range(40):
            await pilot.pause(0.05)
            if "Sign in with Radient" in _notices_text(app):
                break
        txt = _notices_text(app)
        assert "Sign in with Radient" in txt, txt
        assert "/login" in txt
        assert "busy right now" not in txt
        assert "Start one" not in txt
        assert "Radient Cloud (0)" not in txt

    # Case 2: server HTTP 401 envelope through real `CloudComputeClient.list_sessions`
    # and real `CloudListingCache.alist` (unit + TUI command via real cache).
    async def _headers_ok(self: Any) -> dict[str, str]:
        return {"Authorization": "Bearer bad"}

    transport = httpx.MockTransport(
        lambda req: httpx.Response(401, json={"code": "unauthorized", "message": "bad token"})
    )
    real_http = httpx.AsyncClient(transport=transport)

    def _make_client() -> CloudComputeClient:
        c = CloudComputeClient(client=real_http, base_url="https://api.radienthq.com")
        c._headers = _headers_ok.__get__(c, CloudComputeClient)  # type: ignore[method-assign]
        return c

    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: _make_client())
    orig_fetch = cf.CloudListingCache._fetch_all
    monkeypatch.setattr(CloudComputeClient, "_headers", _headers_ok)

    # Unit check: `alist` propagates auth 401, keeps `degraded=True` on 503.
    cache = cf.cloud_listing_cache()
    with pytest.raises(LoginRequired):
        await cache.alist(force=True)

    async def _fetch_503(self: Any, **kwargs: Any) -> Any:
        raise RemoteComputeError("busy", code="capacity_unavailable", status=503)

    monkeypatch.setattr(cf.CloudListingCache, "_fetch_all", _fetch_503)
    stale, degraded = await cache.alist(force=True)
    assert degraded is True and stale == []

    # Back to 401 for TUI `/network cloud` assertion.
    monkeypatch.setattr(cf.CloudListingCache, "_fetch_all", orig_fetch)
    monkeypatch.setattr(CloudComputeClient, "aclose", lambda self: asyncio.sleep(0))

    app2 = _make_app()
    async with app2.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app2)
        await _submit_real(pilot, app2, "/network cloud")
        for _ in range(40):
            await pilot.pause(0.05)
            if "Sign in with Radient" in _notices_text(app2):
                break
        txt = _notices_text(app2)
        assert "Sign in with Radient" in txt, txt
        assert "busy right now" not in txt and "Start one" not in txt
    await real_http.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_http_401", [False, True])
async def test_open_cloud_viewer_auth_failure_no_fake_opened_and_no_pump(
    monkeypatch: pytest.MonkeyPatch, use_http_401: bool
) -> None:
    from local_operator.remote_compute.cloud_client import CloudComputeClient

    pump_calls = {"stream": 0}

    async def _get_fail(self: Any, sid: str) -> dict[str, Any]:
        if use_http_401:
            raise cc_mod._cloud_failed(httpx.Response(401, json={"code": "unauthorized"}))
        raise LoginRequired("not signed in")

    async def _hist_fail(self: Any, sid: str, **kw: Any) -> dict[str, Any]:
        if use_http_401:
            raise cc_mod._cloud_failed(httpx.Response(401, json={"code": "unauthorized"}))
        raise LoginRequired("not signed in")

    async def _stream(self: Any, sid: str, **kw: Any):
        pump_calls["stream"] += 1
        if False:
            yield None

    monkeypatch.setattr(CloudComputeClient, "get_session", _get_fail)
    monkeypatch.setattr(CloudComputeClient, "history", _hist_fail)
    monkeypatch.setattr(CloudComputeClient, "stream", _stream)
    monkeypatch.setattr(CloudComputeClient, "aclose", lambda self: asyncio.sleep(0))

    # Unit check: open_cloud_facade propagates LoginRequired (both local & HTTP 401).
    with pytest.raises(LoginRequired):
        await cf.open_cloud_facade("cloud:cs-holiday01")

    before_id = id(app_session := _make_app())
    assert before_id
    async with app_session.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app_session)
        before_session = app_session._session
        await _submit_real(pilot, app_session, "/resume cloud:cs-holiday01")
        for _ in range(30):
            await pilot.pause(0.05)
            if "Sign in with Radient" in _notices_text(app_session):
                break
        txt = _notices_text(app_session)
        assert "Sign in with Radient" in txt, txt
        assert "Opened on Radient Cloud." not in txt
        assert (
            not isinstance(app_session._session, cf.CloudSessionFacade)
            or app_session._session is before_session
        )
        await pilot.pause(0.2)
        assert pump_calls["stream"] == 0, "auth-failed viewer must not start background pump"


@pytest.mark.asyncio
async def test_resume_bare_cached_cloud_id_opens_cloud_facade_not_local_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = cf.cloud_listing_cache()

    async def _list(self: Any, **kwargs: Any) -> Any:
        row = CloudSessionSummary.from_dict(
            {
                "session_id": "cs-holiday01",
                "title": "Holiday budget plan",
                "status": "running",
                "compute_mode": "cheap",
            }
        )
        return cc_mod.CloudSessionPage(sessions=[row])

    monkeypatch.setattr(CloudComputeClient, "list_sessions", _list)
    await cache.alist(force=True)

    # `find_cached` is strictly non-network.
    async def _no_net(*a: Any, **k: Any) -> Any:
        raise AssertionError("find_cached must not make network calls")

    monkeypatch.setattr(cache, "_fetch_all", _no_net)
    assert cache.find_cached("cs-holiday01") is not None
    assert cache.find_cached("cloud:cs-holiday01") is not None
    assert cache.find_cached("unknown-id") is None

    opened: list[str] = []
    fake_facade = object()

    async def _fake_open(sid: str, **kw: Any) -> Any:
        opened.append(sid)
        return fake_facade

    monkeypatch.setattr(cf, "open_cloud_facade", _fake_open)
    monkeypatch.setattr(
        "local_operator.tui.app.OperatorApp._adopt_built_viewer",
        lambda self, fac: asyncio.sleep(0),
    )
    resume_calls: list[str] = []

    app = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        app._resume_factory = lambda rid: resume_calls.append(rid)
        await _submit_real(pilot, app, "/resume cs-holiday01")
        for _ in range(30):
            await pilot.pause(0.05)
            if opened:
                break
        assert opened == ["cloud:cs-holiday01"], opened
        assert resume_calls == [], resume_calls


def test_tui_cloud_listing_summary_rows_fit_budget_and_omit_header_when_empty() -> None:
    rows = [
        {
            "session_id": "cs_fedcba0987654321",
            "title": "Vacation itinerary and beach plans for the whole family",
            "status": "capacity_unavailable",
            "compute_mode": "fast",
        },
        {
            "session_id": "cs_holiday01",
            "title": "Holiday budget plan",
            "status": "running",
            "compute_mode": "cheap",
        },
    ]
    text = tui_cloud_listing_summary(rows, width=80)
    table_lines = [ln for ln in text.splitlines() if ln.startswith("  cloud:")]
    assert len(table_lines) == 2
    assert all(len(ln) <= 76 for ln in table_lines), table_lines
    assert "Unavailable right now" in text and "Cheaper" in text and "Faster" in text
    assert "Unavailable right now" in tui_cloud_listing_summary(rows, width=80)
    empty = tui_cloud_listing_summary([], width=80)
    assert "TITLE" not in empty and "No Radient Cloud sessions yet" in empty
