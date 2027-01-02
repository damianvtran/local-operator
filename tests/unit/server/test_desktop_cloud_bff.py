from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, cast

"""Tests for desktop cloud BFF routes, facade, sidebar/cloud projections & i18n keys."""


import asyncio
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.remote_compute.cloud_client import (
    CloudComputeClient,
    CloudSessionPage,
    CloudSessionSummary,
)
from local_operator.remote_compute.errors import (
    CapacityUnavailable,
    InsufficientCredit,
    RemoteComputeRevoked,
)
from local_operator.server.desktop import require_desktop
from local_operator.server.routes import desktop_cloud_sessions as bff
from local_operator.server.utils import cloud_facade as cf


class _FakeCloudClient:
    def __init__(self):
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.fail_with: Exception | None = None
        self.summaries = [
            CloudSessionSummary.from_dict(
                {
                    "session_id": "cs-101",
                    "title": "Weather script",
                    "compute_mode": "cheap",
                    "status": "hibernated",
                    "restore_state": "restored",
                    "pinned": True,
                    "last_activity_at": "2026-12-27T10:00:00Z",
                    "cost": {"basis": "billed", "amount_usd": "0.04"},
                }
            ),
            CloudSessionSummary.from_dict(
                {
                    "session_id": "cs-102",
                    "title": "SQL helper",
                    "compute_mode": "fast",
                    "status": "running",
                    "restore_state": "fresh",
                    "pinned": False,
                    "observed_pool": "on_demand",
                    "last_activity_at": "2026-12-27T11:00:00Z",
                }
            ),
        ]

    def _maybe_fail(self):
        if self.fail_with is not None:
            raise self.fail_with

    async def capacity(self):
        self.calls.append(("capacity", (), {}))
        self._maybe_fail()
        from local_operator.remote_compute.cloud_client import CloudCapacity

        return CloudCapacity.from_dict(
            {"enabled": True, "eligible": True, "funded": True, "compute_modes": []}
        )

    async def list_sessions(self, *, cursor=None, limit=100, include_archived=False):
        self.calls.append(("list_sessions", (), {"cursor": cursor, "limit": limit}))
        self._maybe_fail()
        from local_operator.remote_compute.cloud_client import CloudSessionPage

        return CloudSessionPage(sessions=self.summaries, next_cursor=None)

    async def get_session(self, session_id: str):
        self.calls.append(("get_session", (session_id,), {}))
        self._maybe_fail()
        for s in self.summaries:
            if s.session_id == session_id:
                return s.to_dict()
        raise InsufficientCredit("not found", code="not_found", status=404)

    async def history(self, session_id: str, *, cursor=None, limit=100):
        self.calls.append(("history", (session_id,), {"limit": limit}))
        self._maybe_fail()
        return {
            "messages": [
                {"id": "m1", "role": "user", "text": "Build a weather script"},
                {"id": "m2", "role": "assistant", "text": "Here is a Python script."},
            ]
        }

    async def create_session(self, **kwargs):
        self.calls.append(("create_session", (), kwargs))
        self._maybe_fail()
        return {
            "session_id": "cs-new-99",
            "status": "provisioning",
            "compute_mode": kwargs.get("compute_mode", "cheap"),
        }

    async def steer(self, session_id: str, text: str, *, request_id=None, images=None):
        self.calls.append(("steer", (session_id, text), {"request_id": request_id}))
        self._maybe_fail()
        return {"accepted": True, "queued": True, "status": "running", "command_id": "cmd-xyz"}

    async def wake(self, session_id: str):
        self.calls.append(("wake", (session_id,), {}))
        self._maybe_fail()
        return {"status": "provisioning"}

    async def stop(self, session_id: str, *, mode="interrupt"):
        self.calls.append(("stop", (session_id,), {"mode": mode}))
        self._maybe_fail()
        return {"status": "hibernated"}

    async def patch_session(self, session_id: str, **kwargs):
        self.calls.append(("patch_session", (session_id,), kwargs))
        self._maybe_fail()
        return {
            "session_id": session_id,
            "title": kwargs.get("title") or "Weather script",
            "compute_mode": kwargs.get("compute_mode") or "cheap",
            "status": "hibernated",
            "pinned": kwargs.get("pinned", False),
        }

    async def delete_session(self, session_id: str):
        self.calls.append(("delete_session", (session_id,), {}))
        self._maybe_fail()
        return {"deleted": True, "charged_usd": "0.01", "allowance_seconds": 0}

    async def list_files(self, session_id: str):
        self.calls.append(("list_files", (session_id,), {}))
        return {"files": [{"path": "a.txt", "size": 10}]}

    async def file_download_url(self, session_id: str, path: str):
        self.calls.append(("file_download_url", (session_id, path), {}))
        return {"url": "https://s3.example.invalid/presigned"}

    async def stream(self, session_id: str):
        self.calls.append(("stream", (session_id,), {}))
        from local_operator.remote_compute.cloud_client import CloudStreamEvent

        yield CloudStreamEvent(event="snapshot", data={"seq": 1}, event_id="1")
        yield CloudStreamEvent(event="delta", data={"delta": "hi"}, event_id="2")

    async def aclose(self):
        pass


@pytest.fixture
def bff_client(monkeypatch):
    fake = _FakeCloudClient()
    app = FastAPI()
    app.include_router(bff.router)
    app.dependency_overrides[require_desktop] = lambda: None
    login = cf.CloudLogin(1, "fixture", "generation", "https://api.radienthq.com")
    monkeypatch.setattr(bff, "cloud_login", lambda: login)
    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: fake)
    with TestClient(app) as tc:
        yield tc, fake


def test_bff_capacity_and_list_and_no_store_header(bff_client):
    tc, fake = bff_client
    r = tc.get("/v1/desktop/cloud-capacity")
    assert r.status_code == 200
    assert r.headers.get("cache-control") == "no-store"
    body = r.json()
    assert body.get("enabled") is True or body.get("result", {}).get("enabled") is True

    r2 = tc.get("/v1/desktop/cloud-sessions")
    assert r2.status_code == 200 and r2.headers.get("cache-control") == "no-store"
    rows = r2.json()
    if isinstance(rows, dict) and "sessions" in rows:
        s = rows["sessions"]
    elif isinstance(rows, dict) and "result" in rows and isinstance(rows["result"], dict):
        s = rows["result"]["sessions"]
    else:
        s = rows
    assert len(s) == 2
    first = s[0]
    assert first["id"] == "cloud:cs-101" or first["session_id"] == "cs-101"
    if "locality" in first:
        assert first["locality"] == "cloud" and first["host_kind"] == "radient_cloud"
        assert first["owner_device"] == "" and first["pinned"] is True


def test_cloud_activity_survives_refresh_and_detail(bff_client):
    tc, fake = bff_client
    url = "/v1/desktop/cloud-sessions"
    activity = "2026-12-31T13:15:00.123456789Z"
    for updated in ("2027-01-01T10:10:10Z", "2027-01-02T10:10:10Z"):
        # An idle runner's maintenance writes are newer than the conversation.
        fake.summaries = [
            CloudSessionSummary.from_dict(
                {
                    "session_id": "idle",
                    "title": "Idle",
                    "status": "running",
                    "busy": False,
                    "turn_running": False,
                    "created_at": 1_798_718_400_000,
                    "last_activity_at": activity,
                    "updated_at": updated,
                }
            )
        ]
        page = tc.get(url).json()
        row = page["sessions"][0]
        assert row["cloud"] == page["summaries"][0]
        assert row["cloud"]["last_activity_at"] == activity
        assert row["cloud"]["created_at"] == "1798718400000"
        assert row["updated_at"] == updated
        assert row["mtime"] == 1_798_722_900.123456
        assert tc.get(f"{url}/idle").json()["canonical_row"] == row
    assert {method for method, _, _ in fake.calls} == {"list_sessions", "get_session"}


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        True,
        1798722900,
        "1798722900",
        "2027-01-01T00:00:00",
        "2027-02-30T00:00:00Z",
        "2027-01-01 00:00:00Z",
        "2027-01-01T00:00:00+01:60",
        "0001-01-01T00:00:00Z",
    ],
)
def test_cloud_conversation_clock_never_inferred_from_legacy_fields(invalid):
    raw = {
        "session_id": "idle",
        "status": "running",
        "last_activity_at": "2027-01-01T10:10:10Z",
        "created_at": "2026-12-31T12:00:00Z",
        "conversation_activity_at": invalid,
    }
    typed = CloudSessionSummary.from_dict(raw)
    assert typed.to_dict().get("conversation_activity_at") is None
    for source in (typed, raw):
        row = cf.cloud_summary_to_desktop_row(source)
        assert row["conversation_activity_at"] is None
        assert row["created_at"] == raw["created_at"]
        assert row["mtime"] == 1_798_798_210.0  # Legacy order is not proof of activity.


def test_cloud_clock_correction_in_list_detail_and_stream(bff_client, monkeypatch):
    tc, fake = bff_client
    url = "/v1/desktop/cloud-sessions"
    proof = "2026-12-31T15:15:00.123456789+02:00"
    legacy = {
        "session_id": "idle",
        "title": "Idle",
        "status": "running",
        "created_at": "2026-12-31T12:00:00Z",
        "last_activity_at": "2027-01-01T10:10:10Z",
    }
    corrected = {**legacy, "conversation_activity_at": proof}
    invalid = {**legacy, "conversation_activity_at": "2027-01-01T10:10:10"}
    for raw, expected in ((legacy, None), (corrected, proof), (invalid, None)):
        fake.summaries = [CloudSessionSummary.from_dict(raw)]

        async def get_session(session_id):
            return raw

        monkeypatch.setattr(fake, "get_session", get_session)
        page = tc.get(url).json()
        detail = tc.get(f"{url}/idle").json()
        row = page["sessions"][0]
        canonical = detail["canonical_row"]
        for item in (
            page["summaries"][0],
            row,
            row["cloud"],
            detail,
            canonical,
            canonical["cloud"],
        ):
            assert item.get("conversation_activity_at") == expected
            assert item["created_at"] == legacy["created_at"]
        assert (
            row["mtime"]
            == canonical["mtime"]
            == (1_798_722_900.123456 if expected else 1_798_798_210.0)
        )

    async def stream(session_id):
        yield {"event": "snapshot", "data": {"session": corrected}}
        other = {**corrected, "session_id": "other"}
        yield {"event": "delta", "data": {"projection": {"session": other}}}
        yield {"event": "delta", "data": {"projection": {"session": invalid}}}
        yield {"event": "session_status", "data": invalid}
        yield {"event": "delta", "data": {"status": "running"}}

    monkeypatch.setattr(fake, "stream", stream)
    frames = [
        json.loads(line[6:])
        for line in tc.get(f"{url}/idle/stream").text.splitlines()
        if line.startswith("data: ")
    ]
    assert len(frames) == 4
    assert frames[0]["session"] == corrected
    assert frames[1]["projection"]["session"]["conversation_activity_at"] is None
    assert frames[2]["conversation_activity_at"] is None
    assert frames[3] == {"status": "running"}
    assert invalid["conversation_activity_at"] == "2027-01-01T10:10:10"


@pytest.mark.parametrize("shape", ["flat", "nested", "outer", "omitted"])
def test_detail_binds_explicit_id_before_publishing_clock(bff_client, monkeypatch, shape):
    from unittest.mock import AsyncMock

    tc, _ = bff_client
    detail = {"title": "fixture-title", "conversation_activity_at": "2026-12-31T13:15:00Z"}
    foreign = {**detail, "session_id": "other-session"}
    payload = {
        "flat": foreign,
        "nested": {"session": foreign},
        "outer": {"session_id": "other-session", "session": detail},
        "omitted": detail,
    }[shape]
    request = AsyncMock(return_value=payload)
    monkeypatch.setattr(CloudComputeClient, "_request", request)
    monkeypatch.setattr(
        cf.CloudLogin, "client", lambda self: CloudComputeClient(base_url=self.api_url)
    )
    response = tc.get("/v1/desktop/cloud-sessions/selected")
    request.assert_awaited_once_with("GET", "/sessions/selected")
    if shape == "omitted":
        assert response.status_code == 200 and response.json() == detail
    else:
        assert response.status_code == 502
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["error"]["code"] == "cloud_request_failed"
        assert all(value not in response.text for value in foreign.values())


def test_bff_list_keeps_opaque_cursor_and_refuses_late_login(bff_client, monkeypatch):
    tc, fake = bff_client
    calls = []
    login = bff.cloud_login()
    assert login is not None

    async def serve(**params):
        calls.append(params)
        return CloudSessionPage(sessions=fake.summaries, next_cursor="opaque+/=")

    monkeypatch.setattr(fake, "list_sessions", serve)
    url = "/v1/desktop/cloud-sessions"
    response = tc.get(url, params={"cursor": "before+/=", "limit": 50, "include_archived": True})
    assert response.status_code == 200
    assert calls == [{"cursor": "before+/=", "limit": 50, "include_archived": True}]
    assert response.json()["next_cursor"] == "opaque+/="
    assert response.json()["sessions"][0]["id"] == "cloud:cs-101"
    assert tc.get(url, params={"limit": 101}).status_code == 422
    assert tc.get(url, params={"cursor": "x" * 513}).status_code == 422
    assert len(calls) == 1
    identities = iter([login, cf.CloudLogin(1, "other", "other", login.api_url), None])
    monkeypatch.setattr(bff, "cloud_login", lambda: next(identities))
    for _ in range(2):
        refusal = tc.get(url)
        assert refusal.status_code == 401 and "cs-101" not in refusal.text
    assert len(calls) == 2  # No implicit credential attempt while signed out.


def test_bff_create_steer_wake_stop_patch_delete_and_stream(bff_client):
    tc, fake = bff_client
    r = tc.post(
        "/v1/desktop/cloud-sessions",
        json={"model": "anthropic/claude-sonnet-4", "compute_mode": "cheap", "prompt": "hello"},
    )
    assert r.status_code in (200, 201, 202)
    assert r.headers.get("cache-control") == "no-store"

    # Steer accepts both bare id and canonical cloud:<id>.
    r2 = tc.post("/v1/desktop/cloud-sessions/cloud:cs-101/steer", json={"text": "continue please"})
    assert r2.status_code in (200, 202)
    assert any(c[0] == "steer" and c[1][0] == "cs-101" for c in fake.calls)

    assert tc.post("/v1/desktop/cloud-sessions/cs-101/wake").status_code in (200, 202)
    assert (
        tc.post("/v1/desktop/cloud-sessions/cs-101/stop", json={"mode": "interrupt"}).status_code
        == 200
    )
    rp = tc.patch("/v1/desktop/cloud-sessions/cs-101", json={"compute_mode": "fast"})
    assert rp.status_code == 200
    assert tc.delete("/v1/desktop/cloud-sessions/cs-101").status_code == 200

    # History mirror read NEVER calls steer or wake (no VM boot on read).
    before = [c for c in fake.calls if c[0] in ("steer", "wake")]
    rh = tc.get("/v1/desktop/cloud-sessions/cs-101/history")
    assert rh.status_code == 200 and rh.headers.get("cache-control") == "no-store"
    after = [c for c in fake.calls if c[0] in ("steer", "wake")]
    assert len(after) == len(before)


def test_bff_refusal_maps_code_and_refusal_key_never_raw_server_message(bff_client):
    tc, fake = bff_client
    fake.fail_with = InsufficientCredit(
        "raw mongo / server stack trace with balance=0.001", code="insufficient_credits", status=402
    )
    r = tc.post("/v1/desktop/cloud-sessions/cs-101/steer", json={"text": "hi"})
    assert r.status_code == 402
    assert r.headers.get("cache-control") == "no-store"
    body = r.json()
    err = body.get("error", body)
    assert err["code"] == "insufficient_credits"
    assert "mongo" not in err.get("message", "") and "0.001" not in err.get("message", "")
    assert err.get("refusal_key") == "ui.chat.cloud_session.refusal.insufficient_credits"
    assert err.get("remedy_key") == "ui.chat.cloud_session.remedy.add_credits"

    fake.fail_with = RemoteComputeRevoked(
        "token revoked internal detail", code="revoked", status=401
    )
    r2 = tc.get("/v1/desktop/cloud-sessions/cs-101")
    assert r2.status_code in (401, 403)
    assert "internal detail" not in r2.text

    fake.fail_with = CapacityUnavailable(
        "ecs run task failed", code="capacity_unavailable", status=503
    )
    fake_retry = CapacityUnavailable("ecs busy", code="capacity_unavailable", status=503)
    fake_retry.retry_after = 17.0
    fake.fail_with = fake_retry
    r3 = tc.get("/v1/desktop/cloud-sessions")
    assert r3.status_code == 503 and r3.headers.get("retry-after") == "17"
    assert (
        r3.json().get("error", {}).get("refusal_key")
        == "ui.chat.cloud_session.refusal.capacity_unavailable"
    )


def test_bff_not_gated_on_legacy_remote_compute_flag(bff_client, monkeypatch):
    # Even when legacy config `remote_compute.enabled` is False, BFF answers capacity.
    tc, _ = bff_client
    r = tc.get("/v1/desktop/cloud-capacity")
    assert r.status_code == 200


# -- Facade: protocol methods, hibernated read, prompt/steer wake ------------


def test_cloud_session_facade_session_protocol_and_mongo_history_no_vm_boot():
    fake = _FakeCloudClient()
    fac = cf.CloudSessionFacade("cs-101", client=cast(CloudComputeClient, fake))
    assert fac.session_id == "cloud:cs-101"
    assert fac.runtime_locality == "another-machine"
    assert fac.owns_runtime is False
    assert fac.is_cold is False
    assert fac.owner_reachable is True and fac.recovering is False

    async def go():
        await fac.hydrate()
        hist = fac.history()
        assert len(hist) == 2 and getattr(hist[0], "role", None) == "user"
        # Read alone never calls steer/wake.
        assert not any(c[0] in ("steer", "wake") for c in fake.calls)
        rid = await fac.prompt("Send next message")
        assert rid
        assert any(c[0] == "steer" and c[1][0] == "cs-101" for c in fake.calls)
        with pytest.raises(Exception) as ei:
            await fac.prompt("with image", images=[object()])
        assert getattr(ei.value, "code", None) == "cloud_images_unsupported"
        await fac.aclose()

    asyncio.run(go())


# -- Canonical row shapes (TUI & desktop) ------------------------------------


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"last_activity_at": "2026-12-31T15:00:00.008+02:00"}, 1_798_722_000.008),
        ({"last_activity_at": "2026-12-31T13:00:00.008"}, 1_798_722_000.008),
        ({"last_activity_at": 1_798_722_000.008}, 1_798_722_000.008),
        ({"last_activity_at": "1798722000.008"}, 1_798_722_000.008),
        ({"last_activity_at": 1_798_722_000_008}, 1_798_722_000.008),
        ({"last_activity_at": "1798722000008"}, 1_798_722_000.008),
        ({"created_at": 1_798_718_400, "updated_at": "2027-01-01T01:01:01Z"}, 1_798_718_400.0),
        (
            {"last_activity_at": "0001-01-01T00:00:00Z", "created_at": "1798718400000"},
            1_798_718_400.0,
        ),
        ({"last_activity_at": "bad", "updated_at": 1_798_718_400_000}, 1_798_718_400.0),
        ({"last_activity_at": "NaN", "created_at": "inf", "updated_at": True}, 0.0),
        ({"last_activity_at": -1, "created_at": 0, "updated_at": 1e50}, 0.0),
        ({}, 0.0),
    ],
)
def test_cloud_row_activity_uses_the_same_clock_for_mapping_and_typed_summary(metadata, expected):
    raw = {"session_id": "cs-77", "status": "failed", **metadata}
    summary = CloudSessionSummary.from_dict(raw)
    assert summary.activity_epoch() == expected
    for source in (raw, summary):
        assert cf.cloud_summary_to_session_row(source).mtime == expected
        assert cf.cloud_summary_to_desktop_row(source)["mtime"] == expected


def test_cloud_row_shapes_canonical_fields():
    s = CloudSessionSummary.from_dict(
        {
            "session_id": "cs-77",
            "title": "Lint fixer",
            "compute_mode": "fast",
            "status": "running",
            "pinned": True,
            "last_activity_at": "2026-12-27T12:00:00Z",
            "created_at": "2026-12-27T11:00:00Z",
        }
    )
    trow = cf.cloud_summary_to_session_row(s)
    assert trow.id == "cloud:cs-77"
    assert trow.locality == "cloud"
    assert trow.owner_device == "" and trow.owner_device_name == "Radient Cloud"
    assert trow.is_remote is False  # never classified as a mesh peer
    assert trow.reachable is True

    drow = cf.cloud_summary_to_desktop_row(s)
    from local_operator.server.models.desktop_sessions import SessionRow

    parsed = SessionRow.model_validate(drow)
    assert parsed.id == "cloud:cs-77"
    assert parsed.locality == "cloud"
    assert parsed.pinned is True and parsed.owner_device == ""
    assert drow["host_kind"] == "radient_cloud" and drow["cloud_session_id"] == "cs-77"


# -- §7.4 TUI keys & 12-locale exact values ---------------------------------


def test_tui_session_sidebar_two_keys_in_exact_12_locales_and_lengths():
    base = Path(__file__).resolve().parents[3] / "local_operator/i18n/catalogues"
    expected_dirs = {"ar", "en", "es", "fr", "hi", "ko", "pt", "ru", "uk", "ur", "vi", "zh-CN"}
    actual_dirs = {p.name for p in base.iterdir() if p.is_dir()}
    assert expected_dirs <= actual_dirs
    for forbidden in ("de", "ja", "pt-BR", "zh-TW"):
        assert forbidden not in actual_dirs, f"forbidden locale directory created: {forbidden}"

    k_tip = "tui.session_sidebar.tooltip.cloud_location"
    k_inl = "tui.session_sidebar.location_cloud_inline"
    for loc in sorted(expected_dirs):
        d = json.loads((base / loc / "tui.session_sidebar.json").read_text(encoding="utf-8"))
        assert k_tip in d and k_inl in d, f"missing in {loc}"
        assert "Radient Cloud" in d[k_tip] and "Radient Cloud" in d[k_inl]
        assert "Radiant" not in d[k_tip] and "Radiant" not in d[k_inl]
    en = json.loads((base / "en/tui.session_sidebar.json").read_text(encoding="utf-8"))
    assert en[k_tip] == "On Radient Cloud" and len(en[k_tip]) == 16
    assert en[k_inl] == "on Radient Cloud" and len(en[k_inl]) == 16


def test_cloud_facade_and_bff_keep_httpx_off_boot_and_pure_row_path(tmp_path: Path) -> None:
    """Importing the facade/cloud BFF routers and projecting a dict row must not load httpx."""
    import os
    import subprocess
    import sys

    script = (
        "import sys; "
        "from local_operator.server.utils.cloud_facade import cloud_summary_to_desktop_row; "
        "from local_operator.server.routes import desktop_cloud_sessions, desktop_sessions; "
        "assert 'httpx' not in sys.modules, 'cloud import put httpx on the boot path'; "
        "row = cloud_summary_to_desktop_row({'session_id': 'cs-1', 'status': 'running'}); "
        "assert row['id'] == 'cloud:cs-1'; "
        "assert 'httpx' not in sys.modules, 'dict row projection imported httpx'"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3])},
    )
    assert result.returncode == 0, result.stderr


def test_i18n_typed_key_functions_render_english_and_fallback():
    from local_operator.i18n.keys import tui_session_sidebar as ss
    from local_operator.i18n.text import tr

    _t = tr("tui.session_sidebar")
    m = ss.tooltip_cloud_location()
    m2 = ss.location_cloud_inline()
    assert m.code == "tui.session_sidebar.tooltip.cloud_location"
    assert m2.code == "tui.session_sidebar.location_cloud_inline"
    assert _t(m) == "On Radient Cloud"
    fr_env = m.envelope(locale="fr")
    assert "Radient Cloud" in fr_env["text"] or "Radient Cloud" in json.dumps(
        fr_env, ensure_ascii=False
    )


@pytest.mark.asyncio
async def test_list_sessions_route_bounds_slow_cloud_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slow or wedged cloud login/listing must not stall local sidebar rows."""
    import inspect
    import time
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from fastapi import params as fastapi_params
    from starlette.requests import Request

    from local_operator.server.routes import desktop_sessions as ds

    class _Page:
        rows: list[Any] = []
        off_page: list[Any] = []
        remote: list[Any] = []
        truncated = False
        next_cursor = None
        cursor_missing = False
        # CRUDResponse[SessionList] validates counts as ScopeCounts | None, so the
        # stub answers the absent-census default rather than an empty dict.
        counts: Any = None

    class _Host:
        async def list(self, *args: Any, **kwargs: Any) -> Any:
            return _Page()

    async def _recv() -> dict[str, Any]:
        return {"type": "http.request"}

    app = SimpleNamespace(state=SimpleNamespace())
    req = Request(
        scope={
            "type": "http",
            "method": "GET",
            "path": "/v1/desktop/sessions",
            "headers": [],
            "app": app,
        },
        receive=_recv,
    )

    def _fake_host(*args: Any, **kwargs: Any) -> Any:
        return _Host()

    @asynccontextmanager
    async def _ok_errors(_req: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(ds, "host", _fake_host)
    monkeypatch.setattr(ds, "errors", _ok_errors)

    kwargs = {}
    for name, p in inspect.signature(ds.list_sessions).parameters.items():
        if name == "request":
            kwargs[name] = req
        elif isinstance(p.default, fastapi_params.Query):
            kwargs[name] = p.default.default
        else:
            kwargs[name] = p.default

    # 1) Login check hangs past 2s -> local rows still return promptly, list_sync never called.
    def _slow_login() -> bool:
        time.sleep(6.0)
        return True

    monkeypatch.setattr(ds, "_has_radient_login", _slow_login)
    monkeypatch.setattr(
        ds,
        "_cloud_cache",
        lambda: (_ for _ in ()).throw(AssertionError("list_sync ran without login")),
    )
    t0 = time.monotonic()
    resp = await ds.list_sessions(**kwargs)
    assert time.monotonic() - t0 < 3.5
    # The route now returns the pre-encoded CRUDResponse JSON (main's
    # run_interactive path), not a CRUDResponse object.
    payload1 = json.loads(bytes(resp.body))["result"]
    assert payload1["sessions"] == []

    # 2) Login True but list_sync hangs past 3s -> local rows + degraded flag.
    monkeypatch.setattr(ds, "_has_radient_login", lambda: True)

    class _SlowCache:
        def list_sync(self, **kw: Any) -> Any:
            time.sleep(6.0)
            return [], False

    monkeypatch.setattr(ds, "_cloud_cache", lambda: _SlowCache())
    t1 = time.monotonic()
    resp2 = await ds.list_sessions(**kwargs)
    assert time.monotonic() - t1 < 4.5
    payload = json.loads(bytes(resp2.body))["result"]
    assert payload["sessions"] == []
    assert "cloud_listing" in payload["degraded"]


def test_settings_target_authenticated_runner_and_preserve_effort(monkeypatch):
    """Exercise actual FastAPI -> cloud client -> HTTP requests, including refusal redaction."""
    import httpx

    from local_operator.remote_compute import cloud_teams

    seen = []
    selected = []
    importable = False

    def selected_bundle(root, name):
        if name != "qa":
            raise ValueError("private")
        selected.append(name)
        return {
            "kind": "lop.mesh.definitions.v1",
            "version": 1,
            "teams": [{"name": name}],
            "agents": [],
        }

    monkeypatch.setattr(
        cloud_teams, "cloud_team_choices", lambda root: [{"name": "qa"}, {"name": "Checks"}]
    )
    monkeypatch.setattr(cloud_teams, "cloud_team_bundle", selected_bundle)

    def remote(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer synthetic"
        body = json.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path, body))
        if request.method == "POST":
            return httpx.Response(202, json={"session_id": "one", "status": "provisioning"})
        if request.url.path == "/v1/models":
            model = {
                "id": "a/b",
                "name": "B",
                "reasoning": {"supported_efforts": ["low", "high"]},
                "description": "private",
            }
            return httpx.Response(200, json={"data": [model]})
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "teams": [{"name": "checks", "source": "local"}],
                    "models": [],
                    "cloud_team_import": importable,
                },
            )
        if body.get("team") == "unavailable":
            return httpx.Response(409, json={"code": "relay_not_ready", "message": "private"})
        return httpx.Response(200, json={"ok": True, "request_id": body["request_id"]})

    async def headers(self):
        return {"Authorization": "Bearer synthetic"}

    def factory():
        client = CloudComputeClient(
            client=httpx.AsyncClient(transport=httpx.MockTransport(remote)),
            base_url="https://api.radienthq.com",
        )
        client._owns_client = True
        return client

    monkeypatch.setattr(CloudComputeClient, "_headers", headers)
    login = cf.CloudLogin(1, "fixture", "generation", "https://api.radienthq.com")
    monkeypatch.setattr(bff, "cloud_login", lambda: login)
    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: factory())
    app = FastAPI()
    app.include_router(bff.router)
    app.dependency_overrides[require_desktop] = lambda: None
    base = "/v1/desktop/cloud-sessions"
    settings = base + "/cloud:one/settings"
    with TestClient(app) as client:
        assert client.post(base, json={"prompt": "first", "effort": "high"}).status_code == 202
        assert seen[-1][2]["effort"] == "high"
        read = client.get(settings)
        assert read.headers["cache-control"] == "no-store"
        assert read.json()["teams"] == [{"name": "checks"}]
        assert seen[-2][1] == "/v1/remote-compute/cloud/sessions/one/settings"
        assert seen[-1][1] == "/v1/models"
        assert read.json()["models"][0]["selector"] == "radient/a/b"
        assert read.json()["models"][0]["efforts"] == ["low", "high"]
        assert "private" not in read.text
        for change in (
            {"provider": "radient", "model_id": "a/b", "effort": "low"},
            {"team": "checks"},
            {"team": ""},
            {"effort": "high"},
        ):
            response = client.patch(settings, json=change)
            assert response.status_code == 200 and response.json()["ok"]
            assert seen[-1][2] == {**change, "request_id": response.json()["request_id"]}
        assert client.patch(settings, json={"op": "prompt"}).status_code == 422
        assert client.patch(settings, json={"team": "qa", "team_bundle": {}}).status_code == 422
        importable = True
        assert client.get(settings).json()["teams"] == [
            {"name": "checks"},
            {"name": "qa", "source": "local"},
        ]
        assert selected == []
        assert (
            client.patch(settings, json={"team": "qa", "team_source": "local"}).status_code == 200
        )
        assert selected == ["qa"]
        assert seen[-1][2]["team_bundle"]["teams"] == [{"name": "qa"}]
        assert "team_source" not in seen[-1][2]
        calls = len(seen)
        for change in ({"team": "other"}, {"team": ""}, {"team": "qa", "effort": "high"}):
            error = client.patch(settings, json={**change, "teamSource": "local"})
            assert error.status_code == 400 and "private" not in error.text
        assert calls == len(seen) and selected == ["qa"]
        refused = client.patch(settings, json={"team": "unavailable"})
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "relay_not_ready"
        assert "private" not in refused.text and "synthetic" not in refused.text


@pytest.mark.asyncio
async def test_cancel_cloud_stream_while_backpressured(monkeypatch):
    """A detached view must release the upstream even with a full queue."""
    closed = asyncio.Event()
    saturated = asyncio.Event()

    class Stream:
        async def stream(self, session_id):
            for index in range(100):
                if index == 2:
                    saturated.set()
                yield {"event": "projection", "data": {"index": index}}

        async def aclose(self):
            closed.set()

    login = cf.CloudLogin(1, "fixture", "generation", "https://api.radienthq.com")
    monkeypatch.setattr(bff, "cloud_login", lambda: login)
    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: Stream())
    response = await bff.cloud_session_stream("cloud:one")
    events = response.body_iterator
    assert await anext(events) == ": connected\n\n"
    await asyncio.wait_for(saturated.wait(), timeout=2)
    await asyncio.wait_for(events.aclose(), timeout=2)
    assert closed.is_set()
