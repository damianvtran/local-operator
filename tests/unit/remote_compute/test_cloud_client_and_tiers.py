"""Unit tests for `CloudComputeClient` and `cloud_tiers` mapping / refusal copy."""

from __future__ import annotations

import asyncio
import json
import uuid

import httpx
import pytest

from local_operator.remote_compute.cloud_client import (
    CloudCapacity,
    CloudComputeClient,
    CloudSessionSummary,
)
from local_operator.remote_compute.cloud_tiers import (
    CLOUD_COPY_EN,
    canonical_pool,
    cloud_refusal_key_for,
    cloud_refusal_mapping,
    is_valid_compute_mode,
    tier_label,
)
from local_operator.remote_compute.errors import (
    BillingExhaustedRunning,
    BillingInactive,
    CapacityUnavailable,
    InsufficientCredit,
    InvalidRequest,
    PreviewNotEnabled,
    RemoteComputeRevoked,
)
from local_operator.tunnels.errors import LoginRequired


def _client(handler, *, token: str = "oauth-bearer-secret") -> CloudComputeClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)

    async def fake_token() -> str:
        return token

    c = CloudComputeClient(client=http_client, base_url="https://api.radienthq.com")

    # Monkeypatch token header method on instance to avoid reading host auth store.
    async def headers():
        return {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    c._headers = headers  # type: ignore[method-assign]
    return c


# -- Error code mapping (never raw body, never bearer) ----------------------


@pytest.mark.parametrize(
    "status,code,expected_cls",
    [
        (402, "insufficient_credits", InsufficientCredit),
        (402, "billing_inactive", BillingInactive),
        (402, "billing_exhausted_running", BillingExhaustedRunning),
        (403, "preview_not_enabled", PreviewNotEnabled),
        (403, "revoked", RemoteComputeRevoked),
        (401, "revoked", RemoteComputeRevoked),
        (400, "invalid_compute_mode", InvalidRequest),
        (400, "invalid_size", InvalidRequest),
        (400, "cloud_images_unsupported", InvalidRequest),
        (503, "capacity_unavailable", CapacityUnavailable),
        (503, "admission_unavailable", CapacityUnavailable),
    ],
)
def test_error_mapping_by_code_never_leaks_body_or_bearer(status, code, expected_cls):
    secret_body = f"database stack trace leaking {code} internal Mongo URI"
    bearer = "oauth-bearer-secret-xyz"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.startswith("/v1/remote-compute/cloud")
        return httpx.Response(
            status,
            json={"code": code, "message": secret_body, "error": secret_body},
            headers={"Retry-After": "12"} if status == 503 else {},
        )

    c = _client(handler, token=bearer)

    async def go():
        with pytest.raises(Exception) as ei:
            await c.get_session("cs-abc")
        exc = ei.value
        assert isinstance(exc, expected_cls), f"got {type(exc)!r}: {exc}"
        assert not isinstance(exc, LoginRequired)
        assert secret_body not in str(exc)
        assert bearer not in str(exc)
        assert bearer not in repr(exc)
        assert exc.__cause__ is None
        if status == 503:
            assert getattr(exc, "retry_after", None) == 12.0
        return type(exc)

    cls = asyncio.run(go())
    if code == "revoked":
        assert issubclass(cls, RemoteComputeRevoked)
        assert not issubclass(cls, LoginRequired)


def test_unauthenticated_401_without_code_is_login_required():
    c = _client(lambda req: httpx.Response(401, json={"msg": "no"}))

    async def go():
        with pytest.raises(LoginRequired):
            await c.get_session("cs-abc")

    asyncio.run(go())


# -- Create / steer idempotency, request_id, pre-request guards -------------


def test_create_session_sends_idempotency_key_and_client_request_id():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["idem"] = request.headers.get("Idempotency-Key")
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(
            202,
            json={
                "msg": "ok",
                "result": {
                    "session_id": "cs-new-1",
                    "status": "provisioning",
                    "compute_mode": "cheap",
                    "pool": "spot",
                    "stream_url": "/v1/remote-compute/cloud/sessions/cs-new-1/stream",
                },
            },
        )

    c = _client(handler)
    res = asyncio.run(
        c.create_session(
            model="anthropic/claude-sonnet-4",
            compute_mode="cheap",
            prompt="Build a weather script",
            client_request_id="11111111-1111-4111-8111-111111111111",
            idempotency_key="22222222-2222-4222-8222-222222222222",
        )
    )
    assert res["session_id"] == "cs-new-1"
    assert seen["method"] == "POST" and seen["path"] == "/v1/remote-compute/cloud/sessions"
    assert seen["idem"] == "22222222-2222-4222-8222-222222222222"
    assert seen["body"]["client_request_id"] == "11111111-1111-4111-8111-111111111111"
    assert seen["body"]["compute_mode"] == "cheap"


def test_create_and_steer_reject_images_and_bad_mode_locally_without_http():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"result": {}})

    c = _client(handler)

    async def go():
        with pytest.raises(InvalidRequest) as e1:
            await c.create_session(model="m", compute_mode="turbo")
        assert e1.value.code == "invalid_compute_mode"

        with pytest.raises(InvalidRequest) as e2:
            await c.create_session(model="m", compute_mode="fast", images=[{"url": "x"}])
        assert e2.value.code == "cloud_images_unsupported"

        with pytest.raises(InvalidRequest) as e3:
            await c.steer("cs-1", "hello", images=[{"url": "x"}])
        assert e3.value.code == "cloud_images_unsupported"

        with pytest.raises(InvalidRequest) as e4:
            await c.steer("cs-1", "hello", request_id="not-a-uuid")
        assert e4.value.code == "invalid_request"

        with pytest.raises(InvalidRequest):
            await c.steer("cs-1", "x" * (32 * 1024 + 1))

    asyncio.run(go())
    assert calls == [], "validation failures must happen before any HTTP request!"


def test_steer_generates_uuid_request_id_and_route_paths():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen[request.url.path] = json.loads(request.content.decode() or "{}")
        return httpx.Response(
            202,
            json={
                "result": {
                    "accepted": True,
                    "queued": True,
                    "status": "running",
                    "command_id": "c-1",
                }
            },
        )

    c = _client(handler)

    async def go():
        await c.steer("cs-1", "keep going")
        await c.wake("cs-1")
        await c.stop("cs-1", mode="interrupt")
        await c.patch_session("cs-1", compute_mode="fast")
        await c.delete_session("cs-1")

    asyncio.run(go())
    assert "/v1/remote-compute/cloud/sessions/cs-1/steer" in seen
    uuid.UUID(seen["/v1/remote-compute/cloud/sessions/cs-1/steer"]["request_id"])
    assert seen["/v1/remote-compute/cloud/sessions/cs-1/wake"] == {}
    assert "/v1/remote-compute/cloud/sessions/cs-1/stop" in seen


def test_cloud_models_enum_and_capacity_roundtrip():
    s = CloudSessionSummary.from_dict(
        {
            "session_id": "cs-1",
            "title": "Demo",
            "compute_mode": "cheap",
            "status": "hibernated",
            "restore_state": "restored",
            "pinned": True,
            "last_activity_at": "2026-12-27T12:00:00Z",
            "cost": {"basis": "billed", "amount_usd": "0.04", "pool": "spot"},
        }
    )
    assert s.session_id == "cs-1" and s.pinned is True and s.restore_state == "restored"
    assert s.activity_epoch() > 0
    assert s.to_dict()["status"] == "hibernated"

    cap = CloudCapacity.from_dict(
        {
            "enabled": True,
            "eligible": True,
            "funded": False,
            "balance_usd": "0.01",
            "compute_modes": [{"id": "cheap", "pool": "spot", "price_usd_per_hour": "0.03981717"}],
        }
    )
    assert cap.enabled is True and cap.funded is False


@pytest.mark.parametrize(
    ("options", "opted_in"),
    [
        ({}, False),
        ({"runner_handoff": True}, True),
        ({"runner_handoff": True, "cursor": "c"}, False),
    ],
)
def test_sse_stream_yields_snapshot_and_delta_events(options, opted_in):
    sse_bytes = (
        b": keepalive comment\r\n"
        b"event: snapshot\n"
        b"id: ev-1\n"
        b'data: {"messages": [1], "seq": 1}\n\n'
        b'event: delta\nid: ev-2\ndata: {"delta": "hel"}\n\ndata: {"second": true}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-Radient-Runner-Stream") == ("1" if opted_in else None)
        return httpx.Response(200, content=sse_bytes, headers={"Content-Type": "text/event-stream"})

    c = _client(handler)

    async def go():
        out = []
        async for ev in c.stream("cs-1", **options):
            out.append(ev)
        return out

    evs = asyncio.run(go())
    assert len(evs) >= 2
    assert evs[0].event == "snapshot" and evs[0].data["seq"] == 1
    assert evs[1].event == "delta" and evs[1].data["delta"] == "hel"


# -- cloud_tiers verbatim §7.4 mappings & lengths --------------------------


@pytest.mark.parametrize(
    "code,status,op,refusal,remedy",
    [
        (
            "insufficient_credits",
            402,
            "create",
            "refusal.insufficient_credits",
            "remedy.add_credits",
        ),
        ("billing_inactive", 402, "create", "refusal.billing_inactive", "remedy.open_billing"),
        ("preview_not_enabled", 403, "create", "refusal.preview_not_enabled", None),
        (
            "attestation_unavailable",
            503,
            "create",
            "refusal.attestation_unavailable",
            "remedy.try_again",
        ),
        ("not_configured", 503, "create", "refusal.not_configured", "remedy.try_again"),
        ("capacity_unavailable", 503, "create", "refusal.capacity_unavailable", "remedy.try_again"),
        ("admission_unavailable", 503, "create", "refusal.try_again_later", "remedy.try_again"),
        (
            "billing_exhausted_running",
            402,
            "steer",
            "refusal.billing_exhausted_running",
            "remedy.add_credits",
        ),
        ("run_limit", 409, "create", "refusal.run_limit", None),
        ("session_deleting", 409, "create", "", None),
        ("invalid_compute_mode", 400, "create", "refusal.budget_scope", None),
        ("invalid_size", 400, "create", "refusal.budget_scope", None),
        ("totally_unknown_code", 500, "create", "refusal.generic", "remedy.try_again"),
    ],
)
def test_cloud_refusal_mapping_table(code, status, op, refusal, remedy):
    m = cloud_refusal_mapping(code, status=status, operation=op)
    if code == "session_deleting":
        assert m.silent is True
        return
    assert m.refusal_key == refusal
    assert m.remedy_key == remedy
    if m.remedy_key is not None:
        assert m.remedy_key.startswith("remedy.")


def test_cloud_refusal_session_running_patch_next_wake_and_retry_after():
    m = cloud_refusal_mapping("session_running", status=409, operation="patch")
    assert m.compute_next_wake_hint is True or m.silent is True
    m2 = cloud_refusal_mapping("capacity_unavailable", status=503, operation="create")
    assert m2.honor_retry_after is True


def test_cloud_refusal_key_for_exception_and_canonical_pool_and_tiers():
    assert (
        cloud_refusal_key_for(InsufficientCredit("x", code="insufficient_credits", status=402))
        == "refusal.insufficient_credits"
    )
    assert canonical_pool("FARGATE_SPOT") == "spot"
    assert canonical_pool("FARGATE") == "on_demand"
    assert (
        is_valid_compute_mode("cheap")
        and is_valid_compute_mode("fast")
        and not is_valid_compute_mode("spot")
    )
    assert tier_label("cheap") == "Cheaper"
    assert tier_label("fast") == "Faster"


def test_cloud_copy_en_lengths_and_copy_rules():
    expected_lens = {
        "refusal.insufficient_credits": 115,
        "refusal.billing_exhausted_running": 118,
        "refusal.billing_inactive": 100,
        "remedy.add_credits": 11,
        "remedy.try_again": 9,
        "remedy.open_billing": 20,
        "refusal.preview_not_enabled": 52,
        "refusal.attestation_unavailable": 75,
        "refusal.not_configured": 77,
        "refusal.capacity_unavailable": 65,
        "refusal.try_again_later": 60,
        "refusal.run_limit": 105,
        "refusal.budget_scope": 107,
        "refusal.generic": 72,
    }
    for key, expected in expected_lens.items():
        s = CLOUD_COPY_EN[key]
        assert len(s) == expected, f"{key}: len={len(s)} != {expected} ({s!r})"
        assert "!" not in s and "—" not in s and "..." not in s and "Radiant" not in s
        # Forbidden jargon in user-facing strings:
        for banned in (
            "Fargate",
            "EKS",
            "ECS",
            "network_id",
            "attestation",
            "runner",
            "workload",
            "pod",
            "provisioning",
            "interruptible",
        ):
            assert banned not in s, f"{banned!r} found in {key}"
