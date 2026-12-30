"""Tunnel trust boundaries exercised with real RSA proofs and ASGI requests."""

from __future__ import annotations

import argparse
import asyncio
import copy
import datetime
import hashlib
import json
import logging
import socket
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpcore
import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from local_operator.mobile.auth import COOKIE_NAME, verify_cookie
from local_operator.providers.auth_store import (
    AuthStore,
    RefreshUnconfirmedError,
    self_clearing_window,
)
from local_operator.tunnels import config, state
from local_operator.tunnels.arguments import add_parser
from local_operator.tunnels.cli import (
    _billing_summary,
    _ensure_billing,
    _positive_balance,
    _summary,
    dispatch,
)
from local_operator.tunnels.gateway import (
    AUTHORIZATION_DEFERRED,
    CONSOLE_URL,
    LEASE_PENDING,
    LOGIN_REQUIRED,
    MAX_BODY_BYTES,
    NOT_AUTHORIZED,
    PROOF_HEADER,
    REFUSED,
    RELAY_DETAIL,
    TERMINAL_DETAIL,
    UNREACHABLE,
    Gateway,
)
from local_operator.tunnels.service import active

HOST = "abc123-lop.radienthq.com"


def make_signing_key():
    """The module key, as a FUNCTION so a sibling test module can reuse it.

    Importing a fixture object into another module and naming it as a parameter
    is an F811 redefinition (see `tests/unit/aida/conftest.py`), so the body
    lives here and each module wraps its own fixture around it.
    """
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def make_connection(signing_key: rsa.RSAPrivateKey) -> dict[str, Any]:
    """The synthetic tunnel connection, shared with `test_tunnel_pin_heal.py`."""
    public = json.loads(RSAAlgorithm.to_jwk(signing_key.public_key()))
    public.update(kid="origin-1", alg="RS256")
    return {
        "gateway_port": 4099,
        "cloudflared_token": "private-connector-test-token",
        "tunnel": {
            "id": "tunnel-1",
            "version": 2,
            "enabled": True,
            "status": "active",
            "gateway_port": 4099,
            "harnesses": [
                {"id": "local-operator", "enabled": True, "port": 4098, "hostname": HOST}
            ],
        },
        "origin_auth": {
            "issuer": config.ORIGIN_ISSUER,
            "owner_account_id": "owner-1",
            "tunnel_id": "tunnel-1",
            "version": 2,
            "jwks": {"keys": [public]},
        },
    }


@pytest.fixture(scope="module")
def signing_key():
    return make_signing_key()


@pytest.fixture
def connection(signing_key):
    return make_connection(signing_key)


def proof(signing_key, *, method="GET", target="/api/sessions", body=b"", **overrides):
    now = int(time.time())
    claims = {
        "iss": config.ORIGIN_ISSUER,
        "aud": HOST,
        "sub": "owner-1",
        "tunnel_id": "tunnel-1",
        "harness_id": "local-operator",
        "version": 2,
        "method": method,
        "target": target,
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "iat": now,
        "exp": now + 30,
        "jti": str(uuid.uuid4()),
    }
    claims.update(overrides)
    return jwt.encode(claims, signing_key, algorithm="RS256", headers={"kid": "origin-1"})


@pytest.mark.asyncio
async def test_real_proof_authenticates_relay_without_leaking_cloud_headers(
    connection, signing_key
):
    seen = []

    def origin(request):
        seen.append(request)
        return httpx.Response(
            200,
            stream=httpx.ByteStream(b'{"sessions":[]}'),
            headers={"content-type": "application/json", "set-cookie": "local_secret=hidden"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="private-local-password")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            response = await client.get(
                "/api/sessions",
                headers={
                    PROOF_HEADER: proof(signing_key),
                    "cookie": "radient_cloud=secret",
                    "authorization": "Bearer cloud-secret",
                    "x-forwarded-host": "attacker.invalid",
                    "cf-access-jwt-assertion": "forged",
                    "x-opencode-ticket": "1",
                },
            )
    assert response.status_code == 200
    assert response.json() == {"sessions": []}
    assert "set-cookie" not in response.headers
    assert response.headers["cache-control"] == "no-store"
    request = seen[0]
    assert request.url.host == "127.0.0.1" and request.url.port == 4098
    assert request.headers["host"] == HOST
    assert verify_cookie(
        request.headers["cookie"].removeprefix(COOKIE_NAME + "="), "private-local-password"
    )
    for name in (
        PROOF_HEADER,
        "authorization",
        "cf-access-jwt-assertion",
        "x-forwarded-host",
        "x-opencode-ticket",
    ):
        assert name not in request.headers


# ---------------------------------------------------------------------------
# push/ack-sync S4c part 1 — the gateway allowlist, as a guard cell
#
# ADR 0006 §4 rule 2 puts the per-device credential proof in two headers the phone
# sends (``X-Lop-Device``, ``X-Lop-Device-Key``), and the tunnel gateway forwards
# only its allowlist — so whether those headers reach the relay at all is decided
# HERE, in a set, by a reviewer who has no idea a security boundary is riding on
# it. The two cells below are the cells that lane asked for: the operator key must
# never join that set, and the set's matching is CASE-SENSITIVE while its inputs
# are lowercased, so an entry spelled the way the header is actually written
# matches nothing at all.
#
# The additive change §4 rule 2 names (forward the two device headers) is the
# third cell: they reach the local-operator relay, and no other harness, and an
# unlisted header is still stripped.
# ---------------------------------------------------------------------------


def _gateway_headers(connection: dict[str, Any], incoming: Any) -> dict[str, str]:
    """Run one request's headers through the gateway's real rebuild.

    The real ``Gateway.headers`` — not a copy of its comprehension — so the cell
    fails if the rebuild grows a second rule, and the connection fixture so the
    harness and the loopback port are the ones every other cell here uses.
    """
    gateway = Gateway(connection, Mock(), mobile_password="private-local-password")
    harness = connection["tunnel"]["harnesses"][0]
    return gateway.headers(incoming, HOST, harness)


def test_the_gateway_allowlist_never_carries_the_operators_key(connection) -> None:
    """``X-Lop-Operator-Key`` is the machine's own authority and stops at the edge.

    It is the header ``/api/push/devices/{id}/unrevoke`` checks (ADR §3.1: the way
    back is not a device operation), so a gateway that forwarded it would hand
    whatever can reach the tunnel — including a phone the machine has revoked —
    the machine's operator credential. Two assertions, because the set and the
    rebuild are different failures: the entry must not be in the allowlist, and a
    request carrying it must arrive without it.
    """
    from starlette.datastructures import Headers

    from local_operator.mobile import push_devices
    from local_operator.tunnels import gateway as gateway_module

    operator_header = push_devices.OPERATOR_KEY_HEADER
    assert operator_header.lower() not in {
        entry.lower() for entry in gateway_module._REQUEST_HEADERS
    }, "the operator key is not a presentation header and must never be forwarded"

    rebuilt = _gateway_headers(
        connection,
        Headers(
            {
                operator_header: "operator-key-sentinel-9c1f",
                "x-lop-device": "9f5d1d6e-6b1a-4c6e-9b3a-7a1c2f3d4e5f",
                "accept": "application/json",
            }
        ),
    )

    assert "accept" in rebuilt, "the allowlist still forwards what it always did"
    assert operator_header.lower() not in {name.lower() for name in rebuilt}
    assert "operator-key-sentinel-9c1f" not in rebuilt.values()


def test_the_gateway_allowlist_matches_lowercase_and_only_lowercase(
    connection, monkeypatch
) -> None:
    """The trap this cell exists to pin: a correct-looking entry matches NOTHING.

    The gateway's inputs are Starlette's ``Headers``, whose keys are lowercased on
    construction, and the rebuild is a plain ``k in _REQUEST_HEADERS`` — so an
    entry spelled ``X-Lop-Device`` (the way the header is written on the wire, and
    the way the ADR names it) is silently dead: no error, no warning, the header
    simply never crosses. The cell drives the real rebuild twice with the SAME
    incoming request, changing only the case of one allowlist entry, so the two
    halves are the same experiment and the difference is the case alone. That is
    what makes it a pin rather than a screenshot: the mixed-case entry is shown
    failing to match, not asserted absent.
    """
    from starlette.datastructures import Headers

    from local_operator.tunnels import gateway as gateway_module

    # The shipped set, captured once: ``monkeypatch.setattr`` below mutates the
    # module attribute, so a second union written against it would carry the
    # first patch's lowercase entry and the two halves would stop being the same
    # experiment with one difference.
    shipped = gateway_module._REQUEST_HEADERS
    # A probe header nothing else forwards: ``x-lop-device`` itself now crosses
    # to the local-operator relay by its own rule, so it can no longer show the
    # allowlist's case behaviour in isolation.
    incoming = Headers({"X-Lop-Probe": "9f5d1d6e-6b1a-4c6e-9b3a-7a1c2f3d4e5f"})

    monkeypatch.setattr(gateway_module, "_REQUEST_HEADERS", shipped | {"x-lop-probe"})
    assert "x-lop-probe" in _gateway_headers(connection, incoming), "the lowercase spelling works"

    monkeypatch.setattr(gateway_module, "_REQUEST_HEADERS", shipped | {"X-Lop-Probe"})
    assert "x-lop-probe" not in _gateway_headers(
        connection, incoming
    ), "an entry spelled the way the header is written on the wire matches nothing at all"

    # And the invariant behind all of it: every shipped entry is lowercase, so the
    # allowlist and its inputs are in the same alphabet.
    assert all(
        entry == entry.lower() for entry in shipped
    ), "an allowlist entry in any other case is dead code that reads as a boundary"


def test_the_device_headers_reach_the_relay_and_nothing_else_does(connection) -> None:
    """``X-Lop-Device`` + ``X-Lop-Device-Key`` cross to the local-operator relay only.

    Without them a phone on the Radient route can never prove which device it is,
    so the relay's per-device writes (``note_credential``, the custom-sound cache
    report) silently move nothing. They go to the relay that verifies them and to
    no other harness, and an unlisted ``x-lop-*`` header is still stripped, so the
    change is two names and not a prefix rule.
    """
    from starlette.datastructures import Headers

    from local_operator.mobile import push_devices
    from local_operator.tunnels import gateway as gateway_module

    incoming = Headers(
        {
            push_devices.DEVICE_HEADER: "9f5d1d6e-6b1a-4c6e-9b3a-7a1c2f3d4e5f",
            push_devices.DEVICE_KEY_HEADER: "device-key-sentinel-41ab",
            "x-lop-other": "not-forwarded",
            push_devices.OPERATOR_KEY_HEADER: "operator-key-sentinel-9c1f",
        }
    )
    rebuilt = _gateway_headers(connection, incoming)
    assert rebuilt["x-lop-device"] == "9f5d1d6e-6b1a-4c6e-9b3a-7a1c2f3d4e5f"
    assert rebuilt["x-lop-device-key"] == "device-key-sentinel-41ab"
    assert "x-lop-other" not in rebuilt
    assert "operator-key-sentinel-9c1f" not in rebuilt.values()
    # Not in the shared allowlist: another harness is never handed the key.
    assert not {"x-lop-device", "x-lop-device-key"} & gateway_module._REQUEST_HEADERS
    other = dict(connection["tunnel"]["harnesses"][0], id="opencode")
    gateway = Gateway(connection, Mock(), mobile_password="private-local-password")
    assert "x-lop-device-key" not in gateway.headers(incoming, HOST, other)


@pytest.mark.asyncio
async def test_a_phone_through_the_gateway_records_its_own_credential(
    connection, signing_key
) -> None:
    """The real path: gateway → real relay app → ``note_credential`` moves the row.

    Before the device headers crossed, this request authenticated (the gateway
    injects the computer's cookie) and recorded nothing, so a phone on the Radient
    route never had ``last_authenticated_at``. The registry is read back, not
    the response, because the evaluation never changes a response.
    """
    from local_operator.mobile import push_devices
    from local_operator.mobile.auth import sign_cookie
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.paths import config_dir

    install_id = "9f5d1d6e-6b1a-4c6e-9b3a-7a1c2f3d4e5f"
    daemon = MobileDaemon(password="origin-only-password", dial_registrants=False)
    app = build_app(daemon)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as relay:
        # Registration over the direct route (the key is minted here).
        direct = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1",
            cookies={COOKIE_NAME: sign_cookie("origin-only-password")},
        )
        async with direct:
            registered = (
                await direct.post(
                    "/api/push/register",
                    json={
                        "platform": "ios",
                        "token": "synthetic-token",
                        "environment": "sandbox",
                        "app_version": "1.0.0 (1)",
                        "install_id": install_id,
                    },
                )
            ).json()
        assert "last_authenticated_at" not in push_devices.list_devices(config_dir())["devices"][0]

        gateway = Gateway(connection, relay, mobile_password="origin-only-password")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as phone:
            response = await phone.get(
                "/api/push/devices",
                headers={
                    PROOF_HEADER: proof(signing_key, target="/api/push/devices"),
                    push_devices.DEVICE_HEADER: install_id,
                    push_devices.DEVICE_KEY_HEADER: registered["device_key"],
                },
            )
    assert response.status_code == 200
    row = push_devices.list_devices(config_dir())["devices"][0]
    assert row["credential_live"] is True and isinstance(row["last_authenticated_at"], int)
    assert registered["device_key"] not in response.text, "the key is never echoed back"


@pytest.mark.asyncio
async def test_verified_phone_can_start_and_steer_through_real_relay_gate(
    connection, signing_key, tmp_path
):
    from local_operator.mobile.daemon import MobileDaemon, SessionEntry, build_app
    from local_operator.mobile.types import SessionRecord

    daemon = MobileDaemon(password="origin-only-password", dial_registrants=False)
    daemon.spawn_session = AsyncMock(return_value=4242)
    daemon.request = AsyncMock(return_value={"op": "ack", "detail": "steer accepted"})
    record = SessionRecord(
        pid=4242,
        kind="tui",
        session_id="fixture-session",
        conversation_name="fixture",
        cwd=str(tmp_path),
        model_label="fixture",
        control_port=1,
        control_key="fixture",
    )
    daemon.table.entries[record.pid] = SessionEntry(record)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=build_app(daemon))) as relay:
        gateway = Gateway(connection, relay, mobile_password="origin-only-password")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as phone:
            # The phone has never submitted the relay's pairing password.
            for target, payload in (
                ("/api/sessions/start", {"cwd": str(tmp_path)}),
                (
                    "/api/sessions/fixture-session/command",
                    {"op": "steer", "command_id": str(uuid.uuid4()), "text": "Phone direction"},
                ),
            ):
                body = json.dumps(payload).encode()
                response = await phone.post(
                    target,
                    content=body,
                    headers={
                        "origin": "https://" + HOST,
                        "content-type": "application/json",
                        PROOF_HEADER: proof(signing_key, method="POST", target=target, body=body),
                    },
                )
                assert response.status_code == 200
                assert "set-cookie" not in response.headers
            assert not phone.cookies
    daemon.spawn_session.assert_awaited_once()
    assert daemon.request.call_args.args[:2] == (4242, "steer")
    assert daemon.request.call_args.kwargs["text"] == "Phone direction"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims",
    [
        {"sub": "other-owner"},
        {"aud": "other-lop.radienthq.com"},
        {"tunnel_id": "other"},
        {"harness_id": "opencode"},
        {"version": 1},
        {"version": True},
        {"method": "POST"},
        {"target": "/api/other"},
        {"body_sha256": "0" * 64},
        {"iss": "https://other.invalid"},
        {"exp": 1},
        {"exp": int(time.time()) + 3600},
    ],
)
async def test_invalid_proofs_never_reach_loopback(connection, signing_key, claims):
    origin = AsyncMock(return_value=httpx.Response(200))
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            response = await client.get(
                "/api/sessions", headers={PROOF_HEADER: proof(signing_key, **claims)}
            )
    assert response.status_code == 401
    origin.assert_not_called()


@pytest.mark.asyncio
async def test_origin_assertion_iat_skew_within_leeway_is_accepted(connection, signing_key):
    """The edge signs `iat` on its own clock; a host a fraction of a second
    behind sees `iat` in the future. Up to 5s of skew must still authenticate."""
    calls = []

    def origin(request):
        calls.append(request)
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    now = int(time.time())
    token = proof(signing_key, iat=now + 1, exp=now + 31)
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            response = await client.get("/api/sessions", headers={PROOF_HEADER: token})
    assert response.status_code == 200
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_origin_assertion_iat_beyond_leeway_is_rejected(connection, signing_key):
    origin = AsyncMock(return_value=httpx.Response(200))
    now = int(time.time())
    token = proof(signing_key, iat=now + 10, exp=now + 40)
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            response = await client.get("/api/sessions", headers={PROOF_HEADER: token})
    assert response.status_code == 401
    origin.assert_not_called()


@pytest.mark.asyncio
async def test_expired_within_leeway_mutation_stays_single_use(connection, signing_key):
    """PyJWT's leeway admits a token up to 5s past `exp`; the nonce cache must
    remember it for that whole acceptance window, or a replay after the
    `exp`-keyed entry would be pruned would be accepted a second time."""
    calls = []

    def origin(request):
        calls.append(request)
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    body = b'{"text":"hello"}'
    now = int(time.time())
    exp = now - 1
    token = proof(signing_key, method="POST", body=body, iat=exp - 30, exp=exp)
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            headers = {PROOF_HEADER: token, "origin": "https://" + HOST}
            first = await client.post("/api/sessions", content=body, headers=headers)
            replay = await client.post("/api/sessions", content=body, headers=headers)
    assert first.status_code == 200
    assert replay.status_code == 401
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_oversize_body_and_expired_policy_never_reach_origin(connection, signing_key):
    origin = AsyncMock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            assert (
                await client.post(
                    "/api/sessions",
                    content=b"x" * (MAX_BODY_BYTES + 1),
                    headers={"origin": "https://" + HOST, PROOF_HEADER: proof(signing_key)},
                )
            ).status_code == 413
            gateway.authorized_until = 0
            assert (
                await client.get("/api/sessions", headers={PROOF_HEADER: proof(signing_key)})
            ).status_code == 503
    origin.assert_not_called()


@pytest.mark.asyncio
async def test_persisted_explicit_stop_does_not_publish_or_restart(tmp_path, monkeypatch):
    from local_operator.tunnels import service

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    config.save({"stopped": True})
    binary = Mock(side_effect=AssertionError("stopped services must not launch a connector"))
    monkeypatch.setattr(service, "cloudflared_binary", binary)
    assert await service.run() == 0
    binary.assert_not_called()


@pytest.mark.asyncio
async def test_mutation_bound_body_and_replay_and_sibling_origin(connection, signing_key):
    calls = []

    def origin(request):
        calls.append(request)
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    body = b'{"text":"hello"}'
    token = proof(signing_key, method="POST", body=body)
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            headers = {PROOF_HEADER: token, "origin": "https://other-lop.radienthq.com"}
            assert (
                await client.post("/api/sessions", content=body, headers=headers)
            ).status_code == 403
            headers["origin"] = "https://" + HOST
            assert (
                await client.post("/api/sessions", content=b"altered", headers=headers)
            ).status_code == 401
            assert (
                await client.post("/api/sessions", content=body, headers=headers)
            ).status_code == 200
            assert (
                await client.post("/api/sessions", content=body, headers=headers)
            ).status_code == 401
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("withdraw", ["revoke", "expire"])
async def test_upload_cannot_outlive_its_gateway_authorization(connection, signing_key, withdraw):
    origin = AsyncMock(return_value=httpx.Response(200))
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")

        async def upload():
            yield b"{"
            # This executes only after handle() has admitted the request and
            # started consuming its body. No timing assumption or sleep races
            # the policy change against the proxy's final authorization check.
            if withdraw == "revoke":
                gateway.revoked = True
            else:
                gateway.authorized_until = 0
            yield b"}"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            response = await client.post(
                "/api/sessions",
                content=upload(),
                headers={
                    "origin": "https://" + HOST,
                    PROOF_HEADER: proof(signing_key, method="POST", body=b"{}"),
                },
            )
            assert response.status_code == 503
    origin.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("site", ["cross-site", "same-site"])
async def test_external_phone_navigation_is_allowed_but_subrequests_are_denied(
    connection, signing_key, site
):
    origin = AsyncMock(return_value=httpx.Response(200, stream=httpx.ByteStream(b"phone page")))
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            headers = {
                "sec-fetch-site": site,
                "sec-fetch-mode": "navigate",
                "accept": "text/html",
                PROOF_HEADER: proof(signing_key, target="/"),
            }
            assert (await client.get("/", headers=headers)).status_code == 200
            for mode in ("cors", "no-cors"):
                assert (
                    await client.get("/", headers={**headers, "sec-fetch-mode": mode})
                ).status_code == 403
            assert (
                await client.post("/", headers={**headers, "origin": "https://" + HOST})
            ).status_code == 403
            assert (
                await client.get("/", headers={**headers, "origin": "https://other.invalid"})
            ).status_code == 403
    assert origin.call_count == 1


@pytest.mark.asyncio
async def test_raw_encoded_target_and_unknown_host(connection, signing_key):
    seen = []

    def origin(request):
        seen.append(request.url.raw_path)
        return httpx.Response(200, stream=httpx.ByteStream(b"ok"))

    target = "/api/a%2Fb?x=a%20b&x=%2f"
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            assert (
                await client.get(target, headers={PROOF_HEADER: proof(signing_key, target=target)})
            ).status_code == 200
            assert (
                await client.get(
                    "/api/sessions",
                    headers={"host": "127.0.0.1:4099", PROOF_HEADER: proof(signing_key)},
                )
            ).status_code == 404
            gateway.revoked = True
            assert (
                await client.get("/api/sessions", headers={PROOF_HEADER: proof(signing_key)})
            ).status_code == 503
    assert seen == [target.encode()]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location", ["https://other.invalid/", "//other.invalid/", "/\\other.invalid/"]
)
async def test_harness_redirect_cannot_escape_the_checked_origin(connection, signing_key, location):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(302, headers={"location": location}))
    ) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            response = await client.get("/api/sessions", headers={PROOF_HEADER: proof(signing_key)})
            assert response.status_code == 502
            assert "location" not in response.headers


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["origin_auth"].update(issuer="https://evil.invalid"),
        lambda c: c["origin_auth"].update(tunnel_id="other"),
        lambda c: c["tunnel"]["harnesses"][0].update(port=4099),
        lambda c: c["tunnel"]["harnesses"][0].update(hostname="api.radienthq.com"),
        lambda c: c["tunnel"]["harnesses"][0].update(port=True),
        lambda c: c["origin_auth"]["jwks"]["keys"][0].update(d="private-material"),
    ],
)
def test_connection_rejects_unsafe_cloud_metadata(connection, mutate):
    mutate(connection)
    with pytest.raises(ValueError):
        config.validate_connection(connection)


@pytest.mark.asyncio
async def test_billing_requires_current_exact_price_and_no_silent_activation():
    quote = {
        "eligible": False,
        "monthly_price_usd": 3.25,
        "monthly_cost_usd": 0.65,
        "balance_usd": 10,
        "amount_due_usd": 3.25,
    }
    api = AsyncMock()
    api.request.return_value = quote
    for accepted in (None, "3", "NaN"):
        with pytest.raises(ValueError):
            await _ensure_billing(api, accepted)
        assert all(call.args[0] == "GET" for call in api.request.call_args_list)
    api.request.reset_mock()
    api.request.side_effect = [quote, {**quote, "eligible": True}]
    assert (await _ensure_billing(api, "3.25"))["eligible"] is True
    assert api.request.call_args.args == ("POST", "/billing/activate")
    assert api.request.call_args.kwargs["body"] == {"accepted_monthly_price_usd": 3.25}


def test_billing_and_suspension_receipts_link_to_console_management_route():
    quote = {
        "monthly_price_usd": 1,
        "monthly_cost_usd": 0.2,
        "balance_usd": -1,
        "amount_due_usd": 1,
    }
    for receipt in (
        _billing_summary(quote),
        _summary({"id": "fixture", "status": "suspended"}),
    ):
        assert "https://console.radienthq.com/dashboard/tunnels" in receipt
        assert "https://console.radienthq.com/tunnels" not in receipt


@pytest.mark.parametrize(
    ("mode", "line"),
    [
        ("postpaid", "Radient: Metered — billed monthly"),
        ("comp", "Radient: Complimentary"),
    ],
)
def test_tunnel_billing_summary_prints_the_billing_mode_instead_of_a_balance(
    mode: str, line: str
) -> None:
    quote = {
        "monthly_price_usd": 3.25,
        "monthly_cost_usd": 0.65,
        "balance_usd": 0,
        "amount_due_usd": 0.0,
        "billing_mode": mode,
    }
    summary = _billing_summary(quote)
    assert line in summary.splitlines()
    assert "Radient balance" not in summary
    assert "Amount due: USD 0.0" in summary


@pytest.mark.parametrize("mode", [None, "", "prepaid", "POSTPAID", "Comp", "enterprise", True, 3])
def test_tunnel_billing_summary_unknown_mode_keeps_the_balance_line(mode: Any) -> None:
    quote: dict[str, Any] = {
        "monthly_price_usd": 3.25,
        "monthly_cost_usd": 0.65,
        "balance_usd": 0,
        "amount_due_usd": 3.25,
    }
    if mode is not None:
        quote["billing_mode"] = mode
    summary = _billing_summary(quote)
    assert "Radient balance: USD 0" in summary
    assert "Metered" not in summary and "Complimentary" not in summary


@pytest.mark.parametrize("mode", ["postpaid", "comp"])
def test_positive_balance_accepts_an_unlimited_billing_mode(mode: str) -> None:
    assert _positive_balance({"balance_usd": 0, "billing_mode": mode}) is True
    # The mode alone carries it — an unlimited quote need not quote a balance.
    assert _positive_balance({"billing_mode": mode}) is True


@pytest.mark.parametrize("mode", [None, "", "prepaid", "POSTPAID", "Comp", "enterprise", True, 3])
def test_positive_balance_unknown_mode_falls_back_to_the_balance_gate(mode: Any) -> None:
    quote: dict[str, Any] = {"balance_usd": 0}
    if mode is not None:
        quote["billing_mode"] = mode
    assert _positive_balance(quote) is False
    assert _positive_balance({**quote, "balance_usd": 5}) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["postpaid", "comp"])
async def test_tunnel_setup_accepts_an_unlimited_tenant_with_a_zero_balance(mode: str) -> None:
    """Setup's balance gate passes for postpaid/comp: activation still needs the
    accepted price, then the quote is eligible with no prepaid balance at all."""
    quote = {
        "eligible": False,
        "monthly_price_usd": 3.25,
        "monthly_cost_usd": 0.65,
        "balance_usd": 0,
        "amount_due_usd": 3.25,
        "billing_mode": mode,
    }
    api = AsyncMock()
    api.request.side_effect = [quote, {**quote, "eligible": True}]
    assert (await _ensure_billing(api, "3.25", setup=True))["eligible"] is True
    assert api.request.call_args.args == ("POST", "/billing/activate")
    assert _billing_summary(quote).splitlines()[2].startswith("Radient: ")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [None, "prepaid", "enterprise"])
async def test_tunnel_setup_still_requires_a_balance_for_unknown_or_prepaid_modes(
    mode: str | None,
) -> None:
    quote: dict[str, Any] = {
        "eligible": True,
        "monthly_price_usd": 3.25,
        "monthly_cost_usd": 0.65,
        "balance_usd": 0,
        "amount_due_usd": 0.0,
    }
    if mode is not None:
        quote["billing_mode"] = mode
    api = AsyncMock()
    api.request.return_value = quote
    with pytest.raises(ValueError):
        await _ensure_billing(api, None, setup=True)
    assert all(call.args[0] == "GET" for call in api.request.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_gateway", [None, 4099])
async def test_create_retry_reuses_intent_and_does_not_persist_connector_token(
    tmp_path, monkeypatch, connection, explicit_gateway
):
    from local_operator.browser_bridge.daemon import DEFAULT_PORT as BROWSER_PORT
    from local_operator.mobile.daemon import DEFAULT_PORT as MOBILE_PORT
    from local_operator.tunnels import cli

    # Default creation must coexist with both already-installed local services.
    # Explicit ports from earlier configurations remain supported unchanged.
    assert config.DEFAULT_GATEWAY_PORT == 4100
    assert config.DEFAULT_GATEWAY_PORT not in {BROWSER_PORT, MOBILE_PORT}
    expected_gateway = explicit_gateway or config.DEFAULT_GATEWAY_PORT
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "credential_id", lambda value=None: 7)
    api = AsyncMock()
    attempts = []

    async def request(method, path="", **kwargs):
        if path == "/billing":
            # The first response is lost after the cloud creates the tunnel.
            # Spending the remaining credit must not strand its saved retry.
            return {"eligible": True, "balance_usd": 0 if attempts else 10}
        assert kwargs["body"]["gateway_port"] == expected_gateway
        attempts.append(kwargs["idempotency_key"])
        if len(attempts) == 1:
            raise httpx.ConnectError("lost create response")
        return {**copy.deepcopy(connection["tunnel"]), "gateway_port": expected_gateway}

    api.request.side_effect = request
    monkeypatch.setattr(cli, "RadientTunnels", lambda *args: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    options = ["--gateway-port", str(explicit_gateway)] if explicit_gateway else []
    args = parser.parse_args(["tunnel", "create", "--name", "device", *options])
    with pytest.raises(httpx.ConnectError):
        await dispatch(args)
    assert "https://" + HOST in await dispatch(args)
    assert attempts[0] == attempts[1]
    stored = config.directory() / "config.json"
    assert stored.stat().st_mode & 0o777 == 0o600
    assert "cloudflared_token" not in stored.read_text()
    assert config.load()["credential_id"] == 7
    assert config.load()["gateway_port"] == expected_gateway


@pytest.mark.asyncio
async def test_tunnel_auth_never_rotates_or_falls_back_to_environment(
    tmp_path, monkeypatch, capsys
):
    from local_operator import cli
    from local_operator.tunnels.api import RadientTunnels, credential_id

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("RADIENT_API_KEY", "must-not-be-used")
    with closing(AuthStore()) as store:
        first = store.upsert_credential(
            "radient", {"type": "oauth", "account_id": "first", "access": "selected-oauth"}
        )
        store.upsert_credential(
            "radient", {"type": "oauth", "account_id": "second", "access": "other-oauth"}
        )
    with pytest.raises(ValueError, match="multiple accounts") as error:
        credential_id()
    assert "lop login-status" in str(error.value)
    # Exercise the advertised command through the real CLI dispatcher against
    # only the fixture store. `login status` instead attempts provider login.
    monkeypatch.setattr(cli, "_build_auth_stack", lambda _: (AuthStore(), None))
    monkeypatch.setattr(cli.sys, "argv", ["lop", "login-status"])
    assert cli.main() == 0
    listing = capsys.readouterr().out
    assert f"[{first.id}] radient" in listing
    assert "selected-oauth" not in listing and "other-oauth" not in listing
    assert credential_id(first.id) == first.id
    seen = []

    def api(request):
        seen.append(request.headers["authorization"])
        return httpx.Response(200, json={"msg": "ok", "result": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as client:
        assert await RadientTunnels(first.id, client).request("GET") == []
        with closing(AuthStore()) as store:
            store.delete_credentials_for_provider("radient", disabled_cause="logged-out")
        with pytest.raises(ValueError, match="unavailable"):
            await RadientTunnels(first.id, client).request("GET")
    assert seen == ["Bearer selected-oauth"]


@pytest.mark.parametrize("billing", [{"eligible": False}, {"eligible": None}, {}, None, "bad"])
def test_billing_suspension_closes_even_when_record_is_active(billing):
    assert not active({"enabled": True, "status": "active", "billing": billing})
    assert active({"enabled": True, "status": "active", "billing": {"eligible": True}})


def test_concurrent_create_intents_publish_one_complete_private_winner(tmp_path):
    path = tmp_path / "private" / "create.json"
    candidates = [json.dumps({"key": str(uuid.uuid4()), "payload": "x" * 10000}) for _ in range(8)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda value: config.private_write(path, value, exclusive=True), candidates
            )
        )
    assert sum(results) == 1
    assert path.read_text() == candidates[results.index(True)]
    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_empty_header_is_not_origin_auth_and_wrong_signing_key_fails(connection, signing_key):
    wrong = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    origin = AsyncMock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            for token in ("", "present-but-unsigned", proof(wrong)):
                assert (
                    await client.get("/api/sessions", headers={PROOF_HEADER: token})
                ).status_code == 401
    origin.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("no_start", [False, True])
async def test_console_connect_prepares_relay_and_starts_service_once(
    tmp_path, monkeypatch, connection, no_start
):
    from local_operator.tunnels import cli, install

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("LOP_MOBILE_PASSWORD", raising=False)
    monkeypatch.setattr(cli, "credential_id", lambda value=None: 7)
    api = AsyncMock()
    api.request.side_effect = [
        {"eligible": True, "balance_usd": 10},
        copy.deepcopy(connection["tunnel"]),
    ]
    monkeypatch.setattr(cli, "RadientTunnels", lambda *args: api)
    # Both return the install's note (a str, "" when nothing to say).
    prepare = Mock(return_value="")
    installed = Mock(return_value="")
    monkeypatch.setattr(cli, "_prepare_mobile", prepare)
    monkeypatch.setattr(cli, "cloudflared_binary", lambda _: "/trusted/cloudflared")
    monkeypatch.setattr(install, "install", installed)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    args = ["tunnel", "connect", "tunnel-1"] + (["--no-start"] if no_start else [])
    receipt = await dispatch(parser.parse_args(args))
    assert HOST in receipt
    assert prepare.call_count == installed.call_count == (0 if no_start else 1)
    assert config.load()["stopped"] is no_start
    if not no_start:
        assert config.load()["cloudflared_path"] == "/trusted/cloudflared"


@pytest.mark.asyncio
async def test_configuration_edit_preserves_private_origin_and_explicit_stop(
    tmp_path, monkeypatch, connection
):
    from local_operator.tunnels import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "credential_id", lambda value=None: 7)
    config.save(
        {
            "credential_id": 7,
            "tunnel_id": "tunnel-1",
            "gateway_port": 4099,
            "stopped": True,
            "cloudflared_path": "/trusted/cloudflared",
            "mobile_password": "private-origin",
            "record": connection["tunnel"],
        }
    )
    api = AsyncMock()
    api.request.return_value = copy.deepcopy(connection["tunnel"])
    monkeypatch.setattr(cli, "RadientTunnels", lambda *args: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    receipt = await dispatch(parser.parse_args(["tunnel", "configure", "--name", "Renamed"]))
    stored = config.load()
    assert stored["gateway_port"] == 4099
    assert stored["stopped"] is True
    assert stored["mobile_password"] == "private-origin"
    assert stored["cloudflared_path"] == "/trusted/cloudflared"
    assert "private-origin" not in receipt
    assert "mobile_password" not in api.request.call_args.kwargs["body"]
    api.request.reset_mock()
    with pytest.raises(ValueError, match="Gateway port is fixed"):
        await dispatch(parser.parse_args(["tunnel", "configure", "--gateway-port", "4100"]))
    assert all(call.args[0] == "GET" for call in api.request.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["configure", "connect"])
async def test_a_dead_pinned_login_falls_back_to_the_current_one(
    tmp_path, monkeypatch, connection, action
):
    """A pin whose row is gone must not be re-proposed (issue #1711, item 3b).

    Before: `credential_id(19)` filtered the store by an id no row has, and the
    bare command answered "log in first" while a current login sat right there —
    the re-point was impossible from the surface that exists to do it. Now the
    bare command drops the dead pin and re-points at the current login, and the
    new id is SAVED, so it sticks. The same command with an explicit
    `--credential-id` that names nothing still fails loudly: that is a stale
    note or a typo, not a default.
    """
    from local_operator.tunnels import cli, install

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        fresh = store.upsert_credential(
            "radient",
            {"type": "oauth", "account_id": "qa", "access": "live", "refresh": "live"},
        )
    config.save(_stored(connection, credential_id=19))  # no row 19 exists
    api = AsyncMock()
    api.request.side_effect = (
        [{"eligible": True, "balance_usd": 10}, copy.deepcopy(connection["tunnel"])]
        if action == "connect"
        else [copy.deepcopy(connection["tunnel"])] * 2  # configure reads, then patches
    )
    factory = Mock(return_value=api)
    monkeypatch.setattr(cli, "RadientTunnels", factory)
    monkeypatch.setattr(cli, "_prepare_mobile", Mock(return_value=""))
    monkeypatch.setattr(cli, "cloudflared_binary", lambda _: "/trusted/cloudflared")
    monkeypatch.setattr(install, "install", Mock(return_value=""))
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    args = ["tunnel", action] + (["--no-start"] if action == "connect" else [])
    receipt = await dispatch(parser.parse_args(args))

    assert HOST in receipt
    assert factory.call_args.args[0] == fresh.id, "the dead pin fell back to the current login"
    assert config.load()["credential_id"] == fresh.id, "the re-point is saved, so it sticks"

    with pytest.raises(ValueError, match="Log in with lop login radient first"):
        await dispatch(parser.parse_args(["tunnel", action, "--credential-id", "19"]))


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["configure", "connect"])
async def test_a_404_under_another_account_names_the_owner_mismatch(
    tmp_path, monkeypatch, connection, action
):
    """Issue #1711, item 3a: the bare HTTP status becomes a sentence.

    The comparison the sentence can make is the selected login's account (read
    live from `GET /v1/me`) against the owner the stored record names
    (`record.owner_account_id`). Here they differ, so the refusal names the
    mismatch — and never the provider's body or the bare status code.
    """
    from local_operator.tunnels import cli
    from local_operator.tunnels.errors import RecordNotFound

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        store.upsert_credential(
            "radient",
            {"type": "oauth", "account_id": "qa", "access": "live", "refresh": "live"},
        )
    stored = _stored(connection, credential_id=7)
    stored["record"]["owner_account_id"] = "owner-1"
    config.save(stored)
    api = AsyncMock()
    api.request.side_effect = (
        [
            {"eligible": True, "balance_usd": 10},
            RecordNotFound("Radient has no record of this tunnel for the selected login."),
        ]
        if action == "connect"
        else [RecordNotFound("Radient has no record of this tunnel for the selected login.")]
    )
    api.account_id.return_value = "owner-2"
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    args = ["tunnel", action] + (["--no-start"] if action == "connect" else [])
    with pytest.raises(ValueError) as raised:
        await dispatch(parser.parse_args(args))

    message = str(raised.value)
    assert "belongs to a different Radient account than the selected login" in message
    assert "HTTP 404" not in message
    api.account_id.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_404_without_a_comparable_owner_names_both_possibilities(
    tmp_path, monkeypatch, connection
):
    """No stored owner (an older or hand-edited config): the sentence must not
    claim "different account" — it names both causes and where to check, and
    the account read is never spent, because there is nothing to compare."""
    from local_operator.tunnels import cli
    from local_operator.tunnels.errors import RecordNotFound

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        store.upsert_credential(
            "radient",
            {"type": "oauth", "account_id": "qa", "access": "live", "refresh": "live"},
        )
    config.save(_stored(connection, credential_id=7))
    api = AsyncMock()
    api.request.side_effect = [
        RecordNotFound("Radient has no record of this tunnel for the selected login.")
    ]
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    with pytest.raises(ValueError) as raised:
        await dispatch(parser.parse_args(["tunnel", "configure"]))

    message = str(raised.value)
    assert "different Radient account" in message and "revoked" in message
    assert "This tunnel belongs to a different Radient account" not in message
    api.account_id.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_404_with_a_matching_owner_says_revoked_not_another_account(
    tmp_path, monkeypatch, connection
):
    """The compare MATCHED: the one possibility it excluded must not be named.

    The stored record's owner and the selected login's live account are the same
    (issue #1711, review round 1 F2/D2), so "it may belong to a different
    Radient account" would name a possibility this very comparison just
    excluded — the matched case gets its own revoked-only sentence instead.
    """
    from local_operator.tunnels import cli
    from local_operator.tunnels.errors import RecordNotFound

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        store.upsert_credential(
            "radient",
            {"type": "oauth", "account_id": "qa", "access": "live", "refresh": "live"},
        )
    stored = _stored(connection, credential_id=7)
    stored["record"]["owner_account_id"] = "owner-1"
    config.save(stored)
    api = AsyncMock()
    api.request.side_effect = [
        RecordNotFound("Radient has no record of this tunnel for the selected login.")
    ]
    api.account_id.return_value = "owner-1"  # the comparison MATCHES
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    with pytest.raises(ValueError) as raised:
        await dispatch(parser.parse_args(["tunnel", "configure"]))

    message = str(raised.value)
    assert message == (
        "Radient has no record of this tunnel for the selected login; it may "
        "have been revoked. Check it in the Radient console "
        "(https://console.radienthq.com/dashboard/tunnels)."
    )
    assert "different Radient account" not in message
    api.account_id.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_connect_for_a_different_tunnel_id_does_not_blame_the_stored_record(
    tmp_path, monkeypatch, connection
):
    """`connect --tunnel-id B` while the config holds A: A's record is not
    evidence about B (issue #1711, review round 1 F1).

    The previous spelling composed the sentence from A's record, so a 404 for B
    could claim B "belongs to a different Radient account" — a fact this device
    never established — and send the operator to sign in to an account that may
    not own B. With the id mismatch the sentence is the both-possibilities one,
    and the account read is not spent at all.
    """
    from local_operator.tunnels import cli
    from local_operator.tunnels.errors import RecordNotFound

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        store.upsert_credential(
            "radient",
            {"type": "oauth", "account_id": "qa", "access": "live", "refresh": "live"},
        )
    stored = _stored(connection, credential_id=7)  # record of connection's tunnel
    stored["record"]["owner_account_id"] = "owner-1"
    config.save(stored)
    api = AsyncMock()
    api.request.side_effect = [
        {"eligible": True, "balance_usd": 10},
        RecordNotFound("Radient has no record of this tunnel for the selected login."),
    ]
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    with pytest.raises(ValueError) as raised:
        await dispatch(parser.parse_args(["tunnel", "connect", "tunnel-2", "--no-start"]))

    message = str(raised.value)
    assert "it may belong to a different Radient account, or it may have been revoked" in message
    assert "belongs to a different Radient account than the selected login" not in message
    api.account_id.assert_not_awaited()


@pytest.mark.asyncio
async def test_account_id_reads_the_login_account_and_degrades_silently(tmp_path, monkeypatch):
    """`api.account_id`: `result.account.id`, live; None on every failure.

    The 404 message's comparison depends on this answering only when it can be
    sure — a None degrades to the both-possibilities sentence, never a claim —
    so the shape (`account.id`, else `identity.account_id`) and two silent
    failure modes are pinned here.
    """
    from local_operator.tunnels import api as tunnels_api

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {"type": "oauth", "access": "live", "refresh": "live"},
        )

    def account(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/me"
        return httpx.Response(200, json={"result": {"account": {"id": "account-b"}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(account)) as client:
        assert await tunnels_api.RadientTunnels(row.id, client).account_id() == "account-b"

    def identity_only(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result": {"identity": {"account_id": "account-c"}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(identity_only)) as client:
        assert await tunnels_api.RadientTunnels(row.id, client).account_id() == "account-c"

    def refused(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": "refused"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(refused)) as client:
        assert await tunnels_api.RadientTunnels(row.id, client).account_id() is None

    def explode(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request may be made for a row this device does not have")

    async with httpx.AsyncClient(transport=httpx.MockTransport(explode)) as client:
        assert await tunnels_api.RadientTunnels(9999, client).account_id() is None


def test_mobile_enable_uses_shared_setup_and_preserves_its_receipts(monkeypatch):
    from local_operator.tunnels import cli, setup

    runner = AsyncMock(
        return_value={
            "step": "failed",
            "verified": False,
            "receipts": ["Reservation saved"],
            "remedy": "Retry",
        }
    )
    monkeypatch.setattr(setup, "apply", runner)
    receipt = cli.mobile_action("enable", "0.05")
    # A typed `/mobile enable` is the person: it may resume a deliberate stop.
    runner.assert_awaited_once_with(None, "0.05", progress=None, resume_stopped=True)
    assert "Reservation saved" in receipt
    assert "/mobile status" in receipt and "/mobile enable" in receipt


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["billing", "activate", "list"])
async def test_account_wide_commands_accept_and_use_explicit_login(action, monkeypatch):
    from local_operator.tunnels import cli

    select = Mock(return_value=19)
    monkeypatch.setattr(cli, "credential_id", select)
    api = AsyncMock()
    api.request.return_value = (
        []
        if action == "list"
        else {
            "eligible": True,
            "monthly_cost_usd": 0.2,
            "monthly_price_usd": 1,
            "balance_usd": 10,
            "amount_due_usd": 0,
        }
    )
    factory = Mock(return_value=api)
    monkeypatch.setattr(cli, "RadientTunnels", factory)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    argv = ["tunnel", action, "--credential-id", "19"]
    if action == "activate":
        argv += ["--accept-monthly-price", "1"]
    await dispatch(parser.parse_args(argv))
    select.assert_called_once_with(19)
    assert factory.call_args.args[0] == 19


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "connect"])
@pytest.mark.parametrize("balance", [None, False, True, "bad", "NaN", "Infinity", 0, -0.5, -1])
async def test_initial_setup_requires_fresh_positive_credit_before_any_mutation(
    tmp_path, monkeypatch, action, balance
):
    """Even a zero-price eligible subscription does not prove enrollment credit."""
    from local_operator.tunnels import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "credential_id", lambda _: 7)
    api = AsyncMock()
    api.request.return_value = {"eligible": True, "balance_usd": balance}
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    with pytest.raises(ValueError, match="balance above USD 0"):
        await dispatch(parser.parse_args(["tunnel", action]))
    api.request.assert_awaited_once_with("GET", "/billing")
    assert not (config.directory() / "config.json").exists()
    assert not (config.directory() / "create.json").exists()


@pytest.mark.asyncio
async def test_existing_billing_eligibility_preserves_negative_credit_floor():
    api = AsyncMock()
    api.request.return_value = {"eligible": True, "balance_usd": -0.5}
    assert (await _ensure_billing(api, None))["eligible"]
    api.request.assert_awaited_once_with("GET", "/billing")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "balance,eligible,ready", [(5, True, True), (0, True, False), (5, False, False)]
)
async def test_agent_billing_json_is_fresh_owner_pinned_and_allowlisted(
    monkeypatch, balance, eligible, ready
):
    from local_operator.tunnels import cli

    select = Mock(return_value=19)
    monkeypatch.setattr(cli, "credential_id", select)
    api = AsyncMock()
    api.request.return_value = {
        "balance_usd": balance,
        "eligible": eligible,
        "monthly_price_usd": 0,
        "monthly_cost_usd": 0,
        "amount_due_usd": 0,
        "private_future_field": "never-print",
    }
    factory = Mock(return_value=api)
    monkeypatch.setattr(cli, "RadientTunnels", factory)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    receipt = await dispatch(
        parser.parse_args(["tunnel", "billing", "--credential-id", "19", "--json"])
    )
    data = json.loads(receipt)
    assert data["credential_id"] == 19 and data["account_valid"] is True
    assert data["setup_ready"] is ready
    assert data["positive_balance"] is (balance > 0)
    assert data["billing"]["monthly_price_usd"] == 0
    assert "never-print" not in receipt
    select.assert_called_once_with(19)
    assert factory.call_args.args[0] == 19
    api.request.assert_awaited_once_with("GET", "/billing")


def _stored(connection: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Local config as `lop tunnel connect` writes it: the whole cloud record."""
    value = {
        "tunnel_id": connection["tunnel"]["id"],
        "credential_id": 7,
        "gateway_port": connection["gateway_port"],
        "record": copy.deepcopy(connection["tunnel"]),
    }
    value.update(overrides)
    return value


def _service_fixture(tmp_path, monkeypatch, connection, console_port, pinned_port=4098):
    """Config, stubs, and the mock cloud for a service serving `console_port`.

    Returns `(service, served, api)`: `served` is the connection the stubbed
    /connect hands back (so a test knows the port the real listener binds) and
    `api` is the stub whose `request` a test may re-point at a failing control
    plane. `pinned_port` is what the stored record pins; the default is the
    mobile relay's, so a test that leaves a gateway actually serving must pass a
    synthetic port rather than aim it at the operator's live daemon.
    """
    from local_operator.tunnels import service

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    # Two bind(0) probes in a row can be handed the same ephemeral port; the
    # gateway port must differ from the harness port the record pins or
    # tunnels.config refuses ("A harness cannot proxy back to the tunnel
    # gateway"). Re-probe until the two differ.
    for _ in range(10):
        with closing(socket.socket()) as probe:
            probe.bind(("127.0.0.1", 0))
            free = probe.getsockname()[1]
        if free != pinned_port:
            break
    else:  # pragma: no cover - the kernel would have to repeat a port ten times
        raise AssertionError(f"no free gateway port distinct from {pinned_port}")
    stored = _stored(connection, gateway_port=free)
    stored["record"]["harnesses"][0]["port"] = pinned_port
    config.save(stored)
    served = copy.deepcopy(connection)
    served["gateway_port"] = served["tunnel"]["gateway_port"] = free
    served["tunnel"]["harnesses"][0]["port"] = console_port
    api = AsyncMock()
    api.request.return_value = served
    monkeypatch.setattr(service, "RadientTunnels", lambda *args: api)
    monkeypatch.setattr(service, "cloudflared_binary", lambda *_: "/trusted/cloudflared")
    monkeypatch.setattr(service, "load_password", lambda: "private-local-password")
    return service, served, api


def _pinned_service(tmp_path, monkeypatch, connection, console_port):
    """Config and stubs for a service whose /connect serves `console_port`."""
    return _service_fixture(tmp_path, monkeypatch, connection, console_port)[0]


class _Connector:
    """A cloudflared stand-in that stays up until the supervisor withdraws it.

    `wait()` returning early would end `run()` immediately, and `terminate()` has
    to release it or `run()`'s cleanup waits forever: a real cloudflared is a
    long-lived child on both counts, so a stub that is not trips the very
    behaviour under test.
    """

    returncode = None

    def __init__(self):
        self._gone = asyncio.Event()

    async def wait(self):
        await self._gone.wait()

    def terminate(self):
        self.returncode = 0
        self._gone.set()

    def kill(self):
        self.terminate()


def _synthetic_port() -> int:
    """A free loopback port, for a harness no test is allowed to reach."""
    with closing(socket.socket()) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _deferral_from_an_unsettled_exchange() -> ValueError:
    """The shape the tunnel client refuses with while the store is WAITING OUT a send.

    A ``ValueError`` with ``RefreshUnconfirmedError`` on its chain, which is the pair
    `RadientTunnels.request` produces for a deferred refresh (it chains, it never
    flattens). The prose it carries is the client's deliberately SHARED sentence, so
    a surface that prints the exception's own text prints a login failure for a wait
    — which is the whole reason `service._retry_detail` exists (QA round 1, Q2).
    """
    try:
        try:
            raise RefreshUnconfirmedError(
                "OAuth refresh for 'radient' was deferred: the stored refresh token was "
                "presented by an exchange whose outcome is not settled"
            )
        except RefreshUnconfirmedError as unsettled:
            raise ValueError("The tunnel's Radient login could not be refreshed.") from unsettled
    except ValueError as refusal:
        return refusal


def _refusal_from_an_unreachable_control_plane() -> ValueError:
    """The shape the tunnel client refuses with when its refresh cannot connect.

    A ValueError with the transport error reachable on its chain: the client's
    own chain has an `AuthStoreError` in between (AuthStore wraps the transport
    failure, `request` chains that), and the test that uses this only needs the
    shape, because the chain is the whole reason a surface can tell this apart
    from an expired login.
    """
    try:
        try:
            raise httpx.ConnectError("network is unreachable")
        except httpx.ConnectError as transport:
            raise ValueError("The tunnel's Radient login could not be refreshed.") from transport
    except ValueError as refusal:
        return refusal


def _refusal_from_a_dead_grant():
    """The token-endpoint answer that means the grant is gone, as an exception.

    Built from the incident's own prose body through the shared raiser, so this
    is the same `InvalidGrantError` a real refused refresh produces rather than a
    hand-made exception shaped like one (review round 1, M1's first defect was
    exactly this body being read as retryable).
    """
    from local_operator.providers.oauth.callback_server import raise_for_refresh_failure

    try:
        raise_for_refresh_failure("Radient", 401, RADIENT_PROSE_REFUSAL)
    except Exception as refusal:  # noqa: BLE001 — the type is the store's business
        return refusal
    raise AssertionError("a prose refusal must raise")


def test_harness_port_change_in_the_console_alone_cannot_repoint_the_tunnel(connection):
    """A3: the console may replace harness ports wholesale, and the gateway
    attaches this device's relay credential to whatever answers on them. Only
    a locally run command may move a harness port."""
    from local_operator.tunnels import service

    stored = _stored(connection)
    moved = copy.deepcopy(connection)
    # 4098 is the mobile relay; 4096 is any other loopback service the console
    # session could aim this harness at to be handed a signed lop_mobile cookie.
    moved["tunnel"]["harnesses"][0]["port"] = 4096
    with pytest.raises(ValueError) as failure:
        service.enforce_harness_ports(moved, stored)
    # Fail-closed refusals must name the remedy: the console PATCH bumps the
    # version, the poller restarts, and without this wording the operator has
    # a permanently dark tunnel and no way to self-diagnose it.
    assert "local-operator" in str(failure.value)
    assert "lop tunnel connect" in str(failure.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("console_port", [4096, 4098])
async def test_service_refuses_to_publish_a_connector_on_an_unpinned_harness_port(
    tmp_path, monkeypatch, connection, console_port
):
    """The pin must be wired into the real supervisor, not merely callable.

    service.run() is the only path a device takes to publish a connector, so
    the guard is only worth anything if a mismatched /connect stops it before
    cloudflared launches. 4098 is the matching (pinned) port and must still
    start; 4096 is the repointed one and must not.
    """
    service = _pinned_service(tmp_path, monkeypatch, connection, console_port)
    launched = AsyncMock(side_effect=AssertionError("connector launched on an unpinned port"))
    monkeypatch.setattr(service.asyncio, "create_subprocess_exec", launched)
    if console_port == 4098:
        # The matching case must get all the way to launching the connector,
        # which is where this stub deliberately stops it.
        with pytest.raises(AssertionError):
            await service.run()
        return
    with pytest.raises(ValueError, match="Run lop tunnel connect again"):
        await service.run()
    launched.assert_not_called()


def test_the_refusal_reaches_the_operator_through_the_supervised_entry_point(
    tmp_path, monkeypatch, connection, capsys
):
    """M1: run() raises the right words, but launchd executes main(), and
    StandardOutPath/StandardErrorPath are service.log — so whatever main()
    prints is the entirety of what the operator can read.

    Asserting on the exception object proves nothing here: the previous round
    did exactly that while main() swallowed the message and sent the operator
    to a Radient login that was fine. This drives the real entry point and
    reads the bytes, and it is the observable docs/tunnels.md promises.
    """
    service = _pinned_service(tmp_path, monkeypatch, connection, 4096)
    launched = AsyncMock(side_effect=AssertionError("connector launched on an unpinned port"))
    monkeypatch.setattr(service.asyncio, "create_subprocess_exec", launched)

    # 0, not 1: this refusal cannot be retried away — a console port change is
    # only repaired by `lop tunnel connect` on this device — so the connector
    # PARKS (exits successfully, which is the one idiom both supervisors read as
    # "do not restart me") and names the remedy once. It used to exit 1, which
    # launchd answered with a fresh attempt every 10 seconds forever.
    assert service.main() == 0

    logged = capsys.readouterr().out
    assert "Harness port for local-operator changed in the console." in logged
    assert "Run lop tunnel connect again." in logged
    # The old generic line sent the operator to two places that are both fine.
    assert "your Radient login" not in logged
    launched.assert_not_called()
    parked = json.loads((tmp_path / "tunnel" / "state.json").read_text())
    assert parked["state"] == "parked"
    assert parked["reason"] == "reenrolment_required"
    assert parked["remedy"]["command"] == "lop tunnel connect"


def test_main_still_withholds_error_text_it_did_not_author(tmp_path, monkeypatch, capsys):
    """The suppression exists so upstream bodies, request URLs and filesystem
    paths stay out of a log the operator may paste into a support thread.
    Surfacing this package's own refusals must not widen that."""
    from local_operator.tunnels import service

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    leaky = httpx.HTTPStatusError(
        "Server error '500' for url 'https://api.radienthq.com/v1/tunnels/t-1?k=SECRET'",
        request=httpx.Request("POST", "https://api.radienthq.com/v1/tunnels/t-1?k=SECRET"),
        response=httpx.Response(500),
    )

    async def fail():
        raise leaky

    monkeypatch.setattr(service, "run", fail)
    assert service.main() == 1
    logged = capsys.readouterr().out
    assert "SECRET" not in logged
    assert "check lop tunnel status and your Radient login" in logged


def test_matching_harness_ports_still_connect_after_pinning(connection):
    """The §3.3 outage guard: over-refusal here strands every legitimate user,
    including one whose harness the console merely disabled or renamed."""
    from local_operator.tunnels import service

    stored = _stored(connection)
    service.enforce_harness_ports(copy.deepcopy(connection), stored)
    # A harness the operator turned off is never dialed, so its port cannot
    # carry a credential and must not cost the whole tunnel its connection.
    disabled = copy.deepcopy(connection)
    disabled["tunnel"]["harnesses"][0].update(enabled=False, port=4096)
    service.enforce_harness_ports(disabled, stored)
    # An added harness the local record predates is still pinned, not admitted.
    added = copy.deepcopy(connection)
    added["tunnel"]["harnesses"].append(
        {"id": "opencode", "enabled": True, "port": 4096, "hostname": "abc123-oc.radienthq.com"}
    )
    with pytest.raises(ValueError):
        service.enforce_harness_ports(added, stored)


def test_a_console_added_harness_is_refused_as_unapproved_not_as_a_port_change(connection):
    """m2: refusing an added harness is right, but calling it a port change
    describes an event that never happened and sends the operator hunting for
    a port they never set. Both refusals name the same remedy."""
    from local_operator.tunnels import service

    stored = _stored(connection)
    added = copy.deepcopy(connection)
    added["tunnel"]["harnesses"].append(
        {"id": "opencode", "enabled": True, "port": 4096, "hostname": "abc123-oc.radienthq.com"}
    )
    with pytest.raises(ValueError) as failure:
        service.enforce_harness_ports(added, stored)
    assert "opencode is not approved on this device" in str(failure.value)
    assert "changed in the console" not in str(failure.value)
    assert "lop tunnel connect" in str(failure.value)


def test_a_harness_listed_twice_in_the_stored_record_disables_the_pin(connection, capsys):
    """m1: two entries claiming one id leave the approved port decided by
    serialization order rather than by the operator, exactly the last-wins
    ambiguity the JWKS loader refuses on a repeated kid. Falling back keeps a
    hand-edited local file from stranding a device the cloud still serves."""
    from local_operator.tunnels import service

    stored = _stored(connection)
    stored["record"]["harnesses"] = [
        {"id": "local-operator", "enabled": True, "port": 4096, "hostname": HOST},
        {"id": "local-operator", "enabled": True, "port": 4098, "hostname": HOST},
    ]
    assert service.pinned_harness_ports(stored)[0] is None
    # Without the guard the second entry wins and 4098 is silently approved.
    served = copy.deepcopy(connection)
    served["tunnel"]["harnesses"][0]["port"] = 4098
    service.enforce_harness_ports(served, stored)
    assert "listed twice" in capsys.readouterr().out


@pytest.mark.parametrize(
    "record,names",
    [
        (None, "predates"),
        ({}, "predates"),
        ({"harnesses": []}, "predates"),
        ({"harnesses": "not-a-list"}, "predates"),
        ({"harnesses": [{"id": "x"}]}, "harness x has an unusable port"),
        ({"harnesses": [{"port": 4098}]}, "entry 1 has no usable id"),
    ],
)
def test_absent_local_harness_record_warns_instead_of_stranding_the_device(
    connection, capsys, record, names
):
    """Upgrade safety: hard-failing on config written before this field existed
    would convert a security fix into a fleet outage nobody can fix remotely.

    n1: one bad entry disables the pin for the whole record, so the warning
    names it — otherwise the operator knows the pin is off but not which line
    of config.json to repair.
    """
    from local_operator.tunnels import service

    stored = _stored(connection)
    if record is None:
        stored.pop("record")
    else:
        stored["record"] = record
    moved = copy.deepcopy(connection)
    moved["tunnel"]["harnesses"][0]["port"] = 4096
    service.enforce_harness_ports(moved, stored)
    warning = capsys.readouterr().out
    assert "harness port pinning is inactive" in warning
    assert names in warning


@pytest.mark.asyncio
async def test_replayed_websocket_upgrade_cannot_open_a_second_channel(connection):
    """A4: a WS upgrade is signed as method="GET" but is not idempotent —
    replaying it yields an extra live bidirectional channel to the harness."""
    from starlette.applications import Starlette
    from starlette.routing import WebSocketRoute
    from websockets.asyncio.client import connect as ws_connect
    from websockets.exceptions import WebSocketException
    from websockets.typing import Origin

    from tests.unit.test_tunnel_sockets import server

    accepted = []

    async def harness(socket):
        accepted.append(True)
        await socket.accept()
        await socket.send_text("harness open")
        await socket.close()

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    public.update(kid="origin-1", alg="RS256")
    connection = copy.deepcopy(connection)
    connection["origin_auth"]["jwks"]["keys"] = [public]

    async with server(Starlette(routes=[WebSocketRoute("/ws", harness)])) as harness_port:
        connection["tunnel"]["harnesses"][0]["port"] = harness_port
        now = int(time.time())
        # ONE assertion, presented twice inside its 30s window — exactly what a
        # captor of a single upgrade holds. A fresh reconnect carries its own
        # jti (the Worker mints crypto.randomUUID() per request) and is unaffected.
        token = jwt.encode(
            {
                "iss": config.ORIGIN_ISSUER,
                "aud": HOST,
                "sub": "owner-1",
                "tunnel_id": "tunnel-1",
                "harness_id": "local-operator",
                "version": 2,
                "method": "GET",
                "target": "/ws",
                "body_sha256": hashlib.sha256(b"").hexdigest(),
                "iat": now,
                "exp": now + 30,
                "jti": str(uuid.uuid4()),
            },
            key,
            algorithm="RS256",
            headers={"kid": "origin-1"},
        )
        async with httpx.AsyncClient(trust_env=False) as upstream:
            gateway = Gateway(connection, upstream, mobile_password="pw")
            async with server(gateway.app()) as gateway_port:

                async def dial():
                    async with ws_connect(
                        "ws://" + HOST + "/ws",
                        host="127.0.0.1",
                        port=gateway_port,
                        proxy=None,
                        origin=Origin("https://" + HOST),
                        additional_headers={PROOF_HEADER: token},
                    ) as socket:
                        return await socket.recv()

                assert await dial() == "harness open"
                with pytest.raises(WebSocketException):
                    await dial()
    assert accepted == [True]


def test_duplicate_key_identifier_in_the_pinned_jwks_is_rejected(connection, signing_key):
    """Two keys sharing a kid make verification order-dependent; a dict
    comprehension silently lets the last row win. Refuse the whole set."""
    from local_operator.tunnels.gateway import OriginVerifier

    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    shadow = json.loads(RSAAlgorithm.to_jwk(other.public_key()))
    shadow.update(kid="origin-1", alg="RS256")
    connection["origin_auth"]["jwks"]["keys"].append(shadow)
    # config.validate_connection admits it — duplicate kid is a trust-boundary
    # ambiguity the verifier owns, not a schema violation.
    config.validate_connection(connection)
    with pytest.raises(ValueError, match="Duplicate key identifier"):
        OriginVerifier(connection["origin_auth"], Mock())


def test_the_deferral_window_is_one_number_for_the_copy_and_the_header(
    connection,
) -> None:
    """The gateway's number, the store's derived bound, and the `Retry-After` agree.

    `gateway` declares its own literal on purpose — it imports neither the store nor
    `report`, because it is the one tunnel module the desktop server must not pull on
    boot (`tests/unit/test_import_graph.py` pins that) — so the equality is asserted
    HERE rather than enforced by an import, and the sentences are asserted against
    the store's own SPELLING of the bound instead of the phrase "two minutes": a
    later edit that moves the bound (design §2.3's remedy, budget 120 s ⇒ bound
    ≥180 s) must land as a copy change, not as a test change (design round 1, D5 /
    R2; QA round 1, Q1).
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels.gateway import (
        AUTHORIZATION_DEFERRED,
        DEFERRAL_WINDOW_S,
        REFUSED,
        RELAY_DETAIL,
        TERMINAL_DETAIL,
        Gateway,
    )

    assert DEFERRAL_WINDOW_S == int(auth_store.UNCONFIRMED_SEND_TTL_S)
    window = auth_store.self_clearing_window()
    assert window == "two minutes"  # guards the assertion below from going vacuous
    for sentence in (RELAY_DETAIL[AUTHORIZATION_DEFERRED], TERMINAL_DETAIL[AUTHORIZATION_DEFERRED]):
        assert f"about {window}" in sentence

    upstream = AsyncMock()
    gateway = Gateway(connection, upstream, mobile_password="pw")
    gateway.authorized_until = 0
    gateway.note_authorization_failure(AUTHORIZATION_DEFERRED)
    assert gateway.refusal_headers() == {"Retry-After": str(DEFERRAL_WINDOW_S)}
    # No header for a refusal with no honest number to give: a withdrawal is not a
    # wait, and inventing a wait for it would be the promise the copy refuses.
    gateway.note_authorization_failure(REFUSED)
    assert gateway.refusal_headers() == {}


@pytest.mark.asyncio
async def test_the_deferral_503_tells_a_client_how_long_to_wait(connection) -> None:
    """The header on the wire, from the real app, and only for the deferral.

    The body IS the page a phone is left holding and nothing refreshes it (design
    round 1, D1; UX round 1, U3), so the response has to carry the one thing that
    lets a client wait correctly instead of guessing — and it must agree with the
    sentence, which is why it comes from one constant.
    """
    from local_operator.tunnels.gateway import (
        AUTHORIZATION_DEFERRED,
        DEFERRAL_WINDOW_S,
        REFUSED,
    )

    origin = AsyncMock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            gateway.authorized_until = 0
            gateway.note_authorization_failure(AUTHORIZATION_DEFERRED)
            deferred = await client.get("/api/sessions")
            assert deferred.status_code == 503
            assert deferred.headers["retry-after"] == str(DEFERRAL_WINDOW_S)
            assert deferred.json()["reason"] == AUTHORIZATION_DEFERRED

            gateway.note_authorization_failure(REFUSED)
            refused = await client.get("/api/sessions")
            assert refused.status_code == 503
            assert "retry-after" not in refused.headers


@pytest.mark.asyncio
async def test_the_relay_names_a_lost_network_instead_of_one_flat_refusal(connection, signing_key):
    """The response a phone gets must name the cause, not only the state.

    Field report: a computer moved onto a network that could not reach the
    control plane, the 30-second lease lapsed, and every request answered the
    same flat "tunnel authorization unavailable" that a revoked tunnel or a
    lapsed plan produces. Nothing said "this computer has no network", so the
    only remedy was to guess — and the guess on offer was to re-enroll a tunnel
    that was healthy. So the network cause and the withdrawn cause are asserted
    separately, and each is asserted not to read as the other.
    """
    from local_operator.tunnels import service

    origin = AsyncMock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            gateway.note_authorization_failure(
                service.authorization_failure_reason(httpx.ConnectError("unreachable"))
            )
            gateway.authorized_until = 0
            refused = await client.get("/api/sessions", headers={PROOF_HEADER: proof(signing_key)})
            assert refused.status_code == 503
            body = refused.json()
            # The machine-readable error is unchanged: this names the cause, it
            # does not replace a field anything already keys on.
            assert body["error"] == "tunnel authorization unavailable"
            assert body["reason"] == UNREACHABLE
            # The human sentence leads. A phone renders this body as JSON in a
            # browser with no viewer to fold it, so its reader must meet the cause
            # and the remedy before a generic string and a machine token.
            assert list(body)[0] == "detail"
            assert "network may be down" in body["detail"]

        # `lop tunnel status` reads this payload, so the cause must be on it and
        # not only on the phone's response.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()),
            base_url=f"http://127.0.0.1:{connection['gateway_port']}",
        ) as probe:
            health = (await probe.get("/_lop_tunnel/health")).json()
        assert health["ok"] is False
        assert health["reason"] == UNREACHABLE
        # No `error` key on a 200: `error` is this gateway's failure-body field
        # everywhere else, so a present one would have a client read success as
        # failure.
        assert "error" not in health

        # A reason describes the lease in force, so a successful renewal clears it
        # rather than leaving a stale cause on a working tunnel.
        gateway.authorize()
        assert gateway.unavailable_body()["reason"] == LEASE_PENDING
        # The state a phone meets most often must not send its reader to a command
        # surface it does not have, and the terminal's line must not send the
        # operator to the command that is printing it.
        assert "lop tunnel" not in RELAY_DETAIL[LEASE_PENDING]
        assert "Run lop tunnel status again shortly" in TERMINAL_DETAIL[LEASE_PENDING]

        # A withdrawn authorization must never read as a network fault: that
        # misdirection is the defect.
        gateway.revoked = True
        withdrawn = gateway.unavailable_body()
        assert withdrawn["reason"] == NOT_AUTHORIZED
        assert "network" not in withdrawn["detail"]
        # And the remedy has to be reachable from the device that was shown it.
        assert CONSOLE_URL in withdrawn["detail"]
    origin.assert_not_called()


async def _wait_for_supervisor_health(client: httpx.AsyncClient, port: int) -> dict[str, Any]:
    """Wait for startup, without confusing listener readiness with network state."""
    health: dict[str, Any] | None = None
    last_error: httpx.ConnectError | None = None
    # run() is merely scheduled by the caller: even its early bind may not have
    # happened yet. Retry only connection failures, not a bound server's read or
    # protocol errors. Bound the requests too, not just the existing 200 sleeps.
    try:
        async with asyncio.timeout(10):
            for _ in range(200):
                await asyncio.sleep(0.05)
                try:
                    reply = await client.get(f"http://127.0.0.1:{port}/_lop_tunnel/health")
                except httpx.ConnectError as failure:
                    last_error = failure
                    continue
                # A fresh local: assigning Any to the declared `dict | None` would
                # leave pyright treating it as possibly None.
                body: dict[str, Any] = reply.json()
                health = body
                if body.get("reason"):
                    return body
    except TimeoutError:
        pass
    if health is None:
        error = f"{type(last_error).__name__}: {last_error}" if last_error else "none recorded"
        pytest.fail(
            f"the gateway never answered the health readiness wait within 10 s; last error: {error}"
        )
    # A listener that answers with the wrong state must reach the caller's
    # original supervisor assertions, not be relabelled as a startup failure.
    assert health is not None
    return health


@pytest.mark.asyncio
async def test_supervisor_health_wait_retries_connection_refusal():
    attempts = 0

    def respond(request):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise httpx.ConnectError("listener has not bound", request=request)
        return httpx.Response(200, json={"ok": False, "reason": UNREACHABLE})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        health = await _wait_for_supervisor_health(client, 12345)
    assert attempts == 3
    assert health == {"ok": False, "reason": UNREACHABLE}


@pytest.mark.asyncio
async def test_supervisor_health_wait_names_the_last_refusal():
    attempts = 0

    def refuse(request):
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError(f"listener still closed, attempt {attempts}", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as client:
        with pytest.raises(pytest.fail.Exception) as failure:
            await _wait_for_supervisor_health(client, 12345)
    assert str(failure.value) == (
        "the gateway never answered the health readiness wait within 10 s; "
        f"last error: ConnectError: listener still closed, attempt {attempts}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_type",
    [httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.ConnectTimeout, httpx.ReadError],
)
async def test_supervisor_health_wait_does_not_retry_backend_errors(error_type):
    attempts = 0

    def fail(request):
        nonlocal attempts
        attempts += 1
        raise error_type("not a refused connection", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        with pytest.raises(error_type, match="not a refused connection"):
            await _wait_for_supervisor_health(client, 12345)
    assert attempts == 1


@pytest.mark.asyncio
async def test_the_supervisor_reports_a_lost_network_on_both_status_surfaces(
    tmp_path, monkeypatch, connection, signing_key
):
    """What the poller *does* with a failure, through the real supervisor.

    Classifying in a helper proves nothing on its own: poll() is the only place
    the control plane's failure is visible, and /_lop_tunnel/health is exactly
    what `lop tunnel status` prints. This runs the real listener, the real
    gateway and the real renewal loop against a control plane that answers
    /connect and then goes away — the field report's sequence — and reads both
    surfaces the operator and the phone actually have.
    """
    # A synthetic harness port, never the mobile relay's 4098: this is the one
    # test that leaves a gateway actually serving, and a regression in the refusal
    # path would otherwise send a gateway-credentialed request to the operator's
    # live daemon.
    harness_port = _synthetic_port()
    service, served, api = _service_fixture(
        tmp_path, monkeypatch, connection, harness_port, pinned_port=harness_port
    )
    monkeypatch.setattr(service, "POLL_SECONDS", 0.02)
    # The 30-second lease cliff is not what is under test; shorten it so the
    # refusal is observed rather than slept through.
    monkeypatch.setattr("local_operator.tunnels.gateway.AUTHORIZATION_LEASE_SECONDS", 0.05)

    async def control_plane(method, path, **kwargs):
        if method == "POST":
            return served
        raise httpx.ConnectError("network is unreachable")

    api.request.side_effect = control_plane

    monkeypatch.setattr(
        service.asyncio, "create_subprocess_exec", AsyncMock(return_value=_Connector())
    )
    task = asyncio.create_task(service.run())
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            health = await _wait_for_supervisor_health(client, served["gateway_port"])
            assert health.get("ok") is False, health
            assert health["reason"] == "control_plane_unreachable", health
            assert "network" in health["detail"]

            # Reached over the real listener the way the edge reaches it: loopback
            # TCP, public Host. The gateway refuses before proof verification, which
            # is the point — the phone never gets as far as its harness.
            refused = await client.get(
                f"http://127.0.0.1:{served['gateway_port']}/api/sessions",
                headers={"host": HOST, PROOF_HEADER: proof(signing_key)},
            )
            assert refused.status_code == 503
            assert refused.json()["reason"] == "control_plane_unreachable"
    finally:
        # End it the way an operator's `lop tunnel stop` does, so the supervisor is
        # not left running inside the test session.
        stopped = config.load()
        stopped["stopped"] = True
        config.save(stopped)
        assert await asyncio.wait_for(task, timeout=15) == 0


@pytest.mark.asyncio
async def test_tunnel_status_prints_the_reason_the_relay_is_refusing(
    tmp_path, monkeypatch, connection
):
    """The operator's terminal gets the same cause the phone does.

    A bare state ("stopped") names no remedy, and the remedies differ per
    cause: the network case needs no local command at all, so printing nothing
    is what sends an operator to re-enroll a healthy tunnel.
    """
    from local_operator.tunnels import cli, report

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    config.save(_stored(connection))
    api = AsyncMock()
    api.request.return_value = connection["tunnel"]
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)

    class FakeClient:
        def __init__(self, *args, **kwargs): ...

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, **kwargs):
            return httpx.Response(
                200,
                json={
                    "ok": False,
                    "connected": True,
                    "reason": UNREACHABLE,
                    # The relay's own (phone) sentence, which this surface must not
                    # print verbatim: a terminal can run the command a phone cannot.
                    "detail": RELAY_DETAIL[UNREACHABLE],
                },
            )

    # The loopback probe moved into `tunnels/report.py`, which is where the
    # shared assembly lives now: patch the module that actually owns the client.
    fake = SimpleNamespace(AsyncClient=FakeClient, HTTPError=httpx.HTTPError)
    monkeypatch.setattr(cli, "httpx", fake)
    monkeypatch.setattr(report, "httpx", fake)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    receipt = await dispatch(parser.parse_args(["tunnel", "status"]))
    # Not "stopped": the gateway answered and reported `connected: true`, so a
    # state word contradicting it would be the command arguing with its own input.
    assert "Connector: not serving" in receipt
    assert TERMINAL_DETAIL[UNREACHABLE] in receipt
    assert "no local command is needed" in receipt
    assert RELAY_DETAIL[UNREACHABLE] not in receipt


@pytest.mark.asyncio
async def test_tunnel_status_survives_a_foreign_listener_on_the_gateway_port(
    tmp_path, monkeypatch, connection
):
    """A 200 that is not a health payload must not raise out of status.

    Parsing the body before checking what it is made a stale or unrelated
    listener on the gateway port — answering 200 with `null` or a list — an
    AttributeError from a read-only status command.
    """
    from local_operator.tunnels import cli, report

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    config.save(_stored(connection))
    api = AsyncMock()
    api.request.return_value = connection["tunnel"]
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)

    class FakeClient:
        def __init__(self, *args, **kwargs): ...

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, **kwargs):
            return httpx.Response(200, json=["someone else's server"])

    # The loopback probe moved into `tunnels/report.py`, which is where the
    # shared assembly lives now: patch the module that actually owns the client.
    fake = SimpleNamespace(AsyncClient=FakeClient, HTTPError=httpx.HTTPError)
    monkeypatch.setattr(cli, "httpx", fake)
    monkeypatch.setattr(report, "httpx", fake)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    receipt = await dispatch(parser.parse_args(["tunnel", "status"]))
    assert "Connector: not serving" in receipt


async def _status_receipt_with_a_stale_credential(
    tmp_path, monkeypatch, connection, refusal: BaseException
) -> str:
    """`lop tunnel status` for a machine whose cloud read fails AND whose login must be re-checked.

    A stale access token, so the verdict has to ASK the token endpoint — without
    one the stored token is served as-is and nothing is attempted, which is the
    case these tests are not about. The cloud read fails separately, so both
    halves of the output are populated.
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "qa",
                "access": "stored-access",
                "refresh": "refresh-token",
                "expires": 1,
            },
        )
    config.save(_stored(connection, credential_id=row.id))

    async def refresh(credentials):  # noqa: ANN001 — the store's own refresh fn
        raise refusal

    monkeypatch.setattr(auth_store.AuthStore, "_refresh_fn", lambda self, provider: refresh)
    api = AsyncMock()
    api.request.side_effect = httpx.ConnectError("network is unreachable")
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    return await dispatch(parser.parse_args(["tunnel", "status"]))


@pytest.mark.asyncio
async def test_tunnel_status_separates_a_network_fault_from_an_unusable_login(
    tmp_path, monkeypatch, connection
):
    """One shared line sent both causes to /login radient — the LOGIN line tells them apart.

    They are different jobs for the operator — one is a connection, the other an
    interactive login — and the cloud read is unavailable for both, so the status
    command is the only surface that can. Since round 1 the distinction lives in
    ONE place rather than two: the CLOUD line states provenance and no cause at all
    (D7 — a refusal verdict printed by a command that had just said it could not
    read the cloud, in the vocabulary that had already answered on line 1), and
    this device's credential store answers the question the operator is asking.
    `cloud.reason` still carries the cause as data.
    """
    receipt = await _status_receipt_with_a_stale_credential(
        tmp_path, monkeypatch, connection, httpx.ConnectError("network is unreachable")
    )

    assert "Login: could not be checked (a refresh could not reach Radient)." in receipt
    assert "sign-in expired" not in receipt
    # A cached read must never read as a live one, and the line that explains it
    # states provenance rather than a cause it cannot know.
    assert "Status: active (cached — cloud read failed)" in receipt
    assert "Cloud status: unavailable — showing the record stored at the last connect." in receipt
    assert TERMINAL_DETAIL[REFUSED] not in receipt


async def _status_receipt_with_a_deferred_refresh(tmp_path, monkeypatch, connection) -> str:
    """`lop tunnel status` for a row whose refresh the store is WAITING OUT.

    The state itself is set up on the row rather than provoked through a failing
    endpoint: it is a marker an exchange left behind (see
    `auth_store.REFRESH_SEND_UNCONFIRMED_KEY`), and a live marker plus a spent
    bearer is exactly what the store defers on. The refresh fn is stubbed to a
    transport failure so that a regression here cannot reach Radient from a test.
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "qa",
                "access": "stored-access",
                "refresh": "rotating-token",
                "expires": 1,
            },
        )
        store._arm_send_marker(row.id, "rotating-token")
    config.save(_stored(connection, credential_id=row.id))

    async def refresh(credentials):  # noqa: ANN001 — the store's own refresh fn
        raise httpx.ConnectError("the refresh must never be attempted here")

    monkeypatch.setattr(auth_store.AuthStore, "_refresh_fn", lambda self, provider: refresh)
    api = AsyncMock()
    api.request.side_effect = httpx.ConnectError("network is unreachable")
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    return await dispatch(parser.parse_args(["tunnel", "status"]))


@pytest.mark.asyncio
async def test_tunnel_status_says_a_deferral_is_self_clearing(
    tmp_path, monkeypatch, connection
) -> None:
    """A state the store is waiting out is printed as that wait — and offers nothing.

    This case used to arrive as `unknown` and print "Login: could not be checked (a
    refresh could not reach Radient)", which was wrong twice: the check DID run
    (from the row, in this build) and no network had anything to do with it. It is
    the outage's own state, so the line names the state, says it is retried without
    anyone acting, and offers no sign-in — signing in for it is advice to fix
    something that is not broken — while still naming the escalation for the case it
    persists (UX round 1, U1: the window re-arms, so "nothing else is ever needed"
    is not a claim this state supports).

    The WINDOW appears exactly once on the screen, on the connector's own sentence
    (UX round 1, U2): that sentence is the one the desktop callout and the park file
    get, so it has to carry the number, and the `Login:` line repeating it printed
    the same fact twice and buried the state a reader needs.
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels import report
    from local_operator.tunnels.gateway import AUTHORIZATION_DEFERRED, TERMINAL_DETAIL

    receipt = await _status_receipt_with_a_deferred_refresh(tmp_path, monkeypatch, connection)

    login_lines = [line for line in receipt.splitlines() if line.startswith("Login:")]
    assert len(login_lines) == 1, receipt
    assert "refresh deferred" in login_lines[0]
    assert "sign in again only if it persists" in login_lines[0], "the escalation is named"
    assert "sign-in expired" not in login_lines[0]
    assert "could not be checked" not in login_lines[0]
    assert "nothing else" not in login_lines[0] and "needed" not in login_lines[0]
    assert "run lop login radient" not in receipt, "a self-clearing state offers no command"
    assert "sign-in expired" not in receipt
    window = auth_store.self_clearing_window()
    assert receipt.count(f"about {window}") == 1, "the window is stated once, on the connector row"
    assert f"about {window}" in TERMINAL_DETAIL[AUTHORIZATION_DEFERRED]

    # ...and `remedy()` returns None for it for free, because it only ever offers
    # the command for `login_required` — asserted rather than assumed, since it is
    # what the desktop renders as a callout.
    assert report.remedy({"stopped": False}, {"remedy": None}, {"state": "deferred"}) is None


@pytest.mark.asyncio
async def test_the_deferral_window_is_printed_once_when_the_gateway_answered(
    tmp_path, monkeypatch, connection
) -> None:
    """With a gateway detail on screen the window lives there, not on the `Login:` line.

    Both branches exist because the screen genuinely varies: a gateway that answered
    prints the connector's own sentence, which carries the window (the desktop callout
    and the park file get that sentence and nothing else), while a STOPPED tunnel
    prints no detail at all and the `Login:` line is the only carrier left. In both,
    the window appears exactly once — the duplication UX round 1 (U2) found was one
    fact printed on two rows — and a changed bound moves whichever copy is on screen.
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels import cli, report
    from local_operator.tunnels.gateway import AUTHORIZATION_DEFERRED, TERMINAL_DETAIL

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "qa",
                "access": "stored-access",
                "refresh": "rotating-token",
                "expires": 1,
            },
        )
        store._arm_send_marker(row.id, "rotating-token")
    config.save(_stored(connection, credential_id=row.id))

    async def refresh(credentials):  # noqa: ANN001 — the store's own refresh fn
        raise httpx.ConnectError("the refresh must never be attempted here")

    monkeypatch.setattr(auth_store.AuthStore, "_refresh_fn", lambda self, provider: refresh)

    class FakeClient:
        def __init__(self, *args, **kwargs): ...

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, **kwargs):
            # A gateway that answered, refusing for the deferral's own reason.
            return httpx.Response(
                200,
                json={
                    "ok": False,
                    "connected": True,
                    "reason": AUTHORIZATION_DEFERRED,
                    "detail": TERMINAL_DETAIL[AUTHORIZATION_DEFERRED],
                },
            )

    fake = SimpleNamespace(AsyncClient=FakeClient, HTTPError=httpx.HTTPError)
    monkeypatch.setattr(cli, "httpx", fake)
    monkeypatch.setattr(report, "httpx", fake)
    api = AsyncMock()
    api.request.side_effect = httpx.ConnectError("network is unreachable")
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)

    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    receipt = await dispatch(parser.parse_args(["tunnel", "status"]))

    window = self_clearing_window()
    assert f"about {window}" in TERMINAL_DETAIL[AUTHORIZATION_DEFERRED]
    assert receipt.count(f"about {window}") == 1, receipt
    login_lines = [line for line in receipt.splitlines() if line.startswith("Login:")]
    assert login_lines == ["Login: refresh deferred — retried automatically."], receipt
    assert TERMINAL_DETAIL[AUTHORIZATION_DEFERRED] in receipt, "the sentence, on the connector row"


def test_a_deferral_keeps_the_retry_and_its_log_line_blames_no_login(
    tmp_path, monkeypatch, connection, capsys
):
    """The retrying-exit line, through the real `main()`, for the deferral (QA R1 Q2).

    The reason code was already the deferral's; the trailing sentence was `api.py`'s
    shared "could not be refreshed" literal, which blamed the login on the one line a
    support thread reads — and contradicted the sentence the same screen prints above
    it. This drives the process launchd actually executes (`main()`, synchronous) with
    the real chain that produces the state, so the line asserted here is the line the
    log file gets.
    """
    from local_operator.tunnels import service
    from local_operator.tunnels.gateway import AUTHORIZATION_DEFERRED, TERMINAL_DETAIL

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(service, "cloudflared_binary", lambda *_: "/trusted/cloudflared")
    config.save(_stored(connection, gateway_port=_free_port()))
    api = AsyncMock()
    api.request.side_effect = _deferral_from_an_unsettled_exchange()
    monkeypatch.setattr(service, "RadientTunnels", lambda *args: api)

    assert service.main() == 1, "a self-clearing state keeps the 10-second retry"
    assert state.read() is None, "a deferral must never park a connector"
    logged = capsys.readouterr().out
    assert f"reason={AUTHORIZATION_DEFERRED}" in logged
    assert TERMINAL_DETAIL[AUTHORIZATION_DEFERRED] in logged
    assert "could not be refreshed" not in logged, "the shared literal blamed the login"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "detail", "expected"),
    [
        # The deferral's own reason: the row above already states the window and the
        # escalation, so the Login line carries the state alone.
        (AUTHORIZATION_DEFERRED, TERMINAL_DETAIL[AUTHORIZATION_DEFERRED], "retried automatically"),
        # THE DISCRIMINATING CASE (agent review round 2, R4): the same reason with a
        # detail that does NOT contain the window still takes the short line — the old
        # `window in connector["detail"]` form fails here, which is how the prose
        # coupling is kept from coming back.
        (
            AUTHORIZATION_DEFERRED,
            "a connector detail with no window in it",
            "retried automatically",
        ),
        # Every other shape this surface can print from: no other reason means the
        # window is already on screen, so the Login line has to carry it.
        (UNREACHABLE, TERMINAL_DETAIL[UNREACHABLE], "clears by itself"),
        (REFUSED, TERMINAL_DETAIL[REFUSED], "clears by itself"),
        # No terminal entry for this one, so the probe falls back to the relay sentence —
        # which is what the CLI really prints for it (and it carries no window either).
        (NOT_AUTHORIZED, RELAY_DETAIL[NOT_AUTHORIZED], "clears by itself"),
        (LEASE_PENDING, TERMINAL_DETAIL[LEASE_PENDING], "clears by itself"),
        (LOGIN_REQUIRED, TERMINAL_DETAIL[LOGIN_REQUIRED], "clears by itself"),
        # A STOPPED tunnel, and a gateway that never answered: no reason and no detail,
        # so there is no row above and this line is the only carrier left.
        ("", "", "clears by itself"),
    ],
)
async def test_the_deferred_login_line_is_selected_by_the_reason_code(
    tmp_path, monkeypatch, connection, reason: str, detail: str, expected: str
) -> None:
    """Which deferral line prints is a REASON-CODE decision, not a prose match (R4).

    `_status_text` deduplicates the self-clearing window: the connector's own sentence
    carries it, so the `Login:` line repeats it only when nothing above did. That
    "nothing above" was decided by searching the rendered sentence for the window's
    text, which made a copy edit capable of silently flipping which line a user sees.
    This pins the pairing reason -> line for every shape the surface can produce, and
    the second case pins it against the substring form directly.

    The payloads are synthesized rather than fetched, deliberately: the question here
    is which line a given (reason, detail, verdict) produces, and a real gateway can
    only produce the deferral reason WITH the deferral sentence — it cannot build the
    case that discriminates. The real gateway path is covered by
    `test_the_deferral_window_is_printed_once_when_the_gateway_answered`.
    """
    from local_operator.tunnels import cli, report

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    config.save(_stored(connection, credential_id=1))
    api = AsyncMock()
    api.request.side_effect = httpx.ConnectError("network is unreachable")
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)

    async def connector_state(value):  # noqa: ANN001 — the probe's own signature
        return {
            "state": "not serving" if reason else "stopped",
            "reason": reason,
            "detail": detail,
            "since": None,
            "remedy": None,
        }

    async def login_verdict(value):  # noqa: ANN001
        # The state the whole branch is about, held constant while the connector varies.
        return {"credential_id": 1, "state": "deferred"}

    monkeypatch.setattr(report, "connector_state", connector_state)
    monkeypatch.setattr(report, "login_verdict", login_verdict)

    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    receipt = await dispatch(parser.parse_args(["tunnel", "status"]))
    login_lines = [line for line in receipt.splitlines() if line.startswith("Login:")]
    assert len(login_lines) == 1, receipt
    assert expected in login_lines[0], receipt
    assert "sign-in expired" not in login_lines[0]
    assert "could not be checked" not in login_lines[0]
    if reason != AUTHORIZATION_DEFERRED:
        assert f"about {self_clearing_window()}" in login_lines[0], "the only carrier"
        assert "sign in again only if it persists" in login_lines[0], "the escalation"


@pytest.mark.asyncio
async def test_tunnel_status_reports_a_deferral_in_the_machine_shape_too(
    tmp_path, monkeypatch, connection
) -> None:
    """The JSON surface carries the state and no remedy, so the desktop can tell
    "wait this out" from "sign in" without parsing a sentence."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    await _status_receipt_with_a_deferred_refresh(tmp_path, monkeypatch, connection)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    payload = json.loads(await dispatch(parser.parse_args(["tunnel", "status", "--json"])))

    assert payload["login"] == {
        "credential_id": config.load()["credential_id"],
        "state": "deferred",
    }
    assert payload["remedy"] is None


@pytest.mark.asyncio
async def test_a_memoised_verdict_cannot_mask_a_deferral(tmp_path, monkeypatch, connection) -> None:
    """A marker write does not move `updated_at`, so the memo must not answer for it.

    `report._verdict_key` is the row's write stamp, and a send-marker write is
    deliberately stamp-free (`_update_payload(..., moves_write_stamp=False)`), so a
    verdict memoised BEFORE a marker appeared shares its key with the deferral that
    marker now describes. Reading the deferral out of the row ahead of the memo is
    what keeps that from masking it — this is the test that fails if the early
    return is folded back into the memo, which is the shape the same `unknown`
    answer used to have for a whole `VERDICT_TTL_S`.

    The first call's failure is a post-send one on purpose: it leaves the marker
    armed, which is the state a memo composed in that window would have to describe.
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels import report

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "qa",
                "access": "stale-access",
                "refresh": "rotating-token",
                "expires": 1,
            },
        )
    config.save(_stored(connection, credential_id=row.id))

    async def post_send(credentials):  # noqa: ANN001 — the store's own refresh fn
        raise httpx.ReadTimeout("the request was written and no answer came back")

    monkeypatch.setattr(auth_store.AuthStore, "_refresh_fn", lambda self, provider: post_send)

    first = await report.login_verdict({"credential_id": row.id})
    assert first["state"] == "unknown", "the first call's own result, not the row's state"
    # The unsuccessful exchange left its marker behind, and the row is now deferred
    # while its write stamp — the memo's key — is unchanged.
    with closing(AuthStore()) as store:
        assert store.refresh_deferred(row.id) is True

    second = await report.login_verdict({"credential_id": row.id})
    assert second == {"credential_id": row.id, "state": "deferred"}


@pytest.mark.asyncio
async def test_a_bounded_login_check_leaves_the_exchange_and_its_lease_alone(
    tmp_path, monkeypatch, connection
) -> None:
    """The read that gives up must not cancel the exchange, nor free its lease.

    `login_verdict` is the caller this PR is about, so it is driven HERE rather
    than through a hand-made bounded caller: the regression to look for is the
    `wait_for` around the exchange itself, and it is this test that fails when that
    shape comes back (measured by re-applying it). The lease half is asserted from a
    SECOND store on the same database, which is what a peer process would see — the
    caller-side `_release_refresh_lease` that this PR deletes cannot fail here,
    because it is inert against the supervisor's holder (that inertness is asserted
    directly in `test_auth_store.py`), and a test that claimed otherwise would be
    describing a line rather than a property. What a peer must not be able to do
    while the POST is on the wire is take that lease: presenting the same refresh
    token twice concurrently is the reuse-detection POST that revokes the family.
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels import report

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    # Only the WAIT is shortened; the exchange is gated on an event below, so it
    # cannot complete early whatever this bound is.
    monkeypatch.setattr(report, "REFRESH_WAIT_S", 0.25)
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "qa",
                "access": "stale-access",
                "refresh": "rotating-token",
                "expires": 1,
            },
        )
    config.save(_stored(connection, credential_id=row.id))

    entered = asyncio.Event()
    release = asyncio.Event()

    async def stalling(credentials):  # noqa: ANN001 — the store's own refresh fn
        entered.set()
        await release.wait()
        return {"access": "fresh-access", "refresh": "rotated", "expires": 4_000_000_000}

    monkeypatch.setattr(auth_store.AuthStore, "_refresh_fn", lambda self, provider: stalling)

    verdict = await report.login_verdict({"credential_id": row.id})
    await asyncio.wait_for(entered.wait(), 5)
    # The caller reported the bound it hit, not a verdict about the login...
    assert verdict == {"credential_id": row.id, "state": "unknown"}

    # ...and the exchange it stopped waiting for is still on the wire, holding the
    # lease and the marker, which is all a peer needs to be told to wait.
    with closing(AuthStore()) as peer:
        assert peer._try_refresh_lease(row.id) is False, "the lease was freed under it"
        assert peer.send_unconfirmed(row.id, "rotating-token") is True

    # Let it finish: the exchange's own exit resolves the row (rotation persisted)
    # and is the only thing that releases the lease.
    release.set()
    awaited = list(auth_store._DETACHED_REFRESHES)
    assert awaited, "the supervisor holds no reference to the exchange it started"
    await asyncio.gather(*awaited, return_exceptions=True)
    with closing(AuthStore()) as store:
        settled = store.get_credential(row.id)
        assert settled is not None
        assert settled.data.get("access") == "fresh-access"
        assert settled.data.get("refresh") == "rotated"
        assert auth_store.REFRESH_SEND_UNCONFIRMED_KEY not in settled.data


@pytest.mark.asyncio
async def test_an_abandoned_exchange_that_fails_logs_nothing_at_the_loop(
    tmp_path, monkeypatch, connection
) -> None:
    """The shipped bound leaves the exchange alone — and SILENTLY so.

    The obvious spelling, ``wait_for(asyncio.shield(task), bound)``, is the same
    intent one stdlib layer up and costs a loop-level error on Python 3.14: when the
    outer future is cancelled, `shield` installs a callback that reports the inner
    task's later failure as "AuthStoreError exception in shielded future", with a
    traceback, through the loop's exception handler (measured on 3.14.3: shield ⇒ 1
    loop-level error, `asyncio.wait` ⇒ 0). That fires on this change's ORDINARY
    path — a 5xx, a stalled read, an answer that never arrived — so what a reader of
    the connector's or the desktop server's log would find during the outage is a
    crash that never happened. `asyncio.wait` bounds the wait, leaves the task
    uncancelled, and reports nothing; this test records the loop's own exception
    handler and holds it to that.
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels import report

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(report, "REFRESH_WAIT_S", 0.25)
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "qa",
                "access": "stale-access",
                "refresh": "rotating-token",
                "expires": 1,
            },
        )
    config.save(_stored(connection, credential_id=row.id))

    entered = asyncio.Event()
    release = asyncio.Event()

    async def failing(credentials):  # noqa: ANN001 — the store's own refresh fn
        entered.set()
        await release.wait()
        raise httpx.ConnectError("the exchange fails after the caller walked away")

    monkeypatch.setattr(auth_store.AuthStore, "_refresh_fn", lambda self, provider: failing)

    loop = asyncio.get_running_loop()
    reported: list[str] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context["message"]))
    try:
        verdict = await report.login_verdict({"credential_id": row.id})
        await asyncio.wait_for(entered.wait(), 5)
        assert verdict == {"credential_id": row.id, "state": "unknown"}
        release.set()
        pending = list(auth_store._DETACHED_REFRESHES)
        assert pending, "the exchange was not supervised"
        # The exchange's failure lands here, with the caller long gone.
        await asyncio.gather(*pending, return_exceptions=True)
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)

    assert reported == [], f"the abandoned exchange logged at the loop level: {reported}"


@pytest.mark.asyncio
async def test_tunnel_status_names_a_refused_grant_as_a_dead_login(
    tmp_path, monkeypatch, connection
):
    """The other half of the same split: the grant itself was refused.

    The incident's own prose body (not an RFC 6749 code), through the shared
    raiser, so this is the answer Radient really gives for a revoked refresh
    token — and it has to arrive as "sign-in expired", which is the one reading
    that tells the operator to do something.
    """
    receipt = await _status_receipt_with_a_stale_credential(
        tmp_path, monkeypatch, connection, _refusal_from_a_dead_grant()
    )

    assert "Login: sign-in expired — run lop login radient" in receipt
    assert "could not be checked" not in receipt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stale,reply,expected",
    [
        # Stale token, and the refresh cannot reach the token endpoint: the
        # computer's network.
        (True, None, UNREACHABLE),
        # A usable token and an answer from Radient that refuses the request.
        (False, httpx.Response(401, json={"error": "invalid_token"}), REFUSED),
    ],
)
async def test_the_real_connector_client_classifies_its_own_failures(
    tmp_path, monkeypatch, connection, stale, reply, expected
):
    """The split is only real if the real client raises what it assumes.

    `authorization_failure_reason` reads exception types, so handing it a
    hand-made httpx error proves nothing about the tunnel client — and the case
    that first shipped broken was the refresh one: AuthStore wraps a transport
    failure to the token endpoint in an `AuthStoreError`, so the cause has to be
    read off the chain. This drives a real `RadientTunnels.request` through the
    real AuthStore and classifies whatever actually comes out.
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels import service
    from local_operator.tunnels.api import RadientTunnels

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        credentials: dict[str, Any] = {
            "type": "oauth",
            "account_id": "only",
            "access": "stored-access",
            "refresh": "refresh-token",
        }
        if stale:
            # A past expiry forces the refresh path an offline machine takes;
            # without one the stored access token is used as-is and no refresh is
            # attempted at all.
            credentials["expires"] = 1
        row = store.upsert_credential("radient", credentials)

    async def refresh(*args, **kwargs):
        raise httpx.ConnectError("network is unreachable")

    monkeypatch.setattr(auth_store.AuthStore, "_refresh_fn", lambda self, provider: refresh)

    reached: list[str] = []

    def responder(request: httpx.Request) -> httpx.Response:
        reached.append(request.url.path)
        assert reply is not None, "the tunnel API is unreachable when the refresh failed"
        return reply

    async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as client:
        with pytest.raises(ValueError) as failure:
            await RadientTunnels(row.id, client).request("GET")

    assert service.authorization_failure_reason(failure.value) == expected
    if stale:
        # Nothing reached the tunnel API: the failure was in reaching Radient at
        # all, which is the entire distinction. A message blaming the login is
        # what sent an offline computer to /login radient.
        assert reached == []
        assert "log in again" not in str(failure.value)


def test_a_short_lived_cli_loop_cancels_the_exchange_and_the_marker_is_bounded(
    tmp_path, monkeypatch, connection, capsys
) -> None:
    """The CLI's own shape: the loop dies with the command, and the marker is bounded.

    `lop tunnel status` runs under `asyncio.run` (`tunnels/cli.py`), so a caller that
    gave up at its bound leaves a PENDING exchange that the loop's teardown cancels.
    That is not the defect this PR removed, and not a bug to engineer around (agent
    review round 1, R1; design §6.1): a cancelled POST cannot land, no drain can
    complete a request whose process is gone, and draining here would put the measured
    30.9 s poll latency back. What this test pins is the CONSEQUENCE, so it is recorded
    rather than assumed:

    * the marker is armed and COMPLETE (`shape: unknown`) — the row is honest about an
      exchange that was on the wire when the process ended;
    * the lease is NOT leaked (a cancelled exchange still runs its own `finally`);
    * the store closes cleanly — no "cannot operate on a closed database" and no
      unretrieved-task noise on the way out;
    * the next caller reports `deferred` and does not post again;
    * the derived bound is what ends it: past it, the marker is not believed.

    The refresh fn never returns, so what ends the exchange is the loop and not a
    clock. The row assertions are the real proof that nothing half-wrote: an
    unrotated `refresh` plus a complete marker cannot come from a store that was
    closed underneath a live exchange.
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels import cli, report

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(report, "REFRESH_WAIT_S", 0.25)
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "qa",
                "access": "stale-access",
                "refresh": "rotating-token",
                "expires": 1,
            },
        )
    config.save(_stored(connection, credential_id=row.id))

    posts: list[str] = []

    async def never_answers(credentials):  # noqa: ANN001 — the store's own refresh fn
        posts.append(str(credentials.get("refresh")))
        await asyncio.Event().wait()  # only the loop's teardown can end this

    monkeypatch.setattr(auth_store.AuthStore, "_refresh_fn", lambda self, provider: never_answers)
    # The cloud read too: the real client would run its own (unbounded) refresh and hold
    # this test on the store's 60 s per-operation budget, and a test must not build a real
    # client toward the real API in the first place (the helper above stubs it for the
    # same two reasons).
    api = AsyncMock()
    api.request.side_effect = httpx.ConnectError("network is unreachable")
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)

    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    # The CLI's real shape: one command per loop, and the loop dies with the command.
    first = asyncio.run(dispatch(parser.parse_args(["tunnel", "status"])))
    assert "Login: could not be checked" in first, "this caller's own bounded verdict"
    assert posts == ["rotating-token"], "the POST was on the wire when the loop went"
    assert auth_store._DETACHED_REFRESHES == set(), "the cancelled exchange was retired"

    captured = capsys.readouterr()
    assert "closed database" not in captured.err + captured.out
    assert "never retrieved" not in captured.err

    with closing(AuthStore()) as store:
        now = store.get_credential(row.id)
        assert now is not None
        marker = now.data.get(auth_store.REFRESH_SEND_UNCONFIRMED_KEY)
        assert isinstance(marker, dict), "no marker for a send that was on the wire"
        assert marker["shape"] == auth_store.SEND_SHAPE_UNKNOWN
        assert now.data.get("refresh") == "rotating-token", "a cancelled POST cannot rotate"
        # `<= bound`, measured on the row rather than asserted of the constant.
        assert store._now_ms() - marker["at"] <= auth_store.UNCONFIRMED_SEND_TTL_S * 1000
        assert store.refresh_deferred(row.id) is True
        assert store._conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    # The lease is free: a cancelled exchange still runs its own `finally` — and the probe
    # is closed on its way out, because a bare `AuthStore()` inside an assertion held a
    # sqlite connection open for the rest of the session and took a real lease as a side
    # effect of an `assert` (agent review round 2, R5).
    with closing(AuthStore()) as probe:
        assert probe._try_refresh_lease(row.id) is True

    second = asyncio.run(dispatch(parser.parse_args(["tunnel", "status"])))
    assert "Login: refresh deferred" in second
    assert posts == ["rotating-token"], "the deferral was read from the row, not re-posted"

    # The bound is what ends it: past it, the marker is no longer believed.
    real_now = AuthStore._now_ms
    expired_after = int(auth_store.UNCONFIRMED_SEND_TTL_S * 1000) + 1_000
    monkeypatch.setattr(AuthStore, "_now_ms", staticmethod(lambda: real_now() + expired_after))
    with closing(AuthStore()) as store:
        assert store.refresh_deferred(row.id) is False


@pytest.mark.asyncio
async def test_a_deferred_refresh_is_reported_as_a_deferral_not_an_expired_login(
    tmp_path, monkeypatch, connection
):
    """A store that will not present the token yet is not a login that has expired.

    This is the phone's own sentence. `RadientTunnels.request` raises ONE `ValueError`
    for every refresh failure it cannot name itself, so the distinction has to be read
    off the chain, and the real client is what raises it here — a hand-made chain
    would prove nothing about what the connector actually sees.

    The row is set up in the state the store DEFERS on rather than failing an
    endpoint: a live in-doubt marker for the token it holds, and a bearer that is
    spent. That is the outage's shape (the marker is armed before a POST, so the
    state survives a process that died mid-exchange), and the reason it deserves its
    own answer is that nothing about the login has changed.
    """
    from local_operator.providers import auth_store
    from local_operator.tunnels import gateway, service
    from local_operator.tunnels.api import RadientTunnels
    from local_operator.tunnels.gateway import AUTHORIZATION_DEFERRED, REFUSED

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "only",
                "access": "stored-access",
                "refresh": "rotating-token",
                "expires": 1,
            },
        )
        store._arm_send_marker(row.id, "rotating-token")

    reached: list[str] = []

    def responder(request: httpx.Request) -> httpx.Response:
        reached.append(request.url.path)
        return httpx.Response(200, json={"result": {}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as client:
        with pytest.raises(ValueError) as failure:
            await RadientTunnels(row.id, client).request("GET")

    # The store's own verdict is in the CHAIN, which is where every classifier here
    # reads it — the prose is deliberately the same for every refresh failure.
    assert isinstance(failure.value.__cause__, auth_store.RefreshUnconfirmedError)
    assert reached == [], "a deferred refresh must not reach the tunnel API"

    assert service.authorization_failure_reason(failure.value) == AUTHORIZATION_DEFERRED
    verdict = service.classify_failure(failure.value)
    assert verdict.kind not in service.PARKING_KINDS, "a self-clearing state must not park"
    assert verdict.kind == "transient"
    assert verdict.reason == AUTHORIZATION_DEFERRED

    # What the copy may and may not say, on both surfaces: no command (this
    # sentence travels to readers that cannot run one), no expired login, no
    # billing, and the self-clearing window named. `REFUSED` is asserted alongside
    # as the contrast — it is the sentence a phone used to render for this state.
    #
    # Two things round 1 added, both about what the sentence may still NOT say: an
    # ABSOLUTE that only one deferral is true for ("nothing here needs signing in
    # again" / "no local command is needed" — UX U1: the marker is armed before every
    # POST, so a repeating stall re-arms a fresh window), and a promise that the
    # reader's page will change on its own (design D1: this body IS the page). The
    # escalation is asserted instead, because the store's own two messages carry one.
    from local_operator.providers.auth_store import self_clearing_window

    relay = gateway.RELAY_DETAIL[AUTHORIZATION_DEFERRED]
    terminal = gateway.TERMINAL_DETAIL[AUTHORIZATION_DEFERRED]
    for sentence in (relay, terminal):
        assert "lop " not in sentence
        assert "/login" not in sentence
        assert "billing" not in sentence
        assert "expired" not in sentence
        assert f"about {self_clearing_window()}" in sentence, "the window, derived"
        assert "sign in again" in sentence, "the escalation for the persisting case"
        assert "nothing here" not in sentence and "no local command" not in sentence
    assert "reload this page" in relay, "the phone's own action: nothing refreshes it"
    assert "persists" in terminal, "the terminal's escalation, command-free"
    assert "expired" in gateway.RELAY_DETAIL[REFUSED], "the contrast this copy exists for"
    assert gateway.TERMINAL_REMEDY[AUTHORIZATION_DEFERRED] == "lop tunnel status"
    assert "sign-in refresh" in gateway.REASON_LABEL[AUTHORIZATION_DEFERRED]
    # A code with a `RELAY_DETAIL` entry is one a phone can be handed, so the
    # vocabulary must also have a terminal sentence and a label for it.
    assert gateway.REASON_LABEL[AUTHORIZATION_DEFERRED] != AUTHORIZATION_DEFERRED

    # The retrying-exit LOG LINE, which is the one a support thread reads (QA round
    # 1, Q2): the reason code is this module's, and the trailing sentence must not be
    # `api.py`'s shared "could not be refreshed" literal — that blames the login for
    # a wait and contradicts the sentence the same screen prints above it.
    retry = service._retry_detail(verdict, failure.value)
    assert retry == gateway.TERMINAL_DETAIL[AUTHORIZATION_DEFERRED]
    assert "could not be refreshed" not in retry
    assert "login" not in retry.lower(), "the word the shared literal blames it with"
    # ...and every OTHER kind still carries the failure's own text, which is the
    # transport detail an operator debugs with.
    assert service._retry_detail(service.Failure("transient", REFUSED, "x"), failure.value) == str(
        failure.value
    )


@pytest.mark.asyncio
async def test_a_dead_poller_restarts_the_unit_instead_of_serving_a_stale_lease(
    tmp_path, monkeypatch, connection
):
    """A poller that dies must not leave a gateway that keeps answering.

    The escape is pre-existing — an exception outside (ValueError, httpx) ends the
    poll task silently — but naming the refusal is what makes it dangerous: the
    gateway would report `authorization_lease_pending`, a state whose own copy
    promises it clears itself in seconds, for as long as the process lived. `run()`
    returning 1 is what tells the supervisor to restart the unit.
    """
    port = _synthetic_port()
    service, served, api = _service_fixture(
        tmp_path, monkeypatch, connection, port, pinned_port=port
    )

    async def control_plane(method, path, **kwargs):
        if method == "POST":
            return served
        raise sqlite3.OperationalError("database is locked")

    api.request.side_effect = control_plane
    monkeypatch.setattr(
        service.asyncio, "create_subprocess_exec", AsyncMock(return_value=_Connector())
    )
    assert await asyncio.wait_for(asyncio.create_task(service.run()), timeout=15) == 1


# ---------------------------------------------------------------------------
# A dead login PARKS the connector instead of restarting it forever
# ---------------------------------------------------------------------------

#: The body the operator's own token endpoint returned for a revoked refresh
#: token, verbatim from the incident. Prose in the `error` field rather than an
#: RFC 6749 code -- the shape every code-only rule reads as retryable.
RADIENT_PROSE_REFUSAL = '{"error": "Token refresh failed: refresh token is expired or revoked"}'


def _free_port() -> int:
    with closing(socket.socket()) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _dead_grant_service(tmp_path, monkeypatch, connection, *, stopped: bool = False):
    """A connector whose Radient refresh is refused by the REAL provider flow.

    Returns `(service, credential_id)`. The refresh POSTs to a stub token
    endpoint that answers the incident's own 401, so `main()` classifies the
    failure the operator's machine actually produced rather than a hand-made
    exception shaped like it — the distinction the earlier round of this work
    (M1) had to be fixed for once already.
    """
    from local_operator.providers import auth_store
    from local_operator.providers.oauth.radient import refresh_radient_token
    from local_operator.tunnels import service

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(service, "cloudflared_binary", lambda *_: "/trusted/cloudflared")
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "qa",
                "access": "stale-access",
                "refresh": "revoked-refresh",
                # A past expiry is what makes the store refresh at all: without
                # one the stored token is served as-is and nothing is refused.
                "expires": 1,
            },
        )
    stored = _stored(connection, credential_id=row.id, gateway_port=_free_port())
    stored["stopped"] = stopped
    config.save(stored)

    async def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=RADIENT_PROSE_REFUSAL)

    async def refresh(credentials):
        async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as client:
            return await refresh_radient_token(credentials, http_client=client)

    monkeypatch.setattr(auth_store.AuthStore, "_refresh_fn", lambda self, provider: refresh)
    return service, row.id


def test_classify_failure_places_every_failure_on_the_retry_or_stop_side() -> None:
    """The one decision this change makes, in one table.

    A retry can only help where the fault is remote and temporary; everything a
    person has to act on parks. The `transient` default is deliberate and
    asymmetric — parking WITHDRAWS remote access — so an unclear failure keeps
    today's retrying behaviour.
    """
    from local_operator.providers.auth_store import CredentialInvalidError
    from local_operator.tunnels import service
    from local_operator.tunnels.errors import (
        LocalPrerequisite,
        LoginRequired,
        ReenrolmentRequired,
    )

    cases = [
        ("terminal_login", LoginRequired("login unavailable"), LOGIN_REQUIRED),
        ("terminal_login", CredentialInvalidError("grant is dead"), LOGIN_REQUIRED),
        ("terminal_config", LocalPrerequisite("Install cloudflared"), "local_prerequisite"),
        (
            "terminal_remote",
            ReenrolmentRequired("Gateway port changed in the console."),
            "reenrolment_required",
        ),
        ("transient", httpx.ConnectTimeout("no answer"), UNREACHABLE),
        (
            "transient",
            ValueError("Tunnel disabled or billing suspended."),
            REFUSED,
        ),
        ("transient", sqlite3.OperationalError("database is locked"), REFUSED),
    ]
    for kind, failure, reason in cases:
        verdict = service.classify_failure(failure)
        assert verdict.kind == kind, failure
        assert verdict.reason == reason, failure
    # A dead grant is recognised even when a wrapper is the outermost type:
    # `tunnels/api.py` raises `LoginRequired` for it, and this is the chain.
    try:
        raise ValueError("The tunnel's Radient login could not be refreshed.") from (
            CredentialInvalidError("grant is dead")
        )
    except ValueError as wrapped:
        assert service.classify_failure(wrapped).kind == "terminal_login"
    # A transport fault outranks a dead grant: a refresh that could not REACH
    # the endpoint has not been told anything about the grant.
    try:
        try:
            raise httpx.ConnectError("network is unreachable")
        except httpx.ConnectError as transport:
            raise CredentialInvalidError("ambiguous") from transport
    except CredentialInvalidError as both:
        assert service.classify_failure(both).kind == "transient"


def test_a_real_radient_prose_refusal_parks_instead_of_looping(
    tmp_path, monkeypatch, connection, capsys
):
    """The incident, at the supervised entry point.

    Before: this failure printed the same sentence and returned 1, and launchd's
    `KeepAlive{SuccessfulExit:false}` restarted the connector every 10 seconds
    (measured: 870 identical lines, `runs = 633`). The assertions that matter
    are the exit code — 0 is the only value both supervisors honour as "do not
    retry me" — and the state file, because the phone and every terminal read
    the park from there.
    """
    service, credential = _dead_grant_service(tmp_path, monkeypatch, connection)

    # SYNCHRONOUS, and `main()` rather than `run()`: main() is what launchd
    # executes, and it owns the event loop whose exit code the supervisor reads.
    assert service.main() == 0

    logged = capsys.readouterr().out
    assert "connector parked reason=login_required" in logged
    # Timestamped and self-describing: the incident's 870 lines carried neither
    # a time nor which process authored them.
    assert datetime.date.today().isoformat() in logged[:32]
    assert "local_operator.tunnels.service" in logged
    # The remedy sentence comes from the vocabulary the phone's 503 uses, so one
    # cause cannot be worded two ways.
    assert TERMINAL_DETAIL[LOGIN_REQUIRED] in logged
    # Redaction: the provider's body never reaches the log, only its class.
    assert "refresh token is expired or revoked" not in logged

    parked = state.read()
    assert parked is not None
    assert parked["state"] == "parked"
    assert parked["reason"] == LOGIN_REQUIRED
    assert parked["credential_id"] == credential
    assert parked["attempts"] == 1
    assert parked["remedy"]["command"] == "lop login radient"
    assert parked["remedy"]["url"] == CONSOLE_URL


def test_a_transient_failure_keeps_the_retry_and_records_no_park(
    tmp_path, monkeypatch, connection, capsys
):
    """The other half of the split, and the reason it is not "park everything".

    A network fault clears itself at the supervisor's documented 10-second
    floor, so it must keep exiting 1 — and it must NOT write a park, because
    every surface reads a park as "a person is needed here".
    """
    from local_operator.tunnels import service

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(service, "cloudflared_binary", lambda *_: "/trusted/cloudflared")
    config.save(_stored(connection, gateway_port=_free_port()))
    api = AsyncMock()
    api.request.side_effect = _refusal_from_an_unreachable_control_plane()
    monkeypatch.setattr(service, "RadientTunnels", lambda *args: api)
    # An OLD park, from before the login was fixed. Exiting 1 says the connector
    # is retrying, so it is not parked any more: leaving this file behind would
    # have every surface nagging about a login for a machine that is already
    # trying on its own.
    state.mark_parked(reason=LOGIN_REQUIRED, detail="dead grant", credential_id=7)

    assert service.main() == 1
    assert state.read() is None, "a retrying connector is not a parked one"
    logged = capsys.readouterr().out
    assert "reason=control_plane_unreachable" in logged
    assert "park withdrawn (the connector is retrying)" in logged


def test_a_park_is_private_and_announced_once_per_transition(tmp_path, monkeypatch) -> None:
    """The rate limit lives in the state file, because the process is what a
    restart loop throws away — and the file it lands in is 0600 inside 0700."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    assert state.mark_parked(reason=LOGIN_REQUIRED, detail="first", now=1_000) is True
    # A repeat of the same cause is not news. This is what stops a supervisor
    # that does reload the unit from refilling the log: 870 lines is the defect.
    assert state.mark_parked(reason=LOGIN_REQUIRED, detail="first", now=1_001) is False
    # …until the heartbeat terms elapse, so a long-lived park still shows a
    # recent line rather than going silent for hours.
    assert state.mark_parked(reason=LOGIN_REQUIRED, detail="first", now=1_000 + 900) is True
    record = state.read()
    assert record is not None
    assert record["attempts"] == 3
    assert record["first_at"] == 1_000, "the park's own age survives re-stating it"
    assert record["logged_at"] == 1_900

    # The attempts term is independent of the clock.
    for step in range(2, 51):
        state.mark_parked(reason=LOGIN_REQUIRED, detail="first", now=1_900 + step)
    assert state.mark_parked(reason=LOGIN_REQUIRED, detail="first", now=1_952) is True

    # A DIFFERENT cause is a transition, whatever the clock says.
    assert state.mark_parked(reason="local_prerequisite", detail="x", now=1_953) is True
    record = state.read()
    assert record is not None and record["attempts"] == 1

    path = state.path()
    assert path.stat().st_mode & 0o077 == 0
    assert path.parent.stat().st_mode & 0o077 == 0
    state.clear()
    assert state.read() is None


def test_a_fixed_login_re_arms_the_parked_connector(tmp_path, monkeypatch, connection) -> None:
    """Park → sign in → the connector comes back by itself.

    The whole reason a park is safe: nothing else notices, because the connector
    exited successfully and its supervisor is, correctly, not retrying it. This
    drives the real hook — a credential write through the store — with the
    guards' two decisions stubbed (`service_path`, the real-home check) and
    `launchctl` recorded rather than run, because a test suite must never reach
    the operator's own launchd.

    SYNCHRONOUS, deliberately: with no event loop on the calling thread the hook
    runs inline, so every `kicks` assertion below is about the decision the
    guard made and nothing else. That branch is real (a script or a plain
    non-async caller takes it) and it is the branch these guards live on; the
    loop-taking branch, and the reason it exists (review round 1, m3), is
    covered by `test_the_rearm_never_blocks_the_event_loop` below.
    """
    from local_operator.providers.auth_store import AuthStore as Store
    from local_operator.tunnels import install

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("LOP_TUNNEL_NO_REARM", raising=False)
    plist = tmp_path / "com.local-operator.tunnel.plist"
    plist.write_text("plist")
    # The supervisor layer, not `sys.platform`: that is the one way to ask
    # which host supervises this service, and it is what `action()` uses.
    monkeypatch.setattr(install.supervisors, "supervisor", lambda: install.supervisors.LAUNCHCTL)
    monkeypatch.setattr(install, "service_path", lambda: plist)
    monkeypatch.setattr(install.supervisors, "config_lives_in_real_home", lambda _base: True)
    kicks: list[tuple[str, ...]] = []

    def launchctl(*args: str):
        kicks.append(args)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(install, "_launchctl", launchctl)
    config.save(_stored(connection, credential_id=7, gateway_port=_free_port()))
    state.mark_parked(reason=LOGIN_REQUIRED, detail="x", credential_id=7)

    # The login this tunnel owns, written again: the guard is the credential ID,
    # so the row has to BE row 7, and re-writing the tunnel's own identity is how
    # a re-login of the same account lands here.
    with closing(Store()) as store:
        for index in range(6):
            store.upsert_credential(
                "radient",
                {"type": "oauth", "account_id": f"filler-{index}", "access": "a", "refresh": "r"},
            )
        rows = {}
        for index, account in enumerate(("qa", "someone-else")):
            rows[account] = store.upsert_credential(
                "radient", {"type": "oauth", "account_id": account, "access": "a", "refresh": "r"}
            ).id
    assert rows == {"qa": 7, "someone-else": 8}, "the fixture's ids are load-bearing"
    assert kicks == [
        ("kickstart", "-k", f"gui/{install.os.getuid()}/com.local-operator.tunnel")
    ], "only the row the tunnel owns may start it"

    # An unrelated provider's login, and a DIFFERENT radient account, touch
    # nothing: the guard is the credential id AND the provider, not the fact that
    # some credential was written. That is what makes this hook safe on a path
    # every writer process runs.
    with closing(Store()) as store:
        store.upsert_credential("anthropic", {"type": "oauth", "access": "a", "refresh": "r"})
        store.upsert_credential(
            "radient",
            {"type": "oauth", "account_id": "someone-else", "access": "a", "refresh": "r"},
        )
    assert len(kicks) == 1

    # And a tunnel the operator deliberately stopped is not waiting on anyone.
    value = config.load()
    value["stopped"] = True
    config.save(value)
    with closing(Store()) as store:
        store.upsert_credential(
            "radient", {"type": "oauth", "account_id": "qa", "access": "a", "refresh": "r"}
        )
    assert len(kicks) == 1

    # The explicit test opt-out leaves the same parked state alone.
    monkeypatch.setenv("LOP_TUNNEL_NO_REARM", "1")
    value["stopped"] = False
    config.save(value)
    with closing(Store()) as store:
        store.upsert_credential(
            "radient", {"type": "oauth", "account_id": "qa", "access": "a", "refresh": "r"}
        )
    assert len(kicks) == 1

    # `lop tunnel status` is the same self-heal for a login fixed elsewhere.
    monkeypatch.delenv("LOP_TUNNEL_NO_REARM")
    assert "starting again" in install.rearm_if_parked(provider="radient", credential_id=7)
    assert len(kicks) == 2


@pytest.mark.asyncio
async def test_the_rearm_never_blocks_the_event_loop(tmp_path, monkeypatch, connection) -> None:
    """The hook's blocking supervisor call runs OFF the loop (review round 1, m3).

    Measured rather than asserted structurally. The stubbed hook blocks on an
    event and records the thread it ran on, and the credential write has to
    RETURN while that block is still in place — which is the finding itself: the
    real hook ends in a `launchctl kickstart` / `systemctl start` with a
    20-second timeout, and this write path is reached from the desktop login
    route, so a hung service manager used to stall every request the server was
    serving. The thread identity is asserted too, because "the write returned"
    would also be true of a call that merely awaited something.

    Written so a REGRESSION cannot hang the suite: the stub's own wait is
    bounded, so on the pre-fix code the write blocks for that bound and the
    second assertion is what fails — with its reason in the message.
    """
    import threading

    from local_operator.tunnels import install

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    entered = threading.Event()
    released = threading.Event()
    finished = threading.Event()
    threads: list[int] = []

    def blocking_rearm(*, provider: str, credential_id: int) -> str:
        threads.append(threading.get_ident())
        entered.set()
        released.wait(2)
        finished.set()
        return "The Radient tunnel connector is starting again."

    monkeypatch.setattr(install, "rearm_if_parked", blocking_rearm)
    with closing(AuthStore()) as store:
        store.upsert_credential(
            "radient", {"type": "oauth", "account_id": "qa", "access": "a", "refresh": "r"}
        )
        assert entered.wait(2), "the hook never ran at all"
        assert not finished.is_set(), "the credential write waited for the hook"
        assert threads and threads[0] != threading.get_ident(), "the hook ran on the loop"
    # Released before the loop closes, so the executor thread is not left in a
    # wait the suite would then join on.
    released.set()
    assert finished.wait(2), "the hook never completed once released"


def test_rearm_declines_everything_that_is_not_this_tunnel(
    tmp_path, monkeypatch, connection
) -> None:
    """Each guard, on its own, with the launchd seam stubbed out.

    These are the conditions under which a credential write must NOT start a
    supervised service. The first guard is the cheap one (nothing is parked, so
    nothing is read), which is the case every ordinary login takes.
    """
    from local_operator.tunnels import install

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("LOP_TUNNEL_NO_REARM", raising=False)
    plist = tmp_path / "com.local-operator.tunnel.plist"
    plist.write_text("plist")
    # The supervisor layer, not `sys.platform`: that is the one way to ask
    # which host supervises this service, and it is what `action()` uses.
    monkeypatch.setattr(install.supervisors, "supervisor", lambda: install.supervisors.LAUNCHCTL)
    monkeypatch.setattr(install, "service_path", lambda: plist)
    monkeypatch.setattr(install.supervisors, "config_lives_in_real_home", lambda _base: True)
    kicks: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        install,
        "_launchctl",
        lambda *args: kicks.append(args) or SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    config.save(_stored(connection, credential_id=7, gateway_port=4100))
    assert install.rearm_if_parked(provider="radient", credential_id=7) == ""
    assert kicks == [], "nothing is parked, so nothing may be started"

    # Parked, right credential — but for something other than the login.
    state.mark_parked(reason="local_prerequisite", detail="Install cloudflared")
    assert install.rearm_if_parked(provider="radient", credential_id=7) == ""
    assert kicks == []

    # Parked for the login, wrong credential: the login that was just written is
    # not the one this tunnel owns, so starting it would only park it again.
    state.mark_parked(reason=LOGIN_REQUIRED, detail="x", credential_id=7)
    assert install.rearm_if_parked(provider="anthropic", credential_id=7) == ""
    assert install.rearm_if_parked(provider="radient", credential_id=99) == ""
    assert kicks == []

    # A unit that is not installed cannot be started.
    plist.unlink()
    assert install.rearm_if_parked(provider="radient", credential_id=7) == ""
    assert kicks == []

    # Something answered but refused: reported, never raised, because a login
    # must not fail over a service that could not be started.
    plist.write_text("plist")
    monkeypatch.setattr(
        install,
        "_launchctl",
        lambda *args: SimpleNamespace(returncode=1, stdout="", stderr="no such service"),
    )
    assert "could not be restarted" in install.rearm_if_parked(provider="radient", credential_id=7)


@pytest.mark.asyncio
async def test_status_describes_a_config_with_no_record_key(
    tmp_path, monkeypatch, connection
) -> None:
    """A store that parses but carries no `record` is still describable (n2).

    The status path indexed the key directly, so a hand-edited `config.json`
    raised a bare `KeyError: 'record'` rendered as a stack trace instead of
    describing the tunnel it could still see — and `_summary` already defaults
    every field it reads, so there was nothing for the hard index to protect.
    `report.local_payload` reads the same key off the same file the same way
    (`value.get("record")`, empty when absent or not a dict), which is what makes
    this a fix rather than a new opinion.

    The port is free rather than 4099: the status path probes the gateway when
    nothing is parked, and the fixture's own default is the port the operator's
    live connector listens on.
    """
    from local_operator.tunnels import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(socket.socket()) as probe:
        probe.bind(("127.0.0.1", 0))
        free = probe.getsockname()[1]
    stored = _stored(connection, gateway_port=free)
    del stored["record"]
    config.save(stored)
    api = AsyncMock()
    api.request.side_effect = httpx.ConnectError("network is unreachable")
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    out = await dispatch(parser.parse_args(["tunnel", "status"]))
    assert "Tunnel: not created" in out
    assert "Status: configured" in out

    # The machine surface agrees, and answers the same shape the desktop route
    # serves for a store in this state.
    payload = json.loads(await dispatch(parser.parse_args(["tunnel", "status", "--json"])))
    assert payload["tunnel_id"] is None
    assert payload["cloud"]["status"] == "configured"


@pytest.mark.asyncio
async def test_status_json_reports_the_park_the_login_and_the_remedy(
    tmp_path, monkeypatch, connection
) -> None:
    """The machine-readable shape the desktop route also serves."""
    from local_operator.tunnels import cli, gateway

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    config.save(_stored(connection))
    state.mark_parked(
        reason=LOGIN_REQUIRED,
        detail=TERMINAL_DETAIL[LOGIN_REQUIRED],
        credential_id=7,
        now=1_800_000_000,
    )
    api = AsyncMock()
    api.request.side_effect = httpx.ConnectError("network is unreachable")
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    payload = json.loads(await dispatch(parser.parse_args(["tunnel", "status", "--json"])))

    assert payload["tunnel_id"] == connection["tunnel"]["id"]
    assert payload["cloud"]["source"] == "cached"
    assert payload["cloud"]["reason"] == UNREACHABLE
    # The park outranks the probe: the gateway is not running because the
    # connector parked, and "stopped" would describe that as an accident.
    assert payload["connector"]["state"] == "parked"
    assert payload["connector"]["reason"] == LOGIN_REQUIRED
    assert payload["connector"]["since"] == 1_800_000_000
    # No credential row exists for this config's id. That is `owner_missing`,
    # NOT the `login_required` this fixture used to report: a fresh sign-in is
    # a NEW row and nothing re-points the configuration, so the park's own
    # sign-in remedy could never clear it (issue #1711) — the remedy below is
    # the command that re-points the device instead.
    assert payload["login"]["state"] == "owner_missing"
    assert payload["remedy"] == {
        "kind": "restore_owner",
        "command": gateway.TERMINAL_REMEDY[gateway.OWNER_MISSING],
        "url": gateway.CONSOLE_URL,
    }


def test_the_remedy_for_a_gone_login_is_the_repoint_not_a_sign_in() -> None:
    """`report.remedy()`'s own table, driven directly: the desktop callout's source.

    Four combinations matter, one branch each: `owner_missing` with no park; a
    `login_required` PARK whose login is `owner_missing` (the parked reboot case
    — the park's sign-in command is provably unable to clear it, so the
    verdict's re-point command stands in); a genuine refused grant, where the
    park's sign-in command is right and must survive; and any other park, which
    keeps its own remedy untouched.
    """
    from local_operator.tunnels import gateway, report

    missing = {"credential_id": 19, "state": gateway.OWNER_MISSING}
    refused = {"credential_id": 19, "state": "login_required"}
    repoint = {
        "kind": "restore_owner",
        "command": gateway.TERMINAL_REMEDY[gateway.OWNER_MISSING],
        "url": gateway.CONSOLE_URL,
    }
    parked_sign_in = {
        "reason": LOGIN_REQUIRED,
        "remedy": {"command": gateway.TERMINAL_REMEDY[LOGIN_REQUIRED], "url": CONSOLE_URL},
    }

    assert report.remedy({"stopped": False}, {"remedy": None}, missing) == repoint
    assert report.remedy({"stopped": False}, parked_sign_in, missing) == repoint
    assert report.remedy({"stopped": False}, parked_sign_in, refused) == {
        "kind": "sign_in",
        "command": gateway.TERMINAL_REMEDY[LOGIN_REQUIRED],
        "url": CONSOLE_URL,
    }
    parked_reconnect = {
        "reason": "reenrolment_required",
        "remedy": {"command": "lop tunnel connect", "url": CONSOLE_URL},
    }
    assert report.remedy({"stopped": False}, parked_reconnect, missing) == {
        "kind": "run",
        "command": "lop tunnel connect",
        "url": CONSOLE_URL,
    }
    # A stopped tunnel offers nothing, whatever the login's state (D5).
    assert report.remedy({"stopped": True}, {"remedy": None}, missing) is None


@pytest.mark.asyncio
async def test_a_login_that_is_gone_is_never_reported_as_sign_in_expired(
    tmp_path, monkeypatch, connection
) -> None:
    """Issue #1711, end to end through the CLI: verdict + remedy + human line.

    The configuration pins a row this device no longer has (the operator logged
    out, or the account was removed) while a fresh, valid Radient login exists
    beside it. The old answer was `login_required` with the sign-in remedy —
    advice that could never clear it, because a fresh sign-in is a NEW row and
    nothing re-points `tunnel/config.json` at it. Both surfaces must now say
    `owner_missing` and offer the re-point; the sign-in spelling appears in
    neither.
    """
    from local_operator.tunnels import cli, gateway

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        fresh = store.upsert_credential(
            "radient",
            {"type": "oauth", "account_id": "qa", "access": "live", "refresh": "live"},
        )
    assert fresh.id != 19, "the valid login is a different row; nothing re-points the config at it"
    config.save(_stored(connection, credential_id=19))
    api = AsyncMock()
    api.request.side_effect = httpx.ConnectError("network is unreachable")
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    receipt = await dispatch(parser.parse_args(["tunnel", "status"]))

    login_lines = [line for line in receipt.splitlines() if line.startswith("Login:")]
    assert len(login_lines) == 1, receipt
    # The amended D1 copy, pinned exactly: 156 cells → two 80-column rows, and
    # the sign-in made conditional (only the re-point clears the state; a
    # sign-in is a precondition when the owning account is not on this device).
    assert login_lines[0] == (
        "Login: this tunnel's saved login is gone from this device — "
        "run lop tunnel configure to re-point it (sign in to the account that "
        "owns the tunnel if needed)."
    )
    assert f"run {gateway.TERMINAL_REMEDY[gateway.OWNER_MISSING]}" in login_lines[0]
    assert "sign-in expired" not in login_lines[0]
    assert gateway.TERMINAL_REMEDY[gateway.LOGIN_REQUIRED] not in receipt

    payload = json.loads(await dispatch(parser.parse_args(["tunnel", "status", "--json"])))
    assert payload["login"] == {"credential_id": 19, "state": "owner_missing"}
    assert payload["remedy"] == {
        "kind": "restore_owner",
        "command": gateway.TERMINAL_REMEDY[gateway.OWNER_MISSING],
        "url": gateway.CONSOLE_URL,
    }


@pytest.mark.asyncio
async def test_login_verdict_calls_a_login_it_cannot_see_owner_missing(tmp_path, monkeypatch):
    """Both `owner_missing` arms, and the arm that must NOT become it.

    A configuration naming a row this device does not have, or naming nothing
    usable at all (not even an int), is `owner_missing`; a row that IS there but
    whose grant the IdP refused stays `login_required` (the sign-in remedy
    clears that one — the status-level test below drives it). Also pinned: the
    state is read ahead of the memo, so a row appearing beside it is `ok` on
    the very next check rather than after a block window.
    """
    from local_operator.tunnels import gateway, report

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    assert await report.login_verdict({"credential_id": 19}) == {
        "credential_id": 19,
        "state": gateway.OWNER_MISSING,
    }
    assert await report.login_verdict({"credential_id": "nineteen"}) == {
        "credential_id": "nineteen",
        "state": gateway.OWNER_MISSING,
    }
    with closing(AuthStore()) as store:
        wrong_kind = store.upsert_credential("radient", {"type": "api_key", "key": "x"})
        row = store.upsert_credential(
            "radient",
            {"type": "oauth", "access": "live-access", "refresh": "live-refresh"},
        )
    assert await report.login_verdict({"credential_id": wrong_kind.id}) == {
        "credential_id": wrong_kind.id,
        "state": gateway.OWNER_MISSING,
    }
    assert await report.login_verdict({"credential_id": row.id}) == {
        "credential_id": row.id,
        "state": "ok",
    }


@pytest.mark.asyncio
async def test_status_json_says_ok_for_a_usable_login_and_offers_no_remedy(
    tmp_path, monkeypatch, connection
) -> None:
    """The positive case is in the machine shape too, and the negative claims
    are absent from it: a consumer must be able to tell "checked, fine" from
    "could not check"."""
    from local_operator.tunnels import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "qa",
                "access": "live-access",
                "refresh": "live-refresh",
            },
        )
    config.save(_stored(connection, credential_id=row.id))
    api = AsyncMock()
    api.request.return_value = connection["tunnel"]
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    payload = json.loads(await dispatch(parser.parse_args(["tunnel", "status", "--json"])))

    assert payload["login"] == {"credential_id": row.id, "state": "ok"}
    assert payload["cloud"]["source"] == "live"
    assert payload["remedy"] is None
    human = await dispatch(parser.parse_args(["tunnel", "status"]))
    assert "Login:" not in human


@pytest.mark.asyncio
async def test_status_names_a_dead_login_even_while_radient_is_unreachable(
    tmp_path, monkeypatch, connection
):
    """The incident's exact combination, which no surface could describe.

    The access token was still unexpired while the grant behind it was revoked,
    so the cloud read failed AND the local check was the only thing that could
    say why. Two lines have to appear: the state, and the credential, which is the
    one fact here that is decided on this device. The network's own cause does NOT
    (review round 1, D7): the sentence that used to carry it was a relay verdict
    printed by a command that had just said it could not read the cloud, so it now
    travels as DATA — which this asserts too, because a cause dropped from both
    surfaces would be a defect rather than a fix.
    """
    from local_operator.providers import auth_store
    from local_operator.providers.oauth.callback_server import InvalidGrantError
    from local_operator.tunnels import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with closing(AuthStore()) as store:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "qa",
                "access": "unexpired-but-revoked",
                "refresh": "revoked",
                "expires": 1,
            },
        )
    config.save(_stored(connection, credential_id=row.id))

    async def refresh(credentials):
        raise InvalidGrantError("Radient refresh failed: HTTP 401 " + RADIENT_PROSE_REFUSAL)

    monkeypatch.setattr(auth_store.AuthStore, "_refresh_fn", lambda self, provider: refresh)
    api = AsyncMock()
    api.request.side_effect = httpx.ConnectError("network is unreachable")
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    receipt = await dispatch(parser.parse_args(["tunnel", "status"]))

    assert "Login: sign-in expired — run lop login radient" in receipt
    assert TERMINAL_DETAIL[UNREACHABLE] not in receipt
    assert "Cloud status: unavailable — showing the record stored at the last connect." in receipt
    assert "Status: active (cached — cloud read failed)" in receipt

    payload = json.loads(await dispatch(parser.parse_args(["tunnel", "status", "--json"])))
    assert payload["cloud"] == {"status": "active", "source": "cached", "reason": UNREACHABLE}
    assert payload["login"] == {"credential_id": row.id, "state": "login_required"}


def test_the_shared_park_sentence_names_no_command() -> None:
    """D1/M2: the sentence travels to surfaces that cannot run a command.

    It is written into `state.json`, printed by `lop tunnel status`, forwarded to
    the desktop as `connector.detail` and rendered by the TUI card, so a command
    baked into it is a command at least one of those readers cannot run — which is
    exactly what shipped: `/login radient` on a shell surface and in a desktop
    payload. Each surface appends `TERMINAL_REMEDY` in its own spelling instead,
    and this is the assertion that keeps the shared copy command-free.
    """
    from local_operator.tunnels import gateway

    sentence = gateway.TERMINAL_DETAIL[gateway.LOGIN_REQUIRED]
    # The CONDITIONAL remedy is the part that must survive: an unconditional
    # "signing in starts it again" is what the 2026-11-06 incident read while
    # nothing was restarting the connector (see the entry's own comment).
    assert "only signing in to that same account restarts it" in sentence.lower()
    assert len(sentence) <= 138, "the shared sentence stays inside two 80-column rows"
    assert gateway.CONSOLE_URL not in sentence, "the terminal prints a billing block of its own"
    # No surface-specific spelling in the two entries this finding covers: not the
    # composer's slash form, and not a shell command either. (The lease-pending
    # entry is excluded on purpose, and its own note above says why: its advice is
    # a forward pointer for the terminal printing it, never a park's sentence.)
    for code in (gateway.LOGIN_REQUIRED, gateway.REFUSED):
        detail = gateway.TERMINAL_DETAIL[code]
        assert "/login" not in detail, code
        assert "lop " not in detail, code
    assert gateway.TERMINAL_DETAIL[gateway.REFUSED].count("Signing in again") == 1
    # ...while the command itself still exists as a VALUE, which is what the CLI's
    # `Login:` line, the TUI card and the park file each render their own way.
    assert gateway.TERMINAL_REMEDY[gateway.LOGIN_REQUIRED] == "lop login radient"


@pytest.mark.asyncio
async def test_the_status_first_line_is_a_state_line_not_a_paragraph(
    tmp_path, monkeypatch, connection
):
    """D2: state → remedy → provenance, one fact per line, one command in all of it.

    Measured before: the first line was **317 cells** at 80 columns — five
    rendered rows whose actionable clause sat on the third — and the sign-in
    advice appeared again on the `Login:` line and a third time in the cloud
    block, with a billing URL welded into two of them (D2/D8). The numbers here
    are the whole finding, so they are the assertions.
    """
    from local_operator.tunnels import cli, gateway

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    config.save(_stored(connection))
    state.mark_parked(
        reason=LOGIN_REQUIRED, detail=gateway.TERMINAL_DETAIL[LOGIN_REQUIRED], credential_id=7
    )
    api = AsyncMock()
    api.request.return_value = connection["tunnel"]
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    receipt = await dispatch(parser.parse_args(["tunnel", "status"]))
    lines = receipt.splitlines()

    assert lines[0].startswith("Connector: parked — login required")
    assert len(lines[0]) <= 80, lines[0]
    assert lines[1].startswith("  "), "the park's own sentence is a continuation row"
    assert lines[2].startswith(
        "Login: this tunnel's saved login is gone from this device — "
        f"run {gateway.TERMINAL_REMEDY[gateway.OWNER_MISSING]}"
    )
    # The command appears ONCE, and it is the RE-POINT, not the park's sign-in
    # loop: a sign-in cannot clear a configuration that names a missing row
    # (issue #1711), so the sign-in spelling must appear nowhere in the receipt.
    assert receipt.count(gateway.TERMINAL_REMEDY[gateway.OWNER_MISSING]) == 1
    assert gateway.TERMINAL_REMEDY[gateway.LOGIN_REQUIRED] not in receipt
    # The billing URL is not welded to the login copy: the terminal has a
    # billing block for the line that is about billing.
    assert receipt.count(gateway.CONSOLE_URL) <= 1


@pytest.mark.asyncio
async def test_a_stopped_tunnel_is_never_told_to_sign_in(tmp_path, monkeypatch, connection):
    """D5: the text surface honours `stopped`, as `--json` already did.

    A deliberately stopped tunnel is one the operator is not using, and the
    machine-readable surface says so (`remedy` is null). The human one used to
    print `Login: ... run lop login radient` and a cloud block that ended in the
    same instruction — a nag about remote access they switched off, which is the
    one thing `report.remedy()`'s own comment rules out.
    """
    from local_operator.tunnels import cli, gateway

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    config.save(_stored(connection, stopped=True))
    api = AsyncMock()
    api.request.side_effect = httpx.ConnectError("network is unreachable")
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    receipt = await dispatch(parser.parse_args(["tunnel", "status"]))

    # The fact stays, with its reason attached…
    assert (
        "Login: this tunnel's saved login is gone from this device "
        "(not in use — tunnel stopped)" in receipt
    )
    # …and nothing in the output asks for an action: neither the re-point nor
    # the sign-in spelling appears.
    assert gateway.TERMINAL_REMEDY[gateway.OWNER_MISSING] not in receipt
    assert gateway.TERMINAL_REMEDY[gateway.LOGIN_REQUIRED] not in receipt
    assert "Cloud status:" not in receipt

    payload = json.loads(await dispatch(parser.parse_args(["tunnel", "status", "--json"])))
    assert payload["remedy"] is None
    assert payload["connector"]["state"] == "stopped"


@pytest.mark.asyncio
async def test_a_successful_connect_withdraws_the_park_and_says_so(
    tmp_path, monkeypatch, connection, capsys
):
    """The other end of the round trip: the connector comes back and the park goes.

    Every surface reads the state file as the truth about a process none of them
    can see, so a park that outlived its condition would have the terminal, `lop
    tunnel status` and the desktop route all describing a connector that is
    serving. Driven through `run()` itself — a stubbed `/connect` is the only
    substitution, exactly as the other service tests do it.
    """
    port = _synthetic_port()
    service, _served, _api = _service_fixture(
        tmp_path, monkeypatch, connection, port, pinned_port=port
    )
    # A park left by an earlier attempt, whose reason is now fixed.
    state.mark_parked(reason=LOGIN_REQUIRED, detail="dead grant", credential_id=7)
    assert state.parked() is not None
    # `run()` serves until something stops it, so the test stops it the way a
    # real shutdown arrives: cloudflared's child exits.
    connector = _Connector()
    monkeypatch.setattr(
        service.asyncio, "create_subprocess_exec", AsyncMock(return_value=connector)
    )

    async def stop_soon() -> None:
        await asyncio.sleep(0.3)
        connector.terminate()

    stopper = asyncio.create_task(stop_soon())
    try:
        assert await asyncio.wait_for(asyncio.create_task(service.run()), timeout=15) == 1
    finally:
        await stopper

    assert state.read() is None, "a serving connector must not leave a park behind"
    assert "park withdrawn" in capsys.readouterr().out


def test_rearm_refuses_a_configuration_with_no_usable_credential_id(
    tmp_path, monkeypatch, connection
) -> None:
    """The ownership guard may not match on two `None`s.

    A hand-edited `config.json` that lost its `credential_id` would otherwise
    compare equal to a caller passing nothing, and the guard's whole job is the
    claim "this is the credential THIS tunnel owns".
    """
    from local_operator.tunnels import install

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("LOP_TUNNEL_NO_REARM", raising=False)
    plist = tmp_path / "com.local-operator.tunnel.plist"
    plist.write_text("plist")
    # The supervisor layer, not `sys.platform`: that is the one way to ask
    # which host supervises this service, and it is what `action()` uses.
    monkeypatch.setattr(install.supervisors, "supervisor", lambda: install.supervisors.LAUNCHCTL)
    monkeypatch.setattr(install, "service_path", lambda: plist)
    monkeypatch.setattr(install.supervisors, "config_lives_in_real_home", lambda _base: True)
    kicks: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        install,
        "_launchctl",
        lambda *args: kicks.append(args) or SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    stored = _stored(connection, gateway_port=_free_port())
    del stored["credential_id"]
    config.save(stored)
    state.mark_parked(reason=LOGIN_REQUIRED, detail="x")

    assert install.rearm_if_parked(provider="radient", credential_id=0) == ""
    assert kicks == []


def test_rearm_starts_the_windows_task_too(tmp_path, monkeypatch, connection) -> None:
    """The same re-arm on the supervisor the product now supports on Windows.

    The base this branch was rebased onto taught the four daemons to run off
    macOS (a systemd user unit, a Task Scheduler task), so a park can now happen
    on a host this hook must be able to end. The call it makes is the one
    `action("start")` makes, through the shared layer rather than a second
    spelling of it.
    """
    from local_operator.tunnels import install

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("LOP_TUNNEL_NO_REARM", raising=False)
    monkeypatch.setattr(install.supervisors, "supervisor", lambda: install.supervisors.SCHTASKS)
    monkeypatch.setattr(install.supervisors, "_on_windows", lambda: False, raising=False)
    monkeypatch.setattr(install.supervisors, "config_lives_in_real_home", lambda _base: True)
    monkeypatch.setattr(install.supervisors, "task_scheduler_is_addressable", lambda _base: True)
    runs: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        install.supervisors,
        "schtasks",
        lambda *args: runs.append(args) or SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    config.save(_stored(connection, credential_id=7, gateway_port=4100))
    state.mark_parked(reason=LOGIN_REQUIRED, detail="x", credential_id=7)

    assert install.rearm_if_parked(provider="radient", credential_id=7) != ""
    assert runs == [tuple(install.supervisors.task_run_args(install.TASK_NAME))]

    # …and a task Scheduler refuses is reported, never raised: a login must not
    # fail over a service that could not be started.
    runs.clear()
    monkeypatch.setattr(
        install.supervisors,
        "schtasks",
        lambda *args: SimpleNamespace(returncode=1, stdout="", stderr="Access is denied."),
    )
    assert "could not be restarted" in install.rearm_if_parked(provider="radient", credential_id=7)

    # A store that would not outlive this process reaches nothing, on Windows
    # exactly as on the others.
    monkeypatch.setattr(install.supervisors, "config_lives_in_real_home", lambda _base: False)
    assert install.rearm_if_parked(provider="radient", credential_id=7) == ""


def _relay_stream_exchange(signing_key):
    """The ASGI scope and ``receive`` for one authorized events request.

    ``receive`` answers the empty request body once and then parks forever;
    every caller here cancels the response instead of letting the request run
    to completion, so the parked branch is unreachable by construction. It is
    annotated rather than inferred because an inferred ``dict | None`` is not
    Starlette's ``Receive``.
    """
    from starlette.types import Message

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/sessions/events",
        "raw_path": b"/api/sessions/events",
        "query_string": b"",
        "headers": [
            (b"host", HOST.encode()),
            (
                PROOF_HEADER.encode(),
                proof(signing_key, target="/api/sessions/events").encode(),
            ),
        ],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 1),
        "root_path": "",
    }
    body_read = False

    async def receive() -> Message:
        nonlocal body_read
        if not body_read:
            body_read = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await asyncio.Future()
        raise AssertionError("the parked receive must never return")

    return scope, receive


@pytest.mark.asyncio
async def test_cancelling_a_stream_closes_the_upstream_body(connection, signing_key):
    """Cancellation must finalize the proxy generator, not only the ASGI task.

    Starlette cancels a streaming response while its downstream send is blocked.
    The generator's own finally is not guaranteed to run on that path, which
    leaves the origin response open until garbage collection. Close it from the
    response's finally as well; this is independent of the stream lease and
    exercises the same response used by the real uvicorn/socket regression.
    """
    closed = asyncio.Event()

    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0)
                yield b"data: " + b"x" * 65536 + b"\n\n"

        async def aclose(self):
            closed.set()

    def origin(request):
        return httpx.Response(200, stream=Endless(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        scope, receive = _relay_stream_exchange(signing_key)

        first = asyncio.Event()

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                first.set()
                await asyncio.Future()

        task = asyncio.create_task(gateway.app()(scope, receive, send))
        await asyncio.wait_for(first.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set(), "cancelled streaming response left its upstream body open"


@pytest.mark.asyncio
async def test_a_cancellation_before_the_body_starts_still_releases_the_origin(
    connection, signing_key
):
    """A cancel parked on the headers message must still release the origin.

    ``aclose()`` on an async generator that never started does not run its
    ``finally``, so a cancellation landing while ``http.response.start`` is
    parked never reaches ``stream()``'s own close. The origin's close therefore
    has to hang off the response itself, not off the body generator.
    """
    closed = asyncio.Event()

    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0)
                yield b"data: " + b"x" * 65536 + b"\n\n"

        async def aclose(self):
            closed.set()

    def origin(request):
        return httpx.Response(200, stream=Endless(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        scope, receive = _relay_stream_exchange(signing_key)
        started = asyncio.Event()

        async def send(message):
            if message["type"] == "http.response.start":
                started.set()
                await asyncio.Future()

        task = asyncio.create_task(gateway.app()(scope, receive, send))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set(), "a parked response start left the origin body open"


@pytest.mark.asyncio
async def test_a_failing_origin_close_does_not_mask_the_cancellation(
    connection, signing_key, caplog
):
    """Cleanup failure is logged at WARNING, never substituted for the outcome.

    The level is load-bearing (review round 4, R4-1): this helper also runs in
    ``stream_response``'s ``finally`` on normal completion, where a failed
    origin close has no in-flight exception to hide behind. ``caplog`` and not
    live log output, because the suite's default ``-n auto`` drops worker
    ``--log-cli-level`` records.
    """
    closed = asyncio.Event()

    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0)
                yield b"data: " + b"x" * 65536 + b"\n\n"

        async def aclose(self):
            closed.set()
            raise RuntimeError("origin close failed")

    def origin(request):
        return httpx.Response(200, stream=Broken(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        scope, receive = _relay_stream_exchange(signing_key)
        first = asyncio.Event()

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                first.set()
                await asyncio.Future()

        with caplog.at_level(logging.WARNING, logger="local_operator.tunnels.gateway"):
            task = asyncio.create_task(gateway.app()(scope, receive, send))
            await asyncio.wait_for(first.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert closed.is_set()
        assert [
            (record.name, record.levelno, record.getMessage(), record.exc_info is not None)
            for record in caplog.records
        ] == [
            (
                "local_operator.tunnels.gateway",
                logging.WARNING,
                "stream cleanup failed",
                True,
            )
        ]


@pytest.mark.asyncio
async def test_a_failed_origin_close_does_not_replace_the_cancellation_while_reading(
    connection, signing_key, caplog
):
    """The generator's own cleanup, which the response guard cannot reach.

    A plain client disconnect cancels the read loop while it is awaiting the
    next origin chunk, so ``stream()``'s ``finally`` closes the origin with the
    CancelledError already in flight. Unguarded, that close's failure escaped
    the generator and became the request's outcome — uvicorn logged "Exception
    in ASGI application" and the reason the stream ended was lost (QA Q1-1,
    measured identically at ``c8ba60e299`` and at ``d6a2c9dea45``).
    """

    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: " + b"x" * 65536 + b"\n\n"
            # Park the read loop: the disconnect must land inside ``anext``.
            await asyncio.Future()

        async def aclose(self):
            raise RuntimeError("origin close failed")

    def origin(request):
        return httpx.Response(200, stream=Broken(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        scope, receive = _relay_stream_exchange(signing_key)
        first = asyncio.Event()

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                first.set()

        with caplog.at_level(logging.WARNING, logger="local_operator.tunnels.gateway"):
            task = asyncio.create_task(gateway.app()(scope, receive, send))
            await asyncio.wait_for(first.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert [
            (record.name, record.levelno, record.getMessage(), record.exc_info is not None)
            for record in caplog.records
        ] == [
            (
                "local_operator.tunnels.gateway",
                logging.WARNING,
                "stream cleanup failed",
                True,
            )
        ]


@pytest.mark.asyncio
async def test_gateway_max_stream_seconds_resolves_module_default_at_construction(
    connection, monkeypatch
):
    """Module-level MAX_STREAM_SECONDS patches apply to new Gateways; explicit wins."""
    from local_operator.tunnels import gateway as gateway_module

    transport = httpx.MockTransport(lambda _request: httpx.Response(200))
    async with httpx.AsyncClient(transport=transport) as client:
        with monkeypatch.context() as m:
            m.setattr(gateway_module, "MAX_STREAM_SECONDS", 0.5)
            assert Gateway(connection, client).max_stream_seconds == 0.5
        assert Gateway(connection, client).max_stream_seconds == 60.0
        explicit = Gateway(connection, client, max_stream_seconds=1800)
        assert explicit.max_stream_seconds == 1800.0


@pytest.mark.asyncio
async def test_a_lease_ending_under_backpressure_still_completes_the_response(
    connection, signing_key, monkeypatch
):
    """The 60 s stream lease must END a slow phone's stream, never truncate it.

    The lease used to be an ``asyncio.timeout`` around the whole proxy loop, so
    it also covered the time spent inside uvicorn's ``send`` waiting for a slow
    reader to drain. A deadline firing THERE cancelled the response outside the
    generator's ``except``: no terminating chunk, uvicorn's "ASGI callable
    returned without completing response" (348 of them in the operator's
    ``tunnel/service.log``), and a phone that saw a network error instead of the
    clean end its rotation rule expects. The rig is the real path: the real
    gateway under real uvicorn on a real socket whose reader stops reading until
    the (shortened) lease has passed, then reads to the end.
    """
    import uvicorn

    from local_operator.tunnels import gateway as gateway_module

    monkeypatch.setattr(gateway_module, "MAX_STREAM_SECONDS", 0.5)

    class Endless(httpx.AsyncByteStream):
        """An origin SSE body that never ends on its own, like the relay's."""

        async def __aiter__(self):
            while True:
                await asyncio.sleep(0)
                yield b"data: " + b"x" * 65536 + b"\n\n"

    def origin(request):
        return httpx.Response(200, stream=Endless(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        server = uvicorn.Server(
            uvicorn.Config(gateway.app(), host="127.0.0.1", port=0, log_level="critical")
        )
        serving = asyncio.create_task(server.serve())
        try:
            async with asyncio.timeout(20):
                while not server.started:
                    await asyncio.sleep(0.01)
                port = server.servers[0].sockets[0].getsockname()[1]
                proof_value = proof(signing_key, target="/api/sessions/events")

                def stalled_reader() -> bytes:
                    with closing(socket.create_connection(("127.0.0.1", port))) as sock:
                        # Linux with a 4 KiB SO_RCVBUF drains at about
                        # 8 KiB per ~0.2 s (~41 KB/s). A multi-MB backlog then
                        # needs ~80 s, so that arm cannot reach the 20 s bound
                        # with no gateway involved (raw-socket control), while
                        # the real uvicorn write-side high-water mark still
                        # forces the lease path through its blocked-send case
                        # at a buffer large enough to drain.
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
                        sock.sendall(
                            b"GET /api/sessions/events HTTP/1.1\r\nHost: "
                            + HOST.encode()
                            + b"\r\n"
                            + PROOF_HEADER.encode()
                            + b": "
                            + proof_value.encode()
                            + b"\r\n\r\n"
                        )
                        time.sleep(1.5)  # past the lease, with send() parked on drain
                        sock.settimeout(5)
                        received = b""
                        while True:
                            try:
                                chunk = sock.recv(1 << 20)
                            except TimeoutError:
                                break
                            if not chunk:
                                break
                            received += chunk
                            if received.endswith(b"0\r\n\r\n"):
                                break
                        return received

                received = await asyncio.to_thread(stalled_reader)
        finally:
            server.should_exit = True
            await serving
    assert received.startswith(b"HTTP/1.1 200")
    # The chunked terminator is the clean end-of-stream: present only when the
    # response COMPLETED rather than being abandoned mid-body.
    assert received.endswith(b"0\r\n\r\n")


# -- 2026-11-11: honest status for local causes ---------------------------------
#
# A loaded machine (load ~50) showed `Connector: not serving — control plane
# unreachable` while the API answered every request. Two local causes reached the
# UNREACHABLE arm: httpx timeouts (a `TransportError` subclass) and the credential
# store's bootstrap lock timing out under contention from other `lop` processes.


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ReadTimeout(""),
        httpx.WriteTimeout(""),
        httpx.PoolTimeout(""),
        TimeoutError(),
    ],
    ids=["read", "write", "pool", "builtin"],
)
def test_a_timeout_reads_as_a_timeout_not_an_unreachable_control_plane(failure):
    from local_operator.tunnels import gateway, service

    assert service.authorization_failure_reason(failure) == gateway.CONTROL_PLANE_TIMEOUT
    # Wrapped the way `RadientTunnels.request` wraps a refresh failure.
    wrapped = ValueError("The tunnel's Radient login could not be refreshed.")
    wrapped.__cause__ = failure
    assert service.authorization_failure_reason(wrapped) == gateway.CONTROL_PLANE_TIMEOUT
    verdict = service.classify_failure(wrapped)
    assert verdict.kind == "transient"
    assert verdict.reason == gateway.CONTROL_PLANE_TIMEOUT
    # The retrying-exit line names the state even when the timeout's text is empty.
    assert (
        service._retry_detail(verdict, failure)
        == gateway.TERMINAL_DETAIL[gateway.CONTROL_PLANE_TIMEOUT]
    )
    assert gateway.REASON_LABEL[gateway.CONTROL_PLANE_TIMEOUT] == "request to Radient timed out"


def test_a_real_connection_failure_still_reads_as_unreachable():
    from local_operator.tunnels import service

    for failure in (httpx.ConnectError("refused"), httpx.ConnectTimeout("")):
        # A connect timeout made no connection at all: that IS unreachable.
        assert service.authorization_failure_reason(failure) == UNREACHABLE
        assert service.classify_failure(failure).reason == UNREACHABLE


def test_a_busy_credential_store_reads_as_local_not_as_radient():
    from local_operator.providers.auth_store import AuthStoreBusyError
    from local_operator.tunnels import gateway, service

    wrapped = ValueError("This computer's credential store was busy.")
    wrapped.__cause__ = AuthStoreBusyError("Timed out acquiring AuthStore bootstrap process guard")
    assert service.authorization_failure_reason(wrapped) == gateway.CREDENTIAL_STORE_BUSY
    verdict = service.classify_failure(wrapped)
    assert verdict.kind == "transient", "it clears by itself, so it must never park"
    assert verdict.reason == gateway.CREDENTIAL_STORE_BUSY
    assert gateway.REASON_LABEL[gateway.CREDENTIAL_STORE_BUSY] == "local credential store busy"
    for code in (gateway.CREDENTIAL_STORE_BUSY, gateway.CONTROL_PLANE_TIMEOUT):
        # Every surface can render it: phone body, terminal sentence, check command.
        assert code in gateway.RELAY_DETAIL and code in gateway.TERMINAL_DETAIL
        assert gateway.TERMINAL_REMEDY[code] == "lop tunnel status"
        for sentence in (gateway.RELAY_DETAIL[code], gateway.TERMINAL_DETAIL[code]):
            assert "unreachable" not in sentence
            assert "lop " not in sentence and "/login" not in sentence


@pytest.mark.asyncio
async def test_a_busy_store_is_retried_briefly_then_reported_as_a_value_error(monkeypatch):
    """The 16:58 outage: one lock timeout at /connect crashed the unit with a
    traceback (a bare AuthStoreError escaped `main`'s ValueError arm, and the
    poller's), costing a supervisor restart. Now it is retried, and if it
    persists it arrives as the ValueError every caller already handles."""
    from local_operator.providers.auth_store import AuthStoreBusyError
    from local_operator.tunnels import api

    monkeypatch.setattr(api, "STORE_BUSY_RETRY_DELAYS", (0.0, 0.0))
    opened: list[int] = []
    sentinel = object()

    def busy_then(times: int):
        def make():
            opened.append(1)
            if len(opened) <= times:
                raise AuthStoreBusyError("Timed out acquiring AuthStore bootstrap process guard")
            return sentinel

        return make

    monkeypatch.setattr(api, "AuthStore", busy_then(2))
    assert await api._open_store() is sentinel
    assert len(opened) == 3

    opened.clear()
    monkeypatch.setattr(api, "AuthStore", busy_then(99))
    with pytest.raises(ValueError) as failure:
        await api._open_store()
    assert len(opened) == 3, "bounded: the delays plus one final attempt"
    assert isinstance(failure.value.__cause__, AuthStoreBusyError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "label"),
    [
        ("credential_store_busy", "local credential store busy"),
        ("control_plane_timeout", "request to Radient timed out"),
    ],
)
async def test_tunnel_status_names_a_local_cause_instead_of_an_unreachable_control_plane(
    tmp_path, monkeypatch, connection, code, label
):
    """`lop tunnel status`, end to end from the gateway's health answer."""
    from local_operator.tunnels import cli, report

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    config.save(_stored(connection))
    api = AsyncMock()
    api.request.return_value = connection["tunnel"]
    monkeypatch.setattr(cli, "RadientTunnels", lambda *_: api)

    class FakeClient:
        def __init__(self, *args, **kwargs): ...

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, **kwargs):
            return httpx.Response(
                200,
                json={
                    "ok": False,
                    "connected": True,
                    "reason": code,
                    "detail": RELAY_DETAIL[code],
                },
            )

    fake = SimpleNamespace(AsyncClient=FakeClient, HTTPError=httpx.HTTPError)
    monkeypatch.setattr(cli, "httpx", fake)
    monkeypatch.setattr(report, "httpx", fake)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    receipt = await dispatch(parser.parse_args(["tunnel", "status"]))
    assert f"Connector: not serving — {label}" in receipt
    assert TERMINAL_DETAIL[code] in receipt
    assert "unreachable" not in receipt


def _chained(*links: BaseException) -> BaseException:
    """`links[0]` raised from `links[1]` raised from ..., like the real raise sites."""
    for outer, inner in zip(links, links[1:]):
        outer.__cause__ = inner
    return links[0]


@pytest.mark.parametrize(
    "failure",
    [
        # The shape httpx 0.28 / httpcore 1.0 actually produce (round 1, R1-1).
        lambda: _chained(httpx.ConnectTimeout(""), httpcore.ConnectTimeout(""), TimeoutError()),
        lambda: _chained(
            ValueError("wrapped"),
            httpx.ConnectTimeout(""),
            httpcore.ConnectTimeout(""),
            TimeoutError(),
        ),
        lambda: _chained(httpx.ConnectError(""), httpcore.ConnectError(""), OSError(61, "x")),
    ],
    ids=["connect-timeout", "wrapped-connect-timeout", "connect-error"],
)
def test_a_chained_connect_failure_reads_as_unreachable_not_timed_out(failure):
    from local_operator.tunnels import service

    built = failure()
    assert service.authorization_failure_reason(built) == UNREACHABLE
    assert service.classify_failure(built).reason == UNREACHABLE


@pytest.mark.asyncio
async def test_a_real_connect_timeout_reads_as_unreachable(monkeypatch):
    """The real path: httpx's own connect timeout, chain and all, from a dial that
    cannot complete inside its connect budget (the socket layer is made to stall)."""
    import anyio

    from local_operator.tunnels import service

    async def never_connects(*_args, **_kwargs):
        await asyncio.sleep(10)

    monkeypatch.setattr(anyio, "connect_tcp", never_connects)
    async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=0.05)) as client:
        with pytest.raises(httpx.ConnectTimeout) as caught:
            await client.get("http://127.0.0.1:9/")
    chain = {type(link) for link in service._failure_chain(caught.value)}
    assert TimeoutError in chain, "the builtin TimeoutError that misled the first draft"
    assert service.authorization_failure_reason(caught.value) == UNREACHABLE


@pytest.mark.asyncio
async def test_a_store_opened_for_a_cancelled_caller_is_closed(monkeypatch):
    """R1-2: cancelling the caller cannot stop the worker thread, so the store it
    finishes opening must be closed rather than left for GC."""
    import threading

    from local_operator.tunnels import api

    release = threading.Event()
    started = threading.Event()
    closed: list[bool] = []

    class SlowStore:
        def __init__(self):
            started.set()
            release.wait(5)

        def close(self):
            closed.append(True)

    monkeypatch.setattr(api, "AuthStore", SlowStore)
    task = asyncio.create_task(api._open_store())
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    for _ in range(200):
        if closed:
            break
        await asyncio.sleep(0.01)
    assert closed == [True]


@pytest.mark.asyncio
async def test_gateway_forwards_its_verified_assertion_only_to_the_pairing_filing(
    connection, signing_key
):
    """Pairing design v2 §1 item 1: the relay re-verifies the edge's assertion.

    The gateway sets ``x-lop-radient-assertion`` to the token it JUST verified, and only
    on ``POST /api/pair/request`` to the local-operator relay. A phone-sent header of
    that name never crosses (forged here), and no other path receives one.
    """
    from local_operator.tunnels import gateway as gateway_module

    seen = []

    def origin(request):
        seen.append(request)
        return httpx.Response(
            200, stream=httpx.ByteStream(b"{}"), headers={"content-type": "application/json"}
        )

    body = b'{"np":"x"}'
    async with httpx.AsyncClient(transport=httpx.MockTransport(origin)) as upstream:
        gateway = Gateway(connection, upstream, mobile_password="pw")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app()), base_url="https://" + HOST
        ) as client:
            token = proof(signing_key, method="POST", target="/api/pair/request", body=body)
            filed = await client.post(
                "/api/pair/request",
                content=body,
                headers={
                    PROOF_HEADER: token,
                    "origin": "https://" + HOST,
                    "x-lop-radient-assertion": "forged-by-the-phone",
                },
            )
            other_body = b"{}"
            other = await client.post(
                "/api/sessions",
                content=other_body,
                headers={
                    PROOF_HEADER: proof(
                        signing_key, method="POST", target="/api/sessions", body=other_body
                    ),
                    "origin": "https://" + HOST,
                    "x-lop-radient-assertion": "forged-by-the-phone",
                },
            )
    assert filed.status_code == 200 and other.status_code == 200
    assert seen[0].headers["x-lop-radient-assertion"] == token
    assert "x-lop-radient-assertion" not in seen[1].headers
    assert "x-lop-radient-assertion" not in gateway_module._REQUEST_HEADERS
