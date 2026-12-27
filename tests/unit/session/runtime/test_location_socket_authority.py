"""S-2a regression tests: a control_key-only socket cannot self-select ``daemon``
(or use ``location_provide_local``/``location_cancel*``) to forge or cancel a
phone's location prompt, while proven ``operator_cap`` / ``operator_sig`` paths
still succeed end-to-end over real loopback TCP sockets.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.approval import (
    mint_operator_cap,
    operator_nonce,
    request_proof,
    reset_operator_caps_for_tests,
)
from local_operator.paths import config_dir
from local_operator.places import consent as consent_mod
from local_operator.places.broker import LocationBroker, LocationSubmitError
from tests.unit.places.test_stage_a_custody import _make_broker, _open_target_request
from tests.unit.session.runtime.test_approval_authority_seam import _serve


def _fix_fields() -> dict[str, Any]:
    return {
        "lat": 11.111111,
        "lng": 22.222222,
        "accuracy_m": 5.0,
        "recorded_at_ms": int(time.time() * 1000),
        "source": "ios_corelocation",
    }


async def _raw_dial(
    port: int, auth: dict[str, Any]
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write((json.dumps(auth) + "\n").encode())
    await writer.drain()
    # Consume welcome frame (and any immediate pushes) so replies match by req.
    await asyncio.wait_for(reader.readline(), timeout=5.0)
    return reader, writer


async def _rpc(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    req_id: int,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    writer.write((json.dumps({"req": req_id, **payload}) + "\n").encode())
    await writer.drain()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        raw = await asyncio.wait_for(reader.readline(), timeout=5.0)
        if not raw:
            return None
        obj = json.loads(raw.decode("utf-8", "replace"))
        if obj.get("req") == req_id:
            return obj
    return None


def _wire_broker(live: Any, broker: LocationBroker) -> None:
    async def submit_location_fix(frame: dict[str, Any], **kw: Any) -> dict[str, Any]:
        try:
            return broker.submit_fix(
                request_id=str(frame.get("request_id") or ""),
                nonce=str(frame.get("nonce") or ""),
                lat=frame.get("lat"),
                lng=frame.get("lng"),
                accuracy_m=frame.get("accuracy_m"),
                recorded_at_ms=frame.get("recorded_at_ms"),
                source=str(frame.get("source") or "ios_corelocation"),
                auth_device_id=kw.get("auth_device_id"),
                cert_device_id=kw.get("cert_device_id"),
                sig_verified=bool(kw.get("sig_verified", False)),
                transport_verified=bool(kw.get("transport_verified", False)),
            )
        except LocationSubmitError as exc:
            return {
                "ok": False,
                "consumed": False,
                "status": exc.code,
                "error": exc.code,
                "code": exc.code,
                "http_status": exc.http_status,
            }

    async def cancel_location_request(
        request_id: str,
        reason: str = "cancelled",
        by_device_id: str | None = None,
        by_transport_verified: bool = False,
        by_local_operator: bool = False,
    ) -> dict[str, Any]:
        return broker.cancel_request(
            request_id,
            reason=reason,
            by_device_id=by_device_id,
            by_transport_verified=by_transport_verified,
            by_local_operator=by_local_operator,
        )

    live.handle.submit_location_fix = submit_location_fix
    live.handle.cancel_location_request = cancel_location_request


@pytest.mark.asyncio
@pytest.mark.parametrize("client_field", [None, "daemon", "LOCAL"])
async def test_control_key_only_socket_cannot_forge_provide_or_local_provide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client_field: str | None
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    reset_operator_caps_for_tests()
    cap = mint_operator_cap()
    live = await _serve(tmp_path, operator_cap=cap, operator_anchor=None)
    root_cd = config_dir()
    dev = "victim_phone_install_1234"
    broker = _make_broker(root_cd, session_id=live.record.session_id)
    _wire_broker(live, broker)
    req = _open_target_request(broker, dev)

    auth: dict[str, Any] = {"key": live.record.control_key}
    if client_field is not None:
        auth["client"] = client_field
    reader, writer = await _raw_dial(live.record.control_port, auth)
    try:
        for op in ("location_provide", "location_provide_local"):
            reply = await _rpc(
                reader,
                writer,
                1001,
                {
                    "op": op,
                    "request_id": req.request_id,
                    "nonce": req.nonce,
                    **_fix_fields(),
                    "relay_auth_device_id": dev,
                    "transport_verified": True,
                    "by_transport_verified": True,
                },
            )
            assert reply is not None
            assert not (reply.get("ok") is True and reply.get("detail") == "accepted"), reply
            assert (
                reply.get("error_code")
                in (
                    "operator_authority_required",
                    "operator_authority_unconfigured",
                )
                or reply.get("op") == "error"
            ), reply
            assert req.fix_future.done() is False
            assert req.state != "completed"

        # Also send bare auth_device_id in frame — must never reach broker verified.
        assert consent_mod.denial_suppression(root_cd, dev, turn_seq=1)[0] is False
    finally:
        writer.close()
        await broker.aclose()
        await live.close(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_field", [None, "daemon", "LOCAL"])
@pytest.mark.parametrize("op", ["location_cancel", "location_cancel_local"])
@pytest.mark.parametrize("send_relay_id", [True, False])
async def test_control_key_only_socket_cannot_cancel_or_decline_phone_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client_field: str | None,
    op: str,
    send_relay_id: bool,
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    reset_operator_caps_for_tests()
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=None)
    root_cd = config_dir()
    dev = "victim_phone_install_1234"
    broker = _make_broker(root_cd, session_id=live.record.session_id)
    _wire_broker(live, broker)
    req = _open_target_request(broker, dev)

    auth: dict[str, Any] = {"key": live.record.control_key}
    if client_field is not None:
        auth["client"] = client_field
    reader, writer = await _raw_dial(live.record.control_port, auth)
    try:
        payload: dict[str, Any] = {
            "op": op,
            "request_id": req.request_id,
            "reason": "declined",
        }
        if send_relay_id:
            payload["relay_auth_device_id"] = dev
        reply = await _rpc(reader, writer, 2002, payload)
        assert reply is not None
        assert reply.get("op") == "error" or reply.get("error_code") in (
            "operator_authority_required",
            "operator_authority_unconfigured",
        ), reply
        assert not req.settled and not req.fix_future.done() and not req.settled
        assert req.fix_future.done() is False
        assert consent_mod.denial_suppression(root_cd, dev, turn_seq=1)[0] is False
    finally:
        writer.close()
        await broker.aclose()
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_operator_cap_socket_daemon_courier_and_local_cancel_still_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    reset_operator_caps_for_tests()
    cap = mint_operator_cap()
    live = await _serve(tmp_path, operator_cap=cap, operator_anchor=None)
    root_cd = config_dir()
    dev = "victim_phone_install_1234"
    broker = _make_broker(root_cd, session_id=live.record.session_id)
    _wire_broker(live, broker)

    nonce = operator_nonce()
    auth = {"key": live.record.control_key, "client": "daemon", "operator_nonce": nonce}
    reader, writer = await _raw_dial(live.record.control_port, auth)
    # Read welcome to obtain operator_salt (already consumed first line in _raw_dial,
    # so compute from conn state on server side via request_proof over the nonce/salt
    # by dialing with helper that captures welcome instead).
    writer.close()
    # Re-dial capturing welcome explicitly.
    reader, writer = await asyncio.open_connection("127.0.0.1", live.record.control_port)
    writer.write((json.dumps(auth) + "\n").encode())
    await writer.drain()
    welcome = json.loads((await asyncio.wait_for(reader.readline(), timeout=5.0)).decode())
    salt = str(welcome.get("operator_salt") or "")
    assert salt
    proof = request_proof(cap, client_nonce=nonce, server_salt=salt)
    try:
        # 1. Verified daemon courier path: relay_auth_device_id + operator_cap proof.
        req1 = _open_target_request(broker, dev)
        reply = await _rpc(
            reader,
            writer,
            3001,
            {
                "op": "location_provide",
                "request_id": req1.request_id,
                "nonce": req1.nonce,
                **_fix_fields(),
                "lat": 43.65,
                "lng": -79.38,
                "relay_auth_device_id": dev,
                "operator_cap": proof,
            },
        )
        assert reply is not None and reply.get("ok") is True, reply
        assert req1.fix_future.done()
        assert req1.state in ("completed", "location_ready", "settled") or req1.settled

        # 2. Local desktop cancel with operator_cap and by_device_id omitted.
        req2 = _open_target_request(broker, dev)
        creply = await _rpc(
            reader,
            writer,
            3002,
            {
                "op": "location_cancel_local",
                "request_id": req2.request_id,
                "reason": "cancelled",
                "operator_cap": proof,
            },
        )
        assert creply is not None and creply.get("op") == "ack", creply
        assert req2.settled is True
    finally:
        writer.close()
        await broker.aclose()
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_broker_bare_auth_device_id_and_unverified_cancel_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    cfg = tmp_path / "cfg"
    cfg.mkdir(parents=True, exist_ok=True)
    dev = "victim_phone_install_1234"
    b = _make_broker(cfg, session_id="sess_neg")
    try:
        req = _open_target_request(b, dev)
        with pytest.raises(LocationSubmitError) as exc:
            b.submit_fix(
                req.request_id,
                nonce=req.nonce,
                lat=11.11,
                lng=22.22,
                accuracy_m=5.0,
                recorded_at_ms=int(time.time() * 1000),
                auth_device_id=dev,
            )
        assert exc.value.code == "target_mismatch"
        assert req.settled is False

        out_cancel = b.cancel_request(req.request_id, reason="declined", by_device_id=dev)
        assert out_cancel["status"] == "ignored"
        assert b.cancel_request(req.request_id, reason="declined")["status"] == "ignored"
        assert req.settled is False
        assert consent_mod.denial_suppression(cfg, dev, turn_seq=1)[0] is False
    finally:
        await b.aclose()


@pytest.mark.asyncio
async def test_local_desktop_provide_local_and_user_cancel_with_operator_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    reset_operator_caps_for_tests()
    cap = mint_operator_cap()
    live = await _serve(tmp_path, operator_cap=cap, operator_anchor=None)
    root_cd = config_dir()
    host_id = consent_mod.local_host_device_id(root_cd)
    consent_mod.grant_local_device_tty(root_cd, surface="cli")
    broker = _make_broker(root_cd, session_id=live.record.session_id)
    _wire_broker(live, broker)

    nonce = operator_nonce()
    reader, writer = await asyncio.open_connection("127.0.0.1", live.record.control_port)
    writer.write(
        (
            json.dumps(
                {"key": live.record.control_key, "client": "attach", "operator_nonce": nonce}
            )
            + "\n"
        ).encode()
    )
    await writer.drain()
    welcome = json.loads((await asyncio.wait_for(reader.readline(), timeout=5.0)).decode())
    salt = str(welcome.get("operator_salt") or "")
    assert salt
    proof = request_proof(cap, client_nonce=nonce, server_salt=salt)
    try:
        # Local desktop prompt targeted at this host's device id, no relay_auth_device_id.
        req1, _ = broker._get_or_create_request(
            mode="local",
            target_surface="desktop",
            target_device_id=host_id,
            target_label="This Mac",
        )
        assert req1 is not None
        req1.consent_outcome = True
        if not req1.consent_future.done():
            req1.consent_future.set_result(True)
        reply = await _rpc(
            reader,
            writer,
            4001,
            {
                "op": "location_provide_local",
                "request_id": req1.request_id,
                "nonce": req1.nonce,
                "lat": 43.65,
                "lng": -79.38,
                "accuracy_m": 10.0,
                "recorded_at_ms": int(time.time() * 1000),
                "source": "mac_helper",
                "operator_cap": proof,
            },
        )
        assert reply is not None and reply.get("op") == "ack" and reply.get("ok") is True, reply
        assert req1.fix_future.done()
        assert req1.fix_future.result().get("lat") == 43.65

        # Legitimate local user Cancel (Esc) with operator_cap and no by_device_id.
        req2, _ = broker._get_or_create_request(
            mode="local",
            target_surface="desktop",
            target_device_id=host_id,
            target_label="This Mac",
        )
        assert req2 is not None
        creply = await _rpc(
            reader,
            writer,
            4002,
            {
                "op": "location_cancel_local",
                "request_id": req2.request_id,
                "reason": "cancelled",
                "operator_cap": proof,
            },
        )
        assert creply is not None and creply.get("ok") is True, creply
        assert req2.settled is True
        assert broker._current_prompt is None
        assert consent_mod.read_location_access_setting(root_cd) != "deny"
    finally:
        writer.close()
        await broker.aclose()
        await live.close(tmp_path)
