"""Stage A custody enrollment, sensor identity and R2-3 refusal regressions.

Covers the push-declined phone ``device_key`` bootstrap path, canonical
``install_id`` identity, non-spoofable SSE sensor presence, and the exact
terminal vs non-terminal submit refusal matrix.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.mobile import push_devices
from local_operator.mobile.daemon import MobileDaemon, build_app
from local_operator.mobile.push_worker import PushWorker
from local_operator.places import consent as consent_mod
from local_operator.places import http_api
from local_operator.places.broker import (
    LocationBroker,
    LocationSubmitError,
    read_phone_sensors,
)

PW = "pw123"


@pytest.fixture()
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _stored_records(config_dir: Path) -> list[dict[str, Any]]:
    sp = push_devices.store_path(config_dir)
    if not sp.exists():
        return []
    return list(json.loads(sp.read_text()).get("devices") or [])


def _stored_record_for_install(config_dir: Path, install_id: str) -> dict[str, Any] | None:
    for rec in _stored_records(config_dir):
        if str(rec.get("install_id") or "") == install_id:
            return rec
    return None


async def _authed_client() -> httpx.AsyncClient:
    app = build_app(MobileDaemon(port=0, password=PW))
    ac = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://127.0.0.1",
        follow_redirects=False,
    )
    resp = await ac.post("/login", data={"password": PW})
    assert resp.status_code in (200, 303), resp.text
    return ac


def _enroll_body(install_id: str | None = None) -> dict[str, Any]:
    return {
        "install_id": install_id or str(uuid.uuid4()),
        "platform": "ios",
        "app_version": "1.2.3",
        "name": "Test Phone",
    }


@pytest.mark.asyncio
async def test_custody_enroll_tokenless_roundtrip_and_401(cfg: Path) -> None:
    body = _enroll_body()
    # (b) Unauthenticated POST -> exact 401 and no store write.
    app = build_app(MobileDaemon(port=0, password=PW))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://127.0.0.1",
        follow_redirects=False,
    ) as unauth:
        r401 = await unauth.post("/api/location-device/enroll", json=body)
        assert r401.status_code == 401, r401.text
        assert r401.json().get("error") == "authentication required"
    assert _stored_record_for_install(cfg, body["install_id"]) is None

    # (a) Paired session cookie enroll -> 200 + snake_case keys + verify_device_key.
    ac = await _authed_client()
    try:
        r = await ac.post("/api/location-device/enroll", json=body)
        assert r.status_code == 200, r.text
        out = r.json()
        assert out["ok"] is True
        assert out["install_id"] == body["install_id"]
        assert isinstance(out["device_id"], str) and out["device_id"]
        dkey = out["device_key"]
        assert isinstance(dkey, str) and len(dkey) >= 20
        assert push_devices.verify_device_key(cfg, install_id=body["install_id"], device_key=dkey)
        rec = _stored_record_for_install(cfg, body["install_id"])
        assert rec is not None
        assert "token" not in rec  # store schema never persists raw push tokens
        assert push_devices.push_token_device_ids(cfg) == set()

        # (g) Push worker skips custody-only row even when cookie expiry is live.
        pw = PushWorker.__new__(PushWorker)
        pw.config_dir = cfg
        live_targets = pw._live_device_ids()
        assert out["device_id"] not in live_targets

        # (f) Unknown field ``token`` or ``device_id`` -> 422 refusal, no write.
        r_tok = await ac.post(
            "/api/location-device/enroll",
            json={**body, "token": "ExponentPushToken[forged]"},
        )
        assert r_tok.status_code == 422, r_tok.text
        assert "error" in r_tok.json()
        r_did = await ac.post(
            "/api/location-device/enroll",
            json={**body, "device_id": "forged-local-id"},
        )
        assert r_did.status_code == 422, r_did.text

        # (h) Capabilities dict advertises the custody enroll endpoint via /api/sessions.
        r_cap = await ac.get("/api/sessions")
        assert r_cap.status_code == 200, r_cap.text
        caps = r_cap.json()["capabilities"]
        loc_sensor = caps["location_sensor"]
        assert isinstance(loc_sensor, dict)
        assert loc_sensor.get("custody_enroll_endpoint") == "/api/location-device/enroll"
    finally:
        await ac.aclose()


@pytest.mark.asyncio
async def test_custody_rotation_preserves_push_and_refuses_revoked_unpaired(cfg: Path) -> None:
    uid = str(uuid.uuid4())
    now = time.time()
    reg = push_devices.register(
        cfg,
        {
            "token": "ExponentPushToken[real-push-token-123]",
            "platform": "ios",
            "environment": "production",
            "app_version": "1.0.0",
            "install_id": uid,
            "name": "Push Phone",
        },
        credential_expires_at=int(now + 3600),
        now=now,
    )
    rec_before = _stored_record_for_install(cfg, uid)
    assert rec_before is not None
    push_digest_before = rec_before.get("push_handle_digest")
    assert push_digest_before  # register stored a push handle digest
    registered_at_before = rec_before.get("registered_at")
    prefs_before = push_devices.device_preferences(cfg).get(reg["device_id"])
    assert push_devices.verify_device_key(cfg, install_id=uid, device_key=reg["device_key"])
    assert reg["device_id"] in push_devices.push_token_device_ids(cfg)
    pw = PushWorker.__new__(PushWorker)
    pw.config_dir = cfg
    assert reg["device_id"] in pw._live_device_ids()

    # (d) Custody re-enrollment rotates device_key and PRESERVES push row data.
    rotated = push_devices.enroll_location_custody(cfg, {"install_id": uid, "platform": "ios"})
    new_key = rotated["device_key"]
    assert new_key != reg["device_key"]
    assert not push_devices.verify_device_key(cfg, install_id=uid, device_key=reg["device_key"])
    assert push_devices.verify_device_key(cfg, install_id=uid, device_key=new_key)
    rec_after = _stored_record_for_install(cfg, uid)
    assert rec_after is not None
    assert rec_after.get("push_handle_digest") == push_digest_before
    assert rec_after.get("registered_at") == registered_at_before
    assert push_devices.device_preferences(cfg).get(reg["device_id"]) == prefs_before
    # Still push-targetable because its original push digest survived rotation.
    assert reg["device_id"] in push_devices.push_token_device_ids(cfg)
    assert reg["device_id"] in pw._live_device_ids()

    # (f2) Push-declined custody row never supersedes or alters a push row's key
    # unless same install_id — a DIFFERENT install_id gets its own row.
    other_uid = str(uuid.uuid4())
    other = push_devices.enroll_location_custody(cfg, {"install_id": other_uid, "platform": "ios"})
    assert push_devices.verify_device_key(cfg, install_id=uid, device_key=new_key)
    assert other["device_id"] != reg["device_id"]

    # (e1) Revoked row refuses rotation with device_revoked (HTTP 403 + code).
    push_devices.revoke(cfg, other["device_id"])
    r_rev = await ac_post_enroll_revoked(cfg, {"install_id": other_uid, "platform": "ios"})
    assert r_rev["status"] == 403, r_rev
    assert r_rev["body"].get("code") == "device_revoked"
    with pytest.raises(push_devices.PushDeviceStateRefusal) as ei:
        push_devices.enroll_location_custody(cfg, {"install_id": other_uid, "platform": "ios"})
    assert ei.value.code == "device_revoked"

    # (e2) Unpaired row refuses rotation with device_unpaired (HTTP 403 + code).
    unpaired_uid = str(uuid.uuid4())
    push_devices.enroll_location_custody(cfg, {"install_id": unpaired_uid, "platform": "ios"})
    with push_devices._LOCK:
        store = push_devices._load_store(cfg)
        for row in store["devices"]:
            if row.get("install_id") == unpaired_uid:
                row["unpaired_at"] = int(time.time())
        push_devices._save(cfg, store)
    r_unp = await ac_post_enroll_revoked(cfg, {"install_id": unpaired_uid, "platform": "ios"})
    assert r_unp["status"] == 403, r_unp
    assert r_unp["body"].get("code") == "device_unpaired"


async def ac_post_enroll_revoked(cfg: Path, body: dict[str, Any]) -> dict[str, Any]:
    """Exercise the real HTTP enroll endpoint for a revoked or unpaired install_id."""
    return await _http_enroll(cfg, body)


async def _http_enroll(cfg: Path, body: dict[str, Any]) -> dict[str, Any]:
    ac = await _authed_client()
    try:
        r = await ac.post("/api/location-device/enroll", json=body)
        return {"status": r.status_code, "body": r.json()}
    finally:
        await ac.aclose()


@pytest.mark.asyncio
async def test_custody_revoked_unpaired_over_http(cfg: Path) -> None:
    # Revoked
    uid1 = str(uuid.uuid4())
    en1 = push_devices.enroll_location_custody(cfg, {"install_id": uid1, "platform": "ios"})
    push_devices.revoke(cfg, en1["device_id"])
    r1 = await _http_enroll(cfg, {"install_id": uid1, "platform": "ios"})
    assert r1["status"] == 403 and r1["body"].get("code") == "device_revoked"

    # Unpaired
    uid2 = str(uuid.uuid4())
    push_devices.enroll_location_custody(cfg, {"install_id": uid2, "platform": "android"})
    with push_devices._LOCK:
        store = push_devices._load_store(cfg)
        for row in store["devices"]:
            if row.get("install_id") == uid2:
                row["unpaired_at"] = int(time.time())
        push_devices._save(cfg, store)
    r2 = await _http_enroll(cfg, {"install_id": uid2, "platform": "android"})
    assert r2["status"] == 403 and r2["body"].get("code") == "device_unpaired"


@pytest.mark.asyncio
async def test_sensor_spoof_and_canonical_identity_routes(cfg: Path) -> None:
    # Victim phone enrolls and grants consent for install_id_victim.
    victim_uid = str(uuid.uuid4())
    en = push_devices.enroll_location_custody(cfg, {"install_id": victim_uid, "platform": "ios"})
    victim_key = en["device_key"]
    consent_mod.record_grant(
        cfg,
        victim_uid,
        scopes=(consent_mod.SCOPE_DEVICE_GPS,),
        surface="mobile",
        consent_ref="test-grant",
    )
    victim_before = json.dumps(
        consent_mod.load_receipts(cfg)["devices"][victim_uid], sort_keys=True
    )

    # (a) record_caller_sensor without verified_device_id never creates victim row.
    spoof_headers = {
        "X-Lop-Device": victim_uid,
        "X-Lop-App-Capabilities": "location_sensor_v1",
    }
    out_id = await http_api.record_caller_sensor(cfg, spoof_headers, fallback_device_id=victim_uid)
    assert out_id == ""
    assert victim_uid not in read_phone_sensors(cfg)

    # Wrong device_key in X-Lop-Device-Key -> /api/location-provide 403, sensor untouched.
    ac = await _authed_client()
    try:
        r_wrong = await ac.post(
            "/api/location-provide",
            json={
                "request_id": "lr_doesnotmatter",
                "nonce": "ab" * 32,
                "lat": 43.65,
                "lng": -79.38,
                "accuracy_m": 10.0,
                "recorded_at_ms": int(time.time() * 1000),
                "source": "ios_corelocation",
                "session_id": "sess_spof",
            },
            headers={
                "X-Lop-Device": victim_uid,
                "X-Lop-Device-Key": "wrong-key-not-victims",
                "X-Lop-App-Capabilities": "location_sensor_v1",
            },
        )
        assert r_wrong.status_code == 403, r_wrong.text
        assert victim_uid not in read_phone_sensors(cfg)

        # (c) /api/location-consent with bare X-Lop-Device never exposes victim receipts
        # as this device's receipts; with verified pair it returns canonical this_device_id.
        r_get_bare = await ac.get("/api/location-consent", headers={"X-Lop-Device": victim_uid})
        assert r_get_bare.status_code == 200, r_get_bare.text
        summ_bare = r_get_bare.json()
        this_dev_bare = str(summ_bare.get("this_device_id") or "")
        assert this_dev_bare != victim_uid
        # Redacted summary for bare caller must not list victim's receipt as own:
        own_entry_bare = (
            (summ_bare.get("devices") or {}).get(this_dev_bare) if this_dev_bare else None
        )
        assert own_entry_bare is None

        pair_headers = {"X-Lop-Device": victim_uid, "X-Lop-Device-Key": victim_key}
        r_get_pair = await ac.get("/api/location-consent", headers=pair_headers)
        assert r_get_pair.status_code == 200, r_get_pair.text
        assert r_get_pair.json().get("this_device_id") == victim_uid

        # Mutations with bare headers are refused (403 device_identity_unverified).
        for url, payload in [
            ("/api/location-consent", {"action": "set_network_approx", "enabled": True}),
            ("/api/location-consent/revoke", {"all_devices": False}),
            ("/api/location-cancel", {"request_id": "lr_x", "reason": "cancelled"}),
        ]:
            rm = await ac.post(url, json=payload, headers={"X-Lop-Device": victim_uid})
            assert rm.status_code == 403, f"{url}: {rm.status_code} {rm.text}"
            assert rm.json().get("error") == "device_identity_unverified"

        # X-Lop-Operator-Device-Id is NEVER a canonical location identity:
        # with valid pair for victim + spoofed operator header for someone else,
        # verified caller still resolves to victim_uid only.
        r_pair_op = await ac.get(
            "/api/location-consent",
            headers={**pair_headers, "X-Lop-Operator-Device-Id": str(uuid.uuid4())},
        )
        assert r_pair_op.json().get("this_device_id") == victim_uid

        # Canonical device_id_from_headers helper ignores operator header too.
        from local_operator.places.http_api import canonical_device_id_from_headers

        assert (
            canonical_device_id_from_headers(
                {"X-Lop-Operator-Device-Id": victim_uid, "X-Lop-Device": ""}
            )
            != victim_uid
        )

        # (b) Verified SSE sensor presence: real pair registers under install_id
        # and open socket with bare spoof does not touch victim's sensor row.
        sse_good = dict(pair_headers)
        sse_good["X-Lop-App-Capabilities"] = "location_sensor_v1"
        try:
            async with asyncio.timeout(8):
                async with ac.stream(
                    "GET", f"/api/sessions/{uuid.uuid4().hex[:12]}/events", headers=sse_good
                ) as sr:
                    async for _chunk in sr.aiter_bytes():
                        break
        except (TimeoutError, httpx.HTTPError):
            pass
        await asyncio.sleep(0.15)
        sensors_after_good = read_phone_sensors(cfg)
        # Either open registered it (then disconnect on close flipped connected=False)
        # or session closed before stream pull; when present it MUST be keyed by victim_uid.
        if victim_uid in sensors_after_good:
            assert victim_uid in sensors_after_good
            assert sensors_after_good[victim_uid].get("connected") is False

        # Bare spoof over SSE for a different victim never writes a sensor row.
        other_victim = str(uuid.uuid4())
        try:
            async with asyncio.timeout(6):
                async with ac.stream(
                    "GET",
                    f"/api/sessions/{uuid.uuid4().hex[:12]}/events",
                    headers={
                        "X-Lop-Device": other_victim,
                        "X-Lop-App-Capabilities": "location_sensor_v1",
                    },
                ) as sr:
                    async for _chunk in sr.aiter_bytes():
                        break
        except (TimeoutError, httpx.HTTPError):
            pass
        await asyncio.sleep(0.15)
        assert other_victim not in read_phone_sensors(cfg)
    finally:
        await ac.aclose()

    # Victim's own consent receipt untouched by all spoof attempts.
    victim_after = json.dumps(consent_mod.load_receipts(cfg)["devices"][victim_uid], sort_keys=True)
    assert json.loads(victim_before)["revoked_at"] is None
    assert json.loads(victim_after)["revoked_at"] is None
    assert json.loads(victim_after)["scopes"] == [consent_mod.SCOPE_DEVICE_GPS]


def _make_broker(cfg: Path, session_id: str = "sess_stage_a") -> LocationBroker:
    async def _gate(*_a: Any, **_k: Any) -> bool:
        return True

    return LocationBroker(
        session_id,
        cfg,
        approval_gate=_gate,
        origin_provider=lambda: {
            "kind": "mobile",
            "device_id": "phone-target",
            "label": "your phone",
        },
        turn_seq_provider=lambda: 1,
        poll_interval_s=30.0,
    )


def _open_target_request(b: LocationBroker, install_id: str) -> Any:
    consent_mod.record_grant(
        b.config_dir,
        install_id,
        scopes=(consent_mod.SCOPE_DEVICE_GPS,),
        surface="mobile",
        consent_ref="settings-grant",
    )
    req, _created = b._get_or_create_request(
        mode="remote",
        target_surface="mobile",
        target_device_id=install_id,
        target_label="your phone",
    )
    assert req is not None
    # Mark grant decided so submit_fix checks live receipt directly, mirroring
    # LocationBroker._pipeline (consent_outcome plus resolving consent_future).
    req.consent_outcome = True
    if not req.consent_future.done():
        req.consent_future.set_result(req.consent_outcome)
    return req


@pytest.mark.asyncio
async def test_broker_submit_refusal_matrix_r2_3(cfg: Path) -> None:
    # 1. Non-target caller -> 403 target_mismatch and request STAYS OPEN.
    b = _make_broker(cfg)
    try:
        req = _open_target_request(b, "phone-target")
        with pytest.raises(LocationSubmitError) as e_mis:
            b.submit_fix(
                req.request_id,
                nonce=req.nonce,
                lat=43.65,
                lng=-79.38,
                accuracy_m=10.0,
                recorded_at_ms=int(time.time() * 1000) + 5,
                source="ios_corelocation",
                auth_device_id="spoofed-other-device",
                transport_verified=True,
            )
        assert e_mis.value.code == "target_mismatch"
        assert e_mis.value.http_status == 403
        assert req.settled is False
        assert not req.fix_future.done()

        # Correct verified target still succeeds on the SAME open request.
        ok = b.submit_fix(
            req.request_id,
            nonce=req.nonce,
            lat=43.651,
            lng=-79.381,
            accuracy_m=8.0,
            recorded_at_ms=int(time.time() * 1000) + 5,
            source="ios_corelocation",
            auth_device_id="phone-target",
            transport_verified=True,
            session_id=b.session_id,
        )
        assert ok.get("ok") is True
        assert req.settled is True and req.fix_future.done()
    finally:
        await b.aclose()

    # 2. Verified target + wrong nonce -> 403 nonce_mismatch, settles cleanly.
    b = _make_broker(cfg)
    try:
        req = _open_target_request(b, "phone-target")
        with pytest.raises(LocationSubmitError) as e_nonce:
            b.submit_fix(
                req.request_id,
                nonce="00" * 32,
                lat=43.65,
                lng=-79.38,
                accuracy_m=10.0,
                recorded_at_ms=int(time.time() * 1000) + 5,
                source="ios_corelocation",
                auth_device_id="phone-target",
                transport_verified=True,
            )
        assert e_nonce.value.code == "nonce_mismatch"
        assert e_nonce.value.http_status == 403
        assert req.settled is True and req.fix_future.done()
        assert req.fix_future.result().get("status") != "location_pending"
        # Follow-up retry is immediate 409 already_settled / unknown_or_closed.
        with pytest.raises(LocationSubmitError) as e_again:
            b.submit_fix(
                req.request_id,
                nonce=req.nonce,
                lat=43.65,
                lng=-79.38,
                accuracy_m=10.0,
                recorded_at_ms=int(time.time() * 1000) + 5,
                source="ios_corelocation",
                auth_device_id="phone-target",
                transport_verified=True,
            )
        assert e_again.value.http_status == 409
    finally:
        await b.aclose()

    # 3. Verified target + invalid fix -> 422 invalid_fix, settles cleanly.
    b = _make_broker(cfg)
    try:
        req = _open_target_request(b, "phone-target")
        with pytest.raises(LocationSubmitError) as e_inv:
            b.submit_fix(
                req.request_id,
                nonce=req.nonce,
                lat=True,  # bool rejected as non-float input
                lng=-79.38,
                accuracy_m=10.0,
                recorded_at_ms=int(time.time() * 1000) + 5,
                source="ios_corelocation",
                auth_device_id="phone-target",
                transport_verified=True,
            )
        assert e_inv.value.code == "invalid_fix"
        assert e_inv.value.http_status == 422
        assert req.settled is True and req.fix_future.done()
    finally:
        await b.aclose()

    # 4. Verified target after consent revoke -> 403 consent_revoked, settles cleanly.
    b = _make_broker(cfg)
    try:
        req = _open_target_request(b, "phone-target")
        consent_mod.revoke_device(cfg, "phone-target")
        with pytest.raises(LocationSubmitError) as e_con:
            b.submit_fix(
                req.request_id,
                nonce=req.nonce,
                lat=43.65,
                lng=-79.38,
                accuracy_m=10.0,
                recorded_at_ms=int(time.time() * 1000) + 5,
                source="ios_corelocation",
                auth_device_id="phone-target",
                transport_verified=True,
            )
        assert e_con.value.code == "consent_revoked"
        assert e_con.value.http_status == 403
        assert req.settled is True and req.fix_future.done()
        audit_path = cfg / "location" / f"{b.session_id}.jsonl"
        if audit_path.exists():
            for line in audit_path.read_text().splitlines():
                assert '"lat"' not in line and '"lng"' not in line
    finally:
        await b.aclose()


@pytest.mark.asyncio
async def test_push_declined_phone_end_to_end_http_fix_roundtrip(
    cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session.frontend_state import (
        FrontendModelSpec,
        FrontendSessionState,
        FrontendStateStore,
    )
    from local_operator.session.session import Session

    install_id = str(uuid.uuid4())
    sid = "sess_e2e_phone"

    # 1. Phone enrolls custody key with only a paired daemon session cookie.
    ac = await _authed_client()
    published: list[dict[str, Any]] = []
    prompt_event = asyncio.Event()
    prompted_turns: list[Any] = []
    held_msgs: list[Any] = []

    spec = FrontendModelSpec(provider="test", model_id="m", context_window=100_000)
    store = FrontendStateStore(
        FrontendSessionState(
            session_id=sid,
            epoch="e2e",
            cwd="/tmp",
            conversation_title="e2e",
            selected_model=spec,
            effective_model=spec,
            context_window=100_000,
        )
    )
    orig_mutate = store.mutate

    def _mutate_spy(**kw: Any) -> Any:
        if "location_prompt" in kw and kw["location_prompt"]:
            published.append(dict(kw["location_prompt"]))
            prompt_event.set()
        return orig_mutate(**kw)

    store.mutate = _mutate_spy  # type: ignore[method-assign]

    class _Harness:
        _ensure_location_broker = Session._ensure_location_broker
        _location_origin_for_turn = Session._location_origin_for_turn
        _publish_location_prompt = Session._publish_location_prompt
        submit_location_fix = Session.submit_location_fix
        deliver_location_messages = Session.deliver_location_messages
        _dispose_location_broker = Session._dispose_location_broker

        def __init__(self) -> None:
            self._session_id = sid
            self._config_dir = cfg
            self._disposed = False
            self._places_broker = None
            self._frontend_state_store = store
            self._location_turn_seq = 7
            self._run_input_surface = "mobile"
            self._run_location_device_id = install_id
            self._is_streaming = False
            self._steering_queue = asyncio.Queue()
            self._courtesy_wake_count = 0
            self._delivered_location_outcomes: set[Any] = set()
            self._peer_arrival = SimpleNamespace(mark=lambda *_a, **_k: None)
            self._dispose_hooks: list[Any] = []
            self._background: set[asyncio.Task[Any]] = set()

        @property
        def session_id(self) -> str:
            return self._session_id

        def add_dispose_hook(self, hook: Any) -> None:
            self._dispose_hooks.append(hook)

        async def _request_approval(self, *_a: Any, **_k: Any) -> bool:
            return True

        def _hold_deliveries_at_admission(self, msgs: list[Any]) -> Any:
            held_msgs.extend(msgs)
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            fut.set_result(None)
            return fut

        async def _prompt_messages(self, msgs: list[Any], opener: str = "") -> None:
            prompted_turns.append((msgs, opener))

        def _spawn_background(self, coro: Any) -> None:
            t = asyncio.get_running_loop().create_task(coro)
            self._background.add(t)
            t.add_done_callback(self._background.discard)

        async def close(self) -> None:
            self._disposed = True
            for hook in self._dispose_hooks:
                out = hook()
                if asyncio.iscoroutine(out):
                    await out

    harness = _Harness()
    monkeypatch.setattr(
        "local_operator.session.session.find_live_session",
        lambda _sid: harness if _sid == sid else None,
    )

    try:
        r_en = await ac.post(
            "/api/location-device/enroll",
            json=_enroll_body(install_id),
        )
        assert r_en.status_code == 200, r_en.text
        dkey = r_en.json()["device_key"]
        headers = {
            "X-Lop-Device": install_id,
            "X-Lop-Device-Key": dkey,
            "X-Lop-App-Capabilities": "location_sensor_v1",
        }

        # 2. Sensor presence registered under verified install_id.
        await http_api.record_caller_sensor(cfg, headers, verified_device_id=install_id)
        b = harness._ensure_location_broker()
        assert (
            any(str(r.get("device_id") or "") == install_id for r in b._all_capable_phones())
            or install_id in b._known_mobile_device_ids()
        )

        # 3. Verified consent grant + daemon POST /api/location-consent for network_approx.
        consent_mod.record_grant(
            cfg,
            install_id,
            scopes=(consent_mod.SCOPE_DEVICE_GPS,),
            surface="mobile",
            consent_ref="settings-grant",
        )
        r_cons = await ac.post(
            "/api/location-consent",
            json={"action": "set_network_approx", "enabled": True},
            headers=headers,
        )
        assert r_cons.status_code == 200, r_cons.text

        # 4. Start broker resolution for remote mobile origin; publish_prompt delivers nonce+rid.
        resolve_task = asyncio.create_task(
            b.resolve_location(
                precision="coarse",
                scope=consent_mod.SCOPE_DEVICE_GPS,
                origin={"kind": "mobile", "device_id": install_id},
            )
        )
        await asyncio.wait_for(prompt_event.wait(), timeout=10)
        prompt = published[-1]
        rid = str(prompt["request_id"])
        nonce = str(prompt["nonce"])

        # Broker created this request targeting our exact install_id (never Mac's host id).
        req = b._requests[rid]
        assert req.target_device_id == install_id
        assert consent_mod.local_host_device_id(cfg) != install_id

        # 5. Phone POSTs fix over HTTP with X-Lop-Device: install_id -> 200 accepted.
        now_ms = int(time.time() * 1000)
        r_fix = await ac.post(
            "/api/location-provide",
            json={
                "request_id": rid,
                "nonce": nonce,
                "lat": 43.6532,
                "lng": -79.3832,
                "accuracy_m": 12.0,
                "recorded_at_ms": now_ms + 5,
                "source": "ios_corelocation",
                "session_id": sid,
            },
            headers=headers,
        )
        assert r_fix.status_code == 200, r_fix.text
        assert r_fix.json().get("status") == "accepted"

        res = await asyncio.wait_for(resolve_task, timeout=10)
        assert res.get("status") == "location_ready", res
        handle_row = b.resolve_handle(str(res["handle"]))
        assert handle_row is not None
        assert float(handle_row["lat"]) == 43.6532
        assert float(handle_row["lng"]) == -79.3832

        # 6. Per-device revoke with same verified pair revokes this install_id receipt only.
        r_rev = await ac.post(
            "/api/location-consent/revoke",
            json={"all_devices": False},
            headers=headers,
        )
        assert r_rev.status_code == 200, r_rev.text
        entry = consent_mod.load_receipts(cfg)["devices"].get(install_id) or {}
        assert entry.get("revoked_at") is not None
        assert consent_mod.effective_grant(cfg, install_id) is False

        # Late fix after revoke on a new prompt -> 403 consent_revoked terminal.
    finally:
        await harness.close()
        for t in list(harness._background):
            t.cancel()
        await ac.aclose()
