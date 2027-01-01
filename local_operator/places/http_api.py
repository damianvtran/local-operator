"""Shared HTTP logic for location consent & Maps proxy routes.

Consumed by BOTH ``local_operator/server/routes/location.py`` (``serve`` desktop
plane) and ``local_operator/mobile/daemon.py`` (relay/phone plane) so wire shapes,
consent semantics and token handling cannot drift between the two servers.

Invariants:
- Caller/device identity comes ONLY from authenticated transport headers or
  verified loopback desktop identity — NEVER from body ``device_id``.
- Responses NEVER include Radient bearer tokens, ``notice_sha256`` or coordinates.
- Receipt writes go through ``consent.py`` (flock + atomic 0600 + ``consent_epoch``).
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Mapping, TypeGuard

from starlette.responses import JSONResponse, Response

from local_operator.places import consent as consent_mod
from local_operator.places.broker import read_phone_sensors, record_phone_sensor
from local_operator.places.client import (
    MapsClient,
    MapsClientError,
    sanitize_upstream_message,
)

PLACE_ID_RE = re.compile(r"^[A-Za-z0-9_:-]{1,128}$")
MAX_PROXY_BODY_BYTES = 32 * 1024
DETAILS_VALUES = frozenset({"pro", "rich", "address"})
STATICMAP_ALLOWED_KEYS = frozenset(
    {"size", "maptype", "center", "zoom", "markers", "route", "language", "region"}
)
FIX_SOURCES = frozenset(
    {
        "browser_geolocation",
        "macos_corelocation",
        "ios_corelocation",
        "android_fused",
        "desktop_corelocation",
        "web_geolocation",
        "swift_helper",
        "corelocation",
    }
)
STATICMAP_SIZES = frozenset({"compact", "card", "wide"})
CANCEL_REASON_MAP = {
    "cancelled": "cancelled",
    "user_cancelled": "cancelled",
    "declined": "declined",
    "user_declined": "declined",
    "os_denied": "os_denied",
    "fix_failed": "cancelled",
    "capture_failed": "cancelled",
    "timeout": "cancelled",
}
FIX_BODY_REQUIRED = frozenset(
    {"request_id", "nonce", "lat", "lng", "accuracy_m", "recorded_at_ms", "source"}
)
FIX_BODY_ALLOWED = FIX_BODY_REQUIRED | {"os_reduced_accuracy", "session_id"}


def canonical_device_id_from_headers(headers: Mapping[str, str], *, fallback: str = "") -> str:
    """Canonical phone location ``install_id`` header (``X-Lop-Device``) only.

    Never falls back to ``X-Lop-Operator-Device-Id``: operator device id is an
    optional push-link hardware id, and mixing it with ``install_id`` forked a
    phone's identity before vs after custody enrollment (target_mismatch on fix
    submit and missed revoke on earlier receipts). Callers that need a TRUSTED
    identity must still verify ``X-Lop-Device-Key`` via ``verify_device_key``.
    """
    try:
        get = headers.get
        primary = get("x-lop-device") or get("X-Lop-Device")
    except AttributeError:
        return fallback
    if isinstance(primary, str) and primary.strip():
        return primary.strip()[:128]
    return fallback


def app_caps_from_headers(headers: Mapping[str, str]) -> list[str]:
    raw = headers.get("x-lop-app-capabilities") or headers.get("X-Lop-App-Capabilities") or ""
    if not isinstance(raw, str):
        return []
    tokens = [t.strip() for part in raw.split(",") for t in part.split() if t.strip()]
    return sorted(set(tokens))[:32]


async def record_caller_sensor(
    config_dir: Path | str,
    headers: Mapping[str, str],
    *,
    fallback_device_id: str = "",
    connected: bool = True,
    verified_device_id: str | None = None,
) -> str:
    """Record phone sensor capabilities ONLY under a verified ``install_id``.

    NEVER derives sensor ``device_id`` from raw request headers: a bare
    unverified ``X-Lop-Device`` (or SSE header) could otherwise spoof a victim
    phone's sensor presence and get prompts steered to it. Callers must pass
    ``verified_device_id`` from ``_verify_location_key_sync`` (custody key proof).
    ``fallback_device_id`` is accepted for signature compatibility and ignored.
    """
    del fallback_device_id
    dev = (
        verified_device_id.strip()[:128]
        if isinstance(verified_device_id, str) and verified_device_id.strip()
        else ""
    )
    caps = app_caps_from_headers(headers)
    if dev:
        await asyncio.to_thread(
            record_phone_sensor,
            config_dir,
            dev,
            app_capabilities=caps,
            connected=connected,
            surface_kind="mobile",
        )
    return dev


def mark_sensor_disconnected(
    config_dir: Path | str, device_id: str, *, caps: list[str] | None = None
) -> None:
    if not device_id:
        return
    prev = read_phone_sensors(config_dir).get(device_id) or {}
    record_phone_sensor(
        config_dir,
        device_id,
        app_capabilities=caps if caps is not None else prev.get("app_capabilities"),
        connected=False,
        label=str(prev.get("label") or ""),
        surface_kind=str(prev.get("surface_kind") or "mobile"),
    )


def _safe_prompt(prompt: Any) -> dict[str, Any] | None:
    if not isinstance(prompt, dict):
        return None
    allowed = (
        "request_id",
        "session_id",
        "kind",
        "nonce",
        "created_at_ms",
        "expires_at_ms",
        "precision",
        "origin",
        "target_surface",
        "target_device_id",
        "status",
        "prompt",
    )
    return {k: prompt[k] for k in allowed if k in prompt}


def full_redacted_summary(
    config_dir: Path | str,
    *,
    this_device_id: str,
    active_prompt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Union summary shape carrying both flat aliases and nested ``privacy``/``receipts``."""
    out = consent_mod.redacted_summary(config_dir, this_device_id=this_device_id)
    access = out["privacy_location_access"]
    precision = out["privacy_location_precision"]
    ip_fb = out["privacy_location_ip_fallback"]
    out["privacy"] = {
        "location_access": access,
        "location_precision": precision,
        "location_ip_fallback": ip_fb,
    }
    out["receipts"] = {row["device_id"]: dict(row) for row in out.get("devices", [])}
    out["active_prompt"] = _safe_prompt(active_prompt)
    return out


def _err(status: int, code: str, message: str | None = None) -> JSONResponse:
    body: dict[str, Any] = {"error": code}
    if message:
        body["message"] = message[:200]
    return JSONResponse(body, status_code=status)


def _valid_bool_field(body: dict[str, Any], key: str, default: bool | None = None) -> bool | None:
    if key not in body:
        return default
    val = body[key]
    return val if type(val) is bool else None  # noqa: E721 — strict JSON bool, never 0/1


def serve_post_consent(
    config_dir: Path | str,
    body: Any,
    *,
    this_device_id: str,
    active_prompt: dict[str, Any] | None = None,
) -> Response:
    """Settings toggle for ``network_approx`` ONLY — never mints ``device_gps``.

    Device-GPS consent is person-only and belongs exclusively to the Layer-1
    ``person_only`` approval card (X-4 / UI S-2). Body ``device_id`` is refused
    so an HTTP caller cannot write receipts onto another device's key.
    """
    if not isinstance(body, dict) or not set(body) <= {"scope", "enabled"}:
        return _err(422, "invalid_fields")
    scope = body.get("scope")
    enabled = _valid_bool_field(body, "enabled")
    if scope != "network_approx":
        return _err(403, "person_only_required")
    if enabled is None:
        return _err(422, "invalid_input")
    consent_mod.set_network_approx_scope(config_dir, this_device_id, enabled, surface="settings")
    return JSONResponse(
        full_redacted_summary(
            config_dir, this_device_id=this_device_id, active_prompt=active_prompt
        )
    )


def serve_post_revoke(
    config_dir: Path | str,
    body: Any,
    *,
    this_device_id: str,
    active_prompt: dict[str, Any] | None = None,
) -> Response:
    if not isinstance(body, dict) or not set(body) <= {"device_id", "block_all"}:
        return _err(422, "invalid_fields")
    block_all = _valid_bool_field(body, "block_all", False)
    if block_all is None:
        return _err(422, "invalid_input")
    if block_all:
        consent_mod.revoke_all(config_dir, block_all=True)
    else:
        dev = body.get("device_id")
        if dev is None:
            dev = this_device_id
        elif not isinstance(dev, str) or not dev.strip() or len(dev.strip()) > 128:
            return _err(422, "invalid_device_id")
        else:
            dev = dev.strip()
        consent_mod.revoke_device(config_dir, dev)
    return JSONResponse(
        full_redacted_summary(
            config_dir, this_device_id=this_device_id, active_prompt=active_prompt
        )
    )


def daemon_post_consent(
    config_dir: Path | str,
    body: Any,
    *,
    caller_device_id: str,
    active_prompt: dict[str, Any] | None = None,
) -> Response:
    """Authenticated daemon location consent settings (verified ``install_id`` only).

    NEVER mints ``device_gps`` receipts and NEVER sets ``location_access='allow'``
    from HTTP: ``set_location_access`` lifting 'deny' sets only 'ask' so future
    person_only Layer-1 prompts may ask. ``device_id`` in body is refused.
    """
    if not isinstance(body, dict) or not set(body) <= {"action", "enabled", "precision"}:
        return _err(422, "invalid_fields")
    if not caller_device_id:
        return _err(403, "device_identity_required")
    action = body.get("action")
    per_action_keys = {
        "set_network_approx": {"action", "enabled"},
        "grant_network_approx": {"action", "enabled"},
        "revoke_network_approx": {"action", "enabled"},
        "set_location_access": {"action", "enabled"},
        "set_precision": {"action", "precision"},
    }
    if not isinstance(action, str) or action not in per_action_keys:
        return _err(422, "invalid_action")
    if not set(body) <= per_action_keys[action]:
        return _err(422, "invalid_fields")

    before_epoch = int(consent_mod.load_receipts(config_dir).get("consent_epoch") or 0)
    if action == "set_precision":
        precision = body.get("precision")
        if precision not in consent_mod.LOCATION_PRECISION_VALUES:
            return _err(422, "invalid_precision")
        consent_mod.set_precision(config_dir, precision)
    elif action == "set_location_access":
        enabled = _valid_bool_field(body, "enabled")
        if enabled is None:
            return _err(422, "invalid_input")
        target_access = "ask" if enabled else "deny"
        consent_mod.set_location_access_setting(config_dir, target_access)
    else:
        if action == "grant_network_approx":
            enabled = True
        elif action == "revoke_network_approx":
            enabled = False
        else:
            enabled = _valid_bool_field(body, "enabled")
            if enabled is None:
                return _err(422, "invalid_input")
        consent_mod.set_network_approx_scope(config_dir, caller_device_id, enabled, surface="phone")
    after_epoch = int(consent_mod.load_receipts(config_dir).get("consent_epoch") or 0)
    if after_epoch == before_epoch:
        consent_mod.bump_consent_epoch(config_dir)
    return JSONResponse(
        full_redacted_summary(
            config_dir, this_device_id=caller_device_id, active_prompt=active_prompt
        )
    )


def daemon_post_revoke(
    config_dir: Path | str,
    body: Any,
    *,
    caller_device_id: str,
    active_prompt: dict[str, Any] | None = None,
) -> Response:
    """Revoke this verified device (or ``all_devices`` / ``block_all``).

    Per-device revoke NEVER changes global ``location_access``; ``all_devices``
    revoke lifts a prior global ``deny`` back to ``ask`` (still zero receipts);
    ``block_all=True`` sets ``privacy.location_access='deny'``.
    """
    if body is None:
        body = {}
    if not isinstance(body, dict) or not set(body) <= {"all_devices", "block_all"}:
        return _err(422, "invalid_fields")
    block_all = _valid_bool_field(body, "block_all", False)
    all_devices = _valid_bool_field(body, "all_devices", False)
    if block_all is None or all_devices is None:
        return _err(422, "invalid_input")
    before_epoch = int(consent_mod.load_receipts(config_dir).get("consent_epoch") or 0)
    if block_all:
        consent_mod.revoke_all(config_dir, block_all=True)
    elif all_devices:
        consent_mod.revoke_all(config_dir, block_all=False)
        if consent_mod.read_location_access_setting(config_dir) == "deny":
            consent_mod.set_location_access_setting(config_dir, "ask")
    else:
        if not caller_device_id:
            return _err(403, "device_identity_required")
        consent_mod.revoke_device(config_dir, caller_device_id)
    if int(consent_mod.load_receipts(config_dir).get("consent_epoch") or 0) == before_epoch:
        consent_mod.bump_consent_epoch(config_dir)
    return JSONResponse(
        full_redacted_summary(
            config_dir, this_device_id=caller_device_id, active_prompt=active_prompt
        )
    )


def sensor_status_payload(config_dir: Path | str) -> dict[str, Any]:
    """Safe sensor capability metadata only — no coordinates, labels only if device label."""
    rows = read_phone_sensors(config_dir)
    devices = []
    for dev_id, row in sorted(rows.items()):
        if not isinstance(row, dict):
            continue
        devices.append(
            {
                "device_id": dev_id,
                "surface_kind": str(row.get("surface_kind") or "mobile"),
                "app_capabilities": [
                    c for c in (row.get("app_capabilities") or []) if isinstance(c, str)
                ],
                "connected": bool(row.get("connected", True)),
                "last_seen_at": row.get("updated_at"),
            }
        )
    return {"devices": devices}


def _check_body_size(body: dict[str, Any]) -> bool:
    try:
        return len(json.dumps(body).encode("utf-8")) <= MAX_PROXY_BODY_BYTES
    except (TypeError, ValueError):
        return False


def _maps_error_response(exc: MapsClientError) -> JSONResponse:
    payload: dict[str, Any] = {
        "error": str(exc.code or "maps_error"),
        "message": sanitize_upstream_message(str(exc)) or str(exc.code or "maps_error"),
    }
    if exc.retry_after_s is not None:
        payload["retry_after_s"] = round(max(0.0, float(exc.retry_after_s)), 3)
    status = int(getattr(exc, "http_status", 502) or 502)
    if not (400 <= status <= 599):
        status = 502
    return JSONResponse(payload, status_code=status)


async def proxy_maps_details(
    config_dir: Path | str,
    body: Any,
    *,
    maps_client_factory: Callable[..., MapsClient] | None = None,
) -> Response:
    if not isinstance(body, dict) or not set(body) <= {"place_id", "detail"}:
        return _err(422, "invalid_fields")
    if not _check_body_size(body):
        return _err(413, "body_too_large")
    place_id = body.get("place_id")
    detail = body.get("detail", "pro")
    if not isinstance(place_id, str) or not PLACE_ID_RE.fullmatch(place_id):
        return _err(422, "invalid_place_id")
    if not isinstance(detail, str) or detail not in DETAILS_VALUES:
        return _err(422, "invalid_detail")
    factory = maps_client_factory or MapsClient
    client = factory(config_dir=config_dir, timeout_s=15.0)
    try:
        payload = await client.post("details", {"place_id": place_id, "detail": detail})
    except MapsClientError as exc:
        return _maps_error_response(exc)
    except Exception:
        return _err(502, "maps_upstream_unavailable")
    if not isinstance(payload, dict):
        return _err(502, "maps_upstream_unavailable")
    return JSONResponse(payload, status_code=200)


async def proxy_maps_staticmap(
    config_dir: Path | str,
    body: Any,
    *,
    maps_client_factory: Callable[..., MapsClient] | None = None,
) -> Response:
    if not isinstance(body, dict) or not set(body) <= STATICMAP_ALLOWED_KEYS:
        return _err(422, "invalid_fields")
    if not _check_body_size(body):
        return _err(413, "body_too_large")
    if "size" in body and body["size"] not in STATICMAP_SIZES:
        return _err(422, "invalid_size")
    if "maptype" in body and (not isinstance(body["maptype"], str) or len(body["maptype"]) > 32):
        return _err(422, "invalid_maptype")
    if "zoom" in body and (
        type(body["zoom"]) is not int or not (1 <= body["zoom"] <= 20)  # noqa: E721
    ):
        return _err(422, "invalid_zoom")
    if "center" in body:
        center = body["center"]
        if (
            not isinstance(center, dict)
            or not set(center) <= {"lat", "lng"}
            or not _num(center.get("lat"))
            or not _num(center.get("lng"))
            or not (-90.0 <= float(center["lat"]) <= 90.0)
            or not (-180.0 <= float(center["lng"]) <= 180.0)
        ):
            return _err(422, "invalid_center")
    factory = maps_client_factory or MapsClient
    client = factory(config_dir=config_dir, timeout_s=15.0)
    try:
        raw, cost_usd, headers = await client.post_staticmap(dict(body))
    except MapsClientError as exc:
        return _maps_error_response(exc)
    except Exception:
        return _err(502, "maps_upstream_unavailable")
    cost_header = ""
    for k, v in (headers or {}).items():
        if str(k).lower() == "x-radient-cost-usd":
            cost_header = str(v)
            break
    if not cost_header:
        cost_header = f"{float(cost_usd or 0.0):.6f}"
    return Response(
        content=raw,
        media_type="image/png",
        status_code=200,
        headers={"Cache-Control": "private, no-store", "X-Radient-Cost-Usd": cost_header},
    )


_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_NONCE_RE = re.compile(r"^[0-9a-f]{64}$")


def _num(v: Any) -> TypeGuard[int | float]:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_fix_submission_body(
    body: Any,
    *,
    path_session_id: str | None = None,
    default_source: str = "browser_geolocation",
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Validate P6 §15.6 fix fields; never reads body ``device_id``.

    ``session_id`` is accepted on BOTH path-scoped and unpathed bodies: when
    ``path_session_id`` is supplied a differing ``session_id`` is 400
    ``session_mismatch``; when omitted from path it must be a non-empty string in
    ``body`` (422 ``invalid_session_id`` otherwise). ``cancel_reason`` is NEVER
    allowed on a fix body. Coordinates are never echoed in validation errors.
    """
    if not isinstance(body, dict):
        return None, _err(422, "invalid_fields")
    allowed = set(FIX_BODY_REQUIRED | {"os_reduced_accuracy", "session_id"})
    if not set(body) <= allowed:
        return None, _err(422, "invalid_fields")
    if path_session_id is not None:
        if "session_id" in body:
            raw_sid = body["session_id"]
            if not isinstance(raw_sid, str) or not raw_sid.strip():
                return None, _err(422, "invalid_session_id")
            if raw_sid != path_session_id:
                return None, _err(400, "session_mismatch")
        effective_sid = path_session_id
    else:
        raw_sid = body.get("session_id")
        if not isinstance(raw_sid, str) or not raw_sid.strip() or len(raw_sid) > 128:
            return None, _err(422, "invalid_session_id")
        effective_sid = raw_sid.strip()
    req_id = body.get("request_id")
    if not isinstance(req_id, str) or not _REQUEST_ID_RE.fullmatch(req_id):
        return None, _err(422, "invalid_request_id")
    nonce = body.get("nonce")
    if not isinstance(nonce, str) or not _NONCE_RE.fullmatch(nonce):
        return None, _err(422, "invalid_nonce")
    lat, lng, acc, rms = (
        body.get("lat"),
        body.get("lng"),
        body.get("accuracy_m"),
        body.get("recorded_at_ms"),
    )
    if not (_num(lat) and -90.0 <= float(lat) <= 90.0):
        return None, _err(422, "invalid_fix")
    if not (_num(lng) and -180.0 <= float(lng) <= 180.0):
        return None, _err(422, "invalid_fix")
    if not (_num(acc) and 0.0 <= float(acc) <= 100000.0):
        return None, _err(422, "invalid_fix")
    if type(rms) is not int or rms <= 0:  # noqa: E721
        return None, _err(422, "invalid_fix")
    source = body.get("source", default_source)
    if not isinstance(source, str) or source not in FIX_SOURCES:
        return None, _err(422, "invalid_source")
    clean: dict[str, Any] = {
        "session_id": effective_sid,
        "request_id": req_id,
        "nonce": nonce,
        "lat": float(lat),
        "lng": float(lng),
        "accuracy_m": float(acc),
        "recorded_at_ms": int(rms),
        "source": source,
    }
    if "os_reduced_accuracy" in body:
        flag = _valid_bool_field(body, "os_reduced_accuracy")
        if flag is None:
            return None, _err(422, "invalid_input")
        clean["os_reduced_accuracy"] = flag
    return clean, None


def validate_cancel_body(
    body: Any, *, path_session_id: str | None = None
) -> tuple[dict[str, str] | None, JSONResponse | None]:
    """Validate idempotent cancel body (``reason`` or ``cancel_reason``)."""
    if not isinstance(body, dict) or not set(body) <= {
        "session_id",
        "request_id",
        "reason",
        "cancel_reason",
    }:
        return None, _err(422, "invalid_fields")
    if path_session_id is not None:
        if "session_id" in body and body["session_id"] != path_session_id:
            return None, _err(400, "session_mismatch")
        sid = path_session_id
    else:
        raw_sid = body.get("session_id")
        if not isinstance(raw_sid, str) or not raw_sid.strip() or len(raw_sid) > 128:
            return None, _err(422, "invalid_session_id")
        sid = raw_sid.strip()
    rid = body.get("request_id")
    if not isinstance(rid, str) or not rid.strip():
        return None, _err(422, "invalid_request_id")
    raw_reason = body.get("reason")
    if raw_reason is None or raw_reason == "":
        raw_reason = body.get("cancel_reason")
    if raw_reason is None or raw_reason == "":
        raw_reason = "cancelled"
    if not isinstance(raw_reason, str) or raw_reason not in CANCEL_REASON_MAP:
        return None, _err(422, "invalid_reason")
    return (
        {
            "session_id": sid,
            "request_id": rid.strip(),
            "reason": CANCEL_REASON_MAP[raw_reason],
        },
        None,
    )


def fix_result_response(out: Any, *, command: bool = False) -> JSONResponse:
    """Map broker/Session submit result dict to exact P6 §15.6 HTTP response."""
    if isinstance(out, dict) and out.get("ok") is True:
        # A runtime ACK can mean the frame was handled but its fix ignored.
        # The phone treats any successful command POST as delivery; keep the
        # runtime disposition and use its typed closed-request error path.
        if command and out.get("status") != "accepted":
            if out.get("status") == "ignored_stale":
                return JSONResponse(
                    {
                        "ok": False,
                        "error": "unknown_or_closed_request",
                        "code": "unknown_or_closed_request",
                        "status": "ignored_stale",
                        "detail": "ignored_stale",
                        "request_id": str(out.get("request_id") or ""),
                    },
                    status_code=409,
                )
            return _err(502, "location_unavailable")
        body: dict[str, Any] = {
            "ok": True,
            "status": "accepted",
            "request_id": str(out.get("request_id") or ""),
        }
        if command:
            # The command client validates an ACK, not the direct HTTP receipt.
            body["detail"] = "accepted"
        if "consumed" in out:
            body["consumed"] = out["consumed"]
        return JSONResponse(body, status_code=200)
    if not isinstance(out, dict):
        return _err(503, "location_unavailable")
    code = str(out.get("code") or out.get("error") or out.get("status") or "location_error")
    status = int(out.get("http_status") or 422)
    if not (400 <= status <= 599):
        status = 422
    body_out: dict[str, Any] = {"error": code, "code": code}
    st_word = out.get("status")
    if isinstance(st_word, str) and st_word:
        body_out["status"] = st_word
    if out.get("already_settled"):
        body_out["already_settled"] = True
    return JSONResponse(body_out, status_code=status)
