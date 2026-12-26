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
from typing import Any, Callable, Mapping

from starlette.responses import JSONResponse, Response

from local_operator.places import consent as consent_mod
from local_operator.places.broker import record_phone_sensor, read_phone_sensors
from local_operator.places.client import MapsClient, MapsClientError, sanitize_upstream_message

PLACE_ID_RE = re.compile(r"^[A-Za-z0-9_:-]{1,128}$")
MAX_PROXY_BODY_BYTES = 32 * 1024
DETAILS_VALUES = frozenset({"pro", "rich", "address"})
STATICMAP_ALLOWED_KEYS = frozenset(
    {"size", "center", "markers", "route", "zoom", "scale", "maptype", "format", "language", "region"}
)
FIX_SOURCES = frozenset(
    {"browser_geolocation", "macos_corelocation", "ios_corelocation", "android_fused"}
)
FIX_BODY_REQUIRED = frozenset({"request_id", "nonce", "lat", "lng", "accuracy_m", "recorded_at_ms", "source"})
FIX_BODY_ALLOWED = FIX_BODY_REQUIRED | {"os_reduced_accuracy", "session_id"}


def canonical_device_id_from_headers(headers: Mapping[str, str], *, fallback: str = "") -> str:
    """P6 §15.1 canonical ``this_device_id``: X-Lop-Device -> X-Lop-Operator-Device-Id -> fallback."""
    try:
        get = headers.get
        primary = get("x-lop-device") or get("X-Lop-Device")
        secondary = get("x-lop-operator-device-id") or get("X-Lop-Operator-Device-Id")
    except AttributeError:
        return fallback
    for candidate in (primary, secondary):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()[:128]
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
) -> str:
    dev = canonical_device_id_from_headers(headers, fallback=fallback_device_id)
    caps = app_caps_from_headers(headers)
    if dev and (caps or canonical_device_id_from_headers(headers, fallback="")):
        await asyncio.to_thread(
            record_phone_sensor,
            config_dir,
            dev,
            app_capabilities=caps,
            connected=connected,
            surface_kind="mobile",
        )
    return dev


def mark_sensor_disconnected(config_dir: Path | str, device_id: str, *, caps: list[str] | None = None) -> None:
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
    config_dir: Path | str, body: Any, *, this_device_id: str, active_prompt: dict[str, Any] | None = None
) -> Response:
    if not isinstance(body, dict) or not set(body) <= {"scope", "enabled", "device_id"}:
        return _err(422, "invalid_fields")
    scope = body.get("scope")
    enabled = _valid_bool_field(body, "enabled")
    if scope not in ("device_gps", "network_approx") or enabled is None:
        return _err(422, "invalid_input")
    dev = body.get("device_id")
    if dev is None:
        dev = this_device_id
    elif not isinstance(dev, str) or not dev.strip() or len(dev.strip()) > 128:
        return _err(422, "invalid_device_id")
    else:
        dev = dev.strip()
    if scope == "device_gps":
        consent_mod.set_device_gps_grant(config_dir, dev, enabled, surface="settings")
    else:
        consent_mod.set_network_approx_scope(config_dir, dev, enabled, surface="settings")
    return JSONResponse(
        full_redacted_summary(config_dir, this_device_id=this_device_id, active_prompt=active_prompt)
    )


def serve_post_revoke(
    config_dir: Path | str, body: Any, *, this_device_id: str, active_prompt: dict[str, Any] | None = None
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
        full_redacted_summary(config_dir, this_device_id=this_device_id, active_prompt=active_prompt)
    )


def daemon_post_consent(
    config_dir: Path | str, body: Any, *, caller_device_id: str, active_prompt: dict[str, Any] | None = None
) -> Response:
    """P4/P5/P6: caller's authenticated ``this_device_id`` ONLY (never body device_id)."""
    if not isinstance(body, dict) or not set(body) <= {"action", "enabled", "precision", "block_all"}:
        return _err(422, "invalid_fields")
    if not caller_device_id:
        return _err(403, "device_identity_required")
    action = body.get("action")
    if action not in ("set_network_approx", "grant_network_approx", "revoke_network_approx", "set_precision"):
        return _err(422, "invalid_action")
    before_epoch = int(consent_mod.load_receipts(config_dir).get("consent_epoch") or 0)
    if action in ("set_network_approx", "grant_network_approx", "revoke_network_approx"):
        if action == "grant_network_approx":
            enabled = True
        elif action == "revoke_network_approx":
            enabled = False
        else:
            enabled = _valid_bool_field(body, "enabled")
            if enabled is None:
                return _err(422, "invalid_input")
        consent_mod.set_network_approx_scope(config_dir, caller_device_id, enabled, surface="phone")
    else:
        precision = body.get("precision")
        if precision not in consent_mod.LOCATION_PRECISION_VALUES:
            return _err(422, "invalid_precision")
        consent_mod.set_precision(config_dir, precision)
    after_epoch = int(consent_mod.load_receipts(config_dir).get("consent_epoch") or 0)
    if after_epoch == before_epoch:
        consent_mod.bump_consent_epoch(config_dir)
    return JSONResponse(
        full_redacted_summary(config_dir, this_device_id=caller_device_id, active_prompt=active_prompt)
    )


def daemon_post_revoke(
    config_dir: Path | str, body: Any, *, caller_device_id: str, active_prompt: dict[str, Any] | None = None
) -> Response:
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
    else:
        if not caller_device_id:
            return _err(403, "device_identity_required")
        consent_mod.revoke_device(config_dir, caller_device_id)
    if int(consent_mod.load_receipts(config_dir).get("consent_epoch") or 0) == before_epoch:
        consent_mod.bump_consent_epoch(config_dir)
    return JSONResponse(
        full_redacted_summary(config_dir, this_device_id=caller_device_id, active_prompt=active_prompt)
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
                "app_capabilities": [c for c in (row.get("app_capabilities") or []) if isinstance(c, str)],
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
    if not isinstance(body, dict) or not body or not set(body) <= STATICMAP_ALLOWED_KEYS:
        return _err(422, "invalid_fields")
    if not _check_body_size(body):
        return _err(413, "body_too_large")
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


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_fix_submission_body(
    body: Any,
    *,
    path_session_id: str | None = None,
    default_source: str = "ios_corelocation",
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Validate P6 §15.6 fix fields; never reads body ``device_id``.

    Returns ``(clean_frame, None)`` or ``(None, error_response)``. Coordinates are
    never echoed back in validation errors.
    """
    if not isinstance(body, dict):
        return None, _err(422, "invalid_fields")
    allowed = set(FIX_BODY_REQUIRED | {"os_reduced_accuracy"})
    if path_session_id is None:
        allowed.add("session_id")
    elif "session_id" in body and body["session_id"] != path_session_id:
        return None, _err(400, "session_mismatch")
    if not set(body) <= allowed:
        return None, _err(422, "invalid_fields")
    req_id = body.get("request_id")
    if not isinstance(req_id, str) or not _REQUEST_ID_RE.fullmatch(req_id):
        return None, _err(422, "invalid_request_id")
    nonce = body.get("nonce")
    if not isinstance(nonce, str) or not _NONCE_RE.fullmatch(nonce):
        return None, _err(422, "invalid_nonce")
    lat, lng, acc, rms = body.get("lat"), body.get("lng"), body.get("accuracy_m"), body.get("recorded_at_ms")
    if not (_num(lat) and -90.0 <= float(lat) <= 90.0):
        return None, _err(422, "invalid_fix")
    if not (_num(lng) and -180.0 <= float(lng) <= 180.0):
        return None, _err(422, "invalid_fix")
    if not (_num(acc) and 0.0 <= float(acc) <= 100000.0):
        return None, _err(422, "invalid_fix")
    if type(rms) is not int or rms <= 0:  # noqa: E721
        return None, _err(422, "invalid_fix")
    source = body.get("source", default_source if path_session_id is not None else None)
    if not isinstance(source, str) or source not in FIX_SOURCES:
        return None, _err(422, "invalid_source")
    clean: dict[str, Any] = {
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


def fix_result_response(out: Any) -> JSONResponse:
    """Map broker/Session submit result dict to exact P6 §15.6 HTTP response."""
    if isinstance(out, dict) and out.get("ok") is True:
        body: dict[str, Any] = {
            "ok": True,
            "status": "accepted",
            "request_id": str(out.get("request_id") or ""),
        }
        if "consumed" in out:
            body["consumed"] = out["consumed"]
        return JSONResponse(body, status_code=200)
    if not isinstance(out, dict):
        return _err(503, "location_unavailable")
    code = str(out.get("error") or out.get("code") or out.get("status") or "location_error")
    status = int(out.get("http_status") or 422)
    if not (400 <= status <= 599):
        status = 422
    return JSONResponse({"error": code, "code": code}, status_code=status)


