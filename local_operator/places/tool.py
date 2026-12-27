"""``places`` AgentTool — Google Maps via Radient wrapper (Radient-only createIf).

Never touches device location for explicit named origins. Never places user GPS
coordinates in model text, ``details``, logs or errors. Emits at most ONE
``emit_places_spend`` per tool invocation, summing all billed wrapper legs
(geocode / details resolution + primary call + optional staticmap PNG).
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from local_operator.harness.types import AgentTool, TextContent, ToolResult
from local_operator.places.availability import places_radient_available
from local_operator.places.client import (
    MapsAuthScopeError,
    MapsClient,
    MapsClientError,
    MapsCreditError,
    MapsNetworkAreaFirstPartyError,
    MapsNetworkAreaUncertainError,
    MapsRateLimitError,
)
from local_operator.places.cost import (
    emit_places_spend,
    extract_cost_basis,
    extract_cost_usd,
    extract_usage_record_id,
    sum_usd,
)
from local_operator.places.params import PlacesParams
from local_operator.places.present import (
    NETWORK_APPROX_NOTE,
    VOICE_HINT,
    build_model_payload,
    build_places_details,
    format_model_json,
    map_data_providers,
)
from local_operator.places.table_a import TABLE_A_TYPES

logger = logging.getLogger(__name__)

TOOL_DESCRIPTION = (
    "Find places, directions, ETAs, and address lookups via Radient Maps "
    "(Google Places, Routes, Geocoding, Static Maps; billed 1:1 to Radient balance). "
    "Pass explicit locations directly (e.g. near='Union Station, Toronto' or 'place:<id>'); "
    "NEVER touch device location when the user named the place. Use near='me' or origin='me' "
    "ONLY for current-location intent ('near me', 'from here', 'closest right now'); it prompts "
    "for location consent on the originating phone/Mac and resumes automatically on approval. "
    "If status is 'location_pending', tell the user calmly in one sentence that you are waiting "
    "for approval on the named device and it continues automatically once approved (no extra "
    "message needed), then end your turn — never poll. Voice rule: results are for on-screen "
    "display (tts_safe=false); never speak place names, addresses, ratings, hours, prices, "
    "distances or ETAs via TTS."
)

_LATLNG_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")
_ME_WORDS = frozenset(
    {"me", "my location", "current location", "here", "near me", "my current location"}
)
PLACE_ID_RE = re.compile(r"^[A-Za-z0-9_:-]{1,128}$")
GEOCODE_TYPES_ALLOWLIST = frozenset(
    {"street_address", "premise", "route", "locality", "postal_code", "neighborhood"}
)
DEFAULT_REVERSE_TYPES = ["locality", "neighborhood", "route", "street_address"]


def _me_broker_for(
    context: Any,
    config_dir: Path,
    explicit_broker: Any,
    broker_provider: Callable[[], Any] | None,
    origin_provider: Callable[[], dict[str, Any] | None] | None,
    approval_gate: Any,
) -> Callable[[], Any]:
    cached: list[Any] = []

    def get_broker() -> Any:
        if explicit_broker is not None:
            return explicit_broker
        if broker_provider is not None:
            return broker_provider()
        if context is not None:
            prov = getattr(context, "places_broker_provider", None)
            if callable(prov):
                return prov()
            existing = getattr(context, "places_broker", None)
            if existing is not None:
                return existing
        if cached:
            return cached[0]
        from local_operator.places.broker import LocationBroker

        def default_origin() -> dict[str, Any]:
            if origin_provider is not None:
                try:
                    out = origin_provider()
                    if isinstance(out, dict) and out:
                        return out
                except Exception:  # noqa: BLE001
                    pass
            surface = ""
            if context is not None:
                surface = str(getattr(context, "input_surface", "") or "")
            if surface == "mobile":
                return {"kind": "mobile", "label": "your phone"}
            if surface == "web":
                return {"kind": "web", "label": "this browser"}
            return {"kind": "desktop", "label": "this Mac"}

        gate = approval_gate
        if gate is None and context is not None:
            gate = getattr(context, "person_approval", None) or getattr(
                context, "request_approval", None
            )
        sid = (
            str(getattr(context, "session_id", "") or "standalone")
            if context is not None
            else "standalone"
        )
        b = LocationBroker(
            sid,
            config_dir,
            approval_gate=gate,
            origin_provider=default_origin,
        )
        cached.append(b)
        return b

    return get_broker


def _pending_instruction(target_label: str | None) -> str:
    where = f" on {target_label}" if target_label else " on your device"
    return (
        f"Tell the user briefly that location approval is still awaited{where} and that "
        "you will continue automatically once approved, so they do not need to send another "
        "message. Offer a named neighborhood or address if they prefer not to share location, "
        "then end this turn. Do not poll or re-call places for the same location."
    )


def build_places_tool(
    context: Any = None,
    *,
    config_dir: Any = None,
    broker: Any = None,
    broker_provider: Callable[[], Any] | None = None,
    client: MapsClient | None = None,
    client_factory: Callable[[], MapsClient] | None = None,
    origin_provider: Callable[[], dict[str, Any] | None] | None = None,
    approval_gate: Any = None,
    record_spend: Callable[[Any], None] | None = None,
    allow_injected_client_without_login: bool = True,
) -> AgentTool | None:
    """createIf factory: returns ``None`` when Radient is not available.

    Explicitly injected ``client``/``broker`` doubles in tests are allowed via
    ``allow_injected_client_without_login``; ``TOOL_BUILDERS`` passes only
    ``context``, so production sessions require real Radient availability.
    """
    cd: Path
    if config_dir is not None:
        cd = Path(config_dir)
    elif context is not None and getattr(context, "memory_config_dir", None):
        cd = Path(str(context.memory_config_dir))
    else:
        from local_operator.paths import config_dir as default_config_dir

        cd = default_config_dir()

    if not places_radient_available(cd):
        if not (
            allow_injected_client_without_login
            and (client is not None or client_factory is not None)
        ):
            return None

    # B1: A real Session turn must use its shared session broker — never mint an
    # isolated ad-hoc broker that nobody on the runtime can answer. Child or
    # non-broker ToolContexts with a named session_id simply do not advertise places
    # (standalone/test callers pass explicit client/broker/broker_provider).
    if (
        context is not None
        and str(getattr(context, "session_id", "") or "").strip()
        and broker is None
        and broker_provider is None
        and not callable(getattr(context, "places_broker_provider", None))
        and getattr(context, "places_broker", None) is None
        and client is None
        and client_factory is None
    ):
        return None
    get_broker = _me_broker_for(
        context, cd, broker, broker_provider, origin_provider, approval_gate
    )

    def get_client() -> MapsClient:
        if client is not None:
            return client
        if client_factory is not None:
            return client_factory()
        return MapsClient(config_dir=cd)

    async def execute(
        tool_call_id, args, signal=None, on_update=None, tool_context=None
    ) -> ToolResult:
        ctx = tool_context if tool_context is not None else context
        spend_cb = record_spend
        if spend_cb is None and ctx is not None:
            spend_cb = getattr(ctx, "record_channel_spend", None)
        tracker = _CostAccumulator()

        def emit_once() -> None:
            if tracker.known and tracker.amount > 0:
                emit_places_spend(
                    spend_cb,
                    amount_usd=tracker.amount,
                    basis=tracker.basis_name(),
                    usage_record_id=tracker.single_usage_id(),
                )

        def add_cost(payload_or_amount: Any) -> None:
            tracker.record(payload_or_amount)

        def get_run_broker() -> Any:
            prov = getattr(ctx, "places_broker_provider", None) if ctx is not None else None
            if callable(prov):
                return prov()
            return get_broker()

        try:
            return await _run_action(
                tool_call_id=tool_call_id,
                args=args,
                signal=signal,
                on_update=on_update,
                cd=cd,
                get_client=get_client,
                get_broker=get_run_broker,
                add_cost=add_cost,
            )
        finally:
            emit_once()

    return AgentTool(
        name="places",
        label="Places (Google Maps)",
        description=TOOL_DESCRIPTION,
        parameters=PlacesParams.model_json_schema(),
        approval_tier="read",
        concurrency="shared",
        interruptible=True,
        execute=execute,
    )


def _invalid(tool_call_id: str, message: str) -> ToolResult:
    payload = {"status": "invalid_input", "message": message}
    details = build_places_details(state="error", status="invalid_input", message=message)
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name="places",
        content=[TextContent(text=format_model_json(payload))],
        details=details,
        is_error=True,
    )


def _status_result(
    tool_call_id: str,
    action: str,
    status_payload: dict[str, Any],
    *,
    origin_kind: str | None = None,
    location_origin: str | None = None,
) -> ToolResult:
    raw_status = str(status_payload.get("status") or "location_unavailable")
    if raw_status == "pending":
        raw_status = "location_pending"

    is_error = False
    if raw_status == "location_pending":
        state, status = "pending", "location_pending"
    elif raw_status == "cancelled":
        state, status = "declined", "location_declined"
    elif raw_status == "invalid_input":
        state, status, is_error = "error", "invalid_input", True
    elif raw_status == "not_found":
        state, status = "declined", "location_unavailable"
    elif raw_status in (
        "location_declined",
        "permission_denied",
        "os_permission_denied",
        "device_capability_unavailable",
        "location_unavailable",
        "network_area_unavailable",
        "location_expired",
    ):
        state, status = "declined", raw_status
    else:
        state, status, is_error = "error", "upstream_error", True

    human_msg = str(
        status_payload.get("message")
        or {
            "location_pending": "Waiting for location sharing on your device.",
            "location_declined": "Location sharing wasn't enabled for this request.",
        }.get(status, "Location wasn't available for this request.")
    )[:300]

    req_id = status_payload.get("request_id") if status == "location_pending" else None
    handle_val = status_payload.get("handle") if state != "error" else None
    details = build_places_details(
        action=action,
        state=state,
        status=status,
        message=human_msg,
        origin_kind=origin_kind or status_payload.get("origin_kind"),
        location_origin=location_origin or status_payload.get("location_origin"),
        target_label=status_payload.get("target_label"),
        request_id=req_id,
        handle=handle_val,
    )
    model_payload: dict[str, Any] = {
        k: v
        for k, v in status_payload.items()
        if k not in ("lat", "lng", "location", "center", "origin")
    }
    model_payload["status"] = status
    model_payload["state"] = state
    model_payload["tts_safe"] = False
    model_payload["voice_hint"] = VOICE_HINT
    model_payload["attribution"] = "Google Maps"
    if status == "location_pending":
        model_payload["instruction"] = _pending_instruction(status_payload.get("target_label"))
    elif status == "location_declined":
        model_payload.setdefault(
            "instruction",
            "Do not call places again for device location in this turn. "
            "Search around a named neighborhood or address, or offer other help.",
        )
    elif status == "location_unavailable" and not model_payload.get("instruction"):
        model_payload["instruction"] = (
            "Location is not available right now. Search around a named neighborhood, city, "
            "or address the user gives, or offer help without device location."
        )
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name="places",
        content=[TextContent(text=format_model_json(model_payload))],
        details=details,
        is_error=is_error,
    )


def _ok_results_result(
    tool_call_id: str,
    action: str,
    results: list[dict[str, Any]],
    *,
    details_extra: dict[str, Any] | None = None,
    omit_name: bool = False,
) -> ToolResult:
    extra = dict(details_extra or {})
    cost_usd = extra.pop("cost_usd", None)
    cost_basis = extra.pop("cost_basis", "billed")
    extra.pop("state", None)
    extra.pop("status", None)
    details = build_places_details(
        action=action,
        results=results,
        state="ok",
        status="ok",
        cost_usd=cost_usd if isinstance(cost_usd, (int, float)) else None,
        cost_basis=str(cost_basis or "billed"),
        omit_name=omit_name,
        **extra,
    )
    if not results and action in ("nearby", "search", "locate") and not details.get("message"):
        details["message"] = (
            "No places matched these filters. Widening radius_m "
            "once or adjusting query/types can help."
        )
    payload = build_model_payload(action=action, status="ok", details=details)
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name="places",
        content=[TextContent(text=format_model_json(payload))],
        details=details,
        is_error=False,
    )


def _extract_latlng(obj: Any) -> dict[str, float] | None:
    if not isinstance(obj, dict):
        return None
    loc = obj.get("location") if isinstance(obj.get("location"), dict) else obj
    if isinstance(loc, dict):
        lat, lng = loc.get("lat"), loc.get("lng")
        if (
            isinstance(lat, (int, float))
            and not isinstance(lat, bool)
            and isinstance(lng, (int, float))
            and not isinstance(lng, bool)
        ):
            if -90 <= lat <= 90 and -180 <= lng <= 180:
                return {"lat": float(lat), "lng": float(lng)}
    return None


async def _resolve_near_point(
    raw: str,
    *,
    for_route: bool,
    client: MapsClient,
    broker: Any,
    signal: Any,
    on_update: Any = None,
    add_cost: Callable[[Any], None],
    private_points: list[tuple[float, float]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    """Resolve an anchor string → wrapper point + safe metadata (never coords in meta)."""
    s = str(raw or "").strip()
    meta: dict[str, Any] = {}
    priv = private_points if private_points is not None else []

    if s.lower() in _ME_WORDS:
        res = await broker.resolve_location(signal=signal, on_update=on_update)
        if not isinstance(res, dict):
            return None, {"status": "location_unavailable"}, meta
        # network_area FIRST — never treat kind=network_area as missing coords bug.
        if res.get("kind") == "network_area" or res.get("use_network_area"):
            meta.update({"origin_kind": "network_approx", "location_origin": "network_approx"})
            return {"kind": "network_area"}, None, meta
        if res.get("status") == "location_ready" or "lat" in res or "handle" in res:
            lat: float | None = None
            lng: float | None = None
            hid_raw = str(res.get("handle") or "").removeprefix("handle:").strip()
            if "lat" in res and "lng" in res:
                lat, lng = float(res["lat"]), float(res["lng"])
            elif hid_raw:
                fix = broker.resolve_handle(hid_raw)
                if isinstance(fix, dict) and "lat" in fix and "lng" in fix:
                    lat, lng = float(fix["lat"]), float(fix["lng"])
            if lat is not None and lng is not None:
                priv.append((lat, lng))
                meta.update(
                    {
                        "origin_kind": "device_gps",
                        "location_origin": "device_gps",
                        "handle": f"handle:{hid_raw}" if hid_raw else "",
                        "target_label": res.get("target_label"),
                    }
                )
                meta = {k: v for k, v in meta.items() if v not in (None, "")}
                return {"lat": lat, "lng": lng}, None, meta
        return None, res, meta

    if s.startswith("handle:"):
        hid = s.split(":", 1)[1].strip()
        fix = broker.resolve_handle(hid)
        if not isinstance(fix, dict) or "lat" not in fix or "lng" not in fix:
            return (
                None,
                {
                    "status": "location_unavailable",
                    "reason": "handle_expired",
                    "message": (
                        "That location handle expired or location consent was "
                        "revoked. Share location again or name an address."
                    ),
                    "instruction": "Offer a fresh fix via near='me' or a named area.",
                },
                meta,
            )
        plat, plng = float(fix["lat"]), float(fix["lng"])
        priv.append((plat, plng))
        meta.update(
            {
                "origin_kind": "device_gps",
                "location_origin": "device_gps",
                "handle": f"handle:{hid}",
            }
        )
        return {"lat": plat, "lng": plng}, None, meta

    if s.startswith("place:"):
        pid = s.split(":", 1)[1].strip()
        if not PLACE_ID_RE.match(pid):
            return None, {"status": "invalid_input", "message": "Invalid place:<id> format."}, meta
        if for_route:
            meta.update({"origin_kind": "place", "location_origin": "explicit"})
            return {"place_id": pid}, None, meta
        payload = await client.post(
            "details", {"place_id": pid, "detail": "address"}, signal=signal
        )
        add_cost(payload)
        place = payload.get("place") if isinstance(payload.get("place"), dict) else None
        if place is None and isinstance(payload.get("results"), list) and payload["results"]:
            place = payload["results"][0]
        ll = _extract_latlng(place)
        if ll is None:
            return (
                None,
                {
                    "status": "not_found",
                    "message": "Could not resolve the center of that place_id.",
                },
                meta,
            )
        meta.update({"origin_kind": "place", "location_origin": "explicit", "public_point": ll})
        return ll, None, meta

    m = _LATLNG_RE.match(s)
    if m:
        lat, lng = float(m.group(1)), float(m.group(2))
        if -90 <= lat <= 90 and -180 <= lng <= 180:
            meta.update(
                {
                    "origin_kind": "explicit",
                    "location_origin": "explicit",
                    "public_point": {"lat": lat, "lng": lng},
                }
            )
            return {"lat": lat, "lng": lng}, None, meta
        return (
            None,
            {
                "status": "invalid_input",
                "message": "Coordinates out of range (lat -90..90, lng -180..180).",
            },
            meta,
        )

    if for_route:
        meta.update({"origin_kind": "explicit", "location_origin": "explicit"})
        return {"address": s[:256]}, None, meta

    if len(s) < 3:
        return (
            None,
            {
                "status": "invalid_input",
                "message": (
                    "Location search text must be at least 3 characters; "
                    "name a street, landmark, or neighborhood."
                ),
            },
            meta,
        )
    # Forward geocode address/landmark for nearby/search center (Go kind='address' 3..256 runes).
    payload = await client.post("geocode", {"kind": "address", "address": s[:256]}, signal=signal)
    add_cost(payload)
    results = payload.get("results") if isinstance(payload.get("results"), list) else []
    if not results:
        return (
            None,
            {
                "status": "not_found",
                "message": "No map location matched that text. Use a fuller address.",
                "instruction": "Ask for a fuller street address, intersection, or city name.",
            },
            meta,
        )
    ll = _extract_latlng(results[0])
    if ll is None:
        return (
            None,
            {
                "status": "not_found",
                "message": f"Could not resolve map coordinates for {s[:80]!r}.",
            },
            meta,
        )
    meta.update({"origin_kind": "explicit", "location_origin": "explicit", "public_point": ll})
    return ll, None, meta


def _local_prevalidate(p: PlacesParams, tool_call_id: str) -> ToolResult | None:
    if p.action in ("nearby", "search") and p.detail not in ("basic", "rich"):
        return _invalid(
            tool_call_id,
            f"detail={p.detail!r} is not supported on {p.action}: pass detail='basic' or 'rich'.",
        )
    if p.open_now and p.action != "search":
        return _invalid(
            tool_call_id,
            (
                "open_now is only supported on action='search'. Use "
                "action='search' with query and open_now=true."
            ),
        )
    if len(p.types) > 10:
        return _invalid(tool_call_id, "types may contain at most 10 entries.")
    if p.action == "locate":
        for t in p.types:
            if t not in GEOCODE_TYPES_ALLOWLIST:
                return _invalid(
                    tool_call_id,
                    f"locate type {t!r} not allowed: "
                    + "use street_address, premise, route, locality, postal_code or neighborhood.",
                )
    else:
        for t in p.types:
            if t not in TABLE_A_TYPES:
                return _invalid(
                    tool_call_id,
                    f"Unknown Table A place type {t!r} (use snake_case types like cafe).",
                )
    if p.action == "nearby":
        if not (p.near and p.near.strip()):
            return _invalid(
                tool_call_id,
                (
                    "near is required for nearby — pass 'me' for current "
                    "location or a neighborhood/address."
                ),
            )
    if p.action == "search":
        q = (p.query or "").strip()
        if not q:
            return _invalid(
                tool_call_id, "query is required for action='search' (1-256 characters)."
            )
        if _LATLNG_RE.match(q):
            return _invalid(
                tool_call_id,
                (
                    "query cannot be bare coordinates; pass a place name "
                    "and use near='lat,lng' if biasing by coordinates."
                ),
            )
    if p.action == "details":
        pids = [pid.strip() for pid in (p.place_ids or []) if pid and pid.strip()]
        if not pids:
            return _invalid(tool_call_id, "details requires place_ids (1-10).")
        for pid in pids:
            if not PLACE_ID_RE.match(pid):
                return _invalid(tool_call_id, f"Invalid place_id format {pid[:40]!r}.")
    if p.action == "locate" and p.query and p.query.strip():
        if len(p.query.strip()) < 3:
            return _invalid(tool_call_id, "address to locate must be at least 3 characters.")
    if p.action == "route":
        dest = (p.destination or "").strip()
        if not dest:
            return _invalid(
                tool_call_id, "route requires destination (an address, place:ID, or 'me')."
            )
        modes = list(p.modes or ["DRIVE"])
        if len(set(modes)) != len(modes):
            return _invalid(tool_call_id, "modes must not contain duplicate values.")
        if p.via and "TRANSIT" in modes:
            return _invalid(
                tool_call_id,
                (
                    "modes containing TRANSIT cannot be combined with via "
                    "intermediate stops. Remove TRANSIT or remove via."
                ),
            )
        if p.traffic and any(m != "DRIVE" for m in modes):
            return _invalid(
                tool_call_id,
                (
                    "traffic=true is only available when all modes are "
                    "DRIVE. Remove traffic or set modes=['DRIVE']."
                ),
            )
    if (
        p.action == "nearby"
        and p.include_travel_times
        and p.traffic
        and (p.modes[0] if p.modes else "DRIVE") != "DRIVE"
    ):
        return _invalid(
            tool_call_id,
            "traffic=true with include_travel_times requires the first travel mode to be DRIVE.",
        )
    return None


def _wrapper_detail(p: PlacesParams) -> str:
    if p.action in ("nearby", "search"):
        return p.detail if p.detail in ("basic", "rich") else "basic"
    # details: 'basic' or omitted maps to 'pro' ($0.017 with name).
    return "pro" if p.detail == "basic" else p.detail


def _client_route(p: PlacesParams) -> str:
    return {
        "nearby": "nearby",
        "search": "search",
        "details": "details",
        "route": "eta",
        "locate": "geocode",
    }[p.action]


def _png_dims(png: bytes) -> tuple[int, int]:
    if len(png) >= 24 and png[:8] == b"\x89PNG\r\n\x1a\n":
        w = int.from_bytes(png[16:20], "big")
        h = int.from_bytes(png[20:24], "big")
        if w > 0 and h > 0:
            return w, h
    return (480, 260)


async def _maybe_attach_map(
    client: MapsClient,
    results: list[dict[str, Any]],
    add_cost: Callable[[Any], None],
    signal: Any,
    *,
    origin_kind: str | None = None,
    center_ll: dict[str, float] | None = None,
) -> dict[str, Any] | None:
    """Render staticmap PNG attachment with public-POI geometry (never private GPS)."""
    markers: list[dict[str, float]] = []
    for row in results:
        ll = _extract_latlng(row)
        if ll is not None:
            markers.append({"lat": round(ll["lat"], 6), "lng": round(ll["lng"], 6)})
        if len(markers) >= 8:
            break
    if not markers:
        return None
    body: dict[str, Any] = {"size": "card", "maptype": "roadmap", "markers": markers}
    # Only explicit public origins or POI detail centers go into map_image.center —
    # NEVER user's private GPS or IP centroid.
    allow_center = origin_kind not in ("device_gps", "network_approx")
    if allow_center and center_ll is not None:
        body["center"] = {
            "lat": round(float(center_ll["lat"]), 6),
            "lng": round(float(center_ll["lng"]), 6),
        }
        body["zoom"] = 14
    try:
        png, cost, headers = await client.post_staticmap(body, signal=signal)
        if cost is not None:
            uid = ""
            for hk, hv in (headers or {}).items():
                if str(hk).lower() == "x-radient-usage-record-id":
                    uid = str(hv)
                    break
            add_cost({"cost": {"amount_usd": cost, "basis": "billed"}, "usage_record_id": uid})
    except Exception as exc:  # noqa: BLE001 — map PNG failure must not lose place results
        logger.debug("places staticmap skipped: %s", type(exc).__name__)
        return None
    try:
        from local_operator.session.attachments import AttachmentStore

        ref = AttachmentStore().put(base64.b64encode(png).decode("ascii"), "image/png")
        if ref is None or not getattr(ref, "digest", None):
            return None
        w, h = _png_dims(png)
        out: dict[str, Any] = {
            "digest": ref.digest,
            "attachment_id": ref.digest,
            "aspect_w": w,
            "aspect_h": h,
            "mime_type": "image/png",
            "size": "card",
            "maptype": "roadmap",
            "markers": markers,
        }
        if "center" in body:
            out["center"] = body["center"]
            out["zoom"] = body["zoom"]
        return out
    except Exception as exc:  # noqa: BLE001
        logger.debug("places staticmap store skipped: %s", type(exc).__name__)
        return None


class _CostAccumulator:
    """Tracks summed upstream-reported costs and their truth basis."""

    def __init__(self, on_leg: Callable[[Any], None] | None = None) -> None:
        self._on_leg = on_leg
        self.amount = 0.0
        self.known = False
        self.usage_ids: list[str] = []
        self._bases: list[str] = []

    def record(self, payload_or_amount: Any) -> None:
        if self._on_leg is not None:
            self._on_leg(payload_or_amount)
        if isinstance(payload_or_amount, dict):
            c = extract_cost_usd(payload_or_amount)
            uid = extract_usage_record_id(payload_or_amount)
            b = extract_cost_basis(payload_or_amount)
        elif payload_or_amount is not None:
            c = float(payload_or_amount)
            uid = ""
            b = "billed"
        else:
            c, uid, b = None, "", "billed"
        if c is not None:
            self.known = True
            if c > 0:
                self.amount = sum_usd(self.amount, c)
        if uid and uid not in self.usage_ids:
            self.usage_ids.append(uid)
        self._bases.append(b)

    def basis_name(self) -> str:
        if any(b == "billed" for b in self._bases):
            return "billed"
        for b in self._bases:
            if b in ("estimated", "quote", "reservation"):
                return b
        return self._bases[0] if self._bases else "billed"

    def detail_cost_usd(self) -> float | None:
        if not self.known or self.amount <= 0:
            return None
        return round(self.amount, 6)

    def single_usage_id(self) -> str:
        return self.usage_ids[0] if len(self.usage_ids) == 1 else ""


@dataclass
class _RunCtx:
    tool_call_id: str
    p: PlacesParams
    client: Any
    broker: Any
    signal: Any
    on_update: Any
    tracker: _CostAccumulator
    t0: float = field(default_factory=lambda: time.monotonic())

    @property
    def add_cost(self) -> Callable[[Any], None]:
        return self.tracker.record

    def spent_cost(self) -> float | None:
        return self.tracker.detail_cost_usd()

    def cost_basis(self) -> str:
        return self.tracker.basis_name()

    _priv: list[tuple[float, float]] = field(default_factory=list)
    _request_id_hint: str = ""

    @property
    def private_points(self) -> list[tuple[float, float]]:
        return self._priv

    def remember_private(self, lat: float, lng: float) -> None:
        self._priv.append((lat, lng))

    def p_target_label(self) -> str:
        return "your device"


def _collect_providers(
    payload: dict[str, Any], results: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    raw_lists: list[Any] = [payload.get("data_providers")]
    for row in results or []:
        if isinstance(row, dict):
            raw_lists.append(row.get("data_providers"))
    for raw in raw_lists:
        for dp in map_data_providers(raw):
            key = (dp.get("provider"), dp.get("uri"))
            if not any((m.get("provider"), m.get("uri")) == key for m in merged):
                merged.append(dp)
    return merged[:10]


async def _emit_querying(ctx: _RunCtx, text: str = "Searching nearby places…") -> None:
    if ctx.on_update is None:
        return
    lp = {
        "phase": "querying_places",
        "elapsed_s": round(max(0.0, time.monotonic() - ctx.t0), 1),
        "target_label": ctx.p_target_label(),
        "coalesced": True,
    }
    payload = {
        "content": [{"type": "text", "text": text[:60]}],
        "details": {
            "state": "pending",
            "status": "location_pending",
            "phase": "querying_places",
            "location_progress": lp,
        },
    }
    try:
        res = ctx.on_update(payload)
        if inspect.isawaitable(res):
            await res
    except Exception:  # noqa: BLE001 — progress callback never fails tool call
        pass


async def _nearby_with_network_origin(
    ctx: _RunCtx,
    resolved: dict[str, Any] | None,
    meta: dict[str, Any],
) -> tuple[dict[str, Any], str, str, list[str]]:
    p = ctx.p
    extra_warnings: list[str] = []
    assert resolved is not None
    body: dict[str, Any] = {
        "radius_m": p.radius_m,
        "detail": _wrapper_detail(p),
        "limit": p.limit,
        "rank": p.rank_preference,
    }
    origin_kind = str(meta.get("origin_kind") or "explicit")
    location_origin = str(meta.get("location_origin") or "explicit")
    if resolved.get("kind") == "network_area":
        body["near"] = {"kind": "network_area"}
        body["network_consent"] = "network_approx"
        body["radius_m"] = min(50000, max(p.radius_m, 25000))
        origin_kind = "network_approx"
        location_origin = "network_approx"
        extra_warnings.append(
            "Approximate area from network location — results may be tens of km off."
        )
    else:
        body["near"] = {"lat": resolved["lat"], "lng": resolved["lng"]}
    if p.types:
        body["included_types"] = list(p.types)[:10]
    if p.include_travel_times:
        body["include_travel_times"] = True
        body["limit"] = min(p.limit, 5)
        tm = p.modes[0] if p.modes else "DRIVE"
        body["travel_mode"] = tm
        if p.traffic and tm == "DRIVE":
            body["traffic"] = True
    return body, origin_kind, location_origin, extra_warnings


def _status_from_err(
    tool_call_id: str, action: str, err: dict[str, Any], meta: dict[str, Any]
) -> ToolResult:
    if str(err.get("status") or "") == "invalid_input":
        return _invalid(tool_call_id, str(err.get("message") or "invalid location input"))
    return _status_result(
        tool_call_id,
        action,
        err,
        origin_kind=meta.get("origin_kind"),
        location_origin=meta.get("location_origin"),
    )


async def _action_locate(ctx: _RunCtx) -> ToolResult:
    p = ctx.p
    action = "locate"
    origin_kind = "explicit"
    location_origin = "explicit"
    handle_hint: str | None = None
    warnings: list[str] = []

    if p.query and p.query.strip():
        q = p.query.strip()[:256]
        await _emit_querying(ctx, "Looking up address…")
        payload = await ctx.client.post(
            "geocode",
            {"kind": "address", "address": q, "limit": min(max(p.limit, 1), 5)},
            signal=ctx.signal,
        )
        ctx.add_cost(payload)
        rows = payload.get("results") if isinstance(payload.get("results"), list) else []
        warnings = [w for w in (payload.get("warnings") or []) if isinstance(w, str)]
    else:
        near_s = (p.near or "me").strip()
        resolved, err, meta = await _resolve_near_point(
            near_s,
            for_route=False,
            client=ctx.client,
            broker=ctx.broker,
            signal=ctx.signal,
            on_update=ctx.on_update,
            add_cost=ctx.add_cost,
            private_points=ctx.private_points,
        )
        if err is not None:
            return _status_from_err(ctx.tool_call_id, action, err, meta)
        if resolved and resolved.get("kind") == "network_area":
            return _ok_results_result(
                ctx.tool_call_id,
                action,
                [],
                details_extra={
                    "origin_kind": "network_approx",
                    "location_origin": "network_approx",
                    "accuracy_note": NETWORK_APPROX_NOTE,
                    "message": (
                        "Approximate network-area location is available (coarse "
                        "estimate; name an address or enable precise sharing "
                        "for exact position)."
                    ),
                    "warnings": [
                        "Approximate area from network location — results may be tens of km off."
                    ],
                },
            )
        assert resolved is not None
        if meta.get("handle"):
            handle_hint = meta.get("handle")
        rev_types = [t for t in (p.types or DEFAULT_REVERSE_TYPES) if t in GEOCODE_TYPES_ALLOWLIST][
            :5
        ]
        rev_body: dict[str, Any] = {
            "kind": "location",
            "lat": float(resolved["lat"]),
            "lng": float(resolved["lng"]),
            "limit": min(max(p.limit, 1), 3),
        }
        if rev_types:
            rev_body["types"] = rev_types
        origin_kind = str(meta.get("origin_kind") or "device_gps")
        location_origin = str(meta.get("location_origin") or "device_gps")
        await _emit_querying(ctx, "Looking up current area…")
        payload = await ctx.client.post("geocode", rev_body, signal=ctx.signal)
        ctx.add_cost(payload)
        rows = payload.get("results") if isinstance(payload.get("results"), list) else []
        warnings = [w for w in (payload.get("warnings") or []) if isinstance(w, str)]

    safe_rows: list[dict[str, Any]] = []
    for r in rows[:5]:
        if isinstance(r, dict):
            item = dict(r)
            item.pop("location", None)
            item.pop("lat", None)
            item.pop("lng", None)
            item["place_id"] = str(r.get("place_id") or "")
            safe_rows.append(item)
    dp = _collect_providers(payload if isinstance(payload, dict) else {}, safe_rows)
    return _ok_results_result(
        ctx.tool_call_id,
        action,
        safe_rows,
        details_extra={
            "origin_kind": origin_kind,
            "location_origin": location_origin,
            "warnings": warnings,
            "data_providers": dp,
            "handle": handle_hint,
            "cost_usd": ctx.spent_cost(),
            "cost_basis": ctx.cost_basis(),
        },
    )


async def _action_details(ctx: _RunCtx) -> ToolResult:
    p = ctx.p
    det_wire = _wrapper_detail(p)
    pids = [pid.strip() for pid in (p.place_ids or []) if pid and pid.strip()][:10]
    await _emit_querying(ctx, "Fetching place details…")

    async def _detail_one(pid: str) -> dict[str, Any]:
        pl = await ctx.client.post(
            "details", {"place_id": pid, "detail": det_wire}, signal=ctx.signal
        )
        ctx.add_cost(pl)
        return pl

    outcomes = await asyncio.gather(*(_detail_one(pid) for pid in pids), return_exceptions=True)
    raw_results: list[dict[str, Any]] = []
    warnings: list[str] = []
    payloads: list[dict[str, Any]] = []
    failed_codes: list[str] = []
    first_exc: BaseException | None = None
    for out in outcomes:
        if isinstance(out, BaseException):
            if first_exc is None:
                first_exc = out
            failed_codes.append(str(getattr(out, "code", type(out).__name__)))
            continue
        if not isinstance(out, dict):
            continue
        payloads.append(out)
        pl_obj = out.get("place") if isinstance(out.get("place"), dict) else None
        _res_l = out.get("results") if isinstance(out.get("results"), list) else []
        row = pl_obj or (_res_l[0] if _res_l else None)
        if isinstance(row, dict):
            row_copy = dict(row)
            if row_copy.get("place_id") is None and row_copy.get("id"):
                row_copy["place_id"] = row_copy.get("id")
            raw_results.append(row_copy)
        for w in out.get("warnings") or []:
            if isinstance(w, str) and w not in warnings:
                warnings.append(w)
    if failed_codes:
        warnings.append(
            f"{len(failed_codes)} of {len(pids)} place lookups failed ({failed_codes[0]})."
        )
    if not raw_results and first_exc is not None:
        raise first_exc
    dp: list[dict[str, Any]] = []
    for pl in payloads:
        for entry in _collect_providers(pl, None):
            if entry not in dp:
                dp.append(entry)
    map_image = None
    center_ll = _extract_latlng(raw_results[0]) if raw_results else None
    if p.include_map and raw_results and center_ll is not None:
        map_image = await _maybe_attach_map(
            ctx.client,
            raw_results,
            ctx.add_cost,
            ctx.signal,
            origin_kind="explicit",
            center_ll=center_ll,
        )
    return _ok_results_result(
        ctx.tool_call_id,
        "details",
        raw_results,
        details_extra={
            "origin_kind": "explicit",
            "location_origin": "explicit",
            "warnings": warnings,
            "data_providers": dp,
            "map_image": map_image,
            "cost_usd": ctx.spent_cost(),
            "cost_basis": ctx.cost_basis(),
        },
        omit_name=(p.detail == "address"),
    )


async def _action_nearby(ctx: _RunCtx) -> ToolResult:
    p = ctx.p
    near_raw = (p.near or "").strip()
    resolved, err, meta = await _resolve_near_point(
        near_raw,
        for_route=False,
        client=ctx.client,
        broker=ctx.broker,
        signal=ctx.signal,
        on_update=ctx.on_update,
        add_cost=ctx.add_cost,
        private_points=ctx.private_points,
    )
    if err is not None:
        return _status_from_err(ctx.tool_call_id, "nearby", err, meta)
    body, origin_kind, location_origin, extra_warnings = await _nearby_with_network_origin(
        ctx, resolved, meta
    )
    await _emit_querying(ctx, "Searching nearby places…")
    payload = await ctx.client.post("nearby", body, signal=ctx.signal)
    ctx.add_cost(payload)
    results = payload.get("results") if isinstance(payload.get("results"), list) else []
    if payload.get("location_origin") in ("network_approx", "approximate_network") or (
        isinstance(payload.get("near"), dict) and payload["near"].get("kind") == "network_area"
    ):
        origin_kind = "network_approx"
        location_origin = "network_approx"
    if origin_kind == "network_approx" and not any(
        "Approximate area from network" in w for w in extra_warnings
    ):
        extra_warnings.append(
            "Approximate area from network location — results may be tens of km off."
        )
    warnings = list(extra_warnings) + [
        w for w in (payload.get("warnings") or []) if isinstance(w, str) and w not in extra_warnings
    ]
    dp = _collect_providers(payload, results)
    map_image = None
    if p.include_map and results:
        center_ll = meta.get("public_point") if origin_kind == "explicit" else None
        map_image = await _maybe_attach_map(
            ctx.client,
            results,
            ctx.add_cost,
            ctx.signal,
            origin_kind=origin_kind,
            center_ll=center_ll,
        )
    return _ok_results_result(
        ctx.tool_call_id,
        "nearby",
        results,
        details_extra={
            "origin_kind": origin_kind,
            "location_origin": location_origin,
            "handle": meta.get("handle"),
            "warnings": warnings,
            "data_providers": dp,
            "map_image": map_image,
            "cost_usd": ctx.spent_cost(),
            "cost_basis": ctx.cost_basis(),
        },
    )


async def _action_search(ctx: _RunCtx) -> ToolResult:
    p = ctx.p
    body: dict[str, Any] = {
        "text_query": (p.query or "").strip()[:256],
        "detail": _wrapper_detail(p),
        "limit": p.limit,
    }
    origin_kind = "explicit"
    location_origin = "explicit"
    handle_hint: str | None = None
    extra_warnings: list[str] = []
    center_ll: dict[str, float] | None = None

    if p.near and p.near.strip():
        near_s = p.near.strip()
        resolved, err, meta = await _resolve_near_point(
            near_s,
            for_route=False,
            client=ctx.client,
            broker=ctx.broker,
            signal=ctx.signal,
            on_update=ctx.on_update,
            add_cost=ctx.add_cost,
            private_points=ctx.private_points,
        )
        if err is not None:
            return _status_from_err(ctx.tool_call_id, "search", err, meta)
        origin_kind = str(meta.get("origin_kind") or "explicit")
        location_origin = str(meta.get("location_origin") or "explicit")
        handle_hint = meta.get("handle")
        if resolved and resolved.get("kind") == "network_area":
            # Go search rejects near={kind: network_area}; never drop origin silently
            # and never label broad text results as precise nearby around user.
            return _status_result(
                ctx.tool_call_id,
                "search",
                {
                    "status": "network_area_unavailable",
                    "message": (
                        "Approximate network location is too coarse to anchor a "
                        "text search. Name a neighborhood, city, or street "
                        "address to search around."
                    ),
                    "instruction": (
                        "Ask for or use a named neighborhood/city in near (e.g. "
                        "near='Downtown Toronto'), or offer precise location "
                        "sharing."
                    ),
                    "origin_kind": "network_approx",
                    "location_origin": "network_approx",
                },
            )
        assert resolved is not None
        body["near"] = {"lat": float(resolved["lat"]), "lng": float(resolved["lng"])}
        body["radius_m"] = p.radius_m
        if origin_kind == "explicit":
            center_ll = meta.get("public_point")

    if p.open_now:
        body["open_now"] = True
    if p.types:
        body["included_type"] = p.types[0]
    if p.rank_preference == "DISTANCE":
        body["rank"] = "DISTANCE"
    await _emit_querying(ctx, "Searching Google Maps…")
    payload = await ctx.client.post("search", body, signal=ctx.signal)
    ctx.add_cost(payload)
    results = payload.get("results") if isinstance(payload.get("results"), list) else []
    warnings = extra_warnings + [w for w in (payload.get("warnings") or []) if isinstance(w, str)]
    dp = _collect_providers(payload, results)
    map_image = None
    if p.include_map and results:
        map_image = await _maybe_attach_map(
            ctx.client,
            results,
            ctx.add_cost,
            ctx.signal,
            origin_kind="explicit" if origin_kind == "explicit" else "device_gps",
            center_ll=center_ll if origin_kind == "explicit" else None,
        )
    return _ok_results_result(
        ctx.tool_call_id,
        "search",
        results,
        details_extra={
            "origin_kind": origin_kind,
            "location_origin": location_origin,
            "handle": handle_hint,
            "warnings": warnings,
            "data_providers": dp,
            "map_image": map_image,
            "cost_usd": ctx.spent_cost(),
            "cost_basis": ctx.cost_basis(),
        },
    )


async def _action_route(ctx: _RunCtx) -> ToolResult:
    p = ctx.p
    origin_raw = (p.origin or "me").strip()
    dest_raw = (p.destination or "").strip()
    o_wp, err, meta_o = await _resolve_near_point(
        origin_raw,
        for_route=True,
        client=ctx.client,
        broker=ctx.broker,
        signal=ctx.signal,
        on_update=ctx.on_update,
        add_cost=ctx.add_cost,
        private_points=ctx.private_points,
    )
    if err is not None:
        return _status_from_err(ctx.tool_call_id, "route", err, meta_o)
    assert o_wp is not None
    if o_wp.get("kind") == "network_area":
        return _status_result(
            ctx.tool_call_id,
            "route",
            {
                "status": "network_area_unavailable",
                "message": (
                    "Approximate network location is too coarse for "
                    "directions. Name a starting address or allow "
                    "current-location access."
                ),
                "instruction": (
                    "Ask the user for a starting neighborhood or street "
                    "address, or search around a named origin."
                ),
                "origin_kind": "network_approx",
                "location_origin": "network_approx",
            },
        )

    d_wp, err_d, meta_d = await _resolve_near_point(
        dest_raw,
        for_route=True,
        client=ctx.client,
        broker=ctx.broker,
        signal=ctx.signal,
        on_update=ctx.on_update,
        add_cost=ctx.add_cost,
        private_points=ctx.private_points,
    )
    if err_d is not None:
        return _status_from_err(ctx.tool_call_id, "route", err_d, meta_d)
    assert d_wp is not None
    if d_wp and d_wp.get("kind") == "network_area":
        return _status_result(
            ctx.tool_call_id,
            "route",
            {
                "status": "network_area_unavailable",
                "message": (
                    "Approximate network location is too coarse for "
                    "directions. Name a destination address or allow "
                    "current-location access."
                ),
                "instruction": "Use a named destination address for route directions.",
            },
        )

    sem = asyncio.Semaphore(4)

    async def _via_one(v: str) -> Any:
        async with sem:
            return await _resolve_near_point(
                v.strip(),
                for_route=True,
                client=ctx.client,
                broker=ctx.broker,
                signal=ctx.signal,
                on_update=None,
                add_cost=ctx.add_cost,
                private_points=ctx.private_points,
            )

    via_inputs = [v.strip() for v in (p.via or [])[:10] if v and v.strip()]
    via_wps: list[dict[str, Any]] = []
    if via_inputs:
        via_out = await asyncio.gather(*(_via_one(v) for v in via_inputs), return_exceptions=True)
        for v_txt, vo in zip(via_inputs, via_out):
            if isinstance(vo, BaseException):
                return _invalid(
                    ctx.tool_call_id,
                    f"Could not resolve via stop {v_txt[:60]!r} ({type(vo).__name__}).",
                )
            v_wp, v_err, _v_meta = vo
            if v_err is not None:
                return _status_from_err(ctx.tool_call_id, "route", v_err, {})
            if v_wp and "kind" not in v_wp:
                via_wps.append(v_wp)

    modes = list(p.modes or ["DRIVE"])[:4]
    body: dict[str, Any] = {
        "origin": o_wp,
        "destination": d_wp,
        "modes": modes,
        "traffic": bool(p.traffic),
    }
    if via_wps:
        body["intermediate_waypoints"] = via_wps
    await _emit_querying(ctx, "Computing routes and travel times…")
    payload = await ctx.client.post("eta", body, signal=ctx.signal)
    ctx.add_cost(payload)
    routes = payload.get("routes") if isinstance(payload.get("routes"), list) else []
    details = build_places_details(
        action="route",
        state="ok",
        status="ok",
        results=[],
        routes=routes,
        modes_failed=payload.get("modes_failed") or [],
        matrix=payload.get("matrix"),
        warnings=payload.get("warnings") or [],
        origin_kind=meta_o.get("origin_kind") or "explicit",
        location_origin=meta_o.get("location_origin") or "explicit",
        target_label=meta_o.get("target_label"),
        handle=meta_o.get("handle"),
        cost_usd=ctx.spent_cost(),
        cost_basis=ctx.cost_basis(),
        data_providers=_collect_providers(payload, None),
        private_points=ctx.private_points,
    )
    if not routes:
        details["message"] = "No route was returned for those waypoints and modes."
    payload_model = build_model_payload(action="route", status="ok", details=details)
    return ToolResult(
        tool_call_id=ctx.tool_call_id,
        tool_name="places",
        content=[TextContent(text=format_model_json(payload_model))],
        details=details,
        is_error=False,
    )


def _tool_error_result(
    tool_call_id: str,
    action: str,
    *,
    status: str,
    message: str,
    model_payload: dict[str, Any],
    is_error: bool,
    state: str,
    error_code: str | None = None,
    origin_kind: str | None = None,
    location_origin: str | None = None,
) -> ToolResult:
    details = build_places_details(
        action=action,
        state=state,
        status=status,
        message=message,
        origin_kind=origin_kind,
        location_origin=location_origin,
    )
    if error_code:
        details["error_code"] = error_code[:64]
    model_payload = dict(model_payload)
    model_payload["status"] = status
    model_payload["state"] = state
    model_payload["tts_safe"] = False
    model_payload["voice_hint"] = VOICE_HINT
    model_payload["attribution"] = "Google Maps"
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name="places",
        content=[TextContent(text=format_model_json(model_payload))],
        details=details,
        is_error=is_error,
    )


async def _run_action(
    *,
    tool_call_id: str,
    args: dict[str, Any],
    signal: Any,
    on_update: Any,
    cd: Path,
    get_client: Callable[[], Any],
    get_broker: Callable[[], Any],
    add_cost: Callable[[Any], None],
) -> ToolResult:
    try:
        p = PlacesParams.model_validate(args if isinstance(args, dict) else {})
    except ValidationError as exc:
        err0 = exc.errors()[0] if exc.errors() else {}
        loc = str(err0.get("loc") or "args")[:40]
        msg = f"Invalid places arguments at {loc}: check schema."
        return _invalid(tool_call_id, msg)
    pre = _local_prevalidate(p, tool_call_id)
    if pre is not None:
        return pre
    client = get_client()
    broker = get_broker()
    action = p.action
    ctx = _RunCtx(
        tool_call_id=tool_call_id,
        p=p,
        client=client,
        broker=broker,
        signal=signal,
        on_update=on_update,
        tracker=_CostAccumulator(add_cost),
    )
    handlers: dict[str, Callable[[_RunCtx], Any]] = {
        "locate": _action_locate,
        "details": _action_details,
        "nearby": _action_nearby,
        "search": _action_search,
        "route": _action_route,
    }
    try:
        return await handlers[action](ctx)
    except MapsCreditError:
        msg = (
            "Google Maps needs a funded Radient balance. Top up at "
            "console.radienthq.com (billing) to continue."
        )
        return _tool_error_result(
            tool_call_id,
            action,
            status="insufficient_credit",
            message=msg,
            model_payload={
                "message": msg,
                "instruction": (
                    "Explain briefly that Maps calls need a funded Radient "
                    "Pass balance (console.radienthq.com) and offer non-GPS "
                    "alternatives."
                ),
            },
            is_error=True,
            state="error",
        )
    except MapsAuthScopeError as exc:
        raw_code = str(getattr(exc, "code", "") or "maps_oauth_scope_required")
        msg = (
            "Your Radient sign-in token isn't authorized for Maps. Re-run lop login radient "
            "to refresh sign-in, or sign in with a Radient Pass API key."
        )
        return _tool_error_result(
            tool_call_id,
            action,
            status="maps_oauth_scope_required",
            message=msg,
            error_code=raw_code,
            model_payload={
                "message": msg,
                "code": raw_code,
                "instruction": (
                    "Tell the user to re-run lop login radient or use a "
                    "Radient Pass API key. Do not retry Maps in a loop."
                ),
            },
            is_error=True,
            state="error",
        )
    except MapsNetworkAreaFirstPartyError:
        msg = (
            "Approximate network location is only available from "
            "official Local Operator clients. Share precise "
            "location or name a neighborhood or city."
        )
        return _tool_error_result(
            tool_call_id,
            action,
            status="network_area_unavailable",
            message=msg,
            model_payload={
                "message": msg,
                "retryable": False,
                "instruction": (
                    "Do not retry network_area lookup on this client. Ask "
                    "for a named neighborhood/city or explicit origin."
                ),
            },
            is_error=False,
            state="declined",
        )
    except MapsNetworkAreaUncertainError:
        msg = (
            "Approximate network location is too uncertain right "
            "now. Name a neighborhood, cross-street or city to "
            "search around."
        )
        return _tool_error_result(
            tool_call_id,
            action,
            status="network_area_unavailable",
            message=msg,
            model_payload={
                "message": msg,
                "retryable": False,
                "instruction": "Offer a named neighborhood or address to search around.",
            },
            is_error=False,
            state="declined",
            origin_kind="network_approx",
            location_origin="network_approx",
        )
    except MapsRateLimitError as exc:
        ra = int(min(3600, max(1, round(exc.retry_after_s or 30))))
        msg = f"Google Maps rate limit reached; retry after ~{ra}s."
        return _tool_error_result(
            tool_call_id,
            action,
            status="rate_limited",
            message=msg,
            model_payload={
                "retry_after_s": ra,
                "message": msg,
                "instruction": f"Maps rate-limited (~{ra}s). Retry later or use non-Maps help.",
            },
            is_error=True,
            state="error",
        )
    except MapsClientError as exc:
        raw_code = str(getattr(exc, "code", "") or "maps_error")
        http_st = int(getattr(exc, "http_status", 502) or 502)
        clean_detail = str(exc)[:200]
        if (
            raw_code in ("maps_oauth_scope_required", "insufficient_scope", "invalid_scope")
            or http_st == 401
        ):
            msg = (
                "Your Radient sign-in token isn't authorized for Maps. Re-run lop login radient "
                "to refresh sign-in, or sign in with a Radient Pass API key."
            )
            return _tool_error_result(
                tool_call_id,
                action,
                status="maps_oauth_scope_required",
                message=msg,
                error_code=raw_code,
                model_payload={
                    "message": msg,
                    "code": raw_code,
                    "instruction": (
                        "Tell the user to re-run lop login radient to refresh "
                        "Maps scope, or use a Radient Pass API key."
                    ),
                },
                is_error=True,
                state="error",
            )
        if http_st in (400, 422) or raw_code.startswith("invalid_"):
            msg = f"Google Maps rejected these parameters: {clean_detail}"
            return _tool_error_result(
                tool_call_id,
                action,
                status="invalid_input",
                message=msg[:240],
                error_code=raw_code,
                model_payload={
                    "message": msg[:240],
                    "instruction": "Fix the parameters and retry once with corrected values.",
                },
                is_error=True,
                state="error",
            )
        msg = "Google Maps is temporarily unavailable right now."
        return _tool_error_result(
            tool_call_id,
            action,
            status="upstream_error",
            message=msg,
            error_code=raw_code,
            model_payload={
                "message": msg,
                "detail": clean_detail,
                "retryable": True,
                "instruction": (
                    "Continue with what you can answer without live Maps "
                    "data, or offer to retry once later. Do not retry in a "
                    "tight loop."
                ),
            },
            is_error=True,
            state="error",
        )


def places_tool_create_if(context: Any = None) -> AgentTool | None:
    """``TOOL_BUILDERS['places']`` entry point (Radient-only)."""
    return build_places_tool(context)


async def _resolve_anchor(
    raw: str,
    *,
    for_route: bool,
    client: MapsClient,
    broker: Any,
    signal: Any,
    add_cost: Callable[[Any], None],
    on_update: Any = None,
) -> tuple[Any, dict[str, Any] | None, dict[str, Any]]:
    """Alias with optional on_update for ``_run_action`` call sites."""
    return await _resolve_near_point(
        raw,
        for_route=for_route,
        client=client,
        broker=broker,
        signal=signal,
        on_update=on_update,
        add_cost=add_cost,
    )
