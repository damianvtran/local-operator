"""``places`` AgentTool — Google Maps via Radient wrapper (Radient-only createIf).

Never touches device location for explicit named origins. Never places user GPS
coordinates in model text, ``details``, logs or errors. Emits at most ONE
``emit_places_spend`` per tool invocation, summing all billed wrapper legs
(geocode / details resolution + primary call + optional staticmap PNG).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from local_operator.harness.types import AgentTool, TextContent, ToolResult
from local_operator.places.availability import places_radient_available
from local_operator.places.client import (
    MapsClient,
    MapsClientError,
    MapsCreditError,
    MapsNetworkAreaUncertainError,
    MapsRateLimitError,
)
from local_operator.places.cost import emit_places_spend, sum_usd
from local_operator.places.params import PlacesParams
from local_operator.places.present import (
    NETWORK_APPROX_NOTE,
    VOICE_HINT,
    build_model_payload,
    build_places_details,
    format_model_json,
)
from local_operator.places.table_a import TABLE_A_TYPES

logger = logging.getLogger(__name__)

TOOL_DESCRIPTION = (
    "Find places, directions, ETAs, and address lookups via Radient Maps "
    "(Google Places, Routes, Geocoding, Static Maps; billed 1:1 to Radient balance). "
    "Pass explicit locations directly (e.g. near='Union Station, Toronto' or 'place:<id>'); "
    "NEVER touch device location when the user named the place. Use near='me' or origin='me' "
    "ONLY for current-location intent ('near me', 'from here', 'closest right now'); it prompts "
    "for location consent/OS permission on the user's originating device and resumes automatically. "
    "If status is 'location_pending', tell the user once that you are waiting for their approval "
    "and end your turn — never poll or re-call. Voice rule: results are for on-screen display "
    "(tts_safe=false); never speak place names, addresses, ratings, hours, prices, distances or "
    "ETAs from results via TTS."
)

_LATLNG_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")
_ME_WORDS = frozenset({"me", "my location", "current location", "here", "near me", "my current location"})
PLACE_ID_RE = re.compile(r"^[A-Za-z0-9_:-]{1,128}$")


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
            gate = getattr(context, "person_approval", None) or getattr(context, "request_approval", None)
        sid = str(getattr(context, "session_id", "") or "standalone") if context is not None else "standalone"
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
        f"Tell the user in one short sentence that you are waiting for their location approval{where} "
        "and that you will continue automatically as soon as it arrives. Then END this turn "
        "(no more tool calls). Do NOT poll, do NOT re-call places for the same need, and do NOT ask "
        "the user to type 'go ahead' or 'done'. If they send a new topic instead, follow that new message."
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
        if not (allow_injected_client_without_login and (client is not None or client_factory is not None)):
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

    async def execute(tool_call_id, args, signal=None, on_update=None, tool_context=None) -> ToolResult:
        ctx = tool_context if tool_context is not None else context
        spend_cb = record_spend
        if spend_cb is None and ctx is not None:
            spend_cb = getattr(ctx, "record_channel_spend", None)

        spent_total = [0.0]
        usage_ids: list[str] = []
        spend_emitted = [False]

        def emit_once() -> None:
            if spend_emitted[0]:
                return
            spend_emitted[0] = True
            if spent_total[0] > 0:
                emit_places_spend(
                    spend_cb,
                    amount_usd=spent_total[0],
                    basis="billed",
                    usage_record_id=usage_ids[0] if usage_ids else "",
                )

        def add_cost(payload_or_amount: Any) -> None:
            from local_operator.places.cost import extract_cost_usd, extract_usage_record_id

            if isinstance(payload_or_amount, dict):
                c = extract_cost_usd(payload_or_amount)
                uid = extract_usage_record_id(payload_or_amount)
            else:
                c = float(payload_or_amount or 0.0)
                uid = ""
            if c > 0:
                spent_total[0] = sum_usd(spent_total[0], c)
            if uid and uid not in usage_ids:
                usage_ids.append(uid)

        try:
            return await _run_action(
                tool_call_id=tool_call_id,
                args=args,
                signal=signal,
                on_update=on_update,
                cd=cd,
                get_client=get_client,
                get_broker=get_broker,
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
    details = build_places_details(
        state="error", status="invalid_input", message=message
    )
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
    status = str(status_payload.get("status") or "location_unavailable")
    message = str(status_payload.get("message") or status.replace("_", " "))
    state = "pending" if status == "location_pending" else "error"
    details = build_places_details(
        action=action,
        state=state,
        status=status,
        message=message,
        origin_kind=origin_kind or status_payload.get("origin_kind"),
        location_origin=location_origin or status_payload.get("location_origin"),
        target_label=status_payload.get("target_label"),
        request_id=status_payload.get("request_id") if state == "pending" else None,
        handle=status_payload.get("handle") if state == "pending" else None,
    )
    model_payload: dict[str, Any] = dict(status_payload)
    model_payload["tts_safe"] = False
    model_payload["voice_hint"] = VOICE_HINT
    model_payload["attribution"] = "Google Maps"
    if status == "location_pending":
        model_payload["instruction"] = _pending_instruction(status_payload.get("target_label"))
    elif status == "location_declined":
        model_payload.setdefault(
            "instruction",
            "Do not call places again for device location in this turn. "
            "Offer to search around a named neighborhood or address instead.",
        )
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name="places",
        content=[TextContent(text=format_model_json(model_payload))],
        details=details,
        is_error=False,
    )


def _ok_results_result(
    tool_call_id: str,
    action: str,
    results: list[dict[str, Any]],
    *,
    details_extra: dict[str, Any] | None = None,
    omit_name: bool = False,
) -> ToolResult:
    details_extra = details_extra or {}
    cost_usd = float(details_extra.pop("cost_usd", 0.0) or 0.0)
    results_present = bool(results)
    state = details_extra.pop("state", None) or ("ready" if results_present else "empty")
    details = build_places_details(
        action=action,
        results=results,
        state=state,
        cost_usd=cost_usd if state != "error" else None,
        **details_extra,
        omit_name=omit_name,
    )
    if details.get("cost_usd") is None and state != "error":
        details["cost_usd"] = round(cost_usd, 6)
    if state != "error":
        details["cost"] = {"amount_usd": round(cost_usd, 6), "basis": "billed"}
    payload = build_model_payload(action=action, status=str(details.get("status") or "ok"), details=details)
    if not results_present and action in ("nearby", "search"):
        payload["message"] = (
            details.get("message")
            or "No places matched these filters. Try widening radius_m once (e.g. 5000) or adjusting query/types."
        )
        details["message"] = payload["message"]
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
        if isinstance(lat, (int, float)) and not isinstance(lat, bool) and isinstance(lng, (int, float)) and not isinstance(lng, bool):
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
    on_update: Any,
    add_cost: Callable[[Any], None],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    """Resolve an anchor string → wrapper point, or (None, status_err, meta).

    ``meta`` carries only non-coordinate origin labels (origin_kind,
    location_origin, target_label) safe for details/text.
    """
    s = str(raw or "").strip()
    meta: dict[str, Any] = {}
    if s.lower() in _ME_WORDS:
        res = await broker.resolve_location(signal=signal, on_update=on_update)
        if isinstance(res, dict) and "lat" in res and "lng" in res:
            if res.get("use_network_area") or res.get("location_origin") == "approximate_network":
                meta.update({"origin_kind": "network_approx", "location_origin": "approximate_network"})
                return {"kind": "network_area"}, None, meta
            meta.update({"origin_kind": "device_gps", "location_origin": "device_gps", "target_label": res.get("target_label")})
            return {"lat": float(res["lat"]), "lng": float(res["lng"])}, None, meta
        return None, (res if isinstance(res, dict) else {"status": "location_unavailable"}), meta

    if s.startswith("handle:"):
        hid = s.split(":", 1)[1].strip()
        fix = broker.resolve_handle(hid)
        if not isinstance(fix, dict) or "lat" not in fix:
            return None, {
                "status": "location_unavailable",
                "reason": "handle_expired",
                "message": "That location handle expired or was already cleared. Use near='me' to capture a fresh fix, or name an address.",
            }, meta
        meta.update({"origin_kind": "device_gps", "location_origin": "device_gps"})
        return {"lat": float(fix["lat"]), "lng": float(fix["lng"])}, None, meta

    if s.startswith("place:"):
        pid = s.split(":", 1)[1].strip()
        if not PLACE_ID_RE.match(pid):
            return None, {"status": "invalid_input", "message": "Invalid place: handle format."}, meta
        if for_route:
            meta.update({"origin_kind": "place", "location_origin": "explicit"})
            return {"place_id": pid}, None, meta
        payload = await client.post("details", {"place_id": pid, "detail": "address"}, signal=signal)
        add_cost(payload)
        place = payload.get("place") if isinstance(payload.get("place"), dict) else None
        if place is None and isinstance(payload.get("results"), list) and payload["results"]:
            place = payload["results"][0]
        ll = _extract_latlng(place)
        if ll is None:
            return None, {"status": "not_found", "message": "Could not resolve the place_id center for that search."}, meta
        meta.update({"origin_kind": "place", "location_origin": "explicit"})
        return ll, None, meta

    m = _LATLNG_RE.match(s)
    if m:
        lat, lng = float(m.group(1)), float(m.group(2))
        if -90 <= lat <= 90 and -180 <= lng <= 180:
            meta.update({"origin_kind": "explicit", "location_origin": "explicit"})
            return {"lat": lat, "lng": lng}, None, meta
        return None, {"status": "invalid_input", "message": "Coordinates out of range (lat -90..90, lng -180..180)."}, meta

    if for_route:
        meta.update({"origin_kind": "explicit", "location_origin": "explicit"})
        return {"address": s[:300]}, None, meta

    # Forward geocode address/landmark for nearby/search center.
    payload = await client.post("geocode", {"kind": "address", "address": s[:256]}, signal=signal)
    add_cost(payload)
    results = payload.get("results") if isinstance(payload.get("results"), list) else []
    if not results:
        return None, {
            "status": "not_found",
            "message": f"Could not find a map location matching {s[:80]!r}. Try a fuller street address, city or landmark name.",
        }, meta
    ll = _extract_latlng(results[0])
    if ll is None:
        return None, {"status": "not_found", "message": f"Could not resolve coordinates for {s[:80]!r}."}, meta
    meta.update({"origin_kind": "explicit", "location_origin": "explicit"})
    return ll, None, meta


def _local_prevalidate(p: PlacesParams, tool_call_id: str) -> ToolResult | None:
    if p.action in ("nearby", "search") and p.detail not in ("basic", "rich"):
        return _invalid(
            tool_call_id,
            f"detail={p.detail!r} is not supported on {p.action}: pass detail='basic' ($0.032) or 'rich' ($0.035).",
        )
    if p.open_now and p.action != "search":
        return _invalid(
            tool_call_id,
            "open_now is only supported on action='search' (never 'nearby'). Use action='search' with query and open_now=true.",
        )
    for t in p.types:
        if t not in TABLE_A_TYPES:
            return _invalid(
                tool_call_id,
                f"Unknown Google Table A place type {t!r}. Use standard snake_case Table A types (e.g. 'restaurant', 'cafe', 'coffee_shop').",
            )
    if p.action == "route":
        modes = p.modes or ["DRIVE"]
        if p.via and "TRANSIT" in modes:
            return _invalid(
                tool_call_id,
                "modes containing TRANSIT cannot be combined with via intermediate stops. Remove TRANSIT from modes or remove via and call route without stops.",
            )
        if p.traffic and any(m != "DRIVE" for m in modes if m in ("WALK", "BICYCLE")):
            # Wrapper only rejects traffic on non-DRIVE modes when mode != DRIVE is sole?
            # Safer local rule: if traffic=True require at least one DRIVE and tell wrapper
            # per-mode; if ALL modes non-DRIVE reject locally.
            if not any(m == "DRIVE" for m in modes):
                return _invalid(
                    tool_call_id,
                    "traffic=true applies only to DRIVE routes. Remove traffic or include DRIVE in modes.",
                )
    return None


def _wrapper_detail(p: PlacesParams) -> str:
    if p.action in ("nearby", "search"):
        return p.detail if p.detail in ("basic", "rich") else "basic"
    # details: 'basic' or omitted maps to 'pro' ($0.017 with name).
    return "pro" if p.detail == "basic" else p.detail


def _client_route(p: PlacesParams) -> str:
    return {"nearby": "nearby", "search": "search", "details": "details", "route": "eta", "locate": "geocode"}[p.action]


async def _maybe_attach_map(
    client: MapsClient,
    results: list[dict[str, Any]],
    add_cost: Callable[[Any], None],
    signal: Any,
) -> dict[str, Any] | None:
    markers: list[dict[str, float]] = []
    for row in results:
        ll = _extract_latlng(row)
        if ll is not None:
            markers.append({"lat": ll["lat"], "lng": ll["lng"]})
        if len(markers) >= 8:
            break
    if not markers:
        return None
    try:
        png, cost, _headers = await client.post_staticmap({"size": "card", "markers": markers}, signal=signal)
        add_cost(cost)
    except Exception as exc:  # noqa: BLE001 — map PNG failure must not lose place results
        logger.debug("places staticmap skipped: %s", type(exc).__name__)
        return None
    try:
        from local_operator.session.attachments import AttachmentStore

        ref = AttachmentStore().put(base64.b64encode(png).decode("ascii"), "image/png")
        if ref is None or not getattr(ref, "digest", None):
            return None
        return {
            "digest": ref.digest,
            "attachment_id": ref.digest,
            "aspect_w": 960,
            "aspect_h": 520,
            "mime_type": "image/png",
        }
    except Exception as exc:  # noqa: BLE001
        logger.debug("places staticmap store skipped: %s", type(exc).__name__)
        return None


async def _run_action(
    *,
    tool_call_id: str,
    args: dict[str, Any],
    signal: Any,
    on_update: Any,
    cd: Path,
    get_client: Callable[[], MapsClient],
    get_broker: Callable[[], Any],
    add_cost: Callable[[Any], None],
) -> ToolResult:
    try:
        p = PlacesParams.model_validate(args if isinstance(args, dict) else {})
    except ValidationError as exc:
        msgs = "; ".join(str(e.get("msg") or "") for e in exc.errors()[:3]) or "invalid arguments"
        return _invalid(tool_call_id, f"Invalid places arguments: {msgs[:300]}")

    pre = _local_prevalidate(p, tool_call_id)
    if pre is not None:
        return pre

    client = get_client()
    broker = get_broker()
    if not isinstance(client, MapsClient) and not hasattr(client, "post"):
        return _invalid(tool_call_id, "places client is unavailable")

    action = p.action
    origin_kind: str | None = None
    location_origin: str | None = None
    origin_label: str | None = None

    def base_extra(extra: dict[str, Any] | None = None) -> dict[str, Any]:
        from local_operator.places.cost import extract_cost_usd  # noqa: F401

        out: dict[str, Any] = {
            "origin_kind": origin_kind,
            "location_origin": location_origin,
            "origin_label": origin_label,
        }
        if spent_cost() > 0:
            out["cost_usd"] = round(spent_cost(), 6)
        if extra:
            out.update(extra)
        return out

    # Track cumulative billed wrapper cost via closure list read-back:
    # ``add_cost`` increments broker/tool spend; mirror it here by reading from
    # a local mutable reference captured from ``add_cost``'s closure when present.
    def spent_cost() -> float:
        try:
            cells = getattr(add_cost, "__closure__", None) or ()
            for cell in cells:
                val = cell.cell_contents
                if isinstance(val, list) and len(val) == 1 and isinstance(val[0], (int, float)):
                    return float(val[0])
        except Exception:  # noqa: BLE001
            pass
        return 0.0

    try:
        if action == "locate":
            if p.query and p.query.strip():
                payload = await client.post("geocode", {"kind": "address", "address": p.query.strip()[:256]}, signal=signal)
                add_cost(payload)
                rows = payload.get("results") if isinstance(payload.get("results"), list) else []
                origin_kind = "explicit"
                location_origin = "explicit"
            else:
                near_s = (p.near or "me").strip()
                if near_s.lower() in _ME_WORDS:
                    fix = await broker.resolve_location(signal=signal, on_update=on_update)
                    if not (isinstance(fix, dict) and "lat" in fix):
                        return _status_result(tool_call_id, action, fix if isinstance(fix, dict) else {})
                    if fix.get("use_network_area") or fix.get("location_origin") == "approximate_network":
                        return _ok_results_result(
                            tool_call_id,
                            action,
                            [],
                            details_extra={
                                "state": "ready",
                                "status": "ok",
                                "origin_kind": "network_approx",
                                "location_origin": "approximate_network",
                                "accuracy_note": NETWORK_APPROX_NOTE,
                                "message": "Approximate network-area location is available (city-level estimate, may differ from where you are).",
                            },
                        )
                    rev_body: dict[str, Any] = {
                        "kind": "reverse",
                        "lat": float(fix["lat"]),
                        "lng": float(fix["lng"]),
                        "types": ["locality", "neighborhood", "sublocality", "street_address", "route"][:5],
                    }
                    payload = await client.post("geocode", rev_body, signal=signal)
                    add_cost(payload)
                    rows = payload.get("results") if isinstance(payload.get("results"), list) else []
                    origin_kind = "device_gps"
                    location_origin = "device_gps"
                    origin_label = fix.get("target_label") or "your current location"
                else:
                    resolved, err, meta = await _resolve_anchor(near_s, client=client, broker=broker, signal=signal, add_cost=add_cost, for_route=False)
                    origin_kind = meta.get("origin_kind")
                    location_origin = meta.get("location_origin")
                    if err is not None:
                        if err.get("status") == "invalid_input":
                            return _invalid(tool_call_id, err.get("message") or "invalid anchor")
                        return _status_result(tool_call_id, action, err)
                    if resolved and "kind" in resolved:
                        return _ok_results_result(
                            tool_call_id, action, [],
                            details_extra={"state": "ready", "origin_kind": "network_approx", "location_origin": "approximate_network", "accuracy_note": NETWORK_APPROX_NOTE},
                        )
                    if resolved:
                        payload = await client.post("geocode", {"kind": "reverse", "lat": resolved["lat"], "lng": resolved["lng"]}, signal=signal)
                        add_cost(payload)
                        rows = payload.get("results") if isinstance(payload.get("results"), list) else []
            # Never include raw location coords from reverse geocode in model text.
            safe_rows: list[dict[str, Any]] = []
            for r in rows[:5]:
                if isinstance(r, dict):
                    item = dict(r)
                    item.pop("location", None)
                    item.pop("lat", None)
                    item.pop("lng", None)
                    item.setdefault("place_id", r.get("place_id") or "")
                    safe_rows.append(item)
            return _ok_results_result(tool_call_id, action, safe_rows, details_extra=base_extra({"state": "ready" if safe_rows else "empty"}))

        if action == "details":
            det_wire = _wrapper_detail(p)
            pids = [pid.strip() for pid in (p.place_ids or []) if pid and pid.strip()]
            if not pids:
                return _invalid(tool_call_id, "details requires place_ids (1-10).")
            for pid in pids:
                if not PLACE_ID_RE.match(pid):
                    return _invalid(tool_call_id, f"Invalid place_id format {pid[:40]!r}.")
            if len(pids) == 1:
                payloads = [await client.post("details", {"place_id": pids[0], "detail": det_wire}, signal=signal)]
                add_cost(payloads[0])
            else:
                payloads = await asyncio.gather(
                    *(client.post("details", {"place_id": pid, "detail": det_wire}, signal=signal) for pid in pids[:10])
                )
                for pl in payloads:
                    add_cost(pl)
            raw_results: list[dict[str, Any]] = []
            warnings: list[str] = []
            data_providers: list[dict[str, str]] = []
            for pl in payloads:
                pl_obj = pl.get("place") if isinstance(pl.get("place"), dict) else None
                row = pl_obj or (pl.get("results")[0] if isinstance(pl.get("results"), list) and pl.get("results") else None)
                if isinstance(row, dict):
                    if row.get("place_id") is None and row.get("id"):
                        row = dict(row, place_id=row.get("id"))
                    raw_results.append(row)
                for w in pl.get("warnings") or []:
                    if isinstance(w, str) and w not in warnings:
                        warnings.append(w)
            origin_kind = "explicit"
            location_origin = "explicit"
            map_image = None
            if p.include_map and raw_results:
                map_image = await _maybe_attach_map(client, raw_results, add_cost, signal)
            extra = base_extra({"warnings": warnings, "state": "ready" if raw_results else "empty"})
            if map_image:
                extra["map_image"] = map_image
            if data_providers:
                extra["data_providers"] = data_providers
            return _ok_results_result(tool_call_id, action, raw_results, details_extra={**extra, "cost_usd": round(spent_cost(), 6)}, omit_name=(p.detail == "address"))

        if action == "nearby":
            near_raw = (p.near or "me").strip()
            resolved, err, meta = await _resolve_anchor(near_raw, client=client, broker=broker, signal=signal, add_cost=add_cost, for_route=False)
            origin_kind = meta.get("origin_kind")
            location_origin = meta.get("location_origin")
            origin_label = "your current location" if origin_kind == "device_gps" else None
            if err is not None:
                if err.get("status") == "invalid_input":
                    return _invalid(tool_call_id, err.get("message") or "invalid near")
                return _status_result(tool_call_id, action, err)
            body: dict[str, Any] = {
                "near": resolved,
                "radius_m": p.radius_m,
                "detail": _wrapper_detail(p),
                "limit": p.limit,
                "rank": p.rank_preference,
            }
            if resolved and resolved.get("kind") == "network_area":
                body["network_consent"] = "network_approx"
                body["radius_m"] = max(p.radius_m, 25000)
                origin_kind = "network_approx"
                location_origin = "approximate_network"
            if p.types:
                body["included_types"] = list(p.types)[:10]
            if p.include_travel_times:
                body["include_travel_times"] = True
                body["limit"] = min(p.limit, 5)
                body["travel_mode"] = (p.modes[0] if p.modes else "DRIVE")
                if p.traffic and body["travel_mode"] == "DRIVE":
                    body["traffic"] = True
            payload = await client.post("nearby", body, signal=signal)
            add_cost(payload)
            results = payload.get("results") if isinstance(payload.get("results"), list) else []
            wo = payload.get("location_origin")
            if wo == "approximate_network":
                origin_kind = "network_approx"
                location_origin = "approximate_network"
            extra = base_extra({
                "warnings": payload.get("warnings") or [],
                "state": "ready" if results else "empty",
            })
            if p.include_map and results:
                map_image = await _maybe_attach_map(client, results, add_cost, signal)
                if map_image:
                    extra["map_image"] = map_image
            return _ok_results_result(tool_call_id, action, results, details_extra={**extra, "cost_usd": round(spent_cost(), 6)})

        if action == "search":
            body = {
                "text_query": (p.query or "").strip(),
                "detail": _wrapper_detail(p),
                "limit": p.limit,
            }
            if p.near and p.near.strip():
                resolved, err, meta = await _resolve_anchor(p.near.strip(), client=client, broker=broker, signal=signal, add_cost=add_cost, for_route=False)
                origin_kind = meta.get("origin_kind")
                location_origin = meta.get("location_origin")
                if err is not None:
                    if err.get("status") == "invalid_input":
                        return _invalid(tool_call_id, err.get("message") or "invalid near")
                    return _status_result(tool_call_id, action, err)
                if resolved and resolved.get("kind") == "network_area":
                    # Wrapper /search near only accepts {lat,lng}; do not leak coords.
                    # Fall back to text-only search with no near bias when network_area.
                    pass
                elif resolved:
                    body["near"] = {"lat": resolved["lat"], "lng": resolved["lng"]}
                    body["radius_m"] = p.radius_m
            else:
                origin_kind = "explicit"
                location_origin = "explicit"
            if p.open_now:
                body["open_now"] = True
            if p.types:
                body["included_type"] = p.types[0]
            if p.rank_preference == "DISTANCE":
                body["rank"] = "DISTANCE"
            payload = await client.post("search", body, signal=signal)
            add_cost(payload)
            results = payload.get("results") if isinstance(payload.get("results"), list) else []
            extra = base_extra({
                "warnings": payload.get("warnings") or [],
                "state": "ready" if results else "empty",
            })
            if p.include_map and results:
                map_image = await _maybe_attach_map(client, results, add_cost, signal)
                if map_image:
                    extra["map_image"] = map_image
            return _ok_results_result(tool_call_id, action, results, details_extra={**extra, "cost_usd": round(spent_cost(), 6)})

        # action == "route"
        origin_raw = (p.origin or "me").strip()
        dest_raw = (p.destination or "").strip()
        if not dest_raw:
            return _invalid(tool_call_id, "route requires destination.")
        o_wp, err, meta = await _resolve_anchor(origin_raw, client=client, broker=broker, signal=signal, add_cost=add_cost, for_route=True)
        if err is not None:
            if err.get("status") == "invalid_input":
                return _invalid(tool_call_id, err.get("message") or "invalid origin")
            return _status_result(tool_call_id, action, err)
        if o_wp and o_wp.get("kind") == "network_area":
            # Route needs a concrete point: if network_area consented, resolve coarse fix coords?
            # Use broker network fallback coords not available -> ask for neighborhood.
            return _status_result(tool_call_id, action, {
                "status": "network_area_unavailable",
                "message": "A route start point needs a street address, neighborhood, or GPS fix. Name your starting area or try near me GPS.",
            })
        origin_kind = meta.get("origin_kind")
        location_origin = meta.get("location_origin")
        d_wp, err_d, _ = await _resolve_anchor(dest_raw, client=client, broker=broker, signal=signal, add_cost=add_cost, for_route=True)
        if err_d is not None:
            if err_d.get("status") == "invalid_input":
                return _invalid(tool_call_id, err_d.get("message") or "invalid destination")
            return _status_result(tool_call_id, action, err_d)
        if d_wp and d_wp.get("kind") == "network_area":
            return _invalid(tool_call_id, "destination cannot be 'me' network area; name a destination place or address.")
        via_wps: list[dict[str, Any]] = []
        for v in (p.via or [])[:10]:
            v_wp, v_err, _ = await _resolve_anchor(v, client=client, broker=broker, signal=signal, add_cost=add_cost, for_route=True)
            if v_err is not None:
                return _invalid(tool_call_id, f"Could not resolve via stop {v[:60]!r}: {v_err.get('message')}")
            if v_wp and "kind" not in v_wp:
                via_wps.append(v_wp)
        modes = list(dict.fromkeys(p.modes or ["DRIVE"]))[:4]
        body = {
            "origin": o_wp,
            "destination": d_wp,
            "modes": modes,
            "traffic": bool(p.traffic),
        }
        if via_wps:
            body["intermediate_waypoints"] = via_wps
        payload = await client.post("eta", body, signal=signal)
        add_cost(payload)
        routes = payload.get("routes") if isinstance(payload.get("routes"), list) else []
        details = build_places_details(
            action="route",
            state="ready" if routes else "empty",
            results=[],
            routes=routes,
            modes_failed=payload.get("modes_failed") or [],
            matrix=payload.get("matrix"),
            warnings=payload.get("warnings") or [],
            origin_kind=origin_kind,
            location_origin=location_origin,
            cost_usd=round(spent_cost(), 6),
        )
        payload_model = build_model_payload(action="route", status="ok", details=details)
        payload_model["routes"] = details["routes"]
        if not routes:
            payload_model["message"] = "No route was returned for those waypoints and modes."
            details["message"] = payload_model["message"]
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="places",
            content=[TextContent(text=format_model_json(payload_model))],
            details=details,
            is_error=False,
        )

    except MapsCreditError as exc:
        msg = "Google Maps needs a funded Radient balance. Top up your Radient Pass balance in the console, or search by a named area once credits are available."
        details = build_places_details(action=action, state="error", status="insufficient_credit", message=msg)
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="places",
            content=[TextContent(text=format_model_json({"status": "insufficient_credit", "message": msg, "retryable": True, "tts_safe": False}))],
            details=details,
            is_error=False,
        )
    except MapsRateLimitError as exc:
        ra = int(min(3600, max(1, round(exc.retry_after_s or 30))))
        msg = f"Google Maps rate limit reached; retry after ~{ra}s."
        details = build_places_details(action=action, state="error", status="rate_limited", message=msg)
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="places",
            content=[TextContent(text=format_model_json({"status": "rate_limited", "retry_after_s": ra, "message": msg, "instruction": "Tell the user Maps is rate-limited briefly and offer to retry after a pause or search a specific area later.", "tts_safe": False}))],
            details=details,
            is_error=False,
        )
    except MapsNetworkAreaUncertainError:
        msg = "Approximate network area is too uncertain right now. Tell me a neighborhood, cross-street or city to search around."
        details = build_places_details(action=action, state="error", status="network_area_unavailable", message=msg, origin_kind="network_approx", location_origin="approximate_network")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="places",
            content=[TextContent(text=format_model_json({"status": "network_area_unavailable", "message": msg, "retryable": False, "tts_safe": False}))],
            details=details,
            is_error=False,
        )
    except MapsClientError as exc:
        status_code = str(getattr(exc, "code", "maps_error") or "maps_error")
        msg = str(exc)[:240] or "Google Maps request failed."
        details = build_places_details(action=action, state="error", status=status_code, message=msg)
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="places",
            content=[TextContent(text=format_model_json({"status": "error", "code": status_code, "message": msg, "tts_safe": False}))],
            details=details,
            is_error=False,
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
