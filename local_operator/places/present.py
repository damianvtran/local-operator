"""Exact ``ToolResult.details`` builder (``places_card`` v1) and model text.

Model-facing text is compact JSON with NO raw user GPS coordinates, ``tts_safe``
always false, Google Maps attribution literal, and WALK warnings verbatim.
``details`` is for UI cards and also excludes user origin GPS coordinates.
"""

from __future__ import annotations

import json
from typing import Any, Iterable
from urllib.parse import urlsplit

ATTRIBUTION_BRAND = "Google Maps"
VOICE_HINT = "Show visually with Google Maps attribution. Do not read place details or travel times aloud."
WALK_WARNING = "Walking routes are in beta and may miss clear sidewalks or pedestrian paths."
NETWORK_APPROX_NOTE = (
    "Estimated from network location and may not reflect where you are. "
    "Tell me a neighborhood or city for exact results."
)

#: Google Maps link hosts allowed in ``maps_uri`` / ``maps_directions_url``
#: (never arbitrary URLs from upstream prose). ``maps.app.goo.gl`` short links
#: and ``www.google.com/maps`` + ``maps.google.com`` / ``www.google.com/maps/search``
#: are the documented Google Maps URL shapes.
_ALLOWED_GOOGLE_HOSTS = frozenset(
    {
        "google.com",
        "www.google.com",
        "maps.google.com",
        "www.google.com.",
        "maps.app.goo.gl",
        "goo.gl",
        "www.google.co.uk",
        "www.google.ca",
    }
)


def is_allowed_maps_url(url: Any) -> bool:
    """Allowlist check for Google Maps URLs (https + Google host + /maps or cid path)."""
    if not isinstance(url, str) or not url.strip() or len(url) > 2048:
        return False
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return False
    if parts.scheme != "https" or parts.username or parts.password:
        return False
    host = (parts.hostname or "").lower()
    if host not in _ALLOWED_GOOGLE_HOSTS:
        return False
    # Google Maps URLs: /maps/..., /?cid=..., short-link paths on maps.app.goo.gl,
    # or goo.gl/maps/...
    if host in ("maps.app.goo.gl", "goo.gl"):
        return True
    if parts.path.startswith("/maps") or "cid=" in (parts.query or ""):
        return True
    return False


def _safe_https_url(url: Any) -> str | None:
    if not isinstance(url, str) or not url.strip() or len(url) > 2048:
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme != "https" or parts.username or parts.password or not parts.hostname:
        return None
    return url.strip()


def clean_maps_url(url: Any, fallback_place_id: str | None = None) -> str | None:
    if is_allowed_maps_url(url):
        return str(url).strip()
    # Rebuild keyless canonical Maps URL from place_id when upstream URL was odd.
    if fallback_place_id and isinstance(fallback_place_id, str):
        safe_id = "".join(ch for ch in fallback_place_id if ch.isalnum() or ch in "_:-")[:128]
        if safe_id:
            return (
                f"https://www.google.com/maps/dir/?api=1&destination_place_id={safe_id}"
                "&dir_action=navigate"
            )
    return None


def directions_url_for_place(place_id: str | None) -> str | None:
    if not place_id or not isinstance(place_id, str):
        return None
    safe_id = "".join(ch for ch in place_id if ch.isalnum() or ch in "_:-")[:128]
    if not safe_id:
        return None
    return f"https://www.google.com/maps/dir/?api=1&destination_place_id={safe_id}&dir_action=navigate"


def format_distance_label(meters: Any) -> str | None:
    try:
        m = float(meters)
    except (TypeError, ValueError):
        return None
    if m < 0 or m != m:
        return None
    if m < 1000:
        return f"{int(round(m))} m straight-line"
    km = m / 1000.0
    return f"{km:.2f} km straight-line"


def _short_address(raw: Any, explicit_short: Any) -> str | None:
    if isinstance(explicit_short, str) and explicit_short.strip():
        return explicit_short.strip()
    if not isinstance(raw, str) or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) >= 2:
        return ", ".join(parts[:2])
    return raw.strip()[:100]


def build_place_item(raw: Any, *, network_approx: bool = False, omit_name: bool = False) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    pid = raw.get("place_id") or raw.get("id")
    if not isinstance(pid, str) or not pid.strip():
        return None
    pid = pid.strip()
    item: dict[str, Any] = {"id": pid, "place_id": pid}

    name = raw.get("name")
    if isinstance(name, dict):
        name = name.get("text")
    if isinstance(name, str) and name.strip() and not omit_name:
        item["name"] = name.strip()

    addr = raw.get("formatted_address") or raw.get("formattedAddress")
    if isinstance(addr, str) and addr.strip():
        item["address"] = addr.strip()
        item["formatted_address"] = addr.strip()
    short = _short_address(addr, raw.get("short_address") or raw.get("shortFormattedAddress"))
    if short:
        item["short_address"] = short

    ptype = raw.get("primary_type") or raw.get("primaryType")
    if isinstance(ptype, str) and ptype.strip():
        item["primary_type"] = ptype.strip()
    types = raw.get("types")
    if isinstance(types, list):
        cleaned_types = [t for t in types if isinstance(t, str) and t.strip()][:5]
        if cleaned_types:
            item["types"] = cleaned_types

    maps_uri = clean_maps_url(raw.get("maps_uri") or raw.get("googleMapsUri"), None)
    if maps_uri is None and pid:
        maps_uri = f"https://www.google.com/maps/search/?api=1&query=Google&query_place_id={pid}"
        # Pure keyless link using documented query_place_id form (no PII).
        maps_uri = f"https://www.google.com/maps/search/?api=1&query_place_id={safe_id_str(pid)}"
    if maps_uri:
        item["maps_uri"] = maps_uri
    dir_url = clean_maps_url(raw.get("maps_directions_url"), None) or directions_url_for_place(pid)
    if dir_url:
        item["maps_directions_url"] = dir_url

    rating = raw.get("rating")
    if isinstance(rating, (int, float)) and not isinstance(rating, bool):
        item["rating"] = rating
    rc = raw.get("review_count")
    if isinstance(rc, int) and not isinstance(rc, bool):
        item["review_count"] = rc
    price = raw.get("price_level")
    if isinstance(price, str) and price.strip() and price != "PRICE_LEVEL_UNSPECIFIED":
        item["price_level"] = price.strip()
    open_now = raw.get("open_now")
    if isinstance(open_now, bool):
        item["open_now"] = open_now
    phone = raw.get("phone")
    if isinstance(phone, str) and phone.strip():
        item["phone"] = phone.strip()
    website = _safe_https_url(raw.get("website"))
    if website:
        item["website"] = website

    # Distances are never shown for approximate-network origin (P3 pin).
    dist = raw.get("straight_line_distance_meters")
    if dist is None:
        dist = raw.get("distance_meters")
    if not network_approx and isinstance(dist, (int, float)) and not isinstance(dist, bool) and dist >= 0:
        item["distance_meters"] = int(round(dist))
        item["straight_line_distance_meters"] = int(round(dist))
        label = format_distance_label(dist)
        if label:
            item["distance_label"] = label

    travel = raw.get("travel")
    if isinstance(travel, dict):
        clean_travel: dict[str, Any] = {}
        for k in ("mode", "duration_seconds", "duration_human", "distance_meters", "condition"):
            if k in travel and travel[k] is not None:
                clean_travel[k] = travel[k]
        if clean_travel:
            item["travel"] = clean_travel
    if raw.get("travel_unavailable"):
        item["travel_unavailable"] = True
    return item


def safe_id_str(pid: str) -> str:
    return "".join(ch for ch in pid if ch.isalnum() or ch in "_:-")[:128]


def build_route_item(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    item: dict[str, Any] = {}
    mode = raw.get("mode")
    if isinstance(mode, str) and mode:
        item["mode"] = mode
    for key in ("distance_meters", "distance_km", "distance_mi", "duration_seconds"):
        val = raw.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            item[key] = val
    dh = raw.get("duration_human")
    if isinstance(dh, str) and dh.strip():
        item["duration_human"] = dh.strip()
    static_d = raw.get("duration_seconds_static")
    if isinstance(static_d, (int, float)) and not isinstance(static_d, bool):
        item["duration_seconds_static"] = static_d
    u = raw.get("maps_directions_url")
    if is_allowed_maps_url(u):
        item["maps_directions_url"] = str(u).strip()
    return item if item else None


def map_data_providers(raw_list: Any) -> list[dict[str, str]]:
    if not isinstance(raw_list, list):
        return []
    out: list[dict[str, str]] = []
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name") or entry.get("provider")
        uri = entry.get("uri") or entry.get("websiteUri")
        if isinstance(name, str) and name.strip():
            row: dict[str, str] = {"name": name.strip()}
            safe_uri = _safe_https_url(uri)
            if safe_uri:
                row["uri"] = safe_uri
            out.append(row)
    return out[:10]


def build_places_details(
    *,
    action: str = "nearby",
    card_kind: str | None = None,
    state: str = "ready",
    status: str = "ok",
    message: str | None = None,
    results: Iterable[dict[str, Any]] | None = None,
    routes: Iterable[dict[str, Any]] | None = None,
    modes_failed: Iterable[Any] | None = None,
    matrix: Any = None,
    warnings: Iterable[str] | None = None,
    origin_kind: str | None = None,
    location_origin: str | None = None,
    origin_label: str | None = None,
    target_label: str | None = None,
    request_id: str | None = None,
    handle: str | None = None,
    cost_usd: float | None = None,
    map_image: dict[str, Any] | None = None,
    data_providers: Iterable[dict[str, str]] | None = None,
    place_ids: Iterable[str] | None = None,
    elapsed_s: float | None = None,
    accuracy_note: str | None = None,
    omit_name: bool = False,
) -> dict[str, Any]:
    """Build the pinned ``places_card`` v1 ``details`` dict (P3 §8 + P2 §3 superset).

    Never includes user GPS coordinates, never passes ``Google Maps`` through
    ``t()``, always sets ``tts_safe=False`` and ``voice_hint``.
    """
    net_approx = (
        origin_kind == "network_approx"
        or location_origin == "approximate_network"
        or accuracy_note is not None
    )
    eff_origin_kind = origin_kind
    if location_origin == "approximate_network" and origin_kind in (None, "device_gps"):
        eff_origin_kind = "network_approx"

    built_results: list[dict[str, Any]] = []
    for raw in list(results or []):
        row = build_place_item(raw, network_approx=net_approx, omit_name=omit_name)
        if row is not None:
            built_results.append(row)

    built_routes: list[dict[str, Any]] = []
    has_walk = False
    for raw in list(routes or []):
        r = build_route_item(raw)
        if r is not None:
            built_routes.append(r)
            if r.get("mode") == "WALK":
                has_walk = True
    for mf in list(modes_failed or []):
        if isinstance(mf, dict) and mf.get("mode") == "WALK":
            has_walk = True

    clean_warnings: list[str] = []
    for w in list(warnings or []):
        if isinstance(w, str) and w.strip() and w.strip() not in clean_warnings:
            clean_warnings.append(w.strip())
    # Keep canonical WALK warning if walking routes present and wrapper omitted.
    if has_walk and WALK_WARNING not in clean_warnings and not any(
        "Walking routes are in beta" in w for w in clean_warnings
    ):
        clean_warnings.append(WALK_WARNING)

    ids: list[str] = []
    for pid in list(place_ids or []):
        if isinstance(pid, str) and pid.strip() and pid.strip() not in ids:
            ids.append(pid.strip())
    if not ids:
        for row in built_results:
            pid = row.get("place_id")
            if isinstance(pid, str) and pid not in ids:
                ids.append(pid)
    ids = ids[:10]

    details: dict[str, Any] = {
        "kind": "places_card",
        "version": 1,
        "action": action,
        "card_kind": card_kind or action,
        "state": state,
        "status": status,
        "message": message,
        "origin_kind": eff_origin_kind,
        "origin_label": origin_label,
        "location_origin": location_origin,
        "results": built_results,
        "routes": built_routes,
        "tts_safe": False,
        "voice_hint": VOICE_HINT,
        "attribution": ATTRIBUTION_BRAND,
        "card_stub": False,
        "place_ids": ids,
    }
    if target_label is not None:
        details["target_label"] = target_label
    # request_id is present ONLY when state == "pending" (P3 pin).
    if state == "pending" and request_id:
        details["request_id"] = request_id
    if handle and state == "pending":
        details["handle"] = handle
    if net_approx:
        details["accuracy_note"] = accuracy_note or NETWORK_APPROX_NOTE
    elif accuracy_note:
        details["accuracy_note"] = accuracy_note
    mf_list = [m for m in list(modes_failed or []) if isinstance(m, (dict, str))]
    if mf_list:
        details["modes_failed"] = mf_list
    if matrix is not None and isinstance(matrix, (dict, list)):
        details["matrix"] = matrix
    if clean_warnings:
        details["warnings"] = clean_warnings
    if data_providers:
        details["data_providers"] = [dict(d) for d in data_providers][:10]
    if map_image and isinstance(map_image, dict):
        details["map_image"] = {
            k: map_image[k]
            for k in ("digest", "attachment_id", "aspect_w", "aspect_h", "size")
            if k in map_image and map_image[k] is not None
        }
        details["map_image"].setdefault("aspect_w", 960)
        details["map_image"].setdefault("aspect_h", 520)
    # Omit cost/cost_usd on error or declined/unavailable terminal error cards (P3 pin).
    if cost_usd is not None and state not in ("error",) and status not in (
        "location_declined",
        "location_pending",
        "rate_limited",
        "error",
    ):
        details["cost"] = {"amount_usd": round(float(cost_usd), 6), "basis": "billed", "currency": "USD"}
        details["cost_usd"] = round(float(cost_usd), 6)
    if elapsed_s is not None:
        details["elapsed_s"] = round(float(elapsed_s), 3)
    return details


def model_place_row(raw: dict[str, Any], *, network_approx: bool = False) -> dict[str, Any]:
    """Compact model-visible place row: no raw lat/lng, no long prose."""
    item = build_place_item(raw, network_approx=network_approx)
    if item is None:
        return {}
    out: dict[str, Any] = {}
    for key in (
        "place_id",
        "name",
        "short_address",
        "address",
        "primary_type",
        "rating",
        "review_count",
        "price_level",
        "open_now",
        "maps_uri",
        "maps_directions_url",
        "distance_label",
        "travel",
        "travel_unavailable",
    ):
        if key in item:
            out[key] = item[key]
    return out


def build_model_payload(
    *,
    action: str,
    status: str = "ok",
    details: dict[str, Any],
    instruction: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    net_approx = details.get("origin_kind") == "network_approx"
    results = [model_place_row(r, network_approx=net_approx) for r in details.get("results", [])]
    results = [r for r in results if r]
    payload: dict[str, Any] = {
        "action": action,
        "status": status,
        "count": len(results),
        "results": results,
        "tts_safe": False,
        "voice_hint": VOICE_HINT,
        "attribution": ATTRIBUTION_BRAND,
    }
    if details.get("routes"):
        payload["routes"] = details["routes"]
    for key in ("location_origin", "origin_kind", "accuracy_note", "cost_usd", "request_id", "handle",
                "modes_failed", "matrix", "warnings"):
        if details.get(key) is not None:
            payload[key] = details[key]
    if details.get("message"):
        payload["message"] = details["message"]
    if instruction:
        payload["instruction"] = instruction
    if extra:
        payload.update(extra)
    return payload


def format_model_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_places_stub_details(details: Any, content: Any = None) -> dict[str, Any]:
    """Session-free stub of a persisted ``places`` ``details`` dict.

    Keeps ``place_ids`` and ``card_stub: True`` plus historical ``cost_usd`` and
    ``count``; strips names, addresses, ratings, directions, maps and coordinates.
    """
    src = details if isinstance(details, dict) else {}
    raw_ids = src.get("place_ids")
    ids: list[str] = []
    if isinstance(raw_ids, list):
        for pid in raw_ids:
            if isinstance(pid, str) and pid.strip() and pid.strip() not in ids:
                ids.append(pid.strip())
    if not ids and isinstance(src.get("results"), list):
        for row in src["results"]:
            if isinstance(row, dict):
                pid = row.get("place_id") or row.get("id")
                if isinstance(pid, str) and pid.strip() and pid.strip() not in ids:
                    ids.append(pid.strip())
    ids = ids[:10]
    cost_usd = src.get("cost_usd")
    if cost_usd is None and isinstance(src.get("cost"), dict):
        cost_usd = src["cost"].get("amount_usd")
    try:
        cost_val = round(float(cost_usd), 6) if cost_usd is not None else 0.0
    except (TypeError, ValueError):
        cost_val = 0.0
    return {
        "kind": "places_card",
        "version": 1,
        "state": "stub",
        "status": "stubbed",
        "action": src.get("action") if isinstance(src.get("action"), str) else "",
        "card_kind": src.get("card_kind") if isinstance(src.get("card_kind"), str) else "places",
        "card_stub": True,
        "place_ids": ids,
        "count": len(ids),
        "cost_usd": cost_val,
        "attribution": ATTRIBUTION_BRAND,
        "tts_safe": False,
    }


def places_stub_model_text(stub_details: dict[str, Any]) -> str:
    ids = [p for p in stub_details.get("place_ids", []) if isinstance(p, str)]
    ids_json = json.dumps(ids)
    return (
        "Google Maps results compacted (Google Maps caching terms: place IDs and cost kept; "
        "names, addresses, ratings and coordinates are not retained in stored history). "
        f"place_ids={ids_json} count={len(ids)}. "
        f"Call places with action=\"details\" and place_ids={ids_json} to fetch fresh details."
    )
