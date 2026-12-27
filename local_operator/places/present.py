"""Exact ``ToolResult.details`` builder (``places_card`` v1) and model text.

Model-facing text is compact JSON with NO raw user GPS coordinates, ``tts_safe``
always false, Google Maps attribution literal, and WALK warnings verbatim.
``details`` is for UI cards and also excludes user origin GPS coordinates.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

ATTRIBUTION_BRAND = "Google Maps"
VOICE_HINT = (
    "Show visually with Google Maps attribution. Do not read place details or travel times aloud."
)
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
    return (
        f"https://www.google.com/maps/dir/?api=1&destination_place_id={safe_id}&dir_action=navigate"
    )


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


_COORD_PAIR_RE = re.compile(r"^\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*$")
_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_MARKER_LABEL_RE = re.compile(r"^[A-Z0-9]$")


def _coord_pair_near_any(value: str, private_points: list[tuple[float, float]]) -> bool:
    if not _COORD_PAIR_RE.match(value):
        return False
    try:
        la_s, ln_s = value.split(",", 1)
        la, ln = float(la_s), float(ln_s)
    except (ValueError, TypeError):
        return False
    for plat, plng in private_points:
        if abs(la - plat) <= 0.002 and abs(ln - plng) <= 0.002:
            return True
    return False


def redact_maps_directions_url(url: Any, private_points: Any = None) -> str | None:
    """Strip numeric ``origin=`` and coordinate ``waypoints`` from Maps links.

    Omitting ``origin`` makes Google Maps open directions from the viewer's own
    current location. Private points also strip matching numeric ``destination``
    coordinates (when ``destination='me'``). Explicit place names and
    ``place_id`` values are preserved. Returns ``None`` for non-allowlisted URLs.
    """
    if not is_allowed_maps_url(url):
        return None
    raw_url = str(url).strip()
    priv: list[tuple[float, float]] = []
    for pt in private_points or []:
        try:
            plat, plng = pt
            priv.append((float(plat), float(plng)))
        except (TypeError, ValueError):
            continue
    try:
        sp = urlsplit(raw_url)
    except ValueError:
        return None
    if sp.scheme.lower() != "https":
        return None
    out_pairs: list[tuple[str, str]] = []
    for k, v in parse_qsl(sp.query, keep_blank_values=True):
        kl = k.lower()
        if kl == "origin":
            # Always omit numeric coordinate origin so viewer's location is used.
            continue
        if kl == "destination" and _coord_pair_near_any(v, priv):
            continue
        if kl in ("waypoints", "waypoint"):
            segs = [
                seg.strip()
                for seg in v.split("|")
                if seg.strip()
                and not _COORD_PAIR_RE.match(seg.strip())
                and not _coord_pair_near_any(seg.strip(), priv)
            ]
            if not segs:
                continue
            out_pairs.append((k, "|".join(segs)))
            continue
        out_pairs.append((k, v))
    cleaned = urlunsplit(("https", sp.netloc, sp.path, urlencode(out_pairs), ""))
    return cleaned if is_allowed_maps_url(cleaned) else None


def _short_address(raw: Any, explicit_short: Any) -> str | None:
    if isinstance(explicit_short, str) and explicit_short.strip():
        return explicit_short.strip()
    if not isinstance(raw, str) or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) >= 2:
        return ", ".join(parts[:2])
    return raw.strip()[:100]


def build_place_item(
    raw: Any,
    *,
    network_approx: bool = False,
    omit_name: bool = False,
    include_contact: bool = False,
    private_points: Any = None,
) -> dict[str, Any] | None:
    """Clean one wrapper place row into the UI card item allowlist (no lat/lng).

    ``MapsPlaceResult.address`` is the full formatted address — map it to both
    ``address`` and ``formatted_address`` (plus ``short_address``). Never emits
    ``lat``, ``lng`` or ``location``. ``phone``/``website`` are only included
    when ``include_contact`` (action == 'details' pro/rich) so nearby/search
    model text stays compact. ``maps_directions_url`` never carries private GPS.
    """
    if not isinstance(raw, dict):
        return None
    pid = raw.get("place_id") or raw.get("id")
    if not isinstance(pid, str) or not pid.strip():
        return None
    pid = pid.strip()
    item: dict[str, Any] = {"id": pid, "place_id": pid}

    addr = raw.get("address") or raw.get("formatted_address") or raw.get("formattedAddress")
    if isinstance(addr, str) and addr.strip():
        item["address"] = addr.strip()
        item["formatted_address"] = addr.strip()
    short = _short_address(addr, raw.get("short_address") or raw.get("shortFormattedAddress"))
    if short:
        item["short_address"] = short

    name_val = raw.get("name")
    if isinstance(name_val, dict):
        name_val = name_val.get("text")
    if isinstance(name_val, str) and name_val.strip() and not omit_name:
        nv = name_val.strip()
        if not nv.lower().startswith(("http://", "https://")):
            item["name"] = nv
    if "name" not in item and not omit_name:
        fallback_title = short or (
            item.get("address") if isinstance(item.get("address"), str) else None
        )
        if fallback_title:
            item["name"] = str(fallback_title)[:120]

    ptype = raw.get("primary_type") or raw.get("primaryType")
    if isinstance(ptype, str) and ptype.strip():
        item["primary_type"] = ptype.strip()
    types = raw.get("types")
    if isinstance(types, list):
        cleaned_types = [t for t in types if isinstance(t, str) and t.strip()][:5]
        if cleaned_types:
            item["types"] = cleaned_types

    maps_uri = clean_maps_url(
        raw.get("maps_uri") or raw.get("googleMapsUri") or raw.get("google_maps_uri"), None
    )
    if maps_uri is None and pid:
        maps_uri = f"https://www.google.com/maps/search/?api=1&query_place_id={safe_id_str(pid)}"
    if maps_uri:
        item["maps_uri"] = maps_uri
    dir_raw = clean_maps_url(raw.get("maps_directions_url"), None) or directions_url_for_place(pid)
    dir_url = redact_maps_directions_url(dir_raw, private_points) if dir_raw else None
    if dir_url:
        item["maps_directions_url"] = dir_url

    rating = raw.get("rating")
    if isinstance(rating, (int, float)) and not isinstance(rating, bool):
        item["rating"] = rating
    rc = raw.get("review_count")
    if rc is None:
        rc = raw.get("user_rating_count")
    if isinstance(rc, int) and not isinstance(rc, bool):
        item["review_count"] = rc
    price = raw.get("price_level")
    if isinstance(price, str) and price.strip() and price != "PRICE_LEVEL_UNSPECIFIED":
        item["price_level"] = price.strip()
    open_now = raw.get("open_now")
    if isinstance(open_now, bool):
        item["open_now"] = open_now

    if include_contact:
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
    if (
        not network_approx
        and isinstance(dist, (int, float))
        and not isinstance(dist, bool)
        and dist >= 0
    ):
        item["distance_meters"] = int(round(dist))
        item["straight_line_distance_meters"] = int(round(dist))
        label = raw.get("distance_label")
        if isinstance(label, str) and label.strip():
            item["distance_label"] = label.strip()
        else:
            label = format_distance_label(dist)
            if label:
                item["distance_label"] = label

    travel = raw.get("travel")
    if isinstance(travel, dict):
        clean_travel: dict[str, Any] = {}
        for tk in (
            "mode",
            "duration_seconds",
            "duration_human",
            "distance_meters",
            "condition",
            "duration_seconds_static",
        ):
            if tk in travel and travel[tk] is not None:
                clean_travel[tk] = travel[tk]
        if clean_travel:
            item["travel"] = clean_travel
    if raw.get("travel_unavailable"):
        item["travel_unavailable"] = True
    return item


def safe_id_str(pid: str) -> str:
    return "".join(ch for ch in pid if ch.isalnum() or ch in "_:-")[:128]


def build_route_item(raw: Any, *, private_points: Any = None) -> dict[str, Any] | None:
    """Clean one ``MapsEtaRoute`` into UI route fields without private coords."""
    if not isinstance(raw, dict):
        return None
    item: dict[str, Any] = {}
    mode = raw.get("mode")
    if isinstance(mode, str) and mode:
        item["mode"] = mode
    for key in (
        "distance_meters",
        "distance_km",
        "distance_mi",
        "duration_seconds",
        "duration_seconds_static",
    ):
        val = raw.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            item[key] = val
    dh = raw.get("duration_human")
    if isinstance(dh, str) and dh.strip():
        item["duration_human"] = dh.strip()
    if isinstance(raw.get("traffic"), bool):
        item["traffic"] = raw["traffic"]
    if isinstance(raw.get("condition"), str) and raw["condition"].strip():
        item["condition"] = raw["condition"].strip()
    u = raw.get("maps_directions_url")
    safe_u = redact_maps_directions_url(u, private_points) if isinstance(u, str) and u else None
    if safe_u and is_allowed_maps_url(safe_u):
        item["maps_directions_url"] = safe_u
    return item if item else None


def map_data_providers(raw_list: Any) -> list[dict[str, str]]:
    """Normalize upstream ``data_providers`` into ``[{provider, uri?}]`` deduped.

    Upstream sends ``{"name": ..., "uri": ...}``; cross-repo contract pins
    ``{"provider": ..., "uri": ...}``. UI reads ``entry.name ?? entry.provider``
    so ``provider`` satisfies both while staying minimal. Never drops a provider
    that lacks a URI (mandatory attribution).
    """
    if not isinstance(raw_list, list):
        return []
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        provider_name = entry.get("provider") or entry.get("name")
        uri = entry.get("uri") or entry.get("websiteUri") or entry.get("uri_string")
        if isinstance(provider_name, str) and provider_name.strip():
            pn = provider_name.strip()[:120]
            safe_uri = _safe_https_url(uri)
            key = (pn, safe_uri or "")
            if key in seen:
                continue
            seen.add(key)
            row: dict[str, str] = {"provider": pn}
            if safe_uri:
                row["uri"] = safe_uri
            out.append(row)
    return out[:10]


def build_places_details(
    *,
    action: str = "nearby",
    card_kind: str | None = None,
    state: str = "ok",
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
    cost_basis: str = "billed",
    map_image: dict[str, Any] | None = None,
    data_providers: Iterable[dict[str, str]] | None = None,
    place_ids: Iterable[str] | None = None,
    elapsed_s: float | None = None,
    accuracy_note: str | None = None,
    omit_name: bool = False,
    private_points: Any = None,
    error_code: str | None = None,
) -> dict[str, Any]:
    """Build the pinned ``places_card`` v1 ``details`` dict.

    Cross-repo contract state/status pairing:
      - success: ``state="ok"``, ``status="ok"``;
      - inline-expired still-awaiting: ``state="pending"``, ``status="location_pending"``;
      - non-error refusal/unavailable: ``state="declined"``, status in refusal set;
      - hard tool/provider error: ``state="error"``, ``is_error=True``.
    Never includes user GPS coordinates (including in ``map_image.center`` or
    ``route`` URLs when private). ``Google Maps`` never passed through ``t()``.
    """
    net_approx = (
        origin_kind == "network_approx"
        or location_origin == "approximate_network"
        or location_origin == "network_approx"
        or accuracy_note is not None
    )
    eff_origin_kind = origin_kind
    if location_origin in ("approximate_network", "network_approx") and origin_kind in (
        None,
        "device_gps",
    ):
        eff_origin_kind = "network_approx"

    is_details = action == "details"
    built_results: list[dict[str, Any]] = []
    for raw in list(results or []):
        row = build_place_item(
            raw,
            network_approx=net_approx,
            omit_name=omit_name,
            include_contact=is_details,
            private_points=private_points,
        )
        if row is not None:
            built_results.append(row)

    built_routes: list[dict[str, Any]] = []
    has_walk = False
    for raw in list(routes or []):
        r = build_route_item(raw, private_points=private_points)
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
            clean_warnings.append(w.strip()[:300])
    if (
        has_walk
        and WALK_WARNING not in clean_warnings
        and not any("Walking routes are in beta" in w for w in clean_warnings)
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
    if request_id and state in ("pending",) or (request_id and status == "location_pending"):
        details["request_id"] = request_id
    if handle:
        details["handle"] = str(handle)
    if net_approx:
        details["accuracy_note"] = accuracy_note or NETWORK_APPROX_NOTE
    elif accuracy_note:
        details["accuracy_note"] = accuracy_note
    mf_list = [m for m in list(modes_failed or []) if isinstance(m, (dict, str))]
    if mf_list:
        details["modes_failed"] = mf_list[:10]
    if matrix is not None and isinstance(matrix, (dict, list)):
        details["matrix"] = matrix
    if clean_warnings:
        details["warnings"] = clean_warnings[:10]
    dp_clean = map_data_providers(list(data_providers or []))
    if dp_clean:
        details["data_providers"] = dp_clean
    if map_image and isinstance(map_image, dict):
        mi: dict[str, Any] = {}
        for mk in (
            "digest",
            "attachment_id",
            "aspect_w",
            "aspect_h",
            "size",
            "maptype",
            "mime_type",
        ):
            if map_image.get(mk) is not None:
                mi[mk] = map_image[mk]
        mi.setdefault("aspect_w", 480)
        mi.setdefault("aspect_h", 260)
        mi.setdefault("size", "card")
        raw_center = map_image.get("center")
        clean_c: dict[str, float] | None = None
        if isinstance(raw_center, dict):
            clat, clng = raw_center.get("lat"), raw_center.get("lng")
            if (
                isinstance(clat, (int, float))
                and not isinstance(clat, bool)
                and isinstance(clng, (int, float))
                and not isinstance(clng, bool)
                and -90.0 <= clat <= 90.0
                and -180.0 <= clng <= 180.0
                and not _coord_pair_near_any(f"{clat},{clng}", list(private_points or []))
            ):
                clean_c = {"lat": float(clat), "lng": float(clng)}
        raw_markers = map_image.get("markers")
        clean_m: list[dict[str, Any]] = []
        if isinstance(raw_markers, list):
            for mk in raw_markers:
                if len(clean_m) >= 8:
                    break
                if not isinstance(mk, dict):
                    continue
                mla, mln = mk.get("lat"), mk.get("lng")
                if not (
                    isinstance(mla, (int, float))
                    and not isinstance(mla, bool)
                    and isinstance(mln, (int, float))
                    and not isinstance(mln, bool)
                    and -90.0 <= mla <= 90.0
                    and -180.0 <= mln <= 180.0
                ):
                    continue
                row_m: dict[str, Any] = {"lat": float(mla), "lng": float(mln)}
                mc_col = mk.get("color")
                if isinstance(mc_col, str) and (
                    mc_col
                    in (
                        "red",
                        "blue",
                        "green",
                        "purple",
                        "orange",
                        "yellow",
                        "black",
                        "white",
                        "brown",
                        "gray",
                    )
                    or _HEX_COLOR_RE.match(mc_col)
                ):
                    row_m["color"] = mc_col
                mc_lab = mk.get("label")
                if isinstance(mc_lab, str) and _MARKER_LABEL_RE.match(mc_lab):
                    row_m["label"] = mc_lab
                clean_m.append(row_m)
        if clean_m:
            mi["markers"] = clean_m
        # `center` ONLY when also paired with a valid integer `zoom` (Go rule).
        if clean_c is not None:
            zw = map_image.get("zoom")
            zw_int = int(zw) if isinstance(zw, (int, float)) and not isinstance(zw, bool) else 14
            if 1 <= zw_int <= 20:
                mi["center"] = clean_c
                mi["zoom"] = zw_int
        if clean_c is not None or clean_m:
            details["map_image"] = mi
    # Cost only when upstream reported a real positive cost (never fake $0 billed).
    if (
        cost_usd is not None
        and float(cost_usd) > 0
        and state not in ("error", "declined")
        and status
        not in (
            "location_declined",
            "location_pending",
            "rate_limited",
            "error",
        )
    ):
        details["cost"] = {
            "amount_usd": round(float(cost_usd), 6),
            "basis": str(cost_basis or "billed")[:32],
            "currency": "USD",
        }
        details["cost_usd"] = round(float(cost_usd), 6)
    if elapsed_s is not None:
        details["elapsed_s"] = round(float(elapsed_s), 3)
    if error_code:
        details["error_code"] = str(error_code)[:64]
    return details


def model_place_row(
    raw: dict[str, Any], *, network_approx: bool = False, include_contact: bool = False
) -> dict[str, Any]:
    """Compact model-visible place row: no raw lat/lng/location, no prose bloat."""
    item = build_place_item(raw, network_approx=network_approx, include_contact=include_contact)
    if item is None:
        return {}
    out: dict[str, Any] = {}
    keys = (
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
    )
    for key in keys:
        if key in item:
            out[key] = item[key]
    if include_contact:
        for ck in ("phone", "website"):
            if ck in item:
                out[ck] = item[ck]
    if "short_address" not in out and "address" in item:
        out["short_address"] = item["address"]
    return out


_MODE_LABELS = {
    "DRIVE": "Drive",
    "WALK": "Walk",
    "BICYCLE": "Bicycle",
    "TRANSIT": "Transit",
}


def summarize_routes(routes: list[dict[str, Any]]) -> str:
    """One compact ETA line per mode for model text (no ``count: 0`` confusion)."""
    parts: list[str] = []
    for r in routes:
        if not isinstance(r, dict):
            continue
        lbl = _MODE_LABELS.get(str(r.get("mode") or ""), str(r.get("mode") or "Route").title())
        dur = r.get("duration_human")
        if not isinstance(dur, str) or not dur:
            ds = r.get("duration_seconds")
            dur = f"{max(1, round(float(ds) / 60.0))} min" if isinstance(ds, (int, float)) else ""
        seg = f"{lbl}: {dur}".rstrip(": ")
        dist_km = r.get("distance_km")
        dm = r.get("distance_meters")
        dist_txt = ""
        if isinstance(dist_km, (int, float)) and not isinstance(dist_km, bool):
            dist_txt = f"{float(dist_km):.1f} km"
        elif isinstance(dm, (int, float)) and not isinstance(dm, bool):
            dist_txt = (
                f"{float(dm) / 1000.0:.1f} km"
                if float(dm) >= 1000
                else f"{int(round(float(dm)))} m"
            )
        extras: list[str] = []
        if dist_txt:
            extras.append(dist_txt)
        if r.get("traffic") is True:
            extras.append("live traffic")
            st = r.get("duration_seconds_static")
            dcur = r.get("duration_seconds")
            if isinstance(st, (int, float)) and isinstance(dcur, (int, float)) and st > 0:
                if abs(dcur - st) / st >= 0.15 and abs(dcur - st) >= 60:
                    extras.append(f"~{round(st / 60.0)} min without traffic")
        if extras:
            seg += " (" + ", ".join(extras) + ")"
        parts.append(seg)
    return "; ".join(parts[:4])


def build_model_payload(
    *,
    action: str,
    status: str = "ok",
    details: dict[str, Any],
    instruction: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact model-facing JSON content (no lat/lng/location, state kept)."""
    net_approx = details.get("origin_kind") == "network_approx"
    is_details = action == "details" or details.get("action") == "details"
    results = [
        model_place_row(r, network_approx=net_approx, include_contact=is_details)
        for r in details.get("results", [])
    ]
    results = [r for r in results if r]
    raw_routes = details.get("routes")
    routes: list[dict[str, Any]] = (
        [r for r in raw_routes if isinstance(r, dict)] if isinstance(raw_routes, list) else []
    )
    is_route = action == "route"
    payload: dict[str, Any] = {
        "action": action,
        "state": details.get("state") or "ok",
        "status": status,
        "count": len(routes) if is_route else len(results),
        "results": results,
        "tts_safe": False,
        "voice_hint": VOICE_HINT,
        "attribution": ATTRIBUTION_BRAND,
    }
    if is_route:
        summary = summarize_routes(routes)
        if summary:
            payload["summary"] = summary
    if routes:
        payload["routes"] = routes
    for key in (
        "location_origin",
        "origin_kind",
        "origin_label",
        "target_label",
        "accuracy_note",
        "cost_usd",
        "request_id",
        "handle",
        "modes_failed",
        "matrix",
        "warnings",
        "data_providers",
    ):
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
    cost_val: float | None = None
    if cost_usd is not None:
        try:
            cost_val = round(float(cost_usd), 6)
        except (TypeError, ValueError):
            cost_val = None
    out: dict[str, Any] = {
        "kind": "places_card",
        "version": 1,
        "state": "stub",
        "status": "stubbed",
        "action": src.get("action") if isinstance(src.get("action"), str) else "",
        "card_kind": src.get("card_kind") if isinstance(src.get("card_kind"), str) else "places",
        "card_stub": True,
        "place_ids": ids,
        "count": len(ids),
        "attribution": ATTRIBUTION_BRAND,
        "tts_safe": False,
    }
    # Emit cost_usd ONLY when the earlier turn carried a real cost value; when
    # omitted, UI's `finiteNumber(undefined)` yields null so PlacesCard paints
    # NO `Cost $0` line (verified on UI origin/main places-card-model.ts:871–887).
    if cost_val is not None:
        out["cost_usd"] = cost_val
    return out


def places_stub_model_text(stub_details: dict[str, Any]) -> str:
    ids = [p for p in stub_details.get("place_ids", []) if isinstance(p, str)]
    ids_json = json.dumps(ids)
    return (
        "Google Maps results compacted (Google Maps caching terms: place IDs and cost kept; "
        "names, addresses, ratings and coordinates are not retained in stored history). "
        f"place_ids={ids_json} count={len(ids)}. "
        f'Call places with action="details" and place_ids={ids_json} to fetch fresh details.'
    )
