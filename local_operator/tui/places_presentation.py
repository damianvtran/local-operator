"""Localized TUI presentation for `places` cards and location consent progress.

Model-facing payloads (`ToolResult.content`, `details.message`, `instruction` and
approval-authority labels) are NEVER changed here. Every user-visible sentence in
this module resolves through `i18n.keys.places` (`places.*`) in the process's
active locale on every call, so live `/language` changes repaint cleanly.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rich.style import Style
from rich.text import Text

from local_operator.i18n.keys import places as _pl
from local_operator.i18n.text import tr
from local_operator.places.present import clean_maps_url
from local_operator.tui import theme as _theme

_t = tr("places")

_PLACES_STATUSES = frozenset(
    {
        "ok",
        "empty",
        "stub",
        "stubbed",
        "location_pending",
        "location_declined",
        "location_unavailable",
        "location_expired",
        "insufficient_credit",
        "funded_credits_required",
        "maps_daily_budget_exceeded",
        "os_permission_denied",
        "permission_denied",
        "network_area_unavailable",
        "network_area_first_party_only",
        "rate_limited",
        "device_capability_unavailable",
        "unsupported_capability",
        "invalid_input",
        "upstream_error",
    }
)

_STATUS_KEYS = {
    "location_pending": "status_location_pending",
    "location_declined": "status_location_declined",
    "location_unavailable": "status_location_unavailable",
    "location_expired": "status_location_unavailable",
    "insufficient_credit": "status_insufficient_credit",
    "funded_credits_required": "status_insufficient_credit",
    "maps_daily_budget_exceeded": "status_insufficient_credit",
    "os_permission_denied": "status_os_permission_denied",
    "permission_denied": "status_os_permission_denied",
    "network_area_unavailable": "status_network_area_unavailable",
    "network_area_first_party_only": "status_network_area_unavailable",
    "rate_limited": "status_rate_limited",
    "device_capability_unavailable": "status_device_capability_unavailable",
    "unsupported_capability": "status_device_capability_unavailable",
}

_STATUS_BUILDERS = {
    "status_location_pending": lambda: _t(_pl.status_location_pending()),
    "status_location_declined": lambda: _t(_pl.status_location_declined()),
    "status_location_unavailable": lambda: _t(_pl.status_location_unavailable()),
    "status_insufficient_credit": lambda: _t(_pl.status_insufficient_credit()),
    "status_os_permission_denied": lambda: _t(_pl.status_os_permission_denied()),
    "status_network_area_unavailable": lambda: _t(_pl.status_network_area_unavailable()),
    "status_rate_limited": lambda: _t(_pl.status_rate_limited()),
    "status_device_capability_unavailable": (
        lambda: _t(_pl.status_device_capability_unavailable())
    ),
}


def is_places_details(details: Any, tool_name: str = "places") -> bool:
    """Whether ``details`` belongs to a `places` card/status TUI surface."""
    if tool_name.lower() != "places" or not isinstance(details, Mapping):
        return False
    if details.get("kind") == "places_card" or details.get("card_stub") is True:
        return True
    st = str(details.get("status") or "")
    return st in _PLACES_STATUSES


def places_status_message(status: Any) -> str | None:
    """Localized user sentence for a `details.status` token, or ``None`` if unmapped."""
    st = str(status or "").strip()
    builder = _STATUS_BUILDERS.get(_STATUS_KEYS.get(st, ""))
    return builder() if builder is not None else None


def _is_capture_phase(phase: str) -> bool:
    p = phase.strip().lower()
    # `location_pending` names an approval wait despite containing `locat`.
    if any(tok in p for tok in ("approval", "consent", "permission")) or p in (
        "waiting_consent",
        "location_pending",
        "awaiting_approval",
    ):
        return False
    return any(tok in p for tok in ("captur", "locat", "fix", "gps", "query", "search"))


def places_progress_label(phase: str) -> str:
    """Localized progress line for a location pipeline phase (approval vs capture)."""
    if _is_capture_phase(phase):
        return _t(_pl.consent_waiting_location())
    return _t(_pl.consent_waiting_approval())


def localize_places_progress_line(line: str) -> str:
    """Translate broker `on_update` progress strings/phases for TUI live cards.

    Recognizes both machine phase tokens (`waiting_consent`, `capturing_gps`,
    `awaiting_os_permission`, `querying_places`) and the broker's English progress
    openings (`Waiting for location approval…`, `Locating …`, `Searching …`).
    Non-location lines pass through unchanged.
    """
    raw = (line or "").strip()
    if not raw:
        return line
    low = raw.lower()
    if raw in (
        "waiting_consent",
        "awaiting_os_permission",
        "capturing_gps",
        "querying_places",
    ):
        return places_progress_label(raw)
    if low.startswith("waiting for location approval") or low.startswith("waiting for os location"):
        return _t(_pl.consent_waiting_approval())
    if (
        low.startswith("locating")
        or low.startswith("searching")
        or low.startswith("working on location")
    ):
        return _t(_pl.consent_waiting_location())
    return line


def places_action_hint() -> str:
    """Non-authoritative TUI guidance hint naming Allow / Not now / Cancel actions.

    Purely a hint row for the TUI card; never mutates approval widget options or
    approval authority semantics.
    """
    sep = " · "  # i18n: ignore punctuation separator
    return (
        f"{_t(_pl.consent_allow_button())}{sep}"
        f"{_t(_pl.consent_deny_button())}{sep}"
        f"{_t(_pl.consent_cancel_pending())}"
    )


def places_prompt_banner_lines(phase: str = "location_pending") -> list[Text]:
    """Localized TUI prompt heading, progress line and action hint as Rich Texts."""
    fg = Style(color=_theme.semantic_color("fg"))
    muted = Style(color=_theme.semantic_color("muted"))
    accent = Style(color=_theme.semantic_color("accent"))
    head = Text(_t(_pl.consent_prompt_short()), style=fg, overflow="fold")
    prog = Text(places_progress_label(phase), style=accent, overflow="fold")
    hint = Text(places_action_hint(), style=muted, overflow="fold")
    return [head, prog, hint]


def _fmt_distance(meters: Any) -> str:
    if isinstance(meters, bool) or not isinstance(meters, (int, float)) or meters < 0:
        return ""
    m = float(meters)
    if m >= 1000:
        return f"{m / 1000.0:.1f} km"
    return f"{int(round(m))} m"


_PRICE_ENUM_LABELS = {
    "PRICE_LEVEL_FREE": "$0",
    "PRICE_LEVEL_INEXPENSIVE": "$",
    "PRICE_LEVEL_MODERATE": "$$",
    "PRICE_LEVEL_EXPENSIVE": "$$$",
    "PRICE_LEVEL_VERY_EXPENSIVE": "$$$$",
}


def _price_label(level: Any) -> str:
    if isinstance(level, int) and not isinstance(level, bool) and 1 <= level <= 4:
        return "$" * level
    if isinstance(level, str):
        text = level.strip()
        if text in _PRICE_ENUM_LABELS:
            return _PRICE_ENUM_LABELS[text]
        if text.startswith("$") and len(text) <= 4:
            return text
    return ""


def _is_network_approx_origin(value: Any) -> bool:
    return str(value or "") in ("network_approx", "approximate_network")


def _travel_label(row: Mapping[str, Any]) -> str:
    travel = row.get("travel")
    if not isinstance(travel, Mapping):
        # Legacy callers may pass flat duration fields; still suppress straight-line.
        if row.get("travel_duration") is not None or row.get("duration") is not None:
            return "present"  # i18n: ignore internal sentinel (never rendered)
        return ""
    dur_raw = travel.get("duration_human")
    dur = dur_raw.strip() if isinstance(dur_raw, str) else ""
    if not dur:
        ds = travel.get("duration_seconds")
        if isinstance(ds, (int, float)) and not isinstance(ds, bool) and ds >= 0:
            dur = f"{max(1, round(float(ds) / 60.0))} min"  # i18n: ignore unit suffix
    dist = _fmt_distance(travel.get("distance_meters"))
    sep = " · "  # i18n: ignore punctuation separator
    return sep.join(p for p in (dur, dist) if p) or "present"  # i18n: ignore sentinel


def _first_maps_url(details: Mapping[str, Any]) -> str | None:
    cand = details.get("maps_uri")
    clean = clean_maps_url(cand) if isinstance(cand, str) else None
    if clean:
        return clean
    rows = details.get("results")
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, Mapping) and isinstance(row.get("maps_uri"), str):
                clean = clean_maps_url(row["maps_uri"])
                if clean:
                    return clean
    return None


def places_card_rows(details: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Compact localized `(kind, text)` rows for a `places` `details` mapping.

    `kind` is one of `"status"`, `"item"`, `"hint"`, `"meta"` so `ToolCard` styles
    by role via its theme bindings rather than matching localized text.
    """
    out: list[tuple[str, str]] = []
    status = str(details.get("status") or "")
    is_stub = bool(
        details.get("card_stub") is True
        or details.get("state") == "stub"
        or status in ("stub", "stubbed")
    )
    net_approx = _is_network_approx_origin(
        details.get("location_origin")
    ) or _is_network_approx_origin(details.get("origin_kind"))

    msg = places_status_message(status)
    if msg:
        out.append(("status", msg))
    elif is_stub:
        # Stubbed prior result: prompt refresh rather than a stale status word.
        pass

    if is_stub:
        out.append(("hint", _t(_pl.card_stub_refresh_hint())))
        out.append(("meta", f"{_t(_pl.card_refresh_details())} · {_t(_pl.card_refresh_map())}"))
        url = _first_maps_url(details)
        if url:
            out.append(("meta", f"{_t(_pl.card_show_in_maps())}: {url}"))
        return out

    if status == "location_pending":
        out.append(("hint", _t(_pl.consent_prompt_short())))
        out.append(("status", _t(_pl.consent_waiting_approval())))
        out.append(("meta", places_action_hint()))

    rows = details.get("results")
    count = 0
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            count += 1
            if count > 5:
                break
            parts: list[str] = []
            rating = row.get("rating")
            if isinstance(rating, (int, float)) and not isinstance(rating, bool) and rating > 0:
                parts.append(f"★ {rating:.1f}" if isinstance(rating, float) else f"★ {rating}")
            price = _price_label(row.get("price_level"))
            if price:
                parts.append(price)
            travel_lbl = _travel_label(row)
            if travel_lbl and travel_lbl != "present":  # i18n: ignore sentinel
                parts.append(travel_lbl)
            # Distance labels only when not approximate-network and no travel ETA
            # is shown — straight-line distance is NEVER labelled as travel.
            if not net_approx and not travel_lbl:
                dist_raw = row.get("straight_line_distance_meters")
                if dist_raw is None:
                    dist_raw = row.get("distance_meters")
                dist = _fmt_distance(dist_raw)
                if dist:
                    parts.append(f"{dist} ({_t(_pl.card_straight_line_distance())})")
            sep = " · "  # i18n: ignore punctuation separator
            suffix = sep.join(parts)
            short_addr = str(row.get("short_address") or "").strip()
            head = f"{count}. {name}"
            if short_addr and short_addr != name:
                head = f"{head} — {short_addr}"  # i18n: ignore punctuation dash
            line = head + (f"{sep}{suffix}" if suffix else "")
            out.append(("item", line))

    if net_approx:
        out.append(("meta", _t(_pl.card_approximate_network_note())))

    url = _first_maps_url(details)
    if url:
        out.append(("meta", f"{_t(_pl.card_show_in_maps())}: {url}"))

    # `card_refresh_map` belongs ONLY to stub rows above: appending it to a fresh
    # non-stub card with `results=[]` and `map_image` set makes `places_output`
    # non-empty with just "Refresh map", replacing the card's summary/attribution
    # body in `ToolCard._compose_output`.
    return out
