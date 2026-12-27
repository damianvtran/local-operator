"""Strict ``PlacesParams`` schema matching deliverables/lop-places-tool-schema.json.

Zero nested objects in the JSON schema so tool_docs' depth-2 cap never truncates
an example. All geographic handles/origins are flat strings resolved by the
broker (``me``, ``place:<id>``, ``handle:<id>``, ``lat,lng`` or a named place).
Cross-field combinations (open_now on nearby, TRANSIT+via, detail tiers per
action, Table A types) are validated locally in ``tool.py`` before any API call
so the model receives a repair hint instead of a bare schema rejection.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TRAVEL_MODES = ("DRIVE", "WALK", "BICYCLE", "TRANSIT")
DETAIL_VALUES = ("basic", "rich", "address", "pro")


class PlacesParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["nearby", "search", "details", "route", "locate"] = Field(
        description=(
            "nearby=places around a point; search=text query; "
            "details=refresh by place_ids; route=distance/travel "
            "time between points; locate=resolve current position "
            "('me') to area/address or geocode query address to "
            "place_id(s)."
        )
    )
    query: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        description=(
            "Search text for action='search' (e.g. 'ramen', "
            "'pharmacy') or address to geocode for action='locate'."
        ),
    )
    near: str | None = Field(
        default=None,
        min_length=1,
        max_length=300,
        description=(
            "Search center for nearby/search/locate(reverse): 'me' "
            "(current device location), 'lat,lng', "
            "'place:<place_id>', or address/landmark. Required for "
            "nearby; 'me' for reverse-locate of user."
        ),
    )
    origin: str | None = Field(
        default=None,
        min_length=1,
        max_length=300,
        description=(
            "Start point for action='route' (same forms as near: "
            "'me', 'lat,lng', 'place:<place_id>', or address). "
            "Defaults to 'me' (current location) when omitted."
        ),
    )
    destination: str | None = Field(
        default=None,
        min_length=1,
        max_length=300,
        description="End point for action='route' (same forms as near). Required for route.",
    )
    via: list[str] | None = Field(
        default=None,
        max_length=10,
        description=(
            "Optional intermediate stops for action='route' (wire "
            "key intermediate_waypoints) on DRIVE/WALK/BICYCLE only "
            "(max 10; not supported with modes containing TRANSIT — "
            "rejected locally before any wrapper call)."
        ),
    )
    place_ids: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=10,
        description=(
            "Place IDs for action='details' (1-10). Use to refresh "
            "compacted stubs or fetch fresh hours/ratings/address."
        ),
    )
    detail: Literal["basic", "rich", "address", "pro"] = Field(
        default="basic",
        description=(
            "Preset by action (other combinations rejected locally "
            "with no API call). nearby/search: only 'basic' "
            "($0.032: name, address, type, maps_uri) or 'rich' "
            "($0.035 adds rating, review_count, price_level, "
            "open_now). details: 'pro' ($0.017 with name — used "
            "when detail is omitted or 'basic'), 'rich' ($0.020 "
            "adds rating, review_count, price_level, open_now, "
            "phone, website), or 'address' ($0.005 address only — "
            "NO business name)."
        ),
    )
    modes: list[Literal["DRIVE", "WALK", "BICYCLE", "TRANSIT"]] | None = Field(
        default=None,
        max_length=4,
        description=(
            "Travel modes for route (default ['DRIVE']). Pass "
            "multiple modes only to compare travel options. First "
            "mode used for nearby travel times."
        ),
    )
    radius_m: int = Field(
        default=1500,
        ge=50,
        le=50000,
        description=(
            "Search radius in meters for nearby (default 1500). "
            "Widen once to 5000-10000 only if initial results are "
            "empty."
        ),
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=10,
        description=(
            "Maximum places to return (1-10, default 5). Avoid "
            "paging — page 2 bills full SKU again."
        ),
    )
    types: list[str] = Field(
        default_factory=list,
        max_length=10,
        description=(
            "Place type filters (max 10, Google Table A e.g. "
            "['restaurant'], ['cafe','coffee_shop']; for "
            "action='locate' reverse only, max 5 from "
            "street_address, premise, route, locality, postal_code, "
            "neighborhood). nearby uses included_types; search uses "
            "first entry as included_type; locate uses types only "
            "for reverse kind=location."
        ),
    )
    open_now: bool = Field(
        default=False,
        description=(
            "Only open-now places on action='search' (server-side "
            "Google openNow filter on basic $0.032 — SKU-neutral). "
            "Not supported on 'nearby': pass 'open_now' with "
            "'search' (rejected locally with repair hint if set on "
            "'nearby', never locally filtered after ranking)."
        ),
    )
    rank_preference: Literal["POPULARITY", "DISTANCE"] = Field(
        default="POPULARITY",
        description=(
            "Nearby ranking: DISTANCE when user asks "
            "closest/nearest; POPULARITY otherwise. Present in "
            "returned order unless user asked to sort."
        ),
    )
    traffic: bool = Field(
        default=False,
        description="Live traffic ETAs for DRIVE routes ($0.010 vs $0.005 per route); DRIVE only.",
    )
    include_travel_times: bool = Field(
        default=False,
        description="For nearby: add travel times from origin (forces limit<=5 to bound cost).",
    )
    include_map: bool = Field(
        default=False,
        description=(
            "Attach Google Static Maps PNG card ($0.002) to UI "
            "details (never LLM text). Never plot Google "
            "coordinates on a non-Google map."
        ),
    )
