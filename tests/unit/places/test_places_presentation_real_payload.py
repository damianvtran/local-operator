"""Regression tests driving `places_card_rows` from REAL `present` builders.

Pins D17 (`network_approx` emitted by `tool.py` / `build_places_details`), D18
(`PRICE_LEVEL_*` enums and nested `travel` dict from `build_place_item`), and
fresh non-stub staticmap/route cards with `map_image` and `results=[]` never
collapsing to a lone "Refresh map" row.
"""

from __future__ import annotations

from typing import Any

import pytest

from local_operator.places.present import build_place_item, build_places_details
from local_operator.tui.places_presentation import places_card_rows


def _item_lines(details: dict[str, Any]) -> list[str]:
    return [text for kind, text in places_card_rows(details) if kind == "item"]


@pytest.mark.parametrize(
    ("enum_value", "expected"),
    [
        ("PRICE_LEVEL_FREE", "$0"),
        ("PRICE_LEVEL_INEXPENSIVE", "$"),
        ("PRICE_LEVEL_MODERATE", "$$"),
        ("PRICE_LEVEL_EXPENSIVE", "$$$"),
        ("PRICE_LEVEL_VERY_EXPENSIVE", "$$$$"),
    ],
)
def test_price_level_enums_from_build_place_item_render_symbols(
    enum_value: str, expected: str
) -> None:
    row = build_place_item(
        {
            "id": "p-price",
            "name": "Café Kitsuné",
            "price_level": enum_value,
        }
    )
    assert row is not None
    assert row["price_level"] == enum_value
    details = build_places_details(action="nearby", results=[row])
    items = _item_lines(details)
    assert len(items) == 1
    assert expected in items[0]
    assert "PRICE_LEVEL_" not in items[0]


def test_unspecified_price_level_is_omitted_by_builder_and_never_rendered() -> None:
    row = build_place_item(
        {
            "id": "p-unspec",
            "name": "No Price Cafe",
            "price_level": "PRICE_LEVEL_UNSPECIFIED",
        }
    )
    assert row is not None
    assert "price_level" not in row
    details = build_places_details(action="nearby", results=[row])
    joined = "\n".join(text for _, text in places_card_rows(details))
    assert "PRICE_LEVEL" not in joined


def test_network_approx_from_build_places_details_shows_note_and_suppresses_distance() -> None:
    details = build_places_details(
        action="nearby",
        location_origin="network_approx",
        origin_kind="network_approx",
        results=[
            {
                "id": "p-net",
                "name": "Network Cafe",
                "price_level": "PRICE_LEVEL_MODERATE",
                "straight_line_distance_meters": 450,
            }
        ],
    )
    assert details["location_origin"] == "network_approx"
    assert details["origin_kind"] == "network_approx"
    assert "distance_meters" not in details["results"][0]
    rows = places_card_rows(details)
    rendered = "\n".join(text for _, text in rows)
    assert "Estimated from network location" in rendered
    item_lines = _item_lines(details)
    assert len(item_lines) == 1
    assert "$$" in item_lines[0]
    assert "straight-line" not in item_lines[0]
    assert "450" not in item_lines[0]


@pytest.mark.parametrize(
    "origin_fields",
    [
        {"location_origin": "network_approx"},
        {"location_origin": "approximate_network"},
        {"origin_kind": "network_approx"},
        {"origin_kind": "approximate_network"},
    ],
)
def test_network_approx_origin_variants_all_trigger_caveat(
    origin_fields: dict[str, str],
) -> None:
    details = build_places_details(action="nearby", results=[])
    details.update(origin_fields)
    rows = places_card_rows(details)
    rendered = "\n".join(text for _, text in rows)
    assert "Estimated from network location" in rendered


def test_travel_duration_human_from_build_place_item_renders_without_straight_line() -> None:
    row = build_place_item(
        {
            "id": "p-travel",
            "name": "Travel Bistro",
            "price_level": "PRICE_LEVEL_MODERATE",
            "straight_line_distance_meters": 1200,
            "travel": {
                "mode": "DRIVE",
                "duration_seconds": 300,
                "duration_human": "5 min",
                "distance_meters": 2300,
            },
        }
    )
    assert row is not None
    assert isinstance(row.get("travel"), dict)
    details = build_places_details(action="nearby", results=[row])
    items = _item_lines(details)
    assert len(items) == 1
    assert "5 min" in items[0]
    assert "$$" in items[0]
    assert "2.3 km" in items[0]
    assert "straight-line" not in items[0]
    assert "1.2 km" not in items[0]


def test_travel_duration_seconds_without_human_formats_minutes() -> None:
    row = build_place_item(
        {
            "id": "p-travel-sec",
            "name": "Seconds Cafe",
            "travel": {"mode": "WALK", "duration_seconds": 480, "distance_meters": 600},
        }
    )
    assert row is not None
    details = build_places_details(action="nearby", results=[row])
    items = _item_lines(details)
    assert len(items) == 1
    assert "8 min" in items[0]
    assert "straight-line" not in items[0]


def test_straight_line_distance_still_labelled_when_no_travel() -> None:
    row = build_place_item(
        {
            "id": "p-straight",
            "name": "Straight Cafe",
            "straight_line_distance_meters": 850,
        }
    )
    assert row is not None
    details = build_places_details(action="nearby", results=[row])
    items = _item_lines(details)
    assert len(items) == 1
    assert "850 m (straight-line)" in items[0]


def test_fresh_staticmap_and_route_cards_do_not_collapse_to_refresh_map() -> None:
    refresh_label = "Refresh map"
    for action, card_kind in (("nearby", "staticmap"), ("route", "route")):
        details = build_places_details(
            action=action,
            card_kind=card_kind,
            results=[],
            routes=[{"mode": "DRIVE", "duration_human": "12 min"}] if action == "route" else [],
            map_image={
                "digest": "b" * 64,
                "attachment_id": "b" * 64,
                "center": {"lat": 45.5, "lng": -73.6},
                "zoom": 13,
            },
            message="Route summary body" if action == "route" else "Static map body",
        )
        assert details["results"] == []
        assert details.get("map_image")
        rows = places_card_rows(details)
        rendered = "\n".join(text for _, text in rows)
        assert refresh_label not in rendered
        # Empty localized rows make ToolCard fall back to `result_text` summary
        # rather than overwriting it with a non-empty one-line refresh label.
        assert rows == []

    # Also on a fresh card WITH items: refresh_map is never appended.
    fresh_with_item = build_places_details(
        action="nearby",
        results=[{"id": "p1", "name": "Shop"}],
        map_image={"digest": "c" * 64, "markers": [{"lat": 45.5, "lng": -73.6}]},
    )
    assert all(refresh_label not in text for _, text in places_card_rows(fresh_with_item))

    # Stub rows still keep the refresh hint and refresh labels.
    stub_rows = places_card_rows(
        {"kind": "places_card", "card_stub": True, "state": "stub", "status": "stubbed"}
    )
    stub_text = "\n".join(text for _, text in stub_rows)
    assert "Refresh details" in stub_text
    assert refresh_label in stub_text
