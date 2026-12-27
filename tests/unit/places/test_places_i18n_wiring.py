"""D15 regression tests: all 20 `places.*` keys wired into localized TUI paths."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
from rich.cells import cell_len
from textual.app import App, ComposeResult

from local_operator.i18n import text as i18n_text
from local_operator.i18n.keys import places as _pl
from local_operator.places.present import build_place_item, build_places_details
from local_operator.tui.places_presentation import (
    is_places_details,
    localize_places_progress_line,
    places_action_hint,
    places_card_rows,
    places_progress_label,
    places_prompt_banner_lines,
    places_status_message,
)
from local_operator.tui.widgets.tool_card import ToolCard

ALL_PLACE_KEY_FUNCS = [
    name
    for name in dir(_pl)
    if name.startswith(("card_", "consent_", "status_")) and callable(getattr(_pl, name))
]


def test_all_twenty_keys_exist_and_are_called_in_local_modules() -> None:
    assert len(ALL_PLACE_KEY_FUNCS) == 20, ALL_PLACE_KEY_FUNCS
    wt = Path(__file__).resolve().parents[3]
    root = wt / "local_operator"
    called: set[str] = set()
    for path in root.rglob("*.py"):
        rel = path.relative_to(wt).as_posix()
        if rel.startswith("local_operator/i18n/keys/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                val = node.func.value
                if isinstance(val, ast.Name) and val.id in ("_pl", "places"):
                    called.add(node.func.attr)
    missing = [n for n in ALL_PLACE_KEY_FUNCS if n not in called]
    assert not missing, f"unwired places.* Msg builders: {missing}"


def _catalogue(locale: str) -> dict[str, str]:
    wt = Path(__file__).resolve().parents[3]
    return json.loads(
        (wt / "local_operator/i18n/catalogues" / locale / "places.json").read_text("utf-8")
    )


def test_status_progress_and_prompt_localization_in_four_locales() -> None:
    en = _catalogue("en")
    fr = _catalogue("fr")
    original = i18n_text.active_locale()
    try:
        i18n_text.set_active_locale("fr")
        assert places_status_message("location_declined") == fr["places.status.location_declined"]
        assert places_status_message("location_declined") != en["places.status.location_declined"]
        assert places_status_message("rate_limited") == fr["places.status.rate_limited"]
        assert (
            places_status_message("insufficient_credit") == fr["places.status.insufficient_credit"]
        )
        assert (
            places_status_message("os_permission_denied")
            == fr["places.status.os_permission_denied"]
        )
        assert (
            places_status_message("permission_denied") == fr["places.status.os_permission_denied"]
        )
        assert (
            places_status_message("network_area_unavailable")
            == fr["places.status.network_area_unavailable"]
        )
        assert (
            places_status_message("network_area_first_party_only")
            == fr["places.status.network_area_unavailable"]
        )
        assert (
            places_status_message("device_capability_unavailable")
            == fr["places.status.device_capability_unavailable"]
        )
        assert (
            places_status_message("location_unavailable")
            == fr["places.status.location_unavailable"]
        )
        assert places_status_message("location_pending") == fr["places.status.location_pending"]
        # Distinct progress phases map to distinct localized strings.
        assert places_progress_label("waiting_consent") == fr["places.consent.waiting_approval"]
        assert places_progress_label("capturing_gps") == fr["places.consent.waiting_location"]
        assert (
            localize_places_progress_line("Waiting for location approval…")
            == fr["places.consent.waiting_approval"]
        )
        assert (
            localize_places_progress_line("Locating your phone…")
            == fr["places.consent.waiting_location"]
        )
        # Prompt banner uses prompt_short, progress, allow/deny/cancel builders.
        banner = places_prompt_banner_lines("location_pending")
        joined = "\n".join(t.plain for t in banner)
        assert fr["places.consent.prompt_short"] in joined
        assert fr["places.consent.allow_button"] in places_action_hint()
        assert fr["places.consent.deny_button"] in places_action_hint()
        assert fr["places.consent.cancel_pending"] in places_action_hint()

        # zh-CN and ar (RTL isolates clean) smoke checks.
        for loc in ("zh-CN", "ar"):
            i18n_text.set_active_locale(loc)
            cat = _catalogue(loc)
            assert places_status_message("rate_limited") == cat["places.status.rate_limited"]
            txt = "\n".join(t.plain for t in places_prompt_banner_lines("capturing_gps"))
            assert cat["places.consent.prompt_short"] in txt
            assert "\ufffd" not in txt
    finally:
        i18n_text.set_active_locale(original)


class _CardApp(App[None]):
    def __init__(self, details: dict[str, Any], result_text: str) -> None:
        super().__init__()
        self._details = details
        self._result_text = result_text
        self.card: ToolCard | None = None

    def compose(self) -> ComposeResult:
        self.card = ToolCard(tool_call_id="tc-places-1", tool_name="places")
        yield self.card


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (60, 20)])
async def test_tool_card_places_rows_and_pending_render_within_width(size: tuple[int, int]) -> None:
    built_item = build_place_item(
        {
            "place_id": "p-cafe-aroma",
            "name": "Café Aroma",
            "rating": 4.7,
            "price_level": "PRICE_LEVEL_MODERATE",
            "distance_meters": 450,
            "maps_uri": "https://www.google.com/maps/search/?api=1&query_place_id=abc",
        },
        network_approx=True,
    )
    assert built_item is not None
    details = build_places_details(
        action="nearby",
        results=[built_item],
        location_origin="network_approx",
        origin_kind="network_approx",
        map_image={"digest": "a" * 32},
    )
    original = i18n_text.active_locale()
    try:
        for loc in ("en", "fr", "ar"):
            i18n_text.set_active_locale(loc)
            cat = _catalogue(loc)
            app = _CardApp(details, "raw english model text")
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                card = app.card
                assert card is not None
                card._compose_output("raw english model text", details)
                rendered = " ".join("\n".join(card._output).split())

                def norm(s: str) -> str:
                    return " ".join(s.split())

                assert is_places_details(details)
                assert norm(cat["places.card.approximate_network_note"]) in rendered
                assert norm(cat["places.card.show_in_maps"]) in rendered
                assert norm(cat["places.card.refresh_map"]) not in rendered
                # Every composed line fits inside the narrow detail budget.
                for line in card._output:
                    assert cell_len(line) <= max(24, min(72, card.size.width - 10)), line
                # Full card paint (header + args + localized body) builds cleanly
                # with zero layout exceptions and fits inside the screen width.
                card.mark_done("ok", details)
                card._expanded = True
                content = card._build_content(card.size.width)
                for row_line in content.split("\n"):
                    assert cell_len(row_line.plain) <= size[0], (
                        loc,
                        size,
                        cell_len(row_line.plain),
                        row_line.plain,
                    )

                # Pending + stub + rate_limited mappings through ToolCard._compose_output.
                for st, key in [
                    ("location_pending", "places.consent.prompt_short"),
                    ("rate_limited", "places.status.rate_limited"),
                    ("location_declined", "places.status.location_declined"),
                ]:
                    d = {"kind": "places_card", "state": st, "status": st, "results": []}
                    card._compose_output("english fallback text", d)
                    out = " ".join("\n".join(card._output).split())
                    assert norm(cat[key]) in out, f"{loc} {st}: missing {key} in {out!r}"
                    assert "english fallback text" not in out

                # Stub payload uses card_stub_refresh_hint and refresh labels.
                stub = {
                    "kind": "places_card",
                    "state": "stub",
                    "status": "stubbed",
                    "card_stub": True,
                    "place_ids": ["abc"],
                }
                card._compose_output("", stub)
                stub_out = " ".join("\n".join(card._output).split())
                assert norm(cat["places.card.stub_refresh_hint"]) in stub_out
                assert norm(cat["places.card.refresh_details"]) in stub_out
                assert norm(cat["places.card.refresh_map"]) in stub_out
    finally:
        i18n_text.set_active_locale(original)


def test_straight_line_label_only_on_straight_distance_and_validated_urls() -> None:
    rows = places_card_rows(
        {
            "kind": "places_card",
            "status": "ok",
            "results": [
                {"name": "Spot", "distance_meters": 1200, "maps_uri": "https://evil.example/x"},
                {"name": "Trip", "duration": 600, "distance_meters": 900},
            ],
        }
    )
    text = "\n".join(t for _, t in rows)
    assert "https://evil.example" not in text
    # First row has straight-line distance; second has travel duration so no label on it.
    item_lines = [t for k, t in rows if k == "item"]
    assert len(item_lines) == 2
    assert "straight-line" in item_lines[0]
    assert "straight-line" not in item_lines[1]
