"""Wave-2 polish regression tests: staticmap byte cap, stub cost, TOOL_NOTES, D16 contrast."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from local_operator.places import client as mc
from local_operator.places.present import build_places_stub_details


def test_staticmap_max_bytes_constant() -> None:
    assert mc.STATICMAP_MAX_BYTES == 8 * 1024 * 1024


@pytest.mark.asyncio
async def test_staticmap_oversize_png_rejected_and_normal_accepted(tmp_path: Path) -> None:
    png_head = b"\x89PNG\r\n\x1a\n"
    small_body = png_head + b"x" * 50_000
    big_body = png_head + b"y" * (mc.STATICMAP_MAX_BYTES + 8)

    mode = {"big": True}

    def handler(request: httpx.Request) -> httpx.Response:
        body = big_body if mode["big"] else small_body
        return httpx.Response(200, content=body, headers={"content-type": "image/png"})

    transport = httpx.MockTransport(handler)
    client = mc.MapsClient(
        config_dir=tmp_path,
        base_url="https://maps.test/v1",
        credential="test-token",
        transport=transport,
    )
    with pytest.raises(mc.MapsClientError):
        await client.post_staticmap({"size": "card"})

    mode["big"] = False
    raw, _cost, headers = await client.post_staticmap({"size": "card"})
    assert raw == small_body
    assert headers.get("content-type") == "image/png"


def test_stub_cost_usd_only_emitted_when_source_had_cost() -> None:
    bare = build_places_stub_details({"place_ids": ["p1", "p2"]})
    assert "cost_usd" not in bare
    assert "cost" not in bare

    billed = build_places_stub_details({"place_ids": ["p1"], "cost_usd": 0.064})
    assert billed["cost_usd"] == 0.064

    via_obj = build_places_stub_details({"place_ids": ["p1"], "cost": {"amount_usd": 0.012}})
    assert via_obj["cost_usd"] == 0.012


def test_tool_notes_and_consent_strings_use_real_paths_and_slugs() -> None:
    from local_operator.places import consent as consent_mod
    from local_operator.tools.tool_docs import TOOL_NOTES

    notes = repr(TOOL_NOTES.get("places"))
    assert "Settings > Privacy > Location privacy" in notes
    assert "Settings > Privacy > Location access" not in notes

    instr = consent_mod._empty_entry()["revocation_instructions"]
    assert "lop permissions location revoke" in instr
    assert "Revoke," not in instr
    assert "Location access: Deny" in instr


def test_d16_letter_shortcut_contrast_meets_floor() -> None:
    from local_operator.tui import theme as theme_mod
    from local_operator.tui.widgets.approval import ApprovalPrompt
    from local_operator.tui.widgets.ask_picker import AskPickerScreen

    def lum(hex_color: str) -> float:
        h = hex_color.lstrip("#")
        chans = []
        for i in (0, 2, 4):
            c = int(h[i : i + 2], 16) / 255.0
            chans.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
        return 0.2126 * chans[0] + 0.7152 * chans[1] + 0.0722 * chans[2]

    def ratio(a: str, b: str) -> float:
        l1, l2 = sorted((lum(a), lum(b)), reverse=True)
        return (l1 + 0.05) / (l2 + 0.05)

    assert issubclass(ApprovalPrompt, AskPickerScreen)
    for theme_name in ("dark", "light"):
        fg = theme_mod.semantic_color("fg", theme=theme_name)
        overlay = theme_mod.semantic_color("overlay", theme=theme_name)
        assert ratio(fg, overlay) >= 3.5
