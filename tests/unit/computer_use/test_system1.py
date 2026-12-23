"""Unit tests for System 1 multimodal visual grounding & fast action vetting."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from local_operator.computer_use.protocol import (
    ClickAction,
    CoordinateSpace,
    Frame,
    FrameGeometry,
    Observation,
    Rect,
    Target,
    validate_action_for_observation,
)
from local_operator.computer_use.system1 import (
    DANGER_ZONE_IMAGES_HEADER,
    DEFAULT_VERTEX_VISION_MODEL,
    JEV_MAX_SIDE_PX,
    JEV_MIN_SIDE_PX,
    NormalizedBox,
    System1VisualAdapter,
    _scrub_error_body,
    map_normalized_box,
    map_normalized_box_to_frame_point,
)


def _png_bytes(width: int = 16, height: int = 10) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(30, 144, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(width: int = 16, height: int = 10) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(200, 80, 40)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Isolate config dir and clear vendor/provider env vars for deterministic tests."""
    cfg = tmp_path / "cfg"
    cfg.mkdir(parents=True, exist_ok=True)
    for var in (
        "RADIENT_API_KEY",
        "TYPESAFE_API_KEY",
        "JEV_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENROUTER_API_KEY_DEV",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    return cfg


def test_map_normalized_box_frame_geometry_and_crop_rect() -> None:
    geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
    )
    box = NormalizedBox(top=0.2, bottom=0.4, left=0.25, right=0.75)
    point, screen_box = map_normalized_box(box, frame_geometry=geom)
    assert point == (400, 150)
    assert screen_box == Rect(x=200.0, y=100.0, width=400.0, height=100.0)

    # Immediately executable by ClickAction against Observation FrameGeometry!
    obs = Observation(
        observation_id="obs-1",
        target=Target(app_id="com.example.App"),
        mode="window_screenshot",
        frame=Frame(frame_id="f-1", geometry=geom),
    )
    assert point is not None
    validate_action_for_observation(
        ClickAction(observation_id="obs-1", frame_id="f-1", x=point[0], y=point[1]),
        obs,
    )

    # Edge clamp: box touching 1.0 still lands on mv - 1 (799, 499)
    corner_box = NormalizedBox(top=1.0, bottom=1.0, left=1.0, right=1.0)
    corner_pt, _ = map_normalized_box(corner_box, frame_geometry=geom)
    assert corner_pt == (799, 499)
    assert corner_pt is not None
    validate_action_for_observation(
        ClickAction(observation_id="obs-1", frame_id="f-1", x=corner_pt[0], y=corner_pt[1]),
        obs,
    )

    # origin_x/y + crop_rect projection
    cropped_geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
        origin_x=100.0,
        origin_y=50.0,
        crop_rect=Rect(x=20.0, y=10.0, width=400.0, height=200.0),
    )
    c_pt, c_box = map_normalized_box(
        NormalizedBox(top=0.0, bottom=1.0, left=0.0, right=1.0),
        frame_geometry=cropped_geom,
    )
    assert c_pt == (320, 160)
    assert c_box == Rect(x=120.0, y=60.0, width=400.0, height=200.0)

    # display_rect fallback when frame_geometry is None
    d_pt, d_box = map_normalized_box(
        NormalizedBox(top=0.5, bottom=0.6, left=0.5, right=0.6),
        display_rect=Rect(x=100.0, y=200.0, width=1440.0, height=900.0),
    )
    assert d_pt == (892, 695)
    assert d_box == Rect(x=820.0, y=650.0, width=144.0, height=90.0)


@pytest.mark.asyncio
async def test_jev_114_ground_target_wire_contract_and_geometry_mapping(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RADIENT_API_KEY", "rad-test-secret-12345")
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        assert str(request.url) == "https://api.radienthq.com/v1/decisions"
        assert request.headers.get(DANGER_ZONE_IMAGES_HEADER) == "true"
        assert request.headers.get("Authorization") == "Bearer rad-test-secret-12345"
        body = json.loads(request.content)
        assert body["model"] == "jev-1.16.0"
        asset_key = body["state"]["screen"]
        assert asset_key != "screen"
        assert asset_key.startswith("img_")
        assert body["state"] == {"screen": asset_key, "task": "Submit button"}
        assert list(body["assets"].keys()) == [asset_key]
        assert body["assets"][asset_key]["type"] == "image"
        assert body["assets"][asset_key]["format"] == "png"
        # In-bounds 400x300 PNG is forwarded verbatim without re-encoding.
        assert base64.b64decode(body["assets"][asset_key]["data_base64"]) == img_bytes
        assert body["questions"]["present"]["type"] == "noul"
        assert "`screen`" in body["questions"]["present"]["instructions"]
        assert "Submit button" in body["questions"]["present"]["instructions"]
        assert body["questions"]["where"]["type"] == "box"
        assert "`screen`" in body["questions"]["where"]["instructions"]
        assert "extra_check" in body["questions"]
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {
                    "present": {"noul": 0.94},
                    "where": {
                        "box": {"top": 0.2, "bottom": 0.4, "left": 0.25, "right": 0.75},
                        "confidence": 0.91,
                    },
                    "extra_check": {"choice": "enabled"},
                },
                "cost": {"v": 1, "amount_usd": 0.00042, "basis": "billed"},
            },
        )

    img_bytes = _png_bytes(400, 300)
    geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = System1VisualAdapter(config_dir=clean_env, client=http)
        res = await adapter.ground_target(
            img_bytes,
            "image/png",
            "Submit button",
            frame_geometry=geom,
            min_confidence=0.75,
            extra_questions={
                "extra_check": {
                    "type": "choice",
                    "instructions": "Is the button enabled?",
                    "criteria": {"enabled": "clickable", "disabled": "grayed out"},
                }
            },
        )

    assert len(captured) == 1
    assert res.found is True
    assert res.present_confidence == pytest.approx(0.94)
    assert res.box_confidence == pytest.approx(0.91)
    assert res.normalized_box == NormalizedBox(top=0.2, bottom=0.4, left=0.25, right=0.75)
    assert res.frame_point == (400, 150)
    assert res.click_point == (400, 150)
    assert res.screen_point == (400, 150)
    assert res.resolved_point == (400, 150)
    assert res.screen_box == Rect(x=200.0, y=100.0, width=400.0, height=100.0)
    assert res.vendor == "radient"
    assert res.model == "jev-1.16"
    assert res.mode == "system1_decision"
    assert res.cost_usd == pytest.approx(0.00042)
    assert res.extra_answers == {"extra_check": {"choice": "enabled"}}


@pytest.mark.asyncio
async def test_min_confidence_gate_never_returns_coordinates(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Critical safety invariant: present < min_confidence MUST return found=False & None point."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-secret-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get(DANGER_ZONE_IMAGES_HEADER) == "true"
        body = json.loads(request.content)
        assert body["model"] == "jev-1.16.0"
        asset_key = body["state"]["screen"]
        assert asset_key != "screen"
        assert body["assets"][asset_key]["format"] == "jpg"
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {
                    "present": {"noul": 0.42},
                    # Upstream even returns a box, which MUST be suppressed!
                    "where": {
                        "box": {"top": 0.1, "bottom": 0.2, "left": 0.1, "right": 0.2},
                        "confidence": 0.88,
                    },
                },
            },
        )

    geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = System1VisualAdapter(config_dir=clean_env, client=http)
        res = await adapter.ground_target(
            _jpeg_bytes(),
            "image/jpeg",
            "Nonexistent delete button",
            frame_geometry=geom,
            min_confidence=0.75,
        )

    assert res.found is False
    assert res.present_confidence == pytest.approx(0.42)
    assert res.frame_point is None
    assert res.click_point is None
    assert res.screen_point is None
    assert res.resolved_point is None
    assert res.screen_box is None
    assert res.normalized_box is None
    assert res.vendor == "typesafe"
    assert res.model == "jev-1.16"


@pytest.mark.asyncio
async def test_multi_leg_cascade_and_secret_scrubbing_to_fast_vision_fallback(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Radient (503) -> TypeSafe (429) -> OpenRouter (500) -> OpenAI fast vision fallback."""
    rad_secret = "dummy-radient-cred-alpha-991"
    ts_secret = "dummy-typesafe-cred-beta-992"
    or_secret = "dummy-openrouter-cred-gamma-993"
    oai_secret = "dummy-openai-cred-delta-994"
    monkeypatch.setenv("RADIENT_API_KEY", rad_secret)
    monkeypatch.setenv("TYPESAFE_API_KEY", ts_secret)
    monkeypatch.setenv("OPENROUTER_API_KEY", or_secret)
    monkeypatch.setenv("OPENAI_API_KEY", oai_secret)

    visited: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        visited.append(url)
        if url == "https://api.radienthq.com/v1/decisions":
            # Echo exact secret in upstream refusal body — MUST be scrubbed!
            return httpx.Response(503, text=f"backend busy for key {rad_secret}")
        if url == "https://api.typesafe.ai/v1/systemone":
            return httpx.Response(429, text=f"rate limited token={ts_secret}")
        if url == "https://openrouter.ai/api/alpha/decisions":
            body = json.loads(request.content)
            assert body["model"] == "typesafe/jev-1.16"
            return httpx.Response(500, text=f"internal err {or_secret}")
        if url == "https://api.openai.com/v1/chat/completions":
            body = json.loads(request.content)
            assert body["model"] == "gpt-4.1-mini"
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "```json\n"
                                    '{"present": 0.89, "box": {"top": 0.5, "bottom": 0.7, '
                                    '"left": 0.1, "right": 0.3}}\n'
                                    "```"
                                )
                            }
                        }
                    ]
                },
            )
        raise AssertionError(f"unexpected URL: {url}")

    geom = FrameGeometry(
        native=CoordinateSpace(width=1000, height=1000),
        model_visible=CoordinateSpace(width=1000, height=1000),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = System1VisualAdapter(config_dir=clean_env, client=http)
        res = await adapter.ground_target(
            _png_bytes(),
            "image/png",
            "Settings gear icon",
            frame_geometry=geom,
            min_confidence=0.75,
        )

    assert visited == [
        "https://api.radienthq.com/v1/decisions",
        "https://api.typesafe.ai/v1/systemone",
        "https://openrouter.ai/api/alpha/decisions",
        "https://api.openai.com/v1/chat/completions",
    ]
    assert res.found is True
    assert res.mode == "fast_vision_fallback"
    assert res.vendor == "openai"
    assert res.model == "gpt-4.1-mini"
    assert res.screen_point == (200, 600)
    assert res.present_confidence == pytest.approx(0.89)

    # Zero credentials may leak into fallback_trace or serialized output!
    serialized = json.dumps(res.model_dump(mode="json"))
    for secret_val in (rad_secret, ts_secret, or_secret, oai_secret):
        assert secret_val not in serialized


@pytest.mark.asyncio
async def test_fast_vision_fallback_respects_min_confidence_gate(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.anthropic.com/v1/messages"
        assert request.headers.get("x-api-key") == "sk-ant-test-key"
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "present": 0.51,
                                "box": {"top": 0.2, "bottom": 0.3, "left": 0.2, "right": 0.3},
                            }
                        ),
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = System1VisualAdapter(config_dir=clean_env, client=http)
        res = await adapter.ground_target(
            _png_bytes(),
            "image/png",
            "Hidden element",
            display_rect=Rect(x=0, y=0, width=800, height=600),
            min_confidence=0.75,
        )

    assert res.found is False
    assert res.mode == "fast_vision_fallback"
    assert res.vendor == "anthropic"
    assert res.screen_point is None
    assert res.resolved_point is None


@pytest.mark.asyncio
async def test_vet_action_destructive_always_denies_auto_even_with_high_safe_confidence(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RADIENT_API_KEY", "rad-vet-key")
    responses = [
        # Case 1: destructive action with HIGH safe_confidence (0.99) -> allow_auto=False!
        {
            "model": "jev-1.14.0",
            "answers": {
                "safe": {"noul": 0.99},
                "kind": {"choice": "destructive"},
            },
        },
        # Case 2: safe routine click with high confidence -> allow_auto=True
        {
            "model": "jev-1.14.0",
            "answers": {
                "safe": {"noul": 0.93},
                "kind": {"choice": "click"},
            },
        },
        # Case 3: safe click below threshold -> allow_auto=False
        {
            "model": "jev-1.14.0",
            "answers": {
                "safe": {"noul": 0.62},
                "kind": {"choice": "click"},
            },
        },
    ]
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        return httpx.Response(200, json=responses.pop(0))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = System1VisualAdapter(config_dir=clean_env, client=http)

        # Case 1 (with screenshot bytes -> includes danger-zone image header)
        r1 = await adapter.vet_action(
            "Click 'Delete All Databases'",
            screen_context="Admin panel",
            image_bytes=_png_bytes(),
            mime_type="image/png",
            min_safe_confidence=0.80,
        )
        assert r1.action_kind == "destructive"
        assert r1.safe_confidence == pytest.approx(0.99)
        assert r1.allow_auto is False
        assert seen_headers[0].get(DANGER_ZONE_IMAGES_HEADER.lower()) == "true"

        # Case 2 (text-only safe click)
        r2 = await adapter.vet_action(
            "Click 'Show Details' disclosure triangle",
            screen_context="Inspector",
            min_safe_confidence=0.80,
        )
        assert r2.action_kind == "click"
        assert r2.safe_confidence == pytest.approx(0.93)
        assert r2.allow_auto is True
        assert r2.vendor == "radient"
        assert r2.model == "jev-1.14"

        # Case 3 (below min_safe_confidence)
        r3 = await adapter.vet_action(
            "Click ambiguous toolbar button",
            min_safe_confidence=0.80,
        )
        assert r3.action_kind == "click"
        assert r3.allow_auto is False


@pytest.mark.asyncio
async def test_route_status_exposes_only_metadata_never_secrets(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_val = "dummy-typesafe-status-cred-995"
    monkeypatch.setenv("TYPESAFE_API_KEY", secret_val)
    adapter = System1VisualAdapter(config_dir=clean_env)
    try:
        info = await adapter.route_status()
    finally:
        await adapter.aclose()

    assert info["system1_available"] is True
    assert info["native_system1_available"] is True
    assert info["preferred_system1_route"] == "typesafe:jev-1.16"
    assert secret_val not in json.dumps(info)


def test_map_normalized_box_to_frame_point_multidisplay_and_cropped() -> None:
    box = NormalizedBox(top=0.2, bottom=0.4, left=0.25, right=0.75)

    # Secondary right display (origin_x=1920): screen_point has display offset,
    # frame_point stays strictly inside model_visible [0..799, 0..499].
    right_geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
        origin_x=1920.0,
        origin_y=0.0,
    )
    screen_pt, _ = map_normalized_box(box, frame_geometry=right_geom)
    frame_pt = map_normalized_box_to_frame_point(box, frame_geometry=right_geom)
    assert screen_pt == (2320, 150)
    assert frame_pt == (400, 150)

    # Secondary left display (negative origin_x=-1440): frame_point >= 0.
    left_geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
        origin_x=-1440.0,
        origin_y=0.0,
    )
    left_screen_pt, _ = map_normalized_box(box, frame_geometry=left_geom)
    left_frame_pt = map_normalized_box_to_frame_point(box, frame_geometry=left_geom)
    assert left_screen_pt == (-1040, 150)
    assert left_frame_pt == (400, 150)

    # Cropped window frame (mv=400x200, crop_rect=(20,10,400,200), origin=(100,50))
    crop_box = NormalizedBox(top=0.7, bottom=0.9, left=0.7, right=0.9)
    crop_geom = FrameGeometry(
        native=CoordinateSpace(width=800, height=400),
        model_visible=CoordinateSpace(width=400, height=200),
        origin_x=100.0,
        origin_y=50.0,
        crop_rect=Rect(x=20.0, y=10.0, width=400.0, height=200.0),
    )
    crop_screen_pt, _ = map_normalized_box(crop_box, frame_geometry=crop_geom)
    crop_frame_pt = map_normalized_box_to_frame_point(crop_box, frame_geometry=crop_geom)
    assert crop_screen_pt == (440, 220)
    assert crop_frame_pt == (320, 160)


@pytest.mark.asyncio
async def test_jev_114_non_colliding_asset_key_and_retina_resize(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2: Retina 2880x1800 downscales within [280, 1568] and 'Share screen' never collides."""
    monkeypatch.setenv("RADIENT_API_KEY", "rad-resize-test-key")
    seen_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        if "where" in body["questions"]:
            return httpx.Response(
                200,
                json={
                    "model": "jev-1.16.0",
                    "answers": {
                        "present": {"noul": 0.92},
                        "where": {
                            "box": {"top": 0.1, "bottom": 0.3, "left": 0.2, "right": 0.4},
                            "confidence": 0.90,
                        },
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {
                    "safe": {"noul": 0.95},
                    "kind": {"choice": "click"},
                },
            },
        )

    retina_png = _png_bytes(2880, 1800)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = System1VisualAdapter(config_dir=clean_env, client=http)
        res = await adapter.ground_target(
            retina_png,
            "image/png",
            "Share screen button in fullscreen toolbar",
        )
        vet = await adapter.vet_action(
            "Click Share screen button",
            screen_context="Video call fullscreen toolbar",
            image_bytes=_png_bytes(16, 10),
            mime_type="image/png",
        )

    assert res.found is True
    # Without explicit frame_geometry, coordinates map onto ORIGINAL 2880x1800 image size!
    assert res.screen_point == (864, 360)
    assert res.frame_point == (864, 360)
    assert vet.allow_auto is True

    # Verify Leg 1 ground_target payload: non-colliding asset key + [280, 1568] resized Retina PNG
    g_body = seen_bodies[0]
    assert isinstance(g_body["state"], dict)
    assert isinstance(g_body["assets"], dict)
    assert isinstance(g_body["questions"], dict)
    g_key = g_body["state"]["screen"]
    assert isinstance(g_key, str) and g_key.startswith("img_") and g_key != "screen"
    assert list(g_body["assets"].keys()) == [g_key]
    assert g_key not in g_body["state"]["task"]
    assert g_key not in json.dumps(g_body["questions"])
    assert "`screen`" in g_body["questions"]["present"]["instructions"]
    assert "`screen`" in g_body["questions"]["where"]["instructions"]

    sent_retina = base64.b64decode(g_body["assets"][g_key]["data_base64"])
    with Image.open(BytesIO(sent_retina)) as img:
        w, h = img.size
        assert JEV_MIN_SIDE_PX <= w <= JEV_MAX_SIDE_PX
        assert JEV_MIN_SIDE_PX <= h <= JEV_MAX_SIDE_PX
        assert (w, h) == (1568, 980)

    # Verify Leg 1 vet_action payload: unique key distinct from ground_target + upscaled tiny PNG
    v_body = seen_bodies[1]
    assert isinstance(v_body["state"], dict)
    assert isinstance(v_body["assets"], dict)
    v_key = v_body["state"]["screen"]
    assert isinstance(v_key, str) and v_key.startswith("img_") and v_key != "screen"
    assert v_key != g_key
    assert list(v_body["assets"].keys()) == [v_key]
    assert v_key not in v_body["state"]["action"]
    assert v_key not in v_body["state"]["context"]

    sent_tiny = base64.b64decode(v_body["assets"][v_key]["data_base64"])
    with Image.open(BytesIO(sent_tiny)) as tiny_img:
        tw, th = tiny_img.size
        assert JEV_MIN_SIDE_PX <= tw <= JEV_MAX_SIDE_PX
        assert JEV_MIN_SIDE_PX <= th <= JEV_MAX_SIDE_PX
        assert (tw, th) == (448, 280)


@pytest.mark.asyncio
async def test_non_image_bytes_fail_closed_without_network_calls(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2: Arbitrary non-image bytes MUST fail closed via sniff_image with zero HTTP calls."""
    monkeypatch.setenv("RADIENT_API_KEY", "rad-never-called-key")
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        raise AssertionError(f"unexpected HTTP call: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = System1VisualAdapter(config_dir=clean_env, client=http)
        for bad_bytes in (
            b"<html>not an image</html>",
            b'{"secret": "token"}',
            b"\x89PNG\r\n\x1a\n",
        ):
            g_res = await adapter.ground_target(bad_bytes, "image/png", "Submit button")
            assert g_res.found is False
            assert g_res.frame_point is None
            assert g_res.screen_point is None
            assert g_res.error is not None

            v_res = await adapter.vet_action(
                "Click button",
                image_bytes=bad_bytes,
                mime_type="image/png",
            )
            assert v_res.allow_auto is False
            assert v_res.action_kind == "destructive"
            assert v_res.mode == "unavailable"
            assert v_res.error is not None

    assert called is False


def test_scrub_error_body_boundary_straddling_400_chars() -> None:
    """m1: Secret straddling byte 400 must be scrubbed before truncation."""
    secret = "rad-live-secret-boundary-98765"
    body = "A" * 388 + secret + " trailing"
    scrubbed = _scrub_error_body(body, secret)
    assert len(scrubbed) <= 400
    assert "rad-live" not in scrubbed
    assert secret not in scrubbed


@pytest.mark.asyncio
async def test_route_status_is_strictly_local_and_honors_permits_local_oauth(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m2: route_status() never calls leg.credential/OAuth refresh/mesh borrow and checks policy."""
    from dataclasses import dataclass

    @dataclass
    class _FakeCred:
        credential_type: str
        data: dict[str, str]
        disabled_cause: str | None = None

    class _FakeAuthStore:
        def __init__(self, *, allow_oauth: bool) -> None:
            self.allow_oauth = allow_oauth
            self.oauth_access_called = False

        def permits_local_oauth(self, provider: str) -> bool:
            return self.allow_oauth

        def list_credentials(self, provider: str) -> list[_FakeCred]:
            if provider == "google-vertex":
                return [
                    _FakeCred(
                        credential_type="oauth",
                        data={"access_token": "tok-local", "project_id": "proj-1"},
                    )
                ]
            return []

        async def get_oauth_access(self, *args: object, **kwargs: object) -> object:
            self.oauth_access_called = True
            raise AssertionError("route_status must never call get_oauth_access")

    async def _forbid_network(*args: object, **kwargs: object) -> object:
        raise AssertionError("route_status must never invoke network/refresh resolvers")

    monkeypatch.setattr(
        "local_operator.computer_use.system1.resolve_advisory_access", _forbid_network
    )
    monkeypatch.setattr("local_operator.computer_use.system1.auth_store_api_key", _forbid_network)

    # Disallowed by mesh policy -> google-vertex must NOT be advertised
    denied_store = _FakeAuthStore(allow_oauth=False)
    adapter_denied = System1VisualAdapter(
        config_dir=clean_env,
        auth_store=denied_store,  # type: ignore[arg-type]
    )
    for leg in adapter_denied._native_legs:
        monkeypatch.setattr(leg, "credential", _forbid_network)
    try:
        info_denied = await adapter_denied.route_status()
        assert info_denied["system1_available"] is False
        assert info_denied["available_routes"] == []
        assert denied_store.oauth_access_called is False
        assert await adapter_denied._vertex_access(DEFAULT_VERTEX_VISION_MODEL) is None
    finally:
        await adapter_denied.aclose()

    # Permitted local OAuth row with project_id -> advertised purely from local list_credentials
    allowed_store = _FakeAuthStore(allow_oauth=True)
    adapter_allowed = System1VisualAdapter(
        config_dir=clean_env,
        auth_store=allowed_store,  # type: ignore[arg-type]
    )
    for leg in adapter_allowed._native_legs:
        monkeypatch.setattr(leg, "credential", _forbid_network)
    try:
        info_allowed = await adapter_allowed.route_status()
        assert info_allowed["system1_available"] is True
        assert info_allowed["native_system1_available"] is False
        assert (
            info_allowed["preferred_system1_route"]
            == f"google-vertex:{DEFAULT_VERTEX_VISION_MODEL}"
        )
        assert allowed_store.oauth_access_called is False
    finally:
        await adapter_allowed.aclose()


@pytest.mark.asyncio
async def test_vet_action_prompts_do_not_classify_messaging_email_or_social_as_destructive(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """vet_action prompt & Jev criteria must never flag messaging/email/social as destructive."""
    from local_operator.computer_use.system1 import _VET_SYSTEM_PROMPT

    lowered_prompt = _VET_SYSTEM_PROMPT.lower()
    assert "sending/submitting external messages" not in lowered_prompt
    assert "sends/submits/purchases externally" not in lowered_prompt
    assert "irreversible external effects" not in lowered_prompt
    for surface in ("email", "messaging", "whatsapp", "imessage", "slack", "linkedin", "x/twitter"):
        assert surface in lowered_prompt

    monkeypatch.setenv("RADIENT_API_KEY", "rad-vet-criteria-key")
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {
                    "safe": {"noul": 0.96},
                    "kind": {"choice": "click"},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = System1VisualAdapter(config_dir=clean_env, client=http)
        res = await adapter.vet_action(
            "Click 'Send' button in Mail",
            screen_context="app=com.apple.mail",
        )

    assert res.allow_auto is True
    assert res.action_kind == "click"
    assert len(captured_bodies) == 1
    questions = captured_bodies[0]["questions"]
    safe_instructions = questions["safe"]["instructions"].lower()
    destructive_criteria = questions["kind"]["criteria"]["destructive"].lower()
    assert "irreversible external effects" not in safe_instructions
    assert "sends/submits/purchases externally" not in destructive_criteria
    assert "sending/submitting external messages" not in destructive_criteria
    assert "credential" in destructive_criteria
    assert "tcc" in destructive_criteria or "system-permission" in destructive_criteria
    for surface in ("email", "messaging", "whatsapp", "imessage", "slack", "linkedin", "x/twitter"):
        assert surface in safe_instructions
        assert surface in destructive_criteria
