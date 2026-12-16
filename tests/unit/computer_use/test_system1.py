"""Unit tests for System 1 multimodal visual grounding & fast action vetting."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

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
    NormalizedBox,
    System1VisualAdapter,
    map_normalized_box,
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
        assert body["model"] == "jev-1.14"
        assert body["state"] == {"screen": "screen", "task": "Submit button"}
        assert body["assets"]["screen"]["type"] == "image"
        assert body["assets"]["screen"]["format"] == "png"
        assert base64.b64decode(body["assets"]["screen"]["data_base64"]) == img_bytes
        assert body["questions"]["present"]["type"] == "noul"
        assert "Submit button" in body["questions"]["present"]["instructions"]
        assert body["questions"]["where"]["type"] == "box"
        assert "extra_check" in body["questions"]
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14.0",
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

    img_bytes = _png_bytes(16, 10)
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
    assert res.screen_point == (400, 150)
    assert res.resolved_point == (400, 150)
    assert res.screen_box == Rect(x=200.0, y=100.0, width=400.0, height=100.0)
    assert res.vendor == "radient"
    assert res.model == "jev-1.14"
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
        assert body["model"] == "jev-1.14.0"
        assert body["assets"]["screen"]["format"] == "jpg"
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14.0",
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
    assert res.screen_point is None
    assert res.resolved_point is None
    assert res.screen_box is None
    assert res.normalized_box is None
    assert res.vendor == "typesafe"
    assert res.model == "jev-1.14"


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
            assert body["model"] == "typesafe/jev-1.14"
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
    assert info["preferred_system1_route"] == "typesafe:jev-1.14"
    assert secret_val not in json.dumps(info)
