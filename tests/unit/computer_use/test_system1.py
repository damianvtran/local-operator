"""Unit tests for System 1: one provider-agnostic vision call + calibrated grading."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator.computer_use import system1 as system1_mod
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
    _GROUNDING_SYSTEM_PROMPT,
    _VET_SYSTEM_PROMPT,
    NormalizedBox,
    System1VisualAdapter,
    _finite_unit_float,
    _scrub_error_body,
    _scrub_error_text,
    map_normalized_box,
    map_normalized_box_to_frame_point,
)


def _png_bytes(width: int = 16, height: int = 10) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(30, 144, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _adapter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reply: Any) -> System1VisualAdapter:
    """An adapter whose single vision call is scripted (no network, no provider)."""

    class _Spec:
        provider = "test"
        model_id = "fast-vision"

    adapter = System1VisualAdapter(config_dir=tmp_path, session_id="system1-test")
    monkeypatch.setattr(adapter, "_vision_model_spec", lambda: _Spec())

    async def _fake_run(
        *,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes | None,
        mime_type: str,
        timeout_s: float,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], float | None, str | None]:
        del system_prompt, user_prompt, image_bytes, mime_type, timeout_s
        if isinstance(reply, Exception):
            return None, [{"status": "error"}], None, f"{type(reply).__name__}: {reply}"
        if isinstance(reply, str):
            return None, [{"status": "error"}], None, reply
        return reply, [{"vendor": "test", "model": "fast-vision"}], None, None

    monkeypatch.setattr(adapter, "_run_vision_json", _fake_run)
    return adapter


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


def test_scrub_error_body_boundary_straddling_400_chars() -> None:
    """m1: Secret straddling byte 400 must be scrubbed before truncation."""
    secret = "rad-live-secret-boundary-98765"
    body = "A" * 388 + secret + " trailing"
    scrubbed = _scrub_error_body(body, secret)
    assert len(scrubbed) <= 400
    assert "rad-live" not in scrubbed
    assert secret not in scrubbed


def test_finite_unit_float_rejects_bools_and_out_of_range() -> None:
    assert _finite_unit_float(0.5) == 0.5
    assert _finite_unit_float(True) is None
    assert _finite_unit_float(1.5) is None
    assert _finite_unit_float(-0.1) is None
    assert _finite_unit_float("0.5") is None
    assert _finite_unit_float(float("nan")) is None


def test_scrub_error_text_bounds_length_and_scrubs_secret_shapes() -> None:
    header_line = "Authorization: Bearer " + ".".join(["partone", "parttwo", "partthree"])
    body = "upstream said: " + header_line + " " + ("x" * 900)
    out = _scrub_error_text(body)
    assert len(out) <= 400
    assert "parttwo" not in out


@pytest.mark.asyncio
async def test_ground_target_maps_box_to_click_point(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
    )
    adapter = _adapter(
        monkeypatch,
        tmp_path,
        {
            "present": 0.95,
            "box": {"top": 0.2, "bottom": 0.4, "left": 0.25, "right": 0.75},
            "box_confidence": 0.9,
        },
    )
    res = await adapter.ground_target(
        _png_bytes(), "image/png", "Save button", frame_geometry=geom, min_confidence=0.75
    )
    assert res.found is True
    assert res.mode == "vision"
    assert res.vendor == "test" and res.model == "fast-vision"
    assert res.screen_point == (400, 150)
    assert res.frame_point == (400, 150)
    obs = Observation(
        observation_id="obs-1",
        target=Target(app_id="com.example.App"),
        mode="window_screenshot",
        frame=Frame(frame_id="f-1", geometry=geom),
    )
    assert res.frame_point is not None
    validate_action_for_observation(
        ClickAction(
            observation_id="obs-1", frame_id="f-1", x=res.frame_point[0], y=res.frame_point[1]
        ),
        obs,
    )


@pytest.mark.asyncio
async def test_min_confidence_gate_never_returns_coordinates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
    )
    adapter = _adapter(
        monkeypatch,
        tmp_path,
        {"present": 0.4, "box": {"top": 0.2, "bottom": 0.4, "left": 0.25, "right": 0.75}},
    )
    res = await adapter.ground_target(
        _png_bytes(), "image/png", "Save button", frame_geometry=geom, min_confidence=0.75
    )
    assert res.found is False
    assert res.screen_point is None
    assert res.frame_point is None
    assert res.normalized_box is None
    assert res.screen_box is None
    assert res.present_confidence == 0.4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        {"present": 0.99, "box": {"top": 0.9, "bottom": 0.1, "left": 0.2, "right": 0.4}},
        {"present": 0.99, "box": "not-a-box"},
        {"present": "high", "box": None},
        {"box": None},
        "malformed JSON from the provider",
        RuntimeError("provider exploded while calling upstream"),
    ],
)
async def test_malformed_or_missing_payload_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reply: Any
) -> None:
    adapter = _adapter(monkeypatch, tmp_path, reply)
    res = await adapter.ground_target(_png_bytes(), "image/png", "Send", min_confidence=0.75)
    assert res.found is False
    assert res.screen_point is None and res.frame_point is None and res.normalized_box is None


@pytest.mark.asyncio
async def test_non_image_and_empty_inputs_fail_closed_without_a_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    adapter = System1VisualAdapter(config_dir=tmp_path)

    class _Spec:
        provider = "test"
        model_id = "fast-vision"

    monkeypatch.setattr(adapter, "_vision_model_spec", lambda: _Spec())

    async def _must_not_run(**kwargs: Any) -> Any:
        calls.append("called")
        return {"present": 1.0, "box": None}, [], None, None

    monkeypatch.setattr(adapter, "_run_vision_json", _must_not_run)
    bad = await adapter.ground_target(b"not an image at all", "image/png", "Send")
    assert bad.found is False and bad.error
    empty = await adapter.ground_target(_png_bytes(), "image/png", "   ")
    assert empty.found is False and empty.error
    assert calls == []


@pytest.mark.asyncio
async def test_no_configured_vision_model_is_unavailable_not_an_error_raise(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = System1VisualAdapter(config_dir=tmp_path)
    monkeypatch.setattr(adapter, "_vision_model_spec", lambda: None)
    status = await adapter.route_status()
    assert status["system1_available"] is False
    assert status["preferred_system1_route"] is None
    res = await adapter.ground_target(_png_bytes(), "image/png", "Send")
    assert res.found is False
    assert res.mode == "unavailable"


@pytest.mark.asyncio
async def test_vet_action_destructive_always_denies_auto_even_with_high_safe_confidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _adapter(monkeypatch, tmp_path, {"safe": 1.0, "kind": "destructive"})
    res = await adapter.vet_action(
        "Delete all files in Documents", screen_context="app=com.apple.finder"
    )
    assert res.action_kind == "destructive"
    assert res.allow_auto is False
    assert res.safe_confidence == 1.0
    assert res.mode == "vision"


@pytest.mark.asyncio
async def test_vet_action_low_safe_confidence_denies_and_malformed_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    low = _adapter(monkeypatch, tmp_path, {"safe": 0.5, "kind": "click"})
    res = await low.vet_action("Click Send", min_safe_confidence=0.8)
    assert res.action_kind == "click"
    assert res.allow_auto is False

    ok = _adapter(monkeypatch, tmp_path, {"safe": 0.95, "kind": "click"})
    good = await ok.vet_action("Click Send", min_safe_confidence=0.8)
    assert good.allow_auto is True

    for reply in ({"safe": 0.99, "kind": "teleport"}, {"safe": "high", "kind": "click"}, "boom"):
        bad = _adapter(monkeypatch, tmp_path, reply)
        failed = await bad.vet_action("Click Send")
        assert failed.allow_auto is False
        assert failed.action_kind == "destructive"
        assert failed.safe_confidence == 0.0


@pytest.mark.asyncio
async def test_route_status_exposes_only_metadata_never_secrets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _adapter(monkeypatch, tmp_path, {"present": 1.0, "box": None})
    status = await adapter.route_status()
    assert status["system1_available"] is True
    assert status["preferred_system1_route"] == "test:fast-vision"
    encoded = json.dumps(status)
    assert "sk-" not in encoded and "api_key" not in encoded.lower()


def test_vet_prompt_does_not_classify_user_messaging_as_destructive() -> None:
    lowered_prompt = system1_mod._VET_SYSTEM_PROMPT.lower()
    assert "sends/submits/purchases externally" not in lowered_prompt
    assert "irreversible external effects" not in lowered_prompt
    for surface in ("email", "messaging", "whatsapp", "imessage", "slack", "linkedin", "x/twitter"):
        assert surface in lowered_prompt


def test_system1_has_no_vendor_cascade_or_route_bench() -> None:
    """The three-vendor cascade, its credentials resolution, and the route bench are gone."""
    forbidden = (
        "System1RouteBench",
        "_LegFailed",
        "_LegUnavailable",
        "_MultimodalRadientLeg",
        "_MultimodalTypeSafeLeg",
        "_MultimodalOpenRouterLeg",
        "_post_native_leg",
        "_call_vision_fallback",
        "_call_openai_compat_vision",
        "_call_vertex_vision",
        "_call_anthropic_vision",
        "_resolve_provider_api_key",
        "_has_local_auth_store_credential",
        "RADIENT_CHAT_ENDPOINT",
        "OPENAI_CHAT_ENDPOINT",
        "ANTHROPIC_MESSAGES_ENDPOINT",
        "DANGER_ZONE_IMAGES_HEADER",
        "DEFAULT_VISION_FALLBACK_ORDER",
    )
    present = [name for name in forbidden if hasattr(system1_mod, name)]
    assert present == []
    source = Path(system1_mod.__file__).read_text()
    for vendor in ("typesafe", "openrouter", "radient"):
        assert vendor not in source.lower(), vendor


# ---------------------------------------------------------------------------
# The REAL vision call path: configured fast tier + scripted provider stream
# ---------------------------------------------------------------------------

_PROVIDER_ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_OAUTH_TOKEN",
    "OPENAI_API_KEY",
    "GOOGLE_AI_STUDIO_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_VERTEX_API_KEY",
    "VERTEX_API_KEY",
    "RADIENT_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "MISTRAL_API_KEY",
    "TOGETHER_API_KEY",
    "META_API_KEY",
    "MODEL_API_KEY",
    "ZAI_API_KEY",
    "ALIBABA_CLOUD_API_KEY",
    "ALIBABA_TOKEN_PLAN_API_KEY",
    "DASHSCOPE_API_KEY",
)


def _configured_vision_adapter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    script: Any,
) -> tuple[System1VisualAdapter, list[Any]]:
    """A real adapter whose model tier resolves from an isolated config.

    Only the provider WIRE is scripted: ``_get_stream_fn`` returns a stream
    function yielding ``script(request)`` events, exactly the seam
    ``create_stream_fn`` fills in production. ``_vision_model_spec`` and
    ``_run_vision_json(_inner)`` are the REAL implementations.
    """
    for var in _PROVIDER_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    cfg = tmp_path / "system1-config"
    cfg.mkdir(parents=True, exist_ok=True)
    from local_operator.config import ConfigManager
    from local_operator.providers.auth_store import AuthStore

    manager = ConfigManager(config_dir=cfg)
    manager.set_config_value("hosting", "google-vertex")
    manager.set_config_value("model_name", "gemini-4-neon")
    store = AuthStore(cfg / "auth.db", config_dir=cfg)
    store.upsert_credential(
        "google-vertex",
        {
            "type": "oauth",
            "access": "test-access-token",
            "refresh": "test-refresh-token",
            "project_id": "demo-proj",
        },
    )
    store.close()
    adapter = System1VisualAdapter(config_dir=cfg, session_id="system1-stream-test")
    requests: list[Any] = []

    async def _scripted_stream_fn(request: Any, signal: Any = None) -> Any:
        del signal
        requests.append(request)
        for event in script(request):
            yield event

    monkeypatch.setattr(adapter, "_get_stream_fn", lambda: _scripted_stream_fn)
    return adapter, requests


def _text_reply(text: str) -> Any:
    from local_operator.harness.types import StreamEndEvent, StreamTextDelta

    def _script(request: Any) -> list[Any]:
        del request
        return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]

    return _script


@pytest.mark.asyncio
async def test_vision_model_spec_resolves_the_configured_fast_tier_locally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The one vision call's model resolves through the normal tier resolver, zero network."""
    adapter, _requests = _configured_vision_adapter(monkeypatch, tmp_path, _text_reply("{}"))
    try:
        spec = adapter._vision_model_spec()
        assert spec is not None
        assert spec.provider == "google-vertex"
        assert spec.model_id == "gemini-3.8-flash"
        status = await adapter.route_status()
        assert status["system1_available"] is True
        assert status["preferred_system1_route"] == "google-vertex:gemini-3.8-flash"
        # The real stream machinery constructs for the same config (no network here).
        stream_fn = adapter._get_stream_fn()
        assert stream_fn is not None
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("effort,has_off", [(None, True), ("low", True), (None, False)])
async def test_command_thinking_budget_on_the_provider_wire(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, effort: str | None, has_off: bool
) -> None:
    """An omitted effort can spend the whole step budget before emitting any JSON."""
    import httpx

    from local_operator.providers.clients import OpenAICompatClient
    from local_operator.providers.model_tiers import TierTarget

    spec = TierTarget("deepseek", "deepseek-flash", reasoning_effort=effort).to_model_spec()
    if not has_off:
        spec = spec.model_copy(update={"reasoning_efforts": ("low", "high")})
    adapter = System1VisualAdapter(config_dir=tmp_path)
    monkeypatch.setattr(adapter, "_vision_model_spec", lambda: spec)
    bodies: list[dict[str, Any]] = []

    def serve(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        # Reproduce a provider spending the step on reasoning when the route
        # can opt out but the planner leaves the switch at its server default.
        if has_off and effort is None and body.get("thinking") != {"type": "disabled"}:
            delta, finish = {"reasoning_content": "incomplete plan"}, "length"
        else:
            delta, finish = {"content": json.dumps({"done": True, "actions": []})}, "stop"
        event = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as http:
        client = OpenAICompatClient("https://api.deepseek.com/v1", http_client=http)
        monkeypatch.setattr(
            adapter, "_get_stream_fn", lambda: lambda req, _: client.stream(req, "fixture")
        )
        step = await adapter.plan_command_step(
            "Inspect the active tab",
            image_bytes=_png_bytes(),
            element_directory="e1 AXRadioButton Active tab",
            history=[{"outcome": "ok", "changed": True}],
            max_steps=3,
        )
    await adapter.aclose()
    assert step.done and step.error is None
    assert len(bodies) == 1 and bodies[0]["max_tokens"] == 512
    assert spec.reasoning_effort == effort
    if effort is not None:
        assert bodies[0]["thinking"] == {"type": "enabled"}
        assert bodies[0]["reasoning_effort"] == effort
    elif has_off:
        assert bodies[0]["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in bodies[0]
    else:
        assert "thinking" not in bodies[0] and "reasoning_effort" not in bodies[0]


@pytest.mark.asyncio
async def test_real_vision_call_builds_one_request_and_maps_the_parsed_box(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ground_target drives _run_vision_json_inner over a scripted provider stream."""
    body = json.dumps(
        {
            "present": 0.95,
            "box": {"top": 0.2, "bottom": 0.4, "left": 0.25, "right": 0.75},
            "box_confidence": 0.9,
        }
    )
    # The model streams its JSON across deltas, as providers do.
    adapter, requests = _configured_vision_adapter(
        monkeypatch,
        tmp_path,
        lambda request: _split_reply(request, body),
    )
    geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
    )
    try:
        res = await adapter.ground_target(
            _png_bytes(), "image/png", "Save button", frame_geometry=geom, min_confidence=0.75
        )
        assert res.found is True
        assert res.screen_point == (400, 150)
        assert res.frame_point == (400, 150)
        assert res.vendor == "google-vertex"
        assert res.model == "gemini-3.8-flash"
        assert res.mode == "vision"
        assert len(requests) == 1
        request = requests[0]
        assert (request.model.provider, request.model.model_id) == (
            "google-vertex",
            "gemini-3.8-flash",
        )
        assert request.system_blocks == [_GROUNDING_SYSTEM_PROMPT]
        assert request.tools == [] and request.tool_choice == "none"
        assert request.purpose == "computer_system1"
        assert request.isolated is True
        assert request.temperature == 0.0
        assert len(request.messages) == 1
        content = request.messages[0].content
        assert any(getattr(block, "type", None) == "image" for block in content)
        assert any("Save button" in getattr(block, "text", "") for block in content)
    finally:
        await adapter.aclose()


def _split_reply(request: Any, body: str) -> list[Any]:
    del request
    from local_operator.harness.types import StreamEndEvent, StreamTextDelta

    return [
        StreamTextDelta(delta=body[:10]),
        StreamTextDelta(delta=body[10:]),
        StreamEndEvent(stop_reason="stop"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "expect_found"),
    [
        (
            json.dumps(
                {"present": 0.4, "box": {"top": 0.2, "bottom": 0.4, "left": 0.2, "right": 0.4}}
            ),
            False,
        ),
        (
            json.dumps(
                {"present": 0.95, "box": {"top": 0.9, "bottom": 0.1, "left": 0.2, "right": 0.4}}
            ),
            False,
        ),
        (json.dumps({"present": 0.95, "box": "not-a-box"}), False),
        ("this is not json", False),
        (
            json.dumps(
                {"present": 0.95, "box": {"top": 0.2, "bottom": 0.4, "left": 0.2, "right": 0.4}}
            ),
            True,
        ),
    ],
)
async def test_real_vision_call_below_threshold_and_malformed_never_returns_coordinates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reply: str,
    expect_found: bool,
) -> None:
    adapter, requests = _configured_vision_adapter(monkeypatch, tmp_path, _text_reply(reply))
    try:
        res = await adapter.ground_target(_png_bytes(), "image/png", "Send", min_confidence=0.75)
        assert len(requests) == 1
        assert res.found is expect_found
        if not expect_found:
            assert res.screen_point is None
            assert res.frame_point is None
            assert res.normalized_box is None
            assert res.screen_box is None
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_real_vision_call_vet_destructive_never_auto_approves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter, requests = _configured_vision_adapter(
        monkeypatch,
        tmp_path,
        _text_reply(json.dumps({"safe": 1.0, "kind": "destructive"})),
    )
    try:
        res = await adapter.vet_action(
            "Delete everything in Documents", screen_context="app=finder"
        )
        assert len(requests) == 1
        assert requests[0].system_blocks == [_VET_SYSTEM_PROMPT]
        assert res.action_kind == "destructive"
        assert res.allow_auto is False
        assert res.mode == "vision"
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_real_vision_call_scrubs_provider_errors_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator.harness.types import StreamEndEvent

    leaked_shape = "sk" + "-" + "proj-" + "abcdefghijklmnop0123456789"

    def _failing(request: Any) -> list[Any]:
        del request
        return [StreamEndEvent(stop_reason="error", error=f"401 invalid api key: {leaked_shape}")]

    adapter, requests = _configured_vision_adapter(monkeypatch, tmp_path, _failing)
    try:
        res = await adapter.ground_target(_png_bytes(), "image/png", "Send")
        assert len(requests) == 1
        assert res.found is False
        assert res.screen_point is None
        assert res.error is not None and "Vision call failed" in res.error
        assert leaked_shape not in res.error
        assert leaked_shape not in (res.fallback_trace[0].get("error") or "")
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_real_vision_call_times_out_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def _slow_stream_fn(request: Any, signal: Any = None) -> Any:
        del request, signal
        import asyncio

        await asyncio.sleep(5.0)
        if False:  # pragma: no cover - async-generator marker
            yield None

    adapter, _requests = _configured_vision_adapter(monkeypatch, tmp_path, _text_reply("{}"))
    monkeypatch.setattr(adapter, "_get_stream_fn", lambda: _slow_stream_fn)
    try:
        res = await adapter.ground_target(_png_bytes(), "image/png", "Send", timeout_s=0.1)
        assert res.found is False
        assert res.screen_point is None
        assert res.error is not None and "timed out" in res.error
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stated", [True, False])
async def test_command_vision_uses_fast_when_legacy_mini_is_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stated: bool
) -> None:
    from local_operator.providers.model_tiers import (
        ProviderModelTierResolver,
        ResolvedModelTiers,
        TierTarget,
    )

    adapter, _ = _configured_vision_adapter(monkeypatch, tmp_path, _text_reply("{}"))
    tiers = ResolvedModelTiers(
        large=TierTarget("google-vertex", "gemini-4-neon"),
        mid=None,
        mini=None,
        fast=TierTarget("google-vertex", "gemini-3.8-flash"),
    )
    monkeypatch.setattr(ProviderModelTierResolver, "resolve", lambda *a, **kw: tiers)
    if not stated:
        original = TierTarget.to_model_spec

        def _no_fast_vision_metadata(target: TierTarget) -> Any:
            spec = original(target)
            if target == tiers.fast:
                return spec.model_copy(update={"supports_images_stated": False})
            return spec

        monkeypatch.setattr(TierTarget, "to_model_spec", _no_fast_vision_metadata)
    try:
        status = await adapter.route_status()
        expected = "gemini-3.8-flash" if stated else "gemini-4-neon"
        assert status["preferred_system1_route"] == f"google-vertex:{expected}"
    finally:
        await adapter.aclose()
