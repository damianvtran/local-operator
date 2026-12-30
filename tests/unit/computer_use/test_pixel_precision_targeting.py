"""Pixel-precise pointer targeting: normalized (u, v) targets, fractions, zoom.

The companion contract (local-operator-ui v0.84.6, capability ``normalized_points``)
maps a unit fraction straight to ``capture_bounds.origin + (u * w, v * h)`` in
double precision, clamping each axis to ``[0.5 / native, 1 - 0.5 / native]`` so
``u = 0`` hits the first device-pixel centre and ``u = 1`` the last. These tests
pin the Python half: protocol fields, validation, identity remap, capability
gating, fraction math across display scales / negative origins / crops, the
system1 command projection (full float precision), drag suggestions, and the
``command`` zoom control action end-to-end against the loopback mock host.
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import pytest
from PIL import Image

from local_operator.computer_use.backend import (
    NORMALIZED_POINTS_CAPABILITY,
    ComputerHostClient,
    _serialize_action_for_host,
    _strip_normalized_request_params,
)
from local_operator.computer_use.protocol import (
    ClickAction,
    CoordinateSpace,
    DragAction,
    Frame,
    FrameGeometry,
    Node,
    Observation,
    ObserveParams,
    Point,
    Rect,
    Tree,
    action_has_normalized_targets,
    clear_normalized_targets,
    encode_strict_json,
    map_model_visible_axis,
    remap_action_for_host_space,
    strip_normalized_targets_payload,
    validate_action,
    validate_action_for_observation,
)
from local_operator.computer_use.system1 import (
    COMMAND_MAX_ZOOMS_PER_STEP,
    NormalizedBox,
    VisualGroundingResult,
    _action_field_map,
    _project_command_action,
    suggested_drag_action,
    suggested_marquee_drag_action,
)
from local_operator.computer_use.targeting import (
    AxTarget,
    desktop_point_to_frame_fraction,
    frame_fraction_to_desktop,
    frame_has_logical_span,
    frame_point_to_desktop,
    resolve_click_target,
)
from local_operator.computer_use.tool import (
    _bound_command_frame,
    _command_zoom_crop,
    _remap_action_for_dispatch,
)
from tests.computer_use.conftest import MockComputerHostServer, make_tiny_png_b64
from tests.unit.computer_use.test_command_op import _command_env, _wire_paths

APP_A = "com.example.Notes"


def _pointer_action_kinds() -> dict[str, dict[str, Any]]:
    """One valid minimal payload per pointer action kind (legacy coordinates only)."""
    return {
        "click": {"kind": "click", "x": 10, "y": 20},
        "double_click": {"kind": "double_click", "x": 10, "y": 20},
        "triple_click": {"kind": "triple_click", "x": 10, "y": 20},
        "hover": {"kind": "hover", "x": 10, "y": 20},
        "mouse_down": {"kind": "mouse_down", "x": 10, "y": 20},
        "mouse_up": {"kind": "mouse_up", "x": 10, "y": 20},
        "scroll": {"kind": "scroll", "x": 10, "y": 20, "delta_y": -3},
    }


# ---------------------------------------------------------------------------
# Protocol: normalized (u, v) fields, validation, legacy wire identity
# ---------------------------------------------------------------------------


def test_every_pointer_kind_accepts_u_v_and_legacy_wire_is_byte_identical() -> None:
    for kind, base in _pointer_action_kinds().items():
        legacy = validate_action(base)
        legacy_payload = legacy.model_dump(mode="json", exclude_none=True)
        assert "u" not in legacy_payload and "v" not in legacy_payload

        with_uv = validate_action({**base, "u": 0.5123456789, "v": 0.9876543211})
        uv_payload = with_uv.model_dump(mode="json", exclude_none=True)
        assert uv_payload.pop("u") == 0.5123456789
        assert uv_payload.pop("v") == 0.9876543211
        # Removing the additive keys yields the exact legacy payload.
        assert uv_payload == legacy_payload, kind

    # Golden legacy vector: canonical JSON bytes pinned (no normalized keys).
    click = validate_action(
        {"kind": "click", "observation_id": "obs-1", "frame_id": "f-1", "x": 10, "y": 20}
    )
    canonical = json.dumps(
        click.model_dump(mode="json", exclude_none=True),
        sort_keys=True,
        separators=(",", ":"),
    )
    assert canonical == (
        '{"button":"left","frame_id":"f-1","kind":"click","observation_id":"obs-1","x":10,"y":20}'
    )
    assert encode_strict_json(click.model_dump(mode="json", exclude_none=True))


def test_drag_and_waypoints_carry_normalized_targets() -> None:
    drag = validate_action(
        {
            "kind": "drag",
            "start_x": 10,
            "start_y": 20,
            "end_x": 100,
            "end_y": 120,
            "start_u": 0.0125,
            "start_v": 0.025,
            "end_u": 0.125,
            "end_v": 0.15,
            "waypoints": [{"x": 50, "y": 60, "u": 0.0625, "v": 0.075}],
        }
    )
    assert isinstance(drag, DragAction)
    assert (drag.start_u, drag.start_v, drag.end_u, drag.end_v) == (
        0.0125,
        0.025,
        0.125,
        0.15,
    )
    assert drag.waypoints == [Point(x=50, y=60, u=0.0625, v=0.075)]
    assert action_has_normalized_targets(drag) is True

    # Legacy drag (no fractions anywhere) is untouched and byte-identical.
    legacy_drag = validate_action(
        {
            "kind": "drag",
            "start_x": 10,
            "start_y": 20,
            "end_x": 100,
            "end_y": 120,
            "waypoints": [{"x": 50, "y": 60}],
        }
    )
    assert action_has_normalized_targets(legacy_drag) is False
    assert isinstance(legacy_drag, DragAction)
    assert legacy_drag.waypoints == [Point(x=50, y=60)]
    assert "u" not in legacy_drag.model_dump(mode="json", exclude_none=True)["waypoints"][0]


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "click", "x": 1, "y": 2, "u": 0.5},  # lone u
        {"kind": "click", "x": 1, "y": 2, "v": 0.5},  # lone v
        {"kind": "click", "x": 1, "y": 2, "u": 1.2, "v": 0.5},  # out of range
        {"kind": "click", "x": 1, "y": 2, "u": 0.5, "v": -0.1},
        {"kind": "click", "x": 1, "y": 2, "u": True, "v": 0.5},  # bool is not a fraction
        {"kind": "click", "x": 1, "y": 2, "u": "0.5", "v": 0.5},
        {"kind": "click", "x": 1, "y": 2, "u": float("nan"), "v": 0.5},
        {"kind": "scroll", "x": 1, "y": 2, "delta_y": -1, "u": 0.5},
        {
            "kind": "drag",
            "start_x": 1,
            "start_y": 2,
            "end_x": 3,
            "end_y": 4,
            "start_u": 0.5,
        },
        {
            "kind": "drag",
            "start_x": 1,
            "start_y": 2,
            "end_x": 3,
            "end_y": 4,
            "end_u": 0.5,
            "end_v": 1.5,
        },
        {
            "kind": "drag",
            "start_x": 1,
            "start_y": 2,
            "end_x": 3,
            "end_y": 4,
            "waypoints": [{"x": 5, "y": 6, "u": 0.5}],
        },
    ],
)
def test_malformed_normalized_targets_are_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(Exception):
        validate_action(bad)


def test_model_copy_bypass_is_revalidated_for_observation() -> None:
    observation = Observation(
        observation_id="obs-1",
        mode="window_screenshot",
        frame=Frame(
            frame_id="f-1",
            geometry=FrameGeometry(
                native=CoordinateSpace(width=1600, height=1000),
                model_visible=CoordinateSpace(width=800, height=500),
            ),
        ),
    )
    click = validate_action({"kind": "click", "frame_id": "f-1", "x": 10, "y": 20})
    validate_action_for_observation(click, observation)
    # model_construct skips validation entirely; validate_action_for_observation re-checks.
    fields = click.model_dump(mode="python")
    lone = ClickAction.model_construct(**{**fields, "u": 0.5, "v": None})
    with pytest.raises(ValueError, match="requires both"):
        validate_action_for_observation(lone, observation)
    out_of_range = ClickAction.model_construct(**{**fields, "u": 0.5, "v": 1.5})
    with pytest.raises(ValueError):
        validate_action_for_observation(out_of_range, observation)
    fine = ClickAction.model_construct(**{**fields, "u": 0.5, "v": 0.5})
    validate_action_for_observation(fine, observation)


def test_observe_scale_matches_companion_unit_range() -> None:
    # The companion only honours 0 < scale <= 1; reject values it would ignore.
    assert ObserveParams.model_validate({"mode": "screenshot", "scale": 1.0}).scale == 1.0
    assert ObserveParams.model_validate({"mode": "screenshot", "scale": 0.5}).scale == 0.5
    with pytest.raises(Exception):
        ObserveParams.model_validate({"mode": "screenshot", "scale": 1.5})


# ---------------------------------------------------------------------------
# Protocol: remap identity for normalized actions, helpers
# ---------------------------------------------------------------------------


def test_remap_action_for_host_space_is_identity_when_u_v_present() -> None:
    action = validate_action(
        {
            "kind": "click",
            "observation_id": "obs-1",
            "frame_id": "f-1",
            "x": 500,
            "y": 300,
            "u": 0.625012345,
            "v": 0.750098765,
        }
    )
    remapped = remap_action_for_host_space(action, model_size=(1024, 662), host_size=(1280, 827))
    assert remapped is action
    assert isinstance(remapped, ClickAction)
    assert remapped.u == 0.625012345 and remapped.x == 500

    drag = validate_action(
        {
            "kind": "drag",
            "start_x": 10,
            "start_y": 20,
            "end_x": 100,
            "end_y": 120,
            "start_u": 0.1,
            "start_v": 0.2,
            "end_u": 0.3,
            "end_v": 0.4,
            "waypoints": [{"x": 50, "y": 60, "u": 0.25, "v": 0.3}],
        }
    )
    assert remap_action_for_host_space(drag, model_size=(1024, 662), host_size=(1280, 827)) is drag
    # A waypoint-only normalized drag keeps its fractional waypoint and remaps
    # the integer-only endpoints (mixed components are remapped independently).
    waypoint_only = validate_action(
        {
            "kind": "drag",
            "start_x": 10,
            "start_y": 20,
            "end_x": 100,
            "end_y": 120,
            "waypoints": [{"x": 50, "y": 60, "u": 0.25, "v": 0.3}],
        }
    )
    mixed = remap_action_for_host_space(
        waypoint_only, model_size=(800, 500), host_size=(1600, 1000)
    )
    assert isinstance(mixed, DragAction)
    assert (mixed.start_x, mixed.start_y, mixed.end_x, mixed.end_y) == (20, 40, 200, 240)
    assert mixed.waypoints == [Point(x=50, y=60, u=0.25, v=0.3)]

    # Fraction endpoints + integer-only waypoint: only the waypoint is remapped.
    mixed_drag = validate_action(
        {
            "kind": "drag",
            "start_x": 10,
            "start_y": 20,
            "end_x": 100,
            "end_y": 120,
            "start_u": 0.1,
            "start_v": 0.2,
            "end_u": 0.3,
            "end_v": 0.4,
            "waypoints": [{"x": 50, "y": 60}, {"x": 70, "y": 80, "u": 0.7, "v": 0.8}],
        }
    )
    remapped_mixed = remap_action_for_host_space(
        mixed_drag, model_size=(800, 500), host_size=(1600, 1000)
    )
    assert isinstance(remapped_mixed, DragAction)
    assert (
        remapped_mixed.start_x,
        remapped_mixed.start_y,
        remapped_mixed.end_x,
        remapped_mixed.end_y,
    ) == (10, 20, 100, 120)
    assert (
        remapped_mixed.start_u,
        remapped_mixed.start_v,
        remapped_mixed.end_u,
        remapped_mixed.end_v,
    ) == (0.1, 0.2, 0.3, 0.4)
    assert remapped_mixed.waypoints == [
        Point(x=100, y=120),
        Point(x=70, y=80, u=0.7, v=0.8),
    ]


def test_legacy_remap_is_still_the_locked_integer_rule() -> None:
    legacy = validate_action(
        {"kind": "click", "observation_id": "obs-1", "frame_id": "f-1", "x": 400, "y": 250}
    )
    remapped = remap_action_for_host_space(legacy, model_size=(800, 500), host_size=(1600, 1000))
    assert isinstance(remapped, ClickAction)
    assert (remapped.x, remapped.y) == (800, 500)
    assert (remapped.x, remapped.y) == (
        map_model_visible_axis(400, 800, 1600),
        map_model_visible_axis(250, 500, 1000),
    )


def test_clear_and_strip_normalized_targets() -> None:
    action = validate_action(
        {
            "kind": "drag",
            "start_x": 10,
            "start_y": 20,
            "end_x": 100,
            "end_y": 120,
            "start_u": 0.1,
            "start_v": 0.2,
            "end_u": 0.3,
            "end_v": 0.4,
            "waypoints": [{"x": 50, "y": 60, "u": 0.25, "v": 0.3}],
        }
    )
    cleared = clear_normalized_targets(action)
    assert action_has_normalized_targets(cleared) is False
    assert isinstance(cleared, DragAction)
    assert cleared.waypoints == [Point(x=50, y=60)]
    assert (cleared.start_x, cleared.start_y, cleared.end_x, cleared.end_y) == (10, 20, 100, 120)

    payload = action.model_dump(mode="json", exclude_none=True)
    stripped = strip_normalized_targets_payload(payload)
    assert not any(k in stripped for k in ("start_u", "start_v", "end_u", "end_v"))
    assert stripped["waypoints"] == [{"x": 50, "y": 60}]
    assert stripped["end_x"] == 100


# ---------------------------------------------------------------------------
# Targeting: fraction math across scales, offsets, crops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0])
def test_fraction_mapping_scales_negative_origin_and_window_offset(scale: float) -> None:
    base_x, base_y, w, h = -1440.0, 120.0, 1232.0, 768.0
    nat_w, nat_h = round(w * scale), round(h * scale)
    geometry = FrameGeometry(
        native=CoordinateSpace(width=nat_w, height=nat_h),
        model_visible=CoordinateSpace(width=1024, height=638),
        capture_bounds=Rect(x=base_x, y=base_y, width=w, height=h),
    )
    # u = 0 / v = 0 land on the centre of the first device pixel.
    first = frame_fraction_to_desktop(geometry, 0.0, 0.0)
    assert first == pytest.approx((base_x + 0.5 * w / nat_w, base_y + 0.5 * h / nat_h), abs=1e-9)
    # u = 1 / v = 1 land on the centre of the last device pixel.
    last = frame_fraction_to_desktop(geometry, 1.0, 1.0)
    assert last == pytest.approx(
        (
            base_x + (1.0 - 0.5 / nat_w) * w,
            base_y + (1.0 - 0.5 / nat_h) * h,
        ),
        abs=1e-9,
    )
    # Interior mapping is exactly linear in floating point (no integer rounding).
    mid = frame_fraction_to_desktop(geometry, 0.25, 0.75)
    assert mid == pytest.approx((base_x + 0.25 * w, base_y + 0.75 * h), abs=1e-12)

    assert frame_fraction_to_desktop(geometry, -0.001, 0.5) is None
    assert frame_fraction_to_desktop(geometry, 0.5, 1.001) is None
    assert frame_fraction_to_desktop(geometry, float("nan"), 0.5) is None
    assert frame_fraction_to_desktop(geometry, float("inf"), 0.5) is None
    assert frame_fraction_to_desktop(geometry, True, 0.5) is None
    assert frame_fraction_to_desktop(None, 0.5, 0.5) is None


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0])
def test_every_native_pixel_centre_roundtrips_through_fraction_exactly(scale: float) -> None:
    base_x, base_y, w, h = 160.0, -40.0, 1232.0, 768.0
    nat_w, nat_h = round(w * scale), round(h * scale)
    geometry = FrameGeometry(
        native=CoordinateSpace(width=nat_w, height=nat_h),
        model_visible=CoordinateSpace(width=1024, height=638),
        capture_bounds=Rect(x=base_x, y=base_y, width=w, height=h),
    )
    # Every device-pixel centre on both axes round-trips: centre -> u -> desktop.
    for p in list(range(0, nat_w)) + list(range(0, nat_h)):
        if p < nat_w:
            desktop_x = base_x + (p + 0.5) * w / nat_w
            desktop_y = base_y + 0.5 * h / nat_h
            expected_u = (p + 0.5) / nat_w
        else:
            q = p - nat_w
            desktop_x = base_x + 0.5 * w / nat_w
            desktop_y = base_y + (q + 0.5) * h / nat_h
            expected_u = (q + 0.5) / nat_h
        frac = desktop_point_to_frame_fraction(geometry, desktop_x, desktop_y)
        assert frac is not None
        assert frac[0 if p < nat_w else 1] == pytest.approx(expected_u, abs=1e-12)
        back = frame_fraction_to_desktop(geometry, frac[0], frac[1])
        assert back is not None
        assert back[0] == pytest.approx(desktop_x, abs=1e-9)
        assert back[1] == pytest.approx(desktop_y, abs=1e-9)

    # A one-device-pixel drag step is expressible and differs by exactly one native pixel.
    start = frame_fraction_to_desktop(geometry, 0.5, 0.5)
    end = frame_fraction_to_desktop(geometry, 0.5 + 1.0 / nat_w, 0.5 + 1.0 / nat_h)
    assert start is not None and end is not None
    assert end[0] - start[0] == pytest.approx(w / nat_w, abs=1e-9)
    assert end[1] - start[1] == pytest.approx(h / nat_h, abs=1e-9)


def test_crop_offsets_and_capture_bounds_drive_fraction_mapping() -> None:
    geometry = FrameGeometry(
        native=CoordinateSpace(width=800, height=400),
        model_visible=CoordinateSpace(width=400, height=200),
        capture_bounds=Rect(x=300.0, y=180.0, width=400.0, height=200.0),
        crop_rect=Rect(x=300.0, y=180.0, width=400.0, height=200.0),
    )
    assert frame_fraction_to_desktop(geometry, 0.5, 0.5) == pytest.approx((500.0, 280.0))
    assert frame_fraction_to_desktop(geometry, 0.0, 0.0) == pytest.approx(
        (300.0 + 0.5 * 400.0 / 800.0, 180.0 + 0.5 * 200.0 / 400.0)
    )
    assert desktop_point_to_frame_fraction(geometry, 500.0, 280.0) == pytest.approx((0.5, 0.5))
    # Outside the cropped capture span never maps onto a different pixel.
    assert desktop_point_to_frame_fraction(geometry, 299.0, 280.0) is None
    assert desktop_point_to_frame_fraction(geometry, 701.0, 280.0) is None
    assert desktop_point_to_frame_fraction(geometry, 500.0, 179.0) is None


def test_ax_ref_click_lands_at_element_center_with_u_v_not_quantised_pixel() -> None:
    # Negative-origin secondary display, 2x retina: logical 1728x1117 at (-1728, -120).
    geometry = FrameGeometry(
        native=CoordinateSpace(width=3456, height=2234),
        model_visible=CoordinateSpace(width=1024, height=662),
        capture_bounds=Rect(x=-1728.0, y=-120.0, width=1728.0, height=1117.0),
    )
    tree = Tree(
        kind="full",
        nodes=(
            Node(
                ref="e75",
                role="AXButton",
                name="Play",
                bounds=Rect(x=-1500.0, y=200.0, width=115.0, height=41.0),
                actions=("AXPress",),
            ),
        ),
    )
    target = AxTarget(
        ref="e75",
        role="AXButton",
        name="Play",
        bounds=Rect(x=-1500.0, y=200.0, width=115.0, height=41.0),
        press_op="press",
        activates=True,
        matched="ref",
    )
    center = target.center
    action, record = resolve_click_target(
        {"kind": "click", "ref": "e75", "observation_id": "obs-1", "frame_id": "f-1"},
        tree=tree,
        geometry=geometry,
    )
    assert record is not None and record["source"] == "element_ref"
    # Legacy integer fields stay for receipts.
    assert isinstance(action["x"], int) and isinstance(action["y"], int)
    # Fractional dispatch is the exact element centre.
    assert (action["u"], action["v"]) == pytest.approx(
        ((center[0] + 1728.0) / 1728.0, (center[1] + 120.0) / 1117.0), abs=1e-15
    )
    landed = frame_fraction_to_desktop(geometry, action["u"], action["v"])
    assert landed == pytest.approx(center, abs=1e-9)
    # The legacy quantised pixel path is measurably off the exact centre.
    legacy_landing = frame_point_to_desktop(geometry, float(action["x"]), float(action["y"]))
    assert legacy_landing is not None
    assert abs(legacy_landing[0] - center[0]) > 0.05
    assert record["frame_fraction"] == [action["u"], action["v"]]


def test_ax_near_snap_emits_center_u_v_and_contained_point_keeps_planner_fractions() -> None:
    geometry = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
        capture_bounds=Rect(x=0.0, y=0.0, width=800.0, height=500.0),
    )
    button = Node(
        ref="e2",
        role="AXButton",
        name="Save",
        bounds=Rect(x=100.0, y=60.0, width=80.0, height=32.0),
        actions=("AXPress",),
    )
    tree = Tree(kind="full", nodes=(button,))

    # Planner point 2 pt above the button, with its own normalized fractions.
    near_x, near_y = 119, 57
    near_u, near_v = 119.5123 / 800.0, 57.5123 / 500.0
    action, record = resolve_click_target(
        {
            "kind": "click",
            "x": near_x,
            "y": near_y,
            "u": near_u,
            "v": near_v,
            "observation_id": "obs-1",
            "frame_id": "f-1",
        },
        tree=tree,
        geometry=geometry,
    )
    assert record is not None and record["source"] == "ax_snap"
    # The snap dispatches the button centre as unit fractions.
    assert frame_fraction_to_desktop(geometry, action["u"], action["v"]) == pytest.approx(
        (140.0, 76.0), abs=1e-9
    )

    # A point contained in the button is never relocated: planner fractions survive.
    contained, contained_record = resolve_click_target(
        {
            "kind": "click",
            "x": 138,
            "y": 75,
            "u": 0.17625,
            "v": 0.15625,
            "observation_id": "obs-1",
            "frame_id": "f-1",
        },
        tree=tree,
        geometry=geometry,
    )
    assert contained_record is not None and contained_record["source"] == "point"
    assert (contained["u"], contained["v"]) == (0.17625, 0.15625)
    assert contained_record["frame_fraction"] == [0.17625, 0.15625]


# ---------------------------------------------------------------------------
# System 1: command projection keeps full float precision + drag suggestions
# ---------------------------------------------------------------------------


def _project(raw: dict[str, Any], geometry: FrameGeometry) -> dict[str, Any]:
    kind = str(raw["kind"])
    return _project_command_action(
        raw,
        declared_fields=_action_field_map().get(kind, frozenset()),
        visible_size=(geometry.model_visible.width, geometry.model_visible.height),
        observation_id="obs-1",
        frame_id="frame-1",
        max_duration_ms=5_000,
    )


def test_command_projection_emits_unquantised_u_v_alongside_legacy_ints() -> None:
    geometry = FrameGeometry(
        native=CoordinateSpace(width=2048, height=1324),
        model_visible=CoordinateSpace(width=1024, height=662),
    )
    frac_x, frac_y = 0.512345678901, 0.123456789012
    click = _project({"kind": "click", "x": frac_x, "y": frac_y}, geometry)
    assert click["u"] == frac_x and click["v"] == frac_y
    assert (click["x"], click["y"]) == (
        round(frac_x * 1023),
        round(frac_y * 661),
    )
    assert click["observation_id"] == "obs-1" and click["frame_id"] == "frame-1"

    drag = _project(
        {
            "kind": "drag",
            "start_x": 0.10000123,
            "start_y": 0.20000456,
            "end_x": 0.50000789,
            "end_y": 0.60000987,
            "waypoints": [{"x": 0.30000333, "y": 0.40000444}],
        },
        geometry,
    )
    assert (drag["start_u"], drag["start_v"]) == (0.10000123, 0.20000456)
    assert (drag["end_u"], drag["end_v"]) == (0.50000789, 0.60000987)
    assert drag["waypoints"] == [
        {
            "x": round(0.30000333 * 1023),
            "y": round(0.40000444 * 661),
            "u": 0.30000333,
            "v": 0.40000444,
        }
    ]

    scroll = _project(
        {"kind": "scroll", "x": 0.25, "y": 0.75, "delta_x": 0, "delta_y": -3}, geometry
    )
    assert (scroll["u"], scroll["v"]) == (0.25, 0.75)
    assert (scroll["x"], scroll["y"]) == (round(0.25 * 1023), round(0.75 * 661))

    hover = _project({"kind": "hover", "x": 0.125, "y": 0.875}, geometry)
    assert (hover["u"], hover["v"]) == (0.125, 0.875)


def test_command_zoom_action_projection_and_validation() -> None:
    geometry = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
    )
    zoom = _project(
        {"kind": "zoom", "x": 0.123456, "y": 0.2, "width": 0.3, "height": 0.4}, geometry
    )
    assert zoom == {
        "kind": "zoom",
        "x": 0.123456,
        "y": 0.2,
        "width": 0.3,
        "height": 0.4,
    }
    assert _project({"kind": "zoom", "reset": True}, geometry) == {
        "kind": "zoom",
        "reset": True,
    }
    # Region clamped inside the screenshot.
    clamped = _project({"kind": "zoom", "x": 0.9, "y": 0.9, "width": 0.5, "height": 0.5}, geometry)
    assert clamped["width"] == pytest.approx(0.1)
    assert clamped["height"] == pytest.approx(0.1)

    for bad in (
        {"kind": "zoom", "x": 0.1, "y": 0.1, "width": 0.2},
        {"kind": "zoom", "x": 0.1, "y": 0.1, "width": 0.0, "height": 0.2},
        {"kind": "zoom", "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2, "extra": 1},
        {"kind": "zoom", "reset": True, "x": 0.1},
        {"kind": "zoom", "x": -0.1, "y": 0.1, "width": 0.2, "height": 0.2},
        {"kind": "zoom", "reset": "yes"},
    ):
        with pytest.raises(ValueError):
            _project(bad, geometry)


def _grounding(
    box: tuple[float, float, float, float], frame_point: tuple[int, int]
) -> VisualGroundingResult:
    top, bottom, left, right = box
    return VisualGroundingResult(
        found=True,
        present_confidence=0.99,
        normalized_box=NormalizedBox(top=top, bottom=bottom, left=left, right=right),
        frame_point=frame_point,
        screen_point=frame_point,
    )


def test_drag_suggestions_emit_u_v_from_normalized_boxes() -> None:
    start = _grounding((0.40, 0.50, 0.10, 0.20), (120, 225))
    end = _grounding((0.40, 0.50, 0.60, 0.70), (520, 225))
    action = suggested_drag_action(
        start,
        end,
        observation_id="obs-1",
        frame_id="frame-1",
        waypoints=[{"x": 300, "y": 225, "u": 0.3, "v": 0.45}],
    )
    assert action is not None
    assert (action["start_x"], action["start_y"]) == (120, 225)
    assert (action["end_x"], action["end_y"]) == (520, 225)
    assert (action["start_u"], action["start_v"]) == pytest.approx((0.15, 0.45))
    assert (action["end_u"], action["end_v"]) == pytest.approx((0.65, 0.45))
    assert action["waypoints"] == [{"x": 300, "y": 225, "u": 0.3, "v": 0.45}]

    marquee = suggested_marquee_drag_action(
        _grounding((0.1, 0.3, 0.2, 0.6), (160, 150)),
        observation_id="obs-1",
        frame_id="frame-1",
        frame_geometry=FrameGeometry(
            native=CoordinateSpace(width=1600, height=1000),
            model_visible=CoordinateSpace(width=800, height=500),
        ),
    )
    assert marquee is not None
    assert (marquee["start_x"], marquee["start_y"], marquee["end_x"], marquee["end_y"]) == (
        round(0.2 * 799),
        round(0.1 * 499),
        round(0.6 * 799),
        round(0.3 * 499),
    )
    assert (marquee["start_u"], marquee["start_v"]) == pytest.approx((0.2, 0.1))
    assert (marquee["end_u"], marquee["end_v"]) == pytest.approx((0.6, 0.3))


# ---------------------------------------------------------------------------
# Backend capability gate: legacy hosts never see u/v
# ---------------------------------------------------------------------------


def test_serialize_action_for_host_keeps_uv_only_for_capable_hosts() -> None:
    click = ClickAction(
        observation_id="obs-1", frame_id="f-1", x=10, y=20, u=0.123456789, v=0.987654321
    )
    drag = DragAction(
        observation_id="obs-1",
        frame_id="f-1",
        start_x=1,
        start_y=2,
        end_x=3,
        end_y=4,
        start_u=0.1,
        start_v=0.2,
        end_u=0.3,
        end_v=0.4,
        waypoints=[Point(x=5, y=6, u=0.25, v=0.3)],
    )
    capable = {"normalized_points", "drag_waypoints"}
    with_uv = _serialize_action_for_host(click, capabilities=capable)
    assert (with_uv["u"], with_uv["v"]) == (0.123456789, 0.987654321)
    drag_with_uv = _serialize_action_for_host(drag, capabilities=capable)
    assert drag_with_uv["start_u"] == 0.1 and drag_with_uv["waypoints"][0]["u"] == 0.25

    legacy_caps = {"drag_waypoints"}
    without_uv = _serialize_action_for_host(click, capabilities=legacy_caps)
    assert "u" not in without_uv and "v" not in without_uv
    assert (without_uv["x"], without_uv["y"]) == (10, 20)
    drag_without = _serialize_action_for_host(drag, capabilities=legacy_caps)
    for key in ("start_u", "start_v", "end_u", "end_v"):
        assert key not in drag_without
    assert drag_without["waypoints"] == [{"x": 5, "y": 6}]

    # Unknown capabilities (None) keep the additive keys (pre-capability default).
    assert "u" in _serialize_action_for_host(click)


def test_strip_normalized_request_params_act_and_batch() -> None:
    click_payload = {
        "kind": "click",
        "x": 10,
        "y": 20,
        "u": 0.5,
        "v": 0.25,
        "observation_id": "obs-1",
        "frame_id": "f-1",
    }
    act_params = {"action": click_payload, "settle": "change"}
    stripped_act = _strip_normalized_request_params("/act", act_params)
    assert "u" not in stripped_act["action"] and "v" not in stripped_act["action"]
    assert stripped_act["action"]["x"] == 10
    assert stripped_act["settle"] == "change"

    batch_params = {
        "actions": [
            click_payload,
            {
                "kind": "drag",
                "start_x": 1,
                "start_y": 2,
                "end_x": 3,
                "end_y": 4,
                "start_u": 0.1,
                "start_v": 0.2,
                "waypoints": [{"x": 5, "y": 6, "u": 0.25, "v": 0.3}],
            },
        ],
        "settle": "change",
    }
    stripped_batch = _strip_normalized_request_params("/batch", batch_params)
    assert "u" not in stripped_batch["actions"][0]
    assert "start_u" not in stripped_batch["actions"][1]
    assert stripped_batch["actions"][1]["waypoints"] == [{"x": 5, "y": 6}]

    # No normalized keys -> the same mapping object is returned untouched.
    plain = {"action": {"kind": "click", "x": 1, "y": 2}}
    assert _strip_normalized_request_params("/act", plain) is plain
    observe = {"mode": "screenshot", "u": 0.5}
    assert _strip_normalized_request_params("/observe", observe) is observe


@pytest.mark.asyncio
async def test_legacy_host_never_receives_unknown_u_v_keys(tmp_path: Path) -> None:
    root = tmp_path / "lt"
    root.mkdir(parents=True, exist_ok=True)
    host = MockComputerHostServer(root)
    try:
        # Model an older companion: every capability except normalized_points.
        host.advertised_capabilities = sorted(
            cap for cap in host.advertised_capabilities if cap != NORMALIZED_POINTS_CAPABILITY
        )
        host.publish_state()
        action = ClickAction(
            observation_id="obs-1", frame_id="f-1", x=10, y=20, u=0.123456789, v=0.625
        )
        async with ComputerHostClient(root, verify_codesign=False) as client:
            await client.act(action=action, session_id="sess-legacy-uv", timeout_s=5.0)
        acts = _wire_paths(host, "/act")
        assert len(acts) == 1
        wire_action = acts[0]["envelope"]["params"]["action"]
        assert "u" not in wire_action and "v" not in wire_action
        assert (wire_action["x"], wire_action["y"]) == (10, 20)
    finally:
        host.close()

    # Capable host: the fractions are forwarded untouched.
    root2 = tmp_path / "cap"
    root2.mkdir(parents=True, exist_ok=True)
    host2 = MockComputerHostServer(root2)
    try:
        action = ClickAction(
            observation_id="obs-1", frame_id="f-1", x=10, y=20, u=0.123456789, v=0.625
        )
        async with ComputerHostClient(root2, verify_codesign=False) as client:
            await client.act(action=action, session_id="sess-cap-uv", timeout_s=5.0)
        wire_action = _wire_paths(host2, "/act")[0]["envelope"]["params"]["action"]
        assert (wire_action["u"], wire_action["v"]) == (0.123456789, 0.625)
    finally:
        host2.close()


# ---------------------------------------------------------------------------
# Tool dispatch remap: identity for capable hosts, legacy int fallback otherwise
# ---------------------------------------------------------------------------


class _CapsClient:
    def __init__(self, capabilities: list[str]) -> None:
        self.capabilities = capabilities


class _FakeController:
    def __init__(self, capabilities: list[str], host_size: tuple[int, int]) -> None:
        self.client = _CapsClient(capabilities)
        self._host_size = host_size

    def get_host_model_visible(self, observation_id: str, frame_id: str) -> tuple[int, int]:
        return self._host_size

    def get_cached_frame(self, observation_id: str) -> Any:
        return None


def _obs_with_model_visible(width: int, height: int) -> Observation:
    return Observation(
        observation_id="obs-1",
        mode="window_screenshot",
        frame=Frame(
            frame_id="f-1",
            geometry=FrameGeometry(
                native=CoordinateSpace(width=width * 2, height=height * 2),
                model_visible=CoordinateSpace(width=width, height=height),
            ),
        ),
    )


def test_remap_action_for_dispatch_identity_when_host_has_normalized_points() -> None:
    controller = _FakeController([NORMALIZED_POINTS_CAPABILITY], host_size=(1280, 827))
    action = validate_action(
        {
            "kind": "click",
            "observation_id": "obs-1",
            "frame_id": "f-1",
            "x": 500,
            "y": 300,
            "u": 0.48828125,
            "v": 0.453125,
        }
    )
    dispatched = _remap_action_for_dispatch(
        cast(Any, controller), action, _obs_with_model_visible(1024, 662)
    )
    assert dispatched is action
    assert isinstance(dispatched, ClickAction)
    assert (dispatched.x, dispatched.y, dispatched.u, dispatched.v) == (
        500,
        300,
        0.48828125,
        0.453125,
    )


def test_remap_action_for_dispatch_degrades_to_remapped_ints_without_capability() -> None:
    controller = _FakeController(["drag_waypoints"], host_size=(1280, 827))
    action = validate_action(
        {
            "kind": "click",
            "observation_id": "obs-1",
            "frame_id": "f-1",
            "x": 500,
            "y": 300,
            "u": 0.48828125,
            "v": 0.453125,
        }
    )
    dispatched = _remap_action_for_dispatch(
        cast(Any, controller), action, _obs_with_model_visible(1024, 662)
    )
    assert action_has_normalized_targets(dispatched) is False
    assert isinstance(dispatched, ClickAction)
    # Legacy integer remap (model_visible 1024x662 -> host 1280x827).
    assert dispatched.x == map_model_visible_axis(500, 1024, 1280)
    assert dispatched.y == map_model_visible_axis(300, 662, 827)


def test_remap_action_for_dispatch_remaps_mixed_drag_legacy_waypoint() -> None:
    controller = _FakeController([NORMALIZED_POINTS_CAPABILITY], host_size=(1280, 827))
    drag = validate_action(
        {
            "kind": "drag",
            "observation_id": "obs-1",
            "frame_id": "f-1",
            "start_x": 100,
            "start_y": 100,
            "end_x": 200,
            "end_y": 200,
            "start_u": 0.1,
            "start_v": 0.2,
            "end_u": 0.3,
            "end_v": 0.4,
            "waypoints": [{"x": 50, "y": 60}],
        }
    )
    dispatched = _remap_action_for_dispatch(
        cast(Any, controller), drag, _obs_with_model_visible(1024, 662)
    )
    assert isinstance(dispatched, DragAction)
    # Fractions stay un-quantised; the integer-only waypoint is remapped once.
    assert (dispatched.start_u, dispatched.start_v, dispatched.end_u, dispatched.end_v) == (
        0.1,
        0.2,
        0.3,
        0.4,
    )
    assert (dispatched.start_x, dispatched.start_y, dispatched.end_x, dispatched.end_y) == (
        100,
        100,
        200,
        200,
    )
    assert dispatched.waypoints == [
        Point(
            x=map_model_visible_axis(50, 1024, 1280),
            y=map_model_visible_axis(60, 662, 827),
        )
    ]


# ---------------------------------------------------------------------------
# Zoom: crop resolution + full command loop (cropped observe -> bound click)
# ---------------------------------------------------------------------------


def test_command_zoom_crop_math_and_min_size_window_clamp() -> None:
    span = (0.0, 0.0, 800.0, 500.0)
    crop = _command_zoom_crop(
        current_crop=None,
        window_span=span,
        zoom={"kind": "zoom", "x": 0.25, "y": 0.5, "width": 0.5, "height": 0.25},
    )
    assert crop is not None
    assert (crop.x, crop.y, crop.width, crop.height) == (200.0, 250.0, 400.0, 125.0)

    # Composing a second zoom uses fractions of the current crop.
    inner = _command_zoom_crop(
        current_crop=crop,
        window_span=span,
        zoom={"kind": "zoom", "x": 0.5, "y": 0.5, "width": 0.5, "height": 0.5},
    )
    assert inner is not None
    assert (inner.x, inner.y, inner.width, inner.height) == pytest.approx(
        (400.0, 312.5, 200.0, 62.5)
    )

    # Tiny region expands to the minimum crop side, staying inside the window.
    tiny = _command_zoom_crop(
        current_crop=None,
        window_span=span,
        zoom={"kind": "zoom", "x": 0.0, "y": 0.0, "width": 0.001, "height": 0.001},
    )
    assert tiny is not None
    assert tiny.width >= 32.0 and tiny.height >= 32.0
    assert tiny.x == 0.0 and tiny.y == 0.0

    # A region equal to the whole *current* view keeps the same crop (it is
    # relative to the current screenshot); an explicit reset returns to the window.
    same = _command_zoom_crop(
        current_crop=crop,
        window_span=span,
        zoom={"kind": "zoom", "x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
    )
    assert same is not None
    assert (same.x, same.y, same.width, same.height) == pytest.approx(
        (crop.x, crop.y, crop.width, crop.height)
    )
    # A full-window zoom on the unzoomed view collapses back to no crop.
    assert (
        _command_zoom_crop(
            current_crop=None,
            window_span=span,
            zoom={"kind": "zoom", "x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        )
        is None
    )
    assert (
        _command_zoom_crop(
            current_crop=crop, window_span=span, zoom={"kind": "zoom", "reset": True}
        )
        is None
    )


WINDOW_CAPTURE_BOUNDS: dict[str, Any] = {
    "x": 0.0,
    "y": 0.0,
    "width": 800.0,
    "height": 500.0,
}


@pytest.mark.asyncio
async def test_command_zoom_crops_observe_and_next_click_binds_crop_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        {
            "done": False,
            "actions": [{"kind": "zoom", "x": 0.25, "y": 0.5, "width": 0.5, "height": 0.25}],
            "note": "zoom into the timeline",
        },
        {"done": False, "actions": [{"kind": "click", "x": 0.50004, "y": 0.50004}]},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        host.default_capture_bounds = dict(WINDOW_CAPTURE_BOUNDS)
        res = await tool.execute(
            "c-zoom",
            {"op": "command", "command": "Click the exact frame on the timeline", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    steps = res.details["steps"]
    assert [row["outcome"] for row in steps] == ["zoom", "ok", "done"]
    zoom_row = steps[0]
    assert zoom_row["crop"] == {"x": 200.0, "y": 250.0, "width": 400.0, "height": 125.0}

    # Observe requests: first full window, then the zoomed crop.
    observes = _wire_paths(host, "/observe")
    shot_params = [
        req["envelope"]["params"]
        for req in observes
        if req["envelope"]["params"].get("mode") == "window_screenshot"
    ]
    assert len(shot_params) >= 2
    assert "crop" not in shot_params[0]
    assert shot_params[1]["crop"] == {"x": 200.0, "y": 250.0, "width": 400.0, "height": 125.0}
    # The planner's next round sees the cropped screenshot size.
    assert "Screenshot: 400x125 pixels" in calls[1]["user_prompt"]
    assert "zoom" in calls[0]["system_prompt"]
    assert "4 decimal" in calls[0]["system_prompt"]

    # The click is bound to the cropped frame and carries the full-precision fraction.
    batches = _wire_paths(host, "/batch")
    assert len(batches) == 1
    (click,) = batches[0]["envelope"]["params"]["actions"]
    assert click["kind"] == "click"
    assert click["frame_id"] == "frame-2"  # the cropped observation's frame
    assert click["observation_id"] == "obs-2"
    assert (click["u"], click["v"]) == (0.50004, 0.50004)
    assert (click["x"], click["y"]) == (round(0.50004 * 399), round(0.50004 * 124))

    # The cropped frame's capture_bounds is window origin + crop (200,250 400x125);
    # the fraction maps to the desktop point the planner aimed at: (400.016, 312.505).
    cropped_geometry = FrameGeometry(
        native=CoordinateSpace(width=800, height=250),
        model_visible=CoordinateSpace(width=400, height=125),
        capture_bounds=Rect(x=200.0, y=250.0, width=400.0, height=125.0),
    )
    landed = frame_fraction_to_desktop(cropped_geometry, click["u"], click["v"])
    assert landed == pytest.approx((200.0 + 0.50004 * 400.0, 250.0 + 0.50004 * 125.0), abs=1e-9)
    record = steps[1]["clicks"][0]
    assert record["frame_fraction"] == [0.50004, 0.50004]


@pytest.mark.asyncio
async def test_command_zoom_reset_returns_to_full_window_observe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        {
            "done": False,
            "actions": [{"kind": "zoom", "x": 0.25, "y": 0.5, "width": 0.5, "height": 0.25}],
        },
        {"done": False, "actions": [{"kind": "zoom", "reset": True}]},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        host.default_capture_bounds = dict(WINDOW_CAPTURE_BOUNDS)
        res = await tool.execute(
            "c-zoom-reset",
            {"op": "command", "command": "Zoom then reset", "app_id": APP_A},
            None,
            None,
            ctx,
        )
    assert res.is_error is False, res.text
    shot_params = [
        req["envelope"]["params"]
        for req in _wire_paths(host, "/observe")
        if req["envelope"]["params"].get("mode") == "window_screenshot"
    ]
    assert "crop" not in shot_params[0]
    assert shot_params[1]["crop"]["width"] == 400.0
    assert "crop" not in shot_params[2]  # reset -> full window again


@pytest.mark.asyncio
async def test_command_zoom_budget_and_mixed_plan_are_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 3 zooms in one step exceeds COMMAND_MAX_ZOOMS_PER_STEP (2).
    replies: list[Any] = [
        {
            "done": False,
            "actions": [
                {"kind": "zoom", "x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8},
                {"kind": "zoom", "x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8},
                {"kind": "zoom", "x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8},
            ],
        },
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        host.default_capture_bounds = dict(WINDOW_CAPTURE_BOUNDS)
        res = await tool.execute(
            "c-zoom-step-budget",
            {"op": "command", "command": "Zoom far", "app_id": APP_A},
            None,
            None,
            ctx,
        )
    assert res.is_error is True
    assert res.details is not None
    assert res.details["details"]["stop_reason"] == "invalid_action"
    assert f"max {COMMAND_MAX_ZOOMS_PER_STEP} per step" in res.text
    assert not _wire_paths(host, "/batch")

    # Per-command budget: 2 + 2 + 1 = 5 zooms > COMMAND_MAX_ZOOMS_PER_COMMAND (4).
    replies2: list[Any] = [
        {
            "done": False,
            "actions": [
                {"kind": "zoom", "x": 0.0, "y": 0.0, "width": 0.9, "height": 0.9},
                {"kind": "zoom", "x": 0.0, "y": 0.0, "width": 0.9, "height": 0.9},
            ],
        },
        {
            "done": False,
            "actions": [
                {"kind": "zoom", "x": 0.0, "y": 0.0, "width": 0.9, "height": 0.9},
                {"kind": "zoom", "x": 0.0, "y": 0.0, "width": 0.9, "height": 0.9},
            ],
        },
        {
            "done": False,
            "actions": [{"kind": "zoom", "x": 0.0, "y": 0.0, "width": 0.9, "height": 0.9}],
        },
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies2) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        host.default_capture_bounds = dict(WINDOW_CAPTURE_BOUNDS)
        res2 = await tool.execute(
            "c-zoom-cmd-budget",
            {"op": "command", "command": "Zoom a lot", "app_id": APP_A, "max_steps": 8},
            None,
            None,
            ctx,
        )
    assert res2.is_error is True
    assert "zoom budget exceeded" in res2.text
    assert not _wire_paths(host, "/batch")

    # Mixed zoom + click in one step is rejected (fractions would be ambiguous).
    replies3: list[Any] = [
        {
            "done": False,
            "actions": [
                {"kind": "zoom", "x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5},
                {"kind": "click", "x": 0.5, "y": 0.5},
            ],
        }
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies3) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        host.default_capture_bounds = dict(WINDOW_CAPTURE_BOUNDS)
        res3 = await tool.execute(
            "c-zoom-mixed",
            {"op": "command", "command": "Zoom and click", "app_id": APP_A},
            None,
            None,
            ctx,
        )
    assert res3.is_error is True
    assert "zoom" in res3.text and "only action" in res3.text
    assert not _wire_paths(host, "/batch")


# ---------------------------------------------------------------------------
# Caption capture_bounds + observe scale pass-through
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_command_zoom_requires_logical_capture_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The mock's default geometry carries only pixel dims (no capture_bounds):
    # a window-relative logical crop must fail closed rather than emit a crop in
    # downscaled-image pixels.
    replies: list[Any] = [
        {
            "done": False,
            "actions": [{"kind": "zoom", "x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5}],
        },
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        res = await tool.execute(
            "c-zoom-no-bounds",
            {"op": "command", "command": "Zoom in", "app_id": APP_A},
            None,
            None,
            ctx,
        )
    assert res.is_error is True
    assert res.details is not None
    assert res.details["details"]["stop_reason"] == "invalid_action"
    assert "no logical capture bounds" in res.text
    shot_obs = [
        req["envelope"]["params"]
        for req in _wire_paths(host, "/observe")
        if req["envelope"]["params"].get("mode") == "window_screenshot"
    ]
    assert len(shot_obs) == 1  # no cropped re-observe was attempted
    assert "crop" not in shot_obs[0]
    assert not _wire_paths(host, "/batch")

    # Unit-level truth table for the guard.
    pixel_only = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
    )
    with_bounds = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
        capture_bounds=Rect(x=0.0, y=0.0, width=800.0, height=500.0),
    )
    with_crop_rect = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
        crop_rect=Rect(x=0.0, y=0.0, width=400.0, height=250.0),
    )
    assert frame_has_logical_span(None) is False
    assert frame_has_logical_span(pixel_only) is False
    assert frame_has_logical_span(with_bounds) is True
    assert frame_has_logical_span(with_crop_rect) is True


@pytest.mark.asyncio
async def test_command_zoom_done_flag_is_honoured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        {
            "done": True,
            "actions": [{"kind": "zoom", "x": 0.25, "y": 0.5, "width": 0.5, "height": 0.25}],
        }
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        host.default_capture_bounds = dict(WINDOW_CAPTURE_BOUNDS)
        res = await tool.execute(
            "c-zoom-done",
            {"op": "command", "command": "Look closer and finish", "app_id": APP_A},
            None,
            None,
            ctx,
        )
    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    step = res.details["steps"][0]
    assert step["outcome"] == "zoom"
    assert step["done"] is True
    assert step["crop"] == {"x": 200.0, "y": 250.0, "width": 400.0, "height": 125.0}
    shot_obs = [
        req
        for req in _wire_paths(host, "/observe")
        if req["envelope"]["params"].get("mode") == "window_screenshot"
    ]
    assert len(shot_obs) == 1  # stopped without paying another screenshot round trip
    assert not _wire_paths(host, "/batch")


@pytest.mark.asyncio
async def test_command_explicit_scale_is_honoured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [{"done": True, "actions": []}]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        res = await tool.execute(
            "c-scale",
            {"op": "command", "command": "Just look", "app_id": APP_A, "scale": 0.5},
            None,
            None,
            ctx,
        )
    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    shot = [
        req["envelope"]["params"]
        for req in _wire_paths(host, "/observe")
        if req["envelope"]["params"].get("mode") == "window_screenshot"
    ]
    assert shot[0]["scale"] == 0.5
    # Explicit scale wins: the companion gives max_edge precedence over scale.
    assert "max_edge" not in shot[0]


def _png_bytes(width: int, height: int) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_bound_command_frame_caps_explicit_scale_and_syncs_model_visible() -> None:
    raw = _png_bytes(2000, 1250)
    geometry = FrameGeometry(
        native=CoordinateSpace(width=4000, height=2500),
        model_visible=CoordinateSpace(width=2000, height=1250),
        capture_bounds=Rect(x=50.0, y=60.0, width=4000.0, height=2500.0),
    )
    observation = Observation(
        observation_id="obs-scale",
        mode="window_screenshot",
        frame=Frame(frame_id="f-scale", mime_type="image/png", geometry=geometry),
    )
    bounded = _bound_command_frame(observation, raw, "image/png")
    assert bounded is not None
    out_obs, out_bytes, out_mime = bounded
    assert out_obs.frame is not None
    out_geometry = out_obs.frame.geometry
    assert max(out_geometry.model_visible.width, out_geometry.model_visible.height) <= 1024
    # capture_bounds (logical span) and native are unchanged: fractions stay
    # relative to the same span after the client-side downscale.
    assert out_geometry.capture_bounds == geometry.capture_bounds
    assert out_geometry.native == geometry.native
    assert out_bytes != raw
    assert out_mime in ("image/jpeg", "image/png")

    # A frame already within the cap is returned untouched (no re-encode).
    small_raw = _png_bytes(64, 40)
    small_geometry = FrameGeometry(
        native=CoordinateSpace(width=64, height=40),
        model_visible=CoordinateSpace(width=64, height=40),
        capture_bounds=Rect(x=0.0, y=0.0, width=64.0, height=40.0),
    )
    small_obs = Observation(
        observation_id="obs-small",
        mode="window_screenshot",
        frame=Frame(frame_id="f-small", mime_type="image/png", geometry=small_geometry),
    )
    unchanged = _bound_command_frame(small_obs, small_raw, "image/png")
    assert unchanged is not None
    assert unchanged[0] is small_obs
    assert unchanged[1] is small_raw


@pytest.mark.asyncio
async def test_frame_caption_includes_capture_bounds() -> None:
    from local_operator.computer_use.tool import _decode_frame_to_image_content

    png_b64 = make_tiny_png_b64(16, 10)
    frame = Frame(
        frame_id="f-cb",
        mime_type="image/png",
        data_b64=png_b64,
        geometry=FrameGeometry(
            native=CoordinateSpace(width=800, height=400),
            model_visible=CoordinateSpace(width=400, height=200),
            capture_bounds=Rect(x=100.0, y=50.0, width=400.0, height=200.0),
        ),
    )
    image, caption, geometry, _artifact = _decode_frame_to_image_content(frame)
    assert image is not None
    assert geometry is not None
    assert caption is not None
    assert "capture_bounds=100,50 400x200" in caption
    assert "model_visible=" in caption and "native=" in caption


@pytest.mark.asyncio
async def test_observe_scale_is_honoured_instead_of_silently_overridden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _command_env(tmp_path, monkeypatch, replies=[]) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        res = await tool.execute(
            "o-scale",
            {
                "op": "observe",
                "app_id": APP_A,
                "mode": "window_screenshot",
                "scale": 0.5,
            },
            None,
            None,
            ctx,
        )
        assert res.is_error is False, res.text
        observe_params = _wire_paths(host, "/observe")[0]["envelope"]["params"]
        assert observe_params["scale"] == 0.5
        # The companion gives max_edge precedence over scale: sending the default
        # edge cap would have silently ignored the explicit scale.
        assert "max_edge" not in observe_params

        # Default observe (no scale) still bounds to the model edge cap.
        res2 = await tool.execute(
            "o-default",
            {"op": "observe", "app_id": APP_A, "mode": "window_screenshot"},
            None,
            None,
            ctx,
        )
        assert res2.is_error is False, res2.text
        default_params = _wire_paths(host, "/observe")[1]["envelope"]["params"]
        assert isinstance(default_params.get("max_edge"), int)
        assert "scale" not in default_params

        # scale > 1 is rejected like the companion ignores it.
        res3 = await tool.execute(
            "o-scale-big",
            {
                "op": "observe",
                "app_id": APP_A,
                "mode": "window_screenshot",
                "scale": 1.5,
            },
            None,
            None,
            ctx,
        )
        assert res3.is_error is True
