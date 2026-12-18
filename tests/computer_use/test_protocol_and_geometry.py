"""Contract tests for proto: 1 wire protocol, FrameGeometry, and key canonicalization."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from local_operator.computer_use.protocol import (
    AxAction,
    ClickAction,
    CoordinateSpace,
    DragAction,
    Frame,
    FrameGeometry,
    KeyAction,
    Node,
    Observation,
    PasteTextAction,
    ScrollAction,
    Target,
    Tree,
    WaitUntilAction,
    apply_tree_diff,
    canonical_computer_key,
    decode_strict_json,
    map_model_visible_axis,
    parse_health_bytes,
    parse_request_bytes,
    parse_response_bytes,
    validate_action,
    validate_action_for_observation,
)


def test_frame_geometry_golden_vector() -> None:
    """Exact endpoint mapping rule matching evaluation/protocol.py."""
    geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
    )
    assert geom.map_point(0, 0) == (0, 0)
    assert geom.map_point(400, 250) == (800, 500)
    assert geom.map_point(798, 498) == (1596, 996)
    # Critical golden corner: mv - 1 -> nat - 1 (NOT floor(799*1600/800) = 1598!)
    assert geom.map_point(799, 499) == (1599, 999)


def test_frame_geometry_rejects_out_of_bounds_and_bools() -> None:
    geom = FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000),
        model_visible=CoordinateSpace(width=800, height=500),
    )
    for bad_x, bad_y in [(-1, 0), (0, -1), (800, 0), (0, 500), (999, 999)]:
        with pytest.raises(ValueError, match="out of bounds"):
            geom.map_point(bad_x, bad_y)
    with pytest.raises((TypeError, ValueError)):
        map_model_visible_axis(True, 800, 1600)


def test_canonical_keys_accept_standard_and_reject_cmd_command() -> None:
    assert canonical_computer_key("META") == "meta"
    assert canonical_computer_key("Ctrl") == "ctrl"
    assert canonical_computer_key("Return") == "enter"
    assert canonical_computer_key("Escape") == "esc"
    assert canonical_computer_key("F12") == "f12"
    assert canonical_computer_key("a") == "a"
    assert canonical_computer_key(" ") == "space"

    # Must strictly reject cmd / command (ambiguous across OSes)
    for forbidden in ("cmd", "CMD", "command", "Command"):
        with pytest.raises(ValueError, match="rejected"):
            canonical_computer_key(forbidden)

    with pytest.raises(ValidationError, match="rejected"):
        KeyAction(observation_id="obs-1", keys=("cmd", "c"))
    with pytest.raises(ValidationError, match="rejected"):
        PasteTextAction(
            observation_id="obs-1",
            text="hello",
            keys=("command", "v"),
            clipboard_policy="overwrite",
        )
    with pytest.raises(ValidationError, match="rejected"):
        ClickAction(observation_id="obs-1", frame_id="f1", x=10, y=10, modifiers=("cmd",))

    valid_key = KeyAction(observation_id="obs-1", keys=("META", "c"))
    assert valid_key.keys == ("meta", "c")


def test_wire_envelope_strictness() -> None:
    valid = (
        '{"proto":1,"request_id":"req-1","invocation_source":"agent_tool",'
        '"session_id":"sess-1","turn_id":null,"worker_id":null,"lease_id":null,"params":{}}'
    )
    req = parse_request_bytes(valid)
    assert req.invocation_source == "agent_tool"

    # Unknown top-level field rejected
    with pytest.raises(ValidationError):
        parse_request_bytes(
            '{"proto":1,"request_id":"req-1","invocation_source":"agent_tool",'
            '"session_id":"sess-1","extra_field":true,"params":{}}'
        )

    # Duplicate keys rejected
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        parse_request_bytes(
            '{"proto":1,"proto":1,"request_id":"req-1","invocation_source":"agent_tool",'
            '"session_id":"sess-1","params":{}}'
        )

    # Non-finite numbers rejected
    with pytest.raises(ValueError, match="non-finite"):
        decode_strict_json('{"x": NaN}')
    with pytest.raises(ValueError, match="non-finite"):
        decode_strict_json('{"x": Infinity}')

    # Health bare JSON and response envelopes
    health = parse_health_bytes(
        '{"proto":1,"ok":true,"host":"computer","instance_id":"inst-1","ready":true}'
    )
    assert health.ready is True

    resp = parse_response_bytes(
        '{"proto":1,"instance_id":"inst-1","request_id":"req-1","ok":true,"result":{"a":1}}'
    )
    assert resp.ok is True


def test_ax_ref_strictness_and_tree_diff() -> None:
    # Refs are strictly e1, e2... (no '@' prefix)
    valid = AxAction(observation_id="obs-1", ref="e1", ax_op="press")
    assert valid.ref == "e1"
    with pytest.raises(ValidationError):
        AxAction(observation_id="obs-1", ref="@e1", ax_op="press")
    with pytest.raises(ValidationError):
        AxAction(observation_id="obs-1", ref="e0", ax_op="press")

    base = Tree(
        kind="full",
        nodes=(
            Node(ref="e1", role="AXWindow", name="Main"),
            Node(ref="e2", parent="e1", index=0, role="AXButton", name="Old"),
            Node(ref="e3", parent="e1", index=1, role="AXButton", name="RemoveMe"),
        ),
    )
    diff = Tree(
        kind="diff",
        base_observation_id="obs-1",
        removed=("e3",),
        nodes=(
            Node(ref="e2", parent="e1", index=0, role="AXButton", name="New"),
            Node(ref="e4", parent="e1", index=1, role="AXStaticText", name="Added"),
        ),
    )
    merged = apply_tree_diff(base, diff)
    by_ref = {n.ref: n for n in merged.nodes}
    assert set(by_ref) == {"e1", "e2", "e4"}
    assert by_ref["e2"].name == "New"
    assert by_ref["e4"].name == "Added"


def test_validate_action_for_observation_checks_bounds_and_refs() -> None:
    obs = Observation(
        observation_id="obs-1",
        target=Target(app_id="com.example.Notes"),
        mode="window_screenshot",
        tree=Tree(
            kind="full",
            nodes=(Node(ref="e1", role="AXButton", name="OK", actions=("press",)),),
        ),
        frame=Frame(
            frame_id="f1",
            geometry=FrameGeometry(
                native=CoordinateSpace(width=1600, height=1000),
                model_visible=CoordinateSpace(width=800, height=500),
            ),
        ),
    )

    validate_action_for_observation(
        ClickAction(observation_id="obs-1", frame_id="f1", x=799, y=499),
        obs,
    )
    with pytest.raises(ValueError, match="out of bounds"):
        validate_action_for_observation(
            ClickAction(observation_id="obs-1", frame_id="f1", x=800, y=0),
            obs,
        )
    with pytest.raises(ValueError, match="not found in observation tree"):
        validate_action_for_observation(
            AxAction(observation_id="obs-1", ref="e99", ax_op="press"),
            obs,
        )
    with pytest.raises(ValueError, match="observation_id"):
        validate_action_for_observation(
            WaitUntilAction(observation_id="obs-stale", until="ax_change", timeout_ms=500),
            obs,
        )

    # Discriminated union validation
    drag = validate_action(
        {
            "kind": "drag",
            "observation_id": "obs-1",
            "frame_id": "f1",
            "start_x": 0,
            "start_y": 0,
            "end_x": 100,
            "end_y": 100,
            "duration_ms": 250,
        }
    )
    assert isinstance(drag, DragAction)
    with pytest.raises(ValidationError):
        ScrollAction(observation_id="obs-1", frame_id="f1", x=10, y=10, delta_x=0, delta_y=0)

    # BLOCKER-1: Target rejects control chars, NUL bytes, invisible format chars, and blank IDs
    for bad_app_id in (
        "com.apple.securityagent\x00",
        "com.example.Notes\n",
        "com.example.Notes\r",
        "com.example.Notes\x1f",
        "com.example.Notes\x7f",
        "com.example.Notes\u200b",
        "   ",
    ):
        with pytest.raises(ValidationError):
            Target(app_id=bad_app_id)
