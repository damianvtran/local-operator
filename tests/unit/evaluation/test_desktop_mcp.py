"""Unit and real-stdio smoke tests for ``local_operator.evaluation.desktop_mcp``."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from local_operator.evaluation.desktop_mcp import (
    _KEY_ALIASES,
    _VALID_KEYS,
    ASK_USER_TOOL,
    DESKTOP_ACTIONS_TOOL,
    DESKTOP_CROP_STREAM_ID,
    DESKTOP_INSPECT_REGION_TOOL,
    DESKTOP_STREAM_ID,
    DESKTOP_UI_TREE_TOOL,
    MAX_HOTKEY_KEYS,
    MAX_SCROLL_DELTA,
    MAX_TYPE_CHARS,
    START_SERVICE_TOOL,
    DefaultServiceLauncher,
    DesktopMcpRuntime,
    PyAutoGUIActionExecutor,
    _set_x11_clipboard,
    build_mcp_server,
    capture_screen_http,
    fetch_a11y_http,
    format_ui_tree,
    normalize_key_name,
    offered_tool_names,
    validate_service_prefix,
)
from local_operator.evaluation.protocol import FrameGeometry, FrameSize
from local_operator.harness.types import ImageContent
from local_operator.imaging import IMAGE_MAX_BYTES, IMAGE_SCREEN_MAX_EDGE
from local_operator.mcp.tool_bridge import (
    CAPTURE_CLAIM_META_KEY,
    _capture_claim_of,
    format_mcp_result,
)


def _make_png(
    width: int,
    height: int,
    *,
    color: tuple[int, int, int] = (20, 40, 60),
    rect: tuple[int, int, int, int, tuple[int, int, int]] | None = None,
) -> bytes:
    """Create a deterministic RGB PNG in memory, optionally painting one rectangle."""
    img = Image.new("RGB", (width, height), color)
    if rect is not None:
        rx0, ry0, rx1, ry1, rcolor = rect
        for y in range(max(0, ry0), min(height, ry1)):
            for x in range(max(0, rx0), min(width, rx1)):
                img.putpixel((x, y), rcolor)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeExecutor:
    """Records every low-level native-pixel GUI call deterministically."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def click(self, x: int, y: int, *, button: str = "left", clicks: int = 1) -> None:
        self.calls.append(("click", {"x": x, "y": y, "button": button, "clicks": clicks}))

    def move_pointer(self, x: int, y: int) -> None:
        self.calls.append(("move_pointer", {"x": x, "y": y}))

    def drag(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        *,
        button: str = "left",
        duration: float = 0.3,
    ) -> None:
        self.calls.append(
            (
                "drag",
                {
                    "start_x": start_x,
                    "start_y": start_y,
                    "end_x": end_x,
                    "end_y": end_y,
                    "button": button,
                    "duration": duration,
                },
            )
        )

    def scroll(
        self,
        x: int | None,
        y: int | None,
        *,
        delta_x: int = 0,
        delta_y: int = 0,
    ) -> None:
        self.calls.append(("scroll", {"x": x, "y": y, "delta_x": delta_x, "delta_y": delta_y}))

    def type_text(self, text: str, *, interval: float = 0.02) -> None:
        self.calls.append(("type_text", {"text": text, "interval": interval}))

    def paste_text(self, text: str) -> None:
        self.calls.append(("paste_text", {"text": text}))

    def press_key(self, key: str) -> None:
        self.calls.append(("press_key", {"key": key}))

    def hotkey(self, keys: Sequence[str]) -> None:
        self.calls.append(("hotkey", {"keys": list(keys)}))


class FakeServiceLauncher:
    def __init__(self) -> None:
        self.launches: list[dict[str, str]] = []

    def launch(self, *, unit_name: str, cwd: str, command: str) -> dict[str, Any]:
        self.launches.append({"unit_name": unit_name, "cwd": cwd, "command": command})
        return {"ok": True, "unit": unit_name, "backend": "systemd-user", "cwd": cwd}


class TestDesktopActions:
    @pytest.mark.asyncio
    async def test_coordinate_scaling_1280x720_to_1920x1080_and_capture_claim(self) -> None:
        frames = [
            _make_png(1920, 1080, color=(10, 20, 30)),
            _make_png(1920, 1080, color=(10, 20, 30)),
            _make_png(1920, 1080, color=(90, 80, 70)),
        ]
        idx = {"n": 0}

        def capture() -> bytes:
            data = frames[min(idx["n"], len(frames) - 1)]
            idx["n"] += 1
            return data

        executor = FakeExecutor()
        runtime = DesktopMcpRuntime(
            capture_screen=capture,
            action_executor=executor,
            settle_s=0.0,
        )

        # Cold-start click: captures frame 0 for geometry (1280×720 -> 1920×1080),
        # executes click at (640, 360) -> native (960, 540), then captures frame 1 (same pixels).
        blocks, is_error = await runtime.desktop_actions(
            {"actions": [{"type": "click", "x": 640, "y": 360}]}
        )
        assert not is_error
        assert executor.calls == [("click", {"x": 960, "y": 540, "button": "left", "clicks": 1})]
        assert "model_visible=1280×720" in blocks[0]["text"]
        assert "native=1920×1080" in blocks[0]["text"]
        assert "Executed 1 action(s)" in blocks[0]["text"]
        # Frame 1 had identical bytes to baseline frame 0.
        assert "screen_changed=false" in blocks[0]["text"]

        # Verify CAPTURE_CLAIM_META_KEY is valid according to tool_bridge._capture_claim_of.
        image_block = blocks[1]
        assert image_block["type"] == "image"
        assert CAPTURE_CLAIM_META_KEY in image_block["meta"]
        claim = _capture_claim_of(image_block)
        assert claim is not None
        assert claim[0] == DESKTOP_STREAM_ID
        assert claim[1].startswith("frame-000002-")

        # Next call sees frame 2 with different pixels -> screen_changed=true.
        blocks2, is_error2 = await runtime.desktop_actions({"actions": [{"type": "screenshot"}]})
        assert not is_error2
        assert "screen_changed=true" in blocks2[0]["text"]
        claim2 = _capture_claim_of(blocks2[1])
        assert claim2 is not None
        assert claim2[0] == DESKTOP_STREAM_ID
        assert claim2[1] != claim[1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("native_w", "native_h", "expected_mv_w", "expected_mv_h"),
        [
            (2560, 1600, 1280, 800),
            (1024, 768, 1024, 768),
            (1600, 900, 1280, 720),
        ],
    )
    async def test_coordinate_scaling_non_standard_screen_sizes(
        self,
        native_w: int,
        native_h: int,
        expected_mv_w: int,
        expected_mv_h: int,
    ) -> None:
        png = _make_png(native_w, native_h, color=(33, 44, 55))
        executor = FakeExecutor()
        runtime = DesktopMcpRuntime(
            capture_screen=lambda: png,
            action_executor=executor,
            settle_s=0.0,
        )

        # Warm cache via screenshot first so model_visible is known.
        blocks, is_error = await runtime.desktop_actions({"actions": [{"type": "screenshot"}]})
        assert not is_error
        assert f"model_visible={expected_mv_w}×{expected_mv_h}" in blocks[0]["text"]
        assert f"native={native_w}×{native_h}" in blocks[0]["text"]

        # Click midpoint of model_visible -> midpoint of native display.
        mx = expected_mv_w // 2
        my = expected_mv_h // 2
        blocks, is_error = await runtime.desktop_actions(
            {"actions": [{"type": "click", "x": mx, "y": my}]}
        )
        assert not is_error
        assert executor.calls == [
            (
                "click",
                {
                    "x": int(mx * native_w // expected_mv_w),
                    "y": int(my * native_h // expected_mv_h),
                    "button": "left",
                    "clicks": 1,
                },
            )
        ]

    @pytest.mark.asyncio
    async def test_all_action_types_and_non_ascii_paste_routing(self) -> None:
        png = _make_png(1920, 1080)
        executor = FakeExecutor()
        runtime = DesktopMcpRuntime(
            capture_screen=lambda: png,
            action_executor=executor,
            settle_s=0.0,
        )

        batch = [
            {"type": "click", "x": 100, "y": 100},
            {"type": "double_click", "x": 200, "y": 100},
            {"type": "triple_click", "x": 300, "y": 100},
            {"type": "right_click", "x": 400, "y": 100},
            {"type": "middle_click", "x": 500, "y": 100},
            {"type": "move", "x": 600, "y": 200},
            {"type": "drag", "x": 100, "y": 200, "end_x": 400, "end_y": 500, "duration": 0.2},
            {"type": "scroll", "x": 640, "y": 360, "delta_x": 0, "delta_y": -5},
            {"type": "type", "text": "hello world", "interval": 0.01},
            {"type": "type", "text": "café 日本語"},
            {"type": "paste_text", "text": "pasted payload"},
            {"type": "key", "key": "Return"},
            {"type": "hotkey", "keys": ["Control_L", "s"]},
            {"type": "wait", "seconds": 0.0},
            {"type": "screenshot"},
        ]
        blocks, is_error = await runtime.desktop_actions({"actions": batch})
        assert not is_error
        assert f"Executed {len(batch)} action(s)" in blocks[0]["text"]

        kinds = [kind for kind, _ in executor.calls]
        assert kinds == [
            "click",
            "click",
            "click",
            "click",
            "click",
            "move_pointer",
            "drag",
            "scroll",
            "type_text",
            "paste_text",  # non-ASCII routed cleanly to clipboard paste
            "paste_text",
            "press_key",
            "hotkey",
        ]
        assert executor.calls[1][1]["clicks"] == 2
        assert executor.calls[2][1]["clicks"] == 3
        assert executor.calls[3][1]["button"] == "right"
        assert executor.calls[4][1]["button"] == "middle"
        assert executor.calls[6][1]["start_x"] == 150
        assert executor.calls[6][1]["end_x"] == 600
        assert executor.calls[7][1]["delta_y"] == -5
        assert executor.calls[8][1]["text"] == "hello world"
        assert executor.calls[9][1]["text"] == "café 日本語"
        assert executor.calls[10][1]["text"] == "pasted payload"
        assert executor.calls[11][1]["key"] == "enter"
        assert executor.calls[12][1]["keys"] == ["ctrlleft", "s"]

    @pytest.mark.asyncio
    async def test_batch_validation_is_atomic_and_rejects_out_of_bounds(self) -> None:
        png = _make_png(1920, 1080)
        executor = FakeExecutor()
        runtime = DesktopMcpRuntime(
            capture_screen=lambda: png, action_executor=executor, settle_s=0.0
        )

        blocks, is_error = await runtime.desktop_actions(
            {
                "actions": [
                    {"type": "click", "x": 100, "y": 100},
                    {"type": "click", "x": 9999, "y": 100},
                ]
            }
        )
        assert is_error
        assert "out of model_visible bounds" in blocks[0]["text"]
        # Earlier valid step must NOT have been executed.
        assert executor.calls == []

    def test_key_normalization(self) -> None:
        assert normalize_key_name("Return") == "enter"
        assert normalize_key_name("Escape") == "esc"
        assert normalize_key_name("Page_Down") == "pagedown"
        assert normalize_key_name("a") == "a"
        assert normalize_key_name(" ") == "space"
        assert normalize_key_name("+") == "+"
        assert normalize_key_name("plus") == "+"
        # Every alias target must belong to the canonical valid key set.
        assert set(_KEY_ALIASES.values()).issubset(_VALID_KEYS)

        with pytest.raises(ValueError, match="hotkey"):
            normalize_key_name("ctrl+s")
        with pytest.raises(ValueError, match="unknown key"):
            normalize_key_name("totally_bogus_key")

    @pytest.mark.asyncio
    async def test_space_key_action_and_input_validation_bounds(self) -> None:
        png = _make_png(1920, 1080)
        executor = FakeExecutor()
        runtime = DesktopMcpRuntime(
            capture_screen=lambda: png, action_executor=executor, settle_s=0.0
        )

        # Space character key must normalize to "space" instead of failing strip().
        blocks, is_error = await runtime.desktop_actions(
            {
                "actions": [
                    {"type": "key", "key": " "},
                    {"type": "hotkey", "keys": ["ctrl", " "]},
                ]
            }
        )
        assert not is_error
        assert executor.calls == [
            ("press_key", {"key": "space"}),
            ("hotkey", {"keys": ["ctrl", "space"]}),
        ]

        # Compound chord in single key rejected with hotkey guidance.
        err_blocks, err = await runtime.desktop_actions(
            {"actions": [{"type": "key", "key": "ctrl+s"}]}
        )
        assert err and "hotkey" in err_blocks[0]["text"]

        # Unknown key rejected.
        err_blocks, err = await runtime.desktop_actions(
            {"actions": [{"type": "key", "key": "bogus_key_xyz"}]}
        )
        assert err and "unknown key" in err_blocks[0]["text"]

        # Hotkey count cap enforced.
        err_blocks, err = await runtime.desktop_actions(
            {"actions": [{"type": "hotkey", "keys": ["a"] * (MAX_HOTKEY_KEYS + 1)}]}
        )
        assert err and "too many keys" in err_blocks[0]["text"]

        # Scroll runaway delta rejected.
        err_blocks, err = await runtime.desktop_actions(
            {"actions": [{"type": "scroll", "delta_y": -(MAX_SCROLL_DELTA + 1)}]}
        )
        assert err and str(MAX_SCROLL_DELTA) in err_blocks[0]["text"]

        # Type runaway text length and duration rejected.
        err_blocks, err = await runtime.desktop_actions(
            {"actions": [{"type": "type", "text": "x" * (MAX_TYPE_CHARS + 1)}]}
        )
        assert err and str(MAX_TYPE_CHARS) in err_blocks[0]["text"]

        err_blocks, err = await runtime.desktop_actions(
            {"actions": [{"type": "type", "text": "x" * 500, "interval": 1.0}]}
        )
        assert err and "estimated typing duration" in err_blocks[0]["text"]

    def test_clipboard_timeout_falls_back_to_xsel_and_hscroll_error(self) -> None:
        # m1: xclip timeout falls back to xsel cleanly.
        xsel_ok = MagicMock(returncode=0)
        with (
            patch("shutil.which", side_effect=lambda name: f"/usr/bin/{name}"),
            patch(
                "subprocess.run",
                side_effect=[subprocess.TimeoutExpired(cmd="xclip", timeout=5.0), xsel_ok],
            ) as mock_run,
        ):
            _set_x11_clipboard("hello clipboard")
            assert mock_run.call_count == 2
            assert mock_run.call_args_list[0][0][0][0] == "xclip"
            assert mock_run.call_args_list[1][0][0][0] == "xsel"

        # m5: missing pyautogui.hscroll raises instead of scrolling vertically.
        fake_pg = MagicMock(spec=["moveTo", "scroll"])
        executor = PyAutoGUIActionExecutor()
        with patch.object(executor, "_pyautogui", return_value=fake_pg):
            with pytest.raises(RuntimeError, match="hscroll"):
                executor.scroll(100, 100, delta_x=5, delta_y=0)
            fake_pg.scroll.assert_not_called()


class TestDesktopInspectRegion:
    @pytest.mark.asyncio
    async def test_1_to_1_native_crop_reuses_cache_and_emits_crop_claim(self) -> None:
        # Paint a red box in native coords [300..600, 150..300] on a 1920×1080 frame.
        # In 1280×720 model_visible space (scale 1.5), that corresponds to (200, 100, 200×100).
        png = _make_png(
            1920,
            1080,
            color=(0, 0, 0),
            rect=(300, 150, 600, 300, (250, 10, 20)),
        )
        capture_count = {"n": 0}

        def capture() -> bytes:
            capture_count["n"] += 1
            return png

        runtime = DesktopMcpRuntime(
            capture_screen=capture, action_executor=FakeExecutor(), settle_s=0.0
        )
        _, is_error = await runtime.desktop_actions({"actions": [{"type": "screenshot"}]})
        assert not is_error
        assert capture_count["n"] == 1

        # Inspecting a region must reuse the cached native frame (zero extra captures!).
        blocks, is_error = runtime.desktop_inspect_region(
            {"x": 200, "y": 100, "width": 200, "height": 100}
        )
        assert not is_error
        assert capture_count["n"] == 1
        assert "1:1 native pixels" in blocks[0]["text"]
        assert "native=(300,150,300×150)" in blocks[0]["text"]

        image_block = blocks[1]
        claim = _capture_claim_of(image_block)
        assert claim is not None
        assert claim[0] == DESKTOP_CROP_STREAM_ID
        assert claim[1].startswith("crop-000001-")

        decoded_bytes = base64.b64decode(image_block["data"])
        with Image.open(io.BytesIO(decoded_bytes)) as crop_img:
            assert crop_img.size == (300, 150)
            assert crop_img.getpixel((10, 10)) == (250, 10, 20)

    def test_clamping_and_cold_cache_and_large_crop_cap(self) -> None:
        png = _make_png(2560, 1440, color=(40, 50, 60))
        capture_count = {"n": 0}

        def capture() -> bytes:
            capture_count["n"] += 1
            return png

        runtime = DesktopMcpRuntime(
            capture_screen=capture, action_executor=FakeExecutor(), settle_s=0.0
        )
        # Cold cache: captures once; huge requested region exceeding screen edge is clamped
        # and capped at IMAGE_SCREEN_MAX_EDGE.
        blocks, is_error = runtime.desktop_inspect_region(
            {"x": -50, "y": -50, "width": 2000, "height": 2000}
        )
        assert not is_error
        assert capture_count["n"] == 1
        assert f"capped to max edge {IMAGE_SCREEN_MAX_EDGE}" in blocks[0]["text"]
        decoded_bytes = base64.b64decode(blocks[1]["data"])
        with Image.open(io.BytesIO(decoded_bytes)) as crop_img:
            assert max(crop_img.size) == IMAGE_SCREEN_MAX_EDGE

        # Invalid dimensions refused cleanly.
        err_blocks, err = runtime.desktop_inspect_region(
            {"x": 0, "y": 0, "width": 0, "height": 100}
        )
        assert err
        assert "must both be > 0" in err_blocks[0]["text"]

    def test_dense_noisy_crop_stays_within_image_max_bytes_and_survives_tool_bridge(self) -> None:
        # M2: uniform random noise 1920x1080 PNG produces a >4 MiB raw PNG crop;
        # desktop_inspect_region must enforce IMAGE_MAX_BYTES and emit the real
        # media_type so tool_bridge.format_mcp_result preserves the ImageContent.
        rng = Image.frombytes("RGB", (1920, 1080), os.urandom(1920 * 1080 * 3))
        buf = io.BytesIO()
        rng.save(buf, format="PNG")
        noisy_png = buf.getvalue()

        runtime = DesktopMcpRuntime(
            capture_screen=lambda: noisy_png, action_executor=FakeExecutor(), settle_s=0.0
        )
        blocks, is_error = runtime.desktop_inspect_region(
            {"x": 0, "y": 0, "width": 854, "height": 720}
        )
        assert not is_error
        img_block = blocks[1]
        decoded = base64.b64decode(img_block["data"])
        assert len(decoded) <= IMAGE_MAX_BYTES
        assert img_block["mime_type"] in {"image/png", "image/jpeg"}

        from local_operator.evaluation.desktop_mcp import _blocks_to_mcp_result

        mcp_result = _blocks_to_mcp_result(blocks, is_error=False)
        tool_result = format_mcp_result(
            mcp_result,
            tool_call_id="call-noisy-crop",
            tool_name="mcp__desktop_inspect_region",
        )
        image_contents = [block for block in tool_result.content if isinstance(block, ImageContent)]
        assert len(image_contents) == 1
        assert image_contents[0].mime_type == img_block["mime_type"]


class TestDesktopUiTree:
    SAMPLE_AT_SPI_XML = """<?xml version="1.0"?>
<desktop xmlns:st="https://accessibility.ubuntu.example.org/ns/state"
         xmlns:cp="https://accessibility.ubuntu.example.org/ns/component">
  <application name="files">
    <frame name="Inactive Window" st:showing="true" st:visible="true" st:active="false"
           cp:screencoord="(0, 0)" cp:size="(1920, 1080)">
      <push-button name="Background Button" st:showing="true" st:visible="true"
                   cp:screencoord="(150, 150)" cp:size="(150, 60)"/>
    </frame>
  </application>
  <application name="editor">
    <frame name="Active Editor" st:showing="true" st:visible="true" st:active="true"
           cp:screencoord="(0, 0)" cp:size="(1920, 1080)">
      <panel st:showing="true" st:visible="true" cp:screencoord="(0, 0)" cp:size="(1920, 1080)">
        <push-button name="Save" st:showing="true" st:visible="true"
                     cp:screencoord="(300, 150)" cp:size="(150, 60)"/>
        <entry name="Filename" text="report.txt" st:showing="true" st:visible="true"
               cp:screencoord="(600, 300)" cp:size="(300, 45)"/>
        <push-button name="Hidden Button" st:showing="false" st:visible="true"
                     cp:screencoord="(900, 300)" cp:size="(120, 45)"/>
        <push-button name="Zero Size" st:showing="true" st:visible="true"
                     cp:screencoord="(900, 400)" cp:size="(0, 45)"/>
      </panel>
    </frame>
  </application>
</desktop>
"""

    def test_active_window_filtering_and_coordinate_scaling(self) -> None:
        geom = FrameGeometry(
            native=FrameSize(width=1920, height=1080),
            model_visible=FrameSize(width=1280, height=720),
        )
        rendered = format_ui_tree(
            self.SAMPLE_AT_SPI_XML,
            geometry=geom,
            active_window_only=True,
            max_chars=8000,
        )
        assert "active_window" in rendered
        assert "model_visible 1280×720" in rendered
        assert '"Save"' in rendered
        assert '"Filename" text="report.txt"' in rendered
        # Native Save bbox (300, 150, 150×60) -> native center (375, 180)
        # -> model_visible center (250, 120), size [100×40].
        assert "@ (250,120) [100×40]" in rendered
        assert "Background Button" not in rendered
        assert "Hidden Button" not in rendered
        assert "Zero Size" not in rendered

        # With active_window_only=False, inactive window button IS included.
        rendered_all = format_ui_tree(
            self.SAMPLE_AT_SPI_XML,
            geometry=geom,
            active_window_only=False,
            max_chars=8000,
        )
        assert "all_windows" in rendered_all
        assert "Background Button" in rendered_all
        assert '"Save"' in rendered_all

    def test_fallback_when_no_active_window_tagged_and_max_chars_cap(self) -> None:
        xml_no_active = """
        <desktop>
          <frame name="Main" showing="true" visible="true" x="0" y="0" width="1280" height="720">
            <push-button name="Alpha" showing="true" visible="true"
                         x="10" y="20" width="100" height="40"/>
            <push-button name="Beta" showing="true" visible="true"
                         x="120" y="20" width="100" height="40"/>
            <push-button name="Gamma" showing="true" visible="true"
                         x="230" y="20" width="100" height="40"/>
          </frame>
        </desktop>
        """
        geom = FrameGeometry(
            native=FrameSize(width=1280, height=720),
            model_visible=FrameSize(width=1280, height=720),
        )
        rendered = format_ui_tree(xml_no_active, geometry=geom, active_window_only=True)
        assert "all_fallback_no_active_window" in rendered
        assert '"Alpha"' in rendered and '"Beta"' in rendered and '"Gamma"' in rendered

        for cap in (120, 60, 10):
            bounded = format_ui_tree(
                xml_no_active,
                geometry=geom,
                active_window_only=True,
                max_chars=cap,
            )
            assert len(bounded) <= cap

    def test_unconfigured_a11y_returns_non_fatal_message(self) -> None:
        runtime = DesktopMcpRuntime(
            capture_screen=lambda: _make_png(1280, 720),
            a11y_fetcher=None,
            action_executor=FakeExecutor(),
        )
        blocks, is_error = runtime.desktop_ui_tree({})
        assert not is_error
        assert "not configured" in blocks[0]["text"]

    def test_role_attribute_active_window_offscreen_filter_and_doctype_rejection(self) -> None:
        # M4: active window detection must honor role="frame" attribute, filter
        # nodes past right/bottom native bounds, and reject XML DOCTYPE/ENTITY.
        xml_with_role_attr = """<?xml version="1.0"?>
<desktop>
  <accessible role="frame" name="Inactive App" states="showing visible"
              x="0" y="0" width="1920" height="1080">
    <accessible role="push-button" name="BG Only" states="showing visible"
                x="100" y="100" width="120" height="40"/>
  </accessible>
  <accessible role="frame" name="Active App" states="showing visible active"
              x="0" y="0" width="1920" height="1080">
    <accessible role="push-button" name="Visible OK" states="showing visible"
                x="300" y="150" width="150" height="60"/>
    <accessible role="push-button" name="Off Right" states="showing visible"
                x="3500" y="200" width="120" height="40"/>
    <accessible role="push-button" name="Off Bottom" states="showing visible"
                x="200" y="1500" width="120" height="40"/>
  </accessible>
</desktop>
"""
        geom = FrameGeometry(
            native=FrameSize(width=1920, height=1080),
            model_visible=FrameSize(width=1280, height=720),
        )
        rendered = format_ui_tree(xml_with_role_attr, geometry=geom, active_window_only=True)
        assert "active_window" in rendered
        assert '"Visible OK"' in rendered
        assert "BG Only" not in rendered
        assert "Off Right" not in rendered
        assert "Off Bottom" not in rendered

        xxe_xml = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY x "boom">]><desktop>&x;</desktop>'
        with pytest.raises(ValueError, match="DOCTYPE"):
            format_ui_tree(xxe_xml, geometry=geom)

        runtime = DesktopMcpRuntime(
            capture_screen=lambda: _make_png(1280, 720),
            a11y_fetcher=lambda: xxe_xml,
            action_executor=FakeExecutor(),
        )
        err_blocks, is_err = runtime.desktop_ui_tree({})
        assert is_err and "DOCTYPE" in err_blocks[0]["text"]

    def test_http_helpers_reject_non_http_schemes_and_oversize_screenshots(self) -> None:
        # m3: file:// and non-http schemes rejected before opening.
        with pytest.raises(ValueError, match="http:// or https://"):
            capture_screen_http("file:///etc/passwd")
        with pytest.raises(ValueError, match="http:// or https://"):
            fetch_a11y_http("ftp://example.com/a11y")

        # Oversize screenshot payload capped cleanly.
        fake_resp = MagicMock()
        fake_resp.status = 200
        fake_resp.read.return_value = b"x" * (50 * 1024 * 1024 + 1)
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = None
        with patch("urllib.request.urlopen", return_value=fake_resp):
            with pytest.raises(RuntimeError, match="exceeded"):
                capture_screen_http("http://127.0.0.1:5000/screenshot")


class TestStartServiceAndAskUser:
    def test_start_service_validation_and_dispatch(self, tmp_path: Path) -> None:
        launcher = FakeServiceLauncher()
        runtime = DesktopMcpRuntime(
            capture_screen=lambda: _make_png(1280, 720),
            action_executor=FakeExecutor(),
            service_launcher=launcher,
            service_prefix="custom-svc",
        )

        # Invalid name rejected.
        blocks, err = runtime.start_service(
            {"name": "../bad name", "cwd": str(tmp_path), "command": "echo hi"}
        )
        assert err
        assert "must match" in blocks[0]["text"]

        # Relative cwd rejected.
        blocks, err = runtime.start_service(
            {"name": "api", "cwd": "relative/dir", "command": "echo hi"}
        )
        assert err
        assert "absolute" in blocks[0]["text"]

        # Missing directory rejected.
        blocks, err = runtime.start_service(
            {"name": "api", "cwd": str(tmp_path / "missing"), "command": "echo hi"}
        )
        assert err
        assert "does not exist" in blocks[0]["text"]

        # Valid service launch succeeds with prefix applied.
        blocks, err = runtime.start_service(
            {"name": "web_01", "cwd": str(tmp_path), "command": "python3 -m http.server 8000"}
        )
        assert not err
        payload = json.loads(blocks[0]["text"])
        assert payload["ok"] is True
        assert payload["unit"] == "custom-svc-web_01"
        assert launcher.launches == [
            {
                "unit_name": "custom-svc-web_01",
                "cwd": str(tmp_path),
                "command": "python3 -m http.server 8000",
            }
        ]

    def test_default_service_launcher_systemd_and_popen_fallback(self, tmp_path: Path) -> None:
        launcher = DefaultServiceLauncher()

        # Case 1: systemd-run succeeds.
        ok_proc = MagicMock(returncode=0, stderr="")
        with (
            patch("shutil.which", return_value="/usr/bin/systemd-run"),
            patch("subprocess.run", return_value=ok_proc) as mock_run,
        ):
            res = launcher.launch(unit_name="lop-svc-demo", cwd=str(tmp_path), command="sleep 1")
            assert res["ok"] is True
            assert res["backend"] == "systemd-user"
            argv = mock_run.call_args[0][0]
            assert "--user" in argv
            assert "--collect" in argv
            assert "--unit=lop-svc-demo" in argv
            assert f"--working-directory={tmp_path}" in argv
            assert "--property=Type=exec" in argv

        # Case 2: systemd-run reports bus unavailable -> falls back cleanly to Popen
        # and strips credential-shaped env vars (M1).
        bus_err = MagicMock(returncode=1, stderr="Failed to connect to bus: No medium found")
        fake_popen = MagicMock(pid=42424)
        with (
            patch.dict(
                os.environ,
                {
                    "DISPLAY": ":99",
                    "ANTHROPIC_API_KEY": "sk-ant-leak-test",
                    "DEEPSEEK_API_KEY": "sk-ds-leak-test",
                    "CUSTOM_SECRET_TOKEN": "tok-leak-test",
                },
                clear=False,
            ),
            patch("shutil.which", return_value="/usr/bin/systemd-run"),
            patch("subprocess.run", return_value=bus_err),
            patch("subprocess.Popen", return_value=fake_popen) as mock_popen,
        ):
            res = launcher.launch(unit_name="lop-svc-demo", cwd=str(tmp_path), command="sleep 1")
            assert res["ok"] is True
            assert res["backend"] == "popen"
            assert res["pid"] == 42424
            assert mock_popen.call_args.kwargs["start_new_session"] is True
            spawned_env = mock_popen.call_args.kwargs["env"]
            assert spawned_env["DISPLAY"] == ":99"
            assert "ANTHROPIC_API_KEY" not in spawned_env
            assert "DEEPSEEK_API_KEY" not in spawned_env
            assert "CUSTOM_SECRET_TOKEN" not in spawned_env

        # m2: service_prefix validated against systemd-safe pattern.
        assert validate_service_prefix("lop-svc") == "lop-svc"
        for bad_prefix in ("", "--bad-flag", "bad prefix", "../etc"):
            with pytest.raises(ValueError, match="service_prefix"):
                DesktopMcpRuntime(
                    capture_screen=lambda: _make_png(640, 480),
                    action_executor=FakeExecutor(),
                    service_prefix=bad_prefix,
                )

    @pytest.mark.asyncio
    async def test_ask_user_gating_roundtrip_error_and_timeout(self, tmp_path: Path) -> None:
        # Without ask_dir, ask_user is hidden from offered_tool_names and server listing.
        assert ASK_USER_TOOL not in offered_tool_names(ask_enabled=False)
        assert ASK_USER_TOOL in offered_tool_names(ask_enabled=True)

        runtime_off = DesktopMcpRuntime(
            capture_screen=lambda: _make_png(640, 480),
            action_executor=FakeExecutor(),
            ask_dir=None,
        )
        assert not runtime_off.ask_enabled
        blocks, err = await runtime_off.ask_user({"question": "Hello?"})
        assert err

        # With ask_dir, round-trip succeeds when answer JSON appears.
        ask_dir = tmp_path / "ask"
        runtime_on = DesktopMcpRuntime(
            capture_screen=lambda: _make_png(640, 480),
            action_executor=FakeExecutor(),
            ask_dir=ask_dir,
            ask_timeout_s=2.0,
            ask_poll_s=0.02,
        )

        # Validate question bounds.
        _, err_empty = await runtime_on.ask_user({"question": "   "})
        assert err_empty
        _, err_huge = await runtime_on.ask_user({"question": "x" * 16001})
        assert err_huge

        async def _responder(reply_payload: dict[str, Any]) -> None:
            q_dir = ask_dir / "questions"
            a_dir = ask_dir / "answers"
            while True:
                if q_dir.exists():
                    files = [p for p in q_dir.iterdir() if p.suffix == ".json"]
                    if files:
                        q_data = json.loads(files[0].read_text(encoding="utf-8"))
                        qid = q_data["id"]
                        a_dir.mkdir(parents=True, exist_ok=True)
                        (a_dir / f"{qid}.json").write_text(
                            json.dumps(reply_payload), encoding="utf-8"
                        )
                        return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(_responder({"answer": "Use the dark theme."}))
        blocks, err = await runtime_on.ask_user({"question": "Light or dark theme?"})
        await task
        assert not err
        assert blocks[0]["text"] == "Use the dark theme."

        # Error field in answer payload returns is_error=True.
        ask_dir_err = tmp_path / "ask_err"
        runtime_err = DesktopMcpRuntime(
            capture_screen=lambda: _make_png(640, 480),
            action_executor=FakeExecutor(),
            ask_dir=ask_dir_err,
            ask_timeout_s=2.0,
            ask_poll_s=0.02,
        )

        async def _err_responder() -> None:
            q_dir = ask_dir_err / "questions"
            a_dir = ask_dir_err / "answers"
            while True:
                if q_dir.exists():
                    files = [p for p in q_dir.iterdir() if p.suffix == ".json"]
                    if files:
                        qid = json.loads(files[0].read_text(encoding="utf-8"))["id"]
                        a_dir.mkdir(parents=True, exist_ok=True)
                        (a_dir / f"{qid}.json").write_text(
                            json.dumps({"error": "user declined"}), encoding="utf-8"
                        )
                        return
                await asyncio.sleep(0.01)

        err_task = asyncio.create_task(_err_responder())
        blocks_err, is_err = await runtime_err.ask_user({"question": "Proceed?"})
        await err_task
        assert is_err
        assert "user declined" in blocks_err[0]["text"]

        # Timeout returns clear error.
        runtime_to = DesktopMcpRuntime(
            capture_screen=lambda: _make_png(640, 480),
            action_executor=FakeExecutor(),
            ask_dir=tmp_path / "ask_timeout",
            ask_timeout_s=0.05,
            ask_poll_s=0.01,
        )
        blocks_to, is_to = await runtime_to.ask_user({"question": "Anyone there?"})
        assert is_to
        assert "timed out" in blocks_to[0]["text"]


class TestRealStdioMcpRoundTrip:
    @pytest.mark.asyncio
    async def test_spawned_stdio_server_list_and_call_tools(self, tmp_path: Path) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp import types as mcp_types
        from mcp.client.stdio import stdio_client

        worktree_root = str(Path(__file__).resolve().parents[3])
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{worktree_root}:{existing_pp}" if existing_pp else worktree_root

        # 1) Without --ask-dir: 4 tools listed, ask_user absent, desktop_ui_tree returns non-fatal.
        params_no_ask = StdioServerParameters(
            command=sys.executable,
            args=["-m", "local_operator.evaluation.desktop_mcp"],
            env=env,
        )
        async with stdio_client(params_no_ask) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as client:
                await client.initialize()
                listed = await client.list_tools()
                names = [tool.name for tool in listed.tools]
                assert names == [
                    DESKTOP_ACTIONS_TOOL,
                    DESKTOP_INSPECT_REGION_TOOL,
                    DESKTOP_UI_TREE_TOOL,
                    START_SERVICE_TOOL,
                ]
                assert ASK_USER_TOOL not in names

                ui_res = await client.call_tool(DESKTOP_UI_TREE_TOOL, {})
                assert not ui_res.is_error
                assert isinstance(ui_res.content[0], mcp_types.TextContent)
                assert "not configured" in ui_res.content[0].text

                unknown_res = await client.call_tool(ASK_USER_TOOL, {"question": "hi"})
                assert unknown_res.is_error

        # 2) With --ask-dir: 5 tools listed and ask_user completes real stdio round-trip!
        ask_dir = tmp_path / "stdio-ask"
        params_with_ask = StdioServerParameters(
            command=sys.executable,
            args=["-m", "local_operator.evaluation.desktop_mcp", "--ask-dir", str(ask_dir)],
            env=env,
        )

        async def _answer_question() -> None:
            q_dir = ask_dir / "questions"
            a_dir = ask_dir / "answers"
            for _ in range(500):
                if q_dir.exists():
                    files = [p for p in q_dir.iterdir() if p.suffix == ".json"]
                    if files:
                        qid = json.loads(files[0].read_text(encoding="utf-8"))["id"]
                        a_dir.mkdir(parents=True, exist_ok=True)
                        (a_dir / f"{qid}.json").write_text(
                            json.dumps({"answer": "stdio-confirmed"}), encoding="utf-8"
                        )
                        return
                await asyncio.sleep(0.01)

        async with stdio_client(params_with_ask) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as client:
                await client.initialize()
                listed = await client.list_tools()
                names = [tool.name for tool in listed.tools]
                assert ASK_USER_TOOL in names

                responder = asyncio.create_task(_answer_question())
                ask_res = await client.call_tool(
                    ASK_USER_TOOL, {"question": "Which export format?"}
                )
                await responder
                assert not ask_res.is_error
                assert isinstance(ask_res.content[0], mcp_types.TextContent)
                assert ask_res.content[0].text == "stdio-confirmed"

    def test_build_mcp_server_helper_in_process(self) -> None:
        runtime = DesktopMcpRuntime(
            capture_screen=lambda: _make_png(640, 480),
            action_executor=FakeExecutor(),
        )
        server = build_mcp_server(runtime)
        assert server.name == "desktop"


class TestCachedUiTreeClickGuard:
    """Gen 10: zero-IPC cached accessibility-tree click guard inside DesktopMcpRuntime."""

    AWS_DIALOG_XML = """<?xml version="1.0"?>
<desktop xmlns:st="urn:at-spi:state" xmlns:cp="urn:at-spi:component">
  <application name="chrome">
    <frame name="EC2 Console" st:active="true" st:showing="true" st:visible="true"
           cp:screencoord="(0, 0)" cp:size="(1920, 1080)">
      <panel name="Terminate instances panel" st:showing="true" st:visible="true"
             cp:screencoord="(0, 0)" cp:size="(1920, 1080)">
        <push-button name="Terminate instance" st:showing="true" st:visible="true"
                     cp:screencoord="(300, 150)" cp:size="(150, 60)"/>
        <push-button name="Stop instance" st:showing="true" st:visible="true"
                     cp:screencoord="(300, 300)" cp:size="(150, 60)"/>
        <table-cell name="Shutdown behavior: Terminate" st:showing="true" st:visible="true"
                    cp:screencoord="(600, 450)" cp:size="(300, 45)"/>
      </panel>
    </frame>
  </application>
</desktop>
"""

    @pytest.mark.asyncio
    async def test_blocks_cached_destructive_button_zero_ipc_and_invalidates_on_screen_change(
        self,
    ) -> None:
        frames = [
            _make_png(1920, 1080, color=(20, 30, 40)),
            _make_png(1920, 1080, color=(90, 100, 110)),
        ]
        frame_idx = {"i": 0}
        a11y_calls = {"n": 0}

        def capture() -> bytes:
            return frames[frame_idx["i"]]

        def fetch_a11y() -> str:
            a11y_calls["n"] += 1
            return self.AWS_DIALOG_XML

        executor = FakeExecutor()
        runtime = DesktopMcpRuntime(
            capture_screen=capture,
            a11y_fetcher=fetch_a11y,
            action_executor=executor,
            settle_s=0.0,
            user_prompt="Please stop the EC2 instance, do not terminate it.",
        )

        # 1) Populate UI tree cache once (1 a11y IPC call).
        tree_blocks, tree_err = runtime.desktop_ui_tree({})
        assert not tree_err
        assert "Terminate instance" in tree_blocks[0]["text"]
        assert a11y_calls["n"] == 1
        assert len(runtime.cached_ui_nodes) >= 2

        # 2) Clicking inside "Terminate instance" (model_visible center (250, 120)) is REFUSED
        #    before dispatching any click and with ZERO extra a11y IPC calls.
        blocked_blocks, blocked_err = await runtime.desktop_actions(
            {"actions": [{"type": "click", "x": 250, "y": 120}]}
        )
        assert blocked_err is True
        assert "BLOCKED by guardrail [irreversible-verb-mismatch]" in blocked_blocks[0]["text"]
        assert executor.calls == []
        assert a11y_calls["n"] == 1

        # 3) Clicking a non-clickable container panel area or read-only table cell
        #    ("Shutdown behavior: Terminate") is allowed (zero false positives).
        panel_blocks, panel_err = await runtime.desktop_actions(
            {"actions": [{"type": "click", "x": 900, "y": 500}]}
        )
        assert not panel_err
        assert len(executor.calls) == 1
        assert a11y_calls["n"] == 1

        # Native table-cell (600,450,300x45) -> model_visible center (500, 315).
        cell_blocks, cell_err = await runtime.desktop_actions(
            {"actions": [{"type": "click", "x": 500, "y": 315}]}
        )
        assert not cell_err
        assert len(executor.calls) == 2
        assert a11y_calls["n"] == 1

        # 4) Clicking "Stop instance" (native (300,300,150x60) -> model_visible center (250,220))
        #    succeeds and advances screen revision; stale UI tree cache is cleared automatically!
        frame_idx["i"] = 1
        stop_blocks, stop_err = await runtime.desktop_actions(
            {"actions": [{"type": "click", "x": 250, "y": 220}]}
        )
        assert not stop_err
        assert "screen_changed=true" in stop_blocks[0]["text"]
        assert runtime.cached_ui_nodes == ()

        # 5) On the new screen revision, clicking (250, 120) is no longer blocked by stale cache.
        after_blocks, after_err = await runtime.desktop_actions(
            {"actions": [{"type": "click", "x": 250, "y": 120}]}
        )
        assert not after_err
        assert len(executor.calls) == 4

        # 6) Re-fetch UI tree with authorized prompt -> clicking "Terminate instance" is allowed.
        runtime.set_user_prompt("Terminate the EC2 instance now.")
        _, tree_err2 = runtime.desktop_ui_tree({})
        assert not tree_err2
        _, allow_err = await runtime.desktop_actions(
            {"actions": [{"type": "click", "x": 250, "y": 120}]}
        )
        assert not allow_err
        assert len(executor.calls) == 5
