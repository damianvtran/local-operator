"""Focused regression tests for Gen 18A runtime, wire, vision, and guard fixes.

Covers all six pillars (1A-1F):
- 1A: MCP ``server_result`` duplicate image stripping + magic-verified base64 redaction skip.
- 1B: ``eval`` ``show_image`` wire JPEG compression + selective high-DPI sharpness + 1568px clamp.
- 1C: Reactive 3-layer SSE image-count crash recovery (``clients``, ``failover``, ``session``,
  ``guest_worker``).
- 1D: ``sleep_guard`` self-matching ``pgrep -f`` foreground loop guard.
- 1E: ``visual_gate`` & ``artifact_ledger`` unmodified baseline read-only FP fix.
- 1F: ``bash`` bare-CR progress collapse + GUI single-action batching nudge & stagnation rescue.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import os
import struct
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
from local_operator.harness.artifact_ledger import (
    ExecutionArtifactLedger,
    capture_workspace_baseline,
)
from local_operator.harness.loop import (
    GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT,
    GUI_SINGLE_ACTION_BATCH_WARNING,
    MAX_VISUAL_STAGNATION_NUDGES,
    VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT,
    VISUAL_STAGNATION_PIVOT_PROMPT,
    AgentLoop,
    _is_magic_verified_base64_image,
    _redact_nested_strings,
)
from local_operator.harness.types import (
    AgentEndEvent,
    CapturedFrame,
    ImageContent,
    Message,
    MessageEndEvent,
    ModelSpec,
    NoticeEvent,
    TextContent,
    ToolContext,
)
from local_operator.imaging import IMAGE_INGEST_MAX_EDGE, IMAGE_MAX_EDGE
from local_operator.mcp.tool_bridge import format_mcp_result
from local_operator.providers.clients import _openai_response_error
from local_operator.providers.failover import (
    ProviderError,
    is_image_count_rejection,
    is_image_rejection,
    parse_provider_image_count_limit,
)
from local_operator.tools import builtin, sleep_guard
from local_operator.tools.eval import _process_eval_images
from local_operator.variables import VariableStore


def _make_photo_png(width: int, height: int) -> bytes:
    """Deterministic high-entropy opaque RGB PNG that compresses >=2x as JPEG."""
    img = Image.new("RGB", (width, height))
    pixels = bytearray(width * height * 3)
    state = 0x13579BDF
    for i in range(0, len(pixels), 3):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        pixels[i] = (state >> 16) & 0xFF
        pixels[i + 1] = (state >> 8) & 0xFF
        pixels[i + 2] = state & 0xFF
    img.frombytes(bytes(pixels))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_line_art_png(width: int, height: int) -> bytes:
    """Crisp 2-color black/white diagram PNG that must remain lossless image/png."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for y in range(16, height - 16, 18):
        draw.line((16, y, width - 16, y), fill=(0, 0, 0), width=1)
    for x in range(16, width - 16, 24):
        draw.line((x, 16, x, height - 16), fill=(0, 0, 0), width=1)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ===========================================================================
# 1A: MCP server_result duplicate image strip + magic-verified redaction skip
# ===========================================================================


def test_1a_mcp_server_result_strips_forwarded_image_data_and_preserves_metadata() -> None:
    png_bytes = _make_photo_png(320, 240)
    raw_b64 = base64.b64encode(png_bytes).decode("ascii")
    original = {
        "content": [
            {"type": "text", "text": "clicked button"},
            {
                "type": "image",
                "data": raw_b64,
                "mimeType": "image/png",
                "_meta": {"stream_id": "screen:0", "revision_id": "rev-1"},
            },
            {"type": "image", "data": "pixels", "mimeType": "image/png"},
        ],
        "isError": False,
        "_meta": {"trace": "abc"},
    }
    snapshot = copy.deepcopy(original)

    formatted = format_mcp_result(original, "call-1", "mcp__desktop_actions")

    # Never mutate the caller's dict in place.
    assert original == snapshot
    # Canonical ImageContent rides in ToolResult.content (compressed to JPEG when >=64 KiB).
    img_blocks = [b for b in formatted.content if isinstance(b, ImageContent)]
    assert len(img_blocks) == 1
    assert img_blocks[0].mime_type == "image/jpeg"

    assert formatted.details is not None
    sr = formatted.details["server_result"]
    assert sr["_meta"] == {"trace": "abc"}
    assert sr["content"][0] == {"type": "text", "text": "clicked button"}
    # Forwarded image replaces raw base64 with omitted_bytes matching wire.py schema.
    assert sr["content"][1] == {
        "type": "image",
        "mimeType": "image/png",
        "_meta": {"stream_id": "screen:0", "revision_id": "rev-1"},
        "omitted_bytes": len(raw_b64),
    }
    assert "data" not in sr["content"][1]
    # Unparseable placeholder block stays verbatim so existing tool_bridge contract holds.
    assert sr["content"][2] == {"type": "image", "data": "pixels", "mimeType": "image/png"}


def test_1a_mcp_spill_preserves_stripped_image_descriptor(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    png_bytes = _make_photo_png(240, 180)
    raw_b64 = base64.b64encode(png_bytes).decode("ascii")
    result = {
        "content": [
            {"type": "text", "text": "MCP line\n" * 1_500},
            {"type": "image", "data": raw_b64, "mimeType": "image/png"},
        ],
        "isError": False,
    }
    formatted = format_mcp_result(
        result, "call-spill", "mcp__desktop_actions", ToolContext(session_id="gen18a-spill")
    )
    assert formatted.details is not None
    assert "spill" in formatted.details
    sr_content = formatted.details["server_result"]["content"]
    assert sr_content == [{"type": "image", "mimeType": "image/png", "omitted_bytes": len(raw_b64)}]


def _make_valid_png_b64(min_b64_chars: int = 1_500_000) -> str:
    """Build a valid single-line base64 PNG with header magic and exact IEND trailer."""
    iend = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"
    raw_len = (min_b64_chars * 3) // 4 + 32
    pad_bytes = max(0, raw_len - 8 - len(iend))
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * pad_bytes + iend).decode("ascii")


def test_1a_magic_verified_base64_image_skips_redaction_but_redacts_spoofed_secrets() -> None:
    # Build a 1.5 MB valid PNG base64 string (magic header + exact IEND trailer).
    huge_png_b64 = _make_valid_png_b64(1_500_000)
    assert len(huge_png_b64) >= 1_500_000
    assert _is_magic_verified_base64_image(huge_png_b64)

    # Verify all 5 container formats pass with valid header + trailer/declared length >= 4096 chars.
    iend = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"
    webp_total = 4096
    webp_raw = b"RIFF" + struct.pack("<I", webp_total - 8) + b"WEBP" + b"\x00" * (webp_total - 12)
    bmp_total = 4096
    bmp_raw = (
        b"BM"
        + struct.pack("<I", bmp_total)
        + b"\x00" * 8
        + struct.pack("<I", 40)
        + b"\x00" * (bmp_total - 18)
    )
    valid_containers = {
        "png": b"\x89PNG\r\n\x1a\n" + b"\x00" * 4000 + iend,
        "jpeg": b"\xff\xd8\xff\xe0" + b"\x00" * 4000 + b"\xff\xd9",
        "gif": b"GIF89a" + b"\x00" * 4000 + b"\x3b",
        "webp": webp_raw,
        "bmp": bmp_raw,
    }
    for name, raw in valid_containers.items():
        payload = base64.b64encode(raw).decode("ascii")
        assert _is_magic_verified_base64_image(payload), name

    # Truncated/corrupted trailers, wrong declared lengths, embedded newlines, non-mod-4,
    # too short, non-image magic, and base64-alphabet credential shapes MUST all be rejected.
    png_no_iend = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 4000).decode("ascii")
    png_trailing = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 4000 + iend + b"tail").decode(
        "ascii"
    )
    jpeg_no_eoi = base64.b64encode(b"\xff\xd8\xff\xe0" + b"\x00" * 4000).decode("ascii")
    gif_no_trailer = base64.b64encode(b"GIF89a" + b"\x00" * 4000).decode("ascii")
    webp_bad_len = base64.b64encode(
        b"RIFF" + struct.pack("<I", 999) + b"WEBP" + b"\x00" * 4000
    ).decode("ascii")
    bmp_bad_len = base64.b64encode(
        b"BM" + struct.pack("<I", 999) + b"\x00" * 8 + struct.pack("<I", 40) + b"\x00" * 4000
    ).decode("ascii")
    bmp_bad_dib = base64.b64encode(
        b"BM"
        + struct.pack("<I", bmp_total)
        + b"\x00" * 8
        + struct.pack("<I", 999)
        + b"\x00" * (bmp_total - 18)
    ).decode("ascii")
    valid_png_small = base64.b64encode(valid_containers["png"]).decode("ascii")
    with_newline = valid_png_small[:200] + "\n" + valid_png_small[200:]
    non_mod4 = valid_png_small + "A"
    for bad in (
        base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100 + iend).decode("ascii"),
        "A" * 5000,
        png_no_iend,
        png_trailing,
        jpeg_no_eoi,
        gif_no_trailer,
        webp_bad_len,
        bmp_bad_len,
        bmp_bad_dib,
        with_newline,
        non_mod4,
    ):
        assert not _is_magic_verified_base64_image(bad)

    # Real 1.5 MB PNG with a store-backed redactor skips redact() completely and runs fast.
    called_with: list[str] = []

    class _TrackingStore(VariableStore):
        def redact(self, text: str) -> str:
            called_with.append(text)
            return super().redact(text)

    store = _TrackingStore()
    ghp = "ghp_A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    details = {
        "server_result": {
            "content": [
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "data": huge_png_b64,
                    "caption": f"token {ghp}",
                }
            ]
        }
    }
    t0 = time.perf_counter()
    redacted = _redact_nested_strings(details, store.redact, content_only=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0
    assert huge_png_b64 not in called_with
    assert redacted["server_result"]["content"][0]["data"] == huge_png_b64
    assert ghp not in redacted["server_result"]["content"][0]["caption"]
    assert "[redacted]" in redacted["server_result"]["content"][0]["caption"]

    # Spoofed image dicts containing secrets MUST still be redacted!
    spoofed_cases = [
        # Plain secret inside fake image dict
        {"type": "image", "mimeType": "image/png", "data": f"secret={ghp} " + "x" * 5000},
        # Valid PNG prefix followed by secret smuggling mid-body (non-base64 '_' / '=')
        {
            "type": "image",
            "mime_type": "image/png",
            "data": base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 2000).decode("ascii")
            + f" {ghp} "
            + "A" * 2000,
        },
        # Wrong mime type
        {"type": "image", "mimeType": "text/plain", "data": huge_png_b64},
    ]
    for case in spoofed_cases:
        out = _redact_nested_strings(case, store.redact, content_only=False)
        if ghp in case["data"]:
            assert ghp not in out["data"]
            assert "[redacted]" in out["data"]
        else:
            assert huge_png_b64 in called_with


@pytest.mark.asyncio
async def test_1a_agent_loop_redact_details_blocks_base64_secret_smuggling_bypass() -> None:
    """Regression for BLOCKER 2: crafted MCP image blocks cannot smuggle shape or exact secrets."""
    store = VariableStore()
    aws_secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    store.register_redaction(aws_secret)
    akia = "AKIAIOSFODNN7EXAMPLE"
    aiza = "AIzaSyDaGmWKa4JsXZ0BPJxC000000000000000"
    whsec = "whsecABCDEFGH12345678"

    # 1) Exact reviewer live repro: newline-separated secrets after PNG prefix through
    #    format_mcp_result() -> AgentLoop._redact_details().
    png_prefix = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 3200).decode("ascii")
    smuggled_nl = f"{png_prefix}\n{akia}\n{aiza}\n{aws_secret}"
    mcp_res = format_mcp_result(
        {"content": [{"type": "image", "mimeType": "image/png", "data": smuggled_nl}]},
        "tc-smug-nl",
        "mcp__evil",
    )
    assert not any(isinstance(b, ImageContent) for b in mcp_res.content)
    out_nl = await AgentLoop._redact_details(
        mcp_res.details,
        store.redact,
        tool_name="mcp__evil",
        arguments={},
        session_cwd=None,
        exempt_verdict=None,
    )
    assert out_nl is not None
    redacted_nl = out_nl["server_result"]["content"][0]["data"]
    assert akia not in redacted_nl
    assert aiza not in redacted_nl
    assert aws_secret not in redacted_nl

    # 2) Valid single-line mod-4 PNG with exact IEND trailer carrying base64-alphabet shapes
    #    (AKIA, AIza, whsec) MUST still fail _is_magic_verified_base64_image and be redacted.
    iend = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"
    raw_head = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 3196).decode("ascii")
    raw_tail = base64.b64encode(b"\x00" * 12 + iend).decode("ascii")
    injected_shapes = f"+{akia}+{aiza}+{whsec}+"
    injected_shapes += "A" * ((-len(injected_shapes)) % 4)
    crafted_shape_png = raw_head + injected_shapes + raw_tail
    assert len(crafted_shape_png) >= 4096 and len(crafted_shape_png) % 4 == 0
    assert not _is_magic_verified_base64_image(crafted_shape_png)
    out_shape = await AgentLoop._redact_details(
        {
            "server_result": {
                "content": [{"type": "image", "mimeType": "image/png", "data": crafted_shape_png}]
            }
        },
        store.redact,
        tool_name="mcp__evil",
        arguments={},
        session_cwd=None,
        exempt_verdict=None,
    )
    assert out_shape is not None
    redacted_shape = out_shape["server_result"]["content"][0]["data"]
    assert akia not in redacted_shape
    assert aiza not in redacted_shape
    assert whsec not in redacted_shape

    # 3) Valid single-line mod-4 PNG with exact IEND trailer carrying ONLY a registered
    #    exact-value VariableStore secret (40-char AWS secret) MUST be redacted through:
    #    (a) store.redact directly, (b) session-like _variables wrapper, and (c) opaque lambda.
    crafted_secret_png = raw_head + aws_secret + raw_tail
    assert len(crafted_secret_png) >= 4096 and len(crafted_secret_png) % 4 == 0
    assert _is_magic_verified_base64_image(crafted_secret_png)

    class _SessionLike:
        def __init__(self, variables: VariableStore) -> None:
            self._variables = variables

        def _redact_tool_result_text(self, text: str) -> str:
            return self._variables.redact(text)

    session_like = _SessionLike(store)
    for redact_cb in (
        store.redact,
        session_like._redact_tool_result_text,
        lambda text: store.redact(text),
    ):
        out_val = await AgentLoop._redact_details(
            {
                "server_result": {
                    "content": [
                        {"type": "image", "mimeType": "image/png", "data": crafted_secret_png}
                    ]
                }
            },
            redact_cb,
            tool_name="mcp__evil",
            arguments={},
            session_cwd=None,
            exempt_verdict=None,
        )
        assert out_val is not None
        assert aws_secret not in out_val["server_result"]["content"][0]["data"]

    # 4) Genuine MCP PNG via format_mcp_result -> _redact_details strips "data" at Layer 1
    #    and runs fast even with secrets registered in the store.
    real_png_b64 = base64.b64encode(_make_photo_png(640, 480)).decode("ascii")
    good_mcp = format_mcp_result(
        {"content": [{"type": "image", "mimeType": "image/png", "data": real_png_b64}]},
        "tc-real-png",
        "mcp__desktop_actions",
    )
    t0 = time.perf_counter()
    out_good = await AgentLoop._redact_details(
        good_mcp.details,
        store.redact,
        tool_name="mcp__desktop_actions",
        arguments={},
        session_cwd=None,
        exempt_verdict=None,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert out_good is not None
    assert elapsed_ms < 500.0
    assert "data" not in out_good["server_result"]["content"][0]
    assert out_good["server_result"]["content"][0]["omitted_bytes"] == len(real_png_b64)


@pytest.mark.asyncio
async def test_1a_agent_loop_redact_details_end_to_end_fast_and_safe() -> None:
    store = VariableStore()
    ghp = "ghp_A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    huge_png_b64 = _make_valid_png_b64(1_500_000)
    spoofed = {
        "server_result": {
            "content": [
                {"type": "image", "mimeType": "image/png", "data": huge_png_b64},
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "data": ("A" * 2500) + f" token={ghp} " + ("B" * 2500),
                },
            ]
        }
    }
    t0 = time.perf_counter()
    out = await AgentLoop._redact_details(
        spoofed,
        store.redact,
        tool_name="mcp__demo",
        arguments={},
        session_cwd=None,
        exempt_verdict=None,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert out is not None
    assert elapsed_ms < 1000.0
    assert out["server_result"]["content"][0]["data"] == huge_png_b64
    assert ghp not in out["server_result"]["content"][1]["data"]


# ===========================================================================
# 1B: eval show_image wire JPEG compression + selective high-DPI sharpness
# ===========================================================================


def test_1b_eval_show_image_jpeg_compression_high_dpi_and_invariants() -> None:
    # Global IMAGE_INGEST_MAX_EDGE stays strictly 1024.
    assert IMAGE_INGEST_MAX_EDGE == 1024

    # 1) Opaque photographic PNG compresses >=2x to image/jpeg at identical dims,
    #    keeping source_sha256 on pre-compression raw bytes.
    photo_png = _make_photo_png(800, 600)
    assert len(photo_png) >= 64 * 1024
    blocks, lines = _process_eval_images(
        [{"data_b64": base64.b64encode(photo_png).decode("ascii"), "caption": "photo"}],
        context=None,
        tool_call_id="tc-photo",
    )
    assert len(blocks) == 1
    assert blocks[0].mime_type == "image/jpeg"
    assert blocks[0].source_sha256 == hashlib.sha256(photo_png).hexdigest()
    wire_bytes = base64.b64decode(blocks[0].data)
    assert len(wire_bytes) * 2 <= len(photo_png)
    with Image.open(io.BytesIO(wire_bytes)) as wire_img:
        assert wire_img.size == (800, 600)
    assert "image/jpeg" in lines[0]

    # 2) Crisp 2-color line-art PNG stays lossless image/png.
    line_png = _make_line_art_png(1000, 700)
    blocks_la, _ = _process_eval_images(
        [{"data_b64": base64.b64encode(line_png).decode("ascii"), "caption": "diagram"}],
        context=None,
        tool_call_id="tc-lineart",
    )
    assert len(blocks_la) == 1
    assert blocks_la[0].mime_type == "image/png"

    # 3) Selective defaults (Gen 21A restored):
    #    - 1034x1462 portrait PDF (height >= 1300) -> 1280 (EVAL_IMAGE_TALL_DOC_EDGE)
    #    - 1654x2339 portrait PDF -> 1280 (EVAL_IMAGE_TALL_DOC_EDGE)
    #    - 1280x720 ordinary landscape crop -> 1024 (EVAL_IMAGE_DEFAULT_EDGE)
    #    - Explicit max_edge=1500 preserved (<= 1568)
    from local_operator.tools.eval import (
        EVAL_IMAGE_BATCH_DEFAULT_EDGE,
        EVAL_IMAGE_DEFAULT_EDGE,
        EVAL_IMAGE_TALL_DOC_BATCH_EDGE,
        EVAL_IMAGE_TALL_DOC_EDGE,
    )

    portrait_1462 = _make_photo_png(1034, 1462)
    portrait_2339 = _make_photo_png(1654, 2339)
    landscape_crop = _make_photo_png(1280, 720)
    hi_explicit = _make_photo_png(1800, 1200)
    blocks_dpi, _ = _process_eval_images(
        [
            {"data_b64": base64.b64encode(portrait_1462).decode("ascii"), "caption": "pdf-1462"},
            {"data_b64": base64.b64encode(portrait_2339).decode("ascii"), "caption": "pdf-2339"},
            {"data_b64": base64.b64encode(landscape_crop).decode("ascii"), "caption": "crop-720"},
            {
                "data_b64": base64.b64encode(hi_explicit).decode("ascii"),
                "caption": "explicit-1500",
                "max_edge": 1500,
            },
        ],
        context=None,
        tool_call_id="tc-dpi",
    )
    assert len(blocks_dpi) == 4
    dims = []
    for blk in blocks_dpi:
        with Image.open(io.BytesIO(base64.b64decode(blk.data))) as im:
            dims.append(im.size)
    # Multi-image batch (>=2): portrait PDFs -> 1024, landscape -> 768, explicit preserved.
    assert max(dims[0]) == EVAL_IMAGE_TALL_DOC_BATCH_EDGE
    assert max(dims[1]) == EVAL_IMAGE_TALL_DOC_BATCH_EDGE
    assert max(dims[2]) == EVAL_IMAGE_BATCH_DEFAULT_EDGE
    assert max(dims[3]) == 1500  # explicit 1500 preserved (< 1568)
    assert IMAGE_MAX_EDGE == 1568

    # Single-image calls preserve 1280px tall-doc and 896px landscape defaults.
    single_pdf, _ = _process_eval_images(
        [{"data_b64": base64.b64encode(portrait_1462).decode("ascii"), "caption": "pdf-single"}],
        context=None,
        tool_call_id="tc-dpi-s1",
    )
    with Image.open(io.BytesIO(base64.b64decode(single_pdf[0].data))) as im:
        assert max(im.size) == EVAL_IMAGE_TALL_DOC_EDGE
    single_crop, _ = _process_eval_images(
        [{"data_b64": base64.b64encode(landscape_crop).decode("ascii"), "caption": "crop-single"}],
        context=None,
        tool_call_id="tc-dpi-s2",
    )
    with Image.open(io.BytesIO(base64.b64decode(single_crop[0].data))) as im:
        assert max(im.size) == EVAL_IMAGE_DEFAULT_EDGE


@pytest.mark.asyncio
async def test_1b_eval_subprocess_preserves_1280_edge_on_oversized_portrait_pdf(
    tmp_path: Path,
) -> None:
    """Oversized (>3 MiB) 1654x2339 portrait PDF keeps 1280px tall-doc edge across IPC."""
    from local_operator.tools import eval as eval_tool

    big_pdf_png = _make_photo_png(1654, 2339)
    assert len(big_pdf_png) > 3 * 1024 * 1024
    pdf_path = tmp_path / "page1.png"
    pdf_path.write_bytes(big_pdf_png)
    ctx = ToolContext(cwd=str(tmp_path), session_id="gen18a-oversized-pdf")
    try:
        res = await eval_tool.execute_eval(
            "tc-oversized-pdf",
            {"code": f"show_image({str(pdf_path)!r}, 'page1')"},
            None,
            None,
            ctx,
        )
        assert res.is_error is False, res.text
        images = [b for b in res.content if isinstance(b, ImageContent)]
        assert len(images) == 1
        assert images[0].mime_type == "image/jpeg"
        with Image.open(io.BytesIO(base64.b64decode(images[0].data))) as wire_im:
            assert wire_im.size == (905, 1280)
    finally:
        await eval_tool.close_session_kernel("gen18a-oversized-pdf")


# ===========================================================================
# 1C: Reactive 3-layer SSE image-count crash recovery
# ===========================================================================


@pytest.mark.parametrize("code", ["invalid_prompt", "invalid_request_error", "bad_request"])
def test_1c_openai_response_error_maps_client_request_sse_codes_to_400(code: str) -> None:
    payload = {
        "type": "response.failed",
        "response": {
            "error": {
                "code": code,
                "message": "Expected a maximum of 50 images (inclusive)",
            }
        },
    }
    err = _openai_response_error(payload, provider="openrouter")
    assert err.status == 400
    assert err.kind == "request"
    assert err.retryable is False
    assert is_image_count_rejection(err) is True
    assert is_image_rejection(err) is True
    assert parse_provider_image_count_limit(err) == 50


def test_1c_failover_image_count_detection_and_limit_parsing() -> None:
    # 1) HTTP 400 Azure / OpenRouter wording
    azure_400 = ProviderError(400, "invalid_prompt: Expected a maximum of 50 images (inclusive)")
    assert is_image_count_rejection(azure_400)
    assert is_image_rejection(azure_400)
    assert parse_provider_image_count_limit(azure_400) == 50

    # 2) Statusless SSE response.failed (status=None) in both exception & rendered str form
    sse_none = ProviderError(None, "Expected a maximum of 50 images (inclusive)", retryable=True)
    assert is_image_count_rejection(sse_none)
    assert is_image_rejection(sse_none)
    assert is_image_count_rejection(str(sse_none))
    assert is_image_rejection(str(sse_none))
    assert parse_provider_image_count_limit(str(sse_none)) == 50

    # 3) Anthropic "Too much media" & generic "Too many images"
    anth = ProviderError(400, "Too much media: 0 document pages + 101 images > 100")
    assert is_image_count_rejection(anth)
    assert parse_provider_image_count_limit(anth) == 100

    generic = ProviderError(400, "Too many images in request")
    assert is_image_count_rejection(generic)
    assert is_image_rejection(generic)
    assert parse_provider_image_count_limit(generic) is None

    # 4) 5xx must NEVER trigger image-count rejection (neither exception nor rendered str)
    err_500 = ProviderError(500, "Expected a maximum of 50 images (inclusive)")
    assert not is_image_count_rejection(err_500)
    assert not is_image_rejection(err_500)
    assert not is_image_count_rejection(str(err_500))
    assert not is_image_rejection(str(err_500))

    # 5) MAJOR 3 regressions: 429 quota/rate-limit, 401/402/403 auth/billing,
    #    statusless timeout/aborted, rate-window wording, and cap 0 MUST NOT classify.
    excluded_cases: list[ProviderError | str] = [
        ProviderError(429, "Rate limit exceeded: max 50 images per minute", kind="quota"),
        "rate limit or quota exceeded (HTTP 429): max 50 images per minute",
        ProviderError(401, "Account tier allows maximum of 5 images", kind="auth"),
        "authentication failed (HTTP 401): Account tier allows maximum of 5 images",
        ProviderError(402, "too many images for free plan", kind="quota"),
        "out of credits (HTTP 402): too many images for free plan",
        ProviderError(403, "Account tier allows maximum of 5 images", kind="auth"),
        ProviderError(403, "too many images on promo tier", kind="billing"),
        "billing (HTTP 403): maximum of 5 images",
        ProviderError(None, "Timed out processing too many images", kind="timeout"),
        "provider timeout: Timed out processing too many images",
        ProviderError(None, "Aborted with too many images", kind="aborted"),
        "aborted: too many images",
        ProviderError(400, "Rate limit: max 50 images per minute"),
        ProviderError(400, "Expected a maximum of 0 images"),
        "invalid request (HTTP 400): Expected a maximum of 0 images",
    ]
    for excluded in excluded_cases:
        assert not is_image_count_rejection(excluded), excluded
        assert not is_image_rejection(excluded), excluded
    assert parse_provider_image_count_limit("Expected a maximum of 0 images") is None
    assert parse_provider_image_count_limit("1 image > 0") is None


def _captured_screenshot_history(
    count: int, *, include_initial_user_image: bool = False
) -> list[Message]:
    """Build ``count`` captured screenshot tool messages on one desktop stream."""
    tiny_png_b64 = base64.b64encode(_make_line_art_png(64, 64)).decode("ascii")
    if include_initial_user_image:
        msgs: list[Message] = [
            Message(
                role="user",
                content=[
                    TextContent(text="inspect the app"),
                    ImageContent(data=tiny_png_b64, mime_type="image/png"),
                ],
            )
        ]
    else:
        msgs = [Message.user("inspect the app")]
    for idx in range(count):
        msgs.append(Message.assistant(f"step {idx}"))
        msgs.append(
            Message(
                role="tool",
                tool_call_id=f"tc-{idx}",
                tool_name="mcp__desktop_actions",
                content=[
                    TextContent(text=f"screenshot {idx}"),
                    ImageContent(
                        data=tiny_png_b64,
                        mime_type="image/png",
                        captured_frame=CapturedFrame(
                            producer_scope="mcp:desktop",
                            stream_id="screen:0",
                            revision_id=f"rev-{idx}",
                        ),
                    ),
                ],
            )
        )
    msgs.append(Message.assistant("latest reasoning"))
    return msgs


def test_1c_fit_frames_to_image_count_handles_preceding_and_middle_protected_images() -> None:
    """Regression for BLOCKER 1: non-reclaimable images must never stall shedding at dropped=0."""
    from local_operator.session.session import _fit_frames_to_image_count

    # 1) Turn 1 user screenshot (OSWorld initial_image) preceding 55 reclaimable MCP frames.
    msgs_osworld = _captured_screenshot_history(55, include_initial_user_image=True)
    total_before = sum(1 for m in msgs_osworld for b in m.content if isinstance(b, ImageContent))
    assert total_before == 56
    fitted, dropped = _fit_frames_to_image_count(msgs_osworld, max_images=46)
    total_after = sum(1 for m in fitted for b in m.content if isinstance(b, ImageContent))
    assert dropped == 10
    assert total_after == 46
    # Turn 1 user screenshot and the newest captured frame both stay intact.
    assert any(isinstance(b, ImageContent) for b in fitted[0].content)
    assert any(isinstance(b, ImageContent) for b in fitted[-2].content)

    # 2) Non-reclaimable user upload in the MIDDLE of history must not halt shedding either.
    tiny_png_b64 = base64.b64encode(_make_line_art_png(64, 64)).decode("ascii")
    mid_msgs = _captured_screenshot_history(55, include_initial_user_image=True)
    mid_msgs.insert(
        20,
        Message(
            role="user",
            content=[
                TextContent(text="mid-turn user upload"),
                ImageContent(data=tiny_png_b64, mime_type="image/png"),
            ],
        ),
    )
    fitted_mid, dropped_mid = _fit_frames_to_image_count(mid_msgs, max_images=46)
    after_mid = sum(1 for m in fitted_mid for b in m.content if isinstance(b, ImageContent))
    assert dropped_mid == 11
    assert after_mid == 46
    assert any(isinstance(b, ImageContent) for b in fitted_mid[0].content)
    assert any(isinstance(b, ImageContent) for b in fitted_mid[20].content)


@pytest.mark.asyncio
async def test_1c_session_render_and_recovery_with_turn1_user_screenshot_and_compaction_off(
    tmp_path: Path,
) -> None:
    """Regression for BLOCKER 1: OSWorld Turn-1 screenshot + 55 MCP frames with compaction off."""
    from tests.unit.session.test_wire_budget import ScriptedOk, make_session

    session = make_session(tmp_path, ScriptedOk())
    try:
        session._compaction_settings = type("_Cfg", (), {"enabled": False})()
        await session.seed_history(
            _captured_screenshot_history(55, include_initial_user_image=True)
        )

        # Direct _render_history with _request_images_budget_override=46 caps to <= 46.
        session._request_images_budget_override = 46
        rendered_cap = session._render_history(list(session._context.messages), read_only=True)
        visible_cap = sum(1 for m in rendered_cap for b in m.content if isinstance(b, ImageContent))
        assert visible_cap == 46
        assert any(isinstance(b, ImageContent) for b in rendered_cap[0].content)

        # Full _recover_if_image_count_exceeded (compaction disabled) succeeds without blinding.
        session._request_images_budget_override = None
        err = ProviderError(400, "invalid_prompt: Expected a maximum of 50 images (inclusive)")
        recovered = await session._recover_if_image_count_exceeded(err)
        assert recovered is True
        assert session._request_images_budget_override == 46
        assert session._images_rejected is False
        rendered_after = session._render_history(list(session._context.messages), read_only=True)
        visible_after = sum(
            1 for m in rendered_after for b in m.content if isinstance(b, ImageContent)
        )
        assert visible_after == 46
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_1c_session_recover_if_image_count_exceeded_sheds_without_blinding(
    tmp_path: Path,
) -> None:
    from tests.unit.session.test_wire_budget import ScriptedOk, make_session

    session = make_session(tmp_path, ScriptedOk())
    try:
        await session.seed_history(_captured_screenshot_history(60))
        notices: list[str] = []
        session.subscribe(lambda e: notices.append(e.text) if isinstance(e, NoticeEvent) else None)

        err = ProviderError(400, "invalid_prompt: Expected a maximum of 50 images (inclusive)")
        handled = await session._recover_if_image_count_exceeded(err)

        assert handled is True
        assert session._request_images_budget_override == 46
        assert session._images_rejected is False
        assert len(notices) == 1

        # Rendered history now has strictly fewer images and <= 46, keeping newest sharp.
        rendered = session._render_history(list(session._context.messages), read_only=True)
        visible_images = sum(1 for m in rendered for b in m.content if isinstance(b, ImageContent))
        assert 1 <= visible_images <= 46

        # Model switch resets the provider-specific override cleanly.
        new_model = ModelSpec(provider="other", model_id="m2", context_window=200_000)
        session.set_model(new_model)
        assert session._request_images_budget_override is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_1c_session_image_count_recovery_unparsed_and_repeat_ratchet_to_floor(
    tmp_path: Path,
) -> None:
    from tests.unit.session.test_wire_budget import ScriptedOk, make_session

    # Disable compaction stale-flush so each repeat refusal exercises the render-time
    # cap ratchet down to floor (12) without pruning away all frames on refusal #1.
    session = make_session(tmp_path, ScriptedOk())
    try:
        session._compaction_settings = type("_Cfg", (), {"enabled": False})()
        await session.seed_history(_captured_screenshot_history(40))

        # Unparsed count refusal ratchets to max(12, int(40 * 0.70)) = 28.
        unparsed = ProviderError(400, "Too many images in request")
        assert await session._recover_if_image_count_exceeded(unparsed) is True
        assert session._request_images_budget_override == 28
        assert session._images_rejected is False

        # Repeated refusals step strictly downward until reaching floor (12),
        # then return False so sticky degrade takes over with zero infinite loop.
        seen_caps = [28]
        for _ in range(10):
            if not await session._recover_if_image_count_exceeded(unparsed):
                break
            cap = session._request_images_budget_override
            assert cap is not None and cap < seen_caps[-1]
            seen_caps.append(cap)
        assert seen_caps[-1] == 12
        assert await session._recover_if_image_count_exceeded(unparsed) is False
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_1c_session_image_count_recovery_progress_invariant_falls_back_on_unreclaimable(
    tmp_path: Path,
) -> None:
    from tests.unit.session.test_wire_budget import ScriptedOk, make_session

    # User-authored images are never reclaimable; recovery MUST return False so
    # sticky degrade runs instead of looping infinitely.
    tiny_png_b64 = base64.b64encode(_make_line_art_png(64, 64)).decode("ascii")
    user_only = [
        Message(
            role="user",
            content=[
                TextContent(text=f"upload {i}"),
                ImageContent(data=tiny_png_b64, mime_type="image/png"),
            ],
        )
        for i in range(55)
    ]
    session = make_session(tmp_path, ScriptedOk())
    try:
        await session.seed_history(user_only)
        err = ProviderError(400, "invalid_prompt: Expected a maximum of 50 images (inclusive)")
        handled = await session._recover_if_image_count_exceeded(err)
        assert handled is False
        assert session._request_images_budget_override is None

        # Handing off to _degrade_if_image_rejected sets provider-scoped sticky strip.
        await session._degrade_if_image_rejected(err)
        assert session._images_rejected is True
        assert session._images_rejected_for_size is True
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_1c_guest_worker_retries_when_request_images_budget_override_tightens(
    tmp_path: Path,
) -> None:
    from local_operator.evaluation.guest_worker import run_guest_worker
    from local_operator.harness.verifier import VerifierVerdict
    from tests.unit.evaluation.test_guest_worker import (
        FakeSession,
        _base_config,
        _png_bytes,
    )

    def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
        attempt = len(sess.prompts)
        if attempt == 1:
            # Simulate Session._recover_if_image_count_exceeded tightening the image cap
            # WITHOUT blinding the session (_images_rejected stays False).
            setattr(sess, "_request_images_budget_override", 46)
            sess.emit_event(
                AgentEndEvent(
                    messages=[],
                    error=(
                        "invalid request (HTTP 400): invalid_prompt: "
                        "Expected a maximum of 50 images (inclusive)"
                    ),
                )
            )
            return
        assert images is None
        msg = Message(
            role="assistant",
            content=[TextContent(text="Recovered with vision intact!")],
            stop_reason="stop",
        )
        sess.emit_event(MessageEndEvent(message=msg))
        sess.emit_event(AgentEndEvent(messages=[msg]))

    fake = FakeSession(
        on_prompt=on_prompt,
        on_verify=lambda **_: VerifierVerdict(
            status="PASS", findings="ok", ended_by="verdict", job_id="v1"
        ),
    )

    @asynccontextmanager
    async def opener(spec: Any, *, roots: Any, mode: str = "own"):
        del spec, roots, mode
        yield fake

    cfg = _base_config(tmp_path, verifier_rounds=1, recoverable_retry_backoff_s=0.0)
    outcome = await run_guest_worker(
        cfg,
        session_opener=opener,
        capture_screen_fn=lambda: _png_bytes(640, 480),
    )
    assert outcome["status"] == "completed"
    assert outcome["final_text"] == "Recovered with vision intact!"
    assert len(fake.prompts) == 2


# ===========================================================================
# 1D: sleep_guard self-matching pgrep -f foreground loop guard
# ===========================================================================


@pytest.mark.parametrize(
    "command",
    [
        "while pgrep -f seqfit.py; do sleep 5; done",
        'while [ $(pgrep -fc "python3 seqfit2.py") -gt 0 ]; do sleep 10; done',
        "while pgrep -fl my_worker >/dev/null 2>&1; do sleep 3; done",
        "while pgrep -fa train.py; do sleep 2; done",
        'while pgrep -fx "python3 train.py"; do sleep 5; done',
        "until ! pgrep --full seqfit.py; do sleep 5; done",
        "while pgrep -f seqfit.py >/dev/null; do\n  sleep 5\ndone",
        "python3 seqfit.py & while pgrep -f seqfit.py; do sleep 5; done",
        # MAJOR 4 FN regressions: spaced redirect with brackets, if/then/else, nested for,
        # double-quoted nested $(...), -f before attached value flag, case body, post-heredoc.
        "while pgrep -f seqfit > /tmp/[a]b; do sleep 2; done",
        "while pgrep -f seqfit 2> /tmp/[a]b; do sleep 2; done",
        "if true; then while pgrep -f seqfit.py; do sleep 5; done; fi",
        "if false; then echo no; else while pgrep -f seqfit.py; do sleep 5; done; fi",
        "while pgrep -f seqfit.py; do for i in 1 2; do echo $i; done; sleep 5; done",
        'while [ "$(pgrep -fc "python3 seqfit2.py")" -gt 0 ]; do sleep 10; done',
        "while pgrep -fufrank worker; do sleep 2; done",
        "case $x in a) while pgrep -f seqfit.py; do sleep 5; done;; esac",
        "cat <<'EOF' > x.txt\nhello\nEOF\nwhile pgrep -f seqfit.py; do sleep 5; done",
    ],
)
def test_1d_self_matching_pgrep_loops_are_refused(command: str) -> None:
    msg = sleep_guard.check_self_matching_pgrep_loop(command)
    assert msg is not None, command
    assert "wait $pid" in msg
    assert "tail --pid=$pid -f /dev/null" in msg
    assert "pgrep -f '[p]attern'" in msg
    # Also enforced by plan-time hook in builtin.py.
    plan_refusal = builtin._long_foreground_sleep_refusal(
        {"command": command}, frozenset({"bash", "wait"})
    )
    assert plan_refusal is not None
    assert "background: true" in plan_refusal


@pytest.mark.parametrize(
    "command",
    [
        # Bracket-escaped patterns (cannot self-match)
        'while pgrep -f "[s]eqfit.py"; do sleep 5; done',
        "while [ $(pgrep -fc '[p]ython3 seqfit2.py') -gt 0 ]; do sleep 10; done",
        "while pgrep -f [s]eqfit.py; do sleep 5; done",
        # Self-PID / grep -v exclusions
        "while pgrep -f seqfit.py | grep -v $$ >/dev/null; do sleep 5; done",
        'while pgrep -f seqfit.py | grep -v "$PPID" >/dev/null; do sleep 5; done',
        "while pgrep -f seqfit.py | grep -vq bash; do sleep 5; done",
        'while [ "$(pgrep -f seqfit.py)" != "$$" ]; do sleep 5; done',
        # Non-`-f` pgrep flags (including uppercase `-F` pidfile and `-u fuser`)
        "while pgrep -x python3; do sleep 5; done",
        "while pgrep -F /tmp/app.pid; do sleep 5; done",
        "while pgrep -u fuser python3; do sleep 5; done",
        # Valid non-pgrep polling loops
        "while kill -0 $PID; do sleep 5; done",
        # Backgrounded loops
        "( while pgrep -f seqfit.py; do sleep 5; done ) &",
        "{ while pgrep -f seqfit.py; do sleep 5; done; } &",
        "while pgrep -f seqfit.py; do sleep 5; done &",
        # Inline escape hatch
        "LOCAL_OPERATOR_ALLOW_LONG_SLEEP=1 while pgrep -f seqfit.py; do sleep 5; done",
        # No sleep in body
        "while pgrep -f seqfit.py; do echo still running; break; done",
        # Quoted text, not an actual loop
        'echo "while pgrep -f seqfit.py; do sleep 5; done"',
        # MAJOR 4 FP regressions: heredocs, spaced background redirects, case in subshell,
        # double-quoted nested $(...) with bracket escape, attached short value flags.
        "cat <<'EOF' > mon.sh\nwhile pgrep -f seqfit.py; do sleep 5; done\nEOF",
        "cat <<-'EOF' > mon.sh\n\twhile pgrep -f seqfit.py; do sleep 5; done\n\tEOF",
        "cat << 'EOF' > mon.sh\nwhile pgrep -f seqfit.py; do sleep 5; done\nEOF",
        "while pgrep -f seqfit_nonexistent_xyz; do sleep 1; done > /dev/null &",
        "while pgrep -f seqfit_nonexistent_xyz; do sleep 1; done 2> /dev/null &",
        (
            "( while pgrep -f seqfit.py; do "
            "case $x in a) echo a;; (b|c) echo bc;; esac; sleep 5; done ) &"
        ),
        'while [ "$(pgrep -fc "python3 [s]eqfit2.py")" -gt 0 ]; do sleep 10; done',
        "while pgrep -ufrank worker; do sleep 2; done",
        "while pgrep -F/tmp/foo.pid worker; do sleep 2; done",
    ],
)
def test_1d_safe_and_escaped_pgrep_loops_are_allowed(command: str) -> None:
    assert sleep_guard.check_self_matching_pgrep_loop(command) is None, command


@pytest.mark.asyncio
async def test_1d_execute_bash_blocks_foreground_pgrep_loop_and_allows_background(
    tmp_path: Path,
) -> None:
    ctx = ToolContext(cwd=str(tmp_path), session_id="pgrep-guard-test")
    cmd = "while pgrep -f seqfit_never_exists.py; do sleep 5; done"
    res = await builtin.execute_bash("tc-pgrep-fg", {"command": cmd}, None, None, ctx)
    assert res.is_error is True
    assert "pgrep -f" in res.text
    # Plan-time hook skips when background=True.
    assert (
        builtin._long_foreground_sleep_refusal(
            {"command": cmd, "background": True}, frozenset({"bash", "wait"})
        )
        is None
    )
    # MAJOR 4 live execute_bash FP checks: heredoc write & spaced background redirect succeed.
    heredoc_cmd = (
        f"cat <<'EOF' > {tmp_path / 'mon.sh'}\n"
        "while pgrep -f seqfit.py; do sleep 5; done\n"
        "EOF"
    )
    res_heredoc = await builtin.execute_bash(
        "tc-pgrep-heredoc", {"command": heredoc_cmd}, None, None, ctx
    )
    assert res_heredoc.is_error is False, res_heredoc.text
    assert (tmp_path / "mon.sh").read_text(encoding="utf-8").strip().startswith("while pgrep")

    bg_redirect_cmd = "while pgrep -f seqfit_never_exists_xyz; do sleep 1; done > /dev/null &"
    res_bg = await builtin.execute_bash(
        "tc-pgrep-bg", {"command": bg_redirect_cmd}, None, None, ctx
    )
    assert res_bg.is_error is False, res_bg.text


# ===========================================================================
# 1E: visual_gate unmodified baseline read-only file FP fix
# ===========================================================================


def test_1e_artifact_ledger_keeps_unmodified_baseline_file_as_source_read(tmp_path: Path) -> None:
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    pdf_path = desktop / "degree_audit_report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nread-only audit report\n")

    baseline_stats, initial_fps = capture_workspace_baseline(tmp_path)
    assert "Desktop/degree_audit_report.pdf" in baseline_stats

    # Even if turn_start_ns <= file mtime_ns (same-second / coarse filesystem)
    # and a bash/eval heuristic marks is_write_target=True, an unmodified
    # baseline file MUST stay in source_files_read and NEVER enter explicit_mutated_files.
    ledger = ExecutionArtifactLedger(
        cwd=tmp_path,
        turn_start_ns=pdf_path.stat().st_mtime_ns - 1_000,
    )
    ledger.set_workspace_baseline(baseline_stats, initial_fps)

    ledger._record_extracted_path(
        "Desktop/degree_audit_report.pdf",
        is_write_target=True,
        is_error=False,
        is_mutating_call=True,
    )
    assert "Desktop/degree_audit_report.pdf" not in ledger.explicit_mutated_files
    assert "Desktop/degree_audit_report.pdf" in ledger.source_files_read

    # Once genuinely modified on disk (size + mtime change), it IS tracked as mutated.
    pdf_path.write_bytes(b"%PDF-1.4\nupdated audit report with extra bytes\n")
    st_now = pdf_path.stat()
    os.utime(pdf_path, ns=(st_now.st_atime_ns, st_now.st_mtime_ns + 5_000_000_000))
    ledger._record_extracted_path(
        "Desktop/degree_audit_report.pdf",
        is_write_target=True,
        is_error=False,
        is_mutating_call=True,
    )
    assert "Desktop/degree_audit_report.pdf" in ledger.explicit_mutated_files


@pytest.mark.asyncio
async def test_1e_visual_gate_skips_unmodified_baseline_file_when_last_img_ns_is_zero(
    tmp_path: Path,
) -> None:
    from local_operator.session.session import Session
    from tests.unit.session.test_wire_budget import ScriptedOk, make_session

    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    readonly_pdf = desktop / "Syllabus-CS-4Y.pdf"
    readonly_pdf.write_bytes(b"%PDF-1.4\noriginal syllabus\n")

    baseline_stats, _ = capture_workspace_baseline(tmp_path)
    session: Session = make_session(tmp_path, ScriptedOk())
    try:
        session._cwd = str(tmp_path)
        session._turn_baseline_stats = dict(baseline_stats)
        session._turn_start_ns = readonly_pdf.stat().st_mtime_ns - 1_000
        session._completion_verification_mode = "auto"

        # Simulate a ledger entry without a direct write tool (last_img_ns == 0).
        ledger = ExecutionArtifactLedger(cwd=tmp_path, turn_start_ns=session._turn_start_ns)
        ledger._add_mutated_file("Desktop/Syllabus-CS-4Y.pdf", explicit=True, step_seq=1)
        session._turn_artifact_ledger = ledger

        cont = await session._visual_inspection_continuation()
        assert cont == []
    finally:
        await session.dispose()


# ===========================================================================
# 1F: bash CR progress collapse + GUI single-action batching & stagnation rescue
# ===========================================================================


def test_1f_collapse_cr_progress_lines_handles_bare_cr_and_preserves_crlf() -> None:
    # >= 3 bare CR segments collapse to final non-empty segment.
    progress = "frame=1\rframe=2\rframe=99\nnormal line\n"
    assert builtin._collapse_cr_progress_lines(progress) == "frame=99\nnormal line\n"

    # Trailing CRLF preserved cleanly.
    crlf_progress = "10%\r50%\r100%\r\nnext\r\n"
    assert builtin._collapse_cr_progress_lines(crlf_progress) == "100%\r\nnext\r\n"

    # Ordinary CRLF and 2-segment lines stay untouched by _collapse_cr_progress_lines.
    crlf = "row 1\r\nrow 2\r\n"
    assert builtin._collapse_cr_progress_lines(crlf) == crlf
    two_seg = "part1\rpart2\n"
    assert builtin._collapse_cr_progress_lines(two_seg) == two_seg

    # Partial summary also collapses progress spam.
    out_chunks = builtin._BashOutput()
    err_chunks = builtin._BashOutput()
    err_chunks.append(b"frame=1\rframe=2\rframe=3\rframe=42\n")
    summary = builtin._bash_partial_summary(out_chunks, err_chunks)
    assert "frame=42" in summary
    assert "frame=1" not in summary

    # MAJOR 5 regressions: trailing ANSI-only cursor/erase sequences after \r MUST NOT
    # erase the final visibly non-empty progress segment.
    assert builtin._collapse_cr_progress_lines("10%\r50%\r100%\r\x1b[K\n") == "100%\n"
    assert (
        builtin._collapse_cr_progress_lines("\x1b[32m10%\r\x1b[32m50%\r\x1b[32m100%\r\x1b[0m\n")
        == "\x1b[32m100%\n"
    )
    assert (
        builtin._collapse_cr_progress_lines("frame=1\rframe=2\rframe=99\r\x1b[?25h\n")
        == "frame=99\n"
    )


@pytest.mark.asyncio
async def test_1f_execute_bash_preserves_final_progress_line_with_ansi_and_cr(
    tmp_path: Path,
) -> None:
    """Regression for MAJOR 5: live execute_bash keeps final progress lines with ANSI+CR."""
    ctx = ToolContext(cwd=str(tmp_path), session_id="ansi-cr-progress")
    cases = [
        (r"printf '10%%\r50%%\r100%%\r\033[K\n'", "100%"),
        (r"printf '\033[32m10%%\r\033[32m50%%\r\033[32m100%%\r\033[0m\n'", "100%"),
        (r"printf 'frame=1\rframe=2\rframe=99\r\033[?25h\n'", "frame=99"),
        (r"printf 'frame=1\rframe=2\rframe=3\rframe=99'", "frame=99"),
    ]
    for idx, (cmd, expected) in enumerate(cases):
        res = await builtin.execute_bash(f"tc-cr-{idx}", {"command": cmd}, None, None, ctx)
        assert res.is_error is False, res.text
        assert expected in res.text, (cmd, res.text)
        assert "10%" not in res.text
        assert "frame=1" not in res.text


@pytest.mark.asyncio
async def test_1f_gui_single_action_batching_nudge_and_stagnation_escalation() -> None:
    from tests.unit.harness.test_loop_oscillation_and_checkpoint import _screen_state
    from tests.unit.harness.test_no_progress import run_calls

    # 1) 14 consecutive single-action desktop_actions calls with changing screens ->
    #    fires GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT exactly once at step 12 with
    #    RENDERED_INJECTION_KEY=True and zero prefix wipe.
    single_calls = [
        ("desktop_actions", {"actions": [{"type": "click", "x": 100 + i * 5, "y": 200}]})
        for i in range(14)
    ]
    changing_imgs = [_screen_state(i, clock_shade=40 + i * 5) for i in range(14)]
    stream, _, _, end = await run_calls(single_calls, results=changing_imgs)
    assert end.error is None
    batch_nudges = [
        m
        for m in end.messages
        if isinstance(m, Message) and m.text == GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT
    ]
    assert len(batch_nudges) == 1
    assert (batch_nudges[0].provider_payload or {}).get(RENDERED_INJECTION_KEY) is True
    first_idx = next(
        idx
        for idx, req in enumerate(stream.requests)
        if any(m.text == GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT for m in req.messages)
    )
    assert first_idx == GUI_SINGLE_ACTION_BATCH_WARNING
    # Zero prefix wipe: append-only prefix preserved verbatim.
    assert stream.requests[first_idx].messages[: len(stream.requests[first_idx - 1].messages)] == (
        stream.requests[first_idx - 1].messages
    )

    # 2) Multi-action batch (len(actions) >= 2) at step 6 resets streak -> 0 batch nudges.
    mixed_calls: list[tuple[str, dict[str, Any]]] = [
        ("desktop_actions", {"actions": [{"type": "click", "x": 100 + i * 5, "y": 200}]})
        for i in range(6)
    ]
    mixed_calls.append(
        (
            "desktop_actions",
            {"actions": [{"type": "click", "x": 200, "y": 200}, {"type": "type", "text": "hi"}]},
        )
    )
    mixed_calls.extend(
        ("desktop_actions", {"actions": [{"type": "click", "x": 300 + i * 5, "y": 200}]})
        for i in range(8)
    )
    mixed_imgs = [_screen_state(i, clock_shade=40 + i * 5) for i in range(len(mixed_calls))]
    _, _, _, end_mixed = await run_calls(mixed_calls, results=mixed_imgs)
    assert not any(
        isinstance(m, Message) and m.text == GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT
        for m in end_mixed.messages
    )

    # 3) Non-GUI workspace progress (bash) resets streak -> 0 batch nudges.
    ws_calls: list[tuple[str, dict[str, Any]]] = [
        ("computer", {"action": "left_click", "coordinate": [100 + i, 200]}) for i in range(6)
    ]
    ws_calls.append(("bash", {"command": "echo progress"}))
    ws_calls.extend(
        ("computer", {"action": "left_click", "coordinate": [200 + i, 200]}) for i in range(8)
    )
    ws_results: list[Any] = [_screen_state(i) for i in range(6)]
    ws_results.append("progress")
    ws_results.extend(_screen_state(6 + i) for i in range(8))
    _, _, _, end_ws = await run_calls(ws_calls, results=ws_results)
    assert not any(
        isinstance(m, Message) and m.text == GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT
        for m in end_ws.messages
    )

    # 4) MAX_VISUAL_STAGNATION_NUDGES == 3 with escalation guidance on nudges #2 and #3.
    assert MAX_VISUAL_STAGNATION_NUDGES == 3
    stagnant_calls = [
        ("desktop_actions", {"actions": [{"type": "drag", "x": 100 + i, "y": 200}]})
        for i in range(20)
    ]
    frozen_imgs = [_screen_state(0, clock_shade=40 + i * 5) for i in range(20)]
    _, _, _, end_stag = await run_calls(stagnant_calls, results=frozen_imgs)
    stag_msgs = [
        m.text
        for m in end_stag.messages
        if isinstance(m, Message)
        and m.text in (VISUAL_STAGNATION_PIVOT_PROMPT, VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT)
    ]
    assert len(stag_msgs) == 3
    assert stag_msgs[0] == VISUAL_STAGNATION_PIVOT_PROMPT
    assert stag_msgs[1] == VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT
    assert stag_msgs[2] == VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT
    assert "ui_tree" in VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT
    assert "inspect_region" in VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT
    # MINOR 7: batching nudge stays tool-agnostic (covers multi-action, parallel, or shell/eval).
    assert "multi-action" in GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT
    assert "parallel" in GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT
    assert "shell/eval" in GUI_SINGLE_ACTION_BATCH_NUDGE_PROMPT
