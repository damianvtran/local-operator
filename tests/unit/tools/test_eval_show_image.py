"""End-to-end tests for inline ``show_image()`` inside the persistent ``eval`` kernel.

Exercises the REAL worker subprocess + parent ``eval.py`` pipeline (no fake
kernel) across all supported input types, edge clamping, caps, secret
scrubbing, corrupt-byte degradation, background refusal, and ``source_sha256``
provenance.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from PIL import Image

from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.types import (
    ImageContent,
    TextContent,
    ToolContext,
    ToolResult,
)
from local_operator.imaging import IMAGE_MAX_EDGE
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker
from local_operator.variables import VariableStore

SESSION = "eval-show-image"


@pytest_asyncio.fixture(autouse=True)
async def _clean_kernel_registry():
    """Isolate the kernel registry and terminate every spawned worker."""
    eval_tool._KERNELS.clear()
    eval_tool._LOST_KERNELS.clear()
    eval_tool._ACTIVE_KERNELS.clear()
    eval_tool._CLOSE_ON_RETURN.clear()
    eval_tool._SERVED_KERNEL_KEYS.clear()
    yield
    for kernel in list(eval_tool._KERNELS.values()):
        await eval_tool._close_kernel(kernel)
    eval_tool._KERNELS.clear()
    for task in list(eval_tool._CLOSING):
        task.cancel()


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    return ToolContext(cwd=str(tmp_path), session_id=SESSION)


async def _call(context: ToolContext, code: str) -> ToolResult:
    tool = eval_tool.build_eval_tool()
    return await tool.execute(  # type: ignore[operator]
        "call-img", {"code": code}, None, None, context
    )


def _make_png_bytes(
    width: int = 320,
    height: int = 200,
    color: tuple[int, int, int] = (40, 110, 210),
) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_photographic_png_bytes(width: int, height: int) -> bytes:
    """Create a multi-color gradient PNG so Pillow treats it as non-line-art."""
    img = Image.new("RGB", (width, height))
    pixels = img.load()
    assert pixels is not None
    for y in range(height):
        for x in range(width):
            pixels[x, y] = ((x * 3) % 256, (y * 5) % 256, ((x + y) * 7) % 256)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _decoded_dimensions(block: ImageContent) -> tuple[int, int]:
    raw = base64.b64decode(block.data)
    with Image.open(io.BytesIO(raw)) as img:
        return img.size


def _image_blocks(result: ToolResult) -> list[ImageContent]:
    return [block for block in result.content if isinstance(block, ImageContent)]


# ---------------------------------------------------------------------------
# Supported source types & immediate capture semantics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_show_image_accepts_str_and_path_and_propagates_source_sha256(
    context: ToolContext, tmp_path: Path
) -> None:
    png_a = _make_png_bytes(240, 120, (20, 150, 80))
    png_b = _make_png_bytes(180, 180, (200, 60, 40))
    path_a = tmp_path / "chart_a.png"
    path_b = tmp_path / "chart_b.png"
    path_a.write_bytes(png_a)
    path_b.write_bytes(png_b)

    # Pass explicit max_edge so both images emit individually (Gen 29 auto-tiles >=2
    # un-zoomed images into a contact sheet) while verifying str/Path & source_sha256.
    code = (
        "from pathlib import Path\n"
        f"r1 = show_image({str(path_a)!r}, 'Revenue A', max_edge=1280)\n"
        f"r2 = show_image(Path({str(path_b)!r}), 'Revenue B', max_edge=1280)\n"
        "(r1, r2)\n"
    )
    result = await _call(context, code)
    assert result.is_error is False, result.text
    assert isinstance(result.content[0], TextContent)

    images = _image_blocks(result)
    assert len(images) == 2
    assert images[0].source_sha256 == hashlib.sha256(png_a).hexdigest()
    assert images[1].source_sha256 == hashlib.sha256(png_b).hexdigest()
    assert _decoded_dimensions(images[0]) == (240, 120)
    assert _decoded_dimensions(images[1]) == (180, 180)
    assert "[image 1: Revenue A (" in result.text
    assert "[image 2: Revenue B (" in result.text
    assert (result.details or {}).get("image_count") == 2


@pytest.mark.asyncio
async def test_show_image_captures_tempfile_before_deletion(
    context: ToolContext, tmp_path: Path
) -> None:
    """Files unlinked before cell exit must still arrive intact."""
    png = _make_png_bytes(160, 90, (90, 40, 180))
    expected_sha = hashlib.sha256(png).hexdigest()
    target = tmp_path / "ephemeral.png"
    target.write_bytes(png)

    code = (
        "import os\n"
        f"p = {str(target)!r}\n"
        "msg = show_image(p, 'Ephemeral plot')\n"
        "os.unlink(p)\n"
        "assert not os.path.exists(p)\n"
        "msg\n"
    )
    result = await _call(context, code)
    assert result.is_error is False, result.text
    assert not target.exists()

    images = _image_blocks(result)
    assert len(images) == 1
    assert images[0].source_sha256 == expected_sha
    assert _decoded_dimensions(images[0]) == (160, 90)
    assert "[image 1: Ephemeral plot (" in result.text


@pytest.mark.asyncio
async def test_show_image_accepts_bytes_bytearray_and_memoryview(context: ToolContext) -> None:
    png = _make_png_bytes(120, 80, (12, 34, 56))
    expected_sha = hashlib.sha256(png).hexdigest()
    b64 = base64.b64encode(png).decode("ascii")

    code = (
        "import base64\n"
        f"raw = base64.b64decode({b64!r})\n"
        "ba = bytearray(raw)\n"
        "show_image(raw, 'from bytes', max_edge=512)\n"
        "show_image(ba, 'from bytearray', max_edge=512)\n"
        "# Mutate bytearray after show_image — captured snapshot must stay intact.\n"
        "ba[:] = b'\\x00' * len(ba)\n"
        "show_image(memoryview(raw), 'from memoryview', max_edge=512)\n"
    )
    result = await _call(context, code)
    assert result.is_error is False, result.text

    images = _image_blocks(result)
    assert len(images) == 3
    for block in images:
        assert block.source_sha256 == expected_sha
        assert _decoded_dimensions(block) == (120, 80)
    assert "[image 1: from bytes (" in result.text
    assert "[image 2: from bytearray (" in result.text
    assert "[image 3: from memoryview (" in result.text


@pytest.mark.asyncio
async def test_show_image_accepts_pil_image_without_eager_pil_import(
    context: ToolContext,
) -> None:
    # Plain cell (and even bytes-based show_image) must NOT eagerly import PIL.
    probe = await _call(context, "'PIL' in __import__('sys').modules")
    assert probe.is_error is False
    assert "result: False" in probe.text

    # Passing a real PIL.Image encodes PNG lazily and returns ImageContent.
    code = (
        "from PIL import Image\n"
        "img = Image.new('RGB', (300, 150), (15, 180, 120))\n"
        "show_image(img, 'PIL RGB')\n"
    )
    result = await _call(context, code)
    assert result.is_error is False, result.text
    images = _image_blocks(result)
    assert len(images) == 1
    assert _decoded_dimensions(images[0]) == (300, 150)
    assert "[image 1: PIL RGB (" in result.text


@pytest.mark.asyncio
async def test_show_image_accepts_matplotlib_or_duck_typed_figure_without_eager_import(
    context: ToolContext,
) -> None:
    png = _make_png_bytes(220, 140, (220, 140, 30))
    b64 = base64.b64encode(png).decode("ascii")

    # Verify duck-typed Figure works AND matplotlib is never eagerly imported.
    code = (
        "import base64, sys\n"
        f"PNG = base64.b64decode({b64!r})\n"
        "class FakeFigure:\n"
        "    def __init__(self):\n"
        "        self.kwargs = None\n"
        "    def savefig(self, buf, **kwargs):\n"
        "        self.kwargs = kwargs\n"
        "        buf.write(PNG)\n"
        "fig = FakeFigure()\n"
        "show_image(fig, 'Duck-typed figure')\n"
        "('matplotlib' in sys.modules, fig.kwargs)\n"
    )
    result = await _call(context, code)
    assert result.is_error is False, result.text
    assert "False" in result.text
    assert "'format': 'png'" in result.text
    assert "'bbox_inches': 'tight'" in result.text
    assert "'dpi': 150" in result.text

    images = _image_blocks(result)
    assert len(images) == 1
    assert images[0].source_sha256 == hashlib.sha256(png).hexdigest()
    assert _decoded_dimensions(images[0]) == (220, 140)

    # Also test real matplotlib when installed in the environment.
    if importlib.util.find_spec("matplotlib") is None:
        return

    mpl_code = (
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(3, 2))\n"
        "ax.plot([1, 2, 3], [2, 4, 1])\n"
        "show_image(fig, 'Real matplotlib plot')\n"
        "plt.close(fig)\n"
    )
    mpl_result = await _call(context, mpl_code)
    assert mpl_result.is_error is False, mpl_result.text
    mpl_images = _image_blocks(mpl_result)
    assert len(mpl_images) == 1
    w, h = _decoded_dimensions(mpl_images[0])
    assert w > 0 and h > 0


# ---------------------------------------------------------------------------
# max_edge clamping, caps, isolation, and source_sha256 pre-compression hash
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_max_edge_default_and_clamping_bounds(context: ToolContext, tmp_path: Path) -> None:
    """Default=1024 (landscape/ordinary) / 1280 (tall portrait >=1300), explicit <=1568."""
    # Ordinary landscape stays at EVAL_IMAGE_DEFAULT_EDGE (1024); tall portrait
    # documents (height > width and height >= 1300) get EVAL_IMAGE_TALL_DOC_EDGE
    # (1280); explicit max_edge clamps to [256, IMAGE_MAX_EDGE (1568)].
    crop_png = _make_photographic_png_bytes(1400, 800)
    expected_crop_sha = hashlib.sha256(crop_png).hexdigest()
    crop_path = tmp_path / "crop.png"
    crop_path.write_bytes(crop_png)

    tall_png = _make_photographic_png_bytes(1000, 1600)
    expected_tall_sha = hashlib.sha256(tall_png).hexdigest()
    tall_path = tmp_path / "tall.png"
    tall_path.write_bytes(tall_png)

    big_png = _make_photographic_png_bytes(1800, 900)
    expected_big_sha = hashlib.sha256(big_png).hexdigest()
    big_path = tmp_path / "wide.png"
    big_path.write_bytes(big_png)

    code = (
        f"p_crop = {str(crop_path)!r}\n"
        f"p_tall = {str(tall_path)!r}\n"
        f"p_big = {str(big_path)!r}\n"
        "show_image(p_crop, 'default_crop')\n"
        "show_image(p_tall, 'default_tall_doc')\n"
        "show_image(p_big, 'too_small', max_edge=64)\n"
        "show_image(p_big, 'too_large', max_edge=4096)\n"
    )
    result = await _call(context, code)
    assert result.is_error is False, result.text

    images = _image_blocks(result)
    assert len(images) == 4
    dims = [_decoded_dimensions(block) for block in images]
    # Multi-image batch (>=2): landscape scales to 768px, tall portrait to 1024px.
    assert max(dims[0]) == eval_tool.EVAL_IMAGE_BATCH_DEFAULT_EDGE  # 768 for landscape in batch
    assert max(dims[1]) == eval_tool.EVAL_IMAGE_TALL_DOC_BATCH_EDGE  # 1024 for tall doc in batch
    assert max(dims[2]) == 256  # clamped up from 64
    assert max(dims[3]) == IMAGE_MAX_EDGE  # clamped down from 4096 to 1568
    # Pre-compression SHA-256 matches original source bytes even after JPEG wire compression.
    assert images[0].source_sha256 == expected_crop_sha
    assert images[1].source_sha256 == expected_tall_sha
    for block in images[2:]:
        assert block.source_sha256 == expected_big_sha

    # Single-image calls keep 896px landscape / 1280px tall portrait defaults.
    single_crop = await _call(context, f"show_image({str(crop_path)!r}, 'single_crop')")
    assert max(_decoded_dimensions(_image_blocks(single_crop)[0])) == (
        eval_tool.EVAL_IMAGE_DEFAULT_EDGE
    )
    single_tall = await _call(context, f"show_image({str(tall_path)!r}, 'single_tall')")
    assert max(_decoded_dimensions(_image_blocks(single_tall)[0])) == (
        eval_tool.EVAL_IMAGE_TALL_DOC_EDGE
    )


@pytest.mark.asyncio
async def test_four_image_cap_returns_clear_message_without_failing_cell(
    context: ToolContext,
) -> None:
    png = _make_png_bytes(800, 600)
    b64 = base64.b64encode(png).decode("ascii")

    code = (
        "import base64\n"
        f"raw = base64.b64decode({b64!r})\n"
        "msgs = [show_image(raw, f'img {i}') for i in range(1, 8)]\n"
        "msgs[-1]\n"
    )
    result = await _call(context, code)
    assert result.is_error is False, result.text

    # 6 queued images without explicit max_edge auto-tile into 1 labeled contact sheet;
    # 7th hits the 6-image sink limit cleanly without failing the cell.
    images = _image_blocks(result)
    assert len(images) == 1
    assert "Image limit reached (6 images per eval call)" in result.text
    assert "contact sheet: 6 images tiled" in result.text
    assert "img 6" in result.text
    assert "img 7" not in result.text

    # Next cell starts with a fresh sink — no images leak across calls.
    next_result = await _call(context, "1 + 1")
    assert next_result.is_error is False
    assert _image_blocks(next_result) == []

    # Saving an alias in cell N and calling it in cell N+1 raises cleanly
    # instead of silently dropping into an expired sink.
    await _call(context, "old_show = show_image")
    stale = await _call(context, f"old_show(base64.b64decode({b64!r}), 'stale')")
    assert stale.is_error is True
    assert "expired" in stale.text


@pytest.mark.asyncio
async def test_corrupt_bytes_degrade_to_text_error_without_emitting_image_block(
    context: ToolContext,
) -> None:
    valid_png = _make_png_bytes(80, 60)
    # Valid PNG header + IHDR (sniffs as PNG), but truncated/corrupt IDAT fails decode.
    corrupt_png = valid_png[:40] + b"\x00\x00\x00\x10IDATcorruptgarbage"
    valid_b64 = base64.b64encode(valid_png).decode("ascii")
    corrupt_b64 = base64.b64encode(corrupt_png).decode("ascii")

    code = (
        "import base64\n"
        "show_image(b'not an image at all', 'garbage')\n"
        f"show_image(base64.b64decode({corrupt_b64!r}), 'broken png')\n"
        f"show_image(base64.b64decode({valid_b64!r}), 'good png')\n"
    )
    result = await _call(context, code)
    assert result.is_error is False, result.text

    images = _image_blocks(result)
    # ONLY the valid image produces an ImageContent block; corrupt entries never do.
    assert len(images) == 1
    assert _decoded_dimensions(images[0]) == (80, 60)
    assert "[image 1: garbage error:" in result.text
    assert "[image 2: broken png error:" in result.text
    assert "[image 3: good png (" in result.text


@pytest.mark.asyncio
async def test_show_image_validates_files_types_and_max_edge(
    context: ToolContext, tmp_path: Path
) -> None:
    missing = await _call(context, f"show_image({str(tmp_path / 'nope.png')!r})")
    assert missing.is_error is True
    assert "file not found" in missing.text

    directory = await _call(context, f"show_image({str(tmp_path)!r})")
    assert directory.is_error is True
    assert "not a regular file" in directory.text

    bad_type = await _call(context, "show_image(12345)")
    assert bad_type.is_error is True
    assert "unsupported source type" in bad_type.text

    bad_edge = await _call(context, "show_image(b'abc', max_edge=0)")
    assert bad_edge.is_error is True
    assert "positive int" in bad_edge.text

    bool_edge = await _call(context, "show_image(b'abc', max_edge=True)")
    assert bool_edge.is_error is True
    assert "positive int" in bool_edge.text

    # >16 MiB file is refused cleanly before loading.
    huge_file = tmp_path / "huge.bin"
    with open(huge_file, "wb") as handle:
        handle.seek(eval_worker.IMAGE_SOURCE_MAX_BYTES + 1)
        handle.write(b"\x00")
    too_big = await _call(context, f"show_image({str(huge_file)!r})")
    assert too_big.is_error is True
    assert "file too large" in too_big.text


@pytest.mark.asyncio
async def test_oversized_3_to_16_mib_valid_image_downscales_via_pillow(
    context: ToolContext, tmp_path: Path
) -> None:
    """A valid image > 3 MiB and <= 16 MiB is shrunk in the worker to fit IPC."""
    # Random RGB pixels compress poorly in PNG, reliably exceeding 3 MiB while < 16 MiB.
    rng = bytearray(1400 * 1000 * 3)
    state = 0x12345678
    for i in range(0, len(rng), 4):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        chunk = state.to_bytes(4, "little")
        rng[i : i + 4] = chunk[: min(4, len(rng) - i)]
    big_img = Image.frombytes("RGB", (1400, 1000), bytes(rng))
    big_path = tmp_path / "noisy_4mb.png"
    big_img.save(big_path, format="PNG")
    raw_size = big_path.stat().st_size
    assert eval_worker.IMAGE_MAX_RAW_BYTES < raw_size <= eval_worker.IMAGE_SOURCE_MAX_BYTES

    result = await _call(context, f"show_image({str(big_path)!r}, 'Large photo')")
    assert result.is_error is False, result.text
    images = _image_blocks(result)
    assert len(images) == 1
    w, h = _decoded_dimensions(images[0])
    assert max(w, h) <= eval_tool.EVAL_IMAGE_DEFAULT_EDGE
    assert "[image 1: Large photo (" in result.text


# ---------------------------------------------------------------------------
# Background refusal, secret scrubbing, Code Memory, and IPC payload bound
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_show_image_refused_in_background_eval(tmp_path: Path) -> None:
    manager = AsyncJobManager()
    ctx = ToolContext(cwd=str(tmp_path), session_id="bg-show-image", jobs=manager)
    tool = eval_tool.build_eval_tool()
    png = _make_png_bytes(40, 40)
    b64 = base64.b64encode(png).decode("ascii")

    code = f"import base64\nshow_image(base64.b64decode({b64!r}), 'bg')"
    started = await tool.execute(  # type: ignore[operator]
        "call-bg", {"code": code, "background": True, "timeout": 30}, None, None, ctx
    )
    assert started.is_error is False
    job_id = str((started.details or {})["job_id"])

    loop = asyncio.get_running_loop()
    deadline = loop.time() + 15.0
    job = manager.get(job_id)
    while loop.time() < deadline and job is not None and job.status == "running":
        await asyncio.sleep(0.05)
        job = manager.get(job_id)

    assert job is not None and job.status != "running"
    assert "show_image() is unavailable in this eval context" in (job.result_text or "")
    assert "background kernel" in (job.result_text or "")
    await manager.dispose()


@pytest.mark.asyncio
async def test_show_image_caption_secret_scrubbing_worker_and_parent(tmp_path: Path) -> None:
    canary = "show-img-secret-canary-7f8e9d0c1b2a"
    parent_only_canary = "parent-redact-only-canary-445566"
    store = VariableStore()
    store.store_credential("TEST_SHOW_IMG_KEY", canary, "vault", trim=False)
    store.register_redaction(parent_only_canary)
    ctx = ToolContext(cwd=str(tmp_path), session_id="eval-img-secrets", variables=store)

    png = _make_png_bytes(64, 64)
    b64 = base64.b64encode(png).decode("ascii")

    # Cell 1 binds the secret; Cell 2 reads it via globals() to exercise
    # runtime scrubbing in worker ``_handle`` + parent ``_redact_for_context``.
    bind_res = await _call(ctx, "tok = secrets['TEST_SHOW_IMG_KEY']\nlen(tok)")
    assert bind_res.is_error is False, bind_res.text

    code = (
        "import base64\n"
        f"raw = base64.b64decode({b64!r})\n"
        "t = globals()['tok']\n"
        f"show_image(raw, f'token={{t}} extra={parent_only_canary}')\n"
        "'ok'\n"
    )
    result = await _call(ctx, code)
    assert result.is_error is False, result.text
    images = _image_blocks(result)
    assert len(images) == 1
    assert canary not in result.text
    assert parent_only_canary not in result.text
    assert "[image 1:" in result.text

    # Also verify worker-side ``_scrub_secrets`` directly on ``_handle`` output
    # (independent of parent ``_redact_for_context``).
    worker_ns: dict[str, Any] = {"secrets": eval_worker._LazySecrets()}
    worker_resp = eval_worker._handle(
        worker_ns,
        {
            "id": "scrub-direct",
            "code": (
                "import base64\n"
                f"raw = base64.b64decode({b64!r})\n"
                "s = secrets['DIRECT_KEY']\n"
                "show_image(raw, f'secret={s}')\n"
            ),
            "session_credentials": {"DIRECT_KEY": "worker-only-secret-abc123xyz"},
        },
    )
    assert worker_resp["ok"] is True, worker_resp
    assert len(worker_resp["images"]) == 1
    assert "worker-only-secret-abc123xyz" not in worker_resp["images"][0]["caption"]
    assert "[redacted]" in worker_resp["images"][0]["caption"]


@pytest.mark.asyncio
async def test_show_image_caption_scrubs_multiline_and_boundary_straddling_secrets(
    tmp_path: Path,
) -> None:
    """Secrets in captions must be scrubbed BEFORE newline collapse and 512-char slicing."""
    multiline_secret = "MULTI_LINE_BEGIN_1111\nMULTI_LINE_END_2222"
    straddle_secret = "STRADDLE_SECRET_AABBCCDD11223344"

    store = VariableStore()
    store.store_credential("K_MULTI", multiline_secret, "vault", trim=False)
    store.store_credential("K_STRAD", straddle_secret, "vault", trim=False)
    ctx = ToolContext(cwd=str(tmp_path), session_id="eval-img-secret-edge", variables=store)

    png = _make_png_bytes(800, 600)
    b64 = base64.b64encode(png).decode("ascii")

    # Cell 1 binds both secrets; Cell 2 passes them into show_image() captions so
    # runtime scrubbing inside show_image() is exercised end-to-end.
    bind_res = await _call(ctx, "m = secrets['K_MULTI']\ns = secrets['K_STRAD']\n(len(m), len(s))")
    assert bind_res.is_error is False, bind_res.text

    code = (
        "import base64\n"
        f"raw = base64.b64decode({b64!r})\n"
        "m = globals()['m']\n"
        "s = globals()['s']\n"
        "r1 = show_image(raw, 'hdr ' + m)\n"
        "r2 = show_image(raw, 'a' * 500 + s)\n"
        "r3 = show_image(raw, 'b' * 508 + s)\n"
        "(r1, r2, r3)\n"
    )
    result = await _call(ctx, code)
    assert result.is_error is False, result.text
    # Gen 29: 3 un-zoomed queued images (>=2 auto-tile threshold) collapse into 1
    # contact sheet while preserving scrubbed per-image captions in result.text.
    assert len(_image_blocks(result)) == 1
    assert (result.details or {}).get("image_count") == 1

    for leaked_fragment in (
        "MULTI_LINE_BEGIN",
        "MULTI_LINE_END",
        "1111",
        "2222",
        "STRADDLE_SECRET",
        "STRADDLE_SE",
        "STRADDLE",
        "STRAD",
        "AABBCCDD",
    ):
        assert leaked_fragment not in result.text, f"leaked {leaked_fragment!r} in {result.text!r}"
    assert "hdr [redacted]" in result.text
    assert "Queued image 1/6" in result.text
    assert "[redacted]" in result.text

    # Also exercise worker _handle directly (independent of parent redaction) to
    # confirm both stored captions and show_image()'s return string are scrubbed
    # before .splitlines() and before slicing to IMAGE_CAPTION_CHAR_LIMIT.
    worker_ns: dict[str, Any] = {"secrets": eval_worker._LazySecrets()}
    worker_resp = eval_worker._handle(
        worker_ns,
        {
            "id": "scrub-edge-direct",
            "code": (
                "import base64\n"
                f"raw = base64.b64decode({b64!r})\n"
                "m = secrets['DIRECT_MULTI']\n"
                "s = secrets['DIRECT_STRAD']\n"
                "r1 = show_image(raw, 'hdr ' + m)\n"
                "r2 = show_image(raw, 'a' * 500 + s)\n"
                "(r1, r2)\n"
            ),
            "session_credentials": {
                "DIRECT_MULTI": multiline_secret,
                "DIRECT_STRAD": straddle_secret,
            },
        },
    )
    assert worker_resp["ok"] is True, worker_resp
    assert len(worker_resp["images"]) == 2
    cap_multi = worker_resp["images"][0]["caption"]
    cap_straddle = worker_resp["images"][1]["caption"]
    result_str = worker_resp["result"] or ""
    assert cap_multi == "hdr [redacted]"
    assert cap_straddle == ("a" * 500) + "[redacted]"
    for text_surface in (cap_multi, cap_straddle, result_str):
        for leaked_fragment in ("MULTI_LINE", "1111", "2222", "STRADDLE", "AABBCCDD"):
            assert leaked_fragment not in text_surface


def test_shrink_image_for_ipc_defaults_to_ingest_max_edge() -> None:
    """Omitted max_edge shrinks landscape to 1024px and tall portrait >=1300 to 1280px."""
    # Landscape (even >=1600px wide) shrinks to 1024px default.
    crop_raw = _make_photographic_png_bytes(1800, 900)
    crop_target = max(len(crop_raw) // 2, 512 * 1024)
    shrunk_crop = eval_worker._shrink_image_for_ipc(crop_raw, crop_target, max_edge_hint=None)
    assert shrunk_crop is not None
    with Image.open(io.BytesIO(shrunk_crop)) as img_crop:
        assert max(img_crop.size) == eval_tool.EVAL_IMAGE_DEFAULT_EDGE

    # Tall portrait (height > width and height >= 1300) defaults to 1280px.
    tall_raw = _make_photographic_png_bytes(1000, 1600)
    tall_target = max(len(tall_raw) // 2, 512 * 1024)
    shrunk_tall = eval_worker._shrink_image_for_ipc(tall_raw, tall_target, max_edge_hint=None)
    assert shrunk_tall is not None
    with Image.open(io.BytesIO(shrunk_tall)) as img_tall:
        assert max(img_tall.size) == eval_tool.EVAL_IMAGE_TALL_DOC_EDGE

    # Explicit hints up to 1568px are honored.
    shrunk_explicit = eval_worker._shrink_image_for_ipc(crop_raw, crop_target, max_edge_hint=1500)
    assert shrunk_explicit is not None
    with Image.open(io.BytesIO(shrunk_explicit)) as img_explicit:
        assert max(img_explicit.size) == 1500


def test_shrink_image_for_ipc_composites_pa_and_rgba_premultiplied_alpha_onto_white(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JPEG fallback composites transparent PA and RGBa modes onto white, not black."""
    from PIL import ImageOps

    # 1) Real PA TIFF with fully transparent background + high-entropy center so
    # lossless PNG (~54 KiB) exceeds target_bytes (25 KiB) while JPEG (~12.5 KiB) fits.
    base = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    px = base.load()
    assert px is not None
    state = 0x12345678
    for y in range(64, 192):
        for x in range(64, 192):
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            px[x, y] = ((state >> 16) & 255, (state >> 8) & 255, state & 255, 255)

    pa_img = base.convert("PA")
    pa_buf = io.BytesIO()
    pa_img.save(pa_buf, format="TIFF")
    pa_raw = pa_buf.getvalue()

    target = 25_000
    shrunk_pa = eval_worker._shrink_image_for_ipc(pa_raw, target, max_edge_hint=256)
    assert shrunk_pa is not None
    with Image.open(io.BytesIO(shrunk_pa)) as decoded_pa:
        assert decoded_pa.format == "JPEG"
        # Top-left transparent corner must composite onto white (~255), not black (0).
        corner = decoded_pa.convert("RGB").getpixel((2, 2))
        assert isinstance(corner, tuple) and min(corner) >= 245

    # 2) Premultiplied RGBa image (returned via exif_transpose) must likewise
    # composite transparent pixels onto white rather than falling through to black.
    rgba_buf = io.BytesIO()
    base.save(rgba_buf, format="PNG")
    rgba_raw = rgba_buf.getvalue()

    monkeypatch.setattr(ImageOps, "exif_transpose", lambda img: img.convert("RGBa"))
    shrunk_premult = eval_worker._shrink_image_for_ipc(rgba_raw, target, max_edge_hint=256)
    assert shrunk_premult is not None
    with Image.open(io.BytesIO(shrunk_premult)) as decoded_premult:
        assert decoded_premult.format == "JPEG"
        corner_premult = decoded_premult.convert("RGB").getpixel((2, 2))
        assert isinstance(corner_premult, tuple) and min(corner_premult) >= 245


@pytest.mark.asyncio
async def test_show_image_in_namespace_doc_and_reserved_in_code_memory(
    context: ToolContext,
) -> None:
    doc_result = await _call(context, "print(__doc__)")
    assert doc_result.is_error is False
    assert "show_image(source, caption='', *, max_edge=None)" in doc_result.text

    # show_image must not show up in Code Memory and cannot be overwritten.
    await _call(context, "user_var = 7")
    listed = await eval_tool.complete_session_variables(SESSION, "list")
    assert listed["ok"] is True
    assert [entry["key"] for entry in listed["variables"]] == ["user_var"]

    refused = await eval_tool.complete_session_variables(
        SESSION, "set", key="show_image", value="1", value_type="int"
    )
    assert refused["ok"] is False
    assert refused["code"] == "reserved_name"


def test_image_sink_enforces_ipc_budget_under_half_protocol_frame_limit() -> None:
    """Worst-case serialized ``images`` JSON stays <= 16 MiB (half of 32 MiB limit)."""
    sink = eval_worker._ImageSink()
    payload = b"\xff" * eval_worker.IMAGE_MAX_RAW_BYTES
    accepted_count = 0
    for idx in range(eval_worker.IMAGE_MAX_COUNT):
        ok, _slot = sink.add(payload, f"cap-{idx}", 1280)
        if ok:
            accepted_count += 1
    serialized = json.dumps(sink.finish()).encode("utf-8")
    assert accepted_count >= 3
    assert len(serialized) <= eval_tool._PROTOCOL_FRAME_LIMIT // 2


# ---------------------------------------------------------------------------
# CapturedFrame wire provenance, compaction/pruning, and session elision
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_show_image_stamps_captured_frame_provenance_and_bounds_long_call_ids(
    context: ToolContext, tmp_path: Path
) -> None:
    """Every eval show_image ImageContent carries 0-based CapturedFrame wire provenance."""
    from local_operator.harness.types import CapturedFrame

    png_a = _make_png_bytes(200, 120, (10, 90, 200))
    png_b = _make_png_bytes(200, 120, (200, 90, 10))
    b64_a = base64.b64encode(png_a).decode("ascii")
    b64_b = base64.b64encode(png_b).decode("ascii")

    # Pass explicit max_edge to emit 2 individual frames (Gen 29 auto-tiles >=2
    # un-zoomed images) so 0-based CapturedFrame :0 / :1 provenance is verified.
    code = (
        "import base64\n"
        f"show_image(base64.b64decode({b64_a!r}), 'first', max_edge=1280)\n"
        f"show_image(base64.b64decode({b64_b!r}), 'second', max_edge=1280)\n"
    )
    tool = eval_tool.build_eval_tool()
    assert tool.execute is not None
    result = await tool.execute("tc-eval-42", {"code": code}, None, None, context)
    assert result.is_error is False, result.text

    images = _image_blocks(result)
    assert len(images) == 2
    assert images[0].captured_frame == CapturedFrame(
        producer_scope="builtin:eval",
        stream_id="show_image",
        revision_id="tc-eval-42:0",
    )
    assert images[1].captured_frame == CapturedFrame(
        producer_scope="builtin:eval",
        stream_id="show_image",
        revision_id="tc-eval-42:1",
    )

    # Overlong provider tool_call_id (>256 chars) hashes cleanly inside the 256-char bound.
    long_id = "call_" + ("x" * 300)
    long_result = await tool.execute(
        long_id,
        {"code": f"import base64\nshow_image(base64.b64decode({b64_a!r}), 'long')"},
        None,
        None,
        context,
    )
    assert long_result.is_error is False, long_result.text
    long_imgs = _image_blocks(long_result)
    assert len(long_imgs) == 1
    assert long_imgs[0].captured_frame is not None
    assert long_imgs[0].captured_frame.producer_scope == "builtin:eval"
    assert long_imgs[0].captured_frame.stream_id == "show_image"
    assert long_imgs[0].captured_frame.revision_id.endswith(":0")
    assert len(long_imgs[0].captured_frame.revision_id) <= 256


@pytest.mark.asyncio
async def test_eval_captured_frame_participates_in_pruning_downscaling_and_session_elision(
    context: ToolContext, tmp_path: Path
) -> None:
    """Superseded eval show_image frames downscale/prune while latest renders stay crisp,
    and session wire elision never collides siblings inside the same cell."""
    from local_operator.compaction.pruning import (
        estimate_wire_bytes,
        fit_frames_to_wire_budget,
        partition_captures,
        prune_stale_frames_in_place,
    )
    from local_operator.harness.types import Message
    from local_operator.session.session import Session

    tool = eval_tool.build_eval_tool()
    assert tool.execute is not None

    # Generate 6 distinct photographic frames (1024x768) across 6 separate eval cells
    # (SHOW_IMAGE_STREAM_KEEP = 3 -> 3 older frames reclaimable, 3 newest protected).
    cell_results: list[ToolResult] = []
    for idx in range(6):
        img = Image.new("RGB", (1024, 768))
        px = img.load()
        assert px is not None
        seed = (idx + 1) * 17
        for y in range(768):
            for x in range(1024):
                px[x, y] = (
                    ((x * 3 + seed) * (y + 1)) % 256,
                    ((y * 5 + seed * 3) ^ x) % 256,
                    ((x + y) * 7 + seed * 11) % 256,
                )
        p = tmp_path / f"render_{idx}.png"
        img.save(p, format="PNG")
        res = await tool.execute(
            f"tc-cell-{idx}",
            {"code": f"show_image({str(p)!r}, 'render {idx}', max_edge=1024)"},
            None,
            None,
            context,
        )
        assert res.is_error is False, res.text
        cell_results.append(res)

    user_upload_png = _make_png_bytes(320, 200, (120, 30, 180))
    user_upload = ImageContent(
        data=base64.b64encode(user_upload_png).decode("ascii"),
        mime_type="image/png",
    )

    messages: list[Message] = [
        Message(id="u0", role="user", content=[TextContent(text="inspect"), user_upload]),
    ]
    for idx, res in enumerate(cell_results):
        messages.append(Message(id=f"a{idx}", role="assistant", content=[TextContent(text="run")]))
        messages.append(
            Message(
                id=f"t{idx}",
                role="tool",
                tool_call_id=res.tool_call_id,
                tool_name="eval",
                content=list(res.content),
            )
        )

    # 1. partition_captures marks the 3 older eval show_image frames reclaimable while
    #    protecting the user upload and the newest SHOW_IMAGE_STREAM_KEEP (3) renders.
    part = partition_captures(messages)
    assert len(part.reclaimable) == 3
    assert all(
        c.producer_scope == "builtin:eval" and c.stream_id == "show_image" for c in part.reclaimable
    )
    assert (0, 1) in part.protected  # user upload
    assert (len(messages) - 1, 1) in part.protected  # latest eval render

    # 2. fit_frames_to_wire_budget downscales older eval renders while keeping the latest crisp!
    total_bytes = estimate_wire_bytes(messages)
    tight_budget = max(1, int(total_bytes * 0.85))
    fitted, downscaled, _dropped, _rung = fit_frames_to_wire_budget(
        messages, budget=tight_budget, keep_recent_frames=1
    )
    assert downscaled >= 1
    assert estimate_wire_bytes(fitted) < total_bytes
    latest_before = [b for b in messages[-1].content if isinstance(b, ImageContent)][0]
    latest_after = [b for b in fitted[-1].content if isinstance(b, ImageContent)][0]
    assert latest_after.data == latest_before.data  # newest eval render stays crisp!
    assert _decoded_dimensions(latest_after) == _decoded_dimensions(latest_before)

    # 3. prune_stale_frames_in_place reclaims superseded eval frames while keeping
    #    the newest render and the user upload intact.
    pruned_msgs = [m.model_copy(deep=True) for m in messages]
    pruned_count = prune_stale_frames_in_place(
        pruned_msgs,
        now_ms=1_000_000,
        last_activity_ms=0,
        keep_recent_frames=1,
        flush=True,
    )
    assert pruned_count >= 1
    assert any(isinstance(b, ImageContent) for b in pruned_msgs[0].content)  # user upload kept
    assert any(isinstance(b, ImageContent) for b in pruned_msgs[-1].content)  # latest render kept

    # 4. Session._wire_image_stream & _elide_duplicate_captured_frames:
    #    - Identical images in ONE cell (show_image:0 vs show_image:1) NEVER elide each other.
    #    - Consecutive cells emitting the exact same image at show_image:0 elide the duplicate.
    dup_png = _make_png_bytes(160, 100, (44, 88, 132))
    dup_b64 = base64.b64encode(dup_png).decode("ascii")
    same_cell = await tool.execute(
        "tc-dup-1",
        {
            "code": (
                "import base64\n"
                f"raw = base64.b64decode({dup_b64!r})\n"
                "show_image(raw, 'slot 0', max_edge=1280)\n"
                "show_image(raw, 'slot 1', max_edge=1280)\n"
            )
        },
        None,
        None,
        context,
    )
    next_cell = await tool.execute(
        "tc-dup-2",
        {
            "code": (
                "import base64\n"
                f"raw = base64.b64decode({dup_b64!r})\n"
                "show_image(raw, 'slot 0 repeat')\n"
            )
        },
        None,
        None,
        context,
    )
    msg_a = Message(
        id="t-dup-1",
        role="tool",
        tool_call_id="tc-dup-1",
        tool_name="eval",
        content=list(same_cell.content),
    )
    msg_b = Message(
        id="t-dup-2",
        role="tool",
        tool_call_id="tc-dup-2",
        tool_name="eval",
        content=list(next_cell.content),
    )
    slot0_blk = _image_blocks(same_cell)[0]
    slot1_blk = _image_blocks(same_cell)[1]
    assert Session._wire_image_stream(msg_a, slot0_blk, pos=1) == (
        "builtin:eval",
        "show_image",
        True,
    )
    assert Session._wire_image_stream(msg_a, slot1_blk, pos=2) == (
        "builtin:eval",
        "show_image",
        True,
    )

    dummy_session = Session.__new__(Session)
    dummy_session._duplicate_frame_wire_elisions = {}
    wire = dummy_session._elide_duplicate_captured_frames(
        [
            Message(id="a-prev", role="assistant", content=[TextContent(text="inspect")]),
            msg_a,
            msg_b,
        ]
    )
    # Both siblings in msg_a keep their pixels; duplicate show_image:0 in msg_b elides on wire.
    assert len([b for b in wire[1].content if isinstance(b, ImageContent)]) == 2
    assert len([b for b in wire[2].content if isinstance(b, ImageContent)]) == 0
    assert "unchanged" in wire[2].text.lower()


@pytest.mark.asyncio
async def test_show_image_then_cell_exception_returns_text_only_error_and_valid_anthropic_body(
    context: ToolContext, tmp_path: Path
) -> None:
    """Gen 23: show_image() followed by a cell exception preserves queued
    ImageContent previews with ``is_error=False`` + ``details["cell_raised"]=True``
    (valid on Anthropic /v1/messages, which forbids non-text blocks under
    ``is_error=True``), while 0-image failures remain ``is_error=True`` text-only."""
    from local_operator.harness.types import ChatRequest, Message, ModelSpec, ToolCall
    from local_operator.providers.clients import AnthropicClient

    png = _make_png_bytes(320, 180, (30, 120, 210))
    img_path = tmp_path / "slide_08.png"
    img_path.write_bytes(png)

    # 1. Single queued show_image() followed by ModuleNotFoundError preserves preview!
    code = f"show_image({str(img_path)!r}, 'Slide 8')\n" "import nonexistent_pptx_module_gen16\n"
    result = await _call(context, code)
    assert result.is_error is False
    assert len(_image_blocks(result)) == 1
    assert "ModuleNotFoundError" in result.text
    assert "[image 1: Slide 8 (" in result.text
    assert "Cell raised an error after queuing 1 show_image() preview" in result.text
    assert (result.details or {}).get("cell_raised") is True
    assert (result.details or {}).get("image_count") == 1

    # End-to-end wire check through AnthropicClient._build_body: is_error absent/False + image!
    body = AnthropicClient()._build_body(
        ChatRequest(
            model=ModelSpec(provider="anthropic", model_id="claude-sonnet-5-5"),
            messages=[
                Message.user("inspect slide 8"),
                Message(
                    role="assistant",
                    content=[TextContent(text="running eval")],
                    tool_calls=[
                        ToolCall(id="toolu_err_img", name="eval", arguments={"code": code})
                    ],
                ),
                Message.tool_result(result.model_copy(update={"tool_call_id": "toolu_err_img"})),
            ],
        )
    )
    tool_result_block = body["messages"][-1]["content"][0]
    assert tool_result_block["type"] == "tool_result"
    assert not tool_result_block.get("is_error")
    assert any(block["type"] == "text" for block in tool_result_block["content"])
    assert any(block["type"] == "image" for block in tool_result_block["content"])

    # 2. Plural queued images before exception preserve all images with plural banner.
    plural_code = (
        f"show_image({str(img_path)!r}, 'first', max_edge=1280)\n"
        f"show_image({str(img_path)!r}, 'second', max_edge=1280)\n"
        "1 / 0\n"
    )
    plural_result = await _call(context, plural_code)
    assert plural_result.is_error is False
    assert len(_image_blocks(plural_result)) == 2
    assert "Cell raised an error after queuing 2 show_image() previews" in plural_result.text
    assert (plural_result.details or {}).get("cell_raised") is True
    assert (plural_result.details or {}).get("image_count") == 2

    # 3. Corrupt show_image() (0 valid queued images) + exception stays is_error=True text-only.
    corrupt_err = await _call(
        context, "show_image(b'not-an-image', 'bad')\nraise RuntimeError('boom')"
    )
    assert corrupt_err.is_error is True
    assert _image_blocks(corrupt_err) == []
    assert "Cell raised an error after queuing" not in corrupt_err.text
    assert "cell_raised" not in (corrupt_err.details or {})
