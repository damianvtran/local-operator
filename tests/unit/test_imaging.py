"""The bound every image block passes through, tested as a shared contract.

The ladder's rungs are exercised in depth through the ``read`` tool
(``tests/unit/tools/test_builtin_tools.py``) and through the composer
(``tests/unit/tui/test_paste_images.py``), which is where they were written and
where the interesting fixtures live. What is tested HERE is the property those
two callers depend on and neither can state alone: that a bounded image is
inside the provider's limits, whatever it looked like on the way in.

That property is the whole reason this module exists. It used to hold on the
``read`` path and not on the composer path, and the resulting 400 does not
merely fail a turn — the block is in the conversation HISTORY, so every later
request re-sends it and fails identically, including the compaction that is
supposed to be the escape hatch.
"""

from __future__ import annotations

import base64
import hashlib
import io
import random
import statistics
from typing import Any

import pytest
from PIL import Image

from local_operator import imaging
from local_operator.imaging import (
    _CONTEXT_FRAME_CACHE,
    _REBOUND_CACHE,
    _REBOUND_CACHE_MAX_BYTES,
    IMAGE_CONTEXT_EDGES,
    IMAGE_INGEST_MAX_EDGE,
    IMAGE_MAX_BYTES,
    IMAGE_MAX_EDGE,
    IMAGE_MAX_PIXELS,
    IMAGE_REFUSAL_MAX_B64_BYTES,
    IMAGE_SCREEN_MAX_EDGE,
    _is_line_art,
    bound_image_for_model,
    downscale_context_frame,
    rebound_oversize_image,
)
from local_operator.media import ImageInfo, sniff_image
from local_operator.session.protocol import RuntimeLocality

#: The stricter per-image dimension limit a provider applies once a request
#: carries more than twenty images. NOT imported from the module under test:
#: this is the provider's number, and writing it out is what makes the
#: assertions below a statement about the API rather than a tautology about our
#: own constant.
MANY_IMAGE_PIXEL_LIMIT = 2000


def _png(size: tuple[int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 60, 120)).save(buffer, format="PNG")
    return buffer.getvalue()


def _noise_png(size: tuple[int, int]) -> bytes:
    """An INCOMPRESSIBLE PNG. A flat fill compresses to a few KB whatever its
    dimensions, so it cannot exercise anything that is measured in bytes."""
    import os

    buffer = io.BytesIO()
    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(buffer, format="PNG")
    return buffer.getvalue()


def _bilevel_png(size: tuple[int, int]) -> bytes:
    """Black-and-white line art: horizontal one-pixel rules, two values only.

    Stands in for the pixel-font renderings this path actually protects, without
    depending on snapcompact's geometry.
    """
    image = Image.new("L", size, 0)
    for y in range(0, size[1], 3):
        image.paste(255, (0, y, size[0], y + 1))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _sniffed(data: bytes) -> ImageInfo:
    """``sniff_image`` with its ``None`` asserted away.

    Every caller in this file sniffs bytes it just wrote, so ``None`` would be a
    broken fixture rather than a case under test — and asserting it here keeps
    that failure legible instead of surfacing as an attribute error inside the
    function being tested.
    """
    info = sniff_image(data)
    assert info is not None, "fixture bytes were not recognised as an image"
    return info


@pytest.mark.parametrize(
    ("size", "label"),
    [
        ((2206, 266), "the paste that wedged a real session"),
        ((2560, 1440), "a retina screenshot"),
        ((3456, 2234), "a native-resolution laptop capture"),
        ((6016, 3384), "a 6K display"),
        ((1600, 1000), "just over on one edge only"),
        ((800, 600), "already inside the bounds"),
        ((1, 4000), "a degenerate sliver"),
    ],
)
def test_a_bounded_image_is_inside_the_many_image_limit(size, label: str) -> None:
    """The one invariant every caller relies on.

    An image over 2000 pixels on its long edge is accepted right up until the
    request carries its twenty-first image, and is then refused forever. So
    "small enough" cannot be judged per image or per turn — it has to hold for
    every image that could ever be attached, which is what this pins.
    """
    source = _png(size)
    payload, _mime, _summary = bound_image_for_model(source, _sniffed(source))
    width, height = Image.open(io.BytesIO(payload)).size
    assert max(width, height) <= IMAGE_INGEST_MAX_EDGE
    assert max(width, height) < MANY_IMAGE_PIXEL_LIMIT, label


def test_the_bound_preserves_aspect_ratio() -> None:
    """A squashed screenshot is an unreadable screenshot, and the model has no
    way to know it was distorted."""
    source = _png((2206, 266))
    payload, _mime, _summary = bound_image_for_model(source, _sniffed(source))
    width, height = Image.open(io.BytesIO(payload)).size
    assert width / height == pytest.approx(2206 / 266, rel=0.01)


def test_an_image_already_inside_the_bounds_is_returned_verbatim() -> None:
    """No re-encode can improve an image the model sees at its original size,
    and PNG round-tripping routinely makes files BIGGER. The common case must
    stay lossless and free."""
    source = _png((800, 600))
    payload, mime, _summary = bound_image_for_model(source, _sniffed(source))
    assert payload == source
    assert mime == "image/png"


def test_the_summary_names_the_source_whenever_the_bytes_changed() -> None:
    """The caption is the model's only evidence of what it is looking at. When
    the delivered image is not what is on disk, a model comparing this against
    ``ls -l`` or a later re-read has no way to reconcile the two unless the
    summary says so."""
    source = _png((2560, 1440))
    _payload, _mime, summary = bound_image_for_model(source, _sniffed(source))
    assert f"{IMAGE_INGEST_MAX_EDGE}x576" in summary
    assert "source 2560x1440" in summary


def _oriented_jpeg(size: tuple[int, int], orientation: int | None) -> bytes:
    """A JPEG with an asymmetric mark, optionally carrying an EXIF rotation.

    The mark is what makes rotation OBSERVABLE: a uniform fixture would pass
    every assertion below whether or not the pixels were ever turned.
    """
    image = Image.new("RGB", size, (20, 20, 20))
    for x in range(size[0] // 4):
        for y in range(size[1] // 4):
            image.putpixel((x, y), (255, 0, 0))
    buffer = io.BytesIO()
    if orientation is None:
        image.save(buffer, format="JPEG")
    else:
        exif = Image.Exif()
        exif[274] = orientation
        image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


def _red_corner(payload: bytes) -> str:
    """Which corner the fixture's bright mark ended up in.

    How the rotation is OBSERVED. ``Orientation`` 6 turns the stored frame 90°
    clockwise, so a mark stored top-left belongs top-right once the tag has been
    honoured — which makes this the difference between "upright" and "sideways"
    without asserting on a whole image.
    """
    image = Image.open(io.BytesIO(payload)).convert("RGB")
    width, height = image.size

    def red_at(x: int, y: int) -> bool:
        pixel = image.getpixel((x, y))
        assert isinstance(pixel, tuple), "RGB conversion should give a tuple"
        return pixel[0] > 128

    if red_at(width // 8, height // 8):
        return "top-left"
    if red_at(width - width // 8, height // 8):
        return "top-right"
    return "elsewhere"


def test_orientation_does_not_depend_on_how_big_the_photo_was() -> None:
    """Review round 1, F1.

    A camera stores the sensor's raw frame plus an ``Orientation`` tag saying
    how to turn it. Re-encoding drops the tag but not the pixels, so the resize
    rung delivered a sideways photo while the verbatim rung — same photo, just
    small enough to skip the resize — delivered an upright one. Two identical
    images differing only in resolution arrived in different orientations.

    Pinned as AGREEMENT between the two rungs rather than against one expected
    orientation, because that is the actual defect: whichever way a provider
    reads EXIF, one of the two answers was wrong.
    """
    small = _oriented_jpeg((1200, 900), orientation=6)
    large = _oriented_jpeg((4000, 3000), orientation=6)

    small_payload, _mime, _summary = bound_image_for_model(small, _sniffed(small))
    large_payload, _mime, _summary = bound_image_for_model(large, _sniffed(large))

    assert _red_corner(small_payload) == _red_corner(large_payload)
    # And upright, not merely consistent: orientation 6 turns the frame 90° CW,
    # so the mark that was top-left in the stored pixels belongs top-right.
    assert _red_corner(small_payload) == "top-right"


def test_a_rotated_photo_is_delivered_without_the_tag_that_rotated_it() -> None:
    """Once the pixels are upright the tag must NOT survive, or a provider that
    honours EXIF would rotate an already-rotated image a second time."""
    source = _oriented_jpeg((1200, 900), orientation=6)
    payload, _mime, _summary = bound_image_for_model(source, _sniffed(source))
    assert Image.open(io.BytesIO(payload)).getexif().get(274) is None


@pytest.mark.parametrize("orientation", [None, 1])
def test_an_unrotated_photo_still_takes_the_verbatim_rung(orientation) -> None:
    """The orientation check must not cost the cheap path.

    ``ImageOps.exif_transpose`` returns a ``copy()`` when there is nothing to
    do, so testing "did the object change?" reports every tagless image as
    rotated and re-encodes it for nothing. Orientation ``1`` means "already
    upright" and has to be read the same way as no tag at all.
    """
    source = _oriented_jpeg((800, 600), orientation=orientation)
    payload, mime, _summary = bound_image_for_model(source, _sniffed(source))
    assert payload == source
    assert mime == "image/jpeg"


def test_unreadable_exif_metadata_does_not_fail_the_image() -> None:
    """Orientation is a refinement, not the payload. A corrupt EXIF block raises
    from deep inside Pillow, and an unrotated image beats a failed attachment."""
    source = _oriented_jpeg((800, 600), orientation=6)

    class Exploding:
        # Runtime role (SessionProtocol). This fake stands in for an OWNER:
        # it carries no attached runtime, which is what the absent legacy
        # `is_remote` meant.
        owns_runtime = True
        outcome_is_synchronous = True
        runtime_locality: RuntimeLocality = "this-process"

        def __getattr__(self, name):
            raise OSError("corrupt EXIF")

    from local_operator import imaging

    assert imaging._needs_exif_rotation(Exploding()) is False
    # And the real path still delivers the image.
    payload, _mime, _summary = bound_image_for_model(source, _sniffed(source))
    assert payload


def test_the_source_clause_reports_the_size_on_disk_not_the_rotated_size() -> None:
    """Review round 2, F7.

    ``source WxH`` means "what you would see from ``ls`` or a re-read". Reading
    it after the transpose swapped the axes reported 3000x4000 for a file every
    other tool calls 4000x3000 — and this is the caption the MODEL reads, so a
    model deriving crop coordinates from it gets them transposed.
    """
    source = _oriented_jpeg((4000, 3000), orientation=6)
    info = _sniffed(source)
    assert info.dimensions == "4000x3000"

    _payload, _mime, summary = bound_image_for_model(source, info)
    assert "source 4000x3000" in summary
    assert "source 3000x4000" not in summary


def test_a_rotation_alone_still_declares_that_the_bytes_changed() -> None:
    """Review round 2, F7, second shape.

    An in-bounds image that is only ROTATED can come back with the same size
    and the same mime, so both of the old triggers went false and the clause
    vanished entirely — for the one case where the pixels were most rearranged.
    A PNG makes it exact: no format change to fall back on.

    Orientation ``3`` — a 180° flip — and not ``6``, which is what makes this
    test exercise the ``rotated`` trigger AT ALL. A quarter turn swaps the axes,
    so the size comparison alone already catches it and the disjunct under test
    could be deleted with every assertion still passing (review round 3, F9).
    A half turn leaves the size identical, so nothing but ``rotated`` can fire.
    """
    buffer = io.BytesIO()
    # Inside IMAGE_INGEST_MAX_EDGE on both edges, deliberately: a fixture the
    # ingest bound would RESIZE brings the size trigger back into play, and the
    # `rotated` disjunct under test could then be deleted with every assertion
    # still passing — the same hole review round 3, F9 closed for orientation 6.
    image = Image.new("RGB", (900, 700), (10, 60, 120))
    exif = Image.Exif()
    exif[274] = 3
    image.save(buffer, format="PNG", exif=exif)
    source = buffer.getvalue()

    _payload, wire_mime, summary = bound_image_for_model(source, _sniffed(source))
    assert wire_mime == "image/png", "the fixture must not change format"
    assert "900x700, " in summary, "the fixture must come back the same SIZE"
    assert "source 900x700" in summary
    assert "EXIF-rotated" in summary


def test_an_untouched_image_still_says_nothing_about_a_source() -> None:
    """The clause is for reconciling a difference. With nothing to reconcile it
    must stay absent, or every caption carries noise."""
    source = _oriented_jpeg((800, 600), orientation=None)
    _payload, _mime, summary = bound_image_for_model(source, _sniffed(source))
    assert "source" not in summary


def test_a_decompression_bomb_is_refused_before_it_is_decoded() -> None:
    """A bomb is small on disk by construction, so no byte cap can see it
    coming. The refusal has to come from the header dimensions, BEFORE the
    decode allocates ~4 bytes per pixel."""
    # A forged IHDR rather than a real file: the point is that nothing decodes
    # it, so writing 3.6 GB of RGBA to build the fixture would defeat the test.
    seed = _png((8, 8))
    header = bytearray(seed)
    header[16:20] = (30000).to_bytes(4, "big")
    header[20:24] = (30000).to_bytes(4, "big")
    info = sniff_image(bytes(header))
    assert info is not None and info.width == 30000

    with pytest.raises(ValueError) as excinfo:
        bound_image_for_model(bytes(header), info)
    assert f"{IMAGE_MAX_PIXELS:,}" in str(excinfo.value)


def test_undecodable_bytes_raise_rather_than_becoming_an_image_block() -> None:
    """Forwarding bytes that will not decode earns a 400 that no retry clears,
    because by then the bad block is already in the transcript. Raising here is
    what keeps that out of the history."""
    truncated = _png((100, 100))[:60]
    # The header still parses; only the body is gone.
    with pytest.raises(ValueError):
        bound_image_for_model(truncated, _sniffed(truncated))


# ---------------------------------------------------------------------------
# Repairing history that an older build already poisoned
# ---------------------------------------------------------------------------


def test_an_oversized_block_from_an_older_build_is_rebound() -> None:
    """The reported bug, at the unit level.

    Bounding on the way in cannot reach a block that was written before it
    shipped, and a transcript is replayed verbatim on every resume — so the
    2206x266 paste that wedged a real session kept earning the many-image
    refusal on a build whose composer could no longer produce it.
    """
    source = _png((2206, 266))
    rebound = rebound_oversize_image(base64.b64encode(source).decode("ascii"))
    assert rebound is not None, "the oversized block was left as it was"
    data, mime = rebound
    width, height = Image.open(io.BytesIO(base64.b64decode(data))).size
    assert max(width, height) <= IMAGE_MAX_EDGE
    assert max(width, height) < MANY_IMAGE_PIXEL_LIMIT
    assert width / height == pytest.approx(2206 / 266, rel=0.01), "aspect ratio was not preserved"
    assert mime == "image/png"


def test_an_in_bounds_block_is_left_completely_alone() -> None:
    """``None`` means "do not touch it", and it is the answer for almost every
    block in every conversation. Re-encoding an image the provider already
    accepts would spend CPU on every turn to make the picture worse."""
    source = _png((800, 600))
    assert rebound_oversize_image(base64.b64encode(source).decode("ascii")) is None


def test_a_block_that_cannot_be_decoded_is_kept_rather_than_dropped() -> None:
    """A repair pass must never be able to destroy context on its own.

    Bytes this cannot read may still be perfectly acceptable to the provider,
    and the ``is_image_rejection`` degrade is the net for the ones that are not.
    """
    assert rebound_oversize_image("not base64 at all!!") is None

    truncated = _png((3000, 400))[:60]  # header parses, body is gone
    assert rebound_oversize_image(base64.b64encode(truncated).decode("ascii")) is None


def test_the_repair_is_memoized_so_a_resize_is_not_paid_every_turn() -> None:
    """The rendered history is rebuilt on every turn and again for every token
    count, so an uncached repair would re-decode and re-resize the same frame
    several times a turn for the life of the session."""
    source = _png((2206, 266))
    encoded = base64.b64encode(source).decode("ascii")
    _REBOUND_CACHE.clear()

    first = rebound_oversize_image(encoded)
    assert len(_REBOUND_CACHE) == 1, "an oversized block was not memoized"
    second = rebound_oversize_image(encoded)
    assert first == second, "the memo returned a different image than the resize did"

    # In-bounds blocks are settled by a header read, so they must not consume
    # cache entries: a long session of ordinary screenshots would otherwise
    # evict the one entry that actually costs something to recompute.
    small = base64.b64encode(_png((800, 600))).decode("ascii")
    rebound_oversize_image(small)
    assert len(_REBOUND_CACHE) == 1


def test_the_memo_cannot_grow_without_bound() -> None:
    """Bounded in BYTES, because the values are whole images whose sizes differ
    by orders of magnitude — an entry count would bound the wrong quantity and
    let the map retain tens of MB for the life of the process."""
    _REBOUND_CACHE.clear()
    # Derived, not the flat 40 this used to run. The cap saturates at 16
    # entries / ~30.5 MB by roughly the 17th image; every iteration past that
    # re-proves the same invariant while allocating another ~12 MB of
    # incompressible RGB, and at 40 this was the heaviest test in the suite
    # (1047 MB peak, 30 s). The count below still overshoots the saturation
    # point comfortably (27 images, 11 evictions at the current cap), so it
    # exercises eviction rather than merely filling the map, and the assertions
    # are unchanged.
    #
    # Derived from the cap rather than hard-coded so the two cannot drift:
    # "enough entries to fill the cap, plus a margin that forces evictions".
    # Raising ``_REBOUND_CACHE_MAX_BYTES`` raises the workload with it instead
    # of silently leaving the eviction assertion non-binding.
    #
    # The assumed entry size is rounded DOWN from the measured ~1.91 MB. Round
    # it up and the derived count grows more slowly than the number of entries
    # the cap can hold, so a large enough cap stops evicting and the assertion
    # goes quiet again — the very failure this derivation removes. The margin
    # scales with the cap for the same reason.
    approx_entry_bytes = 3 * 1024 * 1024 // 2
    entries_to_fill = _REBOUND_CACHE_MAX_BYTES // approx_entry_bytes
    iterations = entries_to_fill + max(6, entries_to_fill // 4)
    for index in range(iterations):
        # Distinct sizes, so every one is a distinct cache key. Photographic
        # noise, so each result is genuinely large rather than a flat PNG that
        # compresses to nothing and would never reach the cap.
        source = _noise_png((2100 + index, 2000))
        rebound_oversize_image(base64.b64encode(source).decode("ascii"))
    retained = sum(len(data) for data, _ in _REBOUND_CACHE.values())
    assert retained <= _REBOUND_CACHE_MAX_BYTES
    assert _REBOUND_CACHE, "the cap evicted so aggressively that nothing is ever cached"
    # The point of the bound is that it EVICTS. Without this the test would
    # still pass if the cap were raised high enough to hold everything, which
    # is the regression it exists to catch.
    assert len(_REBOUND_CACHE) < iterations, "nothing was ever evicted; the cap is not binding"


# ---------------------------------------------------------------------------
# Snapcompact archive frames
#
# These are the one image source that does NOT come through
# ``bound_image_for_model`` on the way in: compaction renders them to a
# per-provider geometry that is a deliberate billing decision. The repair walks
# over them like any other block, so it must be measured against a REAL frame —
# a synthetic ``Image.new("RGB", ...)`` shares neither their mode nor their
# content, and it was exactly that gap that let a 55x size regression and a
# silent rewrite of the high-res shape pass a green suite (review round 1, F4).
# ---------------------------------------------------------------------------


def _archive_frame(provider: str, model: str) -> bytes:
    from local_operator.compaction.snapcompact import render_frame, resolve_shape

    page = ("the quick brown fox jumps over the lazy dog 0123456789 " * 40 + "\n") * 40
    return render_frame(page, resolve_shape(provider, model))


def test_an_in_spec_high_res_archive_frame_is_left_alone() -> None:
    """The Anthropic high-res shape is 1932px: over ``IMAGE_MAX_EDGE`` but UNDER
    the 2000px ceiling, so no provider would refuse it.

    1932 is a costed choice ("sweet spot under the 4,784 visual-token cap").
    Repairing it would silently re-decide a billing trade that belongs to the
    compaction layer, which is the trade this module's docstring promises to
    leave alone.
    """
    frame = _archive_frame("anthropic", "claude-opus-4.7")
    assert max(Image.open(io.BytesIO(frame)).size) == 1932, "the fixture is not the high-res shape"
    assert rebound_oversize_image(base64.b64encode(frame).decode("ascii")) is None


def test_a_repaired_archive_frame_stays_a_readable_pixel_font() -> None:
    """A bilevel frame must be resampled with NEAREST and shrunk only as far as
    the refusal ceiling demands.

    The glyphs are one-pixel strokes, so a smooth filter turns each into a grey
    ramp — which destroys the legibility the font exists for and, by replacing 2
    distinct values with 256, makes the "shrunk" frame ~21x LARGER than the
    source it was shrinking. Both failure modes are asserted here because either
    one alone would look like a reasonable result.
    """
    frame = _archive_frame("google", "gemini-2.5-pro")
    source = Image.open(io.BytesIO(frame))
    source.load()
    rebound = rebound_oversize_image(base64.b64encode(frame).decode("ascii"))
    assert rebound is not None
    repaired = Image.open(io.BytesIO(base64.b64decode(rebound[0])))
    repaired.load()

    colors = repaired.getcolors(maxcolors=256)
    assert colors is not None and len(colors) <= 2, "the pixel font was antialiased into a ramp"

    # Stated against the alternative rather than against a bare ratio. Some
    # growth is unavoidable — a downscale destroys the horizontal run lengths
    # PNG was compressing — so the meaningful claim is not "it got smaller" but
    # "it did not get catastrophically bigger the way a smooth filter makes it".
    smooth = source.resize(repaired.size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    smooth.save(buffer, format="PNG")
    assert len(base64.b64decode(rebound[0])) * 4 < len(
        buffer.getvalue()
    ), "the repair is no better than the antialiasing path it exists to avoid"
    # Shrunk to the refusal ceiling, not all the way to IMAGE_MAX_EDGE: every
    # pixel taken off a 1px stroke is a stroke that may vanish.
    assert max(repaired.size) <= MANY_IMAGE_PIXEL_LIMIT
    assert max(repaired.size) > IMAGE_MAX_EDGE, "line art was shrunk further than it had to be"


def test_a_repair_lands_under_the_refusal_line_not_exactly_on_it() -> None:
    """The boundary is inferred from an error message, so it must not be sat on.

    The provider says dimensions that "exceed max allowed size ... 2000 pixels",
    which reads as making 2000 itself legal — but this is the one number whose
    failure mode is a permanently wedged session, and the module already refuses
    to sit on it for the ingest cap. A repair that landed exactly on 2000 would
    be betting the fix on a strict inequality nobody has tested.
    """
    source = _bilevel_png((2400, 900))
    rebound = rebound_oversize_image(base64.b64encode(source).decode("ascii"))
    assert rebound is not None
    repaired = Image.open(io.BytesIO(base64.b64decode(rebound[0])))
    assert max(repaired.size) < MANY_IMAGE_PIXEL_LIMIT, "a repair landed on the refusal line"

    # And the gate itself is exclusive: a block already at the limit is legal
    # and must not be rewritten.
    at_limit = _bilevel_png((MANY_IMAGE_PIXEL_LIMIT, 900))
    assert rebound_oversize_image(base64.b64encode(at_limit).decode("ascii")) is None


def test_a_dithered_halftone_is_not_treated_as_line_art() -> None:
    """Two distinct values is NOT the same predicate as line art, and the right
    resampler is opposite for the two.

    A halftone encodes tone as the RATIO of alternating black and white pixels,
    so dropping every other pixel destroys the tone it was encoding — the exact
    thing NEAREST does. This runs on the INGEST path too (every paste, every
    ``read``), so getting it wrong silently degrades scans and dithered images
    that have nothing to do with the archive frames the branch exists for.
    """
    dithered = Image.linear_gradient("L").resize((3000, 1200)).convert("1").convert("L")
    buffer = io.BytesIO()
    dithered.save(buffer, format="PNG")
    source = buffer.getvalue()

    assert dithered.getcolors(maxcolors=2) is not None, "the fixture is not two-valued"
    assert not _is_line_art(Image.open(io.BytesIO(source))), "a halftone was called line art"

    payload, _mime, _summary = bound_image_for_model(source, _sniffed(source))
    got = Image.open(io.BytesIO(payload)).convert("L")
    reference = (
        Image.linear_gradient("L")
        .resize((3000, 1200))
        .resize(got.size, Image.Resampling.LANCZOS)
        .convert("L")
    )
    # Both images are single-band ``L``, so the samples are ints; the stub types
    # these accessors wide enough to include the multi-band tuple form, hence
    # the explicit narrowing rather than arithmetic on an ``int | tuple``.
    reference_band = [int(value) for value in reference.tobytes()]
    got_band = [int(value) for value in got.tobytes()]
    error = statistics.fmean(abs(a - b) for a, b in zip(reference_band, got_band))
    # A smooth downscale reconstructs the gradient (~11); NEAREST shreds it (~85).
    assert error < 30, f"the halftone lost its tone (mean error {error:.1f})"


@pytest.mark.parametrize(
    ("height", "solid_period"),
    [
        # Defeats a ROUND `height // 64` stride: at 2048 that stride is 32, and
        # every row it reads is one of the solid ones.
        (2048, 32),
        (1280, 20),
        # Defeats a PRIME stride of 31, which collapses whenever the height is a
        # multiple of 31 — 930 reads 30 distinct rows, 155 reads 5, 62 reads 2,
        # and every one of them is solid.
        (930, 31),
        (155, 31),
        (62, 31),
    ],
)
def test_a_periodic_dither_is_never_misread_as_line_art(height: int, solid_period: int) -> None:
    """The density must be measured over every pixel, not over sampled rows.

    Any stride can be aliased by content whose vertical period shares a factor
    with it, and the misclassification is not a near miss: a halftone called
    line art is downscaled with NEAREST, which destroys the tone the alternating
    pixels encode (~85 mean error against ~11 for LANCZOS).

    Two strides have been tried in this function and each is defeated by a
    different case below, which is why the fixture is parametrised over the
    content period rather than pinned to one shape. A sampled implementation of
    any stride fails at least one of these, so a future return to sampling fails
    here rather than in a user's transcript.
    """
    width = 600
    image = Image.new("L", (width, height), 0)
    for y in range(height):
        # Dithered everywhere EXCEPT rows on the period, which are left solid
        # black — those are the rows an aliased sample reads.
        if y % solid_period:
            for x in range(0, width, 2):
                image.putpixel((x, y), 255)

    assert image.getcolors(maxcolors=2) is not None, "the fixture is not two-valued"
    assert not _is_line_art(
        image
    ), f"a period-{solid_period} dither at height {height} was misread as line art"


def test_line_art_is_still_recognised_at_a_stride_aligned_height() -> None:
    """The exact measurement must not have cost us the true positive.

    The companion to the test above: genuine line art at one of the same
    collapsing heights still has to reach the NEAREST path, or the fix for the
    aliasing would have been bought by disabling the feature.
    """
    width, height = 600, 930
    image = Image.new("L", (width, height), 255)
    for y in range(0, height, 16):  # flat horizontal rules — solid runs
        for x in range(width):
            image.putpixel((x, y), 0)

    assert _is_line_art(image), "flat rules were not recognised as line art"


def test_a_photograph_is_still_resized_smoothly_to_the_cheap_bound() -> None:
    """The NEAREST path is for line art only. Photographic content has no
    strokes to lose, is what the 1568 cost argument was measured on, and would
    look aliased under a nearest-neighbour downscale."""
    source = _noise_png((2600, 1200))
    rebound = rebound_oversize_image(base64.b64encode(source).decode("ascii"))
    assert rebound is not None
    repaired = Image.open(io.BytesIO(base64.b64decode(rebound[0])))
    assert max(repaired.size) == IMAGE_MAX_EDGE, "a photo was not taken to the cheap bound"


def test_line_art_keeps_the_correctness_bound_on_ingest() -> None:
    """PR #603 review round 1, F1.

    The ingest bound is a BILLING argument measured on photographic content,
    which has no one-pixel strokes to lose. Bilevel renderings of a small pixel
    font do, and the repair path has carried a carve-out for exactly this since
    review round 2, F8 — ingest took the sharper reduction with none of the
    protection.

    Not hypothetical: a snapcompact archive frame is a 1568px bilevel rendering
    of a 5x7 pixel font, and it reaches this function whenever such a frame is
    re-read. At 1024 its glyphs lose strokes; measured on a real
    ``render_frame`` output, "The session was compacted" is legible at 1568 and
    is not at 1024.
    """
    from local_operator.compaction import snapcompact

    text = "\n".join(
        [
            "The session was compacted at 2026-09-04T01:12Z after the context",
            "reached 412,336 tokens against a 600,000 ceiling. Below is the",
            "archived middle of the conversation, rendered as pixel-font frames.",
        ]
        * 6
    )
    frame = snapcompact.render_frame(text, snapcompact.resolve_shape("anthropic", "claude-opus-5"))
    info = _sniffed(frame)
    assert (
        max(info.width or 0, info.height or 0) > IMAGE_INGEST_MAX_EDGE
    ), "the fixture must be over the ingest bound or it proves nothing"

    payload, _mime, _summary = bound_image_for_model(frame, info)

    # Byte-identical passthrough, not merely "not shrunk to 1024": a frame this
    # function rewrites is also a frame a prompt cache has to re-write.
    assert payload == frame
    width, height = Image.open(io.BytesIO(payload)).size
    assert max(width, height) <= IMAGE_MAX_EDGE


def test_photographic_content_still_takes_the_cheaper_ingest_bound() -> None:
    """The mirror of the carve-out above: it must not swallow the saving.

    A photographic image has no strokes to lose, so it takes
    :data:`IMAGE_INGEST_MAX_EDGE` and the billed-area reduction the bound
    exists for.
    """
    source = _noise_png((2560, 1440))
    payload, _mime, _summary = bound_image_for_model(source, _sniffed(source))
    width, height = Image.open(io.BytesIO(payload)).size
    assert max(width, height) == IMAGE_INGEST_MAX_EDGE


def test_a_repair_keeps_png_when_jpeg_would_be_bigger() -> None:
    """The lossy rung must MEASURE rather than assume it wins.

    Sharp noise over an 8-colour palette at 1568x1176 measures ~1.12 MiB as PNG
    (over :data:`IMAGE_MAX_BYTES`, so the lossy rung fires) against ~1.70 MiB as
    quality-85 JPEG. Taking JPEG on the way past the budget would be worse on
    BOTH axes, bigger and lossy, so the rung declines itself.

    Exercised at the REPAIR bound rather than through ``read``: bounding ingest
    to :data:`IMAGE_INGEST_MAX_EDGE` caps the delivered area at 1024x1024, and
    at that area the rung's two conditions never hold together. A palette-noise
    sweep walks three regimes in order — PNG smaller and under budget, then
    JPEG smaller and still under budget, then JPEG smaller with PNG over
    budget — and the rung would need a fourth between the first and the last.

    Figures are deliberately NOT restated here: this comment carried three
    different wrong mechanisms across three review rounds before the generator
    was checked in. Run ``scripts/measure_ingest_lossy_rung.py`` for the table;
    the crossover colour counts are fixture-specific, the regime ORDERING is
    not, and the ordering is the whole argument.

    Still reachable whenever a caller passes an explicit ``max_edge``
    (``rebound_oversize_image`` does), which is where the branch needs cover.
    """
    rng = random.Random(1234)
    palette = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (0, 255, 255),
        (255, 0, 255),
        (255, 255, 255),
        (0, 0, 0),
    ]
    image = Image.new("RGB", (1568, 1176))
    pixels = image.load()
    assert pixels is not None
    for y in range(1176):
        for x in range(1568):
            pixels[x, y] = palette[rng.randrange(len(palette))]
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True, compress_level=9)
    source = buffer.getvalue()

    payload, mime, _summary = bound_image_for_model(
        source, _sniffed(source), max_edge=IMAGE_MAX_EDGE
    )
    assert mime == "image/png", "the lossy rung took a JPEG that was BIGGER"
    assert len(payload) > IMAGE_MAX_BYTES, "the fixture no longer reaches the rung"


def test_a_block_under_every_pixel_ceiling_can_still_be_too_heavy() -> None:
    """Dimensions cannot predict the byte wall.

    Providers refuse an image block over 5 MB of base64, and an incompressible
    1900x1900 PNG clears every pixel ceiling while encoding to ~14.5 MB — so a
    dimension-only gate leaves a block that is certain to be refused.
    """
    source = _noise_png((1900, 1900))
    encoded = base64.b64encode(source).decode("ascii")
    assert max(Image.open(io.BytesIO(source)).size) <= MANY_IMAGE_PIXEL_LIMIT
    assert len(encoded) > IMAGE_REFUSAL_MAX_B64_BYTES, "the fixture is not actually too heavy"

    rebound = rebound_oversize_image(encoded)
    assert rebound is not None, "a block that would be refused on size was left in the history"
    assert len(rebound[0]) < len(encoded), "the repair did not make it lighter"


def test_the_memo_survives_a_working_set_larger_than_the_cap(monkeypatch) -> None:
    """Eviction must be oldest-first, not clear-on-overflow.

    The access pattern here is a full WALK of the same history on every render,
    not random lookups, and that is what makes the difference matter: clearing
    on overflow empties the cache part-way through each walk, so every later
    frame in that same walk misses and the memo never warms at all — measured at
    3,858 ms per warm walk against ~5 ms when the set fits.

    The cap is monkeypatched down rather than fed enough real images to reach
    32 MB. Feeding it the real thing would make this a slow test that only
    exercises eviction by accident, and the earlier version of this test did
    exactly that and proved nothing: it used four renders of the SAME text,
    which are byte-identical and collapse to one cache entry occupying 0.36% of
    the cap, so eviction never ran and the test passed against the very
    clear-on-overflow code it was written to forbid (review round 3, F10).
    """
    sources = [_noise_png((2100 + index * 40, 2000)) for index in range(6)]
    encoded = [base64.b64encode(source).decode("ascii") for source in sources]
    assert len({len(item) for item in encoded}) == len(encoded), "fixtures are not distinct"

    _REBOUND_CACHE.clear()
    for item in encoded:
        rebound_oversize_image(item)
    assert len(_REBOUND_CACHE) == len(encoded), "distinct images shared a cache entry"

    # Force a cap that fits THREE entries, then walk the whole set. Three is
    # the smallest size at which the two policies diverge: at a two-entry cap
    # both leave the final pair, so a smaller cap would make this test unable to
    # tell them apart no matter what it asserted.
    entries = sorted(len(data) for data, _ in _REBOUND_CACHE.values())
    monkeypatch.setattr(imaging, "_REBOUND_CACHE_MAX_BYTES", sum(entries[:3]))
    _REBOUND_CACHE.clear()
    for item in encoded:
        rebound_oversize_image(item)

    retained = sum(len(data) for data, _ in _REBOUND_CACHE.values())
    assert retained <= imaging._REBOUND_CACHE_MAX_BYTES, "the cap was exceeded"

    # The discriminating assertion, and it has to be about SIZE as well as
    # identity: clear-on-overflow refills from empty and so ends the walk
    # holding only the two entries added since it last cleared, while
    # oldest-first keeps the cache full at three. Both end with a newest-suffix,
    # so asserting identity alone would pass against either.
    assert len(_REBOUND_CACHE) == 3, (
        "eviction did not keep the cache full; a clearing cache refills from "
        f"empty and ends the walk holding fewer ({len(_REBOUND_CACHE)})"
    )
    expected = [hashlib.sha256(source).hexdigest() for source in sources]
    survivors = list(_REBOUND_CACHE)
    assert survivors == expected[-len(survivors) :], (
        "eviction did not keep the newest entries; a clearing cache leaves a "
        f"different set ({survivors} against {expected[-len(survivors):]})"
    )


def test_an_oversized_archive_frame_is_repaired_without_going_lossy() -> None:
    """The Google shape is 2048px and IS refusable, so it must be repaired —
    but archive frames are grayscale renderings of a 5x7 bitmap font, and the
    whole point of that font is that it stays crisp and deterministic.

    Widening the mode to RGB tripled the PNG, blew ``IMAGE_MAX_BYTES`` and
    dropped the frame onto the lossy JPEG rung, putting ringing artifacts on
    pixel-font text and inflating one measured frame 55x.
    """
    frame = _archive_frame("google", "gemini-2.5-pro")
    source = Image.open(io.BytesIO(frame))
    assert max(source.size) > MANY_IMAGE_PIXEL_LIMIT, "the fixture is not refusable"
    assert source.mode == "L", "the fixture is not the grayscale render"

    rebound = rebound_oversize_image(base64.b64encode(frame).decode("ascii"))
    assert rebound is not None, "a refusable frame was left in the history"
    data, mime = rebound
    assert mime == "image/png", "a pixel-font frame was re-encoded lossily"
    repaired = Image.open(io.BytesIO(base64.b64decode(data)))
    assert repaired.mode == "L", "grayscale was widened, which is what forces the JPEG rung"
    assert max(repaired.size) <= MANY_IMAGE_PIXEL_LIMIT


def _ui_frame(size: tuple[int, int]) -> bytes:
    """A synthetic desktop screenshot: chrome, small labels, and a photo block.

    Deliberately NOT line art. The ladder exempts bilevel sources from the
    tighter bounds (see ``IMAGE_INGEST_MAX_EDGE``), so a two-tone fixture would
    take the exemption and prove nothing about the screen edge. A photographic
    block with per-pixel noise is what keeps ``_is_line_art`` answering "no",
    and it is also what makes the PNG large enough for the byte cap to mean
    something.
    """
    from PIL import ImageDraw

    width, height = size
    image = Image.new("RGB", size, (246, 246, 248))
    draw = ImageDraw.Draw(image)
    # Window chrome and a tab strip, the 10-11px text this edge is chosen for.
    draw.rectangle((0, 0, width, 36), fill=(222, 225, 232))
    draw.rectangle((8, 6, 220, 30), fill=(255, 255, 255))
    draw.text((14, 12), "Documents — Finder", fill=(40, 42, 48))
    draw.rectangle((8, 44, width - 8, 68), fill=(255, 255, 255))
    draw.text((16, 50), "https://example.internal/reports/q3?tab=summary", fill=(60, 62, 70))
    for row in range(12):
        y = 90 + row * 22
        draw.text(
            (20, y),
            f"row {row:02d}   2026-03-1{row % 10}   invoice-{row:04d}.pdf",
            fill=(30, 30, 34),
        )
    # The photographic block: per-pixel noise over a third of the frame, which
    # is what stops the whole thing reading as line art.
    import os

    noise_size = (width // 3, height // 3)
    noise = Image.frombytes("RGB", noise_size, os.urandom(noise_size[0] * noise_size[1] * 3))
    image.paste(noise, (width - noise_size[0] - 20, height - noise_size[1] - 20))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_screen_edge_bounds_a_1080p_frame_to_1280x720_under_the_byte_cap() -> None:
    """The screen bound is what an eval adapter publishes as ``model_visible``.

    Three properties at once, because the adapter depends on all three: the
    frame comes back at exactly 1280x720 (the geometry it will advertise), the
    payload is inside the byte cap (so the request is sendable), and the media
    type is one the clients serialize (the ladder is free to pick either).
    """
    frame = _ui_frame((1920, 1080))
    assert not _is_line_art(
        Image.open(io.BytesIO(frame))
    ), "the fixture took the line-art exemption"

    payload, mime, _summary = bound_image_for_model(
        frame, _sniffed(frame), max_edge=IMAGE_SCREEN_MAX_EDGE
    )

    assert Image.open(io.BytesIO(payload)).size == (1280, 720)
    assert len(payload) <= IMAGE_MAX_BYTES, (
        f"a bounded screen frame is {len(payload)} bytes, over the "
        f"{IMAGE_MAX_BYTES}-byte cap the ladder promises"
    )
    assert mime in {"image/png", "image/jpeg"}


def test_screen_edge_leaves_a_720p_frame_verbatim() -> None:
    """Already inside the bound means untouched — no re-encode, no resize.

    A guest that already renders at the model's size must not pay a PNG
    round-trip, which routinely makes screenshots BIGGER (see the ladder's
    first rung).
    """
    frame = _ui_frame((1280, 720))

    payload, mime, _summary = bound_image_for_model(
        frame, _sniffed(frame), max_edge=IMAGE_SCREEN_MAX_EDGE
    )

    assert payload == frame, "a frame already at the screen edge was re-encoded"
    assert mime == "image/png"


# ---------------------------------------------------------------------------
# The context downscale: the image-budget fidelity policy
# ---------------------------------------------------------------------------


def test_downscale_context_frame_shrinks_a_screenshot_to_the_rung() -> None:
    """The core promise: fewer bytes, still a decodable, sendable image, and
    the long edge bounded to the rung it was asked for."""
    frame = _ui_frame((1280, 800))
    encoded = base64.b64encode(frame).decode("ascii")
    _CONTEXT_FRAME_CACHE.clear()

    result = downscale_context_frame(encoded, "image/png", max_edge=IMAGE_INGEST_MAX_EDGE)

    assert result is not None
    data, mime = result
    assert len(data) < len(encoded), "the rung did not save a byte"
    assert mime in {"image/png", "image/jpeg"}
    info = sniff_image(base64.b64decode(data))
    assert info is not None and info.width is not None and info.height is not None
    assert max(info.width, info.height) <= IMAGE_INGEST_MAX_EDGE


def test_downscale_context_frame_tighter_rungs_are_smaller() -> None:
    """The rung walk depends on the ordering, and each rung renders from the
    ORIGINAL bytes — never from a previous rung's result, so no generation
    loss compounds between rungs."""
    frame = _ui_frame((1280, 800))
    encoded = base64.b64encode(frame).decode("ascii")
    _CONTEXT_FRAME_CACHE.clear()

    wide = downscale_context_frame(encoded, "image/png", max_edge=IMAGE_CONTEXT_EDGES[0])
    tight = downscale_context_frame(encoded, "image/png", max_edge=IMAGE_CONTEXT_EDGES[-1])

    assert wide is not None and tight is not None
    assert len(tight[0]) < len(wide[0])
    tight_info = sniff_image(base64.b64decode(tight[0]))
    assert tight_info is not None and tight_info.width is not None
    assert max(tight_info.width or 0, tight_info.height or 0) <= IMAGE_CONTEXT_EDGES[-1]


def test_downscale_context_frame_leaves_unshrinkable_and_unreadable_blocks_alone() -> None:
    """``None`` is the fallback for everything this cannot improve: a frame
    already inside the rung with no codec win, bytes that are not an image,
    and bytes that are not even base64 — the caller's contract is that the
    original block then survives verbatim."""
    _CONTEXT_FRAME_CACHE.clear()
    tiny = base64.b64encode(_png((200, 150))).decode("ascii")
    assert downscale_context_frame(tiny, "image/png", max_edge=1024) is None

    not_an_image = base64.b64encode(b"just prose, not a picture").decode("ascii")
    assert downscale_context_frame(not_an_image, "image/png", max_edge=1024) is None

    assert downscale_context_frame("not base64 at all!!", "image/png", max_edge=1024) is None


def test_downscale_context_frame_is_memoized_per_bytes_and_rung() -> None:
    """The walk re-runs on every render; without the memo every context frame
    would be decoded and re-encoded again on each turn. The rung is part of
    the key because the same frame is re-rendered when the ladder steps down."""
    frame = _ui_frame((1280, 800))
    encoded = base64.b64encode(frame).decode("ascii")
    _CONTEXT_FRAME_CACHE.clear()

    first = downscale_context_frame(encoded, "image/png", max_edge=1024)
    assert len(_CONTEXT_FRAME_CACHE) == 1, "a settled result was not memoized"
    assert downscale_context_frame(encoded, "image/png", max_edge=1024) == first
    assert len(_CONTEXT_FRAME_CACHE) == 1

    tight = downscale_context_frame(encoded, "image/png", max_edge=512)
    assert tight is not None and tight != first
    assert len(_CONTEXT_FRAME_CACHE) == 2, "the rung is not part of the memo key"


def test_downscale_context_frame_caches_a_no_op_negative() -> None:
    """A frame this rung cannot shrink is cached as a NEGATIVE, so the walk
    that re-runs on every render does not pay a sniff and an encode attempt
    for it again."""
    tiny = base64.b64encode(_png((200, 150))).decode("ascii")
    _CONTEXT_FRAME_CACHE.clear()
    assert downscale_context_frame(tiny, "image/png", max_edge=1024) is None
    assert len(_CONTEXT_FRAME_CACHE) == 1
    assert downscale_context_frame(tiny, "image/png", max_edge=1024) is None
    assert len(_CONTEXT_FRAME_CACHE) == 1, "the negative was recomputed"


def test_downscale_context_frame_keeps_line_art_bilevel_and_png() -> None:
    """One-pixel strokes do not survive the JPEG step, so a bilevel source is
    resized with NEAREST and stays PNG — the same exemption the refit ladder
    makes."""
    frame = _bilevel_png((1568, 500))
    encoded = base64.b64encode(frame).decode("ascii")
    _CONTEXT_FRAME_CACHE.clear()

    result = downscale_context_frame(encoded, "image/png", max_edge=1024)

    assert result is not None
    data, mime = result
    assert mime == "image/png", "line art took the lossy rung"
    assert len(data) < len(encoded)
    image = Image.open(io.BytesIO(base64.b64decode(data))).convert("L")
    colors = image.getcolors(maxcolors=8)
    assert colors is not None and len(colors) <= 2, "the downscale greyed the strokes"


def test_the_context_frame_memo_evicts_oldest_first(monkeypatch) -> None:
    """Same shape the rebound memo is held to: the cap counts payload bytes,
    and an over-cap walk drops the oldest entries rather than clearing (a
    clear would be re-triggered by every later frame in the same walk)."""
    _CONTEXT_FRAME_CACHE.clear()
    frames = [_ui_frame((1200 + index, 800)) for index in range(4)]
    encoded = [base64.b64encode(frame).decode("ascii") for frame in frames]
    shrunk: list[tuple[str, str]] = []
    for item in encoded:
        result = downscale_context_frame(item, "image/png", max_edge=1024)
        assert result is not None
        shrunk.append(result)
    lengths = sorted(len(payload) for payload, _mime in shrunk)
    cap = max(lengths[-1], lengths[0] + lengths[1])
    monkeypatch.setattr(imaging, "_CONTEXT_FRAME_CACHE_MAX_BYTES", cap)
    _CONTEXT_FRAME_CACHE.clear()
    for item in encoded:
        downscale_context_frame(item, "image/png", max_edge=1024)
    retained = sum(len(value[0]) for value in _CONTEXT_FRAME_CACHE.values() if value is not None)
    assert retained <= cap
    assert _CONTEXT_FRAME_CACHE, "the cap evicted so aggressively that nothing is cached"
    assert len(_CONTEXT_FRAME_CACHE) < len(encoded), "nothing was evicted; the cap is not binding"


# ---------------------------------------------------------------------------
# Shared 64 KiB opaque PNG -> JPEG wire compression
# ---------------------------------------------------------------------------


def _screenshot_rgb(width: int, height: int) -> Image.Image:
    from PIL import ImageFilter

    rng = random.Random(42)
    canvas = Image.new("RGB", (width, height), (245, 246, 248))
    patch_w, patch_h = min(800, width), min(480, height)
    small = Image.frombytes(
        "RGB",
        (max(1, patch_w // 4), max(1, patch_h // 4)),
        rng.randbytes(max(1, patch_w // 4) * max(1, patch_h // 4) * 3),
    )
    patch = small.resize((patch_w, patch_h), Image.Resampling.BICUBIC).filter(
        ImageFilter.GaussianBlur(radius=2.0)
    )
    canvas.paste(patch, ((width - patch_w) // 2, (height - patch_h) // 2))
    return canvas


def _save_img(image: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def test_maybe_compress_opaque_png_to_jpeg_threshold_and_geometry() -> None:
    """< 64 KiB PNG stays None; >= 64 KiB opaque screenshot compresses to
    same-dimension quality-78 optimized JPEG with >= 2x savings and meaningful
    reduction versus quality 88."""
    from local_operator.imaging import (
        PNG_WIRE_COMPRESS_MIN_BYTES,
        PNG_WIRE_JPEG_QUALITY,
        maybe_compress_opaque_png_to_jpeg,
    )

    assert PNG_WIRE_COMPRESS_MIN_BYTES == 64 * 1024
    assert PNG_WIRE_JPEG_QUALITY == 78

    below = _save_img(_screenshot_rgb(220, 124), "PNG")
    assert len(below) < PNG_WIRE_COMPRESS_MIN_BYTES
    assert maybe_compress_opaque_png_to_jpeg(below) is None

    above = _save_img(_screenshot_rgb(320, 180), "PNG")
    assert len(above) >= PNG_WIRE_COMPRESS_MIN_BYTES
    jpeg = maybe_compress_opaque_png_to_jpeg(above)
    assert jpeg is not None
    assert len(jpeg) * 2 <= len(above)
    with Image.open(io.BytesIO(jpeg)) as out:
        assert out.format == "JPEG"
        assert out.size == (320, 180)

    # Quality 78 + optimize=True measurably trims wire bytes vs legacy q88 at exact 1280x720.
    hd = _save_img(_screenshot_rgb(1280, 720), "PNG")
    hd_q78 = maybe_compress_opaque_png_to_jpeg(hd)
    hd_q88 = maybe_compress_opaque_png_to_jpeg(hd, quality=88)
    assert hd_q78 is not None and hd_q88 is not None
    assert len(hd_q78) < len(hd_q88) * 0.85
    with Image.open(io.BytesIO(hd_q78)) as out:
        assert out.format == "JPEG"
        assert out.size == (1280, 720)

    # Generic bound_image_for_model verbatim contract stays untouched.
    verbatim_payload, verbatim_mime, _ = bound_image_for_model(above, _sniffed(above))
    assert verbatim_payload == above
    assert verbatim_mime == "image/png"


def test_maybe_compress_opaque_png_to_jpeg_protects_rgb_expanded_line_art() -> None:
    """RGB-expanded snapcompact glyph frames and <=16-color RGB schematics stay
    lossless PNG even when uncompressed PNG bytes exceed 64 KiB and JPEG would
    be >10x smaller."""
    from PIL import ImageDraw

    from local_operator.compaction import snapcompact
    from local_operator.imaging import (
        PNG_WIRE_COMPRESS_MIN_BYTES,
        PNG_WIRE_JPEG_QUALITY,
        _is_low_color_line_art,
        maybe_compress_opaque_png_to_jpeg,
    )

    # 1. Real snapcompact archive frame widened to RGB and stored uncompressed.
    shape = snapcompact.resolve_shape("anthropic", "claude-opus-5-5")
    text = "\n".join(
        f"Line {i:04d}: def handle_request(ctx): return ctx.ok({i})" for i in range(180)
    )
    frame_l = Image.open(io.BytesIO(snapcompact.render_frame(text, shape)))
    frame_rgb = frame_l.convert("RGB")
    assert _is_low_color_line_art(frame_rgb) is True
    snap_png = _save_img(frame_rgb, "PNG", compress_level=0)
    snap_jpg = _save_img(frame_rgb, "JPEG", quality=PNG_WIRE_JPEG_QUALITY, optimize=True)
    assert len(snap_png) >= PNG_WIRE_COMPRESS_MIN_BYTES
    assert len(snap_jpg) * 2 <= len(snap_png)
    assert maybe_compress_opaque_png_to_jpeg(snap_png) is None

    # 2. Crisp 4-color RGB CAD/line-art diagram.
    cad = Image.new("RGB", (600, 450), (255, 255, 255))
    draw = ImageDraw.Draw(cad)
    for y in range(16, 434, 18):
        draw.line([(16, y), (584, y)], fill=(220, 225, 230), width=1)
    for i in range(0, 360, 40):
        draw.rectangle([24 + i, 24 + i // 2, 120 + i, 80 + i // 2], outline=(0, 0, 0), width=2)
        draw.line([(24 + i, 24 + i // 2), (120 + i, 80 + i // 2)], fill=(180, 20, 20), width=1)
    assert _is_low_color_line_art(cad) is True
    cad_png = _save_img(cad, "PNG", compress_level=0)
    cad_jpg = _save_img(cad, "JPEG", quality=PNG_WIRE_JPEG_QUALITY, optimize=True)
    assert len(cad_png) >= PNG_WIRE_COMPRESS_MIN_BYTES
    assert len(cad_jpg) * 2 <= len(cad_png)
    assert maybe_compress_opaque_png_to_jpeg(cad_png) is None

    # 3. Normal multi-color screenshot is NOT classified as low-color line art.
    shot = _screenshot_rgb(640, 360)
    assert _is_low_color_line_art(shot) is False
    shot_png = _save_img(shot, "PNG")
    assert maybe_compress_opaque_png_to_jpeg(shot_png) is not None


def test_maybe_compress_opaque_png_to_jpeg_guards_transparency_modes_exif_and_bomb() -> None:
    from local_operator.imaging import (
        PNG_WIRE_COMPRESS_MIN_BYTES,
        maybe_compress_opaque_png_to_jpeg,
    )

    shot = _screenshot_rgb(640, 360)

    # Opaque RGBA and grayscale L/LA qualify.
    opaque_rgba = _save_img(shot.convert("RGBA"), "PNG")
    assert len(opaque_rgba) >= PNG_WIRE_COMPRESS_MIN_BYTES
    assert maybe_compress_opaque_png_to_jpeg(opaque_rgba) is not None

    opaque_la = _save_img(shot.convert("LA"), "PNG")
    assert len(opaque_la) >= PNG_WIRE_COMPRESS_MIN_BYTES
    assert maybe_compress_opaque_png_to_jpeg(opaque_la) is not None

    # Semi-transparent RGBA or LA rejected.
    trans_rgba_img = shot.convert("RGBA")
    trans_rgba_img.putpixel((0, 0), (1, 2, 3, 254))
    assert maybe_compress_opaque_png_to_jpeg(_save_img(trans_rgba_img, "PNG")) is None

    # Palette mode P rejected.
    pal = _save_img(shot.convert("P"), "PNG")
    assert maybe_compress_opaque_png_to_jpeg(pal) is None

    # Non-identity EXIF orientation rejected.
    exif = Image.Exif()
    exif[274] = 6
    assert maybe_compress_opaque_png_to_jpeg(_save_img(shot, "PNG", exif=exif)) is None

    # Pixel bomb guard rejected.
    shot_png = _save_img(shot, "PNG")
    assert maybe_compress_opaque_png_to_jpeg(shot_png, max_pixels=100_000) is None


def test_is_low_color_line_art_handles_bilevel_mode_1() -> None:
    """Pillow mode ``"1"`` reports pixel values ``(0, 1)`` from ``getcolors()``;
    crisp bilevel line art still qualifies as full contrast while dithered
    halftones and solid single-color mode ``"1"`` images stay rejected."""
    from PIL import ImageDraw

    from local_operator.imaging import _is_low_color_line_art

    crisp = Image.new("1", (320, 200), 1)
    draw = ImageDraw.Draw(crisp)
    for y in range(20, 180, 20):
        draw.line([(16, y), (304, y)], fill=0, width=1)
    assert crisp.getcolors(maxcolors=4) is not None
    assert _is_low_color_line_art(crisp) is True

    solid = Image.new("1", (64, 64), 1)
    assert _is_low_color_line_art(solid) is False

    dithered = Image.linear_gradient("L").resize((320, 200)).convert("1")
    assert _is_low_color_line_art(dithered) is False


def _desktop_scene_image(width: int = 1280, height: int = 720) -> Image.Image:
    """Synthetic realistic desktop screenshot with top/bottom OS bars and UI body."""
    from PIL import ImageDraw

    img = Image.new("RGB", (width, height), (242, 244, 248))
    draw = ImageDraw.Draw(img)
    # Top menu bar (inside top 4% = 0..28px) and bottom taskbar (bottom 5% = 684..720px).
    draw.rectangle((0, 0, width, 26), fill=(32, 36, 44))
    draw.rectangle((0, height - 34, width, height), fill=(28, 32, 40))
    # App window chrome + sidebar + form card in the middle viewport.
    draw.rectangle((60, 60, 300, 640), fill=(224, 228, 236))
    draw.rectangle((320, 60, 1220, 640), fill=(255, 255, 255), outline=(180, 186, 196))
    # Form input field (initially blank white with light border).
    draw.rectangle((380, 180, 860, 224), fill=(255, 255, 255), outline=(140, 150, 165))
    # Repeating content stripes lower in the page so scrolling produces visible shift.
    for row in range(6):
        y0 = 280 + row * 56
        fill = (210, 220, 235) if row % 2 == 0 else (160, 175, 195)
        draw.rectangle((380, y0, 1140, y0 + 28), fill=fill)
    return img


def _encode_image(img: Image.Image, fmt: str = "PNG", **kwargs: object) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def _load_default_font(size: int = 14) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def test_perceptual_screen_thumbnail_masks_clock_bars_and_degrades_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import ImageDraw

    from local_operator.imaging import (
        clock_masked_screen_digest,
        perceptual_frames_similar,
        perceptual_screen_thumbnail,
        perceptual_screen_thumbnail_with_size,
        perceptual_screens_similar,
    )

    base = _desktop_scene_image()
    base_bytes = _encode_image(base, "PNG")
    sig_base = perceptual_screen_thumbnail_with_size(base_bytes)
    assert sig_base is not None
    assert sig_base[0] == 1280 and sig_base[1] == 720
    thumb_base = perceptual_screen_thumbnail(base_bytes)
    assert thumb_base is not None
    assert thumb_base == sig_base[2]
    assert len(thumb_base) == 64 * 36

    digest_base = clock_masked_screen_digest(base_bytes)
    assert digest_base is not None and len(digest_base) == 64

    # 1. Positive control: clock ticks in top 4% bar + status indicator in bottom 5% bar
    #    produce an IDENTICAL masked thumbnail, exact clock-masked digest, and MAD=0.0.
    ticked = base.copy()
    draw = ImageDraw.Draw(ticked)
    draw.rectangle((1120, 4, 1260, 22), fill=(255, 255, 255))
    draw.rectangle((1140, 692, 1265, 714), fill=(250, 200, 60))
    ticked_png = _encode_image(ticked, "PNG")
    thumb_ticked = perceptual_screen_thumbnail(ticked_png)
    assert thumb_ticked is not None
    assert thumb_ticked == thumb_base
    assert clock_masked_screen_digest(ticked_png) == digest_base
    similar, mad = perceptual_frames_similar(thumb_base, thumb_ticked)
    assert similar is True and mad == 0.0
    assert perceptual_screens_similar(base_bytes, ticked_png) == (True, 0.0)

    # 2. Positive control: 1-px blinking text caret inside a form field across
    #    PNG, JPEG q=85, and JPEG q=78 stays similar on both thumbnail and full checks.
    caret = ticked.copy()
    draw_caret = ImageDraw.Draw(caret)
    draw_caret.line((392, 190, 392, 208), fill=(20, 20, 20), width=1)
    for fmt, kw in (("PNG", {}), ("JPEG", {"quality": 85}), ("JPEG", {"quality": 78})):
        caret_bytes = _encode_image(caret, fmt, **kw)
        thumb_caret = perceptual_screen_thumbnail(caret_bytes)
        assert thumb_caret is not None
        sim_thumb, mad_thumb = perceptual_frames_similar(thumb_base, thumb_caret)
        assert sim_thumb is True, f"caret {fmt} {kw} rejected at thumbnail: mad={mad_thumb}"
        assert mad_thumb <= 0.5
        sim_full, mad_full = perceptual_screens_similar(base_bytes, caret_bytes)
        assert sim_full is True, f"caret {fmt} {kw} rejected at full check: mad={mad_full}"
        assert mad_full <= 0.5

    # 3. Edge cases & graceful degradation: empty, corrupt, invalid crop, missing Pillow.
    assert perceptual_screen_thumbnail(b"") is None
    assert perceptual_screen_thumbnail(b"not-a-valid-image") is None
    assert perceptual_screen_thumbnail(base_bytes, crop_top_frac=0.6, crop_bottom_frac=0.5) is None
    assert clock_masked_screen_digest(b"") is None
    assert clock_masked_screen_digest(b"not-a-valid-image") is None
    assert clock_masked_screen_digest(base_bytes, crop_top_frac=0.6, crop_bottom_frac=0.5) is None
    assert perceptual_frames_similar(b"", thumb_base) == (False, 255.0)
    assert perceptual_frames_similar(thumb_base[:10], thumb_base) == (False, 255.0)
    assert perceptual_screens_similar(b"", base_bytes) == (False, 255.0)

    monkeypatch.setattr(imaging, "pillow_image_module", lambda: None)
    assert perceptual_screen_thumbnail(base_bytes) is None
    assert clock_masked_screen_digest(base_bytes) is None
    assert perceptual_screens_similar(base_bytes, ticked_png) == (False, 255.0)


def test_perceptual_frames_similar_rejects_real_ui_changes() -> None:
    """Negative controls: realistic 1280x720 localized UI edits (Pillow 14pt
    text, single-char typing and counter increments, checkboxes, cell selection
    borders, toggle switches, buttons, dialogs, tabs, scrolls, and window
    resizes) must NEVER be marked visually unchanged."""
    from PIL import ImageDraw

    from local_operator.imaging import (
        clock_masked_screen_digest,
        perceptual_frames_similar,
        perceptual_screen_thumbnail,
        perceptual_screens_similar,
    )

    font14: Any = _load_default_font(14)
    base = _desktop_scene_image()
    base_bytes = _encode_image(base, "PNG")
    thumb_base = perceptual_screen_thumbnail(base_bytes)
    assert thumb_base is not None

    # 1. Realistic 14pt text edits: '42', 'hello', '=SUM(A1:A10)' must fail BOTH
    #    64x36 perceptual_frames_similar AND full perceptual_screens_similar.
    for sample in ("42", "hello", "=SUM(A1:A10)"):
        edited = base.copy()
        ImageDraw.Draw(edited).text((392, 194), sample, fill=(20, 20, 20), font=font14)
        edited_bytes = _encode_image(edited, "PNG")
        thumb_edited = perceptual_screen_thumbnail(edited_bytes)
        assert thumb_edited is not None
        assert perceptual_frames_similar(thumb_base, thumb_edited)[0] is False, sample
        assert perceptual_screens_similar(base_bytes, edited_bytes)[0] is False, sample
        assert clock_masked_screen_digest(edited_bytes) != clock_masked_screen_digest(base_bytes)

    # 2. Single-character typing ('1') and single-digit counter increments
    #    ('1' -> '2', '2' -> '3', '8' -> '9') must fail perceptual_screens_similar
    #    and produce distinct full-res clock-masked digests.
    digit_bytes: list[bytes] = []
    for n in ("1", "2", "3", "8", "9"):
        im = base.copy()
        ImageDraw.Draw(im).text((402, 194), n, fill=(20, 20, 20), font=font14)
        digit_bytes.append(_encode_image(im, "PNG"))
    assert perceptual_screens_similar(base_bytes, digit_bytes[0])[0] is False
    for prev_b, next_b in (
        (digit_bytes[0], digit_bytes[1]),  # 1 -> 2
        (digit_bytes[1], digit_bytes[2]),  # 2 -> 3
        (digit_bytes[3], digit_bytes[4]),  # 8 -> 9
    ):
        assert perceptual_screens_similar(prev_b, next_b)[0] is False
        assert clock_masked_screen_digest(prev_b) != clock_masked_screen_digest(next_b)

    # 3. 16x16 checkmark-only checkbox and 16x16 filled blue checkbox.
    cb_unchecked = base.copy()
    ImageDraw.Draw(cb_unchecked).rectangle((400, 300, 416, 316), outline=(80, 80, 80), width=1)
    cb_unchecked_bytes = _encode_image(cb_unchecked, "PNG")
    thumb_cb_unchecked = perceptual_screen_thumbnail(cb_unchecked_bytes)
    assert thumb_cb_unchecked is not None

    cb_check = cb_unchecked.copy()
    ImageDraw.Draw(cb_check).line([(403, 308), (407, 313), (414, 303)], fill=(20, 20, 20), width=2)
    cb_check_bytes = _encode_image(cb_check, "PNG")
    thumb_cb_check = perceptual_screen_thumbnail(cb_check_bytes)
    assert thumb_cb_check is not None
    assert perceptual_frames_similar(thumb_cb_unchecked, thumb_cb_check)[0] is False
    assert perceptual_screens_similar(cb_unchecked_bytes, cb_check_bytes)[0] is False

    cb_blue = cb_unchecked.copy()
    ImageDraw.Draw(cb_blue).rectangle((400, 300, 416, 316), fill=(37, 99, 235))
    cb_blue_bytes = _encode_image(cb_blue, "PNG")
    thumb_cb_blue = perceptual_screen_thumbnail(cb_blue_bytes)
    assert thumb_cb_blue is not None
    assert perceptual_frames_similar(thumb_cb_unchecked, thumb_cb_blue)[0] is False
    assert perceptual_screens_similar(cb_unchecked_bytes, cb_blue_bytes)[0] is False

    # 4. 100x26 2-px blue cell selection border.
    cell = base.copy()
    ImageDraw.Draw(cell).rectangle((500, 300, 600, 326), outline=(37, 99, 235), width=2)
    cell_bytes = _encode_image(cell, "PNG")
    thumb_cell = perceptual_screen_thumbnail(cell_bytes)
    assert thumb_cell is not None
    assert perceptual_frames_similar(thumb_base, thumb_cell)[0] is False
    assert perceptual_screens_similar(base_bytes, cell_bytes)[0] is False

    # 5. 40x22 toggle switch (off -> on).
    tog_off = base.copy()
    d_off = ImageDraw.Draw(tog_off)
    d_off.rounded_rectangle((500, 360, 540, 382), radius=11, fill=(200, 205, 212))
    d_off.ellipse((502, 362, 520, 380), fill=(255, 255, 255))
    tog_on = base.copy()
    d_on = ImageDraw.Draw(tog_on)
    d_on.rounded_rectangle((500, 360, 540, 382), radius=11, fill=(37, 99, 235))
    d_on.ellipse((520, 362, 538, 380), fill=(255, 255, 255))
    tog_off_bytes, tog_on_bytes = _encode_image(tog_off, "PNG"), _encode_image(tog_on, "PNG")
    thumb_off = perceptual_screen_thumbnail(tog_off_bytes)
    thumb_on = perceptual_screen_thumbnail(tog_on_bytes)
    assert thumb_off is not None and thumb_on is not None
    assert perceptual_frames_similar(thumb_off, thumb_on)[0] is False
    assert perceptual_screens_similar(tog_off_bytes, tog_on_bytes)[0] is False

    # 6. 80x28 solid blue button.
    btn = base.copy()
    ImageDraw.Draw(btn).rectangle((500, 420, 580, 448), fill=(37, 99, 235))
    btn_bytes = _encode_image(btn, "PNG")
    thumb_btn = perceptual_screen_thumbnail(btn_bytes)
    assert thumb_btn is not None
    assert perceptual_frames_similar(thumb_base, thumb_btn)[0] is False
    assert perceptual_screens_similar(base_bytes, btn_bytes)[0] is False

    # 7. Opening a small modal dialog, switching tabs, and scrolling vertically.
    dialog = base.copy()
    ImageDraw.Draw(dialog).rectangle((500, 260, 760, 400), fill=(48, 56, 72), outline=(15, 20, 30))
    thumb_dialog = perceptual_screen_thumbnail(_encode_image(dialog, "PNG"))
    assert thumb_dialog is not None
    assert perceptual_frames_similar(thumb_base, thumb_dialog)[0] is False

    switched = base.copy()
    ImageDraw.Draw(switched).rectangle((320, 60, 1220, 640), fill=(36, 40, 48))
    thumb_switched = perceptual_screen_thumbnail(_encode_image(switched, "PNG"))
    assert thumb_switched is not None
    assert perceptual_frames_similar(thumb_base, thumb_switched)[0] is False

    scrolled = base.copy()
    body = scrolled.crop((320, 100, 1220, 640))
    scrolled.paste(body, (320, 60))
    ImageDraw.Draw(scrolled).rectangle((320, 600, 1220, 640), fill=(42, 92, 168))
    thumb_scrolled = perceptual_screen_thumbnail(_encode_image(scrolled, "PNG"))
    assert thumb_scrolled is not None
    assert perceptual_frames_similar(thumb_base, thumb_scrolled)[0] is False

    # 8. Dimension mismatch (window resize on uniform solid-color canvas) is NEVER similar.
    flat_small = _encode_image(Image.new("RGB", (640, 360), (240, 240, 240)), "PNG")
    flat_large = _encode_image(Image.new("RGB", (800, 450), (240, 240, 240)), "PNG")
    assert perceptual_screens_similar(flat_small, flat_large) == (False, 255.0)
    assert clock_masked_screen_digest(flat_small) != clock_masked_screen_digest(flat_large)


def test_is_clock_only_screen_diff_positive_and_negative_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict zone-locked full-desktop OS clock diff: elides ONLY identical full-desktop
    frames or <= 120x24 px, <= 900 changed-pixel diffs inside the 3 OS clock zones."""
    from PIL import Image, ImageDraw

    from local_operator.imaging import (
        _CLOCK_ONLY_DIFF_CACHE,
        _CLOCK_ONLY_DIFF_CACHE_MAX_ENTRIES,
        is_clock_only_screen_diff,
    )

    _CLOCK_ONLY_DIFF_CACHE.clear()
    # 1280x720:
    #   top_limit = int(720 * 0.028) = 20 (y=0..19)
    #   bottom_start = 720 - int(720 * 0.035) = 695 (y=695..719)
    #   top-center x = [int(1280 * 0.40), int(1280 * 0.60)] = [512, 768]
    #   right x >= int(1280 * 0.85) = 1088
    base = _desktop_scene_image()
    base_png = _encode_image(base, "PNG")
    base_jpg = _encode_image(base, "JPEG", quality=85)

    # 1. Pixel-identical full-desktop payloads -> True (PNG and JPEG).
    assert is_clock_only_screen_diff(base_png, base_png) is True
    assert is_clock_only_screen_diff(base_jpg, base_jpg) is True

    # 2. All 3 OS clock zones (sparse clock-digit ticks within <=120x24 and <=900 px):
    #    (a) Top-panel center clock (GNOME / XFCE): x=600..647 (48px), y=2..17 (16px) -> 768 px.
    top_center_clock = base.copy()
    ImageDraw.Draw(top_center_clock).rectangle((600, 2, 647, 17), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(top_center_clock, "PNG")) is True

    #    (b) Top-panel right clock (macOS / XFCE): x=1160..1207 (48px), y=2..17 (16px) -> 768 px.
    top_right_clock = base.copy()
    ImageDraw.Draw(top_right_clock).rectangle((1160, 2, 1207, 17), fill=(255, 255, 255))
    top_clock_png = _encode_image(top_right_clock, "PNG")
    assert is_clock_only_screen_diff(base_png, top_clock_png) is True

    #    (c) Bottom-panel right clock (Windows / KDE / LXQt): x=1160..1207, y=698..713 -> 768 px.
    bottom_right_clock = base.copy()
    ImageDraw.Draw(bottom_right_clock).rectangle((1160, 698, 1207, 713), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(bottom_right_clock, "PNG")) is True

    #    (d) 1920x1080 GNOME 27px top bar (top_limit=30) & 36px bottom taskbar (bottom_start=1043).
    hd_base = Image.new("RGB", (1920, 1080), (24, 28, 36))
    hd_base_png = _encode_image(hd_base, "PNG")
    hd_gnome_center = hd_base.copy()
    ImageDraw.Draw(hd_gnome_center).rectangle((920, 5, 969, 22), fill=(240, 240, 240))  # 50x18=900
    assert is_clock_only_screen_diff(hd_base_png, _encode_image(hd_gnome_center, "PNG")) is True
    hd_titlebar_dirty = hd_base.copy()
    # App titlebar dirty '*' below 27px GNOME top bar (y=32..44) -> False even at center x.
    ImageDraw.Draw(hd_titlebar_dirty).rectangle((940, 32, 952, 44), fill=(240, 240, 240))
    assert is_clock_only_screen_diff(hd_base_png, _encode_image(hd_titlebar_dirty, "PNG")) is False

    # 3. Exact dimension, bar-edge, and changed-pixel boundary checks:
    #    120x20 sparse tick (only horizontal stroke rows, 720 changed px <= 900) -> True.
    sparse_120 = base.copy()
    for row in range(0, 20, 3):  # 7 rows * 120 cols = 840 <= 900; y2 = 19 <= 20
        ImageDraw.Draw(sparse_120).line((1100, row, 1219, row), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(sparse_120, "PNG")) is True

    #    Solid filled 100x18 banner inside top-right zone (1800 > 900 changed px) -> False!
    filled_banner = base.copy()
    ImageDraw.Draw(filled_banner).rectangle((1120, 1, 1219, 18), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(filled_banner, "PNG")) is False

    #    Exact changed-pixel boundary: 900 px -> True; 901 px -> False.
    exact_900 = base.copy()
    ImageDraw.Draw(exact_900).rectangle((1120, 2, 1179, 16), fill=(255, 255, 255))  # 60x15=900
    assert is_clock_only_screen_diff(base_png, _encode_image(exact_900, "PNG")) is True
    over_901 = exact_900.copy()
    over_901.putpixel((1180, 2), (255, 255, 255))  # 901 changed RGB pixels
    assert is_clock_only_screen_diff(base_png, _encode_image(over_901, "PNG")) is False

    #    121 px wide -> False (even with few changed pixels).
    too_wide = base.copy()
    too_wide.putpixel((1100, 4), (255, 255, 255))
    too_wide.putpixel((1220, 4), (255, 255, 255))  # bbox width = 121
    assert is_clock_only_screen_diff(base_png, _encode_image(too_wide, "PNG")) is False

    #    Spills 1 px below top 2.8% (y2=21 > 20) -> False.
    spills_below_top = base.copy()
    ImageDraw.Draw(spills_below_top).rectangle((1160, 8, 1200, 20), fill=(255, 255, 255))  # y2=21
    assert is_clock_only_screen_diff(base_png, _encode_image(spills_below_top, "PNG")) is False

    #    Spills 1 px above bottom 3.5% (y1=694 < 695) -> False.
    spills_above_bottom = base.copy()
    ImageDraw.Draw(spills_above_bottom).rectangle((1160, 694, 1200, 706), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(spills_above_bottom, "PNG")) is False

    #    25 px tall (> max_clock_h=24) -> False even when top_frac is widened.
    too_tall = base.copy()
    too_tall.putpixel((1160, 0), (255, 255, 255))
    too_tall.putpixel((1160, 24), (255, 255, 255))  # bbox height = 25
    assert (
        is_clock_only_screen_diff(base_png, _encode_image(too_tall, "PNG"), top_frac=0.06) is False
    )

    # 4. Strict horizontal zone negative controls (small diffs inside top/bottom bars
    #    MUST NEVER match titlebars, dirty '*', browser tabs, or Calc/WPS sheet tabs!):
    #    (a) Top-left window titlebar / dirty '*' save indicator (12x12 at x=20..31, y=4..15).
    dirty_star = base.copy()
    ImageDraw.Draw(dirty_star).rectangle((20, 4, 31, 15), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(dirty_star, "PNG")) is False

    #    (b) Top left-half browser tab indicator (24x14 at x=240..263, y=3..16).
    browser_tab = base.copy()
    ImageDraw.Draw(browser_tab).rectangle((240, 3, 263, 16), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(browser_tab, "PNG")) is False

    #    (c) Top gap between center and right zones (x=820..860, y=3..16).
    top_gap = base.copy()
    ImageDraw.Draw(top_gap).rectangle((820, 3, 860, 16), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(top_gap, "PNG")) is False

    #    (d) Bottom-left Calc/WPS sheet tab (30x14 at x=60..89, y=698..711).
    sheet_tab_left = base.copy()
    ImageDraw.Draw(sheet_tab_left).rectangle((60, 698, 89, 711), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(sheet_tab_left, "PNG")) is False

    #    (e) Bottom-center sheet tab / status bar (30x14 at x=600..629, y=698..711).
    sheet_tab_center = base.copy()
    ImageDraw.Draw(sheet_tab_center).rectangle((600, 698, 629, 711), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(sheet_tab_center, "PNG")) is False

    # 5. Simultaneous top AND bottom bar change -> False (bbox spans whole height).
    both_bars = top_right_clock.copy()
    ImageDraw.Draw(both_bars).rectangle((1160, 698, 1207, 713), fill=(255, 255, 255))
    assert is_clock_only_screen_diff(base_png, _encode_image(both_bars, "PNG")) is False

    # 6. Negative control: 1-pixel workspace diff (even 1 RGB level!) -> False.
    one_px = base.copy()
    px_orig = one_px.getpixel((640, 360))
    assert isinstance(px_orig, tuple)
    one_px.putpixel((640, 360), ((px_orig[0] + 1) % 256, px_orig[1], px_orig[2]))
    assert is_clock_only_screen_diff(base_png, _encode_image(one_px, "PNG")) is False

    # 7. Full-desktop geometry guard: small crops/subregions/thumbnails/square/portrait
    #    MUST fail closed (False), even when pixel-identical or top-right-only!
    for small_size in ((640, 360), (799, 450), (800, 449), (800, 800), (800, 1200)):
        crop_a = Image.new("RGB", small_size, (30, 35, 45))
        crop_b = crop_a.copy()
        crop_b.putpixel((small_size[0] - 10, 4), (255, 255, 255))
        crop_a_png = _encode_image(crop_a, "PNG")
        assert is_clock_only_screen_diff(crop_a_png, crop_a_png) is False
        assert is_clock_only_screen_diff(crop_a_png, _encode_image(crop_b, "PNG")) is False

    #    Minimum valid desktop (800x450) still works.
    min_desk_a = Image.new("RGB", (800, 450), (30, 35, 45))
    min_desk_b = min_desk_a.copy()
    ImageDraw.Draw(min_desk_b).rectangle((700, 1, 740, 10), fill=(255, 255, 255))  # y2=11<=12
    assert (
        is_clock_only_screen_diff(
            _encode_image(min_desk_a, "PNG"), _encode_image(min_desk_b, "PNG")
        )
        is True
    )

    # 8. Fail-closed on mismatched dimensions, empty/corrupt bytes, invalid params, missing Pillow.
    smaller_png = _encode_image(base.resize((640, 360)), "PNG")
    assert is_clock_only_screen_diff(base_png, smaller_png) is False
    assert is_clock_only_screen_diff(b"", base_png) is False
    assert is_clock_only_screen_diff(base_png, b"") is False
    assert is_clock_only_screen_diff(b"corrupt-bytes", b"corrupt-bytes") is False
    assert is_clock_only_screen_diff(base_png, base_png[:40]) is False
    assert (
        is_clock_only_screen_diff(base_png, top_clock_png, top_frac=0.6, bottom_frac=0.5) is False
    )
    assert is_clock_only_screen_diff(base_png, top_clock_png, top_frac=-0.1) is False
    assert is_clock_only_screen_diff(base_png, top_clock_png, top_frac=float("nan")) is False
    assert is_clock_only_screen_diff(base_png, top_clock_png, max_clock_w=-1) is False
    assert is_clock_only_screen_diff(base_png, top_clock_png, max_changed_pixels=-1) is False

    # 9. Bounded LRU cache stores results and enforces maxsize=256.
    assert len(_CLOCK_ONLY_DIFF_CACHE) > 0
    for i in range(_CLOCK_ONLY_DIFF_CACHE_MAX_ENTRIES + 20):
        _CLOCK_ONLY_DIFF_CACHE[(f"k{i}", "b", 120, 24, 0.028, 0.035, 900)] = True
    # Trigger one real cached call to ensure eviction keeps size bounded.
    fresh = base.copy()
    ImageDraw.Draw(fresh).rectangle((1150, 2, 1190, 16), fill=(200, 210, 220))
    assert is_clock_only_screen_diff(base_png, _encode_image(fresh, "PNG")) is True
    assert len(_CLOCK_ONLY_DIFF_CACHE) <= _CLOCK_ONLY_DIFF_CACHE_MAX_ENTRIES

    monkeypatch.setattr(imaging, "pillow_image_module", lambda: None)
    assert is_clock_only_screen_diff(base_png, top_clock_png) is False
