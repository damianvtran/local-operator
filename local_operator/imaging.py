"""Bounding an image so a provider will accept it.

This module exists because of a specific failure mode, and the failure mode is
worth stating before the code: an image block that a provider refuses does not
fail once. It is in the conversation HISTORY, so every subsequent request
carries it again and earns the same 400 — including compaction, which has to
send the history in order to summarise it. The session is then unrecoverable
from the inside: reload replays the same block, ``/compact`` cannot run, and
the user sees the identical error answering every prompt forever. That is the
shape of anthropics/claude-code#19031, #24387, #47391 and #50708, and it is why
bounding happens on the way IN rather than being left to the provider.

The dimension rule is the one that is easy to miss, because it is not a
constant. Anthropic caps a single image at 8000 pixels on its long edge, but a
request carrying **more than 20 images** switches to a much stricter per-image
limit of 2000 pixels, and refuses the whole request with
``At least one of the image dimensions exceed max allowed size for
many-image requests: 2000 pixels``. So an image that was accepted for hours can
start being refused purely because the conversation grew past twenty frames —
no bytes changed, and nothing about that image was ever wrong on its own. A
long agent session with screenshot evidence crosses twenty images routinely.

:data:`IMAGE_MAX_EDGE` is therefore not a token optimisation that happens to be
safe; it is BELOW the strict 2000-pixel limit on purpose, so the many-image
threshold can never be reached no matter how many frames a session accumulates.

Centralised here rather than living next to one caller because "an image is
about to become an ``ImageContent``" is the invariant, and it has more than one
site: the ``read`` tool returning an image block, and the composer attaching a
pasted screenshot. The composer used to forward pasted bytes verbatim at
whatever size the screen produced, which is exactly how a 2206x266 paste wedged
a session permanently — the read tool had been bounded since it was written, so
the hole was only visible from the path that had no bound at all.

Bounding on the way in has one structural limit, and it is the reason
:func:`rebound_oversize_image` exists below. It can only protect blocks created
AFTER it shipped. A transcript is replayed verbatim on every resume, so history
written by an older build stays oversized on disk and goes on being refused by a
build whose composer can no longer produce such a block — observed as a 2206x266
paste that answered every prompt with the many-image refusal long after the
paste path was fixed. The repair therefore runs on the rendered history, where
every request converges, rather than at the two creation sites.

TWO KNOWING EXCEPTIONS to the creation-time bound, so a reader does not conclude
the invariant is total:

- ``compaction/snapcompact.py`` renders its own frames and does not come
  through :func:`bound_image_for_model`. Their geometry is a per-provider
  billing decision rather than a paste: 1568px, 1932px for high-res Claude
  lines, and 2048x2046 under the Google shape. Only the last is over the
  many-image ceiling, and it is reachable on another provider because
  ``session.set_model`` can swap mid-session and a Gemini-shaped archive then
  replays to whatever is current (review round 1, F4).

  The billing trade is genuinely not re-decided here, and that is why the
  render-time repair triggers at :data:`IMAGE_REFUSAL_MAX_EDGE` rather than at
  :data:`IMAGE_MAX_EDGE`: the 1932px frame is under the ceiling, so it is left
  exactly as compaction rendered it, and only the 2048px frame — which a
  provider would actually refuse — is shrunk. Gating on 1568 instead rewrote
  every high-res frame on every render, which is the trade this exception
  exists to leave alone.

  These frames are also the reason the ladder cares what an image is MADE of.
  They are bilevel renderings of a 5x7 pixel font, so a smooth resampler turns
  every one-pixel stroke into a grey ramp: it destroys the legibility the font
  was chosen for AND replaces a 2-value image with a 256-value one that PNG can
  no longer compress, making the "shrunk" frame 21x larger than the source. A
  bilevel source is therefore resampled with NEAREST and shrunk only as far as
  the refusal ceiling demands.
- ``_forward_undecoded`` cannot resize at all, because on that host there is no
  decoder. See its own docstring for what it does enforce.

TWO BOUNDS, and the split is deliberate. :data:`IMAGE_MAX_EDGE` is the
CORRECTNESS ceiling: it is what the many-image refusal argument above is
measured against, and what a repair is judged by. :data:`IMAGE_INGEST_MAX_EDGE`
is what images ENTERING the context are actually resized to, and it is lower
because the argument there is billing rather than refusal — a provider bills an
image by pixel area, so pixels that buy no legibility are pure cost. Ingest is
the only site free to move: a REPAIR must not chase it, because repairing a
block that the provider would have accepted rewrites history that a prompt
cache is holding, turning a saving into a full-prefix rewrite. That is why
:func:`rebound_oversize_image` still triggers at :data:`IMAGE_REFUSAL_MAX_EDGE`
and why lowering the ingest bound leaves every existing 1568px block untouched.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from local_operator.helpers import heif_image_module, pillow_image_module
from local_operator.media import ImageInfo, png_structure_fault, sniff_image
from local_operator.optional import missing_extra_error

_ORIGINAL_PILLOW_IMAGE_MODULE = pillow_image_module

#: Long-edge ceiling in pixels for an image handed to a provider.
#:
#: Two independent reasons land on a number this low, and BOTH have to hold.
#:
#: Correctness: a request carrying more than 20 images is held to a 2000-pixel
#: per-image limit (see the module docstring). Anything above that line turns
#: into a permanently wedged session once the twenty-first frame arrives, so
#: the cap must sit below 2000 with room to spare — not at it.
#:
#: Cost: Anthropic downsizes anything above 1568 server-side and bills the
#: resized token count either way, so pixels past this line are pure upload
#: with zero fidelity reaching the model. omp uses the same number and this
#: repo's snapcompact already renders its frames at 1568. Measured on real
#: files: a 2560x1600 UI screenshot costs 5,461 image tokens untouched and
#: 2,049 at 1568 (2.7x), and a 4032x3024 phone photo — 1.5 MB as JPEG, so it
#: passes any byte cap easily — costs 16,257 tokens untouched against 2,459
#: resized (6.6x).
#:
#: Images ENTERING the context take the tighter :data:`IMAGE_INGEST_MAX_EDGE`
#: instead; this constant stays the correctness ceiling and a repair is still
#: measured against it.
IMAGE_MAX_EDGE = 1568
#: Long-edge ceiling for images ENTERING the context (``read`` tool, pasted
#: screenshots), and the bound the cost argument below is measured on.
#:
#: Tighter than :data:`IMAGE_MAX_EDGE`, which stays the CORRECTNESS ceiling —
#: the many-image refusal line and the snapcompact billing geometry both answer
#: to it and are deliberately not re-decided here. Ingest is the one site free
#: to move: 1024 sits below every provider refusal line (2000px many-image,
#: 5 MB base64 wall) with wide margin.
#:
#: Providers bill an image by pixel AREA (~w*h/750 tokens), so after the 1568
#: server-side downsample there is still a billed region between 1024 and 1568
#: where pixels cost tokens without buying legibility. Measured on a real 4-up
#: document collage from this machine's own traffic: 3,184 visual tokens at
#: 1568 against 1,359 at 1024 (57% cheaper), with a vision model reading the
#: 1024 render recovering appendix titles, a 5-column score matrix, page
#: numbers and 7pt header prose. Below 1024 the margin thins — dense 6-7pt
#: table body text is at the edge at 768 — so 1024 is the floor that keeps
#: document work legible.
#:
#: ONE MEASURED LOSS, so nobody re-derives it: on a 4-up COLLAGE the footer's
#: 24-character hex report id degrades from a 4-row ink span to 1 and stops
#: being transcribable (design round 1, D1). Prose survives a downscale because
#: a reader reconstructs it from context; a long opaque identifier has no
#: context to reconstruct from. It is specific to multi-page collages — a page
#: captured alone measures ~784x1006 and is not resized at all — and the escape
#: hatch is to crop the region and re-read it, which passes through unresized.
#:
#: LINE ART IS EXEMPT and keeps :data:`IMAGE_MAX_EDGE`. The measurement above is
#: photographic content, which has no one-pixel strokes to lose; bilevel
#: renderings of a small pixel font do, and shrinking them to 1024 destroys the
#: legibility the font was chosen for — a snapcompact archive frame is exactly
#: such a rendering, and at 1024 it renders "compacted" as "conpacted" (PR #603
#: review round 1, F1; QA round 1). The exemption uses the same
#: ``_is_line_art`` predicate the repair path does.
IMAGE_INGEST_MAX_EDGE = 1024
#: Long-edge ceiling for SCREEN-DRIVING frames: desktop and browser screenshots
#: the model will emit CLICK COORDINATES against. A third bound rather than a
#: reuse of either neighbour, because it answers a question neither of them
#: does — not "can the model read this?" but "can it hit a 24x24 button?".
#:
#: Measured on real 1920x1080 OSWorld frames. At 1280 the 10-11px UI text of a
#: browser tab strip and URL bar stays clearly legible, and one model pixel is
#: 1.5 native pixels, so a coordinate the model emits lands within a pointer
#: width of what it aimed at. Token cost is ~44% of native (1,228 against
#: 2,764 at w*h/750). Anthropic's computer-use guidance names 1280x720 as the
#: accuracy baseline and prescribes it directly when accuracy is poor.
#:
#: The two neighbours were measured and rejected FOR THIS USE, so nobody
#: re-runs the comparison: :data:`IMAGE_INGEST_MAX_EDGE` (1024) saves a further
#: 36% of tokens but sits at the legibility floor this module records for 6-7pt
#: body text AND halves click precision to 1.875 native px per model px; 1568
#: costs 50% more tokens than 1280 for no measured legibility gain on UI
#: chrome, whose strokes are already anti-aliased at both sizes.
#:
#: Format is left to the ladder (PNG while it fits :data:`IMAGE_MAX_BYTES`,
#: else JPEG): forcing JPEG would spend quality on the light frames that PNG
#: already carries under the cap.
IMAGE_SCREEN_MAX_EDGE = 1280
#: The provider ceiling a REPAIR is measured against, which is deliberately not
#: :data:`IMAGE_MAX_EDGE`. Anything this module CREATES is bounded to 1568 for
#: the cost reasons above; but a block that already exists is only worth
#: rewriting when it would actually be refused, and the refusal line is the
#: many-image limit of 2000 (see the module docstring).
#:
#: Conflating the two silently re-decided a billing trade that is not this
#: module's to make: snapcompact renders Anthropic high-res archive frames at
#: 1932px — under 2000, never refused — and repairing at 1568 rewrote every one
#: of them on every render (review round 1, F1). The ingest bound and the repair
#: bound answer different questions and only coincide by accident.
IMAGE_REFUSAL_MAX_EDGE = 2000
#: What a repaired line-art block is actually resized TO, deliberately a little
#: under :data:`IMAGE_REFUSAL_MAX_EDGE` rather than exactly at it.
#:
#: The provider's wording is "exceed max allowed size ... 2000 pixels", so 2000
#: itself reads as legal and landing on it would probably work. Probably is the
#: wrong standard for the one number whose failure mode is a permanently wedged
#: session, and this module already holds that position for the ingest cap —
#: "the cap must sit below 2000 with room to spare — not at it". A repair that
#: lands exactly on a boundary inferred from an error message would be trusting
#: a strict inequality nobody has tested, on the code path that exists because
#: the provider changed its mind about what it accepts.
#:
#: 1960 keeps a 2% margin, which costs a pixel font nothing measurable (the
#: Google-shape frame goes to 0.957 scale instead of 0.977) and leaves room for
#: a provider that reads its own limit as inclusive.
IMAGE_REPAIR_TARGET_EDGE = 1960
#: Refuse to DECODE above this pixel count (~200 MB of RGBA at 4 bytes/pixel).
#: Checked against the header dimensions BEFORE the decode allocates, because a
#: decompression bomb is small on disk by construction: a byte cap cannot see
#: it coming. Measured: a flat 7000x7000 PNG is 0.15 MB on disk and takes 577
#: ms to decode, resize and re-encode. 50M pixels is ~7000x7000, comfortably
#: above any camera or display this reads from and comfortably below Pillow's
#: own 89M bomb threshold, so the refusal is ours and is an error rather than a
#: warning.
IMAGE_MAX_PIXELS = 50_000_000
#: Encoded-byte threshold for the image block, before base64 inflates it by
#: 4/3. Two jobs. It decides when a small in-bounds image is forwarded VERBATIM
#: (cheapest and lossless — no re-encode can improve an image the model will
#: see at its original size), and it decides when the resized PNG is too fat to
#: keep, which is the only reason lossy JPEG is ever reached.
#:
#: A TRIGGER, not a guarantee: the ladder stops after JPEG rather than chasing
#: quality down, so pathological input still lands above it (uniform noise at
#: 1568x1176 measured 1.19 MiB of quality-85 JPEG). The guarantee is the wall
#: this is set against — providers reject images over 5 MB of base64, and the
#: long-edge cap means even that pathological case encodes to 1.59 MiB, 32% of
#: the wall. 1 MiB was picked to leave 3.7x headroom on the ordinary path, and
#: the fat cases are real: a photographic 1568x1176 frame re-encodes to a
#: 3.3 MiB PNG (4.46 MiB base64, inside 5 MB by only 12%) and to a 804 KiB JPEG.
IMAGE_MAX_BYTES = 1024 * 1024
#: JPEG quality used for that fallback. 85 is the standard visually-lossless
#: point; on the sampled files it turned 1.9 MB of re-encoded PNG into 271 KB.
IMAGE_JPEG_QUALITY = 85
#: Raw decoded-byte floor above which an opaque, non-animated PNG on the wire
#: (MCP tool screenshots and ``read`` tool image reads) is eligible for
#: same-dimension JPEG re-encoding via :func:`maybe_compress_opaque_png_to_jpeg`.
#: Assets smaller than 64 KiB (icons, tiny crops, compact flat captures) stay
#: verbatim to avoid unnecessary decode/encode work and lossy re-encoding of
#: already-compact payloads; 64 KiB captures mid-size 100-250 KiB screenshots
#: that previously passed through uncompressed and triggered wire-byte flushes.
PNG_WIRE_COMPRESS_MIN_BYTES = 64 * 1024
#: JPEG quality for same-dimension wire compression of opaque PNG screenshots.
#: Quality 78 with ``optimize=True`` cuts wire payload bytes by ~25-30% vs 88
#: while keeping native-resolution UI text crisp for visual grounding and click
#: coordinates, letting 90-140 frames fit cleanly under wire-byte ceilings.
PNG_WIRE_JPEG_QUALITY = 78
#: The base64 wall a REPAIR is measured against, the byte counterpart to
#: :data:`IMAGE_REFUSAL_MAX_EDGE`. Providers reject an image block over 5 MB of
#: base64, and dimensions alone cannot see that coming: a 1900x1900 noise PNG is
#: comfortably under every pixel ceiling and still encodes to 14.5 MB of base64
#: (review round 2, F9). Set below the wall so a block that would be refused is
#: repaired before it is sent, not after.
IMAGE_REFUSAL_MAX_B64_BYTES = 4 * 1024 * 1024

#: Long-edge rungs a CONTEXT downscale walks, tightest last. See
#: :func:`downscale_context_frame` and
#: :func:`~local_operator.compaction.pruning.fit_frames_to_wire_budget` for why
#: a context downscale exists at all and why it prefers fewer pixels per frame
#: before it gives frames up entirely.
#:
#: The first rung is :data:`IMAGE_INGEST_MAX_EDGE`, the bound this product
#: already treats as "legible enough to enter the context": it is what the
#: composer and the ``read`` tool bound a NEW screenshot to, and its measured
#: legibility floor (see that constant) is the right target for a frame whose
#: role is now reference rather than target. The tighter rungs exist for the
#: case the first cannot fix — a session so large that even 1024px context
#: frames do not fit — and they matter because the alternative there is DROPPING
#: the oldest frames: a frame present at 512px still answers "what was on
#: screen", where a frame replaced by a notice answers nothing. 512 is the
#: floor: below it a frame stops carrying readable UI text, and its bytes are
#: small enough that the shed would have to go after whole frames anyway.
IMAGE_CONTEXT_EDGES: tuple[int, ...] = (IMAGE_INGEST_MAX_EDGE, 768, 512)

#: Long-edge rungs a wire refit walks, tightest last. See
#: :func:`refit_image_to_budget` for why a refit exists at all and why it
#: prefers a JPEG re-encode at full resolution before it gives up pixels.
#:
#: The first rung is ``None``, meaning "the image's OWN long edge" — keep every
#: pixel and change only the codec — because that is where the win is.
#: Measured on this machine's own screenshots, a quality-85 JPEG at unchanged
#: dimensions is 4-11x smaller than the ingest PNG (331 KB -> 119 KB of base64
#: for a 2784x1070 UI capture, 1,234 KB -> 200 KB for a 1672x941 render), so an
#: ordinary paste clears the budget with every pixel intact.
#:
#: ``None`` is deliberately NOT passed through to ``bound_image_for_model`` as
#: its own ``max_edge=None`` default, which would mean
#: :data:`IMAGE_INGEST_MAX_EDGE` and quietly downscale a 1568px block on a rung
#: whose whole promise is that it does not resize. The caller resolves it to
#: the real long edge instead.
#:
#: The descending rungs are the fallback for the case a re-encode alone cannot
#: fix: several large images in ONE message. Two composer-bounded screenshots
#: already serialize to 1.1 MB, so the frame is over budget before any single
#: image is unreasonable, and the budget has to be met by the whole set.
IMAGE_WIRE_REFIT_EDGES: tuple[int | None, ...] = (None, 1024, 768, 512, 384)


class ImageUnreadable(ValueError):
    """The block is not an image this module can decode, whatever its size.

    Distinct from :func:`refit_image_to_budget` returning ``None``, which means
    "a real image that will not fit". The remedies differ — one says drop the
    attachment, the other says the file is broken — and a caller that collapsed
    them told the user to shrink bytes that were never an image.
    """


def refit_image_to_budget(
    data_b64: str, mime_type: str, budget_bytes: int
) -> tuple[str, str] | None:
    """Re-encode one image block to fit ``budget_bytes`` of base64, or ``None``.

    WHY THIS EXISTS. The control socket reads one JSON line per frame with a
    1 MiB limit (``server._MAX_LINE_BYTES``), and a prompt carries its images
    base64-encoded INSIDE that line — so the frame, not the file, is what has
    to fit, and base64 inflates the payload by 4/3 on top of the rest of the
    op. An over-budget frame is not merely large: the owner's ``readline``
    raises and the client's write is answered by a dead socket, which is the
    session death the operator saw as "pasting an image exits lop".

    WHY IT REFITS RATHER THAN REFUSES. A hard refusal on a normal-sized
    screenshot would be a bad product: pasting screenshots is a routine
    gesture here, and the sizes that overflow are routine too. Measured on
    this machine, ONE 1672x941 render is 1.23 MB of base64 after the
    composer's own ingest bound, and two ordinary screenshots together are
    1.1 MB — both over budget through no fault of the user. Refusing those
    would break the feature to protect the transport. So the ladder in
    :data:`IMAGE_WIRE_REFIT_EDGES` is walked instead, and only an image that
    will not fit even at its tightest rung is refused, with the caller saying
    so in words.

    WHY THE CODEC IS SPENT BEFORE THE PIXELS. Fidelity here means "can the
    model read the text in this screenshot", and pixels carry that while the
    codec mostly does not: quality-85 is the standard visually-lossless point,
    and dropping the long edge to 768 is what actually costs small text. So the
    first rung re-encodes at UNCHANGED dimensions, and measured on this
    machine's files that alone was enough for every single-image case. This
    mirrors :func:`bound_image_for_model`'s own ladder, which reaches for JPEG
    before anything else once a PNG blows :data:`IMAGE_MAX_BYTES`.

    The re-encode is then applied at EVERY rung, not only the first. Doing it
    only once was measurably wrong: the descending rungs handed back PNGs of
    continuous-tone content, which PNG cannot compress, so a 1400x1400 frame
    against a 240 KB budget ran out of rungs and was REFUSED while the real
    remedy had never been tried below full size. With the re-encode on each
    rung the same image fits at 512x512.

    LINE ART IS EXEMPT FROM THE JPEG RUNG, for the reason the rest of this
    module already documents: JPEG's ringing lands on exactly the one-pixel
    strokes a bilevel rendering exists to preserve. Such an image takes the
    PNG downscale rungs instead, where NEAREST keeps its strokes crisp.

    Returns ``(data_b64, mime_type)`` — the input unchanged when it already
    fits, so the common path costs one length check — or ``None`` when no rung
    fits and the caller must refuse the image by name. Raises
    :class:`ImageUnreadable` when the block is not a decodable image at all,
    which is a different message to the user than "too large".
    """
    if len(data_b64) <= budget_bytes:
        return data_b64, mime_type
    try:
        raw = base64.b64decode(data_b64, validate=True)
    except Exception as exc:  # noqa: BLE001 — a malformed block is refused, never resized
        raise ImageUnreadable("its data is not valid base64") from exc
    info = sniff_image(raw)
    if info is None:
        # Unrecognised header: there is no decoder to refit with, and shipping
        # it unchanged would put the oversized frame back on the wire.
        #
        # RAISED RATHER THAN RETURNED AS None, because the two outcomes need
        # different words. ``None`` means "this is an image and it is genuinely
        # too big", which tells the user to drop the attachment; bytes that are
        # not a readable image at all are a different problem, and telling
        # someone their 1.8 MB of corrupt data is "too large to send" sends them
        # off shrinking something that would never have worked at any size.
        raise ImageUnreadable("it is not a readable image")
    line_art = _is_line_art_bytes(raw, info)
    # The source's own long edge, which is what the ``None`` rung resolves to.
    # Unknown dimensions (a HEIF whose ispe box the sniffer does not walk) fall
    # back to the correctness ceiling rather than to the ingest bound: this rung
    # promises not to resize, and guessing small would break that promise on the
    # one format that cannot answer the question.
    source_edge = max(info.width or 0, info.height or 0) or IMAGE_MAX_EDGE
    for edge in IMAGE_WIRE_REFIT_EDGES:
        try:
            payload, wire_mime, _summary = bound_image_for_model(
                raw, info, max_edge=source_edge if edge is None else edge
            )
        except ValueError:
            # Undecodable or a decompression bomb. No later rung can help —
            # they all run the same decode — so stop rather than retry four
            # more times on bytes that already failed.
            return None
        if not line_art:
            # ON EVERY RUNG, not just the first, and it is deliberately not left
            # to ``bound_image_for_model``: that ladder only reaches JPEG when
            # the PNG blows IMAGE_MAX_BYTES (1 MiB of BYTES), while the
            # constraint here is the base64 budget for the whole frame — which a
            # 700 KB PNG breaks while sitting comfortably under that cap.
            #
            # Applying it only to the no-resize rung was measurably wrong: a
            # 1400x1400 continuous-tone frame against a 240 KB budget was
            # REFUSED, because each downscale rung handed back a PNG of content
            # PNG cannot compress, and no rung ever got small enough. With the
            # re-encode on every rung the same image fits. Downscaling into a
            # codec unsuited to the content is how a ladder runs out of rungs
            # while the real remedy was never tried.
            payload, wire_mime = _jpeg_or_original(payload, wire_mime)
        encoded = base64.b64encode(payload).decode("ascii")
        if len(encoded) <= budget_bytes:
            return encoded, wire_mime
    return None


def _jpeg_or_original(payload: bytes, wire_mime: str) -> tuple[bytes, str]:
    """Re-encode ``payload`` as quality-85 JPEG when that is actually smaller.

    MEASURED, NOT ASSUMED, which is the same rule the JPEG rung of
    :func:`bound_image_for_model` follows: PNG beats JPEG on flat synthetic
    images, and handing back a LARGER payload would make the refit worse on
    both axes at once. A host with no Pillow keeps its bytes unchanged and
    lets the caller's next rung (or its refusal) decide.
    """
    module = pillow_image_module()
    if module is None:
        return payload, wire_mime
    try:
        with module.open(io.BytesIO(payload)) as image:
            image.load()
            if image.mode in ("RGBA", "LA"):
                # JPEG has no alpha. Composite onto white rather than dropping
                # the channel, so a transparent-background diagram stays
                # legible instead of rendering onto black — the same choice
                # ``bound_image_for_model`` makes at its own JPEG rung.
                flat_mode = "RGB" if image.mode == "RGBA" else "L"
                fill = (255, 255, 255) if flat_mode == "RGB" else 255
                flat = module.new(flat_mode, image.size, fill)
                flat.paste(image, mask=image.getchannel("A"))
                image = flat
            elif image.mode not in ("L", "RGB"):
                image = image.convert("RGB")
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=IMAGE_JPEG_QUALITY)
    except Exception:  # noqa: BLE001 — a failed re-encode falls back to the input
        return payload, wire_mime
    jpeg = buffer.getvalue()
    if len(jpeg) < len(payload):
        return jpeg, "image/jpeg"
    return payload, wire_mime


def _forward_undecoded(data: bytes, info: ImageInfo) -> tuple[bytes, str, str]:
    """Ship image bytes VERBATIM on a host with no usable Pillow.

    Pillow reaches a default install as a pillow-heif dependency rather than a
    direct one, and pillow-heif is the most platform-fragile wheel this project
    pulls. When it is missing or broken there is no decoder, so there is also
    no resize and no validation beyond the header — the two things
    :func:`bound_image_for_model` normally provides. Refusing every image on
    such a host would be the worse trade: a screenshot the model can look at
    beats a paragraph explaining why it cannot, and the format is one the
    provider clients already serialize.

    What remains enforceable from the header alone is the BYTE cap, so that is
    the line. Above it the answer is an error, because forwarding an unbounded
    blob is how a session ends up wedged behind a provider that refuses it.

    The DIMENSION cap cannot be enforced here — enforcing it means resizing,
    and resizing is exactly what is unavailable — so an oversized image on such
    a host is named in the returned SUMMARY and forwarded anyway. That is a
    deliberate residual, and the summary is the only warning of it, so a caller
    that discards the summary also discards the warning: ``read`` puts it in the
    caption the model sees, while the composer currently drops it (review round
    1, F2). The session-level degrade
    (``providers.failover.is_image_rejection``) is the net underneath both.
    """
    if not info.sendable:
        # Not a degrade: no provider accepts HEIC, so forwarding it verbatim
        # would GUARANTEE the refusal rather than risk it. Transcoding is the
        # only way to send one, and transcoding is what is unavailable.
        raise ValueError(missing_extra_error("images", "HEIC/HEIF decoding"))
    if len(data) > IMAGE_MAX_BYTES:
        raise ValueError(
            f"it is {len(data)} bytes, over the {IMAGE_MAX_BYTES}-byte cap for an "
            f"unresized image, and {missing_extra_error('images', 'resizing it')}"
        )
    summary = f"{info.mime_type}, {info.dimensions or 'dimensions unknown'}, {len(data)} bytes"
    if info.width and info.height and max(info.width, info.height) > IMAGE_MAX_EDGE:
        # Worth saying rather than swallowing: this is the case the resize
        # exists for, and the model is about to be billed several times the
        # tokens for it. Naming it is also the only hint anyone gets that the
        # host is missing the extra.
        summary += ", too large to send efficiently and no decoder to resize it"
    else:
        summary += ", forwarded without resizing"
    return data, info.mime_type, summary


#: EXIF tag number for ``Orientation``. Spelled as the integer rather than
#: imported from ``PIL.ExifTags`` so that reading it costs no Pillow import on
#: a path that may never decode anything.
_EXIF_ORIENTATION_TAG = 274


def _needs_exif_rotation(image: Any) -> bool:
    """Does this image carry an ``Orientation`` tag that actually turns it?

    Asked BEFORE transposing, because ``ImageOps.exif_transpose`` returns a
    ``copy()`` when there is nothing to do — so "is this a different object?"
    cannot answer it, and using that as the test silently destroyed the verbatim
    rung (every tagless image re-encoded for nothing).

    ``1`` means "already upright" and is treated as no rotation, so a camera
    that writes the tag explicitly still gets the cheap path.

    Best-effort: a corrupt EXIF block raises from deep inside Pillow, and the
    honest answer to "is this rotated?" when the metadata is unreadable is no.
    """
    try:
        return image.getexif().get(_EXIF_ORIENTATION_TAG, 1) not in (1, None)
    except Exception:  # noqa: BLE001 — unreadable metadata is not a reason to fail an image
        return False


def _exif_transposed(image: Any) -> Any:
    """``image`` rotated per its EXIF ``Orientation`` tag.

    ``ImageOps`` is imported here rather than at module scope for the reason
    given in :func:`~local_operator.helpers.pillow_image_module`: nothing in
    this package may pay Pillow's import on a path that never decodes an image.

    Best-effort by design. A corrupt or unreadable EXIF block raises from deep
    inside Pillow, and an unrotated image is a far better outcome than a failed
    attachment — orientation is a refinement, not the payload.
    """
    try:
        from PIL import ImageOps

        return ImageOps.exif_transpose(image) or image
    except Exception:  # noqa: BLE001 — see the docstring; never fail an image for this
        return image


#: Fraction of horizontally adjacent pixel pairs that may differ before a
#: two-valued image is judged DITHERED rather than line art. Line art is made of
#: solid runs — a pixel font measures 0.010 and flat rules 0.000 — while a
#: halftone encodes tone as alternating pixels and measures ~0.491, so the two
#: populations are separated by roughly 50x and the exact threshold is not
#: delicate. 0.15 sits in the empty middle.
_LINE_ART_MAX_TRANSITION_DENSITY = 0.15

#: Rows per strip when measuring that density. The measurement reads EVERY
#: pixel — see :func:`_is_line_art` for why sampling was abandoned — so this
#: exists only to bound peak memory, not to bound the work. A band allocates
#: four buffers of roughly ``width * band`` bytes (the strip crop, its two
#: shifted copies and their difference), which at 512 rows is 14.3 MB on a
#: 7000px-wide image against 196 MB for the same walk done whole. Smaller bands
#: cut that further but add per-crop overhead without changing the result.
_LINE_ART_BAND_ROWS = 512

#: Maximum distinct colors for :func:`_is_low_color_line_art`. Real desktop,
#: browser, and photographic captures carry hundreds to tens of thousands of
#: colors so Pillow's C ``getcolors(maxcolors=16)`` bails out in <1 ms, while
#: RGB-expanded snapcompact frames and crisp diagrams/schematics stay <= 16
#: colors and avoid lossy JPEG DCT ringing on 1px strokes.
_LOW_COLOR_LINE_ART_MAX_COLORS = 16

#: Minimum per-channel intensity span required for a low-color image to be
#: classified as high-contrast line art rather than low-contrast flat fill.
_LOW_COLOR_LINE_ART_MIN_CONTRAST = 64


def _horizontal_transition_density(gray: Any) -> float | None:
    """Fraction of horizontally adjacent pixel pairs that differ in ``gray``.

    Runs banded in C via ``PIL.ImageChops.difference`` so peak RAM stays
    bounded and Pillow stays off the module-level import graph.
    """
    from PIL import ImageChops

    width, height = gray.size
    if width < 2 or height < 1:
        return None
    transitions = 0
    compared = (width - 1) * height
    for top in range(0, height, _LINE_ART_BAND_ROWS):
        bottom = min(top + _LINE_ART_BAND_ROWS, height)
        strip = gray.crop((0, top, width, bottom))
        rows = bottom - top
        delta = ImageChops.difference(
            strip.crop((0, 0, width - 1, rows)),
            strip.crop((1, 0, width, rows)),
        )
        # histogram()[0] is the count of identical pairs; everything above
        # it is a transition, whatever the magnitude of the change.
        transitions += sum(delta.histogram()[1:])
    return transitions / compared


def _is_line_art(image: Any) -> bool:
    """Is this image hard-edged black-and-white line art?

    Decides which resampler a downscale may use, so it has to answer a narrower
    question than "is it two-valued". Two distinct values covers BOTH the pixel
    font this protects and a dithered halftone, and the correct filter is
    opposite for the two: NEAREST keeps a glyph's one-pixel strokes crisp, but
    on a halftone — where tone is encoded as the RATIO of alternating black and
    white pixels — dropping every other pixel destroys the tone it was encoding.
    Measured on a dithered gradient, NEAREST scores a mean tone error of 84.5
    against 11.4 for LANCZOS (review round 3, F11).

    So two tests, in cost order. The histogram is bounded by ``maxcolors`` and
    bails immediately on anything photographic — which is the gate that keeps
    this cheap, because only an image already known to be two-valued reaches the
    second test.

    The density is then measured over EVERY pixel, not over sampled rows. An
    earlier version read 64 rows at a stride, and every stride is alignable:
    content whose own vertical period shares a factor with the stride is read at
    the same phase every time. A round ``height // rows`` stride misreads an
    image that is solid on exactly the rows it lands on, and switching to a
    prime stride only moves the collision — at a stride of 31 any height that is
    a multiple of 31 collapses the walk onto ``height / 31`` distinct rows (a
    930px image samples 30 rows, a 155px image just 5). Since the two
    populations are separated by ~50x, the failure is not a near miss: a
    misread halftone is downscaled with NEAREST, which destroys the tone it
    encodes.

    Reading everything removes the premise instead of retuning it, and reads
    MORE pixels in LESS time. The comparison is vectorised in Pillow — the image
    against itself shifted one column, differenced, then histogrammed — so it
    replaces a Python-level per-pixel loop with a C-level pass. Measured against
    the sampled version it supersedes, on the same fixtures: 1200x2048 costs
    5.3 ms against 15.4 ms, and at the 50M-pixel decode ceiling ~88 ms against
    ~264 ms. Roughly 2.9x faster while being exact, because the sample's cost
    was never in the number of pixels it read but in reading them one Python
    object at a time.

    Cost is bounded twice over regardless: the histogram gate above means
    photographic content never reaches this walk, and the repair it gates is
    memoized, so a given image pays once. It runs banded so peak memory stays
    bounded on a large image.

    Asked of the PIXELS rather than the mode: snapcompact renders ``L``, a
    scanner produces ``1``, and an ordinary grayscale photograph is also ``L``.
    Multi-channel images are excluded outright — two distinct RGB tuples is a
    two-colour graphic, not a glyph rendering, and NEAREST on it would be a
    guess.
    """
    if image.mode not in ("1", "L"):
        return False
    try:
        if image.getcolors(maxcolors=2) is None:
            return False
        gray = image if image.mode == "L" else image.convert("L")
        try:
            density = _horizontal_transition_density(gray)
            return density is not None and density <= _LINE_ART_MAX_TRANSITION_DENSITY
        finally:
            if gray is not image:
                gray.close()
    except Exception:  # noqa: BLE001 — a heuristic must never fail an image
        return False


def _is_low_color_line_art(image: Any) -> bool:
    """Whether a ``1``, ``L``, or ``RGB`` image is low-color, high-contrast line art.

    Unlike :func:`_is_line_art` (which excludes ``RGB`` because it gates
    NEAREST-vs-LANCZOS downscaling), this guards same-dimension lossy JPEG
    re-encoding in :func:`maybe_compress_opaque_png_to_jpeg`. RGB-expanded
    pixel-font frames (e.g. snapcompact archives) and crisp <=16-color text or
    schematic diagrams suffer visible JPEG DCT ringing on 1px strokes, so they
    stay lossless PNG even when an uncompressed PNG would shrink >=2x as JPEG.
    Normal desktop/browser screenshots and photos have >16 distinct colors and
    exit in <1 ms at the C ``getcolors`` gate.
    """
    if image.mode not in ("1", "L", "RGB"):
        return False
    try:
        colors = image.getcolors(maxcolors=_LOW_COLOR_LINE_ART_MAX_COLORS)
        if colors is None or len(colors) < 2:
            return False
        if image.mode == "1":
            # Pillow mode "1" reports pixel values as 0/1 rather than 0/255;
            # two distinct bilevel values are full black-vs-white contrast.
            contrast = 255
        elif image.mode == "L":
            values = [int(value) for _count, value in colors]
            contrast = max(values) - min(values)
        else:
            contrast = max(
                max(int(pixel[ch]) for _count, pixel in colors)
                - min(int(pixel[ch]) for _count, pixel in colors)
                for ch in range(3)
            )
        if contrast < _LOW_COLOR_LINE_ART_MIN_CONTRAST:
            return False
        gray = image if image.mode == "L" else image.convert("L")
        try:
            density = _horizontal_transition_density(gray)
            return density is not None and density <= _LINE_ART_MAX_TRANSITION_DENSITY
        finally:
            if gray is not image:
                gray.close()
    except Exception:  # noqa: BLE001 — a heuristic must never fail an image
        return False


def _resolve_pillow_image_module() -> Any | None:
    """Load Pillow lazily while honoring monkeypatches on imaging or helpers."""
    try:
        import local_operator.helpers as helpers_module

        if pillow_image_module is not _ORIGINAL_PILLOW_IMAGE_MODULE:
            return pillow_image_module()
        return helpers_module.pillow_image_module()
    except Exception:  # noqa: BLE001 — optional imaging extra degrades cleanly
        return None


def maybe_compress_opaque_png_to_jpeg(
    decoded: bytes,
    *,
    max_pixels: int = IMAGE_MAX_PIXELS,
    min_bytes: int = PNG_WIRE_COMPRESS_MIN_BYTES,
    quality: int = PNG_WIRE_JPEG_QUALITY,
) -> bytes | None:
    """Re-encode an opaque non-animated PNG to same-dimension JPEG for wire savings.

    Returns JPEG bytes ONLY when ``len(decoded) >= min_bytes``, re-encoding
    succeeds at the exact original ``(width, height)`` pixel geometry, and the
    result cuts raw payload size by at least 2x (``len(jpeg) * 2 <= len(decoded)``).

    Returns ``None`` (caller forwards the PNG verbatim) in every guarded case:
    below ``min_bytes``, missing/failing Pillow, decode error, ``max_pixels``
    bomb guard, non-PNG format, animated PNG, transparency (any alpha pixel <
    255 or a PNG ``tRNS`` chunk), bilevel/palette/high-bit-depth modes (only
    8-bit ``RGB``/``L``/``RGBA``/``LA`` qualify), non-identity EXIF orientation
    (tag 274 absent/1 only), low-color high-contrast line art (including
    RGB-expanded glyphs/diagrams via :func:`_is_low_color_line_art`), or
    insufficient byte reduction.
    """
    if len(decoded) < min_bytes:
        return None
    image_module = _resolve_pillow_image_module()
    if image_module is None:
        return None

    try:
        with image_module.open(io.BytesIO(decoded)) as img:
            if img.format != "PNG":
                return None
            width, height = img.size
            if width <= 0 or height <= 0 or width * height > max_pixels:
                return None
            if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
                return None
            mode = img.mode
            if mode not in {"RGB", "L", "RGBA", "LA"}:
                return None
            # PNG tRNS chunks can designate a transparent key color even on RGB/L.
            if "transparency" in img.info:
                return None
            getexif = getattr(img, "getexif", None)
            exif = getexif() if callable(getexif) else None
            if isinstance(exif, Mapping) and exif.get(_EXIF_ORIENTATION_TAG, 1) not in (1, None):
                return None

            img.load()

            encode_img: Any = img
            converted: Any = None
            try:
                if mode in {"RGBA", "LA"}:
                    if img.getchannel("A").getextrema() != (255, 255):
                        return None
                    converted = img.convert("RGB" if mode == "RGBA" else "L")
                    encode_img = converted

                # Keep low-color, high-contrast line art (including RGB-expanded
                # glyphs/snapcompact frames and schematics) lossless PNG so JPEG
                # DCT ringing cannot degrade sharp 1px strokes.
                if _is_low_color_line_art(encode_img):
                    return None

                # Critical invariant: NEVER resize or crop — click/tap coordinates
                # calibrated against the screenshot require strictly identical
                # pixel geometry.
                if encode_img.size != (width, height):
                    return None

                buf = io.BytesIO()
                encode_img.save(buf, format="JPEG", quality=quality, optimize=True)
                jpeg_bytes = buf.getvalue()
            finally:
                if converted is not None:
                    converted.close()
    except Exception:  # noqa: BLE001 — any Pillow/codec failure falls back to verbatim PNG
        return None

    if not jpeg_bytes or len(jpeg_bytes) * 2 > len(decoded):
        return None
    return jpeg_bytes


def _is_line_art_bytes(data: bytes, info: ImageInfo) -> bool:
    """:func:`_is_line_art` for bytes that have not been decoded yet.

    Separate from the decoded check because the repair path has to make the
    decision BEFORE it calls into the ladder, and must not fail an image just
    because it could not answer the question — an unreadable histogram simply
    means "treat it as photographic", which is the conservative default.
    """
    module = pillow_image_module() if info.sendable else heif_image_module()
    if module is None:
        return False
    try:
        with module.open(io.BytesIO(data)) as image:
            image.load()
            return _is_line_art(image)
    except Exception:  # noqa: BLE001 — the ladder reports decode failures, not this
        return False


def _guard_pixel_budget(width: int, height: int) -> None:
    """Refuse an image whose pixel count would dominate the process.

    A decompression bomb is small on disk by construction, so a byte cap cannot
    see it coming and only the dimensions can.
    """
    if width * height > IMAGE_MAX_PIXELS:
        raise ValueError(
            f"it is {width}x{height} ({width * height:,} pixels) and the decode limit is "
            f"{IMAGE_MAX_PIXELS:,} pixels"
        )


def bound_image_for_model(
    data: bytes, info: ImageInfo, *, max_edge: int | None = None
) -> tuple[bytes, str, str]:
    """Decode, bound and re-encode image bytes for a provider.

    Returns ``(payload, wire_mime, summary)``; raises ``ValueError`` with a
    human-readable message when the bytes will not decode. The raise is
    load-bearing: a corrupt or truncated image forwarded as an image block
    earns a ``Could not process image`` 400, and the block is in the history by
    then. The session layer recovers from that, but a backstop is not a licence
    — the bad block is still a wasted round trip and a degraded session, and
    decoding here is where it is cheap to avoid. So the decode is never
    skipped, not even on the verbatim path.

    CPU-bound and unbounded in duration by the caller's standards: a 20 MP
    screenshot measures ~315 ms and the 50 MP ceiling ~577 ms on an M3 Max. Any
    caller on an event loop must run this in a thread.

    The ladder, cheapest first:

    1. Verbatim, when the image is already inside both bounds and in a format
       the clients serialize. No re-encode can improve an image the model sees
       at its original size, and PNG round-tripping routinely makes files
       BIGGER (a 2560x1600 UI screenshot measured 550 KB on disk against 335 KB
       re-encoded only because the resize came with it).
    2. Resize and re-encode as PNG. Lossless, which is what a screenshot of
       small text needs. The bound is :data:`IMAGE_INGEST_MAX_EDGE`, except for
       LINE ART, which keeps :data:`IMAGE_MAX_EDGE` because one-pixel strokes
       do not survive the tighter bound (see that constant); an explicit
       ``max_edge`` overrides both.
    3. JPEG when that PNG blows :data:`IMAGE_MAX_BYTES`, and only when it
       actually comes out smaller. PNG is a bad photographic codec and that is
       the usual case here — the sampled 1672x941 photographic PNG re-encoded
       to 1.9 MB of PNG against 271 KB of quality-85 JPEG — but it is not the
       only one, so the choice is measured rather than assumed.

    ``max_edge`` overrides :data:`IMAGE_INGEST_MAX_EDGE` for callers that are
    REPAIRING rather than ingesting. The default is the ingest bound, and it
    is the right default for anything arriving from a paste or a file read;
    but a caller shrinking an image that already exists is trading fidelity it
    did not choose, and for line art the smallest possible reduction is worth
    real money. See :func:`rebound_oversize_image`, which passes the refusal
    ceiling for bilevel sources so a pixel font is shrunk by 2% instead of 23%.

    The third documented ``max_edge`` caller is SCREEN DRIVING: an evaluation
    adapter publishing a frame the model will click on passes
    :data:`IMAGE_SCREEN_MAX_EDGE` (see
    :func:`~local_operator.evaluation.adapters.api.bound_screen_frame`), which
    trades legibility against click precision rather than against cost alone.

    With no decoder available the whole ladder collapses to
    :func:`_forward_undecoded`.
    """
    image_module = pillow_image_module() if info.sendable else heif_image_module()
    if image_module is None:
        return _forward_undecoded(data, info)

    # The pixel cap wants to fire BEFORE the decode allocates, and for every
    # format except HEIF the header already answers it. HEIF keeps its size in
    # a meta-nested ispe box that media.sniff_image deliberately does not walk,
    # so those are capped below on the decoded size instead — later than ideal,
    # but the only point at which the number exists.
    if info.width and info.height:
        _guard_pixel_budget(info.width, info.height)

    try:
        image = image_module.open(io.BytesIO(data))
        _guard_pixel_budget(*image.size)
        # Multi-frame sources never pass through: providers read frame 0 and
        # ignore the rest, so an animation's other frames are bytes uploaded to
        # be discarded.
        frames = getattr(image, "n_frames", 1)
        image.load()

        # Bake EXIF orientation into the PIXELS before anything else looks at
        # the size. A phone camera stores the sensor's raw frame plus an
        # ``Orientation`` tag saying how to turn it, and re-encoding drops the
        # tag while keeping the pixels — so a resized photo arrives sideways
        # unless it is transposed first.
        #
        # Applied on EVERY rung rather than only before a resize, because the
        # bug this closes is an INCONSISTENCY: the verbatim rung keeps the tag
        # and the resize rung silently discarded it, so two identical photos
        # differing only in resolution were delivered in different orientations
        # (review round 1, F1). Transposing unconditionally means the delivered
        # pixels are upright whichever rung runs, and the model never has to
        # know a tag existed.
        #
        # It also settles the question the tag itself raises: a provider that
        # ignores EXIF would render the untransposed image wrongly, and one that
        # honours it would double-rotate a transposed image that still carried
        # the tag. Transposing and re-encoding without the tag is correct under
        # both, which is why this cannot be left to the provider.
        #
        # The tag is READ first and the transpose only runs when it says the
        # image actually turns. That ordering is load-bearing: a tagless image
        # must still reach the verbatim rung below with its ORIGINAL bytes, and
        # ``exif_transpose`` returns a ``copy()`` rather than the same object
        # when there is nothing to do — so testing identity afterwards would
        # re-encode every ordinary screenshot for nothing.
        rotated = _needs_exif_rotation(image)
        # The size ON DISK, captured BEFORE the transpose can swap the axes.
        # The summary's "source WxH" clause means "what a model would see from
        # ``ls`` or a re-read", so reading it after a rotation reported
        # 3000x4000 for a file every other tool calls 4000x3000 (review round
        # 2, F7).
        source_width, source_height = image.size
        if rotated:
            image = _exif_transposed(image)
        width, height = image.size

        long_edge = max(width, height)
        # LINE ART KEEPS THE CORRECTNESS BOUND, and this carve-out is the same
        # argument the repair path already makes (review round 2, F8): every
        # pixel removed from a one-pixel stroke is a stroke that may vanish.
        #
        # The ingest bound below it is a BILLING argument measured on
        # photographic content, which has no strokes to lose. Applying it to
        # bilevel content took the sharper reduction with none of the
        # protection, and it is reachable in ordinary use rather than
        # hypothetical: a snapcompact archive frame is a 1568px bilevel
        # rendering of a 5x7 pixel font, it is passed through
        # ``bound_image_for_model`` whenever such a frame is re-read from disk,
        # and at 1024 its glyphs lose their strokes — measured on a real
        # ``render_frame`` output, the text "The session was compacted" is
        # legible at 1568 and is not at 1024 (PR #603 review round 1, F1).
        #
        # ``_is_line_art`` is deliberately narrower than "two distinct values"
        # (a dithered halftone is bilevel and must NOT take this path), so the
        # predicate here is the same one the repair uses rather than a second
        # opinion about what line art is.
        edge_cap = IMAGE_INGEST_MAX_EDGE if max_edge is None else max_edge
        if max_edge is None and _is_line_art(image):
            edge_cap = IMAGE_MAX_EDGE
        # A PNG Pillow decoded is not thereby a PNG the provider will decode:
        # Pillow skips the IDAT CRC and stops once it has its rows, so a file
        # with a short IDAT length, junk after it and no IEND decodes here and
        # is refused there as "unsupported image" (measured on DeepSeek; see
        # ``media.png_structure_fault``). Such a file must NOT take the
        # verbatim rung; falling through re-encodes the pixels Pillow did read
        # into a clean PNG, deterministically, so the block is stable across
        # renders. CRCs are checked here because this runs once per image and
        # has just paid a full decode, so the extra pass is noise.
        damage = (
            png_structure_fault(data, verify_crc=True) if info.mime_type == "image/png" else None
        )
        if (
            info.sendable
            and frames == 1
            and not rotated
            and damage is None
            and long_edge <= edge_cap
            and len(data) <= IMAGE_MAX_BYTES
        ):
            return data, info.mime_type, f"{info.mime_type}, {width}x{height}, {len(data)} bytes"

        if long_edge > edge_cap:
            scale = edge_cap / long_edge
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            # LANCZOS everywhere EXCEPT hard-edged line art, where it is
            # actively destructive. Line art's strokes are one pixel wide, so a
            # smooth filter turns each into a grey ramp — destroying the thing
            # that made it legible AND replacing a 2-value image with a 256-value
            # one that PNG can no longer compress. Measured on a snapcompact
            # archive frame: 31 KB of pixel-font text became 665 KB after a
            # LANCZOS downscale, 21x LARGER than the source it was shrinking,
            # with the glyphs smeared (review round 2, F8).
            #
            # NEAREST keeps the two values and the compression, and for pixel
            # fonts it is the more faithful resampler: dropping whole rows and
            # columns leaves surviving strokes crisp instead of making every
            # stroke uniformly soft. It is the WRONG choice for photographic
            # content and, less obviously, for a dithered halftone — which is
            # also two-valued but encodes tone as alternating pixels. See
            # :func:`_is_line_art` for why the predicate is narrower than
            # "two distinct values" (review round 3, F11).
            resample = image_module.NEAREST if _is_line_art(image) else image_module.LANCZOS
            image = image.resize(size, resample)

        # Palette and high-bit-depth modes are legal PNG but not legal JPEG,
        # and rung 3 must not be the first place a mode problem shows up.
        #
        # ``L`` is deliberately NOT widened. It is legal in both PNG and JPEG,
        # and promoting it to RGB triples the PNG for no visible gain — which is
        # not a rounding error on the images that are actually grayscale here.
        # Snapcompact renders its archive frames as ``L`` pixel-font text, and
        # widening one measured 19,073 B -> 1,055,335 B (55x) because the
        # inflated PNG blew IMAGE_MAX_BYTES and fell through to the lossy JPEG
        # rung, putting ringing artifacts on a 5x7 bitmap font chosen precisely
        # for being crisp and deterministic (review round 1, F2). Keeping the
        # mode keeps that frame on the lossless rung at a twentieth of the size.
        if image.mode not in ("L", "LA", "RGB", "RGBA"):
            image = image.convert("RGBA" if image.mode in ("PA", "P") else "RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload, wire_mime = buffer.getvalue(), "image/png"

        if len(payload) > IMAGE_MAX_BYTES:
            if image.mode in ("RGBA", "LA"):
                # JPEG has no alpha channel. Compositing onto white rather than
                # dropping the channel keeps a transparent-background diagram
                # legible instead of rendering it onto black. ``LA`` is included
                # because grayscale is no longer widened to RGBA above, so it can
                # now reach this rung still carrying alpha; the flat image keeps
                # the source's own channel count so a gray frame stays gray.
                flat_mode = "RGB" if image.mode == "RGBA" else "L"
                fill = (255, 255, 255) if flat_mode == "RGB" else 255
                flat = image_module.new(flat_mode, image.size, fill)
                flat.paste(image, mask=image.getchannel("A"))
                image = flat
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=IMAGE_JPEG_QUALITY)
            jpeg = buffer.getvalue()
            # Take the smaller of the two, so the lossy rung can never make the
            # result WORSE on both axes at once. PNG beats JPEG on flat
            # synthetic images, and one of those clearing the budget is
            # possible even though nothing sampled here did it.
            if len(jpeg) < len(payload):
                payload, wire_mime = jpeg, "image/jpeg"
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 — Pillow raises OSError, SyntaxError and its own
        raise ValueError(f"could not decode the image data ({type(exc).__name__}: {exc})") from exc

    summary = f"{wire_mime}, {image.width}x{image.height}, {len(payload)} bytes"
    if image.size != (source_width, source_height) or wire_mime != info.mime_type or rotated:
        # State the source whenever what the model sees is not what is on disk.
        # Otherwise a model comparing this against `ls -l` output, or against a
        # later re-read, has no way to reconcile the two.
        #
        # ``rotated`` is its own trigger, not a redundancy. A square-ish photo
        # can come back the same SIZE and the same MIME after a transpose, so
        # the size/mime tests both go false and the clause would vanish for the
        # one case where the pixels were most rearranged (review round 2, F7).
        summary += f"; source {source_width}x{source_height} {info.mime_type}"
        if rotated:
            # Name the rotation rather than leaving a bare size disagreement the
            # model has to explain to itself — it is the only clue that the axes
            # it might derive coordinates from have been swapped.
            summary += " (EXIF-rotated)"
    if damage is not None:
        # Model-facing: the pixels are what a LENIENT decoder recovered from a
        # damaged file, so they may be incomplete or wrong (the observed file
        # decoded to a uniform white crop). Saying so stops the model reasoning
        # from them as if they were the file's real content.
        summary += f"; re-encoded from a damaged PNG ({damage}), pixels may be incomplete"
    return payload, wire_mime, summary


#: Memo for :func:`rebound_oversize_image`, keyed by a digest of the block's
#: base64 text. The repair runs on the RENDERED history, which is rebuilt from
#: the transcript on every single turn (and again for every token count), so an
#: oversized block would otherwise be decoded, resized and re-encoded from
#: scratch several times a turn for the rest of the session — ~315 ms of CPU per
#: 20 MP frame, on the loop, forever. The digest is the key rather than the
#: payload so the cache holds hashes and results instead of a second copy of
#: every image in the conversation.
#:
#: In-bounds blocks never reach the cache at all — they are settled by a header
#: read — so only decisions that actually cost a decode are stored, and an
#: ordinary session of legal screenshots cannot evict the one entry that is
#: expensive to recompute.
#:
#: NOT synchronized, which is safe only because rendering is loop-bound: the
#: agent loop calls ``convert_to_llm`` on the event loop, and the token-count
#: path renders on the loop before it crosses to a thread. Anything that moves
#: this walk into a worker must revisit that, though the failure mode under the
#: GIL would be duplicated work rather than a corrupt entry (dict get/set are
#: atomic).
_REBOUND_CACHE: OrderedDict[str, tuple[str, str]] = OrderedDict()

#: Cap on :data:`_REBOUND_CACHE` measured in PAYLOAD BYTES, not entries. The
#: values are full base64 images and their sizes differ by orders of magnitude,
#: so an entry count bounds the wrong quantity: 64 resized phone photos at
#: ~1.3 MB each retain ~81 MB for the life of the PROCESS, shared across every
#: session and subagent in it (review round 1, F5). 32 MB is chosen to hold a
#: realistic session's worth of repaired frames — the observed 1568x189 repair
#: is 46 KB, and even a 1.3 MB worst case leaves room for two dozen — while
#: staying an order of magnitude under what the images themselves cost in
#: context.
#:
#: Evicted OLDEST-FIRST, not cleared wholesale. Clearing looks simpler and is
#: catastrophic here, because the access pattern is a full walk of the same
#: history on every render rather than random lookups: once the working set
#: exceeds the cap, a clear-on-overflow cache is emptied part-way through each
#: walk and every later frame in that same walk misses, so the memo never warms
#: at all. Measured on Gemini-shape archive frames, whose working set is exactly
#: the "fifty-odd frames" a snapcompact archive replays — 38 frames warm-walked
#: in 3,858 ms under clear-on-overflow against 5 ms when they fit (review round
#: 2, F7). Dropping the oldest entries instead keeps the cache hot for the
#: majority of the walk and degrades smoothly.
#:
#: Python dicts preserve insertion order, so "oldest" is the head of the map and
#: no separate bookkeeping is needed. Insertion order rather than true LRU is
#: deliberate: a walk touches every entry once per render, so recency carries no
#: information a full pass does not already erase.
_REBOUND_CACHE_MAX_BYTES = 32 * 1024 * 1024


def rebound_oversize_image(data_b64: str) -> tuple[str, str] | None:
    """Re-bound an ALREADY-ENCODED image block whose long edge is too big.

    ``None`` means "leave this block exactly as it is", which is the answer for
    the overwhelming majority of blocks and must stay cheap: the dimensions come
    from :func:`~local_operator.media.sniff_image`, a header read, so an
    in-bounds block costs one base64 decode and no Pillow decode at all.

    This is the REPAIR path, and it exists because bounding on the way in
    (:func:`bound_image_for_model`) can only ever protect blocks created after
    that code shipped. History written by an older build is already on disk and
    already oversized, and a transcript is replayed verbatim on every resume —
    so a session poisoned before the fix stays poisoned after it, which is
    precisely what was observed: a 2206x266 paste from an unbounded build kept
    earning ``At least one of the image dimensions exceed max allowed size for
    many-image requests: 2000 pixels`` on every prompt, on a build whose
    composer could no longer produce such a block.

    Deliberately keyed on the DIMENSION alone, not on bytes and not on the
    provider's complaint. The many-image ceiling is the only limit that can be
    breached by a block that was legal when it was written — the conversation
    grows past twenty frames and a block that was fine for a hundred turns
    starts being refused — so the repair has to be able to run BEFORE any
    refusal has happened, which rules out driving it from the error text.

    The trigger is :data:`IMAGE_REFUSAL_MAX_EDGE` and NOT
    :data:`IMAGE_MAX_EDGE`. Repairing is a rewrite of somebody else's decision,
    so it earns its keep only on a block that would otherwise be refused; a
    block between the two numbers is one this module would not have created but
    which the provider accepts, and rewriting it would silently overrule the
    caller that chose that size (review round 1, F1).

    Size is not the only way to be refused, so :data:`IMAGE_REFUSAL_MAX_B64_BYTES`
    is checked too: a 1900x1900 noise PNG clears every pixel ceiling and still
    encodes to 14.5 MB of base64 against a 5 MB wall (review round 2, F9).

    How FAR a repaired block is shrunk then depends on what it is. Photographic
    content goes to ``IMAGE_MAX_EDGE``, where the cost argument for 1568 was
    measured. Line art goes only to the refusal ceiling, because its strokes are
    one pixel wide and every pixel removed is a stroke that may disappear — on a
    snapcompact frame that is the difference between a 4% and a 23% reduction,
    and between legible glyphs and glyphs missing strokes (review round 2, F8).
    The target is :data:`IMAGE_REPAIR_TARGET_EDGE`, which sits just under the
    refusal line rather than on it — see that constant for why landing exactly
    on a boundary inferred from an error message is not good enough here.

    A block this cannot decode is returned unchanged rather than dropped. It may
    be perfectly acceptable to the provider (a HEIF whose dimensions this cannot
    read, a host with no Pillow), and the ``is_image_rejection`` degrade in the
    session is still underneath as the net for the genuinely bad ones. Repairing
    history must never be able to destroy context on its own.
    """
    try:
        raw = base64.b64decode(data_b64, validate=True)
    except Exception:  # noqa: BLE001 — a malformed block is the degrade's problem, not ours
        return None
    info = sniff_image(raw)
    if info is None or info.width is None or info.height is None:
        # Unreadable header: cannot prove it is oversized, so do not touch it.
        return None
    oversized = max(info.width, info.height) > IMAGE_REFUSAL_MAX_EDGE
    # The byte wall is a SEPARATE refusal that dimensions cannot predict. A
    # 1900x1900 noise PNG clears every pixel ceiling and still encodes to 14.5 MB
    # of base64, which the provider refuses exactly as flatly as an oversized
    # edge (review round 2, F9). Measured on the ENCODED text, because that is
    # what is actually sent and what the wall is expressed in.
    too_heavy = len(data_b64) > IMAGE_REFUSAL_MAX_B64_BYTES
    # A STRUCTURALLY damaged PNG is the third refusal this repair can predict
    # without waiting for the 400 (see ``media.png_structure_fault``). History
    # written before the creation-time bound learned to re-encode such files
    # still holds them verbatim, and replaying one fails every request. The
    # walk here skips CRCs on purpose: it runs on every image every render, and
    # the chunk walk alone is O(chunks) and catches every truncation; a
    # CRC-only corruption is left to the client's reject-and-placeholder retry.
    damaged = (
        info.mime_type == "image/png" and png_structure_fault(raw, verify_crc=False) is not None
    )
    if not oversized and not too_heavy and not damaged:
        return None
    # Only oversized blocks reach the cache, so the common path never pays for
    # it. The digest covers the bytes alone, which is the whole key: the result
    # is derived from the DECODED image, and identical bytes cannot decode two
    # ways. The block's declared mime type is deliberately not consulted
    # anywhere here — ``sniff_image`` decides format by CONTENT, because a block
    # labelled ``image/png`` that is really a JPEG must be resized as what it
    # actually is.
    key = hashlib.sha256(raw).hexdigest()
    cached = _REBOUND_CACHE.get(key)
    if cached is not None:
        return cached
    # Line art is shrunk to the REFUSAL ceiling rather than to IMAGE_MAX_EDGE:
    # every pixel removed from a one-pixel stroke is a stroke that may vanish,
    # so a repair takes the smallest reduction that clears the wall instead of
    # the cheapest one. On a snapcompact frame that is a 2% downscale rather
    # than 23%, which is the difference between legible glyphs and glyphs
    # missing strokes (review round 2, F8). It is also the cheaper choice here,
    # because a bilevel image compresses to almost nothing either way.
    #
    # Photographic content keeps the 1568 default: it has no strokes to lose,
    # and it is the case the cost argument for 1568 was measured on.
    edge = IMAGE_REPAIR_TARGET_EDGE if _is_line_art_bytes(raw, info) else IMAGE_MAX_EDGE
    try:
        payload, wire_mime, _ = bound_image_for_model(raw, info, max_edge=edge)
    except ValueError:
        # Corrupt or bomb-sized. Leaving it is strictly better than dropping it:
        # the block may still be one the provider accepts, and if it is not, the
        # session's image-rejection degrade removes it on the refusal.
        return None
    result = (base64.b64encode(payload).decode("ascii"), wire_mime)
    retained = sum(len(data) for data, _ in _REBOUND_CACHE.values()) + len(result[0])
    while retained > _REBOUND_CACHE_MAX_BYTES and _REBOUND_CACHE:
        _, (evicted, _mime) = _REBOUND_CACHE.popitem(last=False)
        retained -= len(evicted)
    _REBOUND_CACHE[key] = result
    return result


#: Memo for :func:`downscale_context_frame`, keyed by
#: ``(sha256 of the decoded bytes, long-edge rung)``. Same shape and the same
#: reasons as :data:`_REBOUND_CACHE`: the walk runs on the RENDERED history,
#: which is rebuilt from the transcript on every turn (and again for every
#: token count), so without a memo every render would re-decode and re-encode
#: every context frame in the session. The digest covers the decoded bytes
#: alone — identical bytes cannot decode two ways — and the rung is part of
#: the key because the same frame is re-rendered from the original bytes when
#: the ladder steps down (never from a previous rung's result, so no
#: generation loss).
#:
#: A ``None`` value is a cached NEGATIVE — a frame this rung cannot shrink
#: (already at or below the rung with no codec win) or cannot decode at all.
#: Caching it keeps a no-op frame from paying a sniff and an encode attempt on
#: every render, which is the cost the cache exists to bound; the entry itself
#: is a hash and a couple of strings.
#:
#: Evicted OLDEST-FIRST under a byte ceiling on the positive results, exactly
#: like the rebound memo and for the same measured reason (a clear-on-overflow
#: cache is emptied part-way through every walk once the working set exceeds
#: the cap, so it never warms at all; dropping the oldest keeps the majority
#: of the walk hot). The cap counts payload bytes, not entries, because the
#: values are full base64 frames whose sizes differ by orders of magnitude.
_CONTEXT_FRAME_CACHE: OrderedDict[tuple[str, int], tuple[str, str] | None] = OrderedDict()
_CONTEXT_FRAME_CACHE_MAX_BYTES = 32 * 1024 * 1024


def downscale_context_frame(
    data_b64: str, mime_type: str, *, max_edge: int
) -> tuple[str, str] | None:
    """Re-render ONE already-encoded frame smaller, for its life as context.

    ``None`` means "leave the block exactly as it is": the frame does not
    decode as an image, or this rung cannot make it smaller. It never raises
    for caller input — the caller is a history walk that must not fail a
    render over one bad block, the same contract
    :func:`rebound_oversize_image` keeps.

    The caller (``compaction.pruning.downscale_stale_frames``) has already
    decided WHICH frames are context; this function owns only the byte-level
    transform, so the render seam has ONE definition of what a downscaled
    context frame is. The evaluation runner's prefix fit is deliberately NOT a
    caller: that path is drop-only because its frames are bound to a published
    ``model_visible`` geometry (a frame's decoded pixels must equal it, and the
    supervisor refuses any runner-side rewrite), so it may blank a stale frame
    but never re-encode one. It adopts this transform only once that geometry
    contract admits a rewrite — the same bound ``compaction.pass_`` states in
    place.

    WHY PIXELS AND NOT ONLY A RECOMPRESS. The wire refit
    (:func:`refit_image_to_budget`) spends the codec before the pixels because
    its budget is one frame on one line, and a quality-85 JPEG usually clears
    it at full size. This path exists for the AGGREGATE: a long session's
    request is over budget because it carries many frames, and the durable fix
    is fewer bytes per frame for the frames that are reference rather than
    target. Measured on this machine: a real 1280x720 code-UI capture cut from
    304 KB to 106 KB of PNG->JPEG at the first rung, and the noisy synthetic
    frames in the wire-bytes tests (a deliberately JPEG-hostile worst case)
    roughly halved — either way, one rung buys back enough headroom to keep
    tens of frames where the budget allowed a handful. The codec is still
    spent on every rung (``_jpeg_or_original``), so the ladder never hands back
    something larger than it had: a result that does not come out smaller is
    reported as ``None`` and the original block stays verbatim.

    Line art is exempt from the JPEG step, exactly as in the refit: its
    one-pixel strokes do not survive the codec (see :func:`_is_line_art_bytes`).

    Deterministic and memoized: the same (bytes, rung) always yields the same
    result for the life of the process, which is what lets a caller treat the
    downscaled form as STABLE across turns — a frame's bytes change at most
    once per rung it renders at (the turn it stops being the newest frame, and
    again only if a growing session steps a rung — normally down, though the
    descent entry can also step older frames one rung up — re-rendering every
    older frame): at most three changes across the ladder. The prompt-cache
    prefix is rewritten at most once per rung transition, never churned every
    render.
    """
    try:
        raw = base64.b64decode(data_b64, validate=True)
    except Exception:  # noqa: BLE001 — a malformed block is the degrade's problem, not ours
        return None
    key = (hashlib.sha256(raw).hexdigest(), max_edge)
    if key in _CONTEXT_FRAME_CACHE:
        return _CONTEXT_FRAME_CACHE[key]
    result: tuple[str, str] | None = None
    info = sniff_image(raw)
    if info is not None:
        line_art = _is_line_art_bytes(raw, info)
        payload: bytes | None = None
        wire_mime = mime_type
        try:
            payload, wire_mime, _summary = bound_image_for_model(raw, info, max_edge=max_edge)
        except ValueError:
            # Undecodable or a bomb. Leaving the block alone is strictly
            # better than dropping it (see rebound_oversize_image's note).
            payload = None
        if payload is not None:
            if not line_art:
                payload, wire_mime = _jpeg_or_original(payload, wire_mime)
            encoded = base64.b64encode(payload).decode("ascii")
            if len(encoded) < len(data_b64):
                result = (encoded, wire_mime)
    retained = sum(len(value[0]) for value in _CONTEXT_FRAME_CACHE.values() if value is not None)
    if result is not None:
        retained += len(result[0])
        while retained > _CONTEXT_FRAME_CACHE_MAX_BYTES and _CONTEXT_FRAME_CACHE:
            _, evicted = _CONTEXT_FRAME_CACHE.popitem(last=False)
            if evicted is not None:
                retained -= len(evicted[0])
    _CONTEXT_FRAME_CACHE[key] = result
    return result


#: Bounded LRU cache for :func:`perceptual_screen_thumbnail_with_size` keyed on
#: ``(sha256(raw_bytes), width, height, crop_top_frac, crop_bottom_frac)``.
#: Each entry stores ``(src_w, src_h, thumb_bytes)`` (2,304 bytes at default
#: 64x36 geometry, ~4.7 MiB at capacity) so repeated renders pay one SHA-256
#: lookup instead of re-decoding every retained screenshot on every turn.
_PERCEPTUAL_THUMB_CACHE: OrderedDict[tuple[str, int, int, float, float], tuple[int, int, bytes]] = (
    OrderedDict()
)
_PERCEPTUAL_THUMB_CACHE_MAX_ENTRIES = 2048

#: Bounded LRU cache for :func:`clock_masked_screen_digest` keyed on
#: ``(sha256(raw_bytes), crop_top_frac, crop_bottom_frac)``. Each entry is one
#: 64-char SHA-256 hex digest of the full-resolution cropped workspace pixels.
_CLOCK_MASKED_DIGEST_CACHE: OrderedDict[tuple[str, float, float], str] = OrderedDict()
_CLOCK_MASKED_DIGEST_CACHE_MAX_ENTRIES = 2048

#: Bounded LRU cache for :func:`is_clock_only_screen_diff` keyed on
#: ``(sha256(raw_a), sha256(raw_b), max_clock_w, max_clock_h, top_frac,
#: bottom_frac, max_changed_pixels)``.
#: Stores only booleans so consecutive screenshot renders resolve in O(1) after
#: the first full-resolution RGB diff without retaining decoded pixel buffers.
_CLOCK_ONLY_DIFF_CACHE: OrderedDict[tuple[str, str, int, int, float, float, int], bool] = (
    OrderedDict()
)
_CLOCK_ONLY_DIFF_CACHE_MAX_ENTRIES = 256

#: Minimum full-desktop geometry required by :func:`is_clock_only_screen_diff`.
#: Cropped subregions, thumbnails, square charts, and vertical plots fail closed.
_CLOCK_DIFF_MIN_DESKTOP_WIDTH = 800
_CLOCK_DIFF_MIN_DESKTOP_HEIGHT = 450
_CLOCK_DIFF_MIN_DESKTOP_ASPECT = 1.25
#: Horizontal zone fractions for OS clock regions (GNOME/XFCE center, macOS/XFCE
#: top-right, Windows/KDE/LXQt bottom-right). Top-left titlebars, dirty ``*``
#: indicators, browser tabs, and bottom-left/center sheet tabs are never matched.
_CLOCK_TOP_CENTER_MIN_X_FRAC = 0.40
_CLOCK_TOP_CENTER_MAX_X_FRAC = 0.60
_CLOCK_RIGHT_MIN_X_FRAC = 0.85


def _crop_vertical_bounds(src_h: int, top_frac: float, bottom_frac: float) -> tuple[int, int]:
    """Compute ``(top, bottom)`` pixel bounds masking OS top/bottom bars."""
    top = int(src_h * top_frac)
    bottom = src_h - int(src_h * bottom_frac)
    if bottom <= top:
        return 0, src_h
    return top, bottom


def perceptual_screen_thumbnail_with_size(
    raw_bytes: bytes,
    *,
    width: int = 64,
    height: int = 36,
    crop_top_frac: float = 0.04,
    crop_bottom_frac: float = 0.05,
) -> tuple[int, int, bytes] | None:
    """Compute ``(src_width, src_height, thumb_bytes)`` for a clock-masked frame.

    Crops the top ``crop_top_frac`` (default 4%) and bottom ``crop_bottom_frac``
    (default 5%) before downscaling so OS menubars, taskbars, status clocks, and
    tray indicators that tick every second never defeat near-duplicate elision
    or visual stall detection. Uses area-averaging (``BOX``, falling back to
    ``BILINEAR``) into ``width * height`` 8-bit grayscale bytes (2,304 bytes at
    64x36) while returning source ``(src_width, src_height)`` so callers can
    enforce exact dimension parity (preventing uniform-canvas window resizes
    from ever matching).

    Returns ``None`` cleanly when Pillow is unavailable, the pixel budget is
    exceeded, crop fractions are invalid, or ``raw_bytes`` cannot be decoded.
    """
    if not raw_bytes or width <= 0 or height <= 0:
        return None
    top_frac = max(0.0, float(crop_top_frac))
    bottom_frac = max(0.0, float(crop_bottom_frac))
    if top_frac + bottom_frac >= 1.0:
        return None
    image_module = _resolve_pillow_image_module()
    if image_module is None:
        return None

    cache_key: tuple[str, int, int, float, float] | None = None
    if pillow_image_module is _ORIGINAL_PILLOW_IMAGE_MODULE:
        cache_key = (
            hashlib.sha256(raw_bytes).hexdigest(),
            width,
            height,
            top_frac,
            bottom_frac,
        )
        cached = _PERCEPTUAL_THUMB_CACHE.get(cache_key)
        if cached is not None:
            _PERCEPTUAL_THUMB_CACHE.move_to_end(cache_key)
            return cached

    try:
        with image_module.open(io.BytesIO(raw_bytes)) as img:
            src_w, src_h = img.size
            if src_w <= 0 or src_h <= 0 or src_w * src_h > IMAGE_MAX_PIXELS:
                return None
            top, bottom = _crop_vertical_bounds(src_h, top_frac, bottom_frac)
            resampling = getattr(image_module, "Resampling", image_module)
            resample = getattr(resampling, "BOX", getattr(resampling, "BILINEAR", 2))
            cropped = img.crop((0, top, src_w, bottom)) if (top > 0 or bottom < src_h) else img
            gray: Any = None
            resized: Any = None
            try:
                gray = cropped if cropped.mode == "L" else cropped.convert("L")
                resized = gray.resize((width, height), resample)
                thumb: bytes = resized.tobytes()
            finally:
                if resized is not None:
                    resized.close()
                if gray is not None and gray is not cropped:
                    gray.close()
                if cropped is not img:
                    cropped.close()
    except Exception:  # noqa: BLE001 — corrupt/unreadable images degrade cleanly
        return None

    if len(thumb) != width * height:
        return None
    entry = (src_w, src_h, thumb)
    if cache_key is not None:
        _PERCEPTUAL_THUMB_CACHE[cache_key] = entry
        if len(_PERCEPTUAL_THUMB_CACHE) > _PERCEPTUAL_THUMB_CACHE_MAX_ENTRIES:
            _PERCEPTUAL_THUMB_CACHE.popitem(last=False)
    return entry


def perceptual_screen_thumbnail(
    raw_bytes: bytes,
    *,
    width: int = 64,
    height: int = 36,
    crop_top_frac: float = 0.04,
    crop_bottom_frac: float = 0.05,
) -> bytes | None:
    """Compute a clock-masked 64x36 grayscale screen fingerprint, or ``None``."""
    entry = perceptual_screen_thumbnail_with_size(
        raw_bytes,
        width=width,
        height=height,
        crop_top_frac=crop_top_frac,
        crop_bottom_frac=crop_bottom_frac,
    )
    return None if entry is None else entry[2]


def clock_masked_screen_digest(
    raw_bytes: bytes,
    *,
    crop_top_frac: float = 0.04,
    crop_bottom_frac: float = 0.05,
) -> str | None:
    """Full-resolution SHA-256 digest of a frame with top/bottom OS bars masked.

    Unlike downscaled thumbnails, this performs ZERO downscaling and ZERO
    quantization: every single pixel inside the cropped workspace is hashed
    verbatim along with the source ``(width, height)``. Use this for exact
    progress / loop detection (``_NoProgressGuard._result_digest``) so ticking
    OS clocks in top/bottom bars are ignored while any single-character counter
    increment, checkbox tick, or pixel edit inside the workspace remains 100%
    distinct.

    Returns ``None`` cleanly when Pillow is unavailable, the pixel budget is
    exceeded, crop fractions are invalid, or ``raw_bytes`` cannot be decoded.
    """
    if not raw_bytes:
        return None
    top_frac = max(0.0, float(crop_top_frac))
    bottom_frac = max(0.0, float(crop_bottom_frac))
    if top_frac + bottom_frac >= 1.0:
        return None
    image_module = _resolve_pillow_image_module()
    if image_module is None:
        return None

    cache_key: tuple[str, float, float] | None = None
    if pillow_image_module is _ORIGINAL_PILLOW_IMAGE_MODULE:
        cache_key = (hashlib.sha256(raw_bytes).hexdigest(), top_frac, bottom_frac)
        cached = _CLOCK_MASKED_DIGEST_CACHE.get(cache_key)
        if cached is not None:
            _CLOCK_MASKED_DIGEST_CACHE.move_to_end(cache_key)
            return cached

    try:
        with image_module.open(io.BytesIO(raw_bytes)) as img:
            src_w, src_h = img.size
            if src_w <= 0 or src_h <= 0 or src_w * src_h > IMAGE_MAX_PIXELS:
                return None
            top, bottom = _crop_vertical_bounds(src_h, top_frac, bottom_frac)
            cropped = img.crop((0, top, src_w, bottom)) if (top > 0 or bottom < src_h) else img
            rgb: Any = None
            try:
                rgb = cropped if cropped.mode == "RGB" else cropped.convert("RGB")
                hasher = hashlib.sha256()
                hasher.update(f"{src_w}x{src_h}:".encode("ascii"))
                hasher.update(rgb.tobytes())
                digest = hasher.hexdigest()
            finally:
                if rgb is not None and rgb is not cropped:
                    rgb.close()
                if cropped is not img:
                    cropped.close()
    except Exception:  # noqa: BLE001 — corrupt/unreadable images degrade cleanly
        return None

    if cache_key is not None:
        _CLOCK_MASKED_DIGEST_CACHE[cache_key] = digest
        if len(_CLOCK_MASKED_DIGEST_CACHE) > _CLOCK_MASKED_DIGEST_CACHE_MAX_ENTRIES:
            _CLOCK_MASKED_DIGEST_CACHE.popitem(last=False)
    return digest


def _count_nonzero_rgb_pixels(diff_img: Any, bbox: tuple[int, int, int, int]) -> int:
    """Count exact pixels in ``diff_img.crop(bbox)`` where any RGB channel is non-zero."""
    from PIL import ImageChops

    crop_diff = diff_img.crop(bbox)
    r_ch: Any = None
    g_ch: Any = None
    b_ch: Any = None
    rg_max: Any = None
    rgb_max: Any = None
    try:
        r_ch, g_ch, b_ch = crop_diff.split()
        rg_max = ImageChops.lighter(r_ch, g_ch)
        rgb_max = ImageChops.lighter(rg_max, b_ch)
        total_pixels = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        zero_pixels = int(rgb_max.histogram()[0])
        return total_pixels - zero_pixels
    finally:
        for obj in (rgb_max, rg_max, r_ch, g_ch, b_ch, crop_diff):
            if obj is not None:
                obj.close()


def is_clock_only_screen_diff(
    raw_a: bytes,
    raw_b: bytes,
    *,
    max_clock_w: int = 120,
    max_clock_h: int = 24,
    top_frac: float = 0.028,
    bottom_frac: float = 0.035,
    max_changed_pixels: int = 900,
) -> bool:
    """Return ``True`` iff two full-desktop screenshots differ ONLY inside an OS clock zone.

    Strict zone-locked, zero-threshold alternative to full-strip bar cropping:

    1. **Full-desktop geometry guard:** decodes both PNG/JPEG payloads to RGB
       and fails closed (``False``) on decode error, Pillow absence, pixel
       budget overflow, mismatched dimensions, invalid parameters, or non-desktop
       geometry (requires ``width >= 800``, ``height >= 450``, and
       ``width / height >= 1.25`` so crops, subregions, thumbnails, and vertical
       plots never elide).
    2. **Exact zero-threshold diff:** computes ``ImageChops.difference(rgb_a, rgb_b).getbbox()``.
       Pixel-identical full-desktop captures (``bbox is None``) return ``True``.
    3. **Tight bounding box + changed-pixel cap:** requires
       ``(x2 - x1) <= max_clock_w`` (default ``120``),
       ``(y2 - y1) <= max_clock_h`` (default ``24``), and actual non-zero RGB
       diff pixel count ``<= max_changed_pixels`` (default ``900``), rejecting
       solid filled banners, toasts, and icon swaps.
    4. **Strict horizontal & vertical OS clock zones:** the entire diff bbox
       must lie inside ONE of the three OS clock positions:
       - Top-panel center clock (GNOME / XFCE): ``y2 <= int(height * top_frac)``
         and ``int(width * 0.40) <= x1`` and ``x2 <= int(width * 0.60)``.
       - Top-panel right clock (macOS / XFCE): ``y2 <= int(height * top_frac)``
         and ``x1 >= int(width * 0.85)``.
       - Bottom-panel right clock (Windows / KDE / LXQt):
         ``y1 >= height - int(height * bottom_frac)`` and
         ``x1 >= int(width * 0.85)``.

    Any changed pixel in the workspace, top-left/left-half window titlebar,
    dirty ``*`` save indicator, browser tab, or bottom-left/center Calc/WPS
    sheet tab returns ``False``.
    """
    if not raw_a or not raw_b:
        return False
    if max_clock_w < 0 or max_clock_h < 0 or max_changed_pixels < 0:
        return False
    top_f = float(top_frac)
    bottom_f = float(bottom_frac)
    if (
        not math.isfinite(top_f)
        or not math.isfinite(bottom_f)
        or top_f < 0.0
        or bottom_f < 0.0
        or top_f + bottom_f >= 1.0
    ):
        return False
    image_module = _resolve_pillow_image_module()
    if image_module is None:
        return False

    cache_key: tuple[str, str, int, int, float, float, int] | None = None
    if pillow_image_module is _ORIGINAL_PILLOW_IMAGE_MODULE:
        cache_key = (
            hashlib.sha256(raw_a).hexdigest(),
            hashlib.sha256(raw_b).hexdigest(),
            max_clock_w,
            max_clock_h,
            top_f,
            bottom_f,
            max_changed_pixels,
        )
        cached = _CLOCK_ONLY_DIFF_CACHE.get(cache_key)
        if cached is not None:
            _CLOCK_ONLY_DIFF_CACHE.move_to_end(cache_key)
            return cached

    result = False
    try:
        from PIL import ImageChops

        with (
            image_module.open(io.BytesIO(raw_a)) as img_a,
            image_module.open(io.BytesIO(raw_b)) as img_b,
        ):
            w_a, h_a = img_a.size
            if (
                (w_a, h_a) != img_b.size
                or w_a < _CLOCK_DIFF_MIN_DESKTOP_WIDTH
                or h_a < _CLOCK_DIFF_MIN_DESKTOP_HEIGHT
                or (w_a / h_a) < _CLOCK_DIFF_MIN_DESKTOP_ASPECT
                or w_a * h_a > IMAGE_MAX_PIXELS
            ):
                return False
            rgb_a: Any = None
            rgb_b: Any = None
            diff_img: Any = None
            try:
                rgb_a = img_a if img_a.mode == "RGB" else img_a.convert("RGB")
                rgb_b = img_b if img_b.mode == "RGB" else img_b.convert("RGB")
                diff_img = ImageChops.difference(rgb_a, rgb_b)
                bbox = diff_img.getbbox()
                if bbox is None:
                    result = True
                else:
                    x1, y1, x2, y2 = bbox
                    top_limit = int(h_a * top_f)
                    bottom_start = h_a - int(h_a * bottom_f)
                    top_center_min_x = int(w_a * _CLOCK_TOP_CENTER_MIN_X_FRAC)
                    top_center_max_x = int(w_a * _CLOCK_TOP_CENTER_MAX_X_FRAC)
                    right_min_x = int(w_a * _CLOCK_RIGHT_MIN_X_FRAC)

                    in_top_center = (
                        y2 <= top_limit and x1 >= top_center_min_x and x2 <= top_center_max_x
                    )
                    in_top_right = y2 <= top_limit and x1 >= right_min_x
                    in_bottom_right = y1 >= bottom_start and x1 >= right_min_x

                    if (
                        (x2 - x1) <= max_clock_w
                        and (y2 - y1) <= max_clock_h
                        and (in_top_center or in_top_right or in_bottom_right)
                    ):
                        result = _count_nonzero_rgb_pixels(diff_img, bbox) <= max_changed_pixels
                    else:
                        result = False
            finally:
                if diff_img is not None:
                    diff_img.close()
                if rgb_a is not None and rgb_a is not img_a:
                    rgb_a.close()
                if rgb_b is not None and rgb_b is not img_b:
                    rgb_b.close()
    except Exception:  # noqa: BLE001 — fail closed so corrupt or undecodable bytes never elide
        return False

    if cache_key is not None:
        _CLOCK_ONLY_DIFF_CACHE[cache_key] = result
        while len(_CLOCK_ONLY_DIFF_CACHE) > _CLOCK_ONLY_DIFF_CACHE_MAX_ENTRIES:
            _CLOCK_ONLY_DIFF_CACHE.popitem(last=False)
    return result


def perceptual_frames_similar(
    thumb_a: bytes,
    thumb_b: bytes,
    *,
    max_mad: float = 0.5,
    max_peak_delta: int = 14,
) -> tuple[bool, float]:
    """Compare two equal-length grayscale screen thumbnails for visual stasis.

    Requires BOTH low whole-frame mean absolute difference (``mad <= max_mad``)
    AND a strict per-cell peak diff ceiling (``peak_diff <= max_peak_delta``),
    with NO free-pass changed-cell budget. Measured on 64x36 1280x720 desktop
    captures, a 1-px blinking text caret (PNG or JPEG q=78/85) stays at
    ``peak_diff <= 13`` and ``mad <= 0.04``, while localized UI edits (typing
    ``42`` / ``hello`` / ``=SUM(A1:A10)``, 16x16 checkboxes, 2-px cell borders,
    toggle switches, and small buttons) all produce ``peak_diff >= 16``.

    Returns ``(is_similar, mad)``. Empty or mismatched-length thumbnails return
    ``(False, 255.0)``.
    """
    if not thumb_a or not thumb_b or len(thumb_a) != len(thumb_b):
        return False, 255.0
    n = len(thumb_a)
    total_diff = 0
    peak_diff = 0
    for a, b in zip(thumb_a, thumb_b, strict=True):
        diff = a - b if a >= b else b - a
        total_diff += diff
        if diff > peak_diff:
            peak_diff = diff
    mad = total_diff / n
    return (mad <= max_mad and peak_diff <= max_peak_delta, mad)


def perceptual_screens_similar(
    raw_a: bytes,
    raw_b: bytes,
    *,
    width: int = 64,
    height: int = 36,
    crop_top_frac: float = 0.04,
    crop_bottom_frac: float = 0.05,
    max_mad: float = 0.5,
    max_peak_delta: int = 14,
    fullres_pixel_delta: int = 48,
    max_caret_width: int = 2,
    max_caret_height: int = 36,
) -> tuple[bool, float]:
    """Determine whether two raw screenshots show an unchanged screen state.

    Combines four safeguards in cost order:

    1. **Exact source dimension parity** via
       :func:`perceptual_screen_thumbnail_with_size` so uniform-canvas window
       resizes never falsely match.
    2. **Exact clock-masked pixel fast path** via
       :func:`clock_masked_screen_digest` so top/bottom OS bar clock ticks
       resolve immediately with ``mad == 0.0`` and zero false positives.
    3. **64x36 thumbnail gate** via :func:`perceptual_frames_similar` rejecting
       buttons, toggles, checkboxes, borders, multi-char text, dialogs, tabs,
       and scrolls in microseconds.
    4. **Sub-cell single-glyph guard** (only when stages 1-3 say similar yet
       workspace pixels differ): runs a C-level full-resolution cropped
       grayscale ``ImageChops.difference`` thresholded at ``fullres_pixel_delta``
       (default 48, above JPEG q=78 ringing) and accepts ONLY an empty diff
       (pure codec jitter) or a razor-thin vertical text caret
       (``bbox_w <= max_caret_width and bbox_h <= max_caret_height``). Every
       real single-character edit (typing ``1`` or incrementing ``1 -> 2``
       through ``24 -> 25`` in 14pt text) spans ``>= 4 px`` wide and returns
       ``False``.
    """
    sig_a = perceptual_screen_thumbnail_with_size(
        raw_a,
        width=width,
        height=height,
        crop_top_frac=crop_top_frac,
        crop_bottom_frac=crop_bottom_frac,
    )
    if sig_a is None:
        return False, 255.0
    sig_b = perceptual_screen_thumbnail_with_size(
        raw_b,
        width=width,
        height=height,
        crop_top_frac=crop_top_frac,
        crop_bottom_frac=crop_bottom_frac,
    )
    if sig_b is None:
        return False, 255.0
    if (sig_a[0], sig_a[1]) != (sig_b[0], sig_b[1]):
        return False, 255.0

    digest_a = clock_masked_screen_digest(
        raw_a, crop_top_frac=crop_top_frac, crop_bottom_frac=crop_bottom_frac
    )
    if digest_a is not None:
        digest_b = clock_masked_screen_digest(
            raw_b, crop_top_frac=crop_top_frac, crop_bottom_frac=crop_bottom_frac
        )
        if digest_b is not None and digest_a == digest_b:
            return True, 0.0

    similar, mad = perceptual_frames_similar(
        sig_a[2], sig_b[2], max_mad=max_mad, max_peak_delta=max_peak_delta
    )
    small_screen_caret_candidate = False
    if not similar:
        # On sub-720p captures (e.g. 640x360), each 64x36 cell covers 4x fewer
        # pixels so a 1-px vertical caret reaches a higher per-cell delta (~24)
        # than on 1280x720 (~12). Allow Stage 2's full-res pixel bbox to verify
        # whether the change is strictly a 1-2px caret (requiring bbox != None
        # so low-contrast pastel edits below fullres_pixel_delta stay False).
        src_w = sig_a[0]
        if mad <= max_mad and src_w < 1280:
            scaled_peak = max(max_peak_delta, round(max_peak_delta * (1280 / max(src_w, 320))))
            if perceptual_frames_similar(
                sig_a[2], sig_b[2], max_mad=max_mad, max_peak_delta=scaled_peak
            )[0]:
                small_screen_caret_candidate = True
        if not small_screen_caret_candidate:
            return False, mad

    image_module = _resolve_pillow_image_module()
    if image_module is None:
        return False, 255.0
    try:
        from PIL import ImageChops

        top_frac = max(0.0, float(crop_top_frac))
        bottom_frac = max(0.0, float(crop_bottom_frac))
        with (
            image_module.open(io.BytesIO(raw_a)) as img_a,
            image_module.open(io.BytesIO(raw_b)) as img_b,
        ):
            w_a, h_a = img_a.size
            if (w_a, h_a) != img_b.size or w_a <= 0 or h_a <= 0 or w_a * h_a > IMAGE_MAX_PIXELS:
                return False, 255.0
            top, bottom = _crop_vertical_bounds(h_a, top_frac, bottom_frac)
            crop_a = img_a.crop((0, top, w_a, bottom)) if (top > 0 or bottom < h_a) else img_a
            crop_b = img_b.crop((0, top, w_a, bottom)) if (top > 0 or bottom < h_a) else img_b
            gray_a: Any = None
            gray_b: Any = None
            diff_img: Any = None
            mask_img: Any = None
            try:
                gray_a = crop_a if crop_a.mode == "L" else crop_a.convert("L")
                gray_b = crop_b if crop_b.mode == "L" else crop_b.convert("L")
                diff_img = ImageChops.difference(gray_a, gray_b)
                lut = [0 if i < fullres_pixel_delta else 255 for i in range(256)]
                mask_img = diff_img.point(lut)
                bbox = mask_img.getbbox()
            finally:
                if mask_img is not None:
                    mask_img.close()
                if diff_img is not None:
                    diff_img.close()
                if gray_a is not None and gray_a is not crop_a:
                    gray_a.close()
                if gray_b is not None and gray_b is not crop_b:
                    gray_b.close()
                if crop_a is not img_a:
                    crop_a.close()
                if crop_b is not img_b:
                    crop_b.close()
    except Exception:  # noqa: BLE001 — fail closed so real changes are never elided
        return False, 255.0

    if bbox is None:
        return (not small_screen_caret_candidate), mad
    bw = int(bbox[2] - bbox[0])
    bh = int(bbox[3] - bbox[1])
    if bw <= max_caret_width and bh <= max_caret_height:
        return True, mad
    return False, mad


#: Maximum allowed ``sheet_pixels / individual_wire_pixels`` ratio for a
#: contact sheet; prevents tiny thumbnails or narrow grids from inflating total
#: billed vision pixels relative to sending tiles individually.
CONTACT_SHEET_MAX_AREA_RATIO = 0.85


def compose_contact_sheet(
    tiles: Sequence[tuple[bytes, str, int, int]],
    *,
    max_edge: int = 1024,
    max_pixels: int = IMAGE_MAX_PIXELS,
    png_compress_min_bytes: int = PNG_WIRE_COMPRESS_MIN_BYTES,
    individual_max_edge: int | None = None,
    require_area_savings: bool = True,
) -> tuple[bytes, str, tuple[int, int]] | None:
    """Compose 2..6 decoded images into one tight, non-upscaling labeled contact sheet.

    Shared by ``tools/eval.py`` (``show_image`` batch tiling) and
    ``harness/loop.py`` (multi-image ``read`` batch auto-tiling). Runs off the
    event loop via ``asyncio.to_thread`` and returns ``(payload, wire_mime,
    (width, height))`` or ``None`` if Pillow is unavailable, any tile fails to
    decode, or (when ``require_area_savings=True``) the sheet would not reduce
    total billed pixel area below :data:`CONTACT_SHEET_MAX_AREA_RATIO`.
    """
    if not tiles:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:  # noqa: BLE001 — clean fallback to individual images
        return None

    decoded: list[tuple[Any, str]] = []
    try:
        for raw, caption, _orig_w, _orig_h in tiles:
            with Image.open(io.BytesIO(raw)) as opened:
                w, h = opened.size
                if w <= 0 or h <= 0 or w * h > max_pixels:
                    return None
                if opened.mode in ("RGBA", "LA", "PA", "RGBa") or (
                    opened.mode == "P" and "transparency" in opened.info
                ):
                    rgba = opened.convert("RGBA")
                    flat = Image.new("RGB", rgba.size, (255, 255, 255))
                    flat.paste(rgba, mask=rgba.getchannel("A"))
                    img = flat
                elif opened.mode != "RGB":
                    img = opened.convert("RGB")
                else:
                    img = opened.copy()
                decoded.append((img, caption))

        n = len(decoded)
        if n == 1:
            cols, rows = 1, 1
        elif n == 2:
            cols, rows = 2, 1
        elif n == 3:
            # Avoid 2x2's 25% blank quadrant: use 1x3 for ultra-wide banners, 3x1 otherwise.
            all_ultrawide = all(img.width / max(1, img.height) > 2.5 for img, _ in decoded)
            cols, rows = (1, 3) if all_ultrawide else (3, 1)
        elif n == 4:
            cols, rows = 2, 2
        elif n <= 6:
            cols, rows = 3, 2
        else:
            cols = 3
            rows = (n + cols - 1) // cols

        pad = 8
        header_h = 20
        max_cell_w = max(64, (max_edge - pad * (cols + 1)) // cols)
        max_tile_w = max(img.width for img, _ in decoded)
        # Never expand the canvas wider than the widest source tile.
        cell_w = max(1, min(max_cell_w, max_tile_w))
        max_row_cell_h = max(64, (max_edge - pad * (rows + 1) - rows * header_h) // rows)

        # Precompute exact non-upscaling resized dimensions per tile and tight per-row heights.
        scaled_sizes: list[tuple[int, int]] = []
        for img, _cap in decoded:
            scale = min(cell_w / max(1, img.width), max_row_cell_h / max(1, img.height), 1.0)
            scaled_sizes.append(
                (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale))))
            )
        row_heights: list[int] = []
        for r in range(rows):
            row_slice = scaled_sizes[r * cols : (r + 1) * cols]
            row_heights.append(max((h for _w, h in row_slice), default=64))

        row_y_offsets: list[int] = []
        y_cursor = pad
        for rh in row_heights:
            row_y_offsets.append(y_cursor)
            y_cursor += rh + header_h + pad

        sheet_w = cols * cell_w + (cols + 1) * pad
        sheet_h = sum(rh + header_h for rh in row_heights) + (rows + 1) * pad
        sheet = Image.new("RGB", (sheet_w, sheet_h), (244, 246, 248))
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()
        max_label_chars = min(52, max(12, (cell_w - 12) // 6))

        for idx, (img, caption) in enumerate(decoded):
            r = idx // cols
            c = idx % cols
            x0 = pad + c * (cell_w + pad)
            y0 = row_y_offsets[r]
            cell_h = row_heights[r]
            new_w, new_h = scaled_sizes[idx]
            draw.rectangle(
                [x0 - 1, y0 - 1, x0 + cell_w, y0 + header_h + cell_h],
                fill=(255, 255, 255),
                outline=(196, 202, 210),
                width=1,
            )
            draw.rectangle(
                [x0, y0, x0 + cell_w - 1, y0 + header_h - 1],
                fill=(32, 39, 51),
            )
            label_text = f"[{idx + 1}] {caption}" if caption else f"[{idx + 1}]"
            if len(label_text) > max_label_chars:
                label_text = label_text[: max(1, max_label_chars - 3)].rstrip() + "..."
            draw.text((x0 + 6, y0 + 4), label_text, fill=(248, 250, 252), font=font)

            resized = (
                img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                if (new_w, new_h) != img.size
                else img
            )
            px = x0 + (cell_w - new_w) // 2
            py = y0 + header_h + (cell_h - new_h) // 2
            sheet.paste(resized, (px, py))

        if max(sheet.size) > max_edge:
            scale = max_edge / max(sheet.size)
            sheet = sheet.resize(
                (max(1, int(round(sheet.width * scale))), max(1, int(round(sheet.height * scale)))),
                Image.Resampling.LANCZOS,
            )

        out_w, out_h = sheet.size
        if require_area_savings:
            orig_wire_px = 0
            for img, _cap in decoded:
                iw, ih = img.width, img.height
                if individual_max_edge and max(iw, ih) > individual_max_edge:
                    s = individual_max_edge / max(iw, ih)
                    iw = max(1, int(round(iw * s)))
                    ih = max(1, int(round(ih * s)))
                orig_wire_px += iw * ih
            if orig_wire_px > 0 and (out_w * out_h) >= int(
                orig_wire_px * CONTACT_SHEET_MAX_AREA_RATIO
            ):
                return None

        buf = io.BytesIO()
        sheet.save(buf, format="PNG", optimize=True)
        payload = buf.getvalue()
        wire_mime = "image/png"
        if len(payload) >= png_compress_min_bytes:
            jpeg_bytes = maybe_compress_opaque_png_to_jpeg(payload, max_pixels=max_pixels)
            if jpeg_bytes is not None:
                payload = jpeg_bytes
                wire_mime = "image/jpeg"
        return payload, wire_mime, (out_w, out_h)
    except Exception:  # noqa: BLE001 — degrade cleanly to individual blocks
        return None
    finally:
        for img, _cap in decoded:
            with contextlib.suppress(Exception):
                img.close()
