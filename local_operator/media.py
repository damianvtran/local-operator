"""Image and audio identification and bounded container checks, with no decode.

Pillow IS available at runtime — ``pillow-heif`` is a BASE dependency
(``pyproject.toml`` ``project.dependencies``; the ``[images]`` extra is an
alias kept so hosts can install by name) and it requires ``pillow>=11.1.0``
unconditionally. So this module is not a workaround for a missing library, and
callers that need to RESIZE should decode with Pillow.

What this is for is the question asked far more often than "resize this":
*is this an image, and how big is it*. Answering from the header costs one
short read regardless of file size, cannot be made expensive by a hostile or
corrupt body, and does not pay Pillow's import on a path where nothing is
going to be decoded — the composer asks it on every paste and ``read`` asks it
on every file.

Type is decided by CONTENT, never by extension. A `.png` that is actually HTML
must not be handed to a provider as an image, and a screenshot saved without a
suffix must still work — both arrive routinely from a clipboard.

Audio is identified the same way and for the same reasons (``sniff_audio``).
The STT cascade and the audio door both need to know what a byte string IS
rather than what it claims to be, and a recording's container magic answers
that from the first few bytes — no decoder, no dependency, and no cost that
grows with the file.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

#: What providers accept directly. Deliberately not a superset: a format we can
#: name but they cannot read is worse than an honest refusal, because the
#: failure surfaces as a provider 400 halfway through a turn.
SUPPORTED_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})

#: Audio containers the desktop attachment fetch route may serve under their
#: own content type. Deliberately the sniffer's full OUTPUT set
#: (:func:`sniff_audio`): a stored block was admitted by CONTENT, so serving
#: it as the type its bytes verified as is the honest answer, and anything
#: outside this set still degrades to ``application/octet-stream`` + nosniff.
#: This is NOT the capture allowlist — that is ``stt.audio.AUDIO_MIME_TYPES``,
#: narrower on purpose (only what the surfaces are supposed to produce).
SUPPORTED_AUDIO_MIME_TYPES = frozenset(
    {
        "audio/wav",
        "audio/mpeg",
        "audio/mp4",
        "audio/webm",
        "audio/ogg",
        "audio/flac",
        "audio/aiff",
        "audio/aac",
    }
)

#: Video containers the desktop attachment fetch route may serve under their
#: own content type, for artifacts the output-attachment contract registers.
#: Unlike the image and audio sets there is NO sniffer behind this one: video
#: arrives from a producing tool that already knows what its provider returned,
#: so the set is the contract's closed vocabulary rather than a content-verified
#: output set, and everything outside it still degrades to the fallback. The
#: stakes are also lower by construction — video has no provider-bound path
#: (nothing sends it to a model), so a miss is a renderer's fallback, never a
#: mid-turn 400.
SUPPORTED_VIDEO_MIME_TYPES = frozenset({"video/mp4", "video/webm", "video/quicktime"})

#: Recognised but NOT directly sendable — a caller must transcode first (see
#: ``helpers.convert_heic_to_png_file``). Named here anyway because "I do not
#: know what this is" and "this is an iPhone screenshot you must convert" are
#: different answers, and only the second one tells the caller what to do.
TRANSCODE_IMAGE_MIME_TYPES = frozenset({"image/heic", "image/heif"})

#: Enough bytes for every header this module parses, including a JPEG whose
#: first frame marker sits behind a large EXIF/ICC segment.
_SNIFF_BYTES = 65_536

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_GIF_MAGICS = (b"GIF87a", b"GIF89a")

#: ISO-BMFF brands that mean HEIF-family stills. ``mif1``/``msf1`` are the
#: generic image/sequence brands Apple also emits, so they are included.
_HEIF_BRANDS = frozenset(
    {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs", b"mif1", b"msf1"}
)

#: JPEG frame markers that carry dimensions. SOF4/SOF8/SOF12 (0xC4/0xC8/0xCC)
#: are excluded on purpose: they are DHT/JPG/DAC tables, not frame headers, and
#: reading them as a frame yields nonsense dimensions.
_JPEG_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)

#: ISO-BMFF brands browsers and recorders emit for audio files (``M4A``/``F4A``
#: for Apple tools, the generic ``mp42``/``isom``/``iso2``/``iso6`` family the
#: MediaRecorder implementations write). The container is shared with video, so
#: a brand outside this list is reported as unrecognised rather than guessed:
#: calling an unknown video ``audio/mp4`` would hand the audio door a block the
#: wire then refuses mid-turn.
_MP4_AUDIO_BRANDS = frozenset(
    {b"M4A ", b"M4B ", b"F4A ", b"M4P ", b"mp42", b"isom", b"iso2", b"iso6"}
)

#: EBML magic. WebM/Matroska carries both audio and video; see ``sniff_audio``
#: for why this module still answers ``audio/webm`` for it.
_EBML_MAGIC = b"\x1a\x45\xdf\xa3"


@dataclass(frozen=True)
class ImageInfo:
    """What a header says about an image."""

    mime_type: str
    #: ``None`` when the format was recognised but its dimensions were not
    #: readable from the header. HEIF keeps them in an ``ispe`` box nested
    #: inside ``meta``, which is a container walk rather than a field read, so
    #: it is left to whoever actually decodes the file. Callers must degrade —
    #: the composer drops to a bare ``[Image #N]`` marker — rather than
    #: printing a zero they would be inventing.
    width: int | None = None
    height: int | None = None

    @property
    def sendable(self) -> bool:
        """Can this go to a provider as-is, without transcoding first?"""
        return self.mime_type in SUPPORTED_IMAGE_MIME_TYPES

    @property
    def dimensions(self) -> str:
        """``WxH``, or ``""`` when the header did not carry them."""
        if self.width is None or self.height is None:
            return ""
        return f"{self.width}x{self.height}"


def _png_dimensions(data: bytes) -> tuple[int, int] | None:
    # IHDR is mandated to be the first chunk, so width/height are at a fixed
    # offset: 8 magic + 4 length + 4 type.
    if len(data) < 24:
        return None
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def png_structure_fault(data: bytes, *, verify_crc: bool) -> str | None:
    """Why ``data`` is not a structurally complete PNG, or ``None`` when it is.

    WHY THIS EXISTS. A provider decodes strictly and Pillow does not, so the two
    disagree about damaged files and the disagreement used to end sessions.
    Measured against DeepSeek on 2026-11-11 with 1-token requests: a PNG with
    no ``IEND``, a chunk whose declared length runs past the end of the file,
    or a chunk with a bad CRC is refused as ``unsupported image`` (HTTP 400),
    while Pillow decodes all three happily — it never checks the IDAT CRC and
    stops reading once it has enough rows. The ``read`` tool's verbatim rung
    therefore forwarded such a file unchanged, the block entered the history,
    and the next request failed. Colour type, size and aspect ratio were all
    ACCEPTED in the same matrix (L, LA, P, 1-bit, I;16, RGB, RGBA; 1x1 to
    2100px; 1:100), so structure is the property worth checking, not those.

    Bytes AFTER ``IEND`` are deliberately not a fault: the same matrix showed
    the provider ignores them, and flagging them would rewrite blocks it takes
    as they are (a rewrite is a prompt-cache miss for nothing).

    ``verify_crc`` is a cost switch, not a strictness preference. The
    creation-time bound runs once per image and already pays a full decode, so
    a CRC pass over the same bytes is noise there. The render-time history
    repair runs on every image on every render, where a CRC over a session's
    worth of megabyte screenshots is real CPU; the chunk walk alone is
    O(chunks) and still catches every truncation, which is how damage arrives
    in practice (a file read mid-write, a broken base64 round trip).

    Never raises: callers are a bound that must fall through to a re-encode and
    a history walk that must not fail a render over one block.
    """
    if not data.startswith(_PNG_MAGIC):
        return "not a PNG signature"
    offset = len(_PNG_MAGIC)
    seen_idat = False
    seen_idat_payload = False
    first = True
    while True:
        if offset + 12 > len(data):
            return "truncated: no IEND chunk"
        (length,) = struct.unpack(">I", data[offset : offset + 4])
        kind = data[offset + 4 : offset + 8]
        if not kind.isalpha() or not kind.isascii():
            return f"invalid chunk type at byte {offset}"
        end = offset + 12 + length
        if end > len(data):
            return f"chunk {kind.decode('ascii')} at byte {offset} runs past the end of the file"
        if first and kind != b"IHDR":
            return "first chunk is not IHDR"
        first = False
        if verify_crc:
            (crc,) = struct.unpack(">I", data[end - 4 : end])
            if zlib.crc32(data[offset + 4 : end - 4]) != crc:
                return f"chunk {kind.decode('ascii')} at byte {offset} has a bad CRC"
        if kind == b"IDAT":
            seen_idat = True
            # Empty IDATs can split a valid stream, but cannot supply it alone.
            seen_idat_payload = seen_idat_payload or length > 0
        elif kind == b"IEND":
            if not seen_idat:
                return "no IDAT chunk before IEND"
            return None if seen_idat_payload else "no nonempty IDAT chunk before IEND"
        offset = end


def _gif_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 10:
        return None
    width, height = struct.unpack("<HH", data[6:10])
    return width, height


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """Walk the segment chain to the first start-of-frame.

    JPEG has no fixed dimension offset: the frame header sits behind however
    many APPn/DQT/DRI segments the encoder emitted, and a phone photo's EXIF
    thumbnail alone can be tens of kilobytes.
    """
    index = 2  # past SOI
    end = len(data)
    while index + 3 < end:
        if data[index] != 0xFF:
            # Fill bytes are legal between segments; anything else means the
            # chain is broken and any dimensions we invented would be fiction.
            index += 1
            continue
        marker = data[index + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            index += 2  # standalone markers carry no length
            continue
        if index + 4 > end:
            return None
        length = struct.unpack(">H", data[index + 2 : index + 4])[0]
        if marker in _JPEG_SOF_MARKERS:
            # SOF payload: precision(1) height(2) width(2)
            if index + 9 > end:
                return None
            height, width = struct.unpack(">HH", data[index + 5 : index + 9])
            return width, height
        if length < 2:
            return None
        index += 2 + length
    return None


def _webp_dimensions(data: bytes) -> tuple[int, int] | None:
    """WebP carries three different frame encodings, each with its own header.

    All three are handled because a clipboard hands over whichever the source
    app produced: lossy (VP8), lossless (VP8L), and extended/animated (VP8X).
    """
    if len(data) < 30:
        return None
    chunk = data[12:16]
    if chunk == b"VP8 ":
        # Lossy: 3-byte frame tag, 3-byte sync code, then 14-bit dimensions.
        if data[23:26] != b"\x9d\x01\x2a":
            return None
        width, height = struct.unpack("<HH", data[26:30])
        return width & 0x3FFF, height & 0x3FFF
    if chunk == b"VP8L":
        # Lossless: 1-byte signature then 14+14 bits packed little-endian.
        if data[20] != 0x2F:
            return None
        bits = struct.unpack("<I", data[21:25])[0]
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8X":
        # Extended: canvas size as two 24-bit little-endian values, minus one.
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return width, height
    return None


def sniff_image(data: bytes) -> ImageInfo | None:
    """Identify ``data`` as an image, or return ``None``.

    ``None`` means "do not treat this as an image", and covers both "not an
    image at all" and "a format whose header we could not parse". Those are
    deliberately the same answer: shipping an image block we could not verify
    is how a provider 400 gets into the conversation history — where, until the
    session layer learned to recover from it, it stayed forever.

    A recognised format with UNREADABLE dimensions is a different answer again,
    and returns an :class:`ImageInfo` with ``width``/``height`` of ``None``:
    the caller can still send it, it just cannot label it.
    """
    if data.startswith(_PNG_MAGIC):
        size = _png_dimensions(data)
        return ImageInfo("image/png", *size) if size else None
    if data.startswith(b"\xff\xd8\xff"):
        size = _jpeg_dimensions(data[:_SNIFF_BYTES])
        return ImageInfo("image/jpeg", *size) if size else None
    if data.startswith(_GIF_MAGICS):
        size = _gif_dimensions(data)
        return ImageInfo("image/gif", *size) if size else None
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        size = _webp_dimensions(data)
        return ImageInfo("image/webp", *size) if size else None
    if data[4:8] == b"ftyp" and data[8:12] in _HEIF_BRANDS:
        # Dimensions live in a `meta`-nested `ispe` box; see ImageInfo.width.
        # `heif`/`mif1` also brand HEIF SEQUENCES, which Pillow will reject on
        # transcode — reported as an image so the caller can say "convert this"
        # rather than the useless "unrecognised file".
        return ImageInfo("image/heic")
    return None


def _jpeg_structure_fault(data: bytes) -> str | None:
    offset = 2  # SOI was checked by the sniffer
    saw_frame = saw_scan = scanning = scan_data = False
    while offset < len(data):
        start = data.find(b"\xff", offset) if scanning else offset
        if start < 0 or data[start] != 0xFF:
            return "missing JPEG marker"
        scan_data |= start > offset
        offset = start + 1
        while offset < len(data) and data[offset] == 0xFF:
            offset += 1
        if offset == len(data):
            break
        marker = data[offset]
        offset += 1
        if scanning and (marker == 0 or 0xD0 <= marker <= 0xD7):
            # Byte stuffing and restart markers are part of the scan, not
            # the next segment. Progressive JPEGs can have multiple scans.
            scan_data |= marker == 0
            continue
        if marker == 0x01:  # TEM has no segment length
            continue
        if scanning:
            if not scan_data:
                return "empty JPEG scan"
            scanning = scan_data = False
            saw_scan = True
        if marker == 0xD9:
            return None if saw_frame and saw_scan else "JPEG has no frame or scan"
        if marker == 0 or 0xD0 <= marker <= 0xD8 or offset + 2 > len(data):
            return "invalid JPEG segment marker"
        (length,) = struct.unpack_from(">H", data, offset)
        if length < 2 or offset + length > len(data):
            return "truncated JPEG segment"
        if marker in _JPEG_SOF_MARKERS:
            if length < 11 or length != 8 + 3 * data[offset + 7]:
                return "invalid JPEG frame header"
            saw_frame = True
        elif marker == 0xDA:
            if not saw_frame or length < 8 or length != 6 + 2 * data[offset + 2]:
                return "invalid JPEG scan header"
            scanning = True
        offset += length
    return "missing JPEG end marker"


def _gif_structure_fault(data: bytes) -> str | None:
    if len(data) < 13:
        return "truncated GIF screen descriptor"
    flags = data[10]
    offset = 13 + (3 << ((flags & 7) + 1) if flags & 0x80 else 0)
    saw_frame = False
    while offset < len(data):
        marker = data[offset]
        offset += 1
        if marker == 0x3B:
            return None if saw_frame else "GIF has no image frame"
        if marker == 0x2C:
            if offset + 9 > len(data) or 0 in struct.unpack_from("<HH", data, offset + 4):
                return "invalid GIF frame descriptor"
            flags = data[offset + 8]
            offset += 9 + (3 << ((flags & 7) + 1) if flags & 0x80 else 0)
            if offset + 1 >= len(data) or not 2 <= data[offset] <= 8 or not data[offset + 1]:
                return "missing GIF image data"
            saw_frame = True
        elif marker != 0x21 or offset >= len(data):
            return "invalid GIF block"
        # Skip the LZW code size (image) or label (extension), then walk the
        # length-prefixed sub-blocks shared by both block types.
        offset += 1
        while offset < len(data) and (size := data[offset]):
            offset += 1 + size
        if offset >= len(data):
            return "truncated GIF sub-block"
        offset += 1
    return "missing GIF trailer"


def _webp_chunks_have_frame(data: bytes, offset: int, end: int, *, top_level: bool) -> bool:
    saw_frame = False
    while offset + 8 <= end:
        kind = data[offset : offset + 4]
        (size,) = struct.unpack_from("<I", data, offset + 4)
        body = offset + 8
        offset = body + size + (size & 1)
        if offset > end:
            return False
        if kind == b"VP8 ":
            if size <= 10 or data[body + 3 : body + 6] != b"\x9d\x01\x2a":
                return False
            saw_frame = True
        elif kind == b"VP8L":
            if size <= 5 or data[body] != 0x2F:
                return False
            saw_frame = True
        elif kind == b"VP8X" and (not top_level or size != 10):
            return False
        elif kind == b"ANMF":
            # An animated WebP stores each image as chunks inside a frame
            # record. Do not allow arbitrarily nested frame records.
            if (
                not top_level
                or size < 16
                or not _webp_chunks_have_frame(data, body + 16, body + size, top_level=False)
            ):
                return False
            saw_frame = True
    return offset == end and saw_frame


def image_structure_fault(data: bytes, info: ImageInfo) -> str | None:
    """Check complete container framing for an image already identified by sniff_image.

    Use on already byte-bounded blobs. This inspects headers, lengths and
    end markers (and PNG CRCs), not decoded pixels: a small compressed file
    may expand into a much larger raster. Valid bytes are never re-encoded.
    """
    if not info.width or not info.height:
        return "missing image dimensions"
    match info.mime_type:
        case "image/png":
            if data[8:12] != b"\x00\x00\x00\x0d":
                return "invalid PNG header length"
            return png_structure_fault(data, verify_crc=True)
        case "image/jpeg":
            return _jpeg_structure_fault(data)
        case "image/gif":
            return _gif_structure_fault(data)
        case "image/webp":
            end = 8 + int.from_bytes(data[4:8], "little")
            if end > len(data) or not _webp_chunks_have_frame(data, 12, end, top_level=True):
                return "invalid WebP container or frame"
            return None
        case _:
            return "unsupported image format"


def sniff_image_file(path: str) -> ImageInfo | None:
    """:func:`sniff_image` against a file, reading only the header.

    Bounded at :data:`_SNIFF_BYTES` so pointing this at a multi-gigabyte file
    costs one short read rather than the file.

    ``None`` for anything unreadable, which has to include the paths that do
    not raise ``OSError``: a NUL byte in the name raises ``ValueError:
    embedded null byte``, which is not an ``OSError`` subclass. Callers reach
    this from a PASTE, where every other malformed input degrades to an
    ordinary text paste — so the one shape that escaped instead took down the
    keystroke with Textual's error screen (review round 17).
    """
    try:
        with open(path, "rb") as handle:
            return sniff_image(handle.read(_SNIFF_BYTES))
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class AudioInfo:
    """What a header says about an audio file."""

    mime_type: str


def _frame_sync_mime(data: bytes) -> str | None:
    """The mime for a bare MPEG-family frame sync, or ``None``.

    MP3 and ADTS AAC share the sync word, so the sync alone cannot tell them
    apart — the two LAYER bits after it can. Zero means this is an ADTS AAC
    stream (which has no MPEG audio layer); otherwise it is MPEG audio, whose
    reserved version pattern means the bytes are not a frame at all.
    """
    if len(data) < 2 or data[0] != 0xFF or (data[1] & 0xE0) != 0xE0:
        return None
    version = (data[1] >> 3) & 0x03
    layer = (data[1] >> 1) & 0x03
    if layer:
        return None if version == 0x01 else "audio/mpeg"
    if len(data) < 3:
        return None
    # ADTS puts the sampling-frequency index in the next byte; its reserved
    # value is the one cross-check that keeps any 0xFF 0xF* pair from reading
    # as audio.
    sampling_index = (data[2] >> 2) & 0x0F
    return None if sampling_index == 0x0F else "audio/aac"


def sniff_audio(data: bytes) -> AudioInfo | None:
    """Identify ``data`` as audio, or return ``None``.

    Mirrors :func:`sniff_image`'s contract: ``None`` means "do not treat this
    as audio" and covers both "not audio at all" and "a container whose
    header did not verify as audio". A caller that ships a block it could not
    verify is how a provider 400 gets into the conversation history, so the
    refusal is the safe answer.

    The reported mime is the FORMAT's, never a wire's: whether OpenAI's
    ``input_audio`` accepts it (wav/mp3 only), Gemini's wider list, or an STT
    endpoint accepts it is a question for admission, and deciding it here
    would be one wire's constraint masquerading as the file's identity.

    WebM/Matroska is reported as ``audio/webm`` even though the container also
    carries video, deliberately: the recording path that reaches this function
    produces audio, and ``None`` here would refuse the browser's own capture
    format. A video passed through an audio door fails at the provider, which
    is where that misclassification can actually be judged.
    """
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return AudioInfo("audio/wav")
    if data.startswith(b"ID3"):
        return AudioInfo("audio/mpeg")
    if data.startswith(b"OggS"):
        return AudioInfo("audio/ogg")
    if data.startswith(b"fLaC"):
        return AudioInfo("audio/flac")
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in _MP4_AUDIO_BRANDS:
        return AudioInfo("audio/mp4")
    if len(data) >= 12 and data.startswith(b"FORM") and data[8:12] in (b"AIFF", b"AIFC"):
        return AudioInfo("audio/aiff")
    if data.startswith(_EBML_MAGIC):
        return AudioInfo("audio/webm")
    frame_sync = _frame_sync_mime(data)
    if frame_sync:
        return AudioInfo(frame_sync)
    return None


def sniff_audio_file(path: str) -> AudioInfo | None:
    """:func:`sniff_audio` against a file, reading only the header.

    The same bounded read and the same ``None``-for-anything-unreadable
    contract as :func:`sniff_image_file`, NUL byte in the name included.
    """
    try:
        with open(path, "rb") as handle:
            return sniff_audio(handle.read(_SNIFF_BYTES))
    except (OSError, ValueError):
        return None
