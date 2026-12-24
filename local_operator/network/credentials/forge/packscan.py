"""How large a pushed pack becomes, read from the pack itself before git unpacks it.

A pack of a few kilobytes can expand to gigabytes: a delta says "copy that again" in a few
bytes, and ``index-pack`` builds each result in memory. Its own size option counts only the
bytes that arrive. Every object declares its size, so all of them are read here first, with
memory that does not depend on the pack.

The limits are for one push, which holds only what the forge does not have yet. For scale: this
project's whole history is 275,000 objects, 15 GiB expanded, the largest 77 MiB.
"""

from __future__ import annotations

import mmap
import re
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from local_operator.network.credentials.forge.errors import ForgeRefusal

#: More than the 100 MiB GitHub takes for one file.
MAX_OBJECT_BYTES = 128 * 1024 * 1024
MAX_EXPANDED_BYTES = 16 * 1024**3
MAX_OBJECTS = 1_000_000
#: Git writes delta chains at depth 50 by default; 100 leaves a margin for other tools while
#: refusing the 120-deep chains that make checking slow.
MAX_DELTA_DEPTH = 100
#: The whole scan of one pack is also bounded in time; a hostile pack that is merely slow is
#: refused and its job's process group has already ended.
MAX_SCAN_SECONDS = 15.0

_OFS_DELTA, _REF_DELTA = 6, 7
_STEP = 64 * 1024
_VARINT = re.compile(rb"[\x80-\xff]{0,9}[\x00-\x7f]", re.DOTALL)


@dataclass(frozen=True)
class PackInfo:
    """What the scan found: expanded bytes of the uploaded objects, and thin-pack base ids."""

    expanded: int
    bases: frozenset[str]


def check_pack(path: Path, tick: Callable[[], None], *, id_bytes: int = 20) -> PackInfo:
    """Refuse the pack at ``path`` if it would expand too far. ``tick`` may raise to stop."""
    try:
        with open(path, "rb") as handle:
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                return _scan(data, tick, id_bytes)
    except (IndexError, ValueError, zlib.error):
        raise ForgeRefusal("forge_error", "the pushed pack is malformed") from None


def _scan(data: mmap.mmap, tick: Callable[[], None], id_bytes: int) -> PackInfo:
    if data[:4] != b"PACK" or len(data) < 12 + id_bytes:
        raise ValueError("not a pack")
    count = int.from_bytes(data[8:12], "big")
    if count > MAX_OBJECTS:
        raise ForgeRefusal("too_large", f"a push may bring at most {MAX_OBJECTS} objects")
    at, expanded = 12, 0
    deadline = time.monotonic() + MAX_SCAN_SECONDS
    offsets: dict[int, int] = {}
    bases: list[tuple[bool, int | None, bytes | None]] = []
    thin_bases: set[str] = set()

    def bounded() -> None:
        if time.monotonic() > deadline:
            raise ForgeRefusal("forge_error", "checking the pushed pack took too long")
        tick()

    for number in range(count):
        if number % 1024 == 0:
            bounded()
        start_offset = at
        offsets[start_offset] = number
        kind = data[at] >> 4 & 7
        size, at = _varint(data, at, first_bits=4)
        ofs_base: int | None = None
        ref_base: bytes | None = None
        if kind == _OFS_DELTA:
            distance, at = _ofs_distance(data, at)
            ofs_base = start_offset - distance
        elif kind == _REF_DELTA:
            ref_base = bytes(data[at : at + id_bytes])
            at += id_bytes
            thin_bases.add(ref_base.hex())
        elif kind not in (1, 2, 3, 4):
            raise ValueError("unknown object kind")
        bases.append((kind in (_OFS_DELTA, _REF_DELTA), ofs_base, ref_base))
        _check_object(size)
        start, at = _inflate(data, at, size, bounded)
        if kind in (_OFS_DELTA, _REF_DELTA):
            base, used = _varint(start, 0)
            result, _used = _varint(start, used)
            _check_object(base)
            _check_object(result)
            size += result
        expanded += size
        if expanded > MAX_EXPANDED_BYTES:
            raise ForgeRefusal(
                "too_large", f"this push expands to more than {MAX_EXPANDED_BYTES // 1024**3} GiB"
            )
    depths = [0] * count
    for number, (delta, ofs_base, _ref_base) in enumerate(bases):
        if delta and ofs_base is not None:
            base = offsets.get(ofs_base)
            if base is None or base >= number:
                raise ValueError("delta base is not an earlier object")
            depths[number] = depths[base] + 1
            if depths[number] > MAX_DELTA_DEPTH:
                raise ForgeRefusal(
                    "too_large",
                    f"this push has a delta chain deeper than {MAX_DELTA_DEPTH} objects",
                )
    tick()
    return PackInfo(expanded, frozenset(thin_bases))


def _check_object(size: int) -> None:
    if size > MAX_OBJECT_BYTES:
        raise ForgeRefusal(
            "too_large",
            f"one file or object in this push is over {MAX_OBJECT_BYTES // (1024 * 1024)} MiB",
        )


def _ofs_distance(data: mmap.mmap | bytes, at: int) -> tuple[int, int]:
    """Git's OFS_DELTA base distance at ``at``, and where it ends (pack-format)."""
    byte = data[at]
    at += 1
    value = byte & 0x7F
    while byte & 0x80:
        byte = data[at]
        at += 1
        value = ((value + 1) << 7) | (byte & 0x7F)
    return value, at


def _varint(data: mmap.mmap | bytes, at: int, *, first_bits: int = 7) -> tuple[int, int]:
    """Git's little-endian number at ``at``, and where it ends."""
    match = _VARINT.match(data, at)
    if match is None:
        raise ValueError("bad number")
    raw = match[0]
    value, shift = raw[0] & ((1 << first_bits) - 1), first_bits
    for byte in raw[1:]:
        value |= (byte & 0x7F) << shift
        shift += 7
    return value, match.end()


def _inflate(data: mmap.mmap, at: int, size: int, tick: Callable[[], None]) -> tuple[bytes, int]:
    """The first bytes of the object at ``at``, and where its compressed data ends.

    The content must be exactly ``size`` long: the limits above were applied to that number.
    """
    stream = zlib.decompressobj()
    start, seen = b"", 0
    step = min(_STEP, size + 128)  # most objects are tiny, and each step is copied
    while not stream.eof:
        chunk = data[at : at + step]
        if not chunk:
            raise ValueError("the pack ends part-way")
        at += len(chunk)
        step = _STEP
        while True:
            out = stream.decompress(chunk, 1024 * 1024)
            seen += len(out)
            if seen > size:
                raise ValueError("an object is longer than it says")
            if len(start) < 32:
                start += out[:32]
            chunk = stream.unconsumed_tail
            if stream.eof or not chunk:
                break
        if seen > _STEP:
            tick()
    if seen != size:
        raise ValueError("an object is shorter than it says")
    return start, at - len(stream.unused_data)
