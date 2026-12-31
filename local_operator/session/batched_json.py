"""One large JSON document, written and read in batches that give the GIL back.

WHY. ``json.loads`` and ``json.dumps`` hold the GIL for the whole call. A long
session's transcript index is a single document of up to 154 MB (measured), so
one cold read or one compaction stopped every other thread, the event loop
included, for the length of that call: seconds on a busy Mac. Between two calls
the interpreter can hand the GIL over, so the same work in small calls costs a
waiting thread one batch instead of the document.

THE FORMAT IS STILL ONE JSON DOCUMENT. The writer puts a raw newline between the
batches of each large section::

    {"version":10,"messages":[
    {...},{...}
    ,{...},{...}
    ],"runs":[],"journal_ranges":{
    "a":[0,10],"b":[10,20]
    }}

JSON allows whitespace there, so every build reads it with a plain
``json.loads``; sessions keep old builds running across an update, and the cache
is shared with them. ``json.dumps`` escapes every newline inside a string, so a
raw newline in the bytes can only be one of these separators. That is what lets
the reader split on it without parsing. A document written without them is one
long line and is parsed in one call, as before.

The batching also keeps memory down: the writer never holds the whole text, and
the reader never holds the whole decompressed document.

Stdlib only, so any import-light store can use it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from itertools import islice
from typing import Any

#: The text one call aims to encode, and so the text one call later decodes. A
#: few milliseconds of GIL each way. One item larger than this is still one call.
BATCH_BYTES = 256 * 1024

#: A line that opens a batched section: ``..."name":[`` or ``..."name":{``.
_OPENS = re.compile(rb'"([A-Za-z0-9_]+)":([\[{])\Z')


def _dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def _batches(value: Iterable[Any], *, mapping: bool) -> Iterator[str]:
    """The comma-joined items of one section, a batch at a time."""
    items = iter(value)
    count = 1
    while batch := list(islice(items, count)):
        text = _dumps(dict(batch) if mapping else batch)[1:-1]
        yield text
        # Items differ in size by 1000x between sections, so the count follows
        # what the last batch came to. It grows in steps: one tiny item says
        # little about the next thousand.
        count = max(1, min(count * 8, count * BATCH_BYTES // max(1, len(text))))


def encode(document: Mapping[str, Any], sections: Iterable[str]) -> Iterator[bytes]:
    """The document's bytes in pieces, with ``sections`` written in batches.

    A batched section is a mapping or any iterable of items; an iterator is
    consumed lazily, so a caller need not build every item's payload up front.
    """
    batched = frozenset(sections)
    lead = "{"
    for key, value in document.items():
        lead += _dumps(key) + ":"
        if key in batched:
            mapping = isinstance(value, Mapping)
            opening, closing = "{}" if mapping else "[]"
            texts = _batches(value.items() if mapping else value, mapping=mapping)
            first = next(texts, None)
            lead += opening
            if first is not None:
                yield f"{lead}\n{first}\n".encode("ascii")
                for text in texts:
                    yield f",{text}\n".encode("ascii")
                lead = ""
            lead += closing + ","
        else:
            lead += _dumps(value) + ","
    yield ((lead[:-1] if lead[-1:] == "," else lead) + "}").encode("ascii")


def encode_compact(value: Any) -> Iterator[str]:
    """``json.dumps(value, separators=(",", ":"))`` as GIL-yielding pieces.

    Concatenating the pieces is byte-identical to that single call (pinned by
    test), which is the spelling ``session.row_clip.wire_json`` emits on the
    SSE wire. The walk stays in Python and every list is written in batches of
    about :data:`BATCH_BYTES` through one C ``json.dumps`` call per batch, so a
    thread waiting for the GIL gets it between batches instead of after the
    whole document. A dict is a handful of keys in the shapes this serves
    (a frame, its payload, a history page); values recurse, never re-encode
    a whole nested subtree in one call.
    """
    if isinstance(value, dict):
        yield "{"
        first = True
        for key, item in value.items():
            if not first:
                yield ","
            first = False
            yield _compact_key(key)
            yield ":"
            yield from encode_compact(item)
        yield "}"
    elif isinstance(value, (list, tuple)):
        yield "["
        yield from _compact_items(value)
        yield "]"
    else:
        yield _dumps(value)


def _compact_key(key: Any) -> str:
    """One object key, quoted exactly as ``json.dumps`` quotes it."""
    if type(key) is str:
        return _dumps(key)
    # ``json.dumps`` turns a non-str key into its string form before quoting;
    # encoding a one-key object applies the identical rule (and raises the same
    # TypeError for an unsupported key type).
    return _dumps({key: None})[1:-6]


def _compact_items(items: Iterable[Any]) -> Iterator[str]:
    """The comma-joined items of a list, one batch at a time (``_batches``' growth)."""
    iterator = iter(items)
    count = 1
    first = True
    while batch := list(islice(iterator, count)):
        text = _dumps(batch)[1:-1]
        if not first:
            yield ","
        first = False
        yield text
        count = max(1, min(count * 8, count * BATCH_BYTES // max(1, len(text))))


def _lines(pieces: Iterable[bytes]) -> Iterator[bytes]:
    """Split on raw newlines, whatever the piece boundaries are."""
    held: list[bytes] = []  # joined once per line: a one-line document stays linear
    for piece in pieces:
        *ended, rest = piece.split(b"\n")
        for part in ended:
            held.append(part)
            yield b"".join(held)
            held.clear()
        held.append(rest)
    yield b"".join(held)


def _loads(text: bytes) -> Any:
    try:
        return json.loads(text)
    except UnicodeDecodeError:
        # Only a document another writer left behind: ``encode`` writes ASCII.
        return json.loads(text.decode("utf-8", errors="replace"))


def decode(pieces: Iterable[bytes]) -> Any:
    """What ``json.loads`` of the joined pieces returns, in the same key order.

    Raises ``ValueError`` for anything that is not such a document.
    """
    outline: list[bytes] = []
    filled: dict[str, Any] = {}
    section: Any = None
    for line in _lines(pieces):
        if section is None or line[:1] in (b"]", b"}"):
            # Outside a section, or its closing line. An item never starts with a
            # closing bracket, so the two cannot be confused.
            section = None
            outline.append(line)
            opens = _OPENS.search(line, max(0, len(line) - 200))
            if opens is not None:
                section = [] if opens[2] == b"[" else {}
                filled[opens[1].decode("ascii")] = section
            continue
        text = line[1:] if line[:1] == b"," else line
        if isinstance(section, dict):
            section.update(_loads(b"{" + text + b"}"))
        else:
            section.extend(_loads(b"[" + text + b"]"))
    document = _loads(b"".join(outline))
    if filled:
        if not isinstance(document, dict) or any(document.get(k) for k in filled):
            raise ValueError("batched sections do not match their document")
        for key, value in filled.items():
            if key not in document:
                raise ValueError(f"batched section {key!r} is not in its document")
            document[key] = value
    return document


def decompress(data: bytes, codec: Any) -> Iterator[bytes]:
    """A zstd file's content in pieces (``codec`` is the zstd module in use).

    Raises ``ValueError`` when the data ends before its last frame does.
    """
    source = (data[at : at + (1 << 20)] for at in range(0, len(data), 1 << 20))
    decoder = codec.ZstdDecompressor()
    while not decoder.eof:
        fed = next(source, b"") if decoder.needs_input else b""
        if decoder.needs_input and not fed:
            raise ValueError("compressed document ends early")
        if piece := decoder.decompress(fed, 1 << 20):
            yield piece
