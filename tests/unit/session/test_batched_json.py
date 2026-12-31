"""The batched document is ordinary JSON, and damage in it is refused."""

from __future__ import annotations

import json
from typing import Any

import pytest

from local_operator.session import batched_json

AWKWARD = 'a\nb"},{"c\u2028]}\u00e9'
DOCUMENT: dict[str, Any] = {
    "version": 1,
    "items": [{"id": n, "text": AWKWARD * (n % 5)} for n in range(400)],
    "middle": {"items": [AWKWARD], "n": None},
    "ranges": {f"{AWKWARD}{n}": [n, n + 1] for n in range(400)},
    "empty": [],
    "none": {},
    "end": 1.5,
}
SECTIONS = ("items", "ranges", "empty", "none", "absent")


@pytest.mark.parametrize("batch", (1, 300, 1 << 20))
@pytest.mark.parametrize("piece", (1, 7, 1 << 20))
def test_any_batch_and_piece_size_gives_the_same_document(monkeypatch, batch, piece):
    monkeypatch.setattr(batched_json, "BATCH_BYTES", batch)
    source = {**DOCUMENT, "items": iter(DOCUMENT["items"])}
    body = b"".join(batched_json.encode(source, SECTIONS))
    wanted = json.dumps(DOCUMENT)  # text, so key order counts too
    assert json.dumps(json.loads(body)) == wanted
    pieces = (body[at : at + piece] for at in range(0, len(body), piece))
    assert json.dumps(batched_json.decode(pieces)) == wanted


@pytest.mark.parametrize("sections", (SECTIONS, ()))
def test_a_cut_document_is_refused(sections):
    body = b"".join(batched_json.encode(DOCUMENT, sections))
    lines = [at for at, byte in enumerate(body) if byte == 10]
    for end in {len(body) - 1, len(body) // 2, *lines, *(at + 1 for at in lines)}:
        with pytest.raises(ValueError):
            batched_json.decode([body[:end]])


def test_a_document_of_only_batched_sections(monkeypatch):
    monkeypatch.setattr(batched_json, "BATCH_BYTES", 10)
    document = {"items": [1, 2, 3], "ranges": {"a": 1, "b": 2}}
    assert batched_json.decode(batched_json.encode(document, SECTIONS)) == document
    assert b"".join(batched_json.encode({}, SECTIONS)) == b"{}"


_COMPACT_CASES = [
    {
        "a": "ж😀\n\t\x01\u2028",
        "b": [1, 2.5, -0.0, 1e-7, 1e20, float("inf"), float("nan")],
        "c": None,
        "d": True,
        "e": (1, "x"),
        "f": {},
        "g": [],
    },
    {2: "int", True: "bool", None: "none", 2.5: "float"},
    [{"i": i, "text": "ж" * (i % 7), "v": [1, 2, 3]} for i in range(600)],
    {"payload": {"history": {"entries": [{"id": f"e{i}", "p": "x" * 300} for i in range(500)]}}},
    [],
    {},
    "scalar",
    42,
]


@pytest.mark.parametrize("case", _COMPACT_CASES)
@pytest.mark.parametrize("batch", (1, 128, 4096, 1 << 20))
def test_encode_compact_is_dumps_byte_for_byte(monkeypatch, case, batch):
    monkeypatch.setattr(batched_json, "BATCH_BYTES", batch)
    assert "".join(batched_json.encode_compact(case)) == json.dumps(case, separators=(",", ":"))


@pytest.mark.parametrize("case", _COMPACT_CASES)
def test_encode_compact_matches_wire_json_spelling(case):
    from local_operator.session.row_clip import wire_json, wire_json_chunks

    assert "".join(wire_json_chunks(case)) == wire_json(case)


def test_encode_compact_yields_multiple_pieces_for_a_large_list(monkeypatch):
    monkeypatch.setattr(batched_json, "BATCH_BYTES", 512)
    value = [{"i": i, "text": "x" * 80} for i in range(200)]
    pieces = list(batched_json.encode_compact(value))
    assert len(pieces) > 4
    assert "".join(pieces) == json.dumps(value, separators=(",", ":"))
