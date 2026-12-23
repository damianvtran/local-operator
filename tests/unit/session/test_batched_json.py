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
