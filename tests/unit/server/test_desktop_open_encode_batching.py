"""Chunked JSON encode on the open path and the ``/history`` response dump.

WHY (2026-12-31 receipt): live ``desktop-interactions`` rows show the warm
open's ``encode_ms`` (one ``wire_json`` call on the whole snapshot frame) at
p50 11.3 / p90 54.9 ms. ``json.dumps`` holds the GIL for the whole call, so
every other thread in the serve process waits behind it. The fix splits the
same bytes into ~``BATCH_BYTES`` C calls (``batched_json.encode_compact`` for
the SSE snapshot frame; batched ``HistoryEntry`` rows through Pydantic's Rust
serializer for ``/history``), so the GIL is handed over between batches.

These cells pin that the output is BYTE-IDENTICAL to the unchunked encoding on
several shapes -- unicode, control characters, Pydantic's float spelling,
``exclude_if`` omissions -- and that more than one batch is actually emitted.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.testclient import TestClient

from local_operator.server.models.desktop_sessions import HistoryPage
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes import desktop_sessions as routes
from local_operator.session import batched_json
from local_operator.session.row_clip import wire_json


def _snapshot_frame(rows: int = 120) -> dict[str, Any]:
    return {
        "session_id": "sess-batch",
        "epoch": "e1",
        "seq": 7,
        "type": "snapshot",
        "payload": {
            "frontend": {"state_version": 3, "snapshot": {"session_id": "sess-batch"}},
            "history": {
                "entries": [
                    {
                        "id": f"e{i}",
                        "ts": 1700000000.0 + i,
                        "type": "message",
                        "payload": {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "ж😀 " * (i % 4 + 1) + "x" * (i % 50)}
                            ],
                        },
                        "ts_source": "entry",
                    }
                    for i in range(rows)
                ],
                "has_more": False,
            },
            "cold": False,
            "attaching": False,
        },
    }


def _history_answer(rows: int = 80) -> dict[str, Any]:
    return {
        "entries": [
            {
                "id": f"e{i}",
                "ts": None if i % 7 == 0 else 1700000000.123456 + i,
                "type": "message",
                "payload": {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "ж😀\n\t\x01 small 1e-7 " * (i % 3 + 1)}
                    ],
                    "f": 1e-7 if i % 5 == 0 else 0.5,
                },
                "ts_source": "entry" if i % 2 else "unstated",
                "journal_seq": None if i % 3 else i,
                "invocation_start": i % 2 == 0,
                "truncated": None,
            }
            for i in range(rows)
        ],
        "has_more": True,
        "cursor_missing": False,
        "has_newer": None,
        "forked_at": None,
        "journal_generation": None,
        "journal_order_state": "ready",
        "inline_ui": None,
    }


@pytest.mark.parametrize("batch", (1024, 1 << 20))
def test_sse_data_is_byte_identical_to_wire_json_and_uses_multiple_batches(
    monkeypatch: pytest.MonkeyPatch, batch: int
) -> None:
    monkeypatch.setattr(batched_json, "BATCH_BYTES", batch)
    frame = _snapshot_frame()
    expected = "data: " + wire_json(frame) + "\n\n"
    assert routes._sse_data(frame) == expected

    yields = 0
    real = batched_json.encode_compact

    def counting(value: Any):
        nonlocal yields
        for piece in real(value):
            yields += 1
            yield piece

    monkeypatch.setattr(batched_json, "encode_compact", counting)
    assert routes._sse_data(frame) == expected
    assert yields > 2, "the snapshot frame encode did not split into batches"


@pytest.mark.parametrize("rows", (0, 1, 2, 80))
@pytest.mark.parametrize("batch", (1024, 1 << 20))
def test_history_response_encode_is_byte_identical_to_the_pydantic_dump(
    monkeypatch: pytest.MonkeyPatch, rows: int, batch: int
) -> None:
    monkeypatch.setattr(batched_json, "BATCH_BYTES", batch)
    adapter = routes._history_crud_adapter()
    answer = _history_answer(rows)
    envelope = {"status": 200, "message": "Desktop session result.", "result": answer}
    expected = adapter.dump_json(adapter.validate_python(envelope))
    assert routes._encode_crud_json(adapter, answer) == expected

    pieces = routes._batched_crud_json(adapter, adapter.validate_python(envelope))
    if rows == 0:
        assert pieces is None
    else:
        assert pieces is not None
        piece_list = list(pieces)
        assert b"".join(piece_list) == expected
        assert len(piece_list) >= 2


def test_batched_history_encoding_matches_fastapi_default_response_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chunked history encode is byte-identical to FastAPI's own response."""
    monkeypatch.setattr(batched_json, "BATCH_BYTES", 2048)
    answer = _history_answer(60)
    probe = FastAPI()

    @probe.get("/default", response_model=CRUDResponse[HistoryPage])
    def _default() -> Any:
        return routes.reply(answer)

    @probe.get("/direct", response_model=CRUDResponse[HistoryPage])
    def _direct() -> Response:
        raw = routes._encode_crud_json(routes._history_crud_adapter(), answer)
        return Response(content=raw, media_type="application/json")

    client = TestClient(probe)
    assert client.get("/default").content == client.get("/direct").content
