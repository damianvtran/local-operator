"""Unit + ASGI tests for ``GET /v1/desktop/sessions/{id}?order_only=1&journal_order=1``."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import TypeAdapter

from local_operator.config import ConfigManager
from local_operator.server import retire
from local_operator.server.models.desktop_sessions import SessionSnapshot
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes import desktop_sessions
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    DesktopSessions,
)
from local_operator.session import index_read_model
from local_operator.session import transcript_index as ti
from local_operator.session.attached import AttachedSession
from local_operator.session.frontend_state import FrontendSessionState
from local_operator.session.spend import SESSION_SPEND_CUSTOM_TYPE
from local_operator.session.temporary import RowProjector

TOKEN = "synthetic-order-only-token"
SID = "abcdef000001"
UNKNOWN_SID = "abcdef000099"
DRAFT_SID = "abcdef000002"


@pytest_asyncio.fixture
async def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    ti._reset_for_tests()
    index_read_model.reset_for_tests()

    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.serve_retiring = False
    app.state.desktop_sessions = DesktopSessions(
        tmp_path,
        retiring=lambda: bool(getattr(app.state, retire.RETIRING_STATE_ATTR, False)),
    )
    app.include_router(desktop_sessions.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, app, tmp_path
    await app.state.desktop_sessions.close()
    ti._reset_for_tests()
    index_read_model.reset_for_tests()


def _write_session_journal(root: Path, sid: str = SID) -> Path:
    """Create a canonical local desktop session directory with two settled turns."""
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "desktop.json").write_text(
        json.dumps({"version": 1, "cwd": str(root)}), encoding="utf-8"
    )
    rows: list[dict[str, Any]] = [
        {
            "id": "u-0",
            "ts": 1_700_000_000.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        },
        {
            "id": "att-start-0",
            "ts": 1_700_000_000.1,
            "type": "custom",
            "payload": {"custom_type": "attention_started", "details": {"token": "t0"}},
        },
        {
            "id": "a-0",
            "ts": 1_700_000_001.0,
            "type": "message",
            "payload": {"role": "assistant", "content": [{"type": "text", "text": "world"}]},
        },
        {
            "id": "att-end-0",
            "ts": 1_700_000_001.5,
            "type": "custom",
            "payload": {
                "custom_type": "completion_attention",
                "details": {"token": "t0", "anchor": "a-0", "kind": "closed"},
            },
        },
        {
            "id": "u-1",
            "ts": 1_700_000_010.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "second"}]},
        },
        {
            "id": "att-start-1",
            "ts": 1_700_000_010.1,
            "type": "custom",
            "payload": {"custom_type": "attention_started", "details": {"token": "t1"}},
        },
        {
            "id": "a-1",
            "ts": 1_700_000_011.0,
            "type": "message",
            "payload": {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
        },
        {
            "id": "att-end-1",
            "ts": 1_700_000_011.5,
            "type": "custom",
            "payload": {
                "custom_type": "completion_attention",
                "details": {"token": "t1", "anchor": "a-1", "kind": "closed"},
            },
        },
    ]
    with (sdir / "transcript.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return sdir


def _build_companion(root: Path, sid: str = SID) -> ti.TranscriptIndex:
    idx = ti.refresh_index(root, sid)
    assert idx is not None
    assert index_read_model.publish(root, sid, idx)
    return idx


@pytest.mark.asyncio
async def test_order_only_companion_fast_path_skips_bridge_and_frontend_sync(
    api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """order_only=1&journal_order=1 resolves order_ids from companion with zero facade work."""
    client, _app, root = api
    _write_session_journal(root, SID)
    idx = _build_companion(root, SID)
    # Drop resident index so the SQLite companion proves it answers alone.
    ti._reset_for_tests()

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("full snapshot path must not run for order_only=1")

    monkeypatch.setattr(AttachedSession, "cold", classmethod(_forbidden))
    monkeypatch.setattr(DesktopSessionBridge, "snapshot", _forbidden)
    monkeypatch.setattr(RowProjector, "info", _forbidden)

    resp = await client.get(
        f"/v1/desktop/sessions/{SID}",
        params=[
            ("journal_order", "1"),
            ("order_only", "1"),
            ("order_ids", "u-0"),
            ("order_ids", "a-1"),
        ],
    )
    assert resp.status_code == 200, resp.text
    raw = resp.json()
    validated = TypeAdapter(CRUDResponse[SessionSnapshot]).validate_python(raw)
    assert validated.result is not None

    snap = raw["result"]
    assert snap["session_id"] == SID
    assert snap["type"] == "snapshot"
    payload = snap["payload"]
    assert payload["temporary"] is None
    assert payload["frontend"]["snapshot"]["session_id"] == SID

    history = payload["history"]
    assert history["entries"] == []
    assert history["has_more"] is False
    assert history["cursor_missing"] is False
    assert history["journal_order_state"] == "ready"
    assert history["journal_generation"] == idx.journal_generation
    assert history["reconcile"] is False
    # Exact 0-based ordinals for u-0 and a-1, plus genuine opener u-1 for a-1.
    assert history["journal_ordinals"]["u-0"] == 0
    assert history["journal_ordinals"]["a-1"] == 6
    assert history["journal_ordinals"]["u-1"] == 4
    assert history["journal_missing_ids"] == []


@pytest.mark.asyncio
async def test_order_only_missing_and_unknown_order_ids(api) -> None:
    """Unknown order_ids are listed in journal_missing_ids, never fabricated."""
    client, _app, root = api
    _write_session_journal(root, SID)
    idx = _build_companion(root, SID)

    # Mix of known and unknown IDs (resident index hot path).
    resp = await client.get(
        f"/v1/desktop/sessions/{SID}",
        params=[
            ("journal_order", "1"),
            ("order_only", "1"),
            ("order_ids", "u-0"),
            ("order_ids", "does-not-exist-1"),
            ("order_ids", "does-not-exist-2"),
        ],
    )
    assert resp.status_code == 200, resp.text
    history = resp.json()["result"]["payload"]["history"]
    assert history["entries"] == []
    assert history["journal_order_state"] == "ready"
    assert history["journal_generation"] == idx.journal_generation
    assert history["journal_ordinals"] == {"u-0": 0}
    assert history["journal_missing_ids"] == ["does-not-exist-1", "does-not-exist-2"]
    assert history["reconcile"] is False

    # Omitted order_ids still returns ready generation + empty ordinals/missing.
    resp_empty = await client.get(
        f"/v1/desktop/sessions/{SID}",
        params={"journal_order": 1, "order_only": 1},
    )
    assert resp_empty.status_code == 200
    history_empty = resp_empty.json()["result"]["payload"]["history"]
    assert history_empty["entries"] == []
    assert history_empty["journal_order_state"] == "ready"
    assert history_empty["journal_generation"] == idx.journal_generation
    assert history_empty["journal_ordinals"] == {}
    assert history_empty["journal_missing_ids"] == []


@pytest.mark.asyncio
async def test_order_only_cold_unindexed_returns_building_and_warms(api) -> None:
    """When neither resident index nor companion exists, answers building and arms refresh."""
    client, _app, root = api
    _write_session_journal(root, SID)

    resp = await client.get(
        f"/v1/desktop/sessions/{SID}",
        params=[("journal_order", "1"), ("order_only", "1"), ("order_ids", "u-0")],
    )
    assert resp.status_code == 200, resp.text
    history = resp.json()["result"]["payload"]["history"]
    assert history["entries"] == []
    assert history["journal_order_state"] == "building"
    assert history["reconcile"] is False
    assert "journal_generation" not in history

    # Wait briefly for background refresh started above to settle, then re-read.
    deadline = asyncio.get_running_loop().time() + 10.0
    while True:
        poll = await client.get(
            f"/v1/desktop/sessions/{SID}",
            params=[("journal_order", "1"), ("order_only", "1"), ("order_ids", "u-0")],
        )
        assert poll.status_code == 200
        h = poll.json()["result"]["payload"]["history"]
        if h["journal_order_state"] == "ready":
            assert h["journal_ordinals"] == {"u-0": 0}
            assert h["journal_missing_ids"] == []
            assert h["journal_generation"]
            break
        assert asyncio.get_running_loop().time() < deadline, h
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_order_only_zero_unchanged_and_invalid_value_returns_422(api) -> None:
    """order_only=0 keeps full snapshot behavior unchanged; order_only=2 returns 422."""
    client, _app, root = api
    _write_session_journal(root, SID)
    _build_companion(root, SID)

    # Invalid order_only values rejected with 422.
    bad_hi = await client.get(
        f"/v1/desktop/sessions/{SID}",
        params={"journal_order": 1, "order_only": 2},
    )
    assert bad_hi.status_code == 422
    bad_lo = await client.get(
        f"/v1/desktop/sessions/{SID}",
        params={"journal_order": 1, "order_only": -1},
    )
    assert bad_lo.status_code == 422

    # order_only=0 matches omitted order_only and serves populated transcript entries.
    default_resp = await client.get(
        f"/v1/desktop/sessions/{SID}",
        params=[("journal_order", "1"), ("order_ids", "u-0")],
    )
    explicit_zero = await client.get(
        f"/v1/desktop/sessions/{SID}",
        params=[("journal_order", "1"), ("order_only", "0"), ("order_ids", "u-0")],
    )
    assert default_resp.status_code == 200, default_resp.text
    assert explicit_zero.status_code == 200, explicit_zero.text
    default_hist = default_resp.json()["result"]["payload"]["history"]
    zero_hist = explicit_zero.json()["result"]["payload"]["history"]
    assert [e["id"] for e in default_hist["entries"]] == [e["id"] for e in zero_hist["entries"]]
    assert len(zero_hist["entries"]) >= 4
    assert zero_hist["journal_order_state"] == "ready"
    assert zero_hist["journal_ordinals"] == default_hist["journal_ordinals"]


@pytest.mark.asyncio
async def test_order_only_errors_draft_and_resident_bridge_metadata(
    api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown/malformed IDs return 404, retiring returns 503, drafts answer unavailable."""
    client, app, root = api

    # Unknown session -> 404.
    not_found = await client.get(
        f"/v1/desktop/sessions/{UNKNOWN_SID}",
        params={"journal_order": 1, "order_only": 1},
    )
    assert not_found.status_code == 404

    # Malformed session -> 404.
    malformed = await client.get(
        "/v1/desktop/sessions/not-a-valid-hex-id",
        params={"journal_order": 1, "order_only": 1},
    )
    assert malformed.status_code == 404

    # Retiring daemon on an existing session -> 503.
    _write_session_journal(root, SID)
    _build_companion(root, SID)
    app.state.serve_retiring = True
    retiring_resp = await client.get(
        f"/v1/desktop/sessions/{SID}",
        params={"journal_order": 1, "order_only": 1},
    )
    assert retiring_resp.status_code == 503
    app.state.serve_retiring = False

    # Resident bridge metadata (epoch/seq/cold) preserved without calling bridge.snapshot.
    pool: DesktopSessions = app.state.desktop_sessions
    bridge = DesktopSessionBridge(root, SID, str(root))
    bridge.epoch = "live-epoch-7"
    bridge.sequence = 42
    remote = AttachedSession(
        config_dir=root,
        session_id=SID,
        takeover_factory=lambda *a, **k: None,
        surface="desktop",
    )
    remote._install_frontend(
        FrontendSessionState(session_id=SID, epoch="live-epoch-7", cwd=str(root))
    )
    bridge.remote = remote
    pool.bridges[SID] = bridge

    def _no_snapshot(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("bridge.snapshot must not run for order_only=1")

    monkeypatch.setattr(bridge, "snapshot", _no_snapshot)
    resp = await client.get(
        f"/v1/desktop/sessions/{SID}",
        params=[("journal_order", "1"), ("order_only", "1"), ("order_ids", "u-1")],
    )
    assert resp.status_code == 200
    snap = resp.json()["result"]
    assert snap["epoch"] == "live-epoch-7"
    assert snap["seq"] == 42
    assert snap["payload"]["history"]["entries"] == []
    assert snap["payload"]["history"]["journal_ordinals"] == {"u-1": 4}
    pool.bridges.pop(SID, None)


def test_resolve_order_only_history_unit_prefix_append_and_absent_journal(tmp_path: Path) -> None:
    """Unit check: handles absent journal and run-neutral append-prefix companion hits."""
    # Absent transcript -> unavailable, needs_refresh=False.
    absent_hist, needs_refresh = desktop_sessions._resolve_order_only_history(
        tmp_path, DRAFT_SID, ["u-0"]
    )
    assert absent_hist["entries"] == []
    assert absent_hist["journal_order_state"] == "unavailable"
    assert absent_hist["reconcile"] is False
    assert needs_refresh is False

    # Companion + run-neutral custom row appended -> ready via prefix_ok=True.
    sdir = _write_session_journal(tmp_path, SID)
    idx = _build_companion(tmp_path, SID)
    ti._reset_for_tests()
    with (sdir / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "id": "spend-tail",
                    "ts": 1_700_000_099.0,
                    "type": "custom",
                    "payload": {
                        "custom_type": SESSION_SPEND_CUSTOM_TYPE,
                        "details": {"version": 1, "micro": 5, "calls": 1, "priced_calls": 1},
                    },
                },
                separators=(",", ":"),
            )
            + "\n"
        )
    hist, needs_refresh = desktop_sessions._resolve_order_only_history(
        tmp_path, SID, ["u-0", "spend-tail", "missing-x"]
    )
    assert needs_refresh is False
    assert hist["entries"] == []
    assert hist["journal_order_state"] == "ready"
    assert hist["journal_generation"] == idx.journal_generation
    assert hist["journal_ordinals"] == {"u-0": 0, "spend-tail": 8}
    assert hist["journal_missing_ids"] == ["missing-x"]
    assert hist["reconcile"] is False
