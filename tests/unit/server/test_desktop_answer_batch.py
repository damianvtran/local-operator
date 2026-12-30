"""Batch gate answers on the authenticated human desktop surface."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.server.routes import desktop_sessions
from local_operator.session.errors import ApprovalDetailReviewRequired
from tests.unit.server.answer_outcomes import settled_answer

pytestmark = pytest.mark.asyncio


class _PoolStub:
    def __init__(self, remote: Any) -> None:
        self.remote = remote

    @asynccontextmanager
    async def session(self, session_id: str, **_kwargs: Any):
        if session_id == "unknown":
            from fastapi import HTTPException

            raise HTTPException(404, "session not found")
        yield SimpleNamespace(remote=self.remote)


async def _make_client(tmp_path, monkeypatch, remote: Any):
    token = "synthetic-desktop-token-batch"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    for name in list(__import__("os").environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name)
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.desktop_sessions = _PoolStub(remote)
    app.include_router(desktop_sessions.router)
    client = AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {token}"},
    )
    await client.__aenter__()
    return app, client


async def test_batch_answers_resolves_n_gates_with_partial_unknown(tmp_path, monkeypatch):
    parked = {f"gate-{i}": asyncio.get_running_loop().create_future() for i in range(5)}
    calls: list[tuple[str, dict[str, Any]]] = []

    async def answer_gate(request_id: str, **kwargs: Any) -> str:
        calls.append((request_id, dict(kwargs)))
        fut = parked.get(request_id)
        if fut is None:
            raise ValueError("this question is no longer pending")
        if request_id == "gate-3":
            # Simulate an item already answered by another surface (no longer waiting).
            raise RuntimeError("that prompt is no longer waiting")
        fut.set_result(kwargs.get("approved"))
        return "approved" if kwargs.get("approved") else "denied"

    remote = SimpleNamespace(
        frontend_state=SimpleNamespace(epoch="epoch-1"), answer_gate=answer_gate
    )
    _app, client = await _make_client(tmp_path, monkeypatch, remote)
    try:
        resp = await settled_answer(
            _app,
            "s1",
            await client.post(
                "/v1/desktop/sessions/s1/answers/batch",
                json={
                    "epoch": "epoch-1",
                    "request_ids": [f"gate-{i}" for i in range(5)] + ["unknown-gate"],
                    "approved": True,
                },
            ),
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()["result"]
        assert data["epoch"] == "epoch-1"
        assert data["answered"] == 4
        assert len(data["results"]) == 6
        by_id = {r["request_id"]: r for r in data["results"]}
        for i in (0, 1, 2, 4):
            assert by_id[f"gate-{i}"] == {"request_id": f"gate-{i}", "ok": True}
            assert parked[f"gate-{i}"].result() is True
        assert by_id["gate-3"]["ok"] is False and by_id["gate-3"]["status"] == 409
        assert by_id["unknown-gate"]["ok"] is False and by_id["unknown-gate"]["status"] == 409
        # Exact approval arguments only: never ask value/question_index.
        for _rid, kwargs in calls:
            assert kwargs.get("approved") is True
            assert (
                "value" not in kwargs and "question_index" not in kwargs and "ask_id" not in kwargs
            )
    finally:
        await client.__aexit__(None, None, None)


async def test_batch_answers_deny_and_review_refusal_still_pending(tmp_path, monkeypatch):
    calls: list[str] = []

    async def answer_gate(request_id: str, **kwargs: Any) -> str:
        calls.append(request_id)
        if request_id == "review":
            raise ApprovalDetailReviewRequired()
        return "denied"

    remote = SimpleNamespace(frontend_state=SimpleNamespace(epoch="ep-9"), answer_gate=answer_gate)
    _app, client = await _make_client(tmp_path, monkeypatch, remote)
    try:
        resp = await settled_answer(
            _app,
            "s1",
            await client.post(
                "/v1/desktop/sessions/s1/answers/batch",
                json={"epoch": "ep-9", "request_ids": ["a", "review", "b"], "approved": False},
            ),
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()["result"]
        assert data["answered"] == 2
        by_id = {r["request_id"]: r for r in data["results"]}
        assert by_id["review"]["ok"] is False
        assert by_id["review"]["status"] == 422
        assert by_id["review"]["code"] == "approval_detail_review_required"
        assert sorted(calls) == ["a", "b", "review"]
    finally:
        await client.__aexit__(None, None, None)


async def test_batch_answers_epoch_mismatch_409_and_validation(tmp_path, monkeypatch):
    calls: list[str] = []

    async def answer_gate(request_id: str, **_kwargs: Any) -> str:
        calls.append(request_id)
        return "approved"

    remote = SimpleNamespace(
        frontend_state=SimpleNamespace(epoch="current"), answer_gate=answer_gate
    )
    _app, client = await _make_client(tmp_path, monkeypatch, remote)
    try:
        resp = await settled_answer(
            _app,
            "s1",
            await client.post(
                "/v1/desktop/sessions/s1/answers/batch",
                json={"epoch": "stale", "request_ids": ["a", "b"], "approved": True},
            ),
        )
        assert resp.status_code == 409, resp.text
        assert calls == []

        for body in (
            {"epoch": "current", "request_ids": [], "approved": True},
            {"epoch": "current", "request_ids": ["a", "a"], "approved": True},
            {"epoch": "current", "request_ids": [f"r{i}" for i in range(101)], "approved": True},
            {"epoch": "current", "request_ids": ["a"], "approved": True, "force": True},
        ):
            bad = await client.post("/v1/desktop/sessions/s1/answers/batch", json=body)
            assert bad.status_code == 422, (body, bad.status_code, bad.text)
        assert calls == []
    finally:
        await client.__aexit__(None, None, None)


async def test_batch_answers_unauthorized_and_unknown_session(tmp_path, monkeypatch):
    async def answer_gate(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("must not answer without auth")

    remote = SimpleNamespace(frontend_state=SimpleNamespace(epoch="ep"), answer_gate=answer_gate)
    _app, client = await _make_client(tmp_path, monkeypatch, remote)
    try:
        # No bearer token -> refused by real require_desktop dependency.
        async with AsyncClient(
            transport=ASGITransport(app=_app), base_url="http://localhost"
        ) as bare:
            resp = await bare.post(
                "/v1/desktop/sessions/s1/answers/batch",
                json={"epoch": "ep", "request_ids": ["a"], "approved": True},
            )
        assert resp.status_code == 401, resp.text

        missing = await settled_answer(
            _app,
            "unknown",
            await client.post(
                "/v1/desktop/sessions/unknown/answers/batch",
                json={"epoch": "ep", "request_ids": ["a"], "approved": True},
            ),
        )
        assert missing.status_code == 404
    finally:
        await client.__aexit__(None, None, None)
