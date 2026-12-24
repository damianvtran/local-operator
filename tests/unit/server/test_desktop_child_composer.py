"""The desktop child reader's COMPOSER routes (docs/SUBAGENT_COMPOSER.md §3.6).

Five routes, one bridge: ``POST …/children/{id}/{messages,model,recall,pause}``
and ``GET …/children/{id}/status`` each hand the body to ONE control op on the
parent runtime. The remote is replaced below the route (``bridge.remote``), so
these cells pin the HTTP contract — body shape, receipt shape, the typed
refusals' statuses and ``code``/``resumable`` fields, and the receipt journal's
at-most-once claim — while ``test_operator_input`` pins what the owner does
with the frame.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, cast

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.model.configure import build_model_spec
from local_operator.model.registry import get_model_info
from local_operator.server.routes import capabilities, desktop_sessions
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.session.errors import AttachmentMissing, ChildInputRefused
from tests.unit.harness.test_operator_input import wire as wire_composer_child

TOKEN = "child-composer-token"
REQ = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
REQ2 = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
REQ3 = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"


class ComposerRemote(SimpleNamespace):
    """A remote whose five child ops record their calls and answer the contract's acks.

    Everything else answers an inert coroutine (``refresh_watch``,
    ``prepare_peer_images`` is the bridge's own), so the test is not revisited
    each time the bridge touches one more member of the remote's surface.
    """

    def __init__(self) -> None:
        super().__init__(is_cold=False, frontend_state=SimpleNamespace(epoch="epoch-1"))
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        async def inert(*_args: object, **_kwargs: object) -> None:
            return None

        return inert

    async def admit_child_input(self, job_id: str, text: str, **fields: Any) -> dict[str, Any]:
        self.calls.append(("child_input", (job_id, text), fields))
        if job_id == "settled":
            if not fields.get("resume"):
                raise ChildInputRefused("child_not_live", job_id=job_id, resumable=True)
            return {
                "detail": "resumed worker as job fresh1",
                "job_id": "fresh1",
                "outcome": "resumed",
                "resumed_from": job_id,
            }
        if job_id == "nope":
            raise ChildInputRefused("unknown_job", job_id=job_id)
        if job_id == "bashjob":
            raise ChildInputRefused("foreign_job", job_id=job_id)
        if fields.get("files"):
            raise AttachmentMissing(filename=str(fields["files"][0].get("name") or "the file"))
        return {"detail": "steer injected", "job_id": job_id, "outcome": "injected"}

    async def child_set_model(self, job_id: str, **fields: Any) -> dict[str, Any]:
        self.calls.append(("child_set_model", (job_id,), fields))
        if job_id == "settled":
            raise ChildInputRefused("child_not_live", job_id=job_id, resumable=True)
        return {
            "detail": "model switched",
            "model_label": "anthropic/opus-5-5",
            "effort": "high",
            "effort_choices": ["low", "medium", "high"],
        }

    async def child_recall(self, job_id: str, command_id: str) -> bool:
        self.calls.append(("child_recall", (job_id, command_id), {}))
        return command_id == REQ

    async def child_pause(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        self.calls.append(("child_pause", (job_id,), {"reason": reason}))
        return {"detail": "paused", "job_id": job_id, "outcome": "paused"}

    async def child_status(self, job_id: str) -> dict[str, Any]:
        self.calls.append(("child_status", (job_id,), {}))
        if job_id == "nope":
            raise ChildInputRefused("unknown_job", job_id=job_id)
        return {
            "job_id": job_id,
            "status": "running",
            "live": True,
            "paused": False,
            "resumable": False,
            "streaming": True,
            "queued_steers": 1,
            "input_ready": True,
            "model": {
                "provider": "anthropic",
                "model_id": "fable-5.2",
                "label": "anthropic/fable-5.2",
                "requested_label": "",
            },
            "selected_model": {
                "provider": "anthropic",
                "model_id": "fable-5.2",
                "label": "anthropic/fable-5.2",
            },
            "effort": "medium",
            "effort_choices": ["low", "medium", "high"],
            "audio_capable": False,
            "session_id": "abcdef012345",
            "label": "worker",
        }


@pytest_asyncio.fixture
async def desktop(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(desktop_sessions.router)
    app.include_router(capabilities.router)
    sid = await pool.create(str(tmp_path))
    remote = ComposerRemote()
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            async with pool.session(sid) as bridge:
                bridge.remote = cast(Any, remote)
                yield client, sid, remote
    finally:
        await pool.close()


def _url(sid: str, child: str, leaf: str) -> str:
    return f"/v1/desktop/sessions/{sid}/children/{child}/{leaf}"


@pytest.mark.asyncio
async def test_the_capability_is_advertised(desktop) -> None:
    client, _sid, _remote = desktop
    features = (await client.get("/v1/capabilities")).json()["result"]["features"]
    assert features["subagent_messaging"] == 1
    # Beside, never instead of, the reader's existing gates.
    assert features["subagent_trajectory"] == 1 and features["subagent_transcript"] == 1


@pytest.mark.asyncio
async def test_messages_carries_the_prompt_body_and_answers_the_contract_ack(desktop) -> None:
    client, sid, remote = desktop
    response = await client.post(
        _url(sid, "j1", "messages"),
        json={
            "request_id": REQ,
            "text": "fix the tests",
            "mode": "prompt",
            "delivery": "queue",
            "input_mode": "dictated",
            "files": [],
            "images": [],
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {
        "status": "admitted",
        "command_id": REQ,
        "job_id": "j1",
        "outcome": "injected",
        "resumed_from": None,
        "detail": "steer injected",
    }
    name, (job_id, text), fields = remote.calls[-1]
    assert (name, job_id, text) == ("child_input", "j1", "fix the tests")
    # ``mode`` is ignored (a live child is always mid-turn); ``delivery`` is the
    # whole vocabulary and the silent input metadata rides as on ``/messages``.
    assert fields["delivery"] == "queue" and fields["input_mode"] == "dictated"
    assert fields["command_id"] == REQ and fields["resume"] is False

    # The receipt journal is the prompt route's: a same-id retry with the same
    # body is answered from the first admission, never steering the child twice.
    retry = await client.post(
        _url(sid, "j1", "messages"),
        json={
            "request_id": REQ,
            "text": "fix the tests",
            "mode": "prompt",
            "delivery": "queue",
            "input_mode": "dictated",
            "files": [],
            "images": [],
        },
    )
    assert retry.status_code == 200, retry.text
    assert retry.json()["result"]["job_id"] == "j1"
    assert len([c for c in remote.calls if c[0] == "child_input"]) == 1


@pytest.mark.asyncio
async def test_a_settled_child_needs_an_explicit_resume(desktop) -> None:
    client, sid, remote = desktop
    refused = await client.post(
        _url(sid, "settled", "messages"), json={"request_id": REQ, "text": "carry on"}
    )
    assert refused.status_code == 409, refused.text
    detail = refused.json()["detail"]
    assert detail["code"] == "child_not_live" and detail["resumable"] is True

    resumed = await client.post(
        _url(sid, "settled", "messages"),
        json={"request_id": REQ2, "text": "carry on", "resume": True, "model": "inherit"},
    )
    assert resumed.status_code == 200, resumed.text
    result = resumed.json()["result"]
    assert result["outcome"] == "resumed"
    assert result["job_id"] == "fresh1" and result["resumed_from"] == "settled"
    assert remote.calls[-1][2]["model"] == "inherit" and remote.calls[-1][2]["resume"] is True


@pytest.mark.asyncio
async def test_unknown_foreign_and_missing_attachment_refusals(desktop) -> None:
    # One request id per send: the receipt journal is the prompt route's, so a
    # refused claim keeps its id and a DIFFERENT body under it is a 409 conflict
    # (``desktop_receipts._run``) — the at-most-once rule, not a defect.
    client, sid, _remote = desktop
    unknown = await client.post(
        _url(sid, "nope", "messages"), json={"request_id": REQ, "text": "hi"}
    )
    assert unknown.status_code == 404 and unknown.json()["detail"]["code"] == "unknown_job"
    foreign = await client.post(
        _url(sid, "bashjob", "messages"), json={"request_id": REQ2, "text": "hi"}
    )
    assert foreign.status_code == 404 and foreign.json()["detail"]["code"] == "foreign_job"
    missing = await client.post(
        _url(sid, "j1", "messages"),
        json={
            "request_id": REQ3,
            "text": "read this",
            "files": [{"digest": "0" * 32, "name": "notes.pdf", "mime_type": "application/pdf"}],
        },
    )
    assert missing.status_code == 409, missing.text
    assert missing.json()["detail"]["code"] == "attachment_missing"
    status_unknown = await client.get(_url(sid, "nope", "status"))
    assert status_unknown.status_code == 404


@pytest.mark.asyncio
async def test_model_recall_pause_and_status_routes(desktop) -> None:
    client, sid, remote = desktop
    model = await client.post(
        _url(sid, "j1", "model"),
        json={"request_id": REQ, "provider": "anthropic", "model_id": "opus-5-5"},
    )
    assert model.status_code == 200, model.text
    assert model.json()["result"]["model_label"] == "anthropic/opus-5-5"
    assert remote.calls[-1] == (
        "child_set_model",
        ("j1",),
        {"provider": "anthropic", "model_id": "opus-5-5", "effort": None},
    )
    half_pair = await client.post(
        _url(sid, "j1", "model"), json={"request_id": REQ, "provider": "anthropic"}
    )
    assert half_pair.status_code == 422
    settled = await client.post(
        _url(sid, "settled", "model"), json={"request_id": REQ, "effort": "high"}
    )
    assert settled.status_code == 409 and settled.json()["detail"]["resumable"] is True

    recalled = await client.post(
        _url(sid, "j1", "recall"), json={"request_id": REQ2, "command_id": REQ}
    )
    assert recalled.status_code == 200 and recalled.json()["result"] == {"recalled": True}
    gone = await client.post(
        _url(sid, "j1", "recall"), json={"request_id": REQ2, "command_id": REQ2}
    )
    assert gone.status_code == 200 and gone.json()["result"] == {"recalled": False}

    paused = await client.post(
        _url(sid, "j1", "pause"), json={"request_id": REQ, "reason": "rethink"}
    )
    assert paused.status_code == 200, paused.text
    assert paused.json()["result"] == {"detail": "paused", "job_id": "j1", "outcome": "paused"}
    assert remote.calls[-1] == ("child_pause", ("j1",), {"reason": "rethink"})

    status = await client.get(_url(sid, "j1", "status"))
    assert status.status_code == 200, status.text
    result = status.json()["result"]
    assert result["effort_choices"] == ["low", "medium", "high"]
    assert result["model"]["label"] == "anthropic/fable-5.2" and result["queued_steers"] == 1
    assert "display_name" not in result["model"]  # older-runtime payloads still pass through
    assert result["selected_model"] == {
        "provider": "anthropic",
        "model_id": "fable-5.2",
        "label": "anthropic/fable-5.2",
    }


@pytest.mark.asyncio
async def test_status_reads_the_resolved_child_model_through_the_desktop_route(
    desktop, tmp_path, monkeypatch
) -> None:
    client, sid, remote = desktop
    comms, jobs, child, _parent = wire_composer_child(tmp_path)
    jobs.add("bashjob")  # known to the ledger, but not a child of this composer
    provider, model_id = "google-vertex", "gemini-4-neon"
    child.model = build_model_spec(provider, model_id, get_model_info(provider, model_id))

    async def read_status(job_id: str) -> dict[str, Any]:
        return comms.child_status(job_id)

    # Stand in only for the remote transport: keep both the producer and the
    # HTTP route's response-model serialization on this path.
    monkeypatch.setattr(remote, "child_status", read_status)
    response = await client.get(_url(sid, "j1", "status"))
    assert response.status_code == 200, response.text
    assert response.json()["result"]["model"] == {
        "provider": provider,
        "model_id": model_id,
        "label": "google-vertex/gemini-4-neon",
        "requested_label": "",
        "display_name": "Vertex Gemini 4 Neon",
    }
    # Nothing fell back here, so the SELECTED spec is the same spec; it may not
    # be when a pinned fallback serves (see ``child_status``).
    assert response.json()["result"]["selected_model"] == {
        "provider": provider,
        "model_id": model_id,
        "label": "google-vertex/gemini-4-neon",
        "display_name": "Vertex Gemini 4 Neon",
    }

    for wrong_id, code in (("bashjob", "foreign_job"), ("nope", "unknown_job")):
        refused = await client.get(_url(sid, wrong_id, "status"))
        assert refused.status_code == 404, refused.text
        assert refused.json()["detail"]["code"] == code


@pytest.mark.asyncio
async def test_the_routes_require_the_desktop_token(desktop) -> None:
    client, sid, _remote = desktop
    response = await client.post(
        _url(sid, "j1", "messages"),
        json={"request_id": REQ, "text": "hi"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert response.status_code in (401, 403)
