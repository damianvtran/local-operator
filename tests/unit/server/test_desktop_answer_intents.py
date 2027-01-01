"""Durable answer intents at the real route: accept promptly, apply in order, never lose.

The property under test: a ``POST /v1/desktop/sessions/{id}/answers`` (and
``/answers/batch``) must not block on the OWNER'S session loop. The intent is
fsynced and answered at once (202 when the owner has not acked inside the small
grace), the background applier retries through a busy owner loop until the session
loop acks, a duplicate POST never applies twice, and a terminal refusal is
recorded durably instead of hanging or being dropped.

The pool is the only stub (``remote.answer_gate`` plays the owner's session loop);
the route, the body model, the refusal ladder, the durable store and the applier
are the real ones.
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.server.routes import desktop_answer_intents, desktop_sessions
from local_operator.server.utils.answer_intents import AnswerApplier, BridgeAnswerDriver
from tests.unit.server.answer_outcomes import settled_answer

pytestmark = pytest.mark.asyncio

SID = "0123456789ab"


class _OwnerBusy(ConnectionError):
    """What the facade raises for a lost acknowledgement (``OwnerAckTimeout``)."""

    owner_alive = True


class _Remote:
    """The owner facade double: ``answer_gate`` IS the owner's session loop."""

    def __init__(self) -> None:
        self.frontend_state = SimpleNamespace(epoch="epoch-1")
        self.calls: list[tuple[str, dict[str, Any]]] = []
        #: While set, every gate call parks here: a session loop in a long
        #: synchronous step. ``release`` frees it (and it stays free).
        self.blocked = False
        self.release = asyncio.Event()
        #: Consumed one per call: a delay before answering (a slow attempt).
        self.delays: list[float] = []
        #: The first N calls raise the owner-busy ack timeout (lost ack).
        self.busy_calls = 0
        #: Per-request-id lost-ack counts (a batch item whose ack is lost).
        self.busy_ids: dict[str, int] = {}
        #: When set, every call raises this RuntimeError (gate gone).
        self.refusal = ""
        #: ``(ask_id, decline, revise)`` for the queued-ask door; the first
        #: ``ask_busy`` calls raise the owner-busy ack timeout (lost ack) and
        #: every later call raises ``ask_refusal`` when set (asks log sentence).
        self.ask_calls: list[tuple[str, bool, bool]] = []
        self.ask_busy = 0
        self.ask_refusal = ""

    async def answer_gate(self, request_id: str, **kwargs: Any) -> str:
        self.calls.append((request_id, dict(kwargs)))
        delay = self.delays.pop(0) if self.delays else 0.0
        if delay:
            await asyncio.sleep(delay)
        if self.blocked:
            await self.release.wait()
        if self.busy_ids.get(request_id, 0) > 0:
            self.busy_ids[request_id] -= 1
            raise _OwnerBusy("the owner is busy; the acknowledgement expired")
        if self.busy_calls > 0:
            self.busy_calls -= 1
            raise _OwnerBusy("the owner is busy; the acknowledgement expired")
        if self.refusal:
            raise RuntimeError(self.refusal)
        if request_id.startswith("prv_"):
            return "approved"
        return "approved" if kwargs.get("approved") is True else "answered"

    async def ask_respond(
        self,
        ask_id: str,
        answers: Any = None,
        *,
        decline: bool = False,
        revise: bool = False,
        images: Any = None,
    ) -> str:
        del images
        self.ask_calls.append((ask_id, decline, revise))
        if self.ask_busy > 0:
            self.ask_busy -= 1
            raise _OwnerBusy("the owner is busy; the acknowledgement expired")
        if self.ask_refusal:
            raise RuntimeError(self.ask_refusal)
        if decline:
            return "declined"
        return "revised" if revise else "answered"


class _Pool:
    def __init__(self, remote: _Remote) -> None:
        self.remote = remote
        self.epoch_bumps = 0

    @asynccontextmanager
    async def session(self, session_id: str, **_kwargs: Any):
        if session_id == "unknown":
            raise KeyError(session_id)
        yield SimpleNamespace(remote=self.remote)

    def bump_list_epoch(self) -> None:
        self.epoch_bumps += 1


@asynccontextmanager
async def answer_env(
    tmp_path,
    monkeypatch,
    *,
    schedule: tuple[float, ...] = (0.0, 0.01),
    tail: float = 0.01,
    budget: float = 10.0,
    publish: Any = None,
):
    token = "synthetic-desktop-token-answers"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name)
    remote = _Remote()
    pool = _Pool(remote)
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(desktop_sessions.router)
    app.include_router(desktop_answer_intents.router)
    applier = AnswerApplier(
        tmp_path,
        BridgeAnswerDriver(app),
        publish=publish,
        retry_schedule=schedule,
        retry_tail_s=tail,
        budget=budget,
    )
    app.state.answer_applier = applier
    client = AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {token}"},
    )
    await client.__aenter__()
    try:
        yield client, app, applier, remote, pool
    finally:
        await applier.close()
        await client.__aexit__(None, None, None)


def _gate_body(request_id: str = "gate-1", *, approved: bool = True) -> dict[str, Any]:
    return {"epoch": "epoch-1", "request_id": request_id, "approved": approved}


async def test_a_busy_owner_loop_answers_the_acceptance_promptly_and_applies_once_freed(
    tmp_path, monkeypatch
) -> None:
    """The slow-owner case that used to hold the 17 s budget to a 503."""
    frames: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
    async with answer_env(
        tmp_path, monkeypatch, publish=lambda sid, intent: frames.put_nowait((sid, intent))
    ) as (client, _app, applier, remote, pool):
        remote.blocked = True  # the owner's session loop is in a long sync step

        started = time.perf_counter()
        result = await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body())
        elapsed = time.perf_counter() - started

        assert result.status_code == 202, result.text
        assert elapsed < 0.25, f"the POST waited {elapsed * 1000:.0f} ms on a busy owner"
        accepted = result.json()["result"]
        assert accepted["detail"] == "accepted"
        assert accepted["state"] == "pending"
        assert accepted["replayed"] is False
        intent_id = accepted["intent_id"]
        # DURABLE BEFORE ACCEPTED: the queue is on disk, and the attempt is parked
        # on the owner loop rather than the HTTP request.
        assert applier.store.path(SID).is_file()
        persisted = applier.store.get(SID, intent_id)
        assert persisted is not None and persisted["state"] in {"pending", "applying"}
        # The acceptance is not a promise the background attempt has STARTED:
        # wait for the parked call instead of racing the applier's first step.
        for _ in range(200):
            if remote.calls:
                break
            await asyncio.sleep(0.01)
        assert len(remote.calls) == 1 and remote.calls[0][0] == "gate-1"

        remote.blocked = False
        remote.release.set()
        settled = await applier.wait_settled(SID, intent_id, 3.0)
        assert settled is not None
        assert settled["state"] == "applied"
        assert settled["result"] == {"detail": "approved", "consent_bearing": None}
        assert len(remote.calls) == 1, "the freed owner loop applies the answer exactly once"
        assert pool.epoch_bumps == 1, "the list epoch bumped so the UI reconciles"
        # wait_settled can read the durable row before the worker resumes on
        # the event loop to publish it. Observe that separate delivery directly.
        sid, frame = await asyncio.wait_for(frames.get(), timeout=3.0)
        assert sid == SID and frame["state"] == "applied"
        assert "body" not in frame, "the frame never carries the answer body"


async def test_a_busy_ack_is_retried_until_the_owner_loop_acks(tmp_path, monkeypatch) -> None:
    async with answer_env(tmp_path, monkeypatch) as (client, _app, applier, remote, _pool):
        # Attempt 1 is slow (still inside the owner loop), then fails busy: the
        # POST must not wait for it.
        remote.delays = [0.15]
        remote.busy_calls = 1

        started = time.perf_counter()
        result = await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body())
        elapsed = time.perf_counter() - started
        assert result.status_code == 202, result.text
        assert elapsed < 0.25
        intent_id = result.json()["result"]["intent_id"]

        settled = await applier.wait_settled(SID, intent_id, 5.0)
        assert settled is not None and settled["state"] == "applied"
        assert [call[0] for call in remote.calls] == ["gate-1", "gate-1"]
        assert settled["attempts"] == 2
        assert settled["may_have_landed"] is True


async def test_a_budget_spent_on_a_busy_owner_records_a_terminal_failure(
    tmp_path, monkeypatch
) -> None:
    frames: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
    async with answer_env(
        tmp_path,
        monkeypatch,
        budget=0.2,
        publish=lambda sid, intent: frames.put_nowait((sid, intent)),
    ) as (client, _app, applier, remote, _pool):
        # The first attempt parks in the owner loop past the grace, so the POST
        # answers the ACCEPTANCE; the budget then runs out on the busy owner and
        # the terminal failure is recorded (never a hung request).
        remote.delays = [0.15]
        remote.busy_calls = 10_000
        result = await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body())
        assert result.status_code == 202, result.text
        intent_id = result.json()["result"]["intent_id"]

        settled = await applier.wait_settled(SID, intent_id, 3.0)
        assert settled is not None
        assert settled["state"] == "failed"
        assert settled["error"]["code"] == "runtime_busy"
        assert settled["error"]["retryable"] is False
        assert settled["detail"]["http_status"] == 503
        sid, frame = await asyncio.wait_for(frames.get(), timeout=3.0)
        assert sid == SID and frame["state"] == "failed"


async def test_a_duplicate_post_after_the_receipt_applies_once(tmp_path, monkeypatch) -> None:
    async with answer_env(tmp_path, monkeypatch) as (client, app, applier, remote, pool):
        first = await settled_answer(
            app,
            SID,
            await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body()),
        )
        assert first.status_code == 200, first.text
        assert first.json()["result"] == {"detail": "approved", "consent_bearing": None}

        again = await settled_answer(
            app,
            SID,
            await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body()),
        )
        assert again.status_code == 200, again.text
        assert again.json()["result"] == {"detail": "approved", "consent_bearing": None}
        assert len(remote.calls) == 1, "the retry of the same answer never applies twice"
        assert len(applier.store.list(SID)) == 1
        assert pool.epoch_bumps == 1


async def test_a_duplicate_post_while_pending_replays_the_same_intent(
    tmp_path, monkeypatch
) -> None:
    async with answer_env(tmp_path, monkeypatch) as (client, _app, applier, remote, _pool):
        remote.blocked = True
        first = await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body())
        assert first.status_code == 202, first.text
        intent_id = first.json()["result"]["intent_id"]

        again = await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body())
        assert again.status_code == 202, again.text
        replay = again.json()["result"]
        assert replay["intent_id"] == intent_id
        assert replay["replayed"] is True
        assert len(applier.store.list(SID)) == 1

        remote.blocked = False
        remote.release.set()
        settled = await applier.wait_settled(SID, intent_id, 3.0)
        assert settled is not None and settled["state"] == "applied"
        assert len(remote.calls) == 1


async def test_a_gate_gone_refusal_is_recorded_durably_and_stays_retryable(
    tmp_path, monkeypatch
) -> None:
    async with answer_env(tmp_path, monkeypatch) as (client, app, applier, remote, _pool):
        remote.refusal = "that prompt is no longer waiting"
        result = await settled_answer(
            app,
            SID,
            await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body()),
        )
        assert result.status_code == 409, result.text
        assert result.json()["detail"]["code"] == _wd.question_no_longer_pending().code

        intents = applier.store.list(SID)
        assert len(intents) == 1
        refused = intents[0]
        assert refused["state"] == "failed"
        assert refused["error"]["code"] == _wd.question_no_longer_pending().code
        assert refused["detail"]["http_status"] == 409

        # A FAILED intent does not swallow the next press: the same body again
        # is a new attempt (an accepted card stays answerable after a refusal
        # that left it open) and is recorded as its own failed intent.
        again = await settled_answer(
            app,
            SID,
            await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body()),
        )
        assert again.status_code == 409, again.text
        assert len(remote.calls) == 2
        assert [i["state"] for i in applier.store.list(SID)] == ["failed", "failed"]


async def test_a_gate_gone_after_a_lost_ack_is_recorded_applied(tmp_path, monkeypatch) -> None:
    """The facade's ``_settled_gate_receipt`` rule, carried across attempts."""
    async with answer_env(tmp_path, monkeypatch) as (client, _app, applier, remote, _pool):
        remote.busy_calls = 1
        remote.refusal = "that prompt is no longer waiting"

        result = await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body())
        assert result.status_code in (200, 202), result.text
        intents = applier.store.list(SID)
        assert len(intents) == 1
        settled = await applier.wait_settled(SID, intents[0]["id"], 3.0)
        assert settled is not None
        assert settled["state"] == "applied"
        assert settled["result"] == {"detail": "approved", "consent_bearing": None}
        assert [call[0] for call in remote.calls] == ["gate-1", "gate-1"]


async def test_answers_for_the_same_session_apply_in_acceptance_order(
    tmp_path, monkeypatch
) -> None:
    async with answer_env(tmp_path, monkeypatch) as (client, _app, applier, remote, _pool):
        remote.blocked = True
        first = await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body("gate-1"))
        second = await client.post(
            f"/v1/desktop/sessions/{SID}/answers",
            json={
                "epoch": "epoch-1",
                "request_id": "gate-2",
                "value": "Option B",
                "question_index": 0,
            },
        )
        assert first.status_code == 202 and second.status_code == 202
        second_id = second.json()["result"]["intent_id"]

        remote.blocked = False
        remote.release.set()
        settled = await applier.wait_settled(SID, second_id, 3.0)
        assert settled is not None and settled["state"] == "applied"
        assert [call[0] for call in remote.calls] == ["gate-1", "gate-2"]
        states = [intent["state"] for intent in applier.store.list(SID)]
        assert states == ["applied", "applied"]


async def test_a_batch_is_one_durable_intent_applied_in_order(tmp_path, monkeypatch) -> None:
    async with answer_env(tmp_path, monkeypatch) as (client, _app, applier, remote, _pool):
        remote.blocked = True
        body = {"epoch": "epoch-1", "request_ids": ["a", "b", "c"], "approved": True}
        result = await client.post(f"/v1/desktop/sessions/{SID}/answers/batch", json=body)
        assert result.status_code == 202, result.text
        intent_id = result.json()["result"]["intent_id"]
        intents = applier.store.list(SID)
        assert len(intents) == 1 and intents[0]["kind"] == "batch"

        remote.blocked = False
        remote.release.set()
        settled = await applier.wait_settled(SID, intent_id, 3.0)
        assert settled is not None and settled["state"] == "applied"
        assert [call[0] for call in remote.calls] == ["a", "b", "c"]
        assert settled["result"]["answered"] == 3
        assert [row["request_id"] for row in settled["result"]["results"]] == ["a", "b", "c"]

        replay = await client.post(f"/v1/desktop/sessions/{SID}/answers/batch", json=body)
        assert replay.status_code == 200, replay.text
        assert replay.json()["result"]["answered"] == 3
        assert len(remote.calls) == 3, "the repeated batch is not applied a second time"


async def test_the_happy_path_still_returns_the_synchronous_receipt(tmp_path, monkeypatch) -> None:
    async with answer_env(tmp_path, monkeypatch) as (client, _app, applier, remote, pool):
        # A grace no in-process ack can outlast: pins the SYNCHRONOUS receipt
        # deterministically instead of racing the 75 ms default on a loaded runner.
        monkeypatch.setattr(desktop_sessions, "ANSWER_GRACE_S", 10.0)
        result = await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body())
        assert result.status_code == 200, result.text
        assert result.json() == {
            "status": 200,
            "message": "Desktop session result.",
            "result": {"detail": "approved", "consent_bearing": None},
        }
        assert len(remote.calls) == 1
        assert len(applier.store.list(SID)) == 1
        assert pool.epoch_bumps == 1


async def test_a_sealed_session_is_refused_and_recorded_terminal(tmp_path, monkeypatch) -> None:
    async with answer_env(tmp_path, monkeypatch) as (client, app, applier, remote, _pool):
        monkeypatch.setattr(
            "local_operator.guard.session_scope.is_session_sealed", lambda *_a, **_k: True
        )
        result = await settled_answer(
            app,
            SID,
            await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body()),
        )
        assert result.status_code == 409, result.text
        assert result.json()["detail"]["code"] == "session_guard_sealed"
        assert remote.calls == [], "a sealed session never reaches the owner"
        intents = applier.store.list(SID)
        assert len(intents) == 1 and intents[0]["state"] == "failed"
        assert intents[0]["error"]["code"] == "session_guard_sealed"


async def test_the_answer_intents_route_reads_the_bounded_status(tmp_path, monkeypatch) -> None:
    async with answer_env(tmp_path, monkeypatch) as (client, _app, applier, remote, _pool):
        remote.blocked = True
        result = await client.post(f"/v1/desktop/sessions/{SID}/answers", json=_gate_body())
        assert result.status_code == 202, result.text
        intent_id = result.json()["result"]["intent_id"]

        listed = await client.get("/v1/desktop/answer-intents", params={"session_id": SID})
        assert listed.status_code == 200, listed.text
        rows = listed.json()["result"]["intents"][SID]
        assert [row["id"] for row in rows] == [intent_id]
        assert rows[0]["state"] in {"pending", "applying"}
        assert "body" not in rows[0]

        remote.blocked = False
        remote.release.set()
        await applier.wait_settled(SID, intent_id, 3.0)
        listed = await client.get("/v1/desktop/answer-intents", params={"session_id": SID})
        row = listed.json()["result"]["intents"][SID][0]
        assert row["state"] == "applied"
        assert row["result"] == {"detail": "approved", "consent_bearing": None}


async def test_a_busy_owner_batch_retries_and_applies_each_item_once(tmp_path, monkeypatch) -> None:
    """M1: a transient owner failure inside a batch retries it, never settles applied-0.

    Item ``b`` loses its acknowledgement on the first call: the attempt aborts
    as owner-busy (503) and the applier retries the batch. Item ``a`` — already
    acknowledged by the first attempt — is SKIPPED on the retry (recorded in the
    intent's ``progress``), never re-answered as a gone gate.
    """
    async with answer_env(tmp_path, monkeypatch) as (client, _app, applier, remote, _pool):
        remote.busy_ids["b"] = 1
        remote.delays = [0.15]  # attempt 1 outlives the grace -> the POST is a 202
        result = await client.post(
            f"/v1/desktop/sessions/{SID}/answers/batch",
            json={"epoch": "epoch-1", "request_ids": ["a", "b", "c"], "approved": True},
        )
        assert result.status_code == 202, result.text
        intent_id = result.json()["result"]["intent_id"]

        settled = await applier.wait_settled(SID, intent_id, 5.0)
        assert settled is not None and settled["state"] == "applied", settled
        assert settled["attempts"] == 2
        assert settled["result"]["answered"] == 3
        assert [row["ok"] for row in settled["result"]["results"]] == [True, True, True]
        assert [row["request_id"] for row in settled["result"]["results"]] == ["a", "b", "c"]
        assert [call[0] for call in remote.calls] == ["a", "b", "b", "c"]


async def test_an_ask_answer_that_lost_its_ack_is_recorded_applied_not_failed(
    tmp_path, monkeypatch
) -> None:
    """M2: the aqued-ask answer landed, the ack was lost, the retry sees 'already answered'."""
    async with answer_env(tmp_path, monkeypatch) as (client, _app, applier, remote, _pool):
        remote.ask_busy = 1
        remote.ask_refusal = "already answered by desktop."

        result = await client.post(
            f"/v1/desktop/sessions/{SID}/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["yes"]}},
        )
        assert result.status_code in (200, 202), result.text
        intents = applier.store.list(SID)
        assert len(intents) == 1
        settled = await applier.wait_settled(SID, intents[0]["id"], 5.0)
        assert settled is not None and settled["state"] == "applied", settled
        assert settled["result"] == {"detail": "answered", "consent_bearing": False}
        assert [call[0] for call in remote.ask_calls] == ["a-1", "a-1"]
        assert settled["attempts"] == 2
        assert settled["may_have_landed"] is True


async def test_an_ask_interrupted_mid_attempt_is_recovered_as_applied_when_answered(
    tmp_path, monkeypatch
) -> None:
    """Crash recovery: an 'applying' intent is re-queued as possibly-landed, and the
    ask log's 'already answered by desktop.' then means THIS answer landed."""
    from local_operator.server.routes.desktop_sessions import Answer

    async with answer_env(tmp_path, monkeypatch) as (_client, _app, applier, remote, _pool):
        remote.ask_refusal = "already answered by desktop."
        body = Answer(ask_id="a-1", answers={"q0": ["yes"]}).model_dump(exclude_none=True)
        created, intent = applier.store.submit(SID, "answer", body)
        assert created
        # The process died between the attempt and its terminal write.
        applier.store.mark(SID, intent["id"], state="applying", attempts=1)

        resumed = await applier.resume()
        assert resumed == 1
        settled = await applier.wait_settled(SID, intent["id"], 5.0)
        assert settled is not None and settled["state"] == "applied", settled
        assert settled["result"] == {"detail": "answered", "consent_bearing": False}
        assert settled["may_have_landed"] is True
        assert len(remote.ask_calls) == 1


async def test_an_answered_by_another_surface_refusal_stays_a_terminal_failure(
    tmp_path, monkeypatch
) -> None:
    """The negative half of M2: someone ELSE's answer is never reported as ours."""
    async with answer_env(tmp_path, monkeypatch) as (client, _app, applier, remote, _pool):
        remote.ask_busy = 1
        remote.ask_refusal = "already answered by phone."

        result = await client.post(
            f"/v1/desktop/sessions/{SID}/answers",
            json={"ask_id": "a-1", "answers": {"q0": ["yes"]}},
        )
        assert result.status_code in (409, 202), result.text
        intents = applier.store.list(SID)
        assert len(intents) == 1
        settled = await applier.wait_settled(SID, intents[0]["id"], 5.0)
        assert settled is not None and settled["state"] == "failed", settled
        assert settled["detail"]["http_status"] == 409
        assert settled["detail"]["detail"] == "already answered by phone."


async def test_an_invalid_session_id_is_refused_404_not_500(tmp_path, monkeypatch) -> None:
    async with answer_env(tmp_path, monkeypatch) as (client, _app, _applier, remote, _pool):
        result = await client.post("/v1/desktop/sessions/bad.id/answers", json=_gate_body())
        assert result.status_code == 404, result.text
        assert result.json()["detail"]["code"] == _wd.requested_not_found().code
        assert remote.calls == []
