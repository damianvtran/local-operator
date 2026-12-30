"""Durable ask answers must not depend on an owner's display snapshot fitting.

Regression for a live 0.108.3 owner: its authenticated welcome succeeded but
its 1,122,901-byte canonical sync exceeded the 1 MiB line limit. The desktop
refused every answer before it reached the still-working ask queue. Exercise
real HTTP, a real runtime TCP socket, and the real durable queue; only model
output is scripted. Never use an operator session as the fixture.
"""

import asyncio
import json
import secrets
import time
from typing import Any

import pytest

from local_operator.asks import store
from local_operator.server.app import app as server_app
from local_operator.server.routes.desktop_answer_intents import ensure_answer_applier
from local_operator.server.utils.desktop_sessions import DesktopSessionBridge
from local_operator.session.runtime import registry
from tests.e2e.harness import ScriptedStream, text_turn
from tests.e2e.test_desktop_ask_images import _questions, _running_app, _write_config

pytestmark = pytest.mark.e2e


@pytest.mark.asyncio
async def test_queued_answer_survives_an_oversized_display_sync(
    headless_tui_env, workspace, monkeypatch
):
    root = headless_tui_env
    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    _write_config(root)
    stream = ScriptedStream([text_turn("Acknowledged.")])
    async with _running_app(root, workspace, stream, token) as (client, target, session, sid):
        queue = session.ask_queue()
        ask_id = queue.enqueue(_questions(), None)["details"]["ask_id"]
        # Lifetime child accounting is not display history and cannot be fixed
        # by negotiating a bounded transcript page. Its exact values are kept;
        # this fixture exceeds the existing transport ceiling, not a new cap.
        session._frontend_state_store.mutate(
            child_costs={f"child-{i:05d}": 0.01 for i in range(60_000)}
        )
        record = next(r for r, _ in registry.scan(root, reap=False) if r.session_id == sid)
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", record.control_port, limit=2 * 1024 * 1024
        )
        try:
            writer.write(
                json.dumps(
                    {
                        "key": record.control_key,
                        "client": "attach",
                        "locality": "local",
                        "surface": "desktop",
                        "frontend_state": True,
                        "display_window": True,
                    }
                ).encode()
                + b"\n"
            )
            await writer.drain()
            welcome = json.loads(await asyncio.wait_for(reader.readline(), 10))
            assert welcome["op"] in ("welcome", "projection")
            error = json.loads(await asyncio.wait_for(reader.readline(), 10))
            assert error["op"] == "error", error
            assert "over the 1,048,576-byte socket line limit" in error["message"]
            print("NEGATIVE_CONTROL", error["message"])
        finally:
            writer.close()
            await writer.wait_closed()

        # The public HTTP door must retain lookup/retirement guards but skip
        # display acquisition for durable IDs. Since PR #6089 the route fsyncs a
        # durable intent and answers 202 past a 75 ms grace (or the synchronous
        # receipt/refusal inside it); AnswerApplier applies that one intent in
        # the background, deduping retries by body fingerprint.
        body = {"ask_id": ask_id, "answers": {"q1": ["A"]}}
        session_dir = root / "sessions" / sid
        applier = ensure_answer_applier(server_app)
        original_acquire = DesktopSessionBridge.acquire

        def answered_for(target_ask_id: str) -> list[dict[str, Any]]:
            return [
                e
                for e in store.read_events(session_dir)
                if e.get("kind") == "answered" and e.get("ask_id") == target_ask_id
            ]

        failed_attempts = 0

        async def display_dependent_acquire(
            bridge, *, read=False, control_only=False, **kwargs: Any
        ):
            # Same pre-fix dependency: require canonical sync before /answers.
            nonlocal failed_attempts
            try:
                return await original_acquire(bridge, read=read, **kwargs)
            except BaseException:
                failed_attempts += 1
                raise

        # 1. NEGATIVE CONTROL: a transport failure must never synthesize local
        # `answered` settlement. Holding the canonical-sync dependency in place
        # leaves the durable intent retrying (`pending`, 503-class error), never
        # `applied`, and `asks.jsonl` without an `answered` event. Poll a bounded
        # 2.5 s window (attempts 1-3 fail within ~2 s) and fail immediately if an
        # `answered` event appears.
        with monkeypatch.context() as baseline:
            baseline.setattr(DesktopSessionBridge, "acquire", display_dependent_acquire)
            refused = await client.post(target + "/answers", json=body)
            assert refused.status_code == 202, refused.text
            accepted = refused.json()["result"]
            assert accepted["detail"] == "accepted"
            assert accepted["state"] in ("pending", "applying")
            neg_intent_id = str(accepted["intent_id"])
            print("HTTP_BASELINE", refused.status_code, refused.json())

            window_end = time.monotonic() + 2.5
            while True:
                assert (
                    answered_for(ask_id) == []
                ), f"transport failure synthesized an answer: {answered_for(ask_id)}"
                current = applier.store.get(sid, neg_intent_id)
                assert current is not None and current.get("state") != "applied", current
                if time.monotonic() >= window_end:
                    break
                await asyncio.sleep(0.05)
            # Prove the broken transport path actually ran and failed inside the
            # window rather than passing because no attempt ever executed.
            assert (
                failed_attempts >= 2
            ), f"negative control never exercised the failing transport: {failed_attempts}"

        # 2. Real `control_only` path restored: competing POSTs for the same body
        # share the single deduped intent and settle durably EXACTLY ONCE.
        responses = await asyncio.gather(
            *[
                client.post(target + "/answers", json=body),
                client.post(target + "/answers", json=body),
            ]
        )
        statuses = sorted(r.status_code for r in responses)
        assert statuses in ([200, 200], [200, 202], [202, 202]), [r.text for r in responses]
        for r in responses:
            if r.status_code == 202:
                assert r.json()["result"]["intent_id"] == neg_intent_id
        print("HTTP_COMPETING", [(r.status_code, r.json()) for r in responses])
        settled_intent = await applier.wait_settled(sid, neg_intent_id, 20.0)
        assert settled_intent is not None and settled_intent["state"] == "applied", settled_intent
        events = store.read_events(session_dir)
        settled = [e for e in events if e.get("kind") == "answered" and e.get("ask_id") == ask_id]
        assert len(settled) == 1, events
        assert len([i for i in applier.store.list(sid) if i["target"].get("ask_id") == ask_id]) == 1

        # The public status read reflects the applied outcome without bodies.
        listed = await client.get("/v1/desktop/answer-intents", params={"session_id": sid})
        assert listed.status_code == 200, listed.text
        listed_rows = {row["id"]: row for row in listed.json()["result"]["intents"][sid]}
        assert listed_rows[neg_intent_id]["state"] == "applied"
        assert listed_rows[neg_intent_id]["result"]["detail"] == "answered"

        # Two fresh simultaneous first-time POSTs (no pre-existing intent) also
        # collapse to one intent and one `answered` event. Statuses depend only on
        # which side of the 75 ms grace each waiter lands on.
        second_ask_id = queue.enqueue(_questions(), None)["details"]["ask_id"]
        second_body = {"ask_id": second_ask_id, "answers": {"q1": ["A"]}}
        fresh = await asyncio.gather(
            client.post(target + "/answers", json=second_body),
            client.post(target + "/answers", json=second_body),
        )
        assert sorted(r.status_code for r in fresh) in (
            [200, 200],
            [200, 202],
            [202, 202],
        ), [r.text for r in fresh]
        fresh_ids = {r.json()["result"]["intent_id"] for r in fresh if r.status_code == 202}
        assert len(fresh_ids) <= 1, [r.text for r in fresh]
        listed = await client.get("/v1/desktop/answer-intents", params={"session_id": sid})
        second_rows = [
            row
            for row in listed.json()["result"]["intents"][sid]
            if row["target"].get("ask_id") == second_ask_id
        ]
        assert len(second_rows) == 1, second_rows
        second_settled = await applier.wait_settled(sid, second_rows[0]["id"], 20.0)
        assert second_settled is not None and second_settled["state"] == "applied"
        assert len(answered_for(second_ask_id)) == 1
        print("DURABLE_SETTLEMENT", settled[0]["kind"], settled[0].get("answers"))

        # 3. Unknown ask_id: refused inside the grace (409) or recorded on the
        # intent as a terminal non-retryable 409 failure after 202 — never an
        # `answered` event and never infinitely retried.
        invalid = await client.post(
            target + "/answers", json={"ask_id": "a-missing", "answers": {"q1": ["A"]}}
        )
        assert invalid.status_code in (202, 409), invalid.text
        if invalid.status_code == 202:
            invalid_id = str(invalid.json()["result"]["intent_id"])
            invalid_settled = await applier.wait_settled(sid, invalid_id, 10.0)
            assert (
                invalid_settled is not None and invalid_settled["state"] == "failed"
            ), invalid_settled
            assert invalid_settled["detail"]["http_status"] == 409, invalid_settled
            assert invalid_settled["attempts"] == 1, invalid_settled
        assert answered_for("a-missing") == []
        print("HTTP_INVALID", invalid.status_code, invalid.json())
