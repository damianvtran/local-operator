"""The real runner ASGI routes, private channel, gate futures and ask log.

The two external services are deliberately inert: no paid model and a local
single-use admission callback, never the network, a native app or a child CLI.
"""

from __future__ import annotations

import asyncio
import json
import socket
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from local_operator.asks import store
from local_operator.harness.approval import ACCOUNT_PROFILE_GATE
from local_operator.harness.types import AskQuestion, StreamEndEvent, StreamTextDelta
from local_operator.mobile.daemon import (
    MobileDaemon,
    _projection_frame,
    _projection_seed_event,
    build_app,
)
from local_operator.mobile.types import _projection_from_json
from local_operator.remote_compute import runner_request_wire as wire
from local_operator.remote_compute.runner import (
    loopback_cookie_header,
    write_runner_config,
)
from local_operator.remote_compute.runner_requests import RunnerRequests
from local_operator.session.runtime.cloud_requests import attach_owner
from local_operator.session.runtime.serving import ServingSessionHandle
from tests.unit.session.test_ask_revise_wire import _run_delivery_turns
from tests.unit.session.test_session import make_session

SID = "1" * 32
DAEMON = "a" * 12
HOST = "test-lop.invalid"
BASE = f"/api/cloud/sessions/{DAEMON}/requests"
SCOPE = {
    "session_id": SID,
    "daemon_session_id": DAEMON,
    "generation": 3,
    "tunnel_version": 4,
    "segment_run_id": "2" * 32,
    "owner_binding": "tenant_account",
    "interrupt_epoch": 2,
}


class Control:
    def __init__(self):
        self.calls = []
        self.hook = None
        self.live = True

    async def post(self, path, compare, *, timeout):
        assert path == "requests/commit" and timeout == 10
        assert not {"answers", "proof", "input", "operator_cap"}.intersection(compare)
        self.calls.append(compare)
        if self.hook:
            return await self.hook(compare)
        return ack(compare)


def ack(compare):
    return (
        200,
        {"ok": True, **{k: compare[k] for k in ("lease_id", "attempt_id", "expires_at_ms")}},
        None,
    )


def gesture(item, action, data=None):
    return {
        "admission": {
            "scope": SCOPE.copy(),
            "lease_id": uuid.uuid4().hex,
            "trust_revision": None,
            "expires_at_ms": wire.now_ms() + 14_000,
            "login_binding": "login",
            "public_binding": "wrapped",
        },
        "request": {
            "action": action,
            "input": data or {},
            "revision": item["revision"],
            "binding": item.get("binding", "unavailable"),
            "attempt_id": str(uuid.uuid4()),
        },
    }


def enqueue(h, questions=None, **kwargs):
    result = h._session.ask_queue().enqueue(
        questions
        or [
            {
                "id": "q1",
                "question": "Which format?",
                "options": [{"label": "Table"}, {"label": "List"}],
            }
        ],
        "1h",
        **kwargs,
    )
    assert result["ok"], result
    return result["details"]["ask_id"]


@asynccontextmanager
async def rig(tmp_path, monkeypatch, *, stream=None, tools=None):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    write_runner_config(tmp_path, "https://api.invalid")
    requests = []

    def observe(request, signal):
        requests.append(request)

        async def reply():
            yield StreamTextDelta(delta="Received the selection.")
            yield StreamEndEvent(stop_reason="stop")

        return reply()

    session = make_session(tmp_path, stream or observe, session_id=DAEMON, tools=tools)
    handle = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        config_dir=tmp_path,
        cloud_owner=True,
    )
    control = Control()
    daemon = MobileDaemon(port=0, password="fixture")
    runner = RunnerRequests(
        session_id=SID,
        generation=3,
        tunnel_version=4,
        segment_run_id=SCOPE["segment_run_id"],
        hosts=frozenset({HOST}),
        target=lambda: DAEMON if control.live else None,
        control=control,
    )
    daemon.cloud_requests = runner
    parent, child = socket.socketpair()
    exited = asyncio.get_running_loop().create_future()
    runner.attach(DAEMON, parent, exited)
    attach_owner(handle, child, SID, 3)
    app = build_app(daemon, cloud_runner=True)
    headers = {"Origin": f"https://{HOST}", "Cookie": loopback_cookie_header("fixture")}
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=f"https://{HOST}", headers=headers
        ) as client:
            yield client, handle, control, requests
    finally:
        await handle.dispose()
        runner.close()
        exited.set_result(0)


async def page(client):
    response = await client.get(BASE)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


@pytest.mark.asyncio
async def test_queue_answer_real_delivery_and_reconciliation(tmp_path, monkeypatch):
    async with rig(tmp_path, monkeypatch) as (client, h, control, requests):
        key = enqueue(h)
        sse = h.session_projection_seed.to_json()
        assert sse["pending"]["kind"] == "ask"
        result = await page(client)
        assert result["session_id"] == SID and result["generation"] == 3
        assert result["pending_count"] == 0 and result["asks_open"] == result["total"] == 1
        assert sse["requests_v1"] == result
        # The same queue must survive the mobile registrant's real wire fold
        # and SSE encoder, not just the handle's in-process projection.
        rebuilt = _projection_from_json(sse, SimpleNamespace(pid=42))
        frame = _projection_seed_event(_projection_frame(rebuilt), None)
        assert json.loads(frame.split("data: ", 1)[1])["requests_v1"] == result
        assert result["trust_revision"] is None
        (item,) = result["items"]
        assert item["ask"]["ask_id"] == key
        assert item["actions"] == [
            {"action": k, "proof": "none"} for k in ("ask_respond", "ask_decline", "ask_dismiss")
        ]
        url = BASE + "/" + item["id"]
        request = gesture(item, "ask_respond", {"answers": {"q1": ["Table"]}})
        sent = await client.post(url + "/answer", json=request)
        assert sent.status_code == 200, sent.text
        receipt = sent.json()
        assert receipt["state"] == "answered" and receipt["status"] == "settled"
        assert receipt["answer_proof"] == {
            "counted": False,
            "surface": "remote",
            "reason": "unsigned",
        }
        assert wire.commitment(request["request"]["input"]) == control.calls[0]["input_digest"]
        await _run_delivery_turns(h._session)
        record = h._session.ask_queue().find(key)
        assert (
            record["answers"] == {"q1": ["Table"]} and record["answered_by"]["surface"] == "remote"
        )
        assert record["delivered"]
        assert len([r for r in requests if r.purpose == "turn"]) == 1
        assert "Table" in str(requests[0].messages)
        replay = await client.post(url + "/answer", json=request)
        assert replay.json() == receipt and len(control.calls) == 1
        detail = await client.get(url, params={"attempt_id": request["request"]["attempt_id"]})
        assert detail.json()["receipt"] == receipt
        assert "Table" not in str(receipt)
        request["request"]["input"]["answers"]["q1"] = ["List"]
        assert (await client.post(url + "/answer", json=request)).status_code == 409
        events = store.read_events(h._session.ask_queue().session_dir)
        assert sum(e.get("kind") == store.EVENT_ANSWERED for e in events) == 1


@pytest.mark.asyncio
async def test_parallel_gates_deny_and_blocking_answer(tmp_path, monkeypatch):
    async with rig(tmp_path, monkeypatch) as (client, h, control, _):
        gates = [
            asyncio.create_task(h._approval_gate(name, "review"))
            for name in ("bash", "write", ACCOUNT_PROFILE_GATE)
        ]
        q = asyncio.create_task(
            h._ask_gate(
                [
                    AskQuestion(
                        id="q", question="Format?", options=[{"label": "Table"}, {"label": "List"}]
                    )
                ]
            )
        )
        await asyncio.sleep(0)
        try:
            result = await page(client)
            from local_operator.session.runtime.cloud_requests import (
                CloudApprovalUnavailable,
            )

            with pytest.raises(CloudApprovalUnavailable) as unavailable:
                await gates[2]
            assert "denied" not in str(unavailable.value) and "--yolo" not in str(unavailable.value)
            result = await page(client)
            assert result["pending_count"] == 3 and result["total"] == 4
            first, sibling, blocking, protected = result["items"]
            assert protected["state"] == "unavailable"
            assert protected["actions"] == [] and protected["gate"]["person_only"]
            assert first["actions"] == [{"action": "deny", "proof": "none"}]
            url = BASE + "/" + first["id"] + "/answer"
            a, b = await asyncio.gather(
                *(client.post(url, json=gesture(first, "deny")) for _ in range(2))
            )
            assert sorted([a.status_code, b.status_code]) == [200, 409]
            assert (await gates[0]) is False and not gates[1].done()
            assert sibling in (await page(client))["items"]
            data = {"question_index": 0, "value": "List"}
            r = await client.post(
                BASE + "/" + blocking["id"] + "/answer", json=gesture(blocking, "ask_answer", data)
            )
            assert r.status_code == 200 and r.json()["state"] == "answered", r.text
            assert await q == {"q": ["List"]}
            assert len(control.calls) == 2
        finally:
            for t in [*gates, q]:
                t.cancel()
            await asyncio.gather(*gates, q, return_exceptions=True)


@pytest.mark.asyncio
async def test_commit_is_single_use_exact_and_fenced(tmp_path, monkeypatch):
    async with rig(tmp_path, monkeypatch) as (client, h, control, _):
        key = enqueue(h)
        (item,) = (await page(client))["items"]
        url = BASE + "/" + item["id"] + "/answer"
        bad = gesture(item, "ask_respond", {"answers": {"wrong": []}})
        assert (await client.post(url, json=bad)).status_code == 400
        for field, value in (
            ("generation", True),
            ("daemon_session_id", "b" * 12),
            ("session_id", "another"),
            ("segment_run_id", "other"),
            ("tunnel_version", 6),
        ):
            bad = gesture(item, "ask_decline")
            bad["admission"]["scope"][field] = value
            assert (await client.post(url, json=bad)).status_code in (400, 409)
        assert control.calls == []

        async def unknown(compare):
            code, receipt, delay = ack(compare)
            return code, dict(receipt, ok=1), delay

        control.hook = unknown
        assert (await client.post(url, json=gesture(item, "ask_decline"))).status_code == 504
        assert h._session.ask_queue().find(key)["status"] == "open"

        async def moved(compare):
            control.live = False
            return ack(compare)

        control.hook = moved
        assert (await client.post(url, json=gesture(item, "ask_decline"))).status_code == 409
        assert (await client.get(BASE)).status_code == 409
        control.live = True

        async def interrupted(compare):
            await h.abort(user_stop=True)
            return ack(compare)

        control.hook = interrupted
        assert (await client.post(url, json=gesture(item, "ask_decline"))).status_code == 409
        assert h._session.ask_queue().find(key)["status"] == "open"
        assert len(control.calls) == 3
        assert (await page(client))["items"][0]["binding"] != item["binding"]


@pytest.mark.asyncio
async def test_no_authority_no_plaintext_no_generic_permissions(tmp_path, monkeypatch):
    async with rig(tmp_path, monkeypatch) as (client, h, control, _):
        enqueue(
            h,
            [{"id": "s", "question": "Private", "secret": True}, {"id": "q", "question": "Second"}],
        )
        enqueue(h, [{"id": "p", "question": "Device request", "question_id": "signed-only"}])
        enqueue(h, [{"id": "h", "question": "Confirm"}], consent={"local_hub": True})
        items = (await page(client))["items"]
        assert len(items) == 3
        for item in items:
            assert not item["actions"] and "binding" not in item
            where = BASE + "/" + item["id"]
            attempted = gesture(item, "ask_respond", {"answers": {"s": ["DO-NOT-PERSIST"]}})
            refused = await client.post(where + "/answer", json=attempted)
            assert refused.status_code >= 400 and "DO-NOT-PERSIST" not in refused.text
            assert (await client.post(where + "/challenge", json=attempted)).status_code == 403
            attempted["request"]["proof"] = {"challenge": "not-enrolled"}
            assert (await client.post(where + "/answer", json=attempted)).status_code == 403
        assert control.calls == []
        assert "DO-NOT-PERSIST" not in str(store.read_events(h._session.ask_queue().session_dir))


@pytest.mark.asyncio
async def test_strict_auth_and_closed_wire(tmp_path, monkeypatch):
    async with rig(tmp_path, monkeypatch) as (client, h, control, _):
        enqueue(h)
        (item,) = (await page(client))["items"]
        url = BASE + "/" + item["id"] + "/answer"
        data = gesture(item, "ask_decline")
        assert (await client.get(BASE, headers={"Cookie": ""})).status_code == 401
        assert (
            await client.get(BASE, headers={"Origin": "https://other.invalid"})
        ).status_code == 403
        assert (
            await client.post(url, json=data, headers={"Origin": "http://" + HOST})
        ).status_code == 403
        assert (await client.get(BASE + "?cursor=x&cursor=y")).status_code == 400
        assert (await client.get(BASE + "/bad%2e")).status_code == 400
        raw = wire.encode(data)
        for body in (
            raw + b"{}",
            raw + b"\xff",
            raw.replace(b'"input":{}', b'"input":{"x":0,"x":1}'),
            raw.replace(b'"input":{}', b'"input":null'),
            raw.replace(b'"input":{}', b'"input":{"by":"local"}'),
            raw.replace(b'"input":{}', b'"input":{},"remember":true'),
        ):
            assert (
                await client.post(url, content=body, headers={"content-type": "application/json"})
            ).status_code == 400
        assert (
            await client.post(
                url,
                content=b" " * (wire.MAX_WRAPPED + 1),
                headers={"content-type": "application/json"},
            )
        ).status_code == 413
        assert not control.calls
        assert not any(
            "/api/cloud/sessions" in r.path
            for r in build_app(MobileDaemon(port=0, password="fixture")).routes
        )


@pytest.mark.asyncio
async def test_dismissal_decline_and_receipt_semantics(tmp_path, monkeypatch):
    async with rig(tmp_path, monkeypatch) as (client, h, control, _):
        key = enqueue(h)
        (item,) = (await page(client))["items"]
        url = BASE + "/" + item["id"] + "/answer"
        assert (await client.post(url, json=gesture(item, "ask_dismiss"))).status_code == 400
        res = await client.post(url, json=gesture(item, "ask_dismiss", {"reason": "moot"}))
        assert res.status_code == 200 and res.json()["state"] == "dismissed", res.text
        assert "answer_proof" not in res.json() and "delivered" not in res.json()
        assert h._session.ask_queue().find(key)["status"] == "dismissed"
        key = enqueue(h, [{"id": "other", "question": "Any more?"}])
        item = next(i for i in (await page(client))["items"] if i["ask"]["ask_id"] == key)
        res = await client.post(
            BASE + "/" + item["id"] + "/answer", json=gesture(item, "ask_decline")
        )
        assert res.status_code == 200 and res.json()["state"] == "declined"
        assert res.json()["answer_proof"]["counted"] is False
        await _run_delivery_turns(h._session)
        assert len(control.calls) == 2


@pytest.mark.asyncio
async def test_lapsed_dismiss_and_explicit_revision(tmp_path, monkeypatch):
    async with rig(tmp_path, monkeypatch) as (client, h, control, _):
        queue = h._session.ask_queue()
        first = enqueue(h)
        # An actual local answer before consumption opens only the explicit
        # revision door. The delivery task hasn't taken a turn on the loop yet.
        assert queue.respond(first, {"q1": ["Table"]}, by="remote")["ok"]
        live = h._cloud_requests
        live.refresh(force=True)
        (item,) = live.page()["items"]
        assert item["actions"] == [{"action": "ask_revise", "proof": "none"}]

        async def validate(compare):
            assert compare["action"] == "ask_revise"

        changed = await live.answer(
            item["id"], gesture(item, "ask_revise", {"answers": {"q1": []}}), validate
        )
        assert changed["state"] == "answered" and not changed["answer_proof"]["counted"]
        await _run_delivery_turns(h._session)
        assert not (await page(client))["items"][0]["actions"]
        key = enqueue(h, [{"id": "later", "question": "Any further choice?"}])
        past = queue.find(key)["expires_at"] + 1
        monkeypatch.setattr(queue, "_now", lambda: past)
        item = next(i for i in (await page(client))["items"] if i["ask"]["ask_id"] == key)
        assert item["state"] == "timed_out" and item["actions"] == [
            {"action": "ask_dismiss", "proof": "none"}
        ]
        res = await client.post(
            BASE + "/" + item["id"] + "/answer", json=gesture(item, "ask_dismiss")
        )
        assert res.status_code == 200 and res.json()["state"] == "dismissed", res.text
        assert "delivered" not in res.json() and "answer_proof" not in res.json()
        assert control.calls[-1]["input_digest"] == wire.commitment({})
        await _run_delivery_turns(h._session)


@pytest.mark.asyncio
async def test_pagination_and_revision_fencing(tmp_path, monkeypatch):
    from local_operator.session.runtime import cloud_requests

    monkeypatch.setattr(cloud_requests, "_PAGE_BYTES", 1600)
    async with rig(tmp_path, monkeypatch) as (client, h, control, _):
        gates = [asyncio.create_task(h._approval_gate("bash", f"operation {i}")) for i in range(25)]
        await asyncio.sleep(0)
        try:
            first = current = await page(client)
            assert first["total"] == first["pending_count"] == 25 and first["complete"] is False
            seen = []
            while True:
                seen.extend(item["id"] for item in current["items"])
                if current["complete"]:
                    break
                current = (await client.get(BASE, params={"cursor": current["next_cursor"]})).json()
                assert current["set_revision"] == first["set_revision"]
                assert len(seen) < 25
            assert len(set(seen)) == len(seen) == 25 and not control.calls
            gates[-1].cancel()
            await asyncio.gather(gates[-1], return_exceptions=True)
            assert (
                await client.get(BASE, params={"cursor": first["next_cursor"]})
            ).status_code == 409
        finally:
            for task in gates:
                task.cancel()
            await asyncio.gather(*gates, return_exceptions=True)


@pytest.mark.asyncio
async def test_protected_disclosure_and_single_use_cas(tmp_path, monkeypatch):
    from dataclasses import replace

    from local_operator.remote_compute.cloud_authority import CloudPolicy
    from local_operator.remote_compute.cloud_authority_codec import (
        context_for,
        decision_message,
    )
    from local_operator.session.runtime.cloud_requests import ProtectedReview
    from tests.unit.remote_compute.test_cloud_authority import Protected, sign

    async with rig(tmp_path, monkeypatch) as (client, h, control, _):
        p = Protected(monkeypatch)
        gate = asyncio.create_task(h._approval_gate("bash", "Show working directory"))
        await asyncio.sleep(0)
        try:
            (item,) = (await page(client))["items"]
            path = BASE + "/" + item["id"]
            p.scope = replace(
                p.scope,
                id=item["id"],
                request_id=item["gate"]["request_id"],
                internal_binding=item["binding"],
                revision=item["revision"],
                incarnation=h._cloud_requests.incarnation,
            )
            p.original = dict(item["gate"])
            p.policy = CloudPolicy.from_live(
                original=p.original, disclosure=p.disclosure, statement=p.statement
            )
            p.request.update(binding=item["binding"], revision=item["revision"])
            admission = dict(
                scope=p.route,
                lease_id=p.scope.lease_id,
                expires_at_ms=p.scope.lease_expires_at_ms,
                public_binding=p.scope.public_binding,
                login_binding=p.scope.login_binding,
                trust_revision=p.revision,
            )
            data = {"request": p.request, "admission": admission}
            assert (await client.post(path + "/challenge", json=data)).status_code == 403
            assert not gate.done()
            # An independent issuer signs both the current roster and the host
            # facts for this exact protected login. Shared SSE stays unsigned.
            h._cloud_requests.protected_review = lambda key: ProtectedReview(
                p.auth, p.scope, p.original, p.disclosure, p.statement
            )
            detail = (await client.get(path)).json()
            assert detail["item"]["disclosure"] == p.disclosure
            assert detail["item"]["actions"][-1] == {"action": "approve_once", "proof": "approve"}
            assert (await page(client))["items"] == [item]
            minted = await client.post(path + "/challenge", json=data)
            assert minted.status_code == 200, minted.text
            assert (await client.post(path + "/answer", json=data)).status_code == 403
            assert control.calls == [] and not gate.done()
            nonce = minted.json()["challenge"]
            context = context_for(
                p.scope,
                policy=p.policy,
                request=p.request,
                purpose="approve",
                operator_key_id=p.kid,
                challenge=nonce,
                expires_at_ms=p.now + 30000,
            )
            assert minted.json()["context"] == context
            reviewed = decision_message(
                p.scope, policy=p.policy, request=p.request, challenge=nonce, context=context
            )
            p.scope = replace(p.scope, lease_id=uuid.uuid4().hex)
            admission["lease_id"] = p.scope.lease_id
            p.request["proof"] = dict(
                context=context,
                operator_key_id=p.kid,
                challenge=nonce,
                operator_sig=sign(p.user, reviewed).hex(),
            )

            async def commit(compare):
                assert not gate.done()
                p.committed = True
                return ack(compare)

            control.hook = commit
            result = await client.post(path + "/answer", json=data)
            assert result.status_code == 200, result.text
            assert result.json()["state"] == "approved" and await gate is True
            assert "commit" in p.calls and len(control.calls) == 1
        finally:
            gate.cancel()
            await asyncio.gather(gate, return_exceptions=True)


def test_checkpoint_is_history_only_including_on_rollback(tmp_path):
    import tarfile

    from local_operator.remote_compute.runner import (
        UnsafeSnapshotError,
        build_session_archive,
        restore_session_transcript_archive,
        safe_extract_archive,
    )

    src = tmp_path / "input" / DAEMON
    src.mkdir(parents=True)
    (src / "transcript.jsonl").write_text("{}\n")
    (src / "approvals.json").write_text('{"mode":"auto"}')
    (src / "asks.jsonl").write_text('{"kind":"answered","by":{"surface":"phone"}}\n')
    (src / "future-grant").write_text("retained as history")
    legacy = tmp_path / "legacy.tar"
    with tarfile.open(legacy, "w") as archive:
        archive.add(src, arcname=DAEMON)
    first = tmp_path / "first"
    assert restore_session_transcript_archive(legacy, first, DAEMON, run_token="")
    restored = first / "sessions" / DAEMON
    assert (restored / "transcript.jsonl").read_text() == "{}\n"
    for name in ("approvals.json", "asks.jsonl", "future-grant"):
        assert not (restored / name).exists()
        assert next(restored.rglob(name + ".archive")).read_bytes() == (src / name).read_bytes()
    (restored / "approvals.json").write_text('{"mode":"ask"}')
    archive = build_session_archive(first / "sessions", DAEMON, tmp_path / "snapshot")
    downgrade = tmp_path / "downgrade"
    safe_extract_archive(archive.path, downgrade)
    assert not (downgrade / DAEMON / "approvals.json").exists()
    assert len(list(downgrade.rglob("approvals.json.archive"))) == 2
    with pytest.raises(UnsafeSnapshotError):
        safe_extract_archive(legacy, tmp_path / "other", reserved_dirs=frozenset({DAEMON}))


@pytest.mark.asyncio
async def test_real_tool_call_denial_and_followup_without_dispatch(tmp_path, monkeypatch):
    from local_operator.analytics import recorder
    from local_operator.harness.types import AgentTool, StreamToolCallDelta

    # Own and close only this fixture's writer. Do not leave the next test a
    # closed global recorder, or close an existing recorder from another test.
    monkeypatch.setattr(recorder, "_recorder", None)
    executed = []
    requests = []

    async def execute(call_id, *args):
        executed.append(call_id)
        raise AssertionError("the denied tool executed")

    def stream(request, signal):
        async def response():
            if request.purpose == "turn":
                requests.append(request)
                if len(requests) == 1:
                    yield StreamToolCallDelta(
                        index=0, id="probe-1", name="probe", argument_delta="{}"
                    )
                    yield StreamEndEvent(stop_reason="toolUse")
                    return
            yield StreamTextDelta(delta="No side effect.")
            yield StreamEndEvent(stop_reason="stop")

        return response()

    async with rig(
        tmp_path, monkeypatch, stream=stream, tools=[AgentTool(name="probe", execute=execute)]
    ) as (client, h, control, _):
        # Wait for the actual owner publication, not a short polling deadline:
        # on a cold interpreter tool preparation can outlast the test helper.
        published = asyncio.Event()

        def on_projection():
            if h._projection.pending is not None:
                published.set()

        monkeypatch.setattr(h, "_on_projection", on_projection)
        turn = asyncio.create_task(h.run_headless_prompt("fixture"))
        turn.add_done_callback(lambda _: published.set())
        try:
            await asyncio.wait_for(published.wait(), timeout=90)
            assert not turn.done(), "the command completed without its approval gate"
            (item,) = (await page(client))["items"]
            result = await client.post(
                BASE + "/" + item["id"] + "/answer", json=gesture(item, "deny")
            )
            assert result.status_code == 200 and result.json()["state"] == "denied"
            assert await turn
            assert len(requests) == 2 and "User denied" in str(requests[-1].messages)
            assert not executed and len(control.calls) == 1
            assert (await page(client))["pending_count"] == 0
        finally:
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)
            recorder.get_recorder().close()
