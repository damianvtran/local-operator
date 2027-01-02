"""A paid runner must distinguish actual owner quiet from waiting on a person."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import socket
import sys
import time
import uuid
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import store
from local_operator.harness.approval import ACCOUNT_PROFILE_GATE
from local_operator.mobile.daemon import SessionEntry, _spawn_watched_runtime
from local_operator.remote_compute import runner_request_wire as wire
from local_operator.remote_compute.runner_idle import RunnerIdle
from local_operator.remote_compute.runner_requests import _Channel, receive_cutoff
from local_operator.session.errors import RuntimeRetiring
from local_operator.session.runtime.cloud_requests import CloudApprovalUnavailable
from local_operator.session.runtime.types import SessionRecord
from tests.unit.monitors.test_scheduler import spec
from tests.unit.remote_compute.test_cloud_runner import _HistoryLoopback
from tests.unit.remote_compute.test_live_cloud_requests import (
    BASE,
    DAEMON,
    SCOPE,
    SID,
    enqueue,
    gesture,
    page,
    supervised,
)

OFFER = "c" * 32
NORMAL = {"should_hibernate": False, "should_drain_for_roll": False}
COMMITTED = {**NORMAL, "idle_offer": OFFER, "idle_result": "committed", "should_hibernate": True}
ABORTED = {**NORMAL, "idle_offer": OFFER, "idle_result": "aborted"}


@asynccontextmanager
async def owner(
    tmp_path,
    monkeypatch,
    *,
    protocol: str | None = "quiet-v1",
    matched=True,
    writable=True,
    idle_id=SCOPE["segment_run_id"],
):
    changes: dict[str, object] = {"idle_protocol": protocol}
    if idle_id is not None:
        changes["idle_segment_run_id"] = idle_id
    async with supervised(
        tmp_path, monkeypatch, changes=changes, pid=os.getpid(), include_segment=writable
    ) as (_, h, _, _, sup):
        relay = sup._daemon.cloud_requests
        record = SessionRecord(os.getpid(), "daemon", DAEMON, "fixture", str(tmp_path), "", 0, "")
        entry = SessionEntry(record)
        sup._daemon.table.entries[record.pid] = entry
        entry.ready.set()
        if matched:
            start = asyncio.create_task(asyncio.sleep(0, result=os.getpid()))
            relay.bind_start(DAEMON, os.getpid(), relay._channels[DAEMON].exited, start)
            await start
            assert relay.owns(DAEMON, os.getpid())
        sup.gateway.authorize()
        yield sup, h


async def beat(sup):
    await sup._heartbeat_once()
    name, body = sup.control.posts[-1]
    assert name == "heartbeat"
    return body


@pytest.mark.asyncio
async def test_old_server_cannot_tell_quiet_from_waiting(tmp_path, monkeypatch):
    async with owner(tmp_path, monkeypatch, protocol=None) as (sup, h):
        assert sup._daemon.cloud_requests.idle_segment is None
        now = 1_800_000_000
        monkeypatch.setattr("local_operator.remote_compute.runner.time.time", lambda: now)
        passive = {}
        for _ in range(460):
            now += 15
            passive = await beat(sup)
            assert set(passive) == {
                "active_turn",
                "tool_processes",
                "queue_depth",
                "last_activity_unix",
                "session_status",
                "restore_state",
                "snapshot_dirty",
            }
            # agent-server RunnerHeartbeat clamps a positive stamp, then writes
            # last_activity_at even with zero turn/tool/queue counts.
            last = max(now - 120, min(now, passive["last_activity_unix"]))
            assert now - last < 600
        gate = asyncio.create_task(h._approval_gate("bash", "review"))
        try:
            await asyncio.sleep(0)
            assert h._pending_futures and not gate.done()
            assert await beat(sup) == passive
        finally:
            gate.cancel()
            await asyncio.gather(gate, return_exceptions=True)


@pytest.mark.asyncio
async def test_negotiated_owner_veto(tmp_path, monkeypatch):
    async with owner(tmp_path, monkeypatch) as (sup, h):
        quiet = await beat(sup)
        assert quiet.get("idle_quiet") is True and quiet["idle_owner"] == "live"
        assert re.fullmatch("[0-9a-f]{32}", quiet["idle_epoch"])
        assert quiet["last_activity_unix"] == 0
        assert (await beat(sup))["idle_epoch"] == quiet["idle_epoch"]
        gate = asyncio.create_task(h._approval_gate("bash", "review"))
        try:
            await asyncio.sleep(0)
            entry = sup._daemon.table.entries[os.getpid()]
            entry.record = replace(entry.record, busy=True, pending="approval")
            sup.state.active_turn = True
            waiting = await beat(sup)
            assert waiting["idle_owner"] == "live"
            assert waiting["idle_quiet"] is False and "idle_epoch" not in waiting
            entry.record = replace(entry.record, busy=False, pending=None)
            sup.state.active_turn = False
            assert (await beat(sup))["idle_owner"] == "live"
            assert h._pending_futures and not gate.done()
        finally:
            gate.cancel()
            await asyncio.gather(gate, return_exceptions=True)
        assert (await beat(sup))["idle_epoch"] != quiet["idle_epoch"]
        enqueue(h)
        assert (await beat(sup))["idle_quiet"] is False


@pytest.mark.asyncio
async def test_slow_idle_probe_preserves_late_approval(tmp_path, monkeypatch):
    changes = {"idle_protocol": "quiet-v1", "idle_segment_run_id": SCOPE["segment_run_id"]}
    async with supervised(tmp_path, monkeypatch, changes=changes, pid=os.getpid()) as (
        client,
        h,
        control,
        _,
        sup,
    ):
        relay = sup._daemon.cloud_requests
        channel = relay._channels[DAEMON]
        start = asyncio.create_task(asyncio.sleep(0, result=os.getpid()))
        relay.bind_start(DAEMON, os.getpid(), channel.exited, start)
        await start
        sup.gateway.authorize()
        entry = SessionEntry(SessionRecord(os.getpid(), "daemon", DAEMON, "", "", "", 0, ""))
        sup._daemon.table.entries[os.getpid()] = entry
        entry.ready.set()
        # Pause the real owner immediately before returning the observation.
        # The registrant has not learned of the new approval yet.
        paused, resume = asyncio.Event(), asyncio.Event()
        send = _Channel.send
        frames = []

        async def delay(self, data):
            if "idle" in data:
                frames.append(data["idle"])
            if "epoch" in data.get("result", {}) and not paused.is_set():
                paused.set()
                await resume.wait()
            await send(self, data)

        monkeypatch.setattr(_Channel, "send", delay)
        with monkeypatch.context() as patch:
            patch.setattr(wire, "RPC_SECONDS", 0.1)
            sample = asyncio.create_task(beat(sup))
            await asyncio.wait_for(paused.wait(), 3)
            gate = asyncio.create_task(h._approval_gate("bash", "review"))
            await asyncio.sleep(0)
            assert h._pending_futures
            try:
                delayed = await asyncio.wait_for(sample, 3)
                assert delayed["idle_quiet"] is False and delayed["idle_owner"] == "unknown"
                assert channel.sock.fileno() >= 0 and not gate.done()
                assert (await beat(sup))["idle_owner"] == "unknown"
                assert frames == ["probe"]
            finally:
                resume.set()
        try:
            (item,) = (await page(client))["items"]
            assert not gate.done() and not control.calls
            response = await client.post(
                BASE + "/" + item["id"] + "/answer", json=gesture(item, "deny")
            )
            assert response.status_code == 200 and await gate is False
            assert [call["action"] for call in control.calls] == ["deny"]
            assert (await page(client))["items"] == []
        finally:
            gate.cancel()
            await asyncio.gather(gate, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["reserve", "publish", "release"])
async def test_late_unpublished_frame_is_consumed_and_gate_reopens(tmp_path, monkeypatch, action):
    async with owner(tmp_path, monkeypatch) as (sup, h):
        relay = sup._daemon.cloud_requests
        channel = relay._channels[DAEMON]
        proof = {"epoch": (await beat(sup))["idle_epoch"], "offer": OFFER}
        if action != "reserve":
            assert await relay.idle(DAEMON, os.getpid(), "reserve", **proof) == proof
        delayed, resume = asyncio.Event(), asyncio.Event()
        send = _Channel.send

        async def split(self, data):
            if "result" in data and not delayed.is_set():
                frame = self.frame(data)
                await asyncio.get_running_loop().sock_sendall(self.sock, frame[:2])
                delayed.set()
                await resume.wait()
                await asyncio.get_running_loop().sock_sendall(self.sock, frame[2:])
                return
            await send(self, data)

        monkeypatch.setattr(_Channel, "send", split)
        with monkeypatch.context() as patch:
            patch.setattr(wire, "RPC_SECONDS", 0.1)
            try:
                assert not await relay.idle(DAEMON, os.getpid(), action, **proof)
                assert delayed.is_set()
            finally:
                resume.set()
        # The normal request reader cannot consume a leftover idle reply.
        assert (await relay.dispatch(DAEMON, {}))["schema"] == "requests_v1"
        assert not h._retiring_cause and channel.idle_reader is None
        assert await relay.idle(DAEMON, os.getpid(), "release", offer=OFFER) == {"released": OFFER}
        assert not await relay.idle(DAEMON, os.getpid(), "release", offer="d" * 32)


@pytest.mark.asyncio
async def test_stop_does_not_join_abandoned_idle_probe(tmp_path, monkeypatch):
    async with owner(tmp_path, monkeypatch) as (sup, h):
        relay = sup._daemon.cloud_requests
        channel = relay._channels[DAEMON]
        stalled, resume = asyncio.Event(), asyncio.Event()
        original = channel.read

        async def pause_read():
            stalled.set()
            await resume.wait()
            return await original()

        monkeypatch.setattr(channel, "read", pause_read)
        sample = asyncio.create_task(beat(sup))
        await asyncio.wait_for(stalled.wait(), 3)
        sample.cancel()
        await asyncio.gather(sample, return_exceptions=True)
        try:
            assert channel.idle_reader is not None
            await asyncio.wait_for(relay.quiesce(), 1)
            assert channel.idle_reader is None and not channel.lock.locked()
        finally:
            resume.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("writable,tool", [(False, "bash"), (True, ACCOUNT_PROFILE_GATE)])
async def test_unavailable_card_is_not_pending(tmp_path, monkeypatch, writable, tool):
    async with owner(tmp_path, monkeypatch, writable=writable) as (sup, h):
        with pytest.raises(CloudApprovalUnavailable):
            await h._approval_gate(tool, "review")
        assert not h._pending_futures
        (item,) = h._cloud_requests.page()["items"]
        assert item["state"] == "unavailable" and item["actions"] == []
        assert (await beat(sup))["idle_quiet"] is True
        assert h._cloud_requests.page()["items"] == [item]


@pytest.mark.asyncio
async def test_withdrawn_ask_and_unreadable_or_owed_rows(tmp_path, monkeypatch):
    async with owner(tmp_path, monkeypatch) as (sup, h):
        queue = h._session.ask_queue()
        key = enqueue(h)
        assert (await beat(sup))["idle_quiet"] is False
        assert queue.withdraw(key, reason="moot")["ok"]
        # Retiring the deadline wake is real asynchronous work; wait for
        # settlement rather than expecting a withdrawal to skip that veto.
        await asyncio.wait_for(asyncio.gather(*h._session._background_tasks), 5)
        assert not h._session.wake_scheduler.schedules
        row = queue.find(key)
        assert row["delivered"] is False and not store.expected_row_ids(row)
        assert (await beat(sup))["idle_quiet"] is True
        with monkeypatch.context() as patch:
            patch.setattr(store, "read_complete_events", lambda _: None)
            assert (await beat(sup))["idle_quiet"] is False
        # Do not let a different veto (queued wake or background task) mask
        # the undelivered-response predicate.
        from local_operator.session.runtime.cloud_idle import _questions_clear

        assert queue.decline(enqueue(h))["ok"]
        assert not _questions_clear(h)
        assert (await beat(sup))["idle_quiet"] is False


@pytest.mark.asyncio
async def test_expired_monitor_retained_but_not_runnable(tmp_path, monkeypatch):
    async with owner(tmp_path, monkeypatch) as (sup, h):
        scheduler = h._session.monitor_scheduler
        now = scheduler._now()
        scheduler.load([spec(until_at=now + 600_000)])
        assert (await beat(sup))["idle_quiet"] is False
        scheduler.load([spec(until_at=now)])
        assert scheduler.monitors and scheduler.next_monitor_due_at() is None
        async with scheduler._write_lock:
            assert (await beat(sup))["idle_quiet"] is False
        async with scheduler._classify_lock:
            assert (await beat(sup))["idle_quiet"] is False
        assert (await beat(sup))["idle_quiet"] is True


async def _child_owner():
    # A separate Python owner with the production inherited socket. EOF on
    # stdin lets the test choose the instant of exit, not a timing sleep.
    from local_operator.session.runtime.cloud_requests import attach_owner
    from local_operator.session.runtime.serving import ServingSessionHandle
    from tests.unit.session.test_session import make_session

    sock = socket.socket(fileno=int(os.environ[wire.REQUEST_FD]))
    cutoff = await receive_cutoff(sock)
    config = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"])
    session = make_session(config, pytest.fail, session_id=DAEMON)
    h = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=os.getcwd(),
        config_dir=config,
        cloud_owner=True,
    )
    # Exclude interpreter/import time from the production RPC budget, just
    # as the real supervisor waits for construction before the first probe.
    await _Channel(sock).send({"constructed": DAEMON, "pid": os.getpid()})
    attach_owner(h, sock, SID, 3, segment_cutoff_ns=cutoff)
    try:
        await asyncio.to_thread(sys.stdin.read, 1)
    finally:
        await h.dispose()
    sys.exit(7)


@asynccontextmanager
async def watched(sup, tmp_path):
    relay = sup._daemon.cloud_requests
    loop = asyncio.get_running_loop()
    exited = loop.create_future()
    read, write = os.pipe()
    with os.fdopen(write, "wb") as stop, os.fdopen(read, "rb") as source:
        child = await asyncio.to_thread(
            _spawn_watched_runtime,
            loop,
            exited,
            [
                sys.executable,
                "-c",
                "import asyncio; from tests.unit.remote_compute.test_cloud_idle "
                "import _child_owner; asyncio.run(_child_owner())",
            ],
            spare=sup._daemon._standby,
            cloud_requests=relay,
            env={
                "LOP_MOBILE_CHILD_RESUME": DAEMON,
                "HOME": str(tmp_path),
                "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_path / "child"),
                "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            stdin=source,
            cwd=str(tmp_path),
        )

        async def reap():
            stop.close()
            assert await asyncio.wait_for(asyncio.shield(exited), 15) == 7
            assert DAEMON not in relay._channels

        try:
            constructed = await asyncio.wait_for(relay._channels[DAEMON].read(), 30)
            assert constructed == {"constructed": DAEMON, "pid": child.pid}
            start = asyncio.create_task(asyncio.sleep(0, result=child.pid))
            relay.bind_start(DAEMON, child.pid, exited, start)
            await start
            sup._idle = RunnerIdle(sup, child.pid)
            table = sup._daemon.table.entries
            entry = table.pop(os.getpid())
            entry.record = replace(entry.record, pid=child.pid, heartbeat_at=time.time())
            table[child.pid] = entry
            yield reap
        finally:
            if not stop.closed:
                await reap()


@pytest.mark.asyncio
async def test_reaped_owner_not_missing_or_replaced_channel(tmp_path, monkeypatch):
    async with owner(tmp_path, monkeypatch, matched=False) as (sup, _):
        async with watched(sup, tmp_path) as reap:
            assert sup._idle and sup._idle.pid
            other = RunnerIdle(sup, sup._idle.pid + 1)
            await reap()  # even before the very first sample
            for _ in range(2):
                sample = await beat(sup)
                assert sample["idle_owner"] == "exited" and not sample["idle_quiet"]
                assert "idle_epoch" not in sample
            sup._idle = other
            assert (await beat(sup))["idle_owner"] == "unknown"


@pytest.mark.asyncio
async def test_new_boot_requires_matched_live_owner(tmp_path, monkeypatch):
    async with owner(tmp_path, monkeypatch, matched=False) as (sup, _):
        sample = await beat(sup)
        assert sample["idle_quiet"] is False and sample["idle_owner"] == "unknown"
    async with owner(tmp_path, monkeypatch) as (sup, h):
        relay = sup._daemon.cloud_requests
        assert not await relay.idle(DAEMON, os.getpid() + 1, "probe")
        entry = sup._daemon.table.entries[os.getpid()]
        for obj, attr, value in (
            (entry, "degraded", True),
            (entry, "ended", True),
            (entry, "record", replace(entry.record, pid=os.getpid() + 1)),
            (entry, "record", replace(entry.record, heartbeat_at=0)),
            (sup.state, "active_turn", True),
            (sup.state, "tool_processes", 1),
            (sup.state, "queue_depth", 2),
            (h, "_queued_asks_open", True),
            (h._session, "_deferred_job_results", {"job": object()}),
            (h._session, "_resume_catchup_text", "pending"),
            (h._session, "_compacting", True),
            (h._session, "_in_turn_active_tools", {"tool"}),
            (h._session, "_background_tasks", {asyncio.current_task()}),
            (h._session.wake_scheduler, "_held", {"wake": object()}),
            (h._session.wake_scheduler, "_schedules", [object()]),
            (h._session.monitor_scheduler, "_inflight", {"check"}),
            (h._session.monitor_scheduler, "_check_tasks", {asyncio.current_task()}),
            (h._session.jobs, "_deliveries_in_flight", 1),
            (h._session.jobs, "list", lambda: None),
            (relay, "idle_segment", None),
            (relay, "gateway_cutoff", lambda: 0),
        ):
            with monkeypatch.context() as m:
                m.setattr(obj, attr, value)
                sample = await beat(sup)
                assert sample["idle_quiet"] is False, attr
                if obj is entry or obj is relay:
                    assert sample["idle_owner"] == "unknown", attr
        assert (await beat(sup))["idle_quiet"] is True
        h._cloud_requests.idle.enter()
        assert (await beat(sup))["idle_quiet"] is False
        h._cloud_requests.idle.leave()


@pytest.mark.asyncio
@pytest.mark.parametrize("writable", [False, True])
async def test_idle_deadline_is_not_request_authority(tmp_path, monkeypatch, writable):
    async with owner(tmp_path, monkeypatch, writable=writable) as (sup, h):
        relay = sup._daemon.cloud_requests
        live = h._cloud_requests
        assert live._writable() is writable and (relay.segment is not None) is writable
        assert (await beat(sup))["idle_quiet"] is True
        if not writable:
            assert live.page()["capabilities"] == ["read"]
        op = {"idle": "probe", "sid": DAEMON, "pid": os.getpid(), "cloud": SID, "generation": 3}
        assert not await relay.dispatch(DAEMON, op)
        assert not await relay.dispatch(DAEMON, {**op, "idle_cutoff_ns": time.monotonic_ns() - 1})
        relay.idle_segment = replace(relay.idle_segment, roll_ns=time.time_ns() - 1)
        assert (await beat(sup))["idle_quiet"] is False
        assert live._writable() is writable


@pytest.mark.asyncio
@pytest.mark.parametrize("idle_id", [None, "invalid", "9" * 32])
async def test_missing_invalid_or_mismatched_idle_id_vetoes(tmp_path, monkeypatch, idle_id):
    async with owner(tmp_path, monkeypatch, idle_id=idle_id) as (sup, h):
        assert h._cloud_requests._writable()
        body = await beat(sup)
        assert body["idle_quiet"] is False and "idle_epoch" not in body


@pytest.mark.asyncio
async def test_quiet_clock_then_manual_stop(tmp_path, monkeypatch):
    async with owner(tmp_path, monkeypatch) as (sup, h):
        entry = sup._daemon.table.entries[os.getpid()]
        start = time.time()
        monkeypatch.setattr(time, "time", lambda: entry.record.heartbeat_at)
        initial = await beat(sup)
        assert initial["daemon_session_id"] == DAEMON and initial["idle_seq"] == 1
        for tick in range(1, 41):
            entry.record = replace(entry.record, heartbeat_at=start + 15 * tick)
            sample = await beat(sup)
            assert sample == {**initial, "idle_seq": tick + 1}
            assert sample["idle_quiet"] is True
        assert entry.record.heartbeat_at - start == 600
        assert not sup.state.drain_event.is_set()  # samples alone never retire an owner

        async def stop(endpoint, body, *, timeout):
            assert endpoint == "heartbeat" and not body["idle_quiet"]
            assert body["daemon_session_id"] == DAEMON and body["idle_seq"] == 42
            return 200, {**NORMAL, "should_hibernate": True}, None

        monkeypatch.setattr(sup.control, "post", stop)
        enqueue(h)
        await sup._heartbeat_once()
        assert sup.state.drain_kind == "server_hibernate" and not h._retiring_cause


@pytest.mark.asyncio
async def test_settled_child_delivering_is_not_quiet(tmp_path, monkeypatch):
    async with owner(tmp_path, monkeypatch) as (sup, h):
        jobs = h._session.jobs
        started, release, done = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def run(*args):
            return "done"

        async def sink(*args):
            started.set()
            await release.wait()
            done.set()

        jobs.register_delivery_sink("child", sink)
        ident = jobs.register("task", "local", run, registrant_id="child")
        try:
            await asyncio.wait_for(started.wait(), 5)
            assert jobs.get(ident).status == "completed" and jobs._deliveries_in_flight == 1
            assert (await beat(sup))["idle_quiet"] is False
        finally:
            release.set()
            await asyncio.wait_for(done.wait(), 5)
        assert jobs._deliveries_in_flight == 0


@asynccontextmanager
async def checkpoint(
    tmp_path, monkeypatch, decisions, *, failure="", writable=True, roll=False, matched=True
):
    # Only the services are inert. Exercise a real local turn, owner latch,
    # archive creation, checksums and supervisor drain, never a live account.
    from local_operator.analytics import recorder
    from tests.unit.session import test_session

    monkeypatch.setattr(recorder, "_recorder", None)
    transcript = test_session.Transcript
    directory = tmp_path / "cfg" / "sessions" / DAEMON
    monkeypatch.setattr(test_session, "Transcript", lambda _: transcript(directory))
    async with owner(tmp_path, monkeypatch, writable=writable, matched=matched) as (sup, h):
        assert await h.run_headless_prompt("fixture")
        if h._completion_task:
            await h._completion_task
        sup.state.turn_counter = 1
        monkeypatch.setattr(sup, "_loopback_client", _HistoryLoopback())
        ctl = sup.control
        posts: list[tuple[str, dict[str, Any]]] = []
        saved = {}

        async def put(url, path, size):
            saved[url.rsplit("/", 1)[1]] = hashlib.sha256(path.read_bytes()).hexdigest()
            return path.stat().st_size == size

        async def post(path, body, *, timeout):
            posts.append((path, dict(body)))
            if path == "heartbeat":
                assert body["cloud_session_id"] == SID and body["active_generation"] == 3
                if roll:
                    assert not body["idle_quiet"] and "idle_action" not in body
                    return 200, NORMAL, None
                if "idle_action" in body:
                    if not h._retiring_cause:
                        assert (
                            body["idle_action"] == "abort"
                            and h._cloud_requests.idle._released == OFFER
                        )
                    else:
                        assert h._retiring_cause == "cloud-idle"
                    return 200, decisions.pop(0), None
                if failure == "race":
                    h._cloud_requests.idle.enter()
                    h._cloud_requests.idle.leave()
                return 200, {**NORMAL, "idle_offer": OFFER}, None
            if not roll:
                assert h._retiring_cause == "cloud-idle"
            if path == "snapshot-url":
                ident = str(uuid.uuid4())
                return 200, {"snapshot_id": ident, "url": f"https://snapshot.invalid/{ident}"}, None
            if path == "snapshot-complete":
                assert saved[body["snapshot_id"]] == body["sha256"]
                return 200, {"snapshot_id": body["snapshot_id"], "recorded": True}, None
            if path == "sync":
                assert body["daemon_session_id"] == DAEMON and "roll_ready" not in body
                if not roll:
                    assert body["idle_offer"] == OFFER
            if path == "sync" and "latest_snapshot" in body:
                pair = body["latest_snapshot"]
                if pair:
                    for part in ("workspace", "session"):
                        assert saved[pair[f"{part}_snapshot_id"]] == pair[f"{part}_sha256"]
                if not roll:
                    assert len(saved) == 2
                if failure == "pair":
                    return 200, {"accepted": False}, None
                if failure == "lost":
                    raise TimeoutError("pair response lost")
                if failure == "wake":
                    h._session._resume_catchup_text = "pending"
            return 200, {"ok": True, "accepted": True, "mirror_committed": True}, None

        monkeypatch.setattr(ctl, "post", post)
        monkeypatch.setattr(sup, "_put_presigned_bytes", put)
        try:
            yield sup, h, posts
        finally:
            recorder.get_recorder().close()


@pytest.mark.asyncio
@pytest.mark.parametrize("loss", ["", "stale", "socket", "exit", "superseded", "seal-refused"])
async def test_roll_requires_owner_through_checkpoint(tmp_path, monkeypatch, loss):
    async with checkpoint(tmp_path, monkeypatch, [], roll=True, matched=loss != "exit") as (
        sup,
        h,
        posts,
    ):
        async with watched(sup, tmp_path) if loss == "exit" else nullcontext() as reap:
            relay = sup._daemon.cloud_requests
            assert sup.control and sup._idle and sup._idle.pid
            original = sup.control.post

            async def during_pair(path, body, *, timeout):
                if path == "sync" and body.get("latest_snapshot") and not body.get("status"):
                    if loss == "exit":
                        assert reap is not None
                        await reap()
                    elif loss == "stale":
                        entry = sup._daemon.table.entries[os.getpid()]
                        entry.record = replace(entry.record, heartbeat_at=0)
                    elif loss == "socket":
                        relay._channels[DAEMON].sock.close()
                result = await original(path, body, timeout=timeout)
                if path == "sync" and body.get("status") == "drain-complete":
                    if loss == "superseded":
                        # Even a writer changing just one hash must revoke the vote.
                        sup.state.latest_snapshot_pair["session_sha256"] = "a" * 64
                    elif loss == "seal-refused":
                        return 200, {"ok": True, "accepted": False, "mirror_committed": True}, None
                return result

            monkeypatch.setattr(sup.control, "post", during_pair)
            # The ordinary request cutoff has passed; the private liveness
            # probe must neither grant writes nor extend the quiet reservation.
            relay.idle_segment = replace(relay.idle_segment, roll_ns=time.time_ns() - 1)
            assert not await relay.idle(DAEMON, sup._idle.pid, "probe")
            sup.state.begin_drain("segment_roll")
            assert await sup._perform_drain() == 0
            assert posts[0][0] == "heartbeat" and posts[0][1]["idle_owner"] == "live"
            assert posts[1][1]["status"] == "draining"
            assert posts[-2][1]["status"] == "drain-complete"
            assert posts[-2][1]["latest_snapshot"]["session_snapshot_id"]
            endpoint, receipt = posts[-1]
            assert endpoint == "drain-complete" and receipt["snapshot_committed"]
            assert receipt["roll_ready"] is (not loss)
            assert ("latest_snapshot" in receipt) is (not loss)
            if not loss:
                assert (
                    receipt["latest_snapshot"]
                    == posts[-2][1]["latest_snapshot"]
                    == posts[-3][1]["latest_snapshot"]
                )
                assert set(receipt) == {
                    "cloud_session_id",
                    "active_generation",
                    "daemon_session_id",
                    "roll_ready",
                    "mirror_committed",
                    "snapshot_committed",
                    "latest_snapshot",
                }
            assert not relay.owns(DAEMON, sup._idle.pid) and not h._retiring_cause


@pytest.mark.asyncio
async def test_roll_joins_dirty_writer_before_minting_final_pair(tmp_path, monkeypatch):
    from local_operator.remote_compute import runner

    async with checkpoint(tmp_path, monkeypatch, [], roll=True) as (sup, _, posts):
        assert sup.control and sup._idle
        post = sup.control.post
        held, release = asyncio.Event(), asyncio.Event()

        async def hold_dirty(path, body, *, timeout):
            if path == "sync" and body.get("latest_snapshot") and not held.is_set():
                held.set()
                await release.wait()
            return await post(path, body, timeout=timeout)

        monkeypatch.setattr(sup.control, "post", hold_dirty)
        monkeypatch.setattr(runner, "DIRTY_SNAPSHOT_INTERVAL_S", 0)
        (sup.workspace_root / "dirty").write_text("updated")
        dirty = asyncio.create_task(sup._snapshot_loop())
        try:
            await asyncio.wait_for(held.wait(), 5)
            sup.state.begin_drain("segment_roll")
            drain = asyncio.create_task(sup._perform_drain())
            await asyncio.sleep(0)
            assert not drain.done() and sup._idle.checkpoint.locked()
        finally:
            release.set()
            await asyncio.wait_for(dirty, 5)
        assert await asyncio.wait_for(drain, 10) == 0
        draining = next(i for i, (_, b) in enumerate(posts) if b.get("status") == "draining")
        assert sum(p == "snapshot-url" for p, _ in posts[:draining]) == 2
        assert sum(p == "snapshot-url" for p, _ in posts[draining:]) == 2
        assert posts[draining - 2][0] == "sync" and posts[draining - 1][0] == "heartbeat"
        first = posts[draining - 2][1]["latest_snapshot"]
        pair = posts[-3][1]["latest_snapshot"]
        for part in ("workspace", "session"):
            assert first[f"{part}_snapshot_id"] != pair[f"{part}_snapshot_id"]
        assert posts[-2][1]["status"] == "drain-complete" and posts[-1][1]["roll_ready"]
        assert (
            sup.state.latest_snapshot_pair
            == pair
            == posts[-2][1]["latest_snapshot"]
            == posts[-1][1]["latest_snapshot"]
        )


@pytest.mark.asyncio
async def test_refused_drain_cannot_mint_roll_pair(tmp_path, monkeypatch):
    async with checkpoint(tmp_path, monkeypatch, [], roll=True) as (sup, _, posts):
        assert sup.control
        post = sup.control.post

        async def refuse(path, body, *, timeout):
            result = await post(path, body, timeout=timeout)
            if body.get("status") == "draining":
                return 200, {"ok": True, "accepted": False}, None
            return result

        monkeypatch.setattr(sup.control, "post", refuse)
        sup.state.begin_drain("server_roll")
        assert await sup._perform_drain() == 1
        assert [p for p, _ in posts] == ["heartbeat", "sync"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["race", "pair", "wake", "lost"])
async def test_changed_owner_or_bad_pair_cannot_commit(tmp_path, monkeypatch, failure):
    async with checkpoint(tmp_path, monkeypatch, [None, ABORTED], failure=failure) as (
        sup,
        h,
        posts,
    ):
        await sup._heartbeat_once()
        assert posts[0][1]["idle_quiet"] is True
        assert sup._idle
        if failure == "race":
            assert len(posts) == 1  # no pair could have been published
        else:
            assert "latest_snapshot" in posts[-2][1]
            assert posts[-1][1]["idle_action"] == "abort"
            assert sup._idle.committing and not sup._idle.released.is_set()
            await sup._heartbeat_once()
            beats = [body for path, body in posts if path == "heartbeat"]
            assert [b.get("idle_action") for b in beats] == [None, "abort", "abort"]
            assert [b["idle_seq"] for b in beats] == [1, 2, 3]
            for abort in beats[1:]:
                assert abort["idle_owner"] == "unknown" and abort["idle_offer"] == OFFER
                assert abort["idle_quiet"] is False and "idle_epoch" not in abort
                assert "idle_snapshot_id" not in abort
        assert not h._retiring_cause and not sup.state.drain_event.is_set()
        assert sup._idle.released.is_set() and not sup._idle.offer


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["late-seal", "eof-at-pair"])
async def test_lost_abort_preserves_owner_fence(tmp_path, monkeypatch, failure):
    async with checkpoint(tmp_path, monkeypatch, [None, ABORTED]) as (sup, h, posts):
        assert sup.control and sup._idle
        relay = sup._daemon.cloud_requests
        channel = relay._channels[DAEMON]
        resume, split = asyncio.Event(), asyncio.Event()
        original_send, original_post = _Channel.send, sup.control.post

        async def send(self, data):
            if h._cloud_requests.idle._sealed and data.get("result", {}).get("offer") == OFFER:
                frame = self.frame(data)
                await asyncio.get_running_loop().sock_sendall(self.sock, frame[:2])
                split.set()
                await resume.wait()
                await asyncio.get_running_loop().sock_sendall(self.sock, frame[2:])
                return
            await original_send(self, data)

        async def post(path, body, *, timeout):
            result = await original_post(path, body, timeout=timeout)
            if path == "sync" and "latest_snapshot" in body:
                assert h._cloud_requests.idle._publishing
                if failure == "eof-at-pair":
                    assert h._cloud_request_task is not None
                    channel.sock.close()
                    await asyncio.wait_for(asyncio.shield(h._cloud_request_task), 3)
                    return 0, None, None
            return result

        monkeypatch.setattr(sup.control, "post", post)
        monkeypatch.setattr(_Channel, "send", send)
        monkeypatch.setattr(wire, "RPC_SECONDS", 0.25)
        try:
            await sup._heartbeat_once()
        finally:
            resume.set()
        if failure == "late-seal":
            assert split.is_set() and channel.idle_reader
            await asyncio.wait_for(asyncio.shield(channel.idle_reader), 3)
            assert not await relay.idle(DAEMON, os.getpid(), "release", offer=OFFER)
        assert posts[-1][1]["idle_action"] == "abort" and sup._idle.committing
        assert h._retiring_cause == "cloud-idle" and not sup._idle.released.is_set()
        command = str(uuid.uuid4())
        before = h._session._owner_turn_admission
        with pytest.raises(RuntimeRetiring):
            await h.prompt("retry", command_id=command, wait_complete=True)
        assert h._session._owner_turn_admission == before
        await sup._heartbeat_once()
        assert posts[-1][1]["idle_action"] == "abort" and posts[-1][1]["idle_seq"] == 3
        if failure == "eof-at-pair":
            assert sup._idle.committing and h._retiring_cause == "cloud-idle"
        else:
            assert sup._idle.released.is_set() and not h._retiring_cause
            await h.prompt("retry", command_id=command, wait_complete=True)
            assert await h.prompt("retry", command_id=command) == "already admitted"
            assert h._session._owner_turn_admission == before + 1


@pytest.mark.asyncio
async def test_approval_survives_uncertain_release(tmp_path, monkeypatch):
    # A new approval cannot open under the retirement latch. It CAN open
    # after a real abort releases the latch but the local receipt is lost.
    async with checkpoint(tmp_path, monkeypatch, [None, ABORTED, ABORTED]) as (sup, h, posts):
        assert sup._idle
        await sup._heartbeat_once()
        assert posts[-1][1]["idle_action"] == "commit" and h._retiring_cause == "cloud-idle"
        relay = sup._daemon.cloud_requests
        idle = relay.idle

        async def lose_release(*args, **kwargs):
            assert await idle(*args, **kwargs) == {"released": OFFER}
            return {}

        with monkeypatch.context() as patch:
            patch.setattr(relay, "idle", lose_release)
            await sup._heartbeat_once()
        assert not h._retiring_cause and sup._idle.committing
        gate = asyncio.create_task(h._approval_gate("bash", "review"))
        try:
            await asyncio.sleep(0)
            assert h._pending_futures and not gate.done()
            await sup._heartbeat_once()
            replay = posts[-1][1]
            assert replay["idle_action"] == "abort" and replay["idle_seq"] == 4
            assert replay["idle_owner"] == "unknown" and not sup._idle.committing
            await sup._heartbeat_once()
            busy = posts[-1][1]
            assert busy["idle_owner"] == "live" and not busy["idle_quiet"]
            assert not gate.done() and h._pending_futures
        finally:
            gate.cancel()
            await asyncio.gather(gate, return_exceptions=True)


@pytest.mark.asyncio
async def test_lost_decision_never_rolls_on_external_drain(tmp_path, monkeypatch):
    async with checkpoint(tmp_path, monkeypatch, [None]) as (sup, h, posts):
        await sup._heartbeat_once()
        assert posts[-1][1]["idle_action"] == "commit"
        sent = len(posts)
        sup.state.begin_drain("segment_roll")
        assert await sup._perform_drain() == 1
        assert len(posts) == sent and h._retiring_cause == "cloud-idle"


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [COMMITTED, ABORTED])
@pytest.mark.parametrize("writable", [False, True])
async def test_known_checkpoint_only_and_lost_commit(tmp_path, monkeypatch, result, writable):
    wrong = {**ABORTED, "idle_offer": "f" * 32}
    async with checkpoint(tmp_path, monkeypatch, [None, wrong, result], writable=writable) as (
        sup,
        h,
        posts,
    ):
        await sup._heartbeat_once()
        assert [name for name, _ in posts] == [
            "heartbeat",
            "sync",
            "snapshot-url",
            "snapshot-complete",
            "snapshot-url",
            "snapshot-complete",
            "sync",
            "heartbeat",
        ]
        pair, commit = posts[-2][1]["latest_snapshot"], posts[-1][1]
        assert commit["idle_snapshot_id"] == pair["session_snapshot_id"]
        assert commit["idle_action"] == "commit" and commit["idle_offer"] == OFFER
        assert commit["idle_epoch"] == posts[0][1]["idle_epoch"]
        await sup._heartbeat_once()
        assert posts[-1][1]["idle_action"] == "abort"
        assert not sup.state.drain_event.is_set()
        with pytest.raises(RuntimeRetiring):
            h._cloud_requests.idle.enter()
        with pytest.raises(RuntimeRetiring):
            await h.prompt("late prompt", command_id=str(uuid.uuid4()), wait_complete=True)
        await sup._heartbeat_once()
        assert h._cloud_requests._writable() is writable
        beats = [body for path, body in posts if path == "heartbeat"]
        assert [b.get("idle_action") for b in beats] == [None, "commit", "abort", "abort"]
        assert [b["idle_seq"] for b in beats] == [1, 2, 3, 4]
        assert [b["idle_owner"] for b in beats] == ["live", "live", "unknown", "unknown"]
        assert all(b["daemon_session_id"] == DAEMON for b in beats)
        if result == COMMITTED:
            assert sup.state.drain_kind == "idle_hibernate"
            assert await sup._perform_drain() == 0
            assert posts[-1][0] == "drain-complete" and posts[-1][1]["roll_ready"] is False
            assert "latest_snapshot" not in posts[-1][1]
            assert all(body.get("status") != "draining" for _, body in posts)
        else:
            assert not h._retiring_cause and not sup.state.drain_event.is_set()
            assert await h.run_headless_prompt("still open")
