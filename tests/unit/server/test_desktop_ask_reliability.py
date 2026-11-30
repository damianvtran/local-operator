"""Workstream 2 regression suite: Ask answering reliability (``a-78c0``) & dedicated ask lane.

Structural invariants and negative controls covered here:
1. Runtime dedicated ask lane (``conn.ask_chain`` + unchained ``approval_answer`` /
   ``ask_answer`` + ``welcome`` ``capabilities.ask_lane``):
   - A parked prompt on ``conn.op_chain`` never blocks ``ask_respond``,
     ``approval_answer``, or ``ask_answer`` on the same live connection.
   - Queued-ask mutations (``ask_respond`` -> ``ask_revise``) keep strict FIFO
     order on ``conn.ask_chain`` while remaining decoupled from ``conn.op_chain``.
2. Self-healing, fast ``AttachedSession._ask_control_client()``:
   - Reuses live synced ``self._client`` with 0 dials when ``ask-lane-v1`` is
     advertised (and when idle on pre-upgrade owners), while opening a separate
     control socket on busy pre-upgrade owners.
   - ``a-78c0`` stale/retiring located record: ``ConnectionError`` on the
     one-shot dial closes the throwaway socket and falls through to recovery /
     rebind instead of firing upfront 503.
   - ``a-78c0`` mid-recovery (``_recovering == True``): waits on
     ``_runtime_ready`` bounded by ``DESKTOP_ASK_CONTROL_DEADLINE_S`` instead
     of hitting bare ``_ensure_bound()``'s no-op, succeeding when recovery
     lands (and rebinding if recovery gives up into cold state).
   - Negative / security control: a truly dead, unspawnable owner still answers
     ``503 runtime_unreachable`` over the real desktop ``/answers`` route and
     NEVER writes directly to ``asks.jsonl``.
3. Decoupled Team Bridge maintenance on ask RPC ACKs:
   - ``ServingSessionHandle.ask_respond`` / ``ask_revise`` / ``ask_decline`` /
     ``ask_dismiss`` / ``bridge_decide`` ACK immediately while a stubbed
     ``_refresh_stale_pending_standing`` blocks on an ``asyncio.Event``.
   - Once released, the single-flight background maintenance task runs
     standing refresh + off-loop (worker thread) 24 h transcript scan, coalesces
     overlapping triggers, and cancels cleanly on ``Session.dispose()``.
   - Default ``Session.reconcile_asks()`` (without ``schedule_bridge_maintenance``)
     retains unchanged synchronous behavior.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest

from local_operator.asks import policy as ask_policy
from local_operator.asks import store as ask_store
from local_operator.mobile.attach_client import AttachClient
from local_operator.session import attached as attached_mod
from local_operator.session.attached import ASK_LANE_CAPABILITY, AttachedSession
from local_operator.session.owner import SessionOwner
from local_operator.session.runtime import registry
from local_operator.harness.approval import (
    mint_operator_cap,
    operator_nonce,
    request_proof,
)
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from tests.unit.server.test_desktop_read_without_owner import (
    DEADLOCK_GUARD_S,
    TOKEN,
    _Harness,
)
from tests.unit.session.runtime.test_daemon_serving_plane import (
    _recording_stream,
    make_session,
)
from tests.unit.session.runtime.test_server import FakeHandle, _until, _wait_record
from tests.unit.session.test_ownerless_read import (
    _cold_viewer,
    _FakeOwner,
    _publish_live,
    _record,
    _seed,
)


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)


class _ParkedTurnAskHandle(FakeHandle):
    """Handle that parks ``prompt`` on an event and optionally parks ``ask_respond``."""

    def __init__(self, *, park_ask_respond: bool = False) -> None:
        super().__init__()
        self.prompt_entered = threading.Event()
        self.release_prompt = threading.Event()
        self.ask_respond_entered = threading.Event()
        self.release_ask_respond = threading.Event()
        self.park_ask_respond = park_ask_respond
        self.ask_order: list[str] = []

    async def prompt(self, text: str, images: Any = None, command_id: str | None = None) -> str:
        self.calls.append(("prompt", (text,), {}))
        self.prompt_entered.set()
        await asyncio.to_thread(self.release_prompt.wait, 10.0)
        return "prompt ok"

    async def ask_respond(self, ask_id: str, answers: Any, by: str = "") -> str:
        self.ask_order.append(f"respond:{ask_id}:enter")
        self.ask_respond_entered.set()
        if self.park_ask_respond:
            await asyncio.to_thread(self.release_ask_respond.wait, 10.0)
        self.ask_order.append(f"respond:{ask_id}:exit")
        return "answered"

    async def ask_revise(self, ask_id: str, answers: Any, by: str = "") -> str:
        self.ask_order.append(f"revise:{ask_id}:enter")
        self.ask_order.append(f"revise:{ask_id}:exit")
        return "revised"

    async def ask_decline(self, ask_id: str, by: str = "") -> str:
        self.ask_order.append(f"decline:{ask_id}")
        return "declined"

    async def ask_dismiss(self, ask_id: str, by: str = "", reason: str | None = None) -> str:
        self.ask_order.append(f"dismiss:{ask_id}")
        return "dismissed"

    async def bridge_decide(self, ask_id: str, question_id: str, word: str) -> str:
        self.ask_order.append(f"bridge:{ask_id}:{question_id}:{word}")
        return "decided"


class _AnsweringFakeOwner(_FakeOwner):
    """Loopback owner double that also ACKs queued-ask frames."""

    def __init__(self, *args: Any, advertise_ask_lane: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.advertise_ask_lane = advertise_ask_lane
        self.ask_frames: list[dict[str, Any]] = []

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.conns += 1
        self._writers.append(writer)
        try:
            await reader.readline()  # attach auth frame
            if self.mute:
                while await reader.readline():
                    pass
                return
            welcome: dict[str, Any] = {
                "op": "welcome",
                "data": {
                    "session_id": self.welcome_session_id,
                    "cwd": self.cwd,
                    "pid": 0,
                },
            }
            if self.advertise_ask_lane:
                welcome["capabilities"] = {"ask_lane": True}
            await self._write(writer, welcome)
            if self.sync_on_connect:
                await self._write(writer, self._sync_frame())
            while True:
                line = await reader.readline()
                if not line:
                    return
                try:
                    frame = json.loads(line.decode("utf-8", "replace"))
                except ValueError:
                    continue
                op = frame.get("op")
                if op == "desktop_watch":
                    self.watch_calls += 1
                    if self.answer_watch:
                        await self._write(
                            writer, {"op": "ack", "req": frame.get("req"), "data": {}}
                        )
                elif op in ("ask_respond", "ask_revise", "ask_decline", "ask_dismiss"):
                    self.ask_frames.append(frame)
                    await self._write(
                        writer,
                        {
                            "op": "ack",
                            "req": frame.get("req"),
                            "detail": "answered",
                            "surface": "desktop",
                        },
                    )
        finally:
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# 1. Runtime dedicated ask lane (conn.ask_chain + unchained live gates)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ask_lane_bypasses_parked_prompt_and_advertises_welcome_capability() -> None:
    """Queued asks + live gate answers ACK while a prompt is parked on ``op_chain``."""
    handle = _ParkedTurnAskHandle()
    cap = mint_operator_cap()
    runtime = RuntimeServer(handle, kind="tui", operator_cap=cap)
    runtime.start()
    writer = None
    try:
        record = await _wait_record()
        assert ASK_LANE_CAPABILITY in record.capabilities

        # Verify welcome frame directly advertises ``capabilities.ask_lane == True``.
        nonce = operator_nonce()
        reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port)
        writer.write(
            json.dumps(
                {
                    "key": record.control_key,
                    "client": "daemon",
                    "locality": "local",
                    "operator_nonce": nonce,
                }
            ).encode()
            + b"\n"
        )
        await writer.drain()
        raw_welcome = await asyncio.wait_for(reader.readline(), timeout=5.0)
        welcome = json.loads(raw_welcome.decode("utf-8"))
        assert welcome.get("capabilities", {}).get("ask_lane") is True, welcome
        salt = str(welcome.get("operator_salt") or "")
        assert salt, f"expected operator_salt on welcome: {welcome}"
        proof = request_proof(cap, client_nonce=nonce, server_salt=salt)

        # Park a prompt on ``conn.op_chain``.
        writer.write(json.dumps({"op": "prompt", "req": 1, "text": "hold turn"}).encode() + b"\n")
        await writer.drain()
        assert await asyncio.to_thread(handle.prompt_entered.wait, 5.0), "prompt never parked"

        # Send ask_respond (conn.ask_chain), approval_answer & ask_answer (unchained)
        # on the SAME connection while prompt req=1 is still parked.
        for frame in (
            {"op": "ask_respond", "req": 2, "ask_id": "a-78c0", "answers": {"q0": ["yes"]}},
            {
                "op": "approval_answer",
                "req": 3,
                "request_id": "g-1",
                "approved": True,
                "operator_cap": proof,
            },
            {"op": "ask_answer", "req": 4, "request_id": "g-2", "value": "ok", "question_index": 0},
        ):
            writer.write(json.dumps(frame).encode() + b"\n")
        await writer.drain()

        ack_ask = await asyncio.wait_for(_until(reader, "ack", 2), timeout=5.0)
        ack_approval = await asyncio.wait_for(_until(reader, "ack", 3), timeout=5.0)
        ack_live = await asyncio.wait_for(_until(reader, "ack", 4), timeout=5.0)
        assert ack_ask["detail"] == "answered"
        assert ack_approval["op"] == "ack"
        assert ack_live["op"] == "ack"
        assert not handle.release_prompt.is_set(), "all ask ops must ACK while op_chain is parked"

        handle.release_prompt.set()
        ack_prompt = await asyncio.wait_for(_until(reader, "ack", 1), timeout=5.0)
        assert ack_prompt["detail"] == "prompt ok"
    finally:
        handle.release_prompt.set()
        if writer is not None:
            writer.close()
        runtime.close()


@pytest.mark.asyncio
async def test_ask_chain_preserves_fifo_order_among_ask_mutations() -> None:
    """``ask_respond`` -> ``ask_revise`` stay strictly FIFO on ``conn.ask_chain``."""
    handle = _ParkedTurnAskHandle(park_ask_respond=True)
    cap = mint_operator_cap()
    runtime = RuntimeServer(handle, kind="tui", operator_cap=cap)
    runtime.start()
    writer = None
    try:
        record = await _wait_record()
        nonce = operator_nonce()
        reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port)
        writer.write(
            json.dumps(
                {
                    "key": record.control_key,
                    "client": "daemon",
                    "locality": "local",
                    "operator_nonce": nonce,
                }
            ).encode()
            + b"\n"
        )
        await writer.drain()
        welcome = json.loads((await asyncio.wait_for(reader.readline(), timeout=5.0)).decode())
        proof = request_proof(
            cap, client_nonce=nonce, server_salt=str(welcome.get("operator_salt") or "")
        )

        writer.write(
            json.dumps(
                {"op": "ask_respond", "req": 1, "ask_id": "a-fifo", "answers": {"q0": ["first"]}}
            ).encode()
            + b"\n"
        )
        await writer.drain()
        assert await asyncio.to_thread(handle.ask_respond_entered.wait, 5.0)

        # Enqueue ask_revise behind the parked ask_respond, PLUS an unchained
        # approval_answer to prove unchained live gates are NOT blocked by ask_chain.
        writer.write(
            json.dumps(
                {"op": "ask_revise", "req": 2, "ask_id": "a-fifo", "answers": {"q0": ["second"]}}
            ).encode()
            + b"\n"
        )
        writer.write(
            json.dumps(
                {
                    "op": "approval_answer",
                    "req": 3,
                    "request_id": "g-9",
                    "approved": True,
                    "operator_cap": proof,
                }
            ).encode()
            + b"\n"
        )
        await writer.drain()

        ack_gate = await asyncio.wait_for(_until(reader, "ack", 3), timeout=5.0)
        assert ack_gate["op"] == "ack"
        # ask_revise MUST NOT have entered yet while ask_respond is still parked.
        assert handle.ask_order == ["respond:a-fifo:enter"], handle.ask_order

        handle.release_ask_respond.set()
        assert (await asyncio.wait_for(_until(reader, "ack", 1), timeout=5.0))["detail"] == (
            "answered"
        )
        assert (await asyncio.wait_for(_until(reader, "ack", 2), timeout=5.0))["detail"] == (
            "revised"
        )
        assert handle.ask_order == [
            "respond:a-fifo:enter",
            "respond:a-fifo:exit",
            "revise:a-fifo:enter",
            "revise:a-fifo:exit",
        ]
    finally:
        handle.release_ask_respond.set()
        if writer is not None:
            writer.close()
        runtime.close()


# ---------------------------------------------------------------------------
# 2. Live-client reuse & a-78c0 self-healing _ask_control_client()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_warm_synced_client_with_ask_lane_reuses_live_socket_with_zero_dials() -> None:
    """Warm ask on a synced ``ask-lane-v1`` owner pays 0 locate() and 0 make_client() calls."""
    facade = AttachedSession.__new__(AttachedSession)
    facade._surface = "desktop"
    facade._session_id = "s-reuse"
    facade._recovering = False
    facade._ready_for_events = True
    live = Mock(spec=AttachClient, connected=True)
    # Even with an in-flight RPC in _pending, ask-lane-v1 guarantees HOL-safe reuse.
    live._pending = {1: object()}
    facade._client = cast(AttachClient, live)
    facade._runtime_record = cast(Any, SimpleNamespace(capabilities=[ASK_LANE_CAPABILITY]))
    owner = Mock(spec=SessionOwner)
    owner.placement = SimpleNamespace(is_local=True)
    facade._owner = cast(SessionOwner, owner)

    async with facade._ask_control_client() as client:
        assert client is live

    owner.locate.assert_not_called()
    owner.make_client.assert_not_called()
    live.close.assert_not_called()


@pytest.mark.asyncio
async def test_pre_upgrade_client_with_inflight_rpc_opens_separate_control_socket() -> None:
    """Negative control: an older runtime without ``ask-lane-v1`` avoids HOL by dialing fresh."""
    facade = AttachedSession.__new__(AttachedSession)
    facade._surface = "desktop"
    facade._session_id = "s-legacy-busy"
    facade._recovering = False
    facade._ready_for_events = True
    live = Mock(spec=AttachClient, connected=True)
    live._pending = {1: object()}  # parked op on legacy op_chain
    facade._client = cast(AttachClient, live)
    facade._runtime_record = cast(Any, SimpleNamespace(capabilities=[]))
    control = Mock(spec=AttachClient, connected=True)
    record = SimpleNamespace(pid=123, control_port=4567)
    owner = Mock(spec=SessionOwner)
    owner.placement = SimpleNamespace(is_local=True)
    owner.locate.return_value = (record, None)
    owner.make_client.return_value = control
    facade._owner = cast(SessionOwner, owner)
    facade._connect_client = AsyncMock()  # type: ignore[method-assign]

    async with facade._ask_control_client() as client:
        assert client is control
    control.close.assert_called_once()
    assert facade._client is live


@pytest.mark.asyncio
async def test_a78c0_stale_located_record_connection_error_recovers_and_succeeds(
    tmp_path: Path,
) -> None:
    """``a-78c0`` repro (a): stale record refuses connection -> falls through to bind & succeeds."""
    await _seed(tmp_path, session_id="s-a78c0-stale")
    stale_owner = _AnsweringFakeOwner("s-a78c0-stale", tmp_path, sync_on_connect=True)
    await stale_owner.start()
    stale_port = stale_owner.port
    await stale_owner.stop()  # port now refuses ConnectionRefusedError

    fresh_owner = _AnsweringFakeOwner(
        "s-a78c0-stale", tmp_path, sync_on_connect=True, answer_watch=True
    )
    await fresh_owner.start()
    try:
        stale_record = _record("s-a78c0-stale", stale_port, cwd=tmp_path)
        stale_record.pid = 700_001
        fresh_record = _record("s-a78c0-stale", fresh_owner.port, cwd=tmp_path)
        fresh_record.capabilities = [*fresh_record.capabilities, ASK_LANE_CAPABILITY]
        # Publish the live successor to the registry so engage_runtime discovers it.
        registry.publish(fresh_record, tmp_path)
        (tmp_path / "sessions" / "s-a78c0-stale" / ".session.pid").write_text(str(fresh_record.pid))

        viewer = await _cold_viewer(tmp_path, session_id="s-a78c0-stale")
        locate_calls = 0

        def _rotating_locate() -> tuple[Any, Any]:
            nonlocal locate_calls
            locate_calls += 1
            # First locate returns the stale/retired record (refuses connect);
            # subsequent locates (during fallback bind) return the live successor.
            if locate_calls == 1:
                return stale_record, None
            return fresh_record, None

        viewer._owner.locate = _rotating_locate  # type: ignore[method-assign]
        try:
            detail = await asyncio.wait_for(
                viewer.ask_respond("a-78c0", {"q0": ["proceed"]}), timeout=DEADLOCK_GUARD_S
            )
        finally:
            await viewer.dispose()

        assert detail == "answered"
        assert len(fresh_owner.ask_frames) == 1
        assert fresh_owner.ask_frames[0]["ask_id"] == "a-78c0"
        assert fresh_owner.ask_frames[0]["answers"] == {"q0": ["proceed"]}
    finally:
        await fresh_owner.stop()


@pytest.mark.asyncio
async def test_a78c0_ask_during_inflight_recovery_waits_for_owner_ready_and_succeeds(
    tmp_path: Path,
) -> None:
    """``a-78c0`` repro (b): ``_recovering == True`` waits on ``_runtime_ready`` and succeeds."""
    await _seed(tmp_path, session_id="s-a78c0-rec")
    owner = _AnsweringFakeOwner("s-a78c0-rec", tmp_path, sync_on_connect=True, answer_watch=True)
    await owner.start()
    try:
        viewer = await _cold_viewer(tmp_path, session_id="s-a78c0-rec")
        # Simulate in-flight recovery: no published record yet and _recovering=True.
        viewer._recovering = True
        viewer._runtime_ready.clear()
        viewer._owner.locate = lambda: (None, None)  # type: ignore[method-assign]

        # Prepare a real connected AttachClient to be installed when recovery finishes.
        fresh_record = _record("s-a78c0-rec", owner.port, cwd=tmp_path)
        fresh_record.capabilities = [*fresh_record.capabilities, ASK_LANE_CAPABILITY]
        recovered_client = viewer._owner.make_client(
            lambda _p: None, lambda _r: None, surface="desktop", frontend_state=False
        )
        await recovered_client.connect(fresh_record, "s-a78c0-rec")

        ask_task = asyncio.create_task(viewer.ask_respond("a-78c0-rec", {"q0": ["approve"]}))
        # Yield briefly so ask_task enters _await_owner_ready_for_ask and parks on _runtime_ready.
        await asyncio.sleep(0.05)
        assert not ask_task.done(), "must wait on _runtime_ready instead of firing immediate 503"

        # Complete recovery: install the connected client and signal _runtime_ready.
        viewer._client = recovered_client
        viewer._runtime_record = fresh_record
        viewer._ready_for_events = True
        viewer._recovering = False
        viewer._runtime_ready.set()

        try:
            detail = await asyncio.wait_for(ask_task, timeout=DEADLOCK_GUARD_S)
        finally:
            await viewer.dispose()

        assert detail == "answered"
        assert len(owner.ask_frames) == 1
        assert owner.ask_frames[0]["ask_id"] == "a-78c0-rec"
    finally:
        await owner.stop()


@pytest.mark.asyncio
async def test_a78c0_recovery_give_up_triggers_cold_bind_and_succeeds(tmp_path: Path) -> None:
    """When recovery gives up into cold state, ``_await_owner_ready_for_ask`` binds once."""
    await _seed(tmp_path, session_id="s-a78c0-giveup")
    owner = _AnsweringFakeOwner("s-a78c0-giveup", tmp_path, sync_on_connect=True, answer_watch=True)
    await owner.start()
    try:
        viewer = await _cold_viewer(tmp_path, session_id="s-a78c0-giveup")
        viewer._recovering = True
        viewer._runtime_ready.clear()
        fresh_record = _record("s-a78c0-giveup", owner.port, cwd=tmp_path)
        fresh_record.capabilities = [*fresh_record.capabilities, ASK_LANE_CAPABILITY]

        published = False

        def _locate() -> tuple[Any, Any]:
            return (fresh_record, None) if published else (None, None)

        viewer._owner.locate = _locate  # type: ignore[method-assign]

        ask_task = asyncio.create_task(viewer.ask_respond("a-78c0-giveup", {"q0": ["yes"]}))
        await asyncio.sleep(0.05)
        assert not ask_task.done()

        # Recovery gives up (releases facade cold) just as a successor publishes.
        registry.publish(fresh_record, tmp_path)
        (tmp_path / "sessions" / "s-a78c0-giveup" / ".session.pid").write_text(
            str(fresh_record.pid)
        )
        published = True
        viewer._recovering = False
        viewer._runtime_ready.set()

        try:
            detail = await asyncio.wait_for(ask_task, timeout=DEADLOCK_GUARD_S)
        finally:
            await viewer.dispose()

        assert detail == "answered"
        assert len(owner.ask_frames) == 1
        assert owner.ask_frames[0]["ask_id"] == "a-78c0-giveup"
    finally:
        await owner.stop()


@pytest.mark.asyncio
async def test_dead_unspawnable_owner_returns_503_unreachable_and_never_writes_asks_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Security negative control: unsigned HTTP answer NEVER writes directly to ``asks.jsonl``."""
    monkeypatch.setattr(attached_mod, "DESKTOP_ASK_CONTROL_DEADLINE_S", 0.4)
    monkeypatch.setattr(attached_mod, "_DESKTOP_ASK_CONTROL_RETRY_YIELD_S", 0.02)

    async with _Harness(tmp_path) as harness:
        assert harness.client is not None
        session_dir = ask_store.session_dir(tmp_path, harness.session_id)
        now = int(time.time() * 1000)
        queued_event = {
            "v": ask_store.EVENT_SCHEMA,
            "kind": ask_store.EVENT_QUEUED,
            "ask_id": "a-sec-neg",
            "at": now,
            "expires_at": now + 3_600_000,
            "timeout_s": 3600,
            "urgent": False,
            "questions": [{"id": "q0", "question": "Delete prod?", "options": [{"label": "yes"}]}],
        }
        assert ask_store.append_event(session_dir, queued_event) is True

        # Dead owner: published record with a closed port and no spawnable runtime.
        dead = _FakeOwner(harness.session_id, tmp_path)
        await dead.start()
        _publish_live(tmp_path, dead, session_id=harness.session_id)
        await dead.stop()

        response = await harness.client.post(
            f"/v1/desktop/sessions/{harness.session_id}/answers",
            json={"ask_id": "a-sec-neg", "answers": {"q0": ["yes"]}},
        )

    assert response.status_code == 503, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "runtime_unreachable", detail
    assert "retryable" not in detail, detail
    # Security invariant: zero answer events were appended directly to asks.jsonl.
    events = ask_store.read_events(session_dir)
    assert [e["kind"] for e in events] == [ask_store.EVENT_QUEUED], events


# ---------------------------------------------------------------------------
# 3. Decoupled Team Bridge maintenance from ask RPC ACKs
# ---------------------------------------------------------------------------


async def _no_ask(_questions: Any) -> Any:
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "op",
    ["ask_respond", "ask_revise", "ask_decline", "ask_dismiss", "bridge_decide"],
)
async def test_ask_rpc_acks_before_slow_bridge_maintenance_and_runs_scan_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    """Ask RPC ACKs immediately while Team Bridge HTTP refresh blocks on an Event."""
    monkeypatch.setattr(ask_policy, "NONBLOCKING_ASK", True)
    loop = asyncio.get_running_loop()
    loop_thread = threading.current_thread()
    session = make_session(tmp_path, _recording_stream([]))
    session.set_ask_handler(_no_ask)
    queue = session.ask_queue()
    assert queue is not None

    enqueued = queue.enqueue(
        [
            {
                "id": "q0",
                "question": "Proceed?",
                "options": [{"label": "yes"}, {"label": "no"}],
                "multi": False,
                "secret": False,
                "persist": False,
                "recommended": None,
            }
        ],
        None,
    )
    assert enqueued["ok"] is True
    ask_id = str(enqueued["details"]["ask_id"])

    # Stub a Team Bridge runtime and gate _refresh_stale_pending_standing on an Event.
    standing_entered = asyncio.Event()
    release_standing = asyncio.Event()
    standing_calls = 0
    scan_threads: list[threading.Thread] = []

    session.bridge_runtime = cast(Any, SimpleNamespace(config_dir=tmp_path))

    class _FakeBridgeStore:
        def __init__(self, _config_dir: Path) -> None:
            pass

        def active_owner(self) -> Any:
            return SimpleNamespace(account_id="acct-1")

    monkeypatch.setattr("local_operator.team_bridge.store.Store", _FakeBridgeStore)
    monkeypatch.setattr(
        "local_operator.team_bridge.authority.authority_fence", lambda _rt: None
    )

    class _EmptyIssuance:
        def __init__(self, _config_dir: Path) -> None:
            pass

        def pending(self, _owner: Any) -> list[Any]:
            return []

    monkeypatch.setattr("local_operator.team_bridge.ask_issuance.AskIssuance", _EmptyIssuance)

    async def _slow_standing(_owner: Any) -> dict[str, Any]:
        nonlocal standing_calls
        standing_calls += 1
        standing_entered.set()
        await release_standing.wait()
        return {}

    def _spy_scan(_now: float) -> list[Any]:
        scan_threads.append(threading.current_thread())
        return []

    monkeypatch.setattr(session, "_refresh_stale_pending_standing", _slow_standing)
    monkeypatch.setattr(session, "_scan_recent_bridge_rows", _spy_scan)
    if op == "bridge_decide":
        monkeypatch.setattr(
            session, "bridge_decide", lambda _a, _q, _w: {"ok": True}
        )

    handle = ServingSessionHandle(session, loop, cwd=str(tmp_path))
    try:
        if op == "ask_respond":
            result = await asyncio.wait_for(
                handle.ask_respond(ask_id, {"q0": ["yes"]}, by="desktop"), timeout=2.0
            )
            assert result == "answered"
        elif op == "ask_revise":
            result = await asyncio.wait_for(
                handle.ask_revise(ask_id, {"q0": ["yes"]}, by="desktop"), timeout=2.0
            )
            assert result == "answered"
        elif op == "ask_decline":
            result = await asyncio.wait_for(
                handle.ask_decline(ask_id, by="desktop"), timeout=2.0
            )
            assert result == "declined"
        elif op == "bridge_decide":
            result = await asyncio.wait_for(
                handle.bridge_decide(ask_id, "bmsg_1", "approve"), timeout=2.0
            )
            assert result == "decided"
        else:
            result = await asyncio.wait_for(
                handle.ask_dismiss(ask_id, by="desktop", reason="moot"), timeout=2.0
            )
            assert result == "dismissed"

        # ACK returned BEFORE release_standing was set!
        assert not release_standing.is_set()
        await asyncio.wait_for(standing_entered.wait(), timeout=2.0)
        assert standing_calls == 1

        # Trigger two overlapping scheduled reconciles while maintenance is parked:
        # single-flight coalescing must collapse them into at most ONE trailing rerun.
        await session.reconcile_asks(schedule_bridge_maintenance=True)
        await session.reconcile_asks(schedule_bridge_maintenance=True)
        task = session._bridge_ask_maintenance_task
        assert task is not None

        release_standing.set()
        await asyncio.wait_for(task, timeout=2.0)
        assert standing_calls == 2, f"expected 1 initial + 1 coalesced rerun, got {standing_calls}"
        assert len(scan_threads) == 2
        assert all(t is not loop_thread for t in scan_threads), (
            "24 h transcript repair scan must run off the session event loop"
        )
    finally:
        release_standing.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_background_bridge_maintenance_cancels_cleanly_on_session_dispose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Session.dispose()`` cancels an in-flight bridge maintenance task cleanly."""
    monkeypatch.setattr(ask_policy, "NONBLOCKING_ASK", True)
    session = make_session(tmp_path, _recording_stream([]))
    session.set_ask_handler(_no_ask)
    assert session.ask_queue() is not None
    session.bridge_runtime = cast(Any, SimpleNamespace(config_dir=tmp_path))

    entered = asyncio.Event()
    never = asyncio.Event()
    cancelled = False

    class _FakeBridgeStore:
        def __init__(self, _config_dir: Path) -> None:
            pass

        def active_owner(self) -> Any:
            return SimpleNamespace(account_id="acct-cancel")

    monkeypatch.setattr("local_operator.team_bridge.store.Store", _FakeBridgeStore)

    async def _blocked_standing(_owner: Any) -> dict[str, Any]:
        nonlocal cancelled
        entered.set()
        try:
            await never.wait()
        except asyncio.CancelledError:
            cancelled = True
            raise
        return {}

    monkeypatch.setattr(session, "_refresh_stale_pending_standing", _blocked_standing)

    await session.reconcile_asks(schedule_bridge_maintenance=True)
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    task = session._bridge_ask_maintenance_task
    assert task is not None and not task.done()

    await session.dispose()
    assert cancelled is True
    assert task.done()
    assert session._bridge_ask_maintenance_task is None


@pytest.mark.asyncio
async def test_default_reconcile_asks_remains_synchronous_for_direct_callers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default ``schedule_bridge_maintenance=False`` awaits bridge refresh inline."""
    monkeypatch.setattr(ask_policy, "NONBLOCKING_ASK", True)
    session = make_session(tmp_path, _recording_stream([]))
    session.set_ask_handler(_no_ask)
    assert session.ask_queue() is not None
    session.bridge_runtime = cast(Any, SimpleNamespace(config_dir=tmp_path))

    events: list[str] = []

    class _FakeBridgeStore:
        def __init__(self, _config_dir: Path) -> None:
            pass

        def active_owner(self) -> Any:
            return SimpleNamespace(account_id="acct-sync")

    monkeypatch.setattr("local_operator.team_bridge.store.Store", _FakeBridgeStore)

    async def _sync_standing(_owner: Any) -> dict[str, Any]:
        events.append("standing")
        return {}

    def _sync_retry() -> None:
        events.append("retry")

    monkeypatch.setattr(session, "_refresh_stale_pending_standing", _sync_standing)
    monkeypatch.setattr(session, "_retry_pending_bridge_issuances", _sync_retry)
    try:
        await session.reconcile_asks()
        assert events == ["standing", "retry"]
        assert session._bridge_ask_maintenance_task is None
    finally:
        await session.dispose()
