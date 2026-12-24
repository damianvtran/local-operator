"""P0 plumbing (mesh build plan §5): slow ops, the own-link guard, the slice hook.

Two real relays over real loopback TCP (the shared ``devices`` fixture), so what is
measured is the production reader/writer threads: "a ping answers while a slow op
runs" is a claim about ``PeerLink._handle``, and a stubbed link would only test the
stub. The slow handlers are stand-ins registered through the SAME hook a slice
module uses (``RelayServer.register_ops``), with ``replace=True`` because the
shipped slice modules have already claimed those names with their refusals.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import (
    credentials,
    definitions,
    file_index,
    mcpdefs,
    meshupdate,
    mobility,
    relay,
    skillsync,
    sync,
    types,
)
from tests.unit.network.test_relay_e2e import (  # noqa: F401 — fixtures by import
    _pair,
    devices,
)

Devices = tuple[relay.RelayServer, relay.RelayServer, str, int]


@pytest.fixture()
def pair(request: pytest.FixtureRequest) -> Devices:
    """The shared two-relay fixture under a name that does not shadow the import."""
    value: Devices = request.getfixturevalue("devices")
    return value


def _unstarted(root: Path) -> relay.RelayServer:
    return relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )


def _admin_link(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, register: Any
) -> tuple[relay.PeerLink, relay.RelayServer]:
    """Pair B into A as admin, let ``register(server_a)`` add handlers, and dial A.

    ``register_ops`` refuses once a relay has started, and the shared fixture
    starts A; so the registration here goes through the same hook with the
    started-guard lifted for the stand-in, which is the one liberty this file
    takes (the guard itself has its own test below).
    """
    server_a, server_b, host, port = pair
    record, _host, _port = _pair(pair, monkeypatch, role="admin")
    started, server_a._started = server_a._started, False  # noqa: SLF001
    try:
        register(server_a)
    finally:
        server_a._started = started  # noqa: SLF001
    link, reason = server_b.dial(
        record.network_id,
        host=f"{host}:{port}",
        epoch=record.epoch,
        expected_device=server_a.identity.device_id,
    )
    assert link is not None, reason
    return link, server_a


# ---------------------------------------------------------------------------
# A slow op does not stall the link
# ---------------------------------------------------------------------------


def test_a_ping_answers_while_a_slow_op_holds_its_handler(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finding-4 regression: inline, the reader is the thread in the handler,
    so the ping below would wait for the release. Off the reader it answers now."""
    entered = threading.Event()
    release = threading.Event()
    seen: dict[str, Any] = {}

    def slow_sync(link: relay.PeerLink, frame: dict[str, Any]) -> dict[str, Any]:
        seen["thread"] = threading.current_thread().name
        seen["remaining"] = relay.slow_op_remaining_s()
        entered.set()
        release.wait(20)
        return {"phase": frame.get("phase"), "bytes": 3}

    link, _server_a = _admin_link(
        pair,
        monkeypatch,
        lambda server: server.register_ops(
            {"net_sync": slow_sync}, slow={"net_sync": 30.0}, replace=True
        ),
    )
    try:
        answer: dict[str, Any] = {}
        requester = threading.Thread(
            target=lambda: answer.update(
                link.request({"op": "net_sync", "req": 501, "phase": "plan"}) or {}
            ),
            daemon=True,
        )
        requester.start()
        assert entered.wait(10), "the slow handler never ran"

        started = time.monotonic()
        pong = link.request({"op": "ping", "req": 502}, timeout=5.0)
        elapsed = time.monotonic() - started
        assert pong is not None and pong["detail"] == "pong", pong
        assert not release.is_set(), "the ping must answer while the slow op is still held"
        assert elapsed < 5.0

        release.set()
        requester.join(10)
        assert answer.get("op") == "ack" and answer["detail"] == {"phase": "plan", "bytes": 3}
        assert seen["thread"].startswith("mesh-slow"), seen
        assert seen["remaining"] is not None and 0 < seen["remaining"] <= 30.0
    finally:
        release.set()
        link.close("test")


def test_an_inline_op_still_runs_on_the_reader(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control: a handler registered WITHOUT ``slow`` is on the reader thread,
    which is what makes the test above a measurement rather than a tautology."""
    seen: dict[str, str] = {}

    def fast(link: relay.PeerLink, frame: dict[str, Any]) -> dict[str, Any]:
        seen["thread"] = threading.current_thread().name
        return {"ok": True}

    link, _server_a = _admin_link(
        pair, monkeypatch, lambda server: server.register_ops({"net_sync": fast}, replace=True)
    )
    try:
        reply = link.request({"op": "net_sync", "req": 511, "phase": "plan"}, timeout=5.0)
        assert reply is not None and reply["op"] == "ack", reply
        assert seen["thread"].startswith("mesh-read"), seen
    finally:
        link.close("test")


def test_an_overrunning_slow_op_answers_with_its_deadline_once(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The requester hears ``did not finish within`` at the OWNER's deadline, and
    the handler's late answer is dropped rather than sent as a second reply."""
    release = threading.Event()
    finished = threading.Event()

    def stuck(link: relay.PeerLink, frame: dict[str, Any]) -> dict[str, Any]:
        release.wait(20)
        finished.set()
        return {"late": True}

    link, _server_a = _admin_link(
        pair,
        monkeypatch,
        lambda server: server.register_ops(
            {"net_sync": stuck}, slow={"net_sync": 0.5}, replace=True
        ),
    )
    try:
        reply = link.request({"op": "net_sync", "req": 521, "phase": "fetch"})
        assert reply is not None and reply["op"] == "error", reply
        assert "did not finish within 0.5 s" in reply["message"]
        assert "ask for its status" in reply["message"], "it started, so it may still land"
        strays_before = link.stray_replies
        release.set()
        assert finished.wait(10)
        time.sleep(0.3)
        assert link.stray_replies == strays_before, "a second reply reached the requester"
    finally:
        release.set()
        link.close("test")


def test_the_requester_waits_past_the_default_for_a_slow_op(root: Path) -> None:
    server = _unstarted(root)
    try:
        assert server.slow_op_deadline("ping") is None
        assert server.slow_request_timeout("ping") is None
        deadline = server.slow_op_deadline("net_session_move")
        assert deadline is not None and deadline == mobility.MOVE_OP_DEADLINE_S
        assert server.slow_request_timeout("net_session_move") == (
            deadline + relay.SLOW_REPLY_MARGIN_S
        )
        assert deadline > server.settings.op_wait_s
    finally:
        server.stop()


def test_slow_admission_is_bounded(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Past the bound a slow op is refused at once, with a sentence, not queued."""
    monkeypatch.setattr(relay, "SLOW_OP_MAX_PENDING", 1)
    server = _unstarted(root)
    release = threading.Event()
    sent: list[dict[str, Any]] = []

    class _Link:
        link_id = "l_fake"

        def send(self, frame: dict[str, Any]) -> bool:
            sent.append(frame)
            return True

    def held(link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        release.wait(10)
        return {}

    granted = types.Granted(action="net_sync")
    try:
        first = server._dispatch_slow(  # noqa: SLF001
            _Link(), {"req": 1}, held, granted, 10.0  # type: ignore[arg-type]
        )
        second = server._dispatch_slow(  # noqa: SLF001
            _Link(), {"req": 2}, held, granted, 10.0  # type: ignore[arg-type]
        )
        assert first is None
        assert second is not None and second["op"] == "error"
        assert "already running 1 long operations" in second["message"]
    finally:
        release.set()
        server.stop()


@pytest.mark.parametrize("creates", [4, 6])
def test_a_burst_of_creates_never_holds_the_workers_a_borrow_needs(
    root: Path, creates: int
) -> None:
    """QA Q3 / review MINOR-1 on #3547: creates get a lane of their own.

    On the shared four workers, four held first turns left a ``net_broker`` queued
    behind them until its borrower's 8 s deadline passed (``owner_offline``). Here
    every create is held for the whole test, and the broker must still RUN at once
    on a shared worker. Every create must also answer exactly once: those on a
    create worker with "may still complete", those the cap held past their
    deadline with "never started" — a receipt either way, never silence.
    """
    server = _unstarted(root)
    release = threading.Event()
    sent: list[dict[str, Any]] = []
    sent_lock = threading.Lock()
    broker_ran = threading.Event()
    threads: dict[int, str] = {}

    class _Link:
        link_id = "l_fake"

        def send(self, frame: dict[str, Any]) -> bool:
            with sent_lock:
                sent.append(frame)
            return True

    def held_create(link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        threads[int(frame["req"])] = threading.current_thread().name
        release.wait(20)
        return {"late": True}

    def broker(link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        broker_ran.set()
        return {"granted": True}

    create_deadline_s = 1.5
    try:
        for req in range(1, creates + 1):
            assert (
                server._dispatch_slow(  # noqa: SLF001
                    _Link(),  # type: ignore[arg-type]
                    {"req": req},
                    held_create,
                    types.Granted(action="net_session_create"),
                    create_deadline_s,
                )
                is None
            )
        time.sleep(0.2)  # every create worker is now inside its handler
        began = time.monotonic()
        assert (
            server._dispatch_slow(  # noqa: SLF001
                _Link(),  # type: ignore[arg-type]
                {"req": 99},
                broker,
                types.Granted(action="net_broker"),
                30.0,
            )
            is None
        )
        assert broker_ran.wait(5.0), "the borrow queued behind the creates"
        latency = time.monotonic() - began
        print(f"\nborrow ran {latency:.3f} s into a burst of {creates} held creates")  # evidence
        assert latency < 1.0, latency
        # Each create's ONE answer arrives by its deadline (plus timer slack).
        deadline = time.monotonic() + create_deadline_s + 5.0
        while time.monotonic() < deadline:
            with sent_lock:
                answered = {f["req"] for f in sent if f.get("req") != 99}
            if len(answered) == creates:
                break
            time.sleep(0.05)
        with sent_lock:
            replies = [f for f in sent if f.get("req") != 99]
        assert sorted(f["req"] for f in replies) == list(range(1, creates + 1)), replies
        running = [f for f in replies if "may still complete" in f["message"]]
        never = [f for f in replies if "it never started" in f["message"]]
        assert len(running) == min(creates, relay.SESSION_CREATE_WORKERS), replies
        assert len(running) + len(never) == creates, replies
        assert all(name.startswith("mesh-slow-create") for name in threads.values()), threads
    finally:
        release.set()
        server.stop()
    # The late handler answers are dropped, not sent as second replies.
    time.sleep(0.3)
    with sent_lock:
        per_req = [f["req"] for f in sent]
    assert len(per_req) == len(set(per_req)), sent


# ---------------------------------------------------------------------------
# A handler may not ask the peer it is answering, over the same link
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slow", [False, True], ids=["inline", "slow"])
def test_a_handler_calling_back_over_its_own_link_is_refused(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, slow: bool
) -> None:
    """Unsafe item 6. Inline this is a guaranteed deadlock until the timeout; the
    guard turns it into an immediate refusal the requester reads as a sentence."""
    raised: list[BaseException] = []

    def calls_back(link: relay.PeerLink, frame: dict[str, Any]) -> dict[str, Any]:
        try:
            link.request({"op": "ping", "req": 9001})
        except relay.OwnLinkRequestError as exc:
            raised.append(exc)
            raise
        return {"unreachable": True}

    link, _server_a = _admin_link(
        pair,
        monkeypatch,
        lambda server: server.register_ops(
            {"net_sync": calls_back}, slow={"net_sync": 5.0} if slow else None, replace=True
        ),
    )
    try:
        started = time.monotonic()
        reply = link.request({"op": "net_sync", "req": 531, "phase": "plan"})
        assert time.monotonic() - started < 5.0, "the guard must answer, not time out"
        assert reply is not None and reply["op"] == "error", reply
        assert "may not ask the peer it is answering" in reply["message"]
        assert len(raised) == 1
        # And the link survived it: the next request is answered normally.
        pong = link.request({"op": "ping", "req": 532}, timeout=5.0)
        assert pong is not None and pong["detail"] == "pong"
    finally:
        link.close("test")


def test_the_guard_is_per_link_and_per_thread() -> None:
    assert relay.serving_link_id() is None
    with relay._serving_link("l_one"):  # noqa: SLF001
        assert relay.serving_link_id() == "l_one"
        other: list[str | None] = []
        worker = threading.Thread(target=lambda: other.append(relay.serving_link_id()))
        worker.start()
        worker.join()
        assert other == [None], "another thread is not serving this link"
    assert relay.serving_link_id() is None


# ---------------------------------------------------------------------------
# The slice hook
# ---------------------------------------------------------------------------


def _stub_link() -> Any:
    """A link stand-in for calling a slice handler directly: an id and a network id.

    Not a relay link on purpose — these handlers read nothing else from the link
    (their authorisation already happened at the chokepoint, which is the previous
    assertion's subject), and standing a real one up would test the relay rather
    than the hook this module exists for.
    """
    return type(
        "Link",
        (),
        {"device_id": "d_" + "a" * 32, "network_id": "n_test", "context": None},
    )()


def test_the_shipped_slices_route_their_ops_through_the_hook(root: Path) -> None:
    """The hook carries every slice's ops, with the SLICE's own deadline.

    WHAT CHANGED, TWICE: slice M landed the mobility ops and the credentials slice
    landed ``net_broker``, so none of the four is the crude by-name refusal any more.
    ``net_broker`` still ANSWERS that refusal on this root — the broker is built per
    request and decides from the document on disk, and this device owns nothing here —
    which is why it is the one that keeps the original assertion, while the mobility
    three answer AS THEIR SLICE (a frame with no conversation id is their own
    ``bad_request``). The deadlines are the mechanism P0 pinned, so they are asserted
    for all four.
    """
    server = _unstarted(root)
    try:
        assert set(server._slow_ops) == {  # noqa: SLF001
            "net_session_move",
            "net_sync",
            "net_broker",
            "net_session_lifecycle",
            # The definitions slice's one op. SLOW because it is a whole-bundle apply:
            # bounded per bundle, and it writes durable rows, so it must not run on a
            # link's reader (see ``definitions.DEFINITIONS_OP_DEADLINE_S``).
            "net_definitions",
            # The MCP definition sync's op (mcpdefs.py): the same shape again — a
            # whole-bundle apply into the user's mcp.json — and bounded per bundle
            # for the same reason (see ``mcpdefs.MCP_DEFS_OP_DEADLINE_S``).
            "net_mcp_defs",
            # User skills (network/skillsync.py): one bundle extraction + fsync.
            "net_skills",
            # The single-peer update (meshupdate.py; S1 of mesh-rolling-updates.md
            # §8.2): when the member is idle the handler may run a whole install
            # inside its own bounded deadline, so it must not run on a link's
            # reader (see ``meshupdate.UPDATE_OP_DEADLINE_S``).
            "net_update",
            # Trusted-peer memory sync (network/memory.py): a bounded batch apply into the
            # SQLite store, 60 s like the other whole-bundle appliers.
            "net_memory",
            # The single-file pull (network/files.py; mesh-file-transfer.md S1): a
            # ``stat`` hashes up to 256 MiB, so it must not run on a link's reader.
            "net_file_get",
            # The single-file PUSH (network/file_put.py; S2): a commit hashes and copies
            # up to 256 MiB, so it must not run on a link's reader either.
            "net_file_put",
            # The owner-side Files index scans disk too; files.install registers
            # its own deadline through the same hook, never on the link reader.
            "net_session_files",
            # The one CORE op on the lane (relay.py, not a slice): a create holds its
            # first turn for up to ``FIRST_TURN_WAIT_S``, which inline stalled the
            # whole link (#3547 review MAJOR-1/2).
            "net_session_create",
            # The remote peek (network/peek.py): a deep needle search may take
            # seconds, and the link reader must keep serving meanwhile.
            "net_session_peek",
        }
        from local_operator.network import peek as net_peek

        assert server.slow_op_deadline("net_session_peek") == net_peek.SESSION_PEEK_DEADLINE_S
        assert server.slow_op_deadline("net_session_create") == relay.create_op_deadline_s(
            server.settings.op_wait_s
        )
        assert server.slow_op_deadline("net_sync") == sync.SYNC_OP_DEADLINE_S
        assert server.slow_op_deadline("net_session_files") == file_index.INDEX_OP_DEADLINE_S
        assert server.slow_op_deadline("net_file_put") == sync.SYNC_OP_DEADLINE_S
        assert server.slow_op_deadline("net_definitions") == definitions.DEFINITIONS_OP_DEADLINE_S
        # NIT (agent review round 1): the MCP slice joined the slow set but was
        # the one deadline nothing asserted — the 60 s constant could decay
        # unnoticed.
        assert server.slow_op_deadline("net_mcp_defs") == mcpdefs.MCP_DEFS_OP_DEADLINE_S
        assert server.slow_op_deadline("net_skills") == skillsync.SKILLS_OP_DEADLINE_S
        assert server.slow_op_deadline("net_update") == meshupdate.UPDATE_OP_DEADLINE_S
        assert server.slow_op_deadline("net_broker") == credentials.BROKER_OP_DEADLINE_S
        assert server.slow_op_deadline("net_session_move") == mobility.MOVE_OP_DEADLINE_S
        assert server.slow_op_deadline("net_session_lifecycle") == mobility.LIFECYCLE_OP_DEADLINE_S
        # The receipt rides INLINE — a store write, not a copy or a retire — so it
        # holds no slow worker and has no owner-side deadline to queue behind.
        assert server.slow_op_deadline("net_session_receipt") is None
        # The unlanded slice keeps its by-name refusal...
        with pytest.raises(types.MeshRefusal) as excinfo:
            broker = server._handlers["net_broker"]  # noqa: SLF001
            broker(None, {"req": 1})  # type: ignore[arg-type]
        assert excinfo.value.code == "not_implemented"
        assert "net_broker is not implemented in this build yet (" in excinfo.value.sentence
        assert ".md" in excinfo.value.sentence
        # ...and the landed ones answer AS THE SLICE: a frame with no conversation id
        # is refused by the handler in the family's own shape (a MeshRefusal the relay
        # shapes into a refusal frame), not by the name of a document.
        for op in ("net_session_move", "net_sync", "net_session_lifecycle", "net_session_receipt"):
            with pytest.raises(types.MeshRefusal) as landed:
                landed_handler = server._handlers[op]  # noqa: SLF001
                landed_handler(None, {"req": 1})  # type: ignore[arg-type]
            assert landed.value.code == "bad_request", op
            assert "not implemented in this build" not in landed.value.sentence, op

        # AND A REAL FRAME IS ANSWERED WITH THE SLICE'S OWN RESULT (review round 1,
        # T5). The bad_request above is a shape a STUB handler also produces — one
        # that raises it for everything satisfied this cell, which is why the cell
        # read as coverage for "the slice serves these ops" without testing it. Each
        # answer below can only come from the module that owns the op: mobility's
        # ``not_owner`` for an id this device does not hold, the copy module's
        # ``no_session`` for an id with no transcript, and the lifecycle slice's
        # ``session_lifecycle_refused`` document.
        link = _stub_link()
        status = server._handlers["net_session_move"](  # noqa: SLF001
            link, {"phase": "status", "session_id": "9f3ac1e0b7d2"}
        )
        assert isinstance(status, dict), status
        assert status["result"] == "refused" and status["code"] == "not_owner", status
        with pytest.raises(types.MeshRefusal) as no_session:
            server._handlers["net_sync"](  # noqa: SLF001
                link, {"phase": "plan", "session_id": "9f3ac1e0b7d2"}
            )
        assert no_session.value.code == "no_session", no_session.value
        lifecycle = server._handlers["net_session_lifecycle"](  # noqa: SLF001
            link, {"action": "archive", "session_id": "9f3ac1e0b7d2"}
        )
        assert isinstance(lifecycle, dict), lifecycle
        assert lifecycle["code"] == "session_lifecycle_refused", lifecycle
        receipt = server._handlers["net_session_receipt"](  # noqa: SLF001
            link, {"session_id": "9f3ac1e0b7d2", "token": "t"}
        )
        assert isinstance(receipt, dict), receipt
        assert receipt["code"] == "session_receipt_refused", receipt
    finally:
        server.stop()


def test_the_broker_deadline_outlasts_the_provider_refresh_budget() -> None:
    """Restated rather than imported (the auth store is too heavy for the relay's
    construction path), so this pins the relation instead of the number."""
    from local_operator.providers.auth_store import PROVIDER_REFRESH_TOTAL_BUDGET_S

    assert credentials.BROKER_OP_DEADLINE_S > PROVIDER_REFRESH_TOTAL_BUDGET_S


def test_register_ops_refuses_what_a_slice_may_not_do(root: Path) -> None:
    server = _unstarted(root)

    def peer_handler(link: Any, frame: dict[str, Any]) -> None:
        return None

    def local_handler(frame: dict[str, Any]) -> dict[str, Any]:
        return {}

    try:
        with pytest.raises(ValueError, match="not a peer op a slice may register"):
            server.register_ops({"net_epoch": peer_handler})
        with pytest.raises(ValueError, match="not a local op a slice may register"):
            server.register_ops({}, {"net_member_rm": local_handler})
        with pytest.raises(ValueError, match="already registered by another slice"):
            server.register_ops({"net_sync": peer_handler})
        with pytest.raises(ValueError, match="declared slow but no handler"):
            server.register_ops({}, slow={"net_broker": 5.0}, replace=True)
        with pytest.raises(ValueError, match="positive deadline"):
            server.register_ops({"net_sync": peer_handler}, slow={"net_sync": 0}, replace=True)
        server.register_ops({}, {"session_move": local_handler}, replace=True)
        reply = server.control_dispatch("session_move", {"req": 4})
        assert reply == {"op": "ack", "req": 4, "detail": {}}
        server._started = True  # noqa: SLF001 — the started-guard's own flag
        with pytest.raises(RuntimeError, match="before the relay starts"):
            server.register_ops({"net_sync": peer_handler}, replace=True)
    finally:
        server._started = False  # noqa: SLF001
        server.stop()


def test_a_slice_that_fails_to_install_is_reported_not_fatal(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(server: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(sync, "install", broken)
    server = _unstarted(root)
    try:
        assert "net_sync" not in server._slow_ops  # noqa: SLF001
        assert "net_session_move" in server._slow_ops  # noqa: SLF001
        assert "slice local_operator.network.sync did not install (boom)" in (
            capsys.readouterr().err
        )
    finally:
        server.stop()


def test_an_unregistered_local_slice_verb_says_which_slice_owns_it(root: Path) -> None:
    """A verb no slice has claimed refuses by NAME, with the owner it declares.

    WHY THE VERB KEEPS CHANGING, and what has not: this test was written about
    ``net_forward_session``, then about the credential verbs, and both are SERVED now —
    slice M registers the three session verbs, the credentials slice registers its three
    leg-1 verbs, and the stream plane its two. ``stream_open`` is what is left, and its
    answer comes from the CONTROL LOOP rather than from a slice, so it names
    ``network/control.py`` rather than a design document. The invariant the test has
    always carried is the one that survives: the operator is told WHO owns the verb and
    that nothing changed — never the developer language (``unknown local op 'x'``) the
    guide agent found.
    """
    server = _unstarted(root)
    try:
        reply = server.control_dispatch("stream_open", {"req": 3})
        assert reply["code"] == "not_implemented", reply
        assert "owns that slice" in reply["message"]
        assert "unknown local op" not in reply["message"], "developer language is back"
        # A REGISTERED verb never takes that path: it is served, and its own handler
        # decides (here: that it was given no conversation id).
        served = server.control_dispatch("session_sync", {"req": 4})
        assert served["op"] == "ack", served
        assert served["detail"]["ok"] is False
        assert served["detail"]["code"] == "bad_request"
        # AND A NAME NOBODY DECLARED STILL GETS AN OPERATOR SENTENCE. The two shapes
        # are deliberately different: "owned by someone else, later" against "no such
        # action", and collapsing them would tell an operator with a typo to wait.
        unknown = server.control_dispatch("not_a_real_op", {"req": 5})
        assert unknown["code"] == "unknown_local_op", unknown
        # The sentence names the surface, never the spelling (§2.9's repave):
        # the doctor is where this build's own answers are read.
        assert "doctor" in unknown["message"]
    finally:
        server.stop()


def test_the_seams_are_served_by_the_slice_and_refuse_without_a_relay(root: Path) -> None:
    """The frozen seams now ANSWER, and their no-relay answer is a REFUSAL.

    Every one of these verbs is a mesh operation, so the only process that can carry
    it out is this device's relay. With none running the answer is the family's
    documented refusal — ``relay_unavailable`` with a sentence naming the remedy —
    never a ``None`` collapsed into a confident-looking result and never a raise into
    whatever the caller's own stack happens to be.
    """
    move = mobility.request_move("s1", to="build-box", root=root)
    assert move["ok"] is False
    assert move["code"] == "relay_unavailable"
    assert move["changed"] is False and move["phase_reached"] is None
    assert "relay" in str(move["message"]).lower()

    deleted = mobility.lifecycle("s1", action="delete", peer="build-box", root=root)
    assert deleted["ok"] is False and deleted["code"] == "relay_unavailable"

    pulled = sync.request_sync("s1", root=root)
    assert pulled["ok"] is False and pulled["code"] == "relay_unavailable"


def test_the_session_move_contract_is_frozen() -> None:
    """V and DB build against these names; a change here is a contract change.

    ``engagement`` was the first member added since the freeze (``engage_on_arrival``,
    which the desktop never sets); ``queue`` is the second (``--queue``, the queued
    move of §5.4); ``carry`` is the third (the carried-wake drill's remedy: what the
    promote carried and whether the supervisor that must fire it is running — made
    visible on the receipt). ALL THREE are
    ``NotRequired`` — so the document a reader parses is byte-identical for every
    move that did not ask for them, and each addition is additive in the strict
    sense: no existing key changed spelling, type or meaning, and a move that was
    refused is unaffected. ``state`` is the FOURTH and the first REQUIRED one: a
    success document could say ``queued`` (nothing copied) and ``done`` (the copy is
    the only one) in the same shape, and every surface rendered both as "Moved".
    Making it required is the point — a caller cannot forget to read whether the move
    happened, because the type system makes it ask (``docs/design/mesh-move-
    outcome.md``, Surfaces). Widening the phase list would NOT have been additive —
    arriving live is not a phase of the transfer, and a queued move's phases are
    words about the QUEUE — which is why ``MOVE_RESULT_PHASES`` and
    ``MOVE_OPENABLE_PHASES`` are asserted unchanged right here, and the queue's own
    sequence is asserted separately, additively.
    """
    assert mobility.MOVE_RESULT_PHASES == ("prepared", "handing_off", "committed", "done")
    assert mobility.MOVE_OPENABLE_PHASES == {"committed", "done"}
    # The queued move's additive half of the vocabulary, in its own order.
    assert mobility.MOVE_QUEUE_PHASES == ("queued", "finishing", "paused", "copying", "resumed")
    assert set(mobility.SessionMoveResult.__annotations__) == {
        "ok",
        "session_id",
        "new_session_id",
        "mode",
        "from_device",
        "to_device",
        "phase",
        "phases",
        # ``state``: the required outcome (completed | in_progress), added so a
        # queued success and a verified move can never be rendered alike.
        "state",
        "engagement",
        "queue",
        "carry",
        # The FIFTH optional member (docs/design/move-working-set.md §3.4): the
        # session's git working set. ABSENT for every move whose manifest is empty
        # (pinned on a document by test_workset_confirm_gate's empty-manifest cell),
        # so a chat-only session's receipt is unchanged.
        "working_set",
        # The SIXTH optional member (UI #1978 QA Q-1): an offload's record of the
        # resume it requested, since the destination's engage outcome never returns.
        "resume_requested",
        # The SEVENTH optional member (#5715 tree move): the destination's account of
        # the subagents that travelled or stayed, absent outside a tree move.
        "subagents",
    }
    assert set(mobility.MoveResumeRequested.__annotations__) == {"reason", "session_id"}
    # The queue block's own shape: a projection of the source's record, so a
    # reader tolerates missing keys (``total=False``) rather than re-validating
    # a file another device owns.
    assert set(mobility.MoveQueueBlock.__annotations__) == {
        "session_id",
        "request_id",
        "to_device",
        "to_name",
        "phase",
        "phases",
        "detail",
        "code",
        "updated_at",
    }
    # The carry block's own shape: two halves, one per end of the move (the
    # destination's wake/supervisor half rides the ``done`` frame; the source's
    # monitors half is added where the count was read). ``total=False`` for the
    # same reason as the queue's: an older peer sends none of it. New move
    # receipts report skill routing explicitly even when no snapshot was carried. The wake
    # half is BOTH-OR since design round 1's D4: ``running_notice`` when the
    # supervisor verified running, ``notice`` when it did not — never both.
    assert set(mobility.MoveCarryBlock.__annotations__) == {
        "wakes",
        "monitors",
        "supervisor",
        "running_notice",
        "notice",
        "monitors_notice",
        # LOH-9 S2: the source's statement about the role/team definitions a
        # --drop-session-roles move stashed instead of carrying — the COUNT
        # (always present on a drop move, so a client can branch without
        # parsing prose) and the receipt line every surface prints. Absent
        # exactly when the move carried no session roles.
        "session_roles",
        "session_roles_notice",
        # Clause 4: the cwd the destination mapped onto this host, when the
        # recorded one did not exist here. Additive inside the optional block.
        "cwd",
        # remote-session-parity Gap B: the source could not refresh the session's
        # team/agent and custom instructions on the destination before the move;
        # names the copy that may be stale. Absent when the refresh landed.
        "definitions_notice",
        # An optional wire acknowledgement. Absence on old peers must not
        # be mistaken for a verified pin (including the explicit empty pin).
        "skill_selection",
        # #5715 tree move: how many subagents arrived, and every one that did not
        # and why (or, on replica recovery, that none are included); absent on
        # moves without a subagent tree.
        "subagents_notice",
    }
    # AND IT IS OPTIONAL — asserted on a DOCUMENT rather than through
    # ``__required_keys__``, which cannot answer this module: PEP 563 stringizes every
    # annotation here (``from __future__ import annotations``), and the TypedDict
    # machinery that computes the key sets at class creation therefore cannot see
    # ``NotRequired`` and reports every key as required. Pyright reads the annotation
    # as written, and
    # ``tests/unit/network/test_engage_on_arrival.py::test_a_move_without_the_flag_still_arrives_cold``
    # is what actually pins the runtime behaviour that matters: a move that did not ask
    # for the engage carries no ``engagement`` member at all.
    # ``reason``/``arrival_note`` (move-working-set.md §7.4): present only when the
    # engage was the ACTIVE-MOVE RESUME's default, never on an ``--engage-on-arrival``
    # engage — pinned by tests/unit/network/test_workset_arrival_resume.py.
    assert set(mobility.MoveEngagement.__annotations__) == {
        "engaged",
        "detail",
        "session_id",
        "reason",
        "arrival_note",
    }
    assert set(mobility.SessionMoveRefusal.__annotations__) == {
        "ok",
        "code",
        "message",
        "session_id",
        "phase_reached",
        "changed",
        # Optional, and present only on the working-set gate's own refusals.
        "working_set",
    }
    assert {"busy", "unreachable", "deadline_exceeded"} <= mobility.MOVE_REFUSAL_CODES
    # The working-set gate's codes are part of the vocabulary a front end branches on.
    assert mobility.WORKSET_REFUSAL_CODES <= mobility.MOVE_REFUSAL_CODES
